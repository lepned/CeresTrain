"""Opacity as an attention bias of its own (opacity.py; config AttnOpacity / AttnOpacityScale / AttnOpacityQueryGate /
AttnOpacityOneBlocker / RPEQueryOnly / MoveStreamOpacity). CPU only, FP32.

  (a) module: the bias == an explicit loop over the squares between (sum, query gate, exactly-one-blocker formula);
      MoveOpacity's path / sight == explicit loops
  (b) nets: flat BT6 256 x 8 with AttnOpacity (+ gate + one blocker), with MoveStream + MoveStreamOpacity, and a plain
      trunk with UseRPE + RPEQueryOnly + AttnOpacity build; no random draw (every control tensor initialises as in
      the control); outputs finite; gradients reach every new tensor once the net is live; raising the opacity of one
      square changes the net; weight-decay partition of one_w
  (c) ONNX export of the three arms: onnxruntime == torch
  (d) config refusals

  python test_opacity.py [--no-onnx]
"""
import os
import sys

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from opacity import MoveOpacity, OpacityBias, OPACITY_MAX, squares_between_matrix
from test_ffn_moe import VDEEP_NET, build, make_live, n_params, records, _config, _export_and_compare, _plain_net
from test_side_registers import CTL

OP = {'AttnOpacity': True}
OP_FULL = {**OP, 'AttnOpacityQueryGate': True, 'AttnOpacityOneBlocker': True}
MS = {'MoveStream': True, 'MoveStreamStart': 3}
ARMS = {
  'bt6+op': {**CTL, **OP},
  'bt6+op+gate+one': {**CTL, **OP_FULL},
  'bt6+ms+msop': {**CTL, **MS, 'MoveStreamOpacity': True},
  'bt6+all': {**CTL, **OP_FULL, **MS, 'MoveStreamOpacity': True},
}
SMOP = {'SmolgenOpacity': True, 'SmolgenDimPerSquare': 16, 'SmolgenDim': 64, 'SmolgenToHeadDivisor': 1}
RPE_ARM = {'UseRPE': True, 'UseRPE_V': False, 'RPEQueryOnly': True, **OP}


def _build_full(net_full, seed=777):
  """test_ffn_moe.build for a COMPLETE net definition (build() merges its argument over the flat-BT6 base)."""
  import io
  from ceres_net import CeresNet
  cfg = _config(net_full)
  torch.manual_seed(seed)
  sink, stdout = io.StringIO(), sys.stdout
  sys.stdout = sink
  try:
    net = CeresNet(None, cfg,
                   policy_loss_weight=cfg.Opt_LossPolicyMultiplier, value_loss_weight=cfg.Opt_LossValueMultiplier,
                   moves_left_loss_weight=cfg.Opt_LossMLHMultiplier, unc_loss_weight=cfg.Opt_LossUNCMultiplier,
                   value2_loss_weight=cfg.Opt_LossValue2Multiplier, q_deviation_loss_weight=cfg.Opt_LossQDeviationMultiplier,
                   value_diff_loss_weight=cfg.Opt_LossValueDMultiplier, value2_diff_loss_weight=cfg.Opt_LossValue2DMultiplier,
                   action_loss_weight=cfg.Opt_LossActionMultiplier, uncertainty_policy_weight=cfg.Opt_LossUncertaintyPolicyMultiplier,
                   action_uncertainty_loss_weight=cfg.Opt_LossActionUncertaintyMultiplier, q_ratio=cfg.Data_FractionQ)
  finally:
    sys.stdout = stdout
  return net, cfg


def _between_list(i, j):
  df, dr = j % 8 - i % 8, j // 8 - i // 8
  if (df == 0 and dr == 0) or not (df == 0 or dr == 0 or abs(df) == abs(dr)):
    return []
  sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
  return [(i // 8 + sr * t) * 8 + i % 8 + sf * t for t in range(1, max(abs(df), abs(dr)))]


# --------------------------------------------------------------------------- (a) module references
def test_module_reference():
  torch.manual_seed(1)
  m = squares_between_matrix()
  assert m.shape == (64, 4096) and int(m.sum()) == 2576
  B, H, D = 2, 3, 16
  ob = OpacityBias(D, H, 4.0, query_gate=True, one_blocker=True)
  with torch.no_grad():
    ob.proj.weight.normal_(0, 0.5); ob.proj.bias.normal_(0, 1.0); ob.one_w.normal_(0, 1.0)
  x = torch.randn(B, 64, D)
  bias = ob(x)
  z = ob.proj(x)
  o, g, o2 = F.softplus(z[..., :H]), 2 * torch.sigmoid(z[..., H:2 * H]), F.softplus(z[..., 2 * H:])
  worst = 0.0
  for b in range(B):
    for h in range(H):
      for i in range(0, 64, 5):
        for j in range(64):
          ks = _between_list(i, j)
          s = sum(float(o[b, k, h]) for k in ks)
          p = [1 - float(torch.exp(-o2[b, k, h])) for k in ks]
          one = sum(p[a] * float(torch.tensor([1 - p[c] for c in range(len(p)) if c != a]).prod()) for a in range(len(p)))
          ref = -4.0 * s * float(g[b, i, h]) + float(ob.one_w[h]) * one
          worst = max(worst, abs(ref - float(bias[b, h, i, j])))
  assert worst < 1e-4, worst
  # at initialisation: a pure function of the number of squares between, no gate, no one-blocker term
  ob0 = OpacityBias(D, H, 4.0, query_gate=True, one_blocker=True)
  b0 = ob0(x)
  n_between = m.sum(0).view(64, 64)
  assert float((b0 + 4.0 * F.softplus(torch.tensor(-2.0)) * n_between).abs().max()) < 1e-5
  print(f'  (a) OpacityBias == explicit loop (max diff {worst:.1e}); init = -4 * 0.127 * squares between')

  M, S, ds = 7, 16, 12
  mo = MoveOpacity(S, H, ds, 4.0)
  with torch.no_grad():
    mo.proj.weight.normal_(0, 0.5); mo.proj.bias.normal_(0, 1.0); mo.path_in.weight.normal_(0, 1.0)
  fn = torch.randn(B, 64, S)
  fr = torch.randint(0, 64, (B, M)); to = torch.randint(0, 64, (B, M))
  fr[0, 0], to[0, 0] = 0, 56          # a1-a8
  fr[0, 1], to[0, 1] = 27, 59         # d4-d8: from d4, sight from d8 down the file passes d4
  add, sight = mo(fn, fr, to)
  o = F.softplus(mo.proj(fn))
  worst = 0.0
  for b in range(B):
    for mi in range(M):
      f, t = int(fr[b, mi]), int(to[b, mi])
      for h in range(H):
        path = sum(float(o[b, k, h]) for k in _between_list(f, t))
        ref_add = float((mo.path_in.weight[:, h] * path).sum())
        for j in range(64):
          s = sum(float(o[b, k, h]) for k in _between_list(t, j) if k != f)
          worst = max(worst, abs(-4.0 * s - float(sight[b, h, mi, j])))
      ref_vec = sum(mo.path_in.weight[:, h] * sum(float(o[b, k, h]) for k in _between_list(f, t)) for h in range(H))
      worst = max(worst, float((ref_vec - add[b, mi]).abs().max()))
  assert worst < 1e-4, worst
  print(f'  (a) MoveOpacity path / sight == explicit loops (max diff {worst:.1e})')


# --------------------------------------------------------------------------- (b) nets
def _new(name):
  return 'attn_opacity' in name or '.opac.' in name


def test_nets():
  sq = records(8)
  ctl, _ = build(CTL)
  ctl_ms, _ = build({**CTL, **MS})
  ctl_sd, ctl_ms_sd = ctl.state_dict(), ctl_ms.state_dict()
  for tag, over in ARMS.items():
    net, cfg = build(over)
    ref_sd = ctl_ms_sd if 'MoveStream' in over else ctl_sd
    sd = net.state_dict()
    new = [k for k in sd if _new(k)]
    assert new and set(sd) - set(new) == set(ref_sd), (tag, sorted(set(sd) ^ set(ref_sd))[:6])
    for k, v in ref_sd.items():
      assert torch.equal(v, sd[k]), (tag, 'control tensor drawn differently', k)
    net.eval()
    with torch.no_grad():
      out0 = [t for t in net(sq, None) if torch.is_tensor(t)]
    assert all(torch.isfinite(t).all() for t in out0), tag
    make_live(net)
    net.train()
    ret = [t for t in net(sq, None) if torch.is_tensor(t)]
    sum(t.float().abs().sum() for t in ret).backward()
    dead = [n for n, p in net.named_parameters() if _new(n) and (p.grad is None or float(p.grad.abs().max()) == 0.0)]
    assert not dead, (tag, dead[:6])
    # raising the opacity of every square in layer 0 / the first stream block changes the outputs
    net.eval()
    with torch.no_grad():
      a = net(sq, None)[0].clone()
      for n, p in net.named_parameters():
        if _new(n) and n.endswith('proj.bias'):
          p.add_(3.0)
      d = float((net(sq, None)[0] - a).abs().max())
    assert d > 1e-6, (tag, d)
    print(f'  (b) {tag:18s} {n_params(net) - n_params(ctl_ms if "MoveStream" in over else ctl):8,d} new params in {len(new):3d} tensors; '
          f'controls identical; gradients reach all; opacity +3 moves the policy by {d:.3f}')
  # one_w is not weight-decayed, the projections are
  net, cfg = build(ARMS['bt6+all'])
  from wd_partition import partition_weight_decay
  decay, no_decay = partition_weight_decay(net)
  ow = [n for n, _ in net.named_parameters() if n.endswith('attn_opacity.one_w')]
  pw = [n for n, _ in net.named_parameters() if _new(n) and n.endswith('.weight')]
  assert ow and all(n in no_decay for n in ow) and pw and all(n in decay for n in pw)
  print(f'  (b) weight decay: {len(ow)} one_w tensors not decayed, {len(pw)} projection kernels decayed')
  # plain trunk: query-term RPE + opacity (dje's "RPEOpacity")
  net, cfg = _build_full(_plain_net(RPE_ARM))
  assert all(l.attention.rpe_k is None and l.attention.rpe_q is not None for l in net.transformer_layer)
  net.eval()
  with torch.no_grad():
    assert all(torch.isfinite(t).all() for t in net(sq, None) if torch.is_tensor(t))
  both, _ = _build_full(_plain_net({'UseRPE': True, **OP}))
  print(f'  (b) plain trunk UseRPE + RPEQueryOnly + AttnOpacity builds ({n_params(net):,} params; with the key term '
        f'{n_params(both):,})')


# --------------------------------------------------------------------------- (b2) the 12-24 options, pairing, readback
def _paired(a, b):
  """Number of tensors common to both nets (same name and shape) that start with different values."""
  sa, sb = a.state_dict(), b.state_dict()
  common = [k for k in sa if k in sb and sa[k].shape == sb[k].shape]
  return sum(0 if torch.equal(sa[k], sb[k]) else 1 for k in common), len(common)


def test_1224_options_and_integration():
  sq = records(8)
  mish = {'FFNActivationType': 'Mish'}
  smol = {'SmolgenDimPerSquare': 16, 'SmolgenDim': 64, 'SmolgenToHeadDivisor': 1}
  for tag, base, over, new_pred in (
      ('SmolgenOpacity', smol, {'SmolgenOpacity': True}, lambda k: k.endswith('.sm1.weight') or k.endswith('.sm1.bias')),
      ('GlobalPreprocessDim', {}, {'GlobalPreprocessDim': 8}, lambda k: 'globalPreprocess' in k or k.startswith('embedding_layer')),
      ('EmbeddingFFNMultiplier', mish, {'EmbeddingFFNMultiplier': 2}, lambda k: k.startswith('embedFFN'))):
    ctl, _ = _build_full(_plain_net(base))
    net, _ = _build_full(_plain_net({**base, **over}))
    diff, common = _paired(ctl, net)
    assert diff == 0, (tag, diff, common)
    if tag == 'SmolgenOpacity':     # the control's rows of the widened sm1
      for lc, ln in zip(ctl.transformer_layer, net.transformer_layer):
        assert torch.equal(lc.attention.sm1.weight, ln.attention.sm1.weight[:16])
        assert float(ln.attention.sm1.bias[16:].min()) == float(ln.attention.sm1.bias[16:].max()) == -2.0
    if tag == 'GlobalPreprocessDim':
      n0 = ctl.embedding_layer.weight.shape[1]
      assert torch.equal(ctl.embedding_layer.weight, net.embedding_layer.weight[:, :n0])
    make_live(net)
    net.train()
    ret = [t for t in net(sq, None) if torch.is_tensor(t)]
    assert all(torch.isfinite(t).all() for t in ret), tag
    sum(t.float().abs().sum() for t in ret).backward()
    dead = [n for n, p in net.named_parameters() if new_pred(n) and (p.grad is None or float(p.grad.abs().max()) == 0.0)]
    assert not dead, (tag, dead[:4])
    print(f'  (b2) {tag:22s} builds, {common} common tensors start as in the control, gradients reach the new ones')
  # the opacity is capped: a huge projection output cannot make an infinite / NaN bias
  ob = OpacityBias(16, 2, 4.0, query_gate=True, one_blocker=True)
  with torch.no_grad():
    ob.proj.bias.fill_(500.0)
  b = ob(torch.zeros(1, 64, 16))
  assert torch.isfinite(b).all() and float(b.min()) >= -4.0 * OPACITY_MAX * 6 * 2 - 1e-3
  # edge-site readback == the logits the attention used (bias included): a term-free layer with AttnOpacity
  from nbt_layer import NestedBottleneckLayer
  net, _ = _build_full(_plain_net(OP))
  layer = net.transformer_layer[0]
  with torch.no_grad():
    layer.attention.attn_opacity.proj.bias.normal_(0, 1.0)
    h = torch.randn(2, 64, net.EMBEDDING_DIM)
    with_op = NestedBottleneckLayer._raw_logits(layer, h, None, None)
    inp = layer.ln1(h) if layer.pre_norm else h
    ref = with_op - layer.attention.attn_opacity(inp)
    op, layer.attention.attn_opacity = layer.attention.attn_opacity, None
    without = NestedBottleneckLayer._raw_logits(layer, h, None, None)
    layer.attention.attn_opacity = op
  assert float((ref - without).abs().max()) < 1e-5 and float((with_op - without).abs().max()) > 0.1
  print('  (b2) opacity capped (finite at projection 500); the edge readback includes the opacity bias')
  # optimizer class: no opacity projection under Muon (the trainer's own predicates)
  net, _ = build(ARMS['bt6+all'])
  import re
  src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py'), encoding='utf8').read()
  assert src.count("'attn_opacity.' in n or '.opac.' in n") == 1 and src.count("'attn_opacity.' not in n and '.opac.' not in n") == 1
  # served exports refuse the opacity nets
  from bt6_terms_export import _refuse_unexported_blocks
  for tag, n in (('AttnOpacity', build(ARMS['bt6+op'])[0]), ('MoveStreamOpacity', build(ARMS['bt6+ms+msop'])[0])):
    try:
      _refuse_unexported_blocks(n, 'test')
    except NotImplementedError as e:
      assert tag in str(e), str(e)
    else:
      raise AssertionError(f'served export not refused: {tag}')
  print('  (b2) Muon rules present for the opacity projections; the served exports refuse AttnOpacity / MoveStreamOpacity')


# --------------------------------------------------------------------------- (b3) zero start (switch on at a resume)
def test_zero_start():
  import resume_new_params as rnp
  sq = records(8)
  full = {**OP_FULL, 'MoveStreamOpacity': True, 'OpacityZeroStart': True}
  ctl, _ = build({**CTL, **MS})
  make_live(ctl)                                  # a "trained" net: live stream, write-back and handover
  net, cfg = build({**CTL, **MS, **full})
  new = [k for k in net.state_dict() if k not in ctl.state_dict()]
  assert new and all(_new(k) for k in new)
  assert all(rnp.is_switch_parameter(k, cfg) for k in new)
  res = net.load_state_dict(ctl.state_dict(), strict=False)
  assert sorted(res.missing_keys) == sorted(new) and not res.unexpected_keys
  counts = rnp.check_identity(net, new)
  for mode in ('eval', 'train'):
    getattr(ctl, mode)(); getattr(net, mode)()
    with torch.no_grad():
      a = [t for t in ctl(sq, None) if torch.is_tensor(t)]
      b = [t for t in net(sq, None) if torch.is_tensor(t)]
    assert all(torch.equal(x, y) for x, y in zip(a, b)), mode
  # gradient at the first step: every gain (and one_w / path_in); the projections wait for their gain
  net.train()
  ret = [t for t in net(sq, None) if torch.is_tensor(t)]
  sum(t.float().abs().sum() for t in ret).backward()
  g = {n: p.grad for n, p in net.named_parameters() if _new(n)}
  live = [n for n in g if n.endswith('.gain') or n.endswith('.one_w') or n.endswith('path_in.weight')]
  # (path_in of the last stream block feeds only tokens nothing reads after the handover's norm -> may be 0 there)
  dead = [n for n in live if (g[n] is None or float(g[n].abs().max()) == 0.0) and not n.endswith('path_in.weight')]
  assert not dead, dead[:6]
  # the gains open the bias: outputs move once they are non-zero
  net.eval()
  with torch.no_grad():
    a = net(sq, None)[0].clone()
    for n, p in net.named_parameters():
      if n.endswith('.gain'):
        p.fill_(1.0)
    d = float((net(sq, None)[0] - a).abs().max())
  assert d > 1e-4, d
  # weight decay: gains are not decayed
  from wd_partition import partition_weight_decay
  decay, no_decay = partition_weight_decay(net)
  gains = [n for n, _ in net.named_parameters() if n.endswith('.gain')]
  assert gains and all(n in no_decay for n in gains)
  # without OpacityZeroStart the same keys are not accepted as new at a resume, and a gain off zero is refused
  net2, cfg2 = build({**CTL, **MS, **OP_FULL, 'MoveStreamOpacity': True})
  assert not any(rnp.is_switch_parameter(k, cfg2) for k in net2.state_dict() if _new(k))
  try:
    rnp.check_identity(net, new)
  except RuntimeError as e:
    assert 'identity' in str(e)
  else:
    raise AssertionError('check_identity accepted non-zero gains')
  print(f'  (b3) OpacityZeroStart: {len(new)} new tensors ({counts["opacity tensors"]} opacity), outputs == the loaded control '
        f'exactly (eval + train); {len(gains)} gains have gradient at step 0 and are not decayed; gains = 1 move the '
        f'policy by {d:.3f}; refused without the option / with a gain off zero')


# --------------------------------------------------------------------------- (b4) cheaper forms
def test_cheaper_forms():
  torch.manual_seed(3)
  sq = records(8)
  # head divisor: channel c serves heads c * d .. c * d + d - 1
  ob = OpacityBias(16, 8, 4.0, query_gate=True, one_blocker=True, zero_start=True, head_divisor=4)
  assert ob.proj.out_features == 2 * 3 and ob.gain.shape == (2,) and ob.one_w.shape == (2,)
  with torch.no_grad():
    ob.proj.weight.normal_(0, 0.5); ob.proj.bias.normal_(0, 1.0); ob.one_w.normal_(0, 1.0); ob.gain.normal_(0, 1.0)
  b = ob(torch.randn(2, 64, 16))
  assert b.shape == (2, 8, 64, 64)
  assert all(torch.equal(b[:, h], b[:, h - h % 4]) for h in range(8)) and not torch.equal(b[:, 0], b[:, 4])
  ctl, _ = build(CTL)
  for tag, over, producers in (('divisor 4', {**OP_FULL, 'AttnOpacityHeadDivisor': 4}, 8),
                               ('every 2', {**OP_FULL, 'AttnOpacityEvery': 2}, 4),
                               ('every 4 + divisor 2', {**OP, 'AttnOpacityEvery': 4, 'AttnOpacityHeadDivisor': 2}, 2)):
    net, cfg = build({**CTL, **over})
    mods = [l.attention.attn_opacity is not None for l in net.transformer_layer]
    assert sum(mods) == producers and mods[0], (tag, mods)
    assert all(l.attention.opacity_reuse != m for l, m in zip(net.transformer_layer, mods)), tag
    sd, csd = net.state_dict(), ctl.state_dict()
    assert all(torch.equal(v, sd[k]) for k, v in csd.items()), (tag, 'control tensor drawn differently')
    make_live(net)
    # every layer adds a bias: with reuse, layer 1 sees layer 0's (same tensor object), a producer layer its own
    seen = []
    hooks = [l.attention.register_forward_pre_hook(lambda m, a, k: None, with_kwargs=True) for l in net.transformer_layer]
    net.eval()
    with torch.no_grad():
      a = net(sq, None)[0].clone()
      for n, p in net.named_parameters():
        if _new(n) and n.endswith('proj.bias'):
          p.add_(3.0)
      d = float((net(sq, None)[0] - a).abs().max())
    for h in hooks: h.remove()
    assert d > 1e-6, (tag, d)
    net.train()
    ret = [t for t in net(sq, None) if torch.is_tensor(t)]
    sum(t.float().abs().sum() for t in ret).backward()
    dead = [n for n, p in net.named_parameters() if _new(n) and (p.grad is None or float(p.grad.abs().max()) == 0.0)]
    assert not dead, (tag, dead[:4])
    print(f'  (b4) {tag:20s} {producers} of 8 layers compute a bias, {n_params(net) - n_params(ctl):6,d} new params; '
          f'controls identical; gradients reach all; opacity +3 moves the policy by {d:.3f}')
  # the reused bias is the producer's tensor; the edge readback of a reusing layer includes it
  from nbt_layer import NestedBottleneckLayer
  net, _ = _build_full(_plain_net({**OP, 'AttnOpacityEvery': 2}))
  l0, l1 = net.transformer_layer[0], net.transformer_layer[1]
  with torch.no_grad():
    l0.attention.attn_opacity.proj.bias.normal_(0, 1.0)
    h = torch.randn(2, 64, net.EMBEDDING_DIM)
    carry = [None]
    own = l0.attention.opacity_bias_of(h, carry)
    assert carry[0] is own and l1.attention.opacity_bias_of(h, carry) is own
    # the layer's own forward with want_logits: the readback of a reusing layer == q.k + the carried bias
    _, with_op = l1(h, want_logits=True, opacity_carry=carry)
    without = NestedBottleneckLayer._raw_logits(l1, h, None, None)
  assert float((with_op - without - own).abs().max()) < 1e-5
  print('  (b4) a reusing layer adds the producer layer\'s bias (same tensor); its edge readback includes it')


# --------------------------------------------------------------------------- (c) ONNX
def test_onnx():
  sq = records(8)
  for tag, over in (('bt6+all', ARMS['bt6+all']), ('rpe-q+op', _plain_net({**RPE_ARM, 'AttnOpacityOneBlocker': True})),
                    ('rpe-q+cheap', _plain_net({**RPE_ARM, 'AttnOpacityOneBlocker': True, 'AttnOpacityEvery': 2,
                                               'AttnOpacityHeadDivisor': 4}))):
    net, _ = (_build_full if tag.startswith('rpe') else build)(over)
    make_live(net)
    net.eval()
    worst, n_cmp, _, ops = _export_and_compare(net, tag, sq)
    print(f'  (c) {tag:10s} ONNX == torch on {n_cmp} outputs (max rel diff {worst:.1e}); {len(ops)} nodes, '
          f'Softplus {ops.count("Softplus")}, Exp {ops.count("Exp")}')


# --------------------------------------------------------------------------- (d) refusals
def test_refusals():
  v = lambda over: {**VDEEP_NET, **over}
  cases = [
    (v({'AttnOpacityQueryGate': True}), 'AttnOpacity is off'),
    (v({'AttnOpacityOneBlocker': True}), 'AttnOpacity is off'),
    (v({'AttnOpacityScale': 2.0}), 'silent no-op'),
    (v({'AttnOpacity': True, 'AttnOpacityScale': 0}), 'AttnOpacityScale'),
    (v({'AttnOpacity': 1}), 'true or false'),
    (v({'RPEQueryOnly': True}), 'needs UseRPE'),
    (v({'MoveStreamOpacity': True}), 'needs MoveStream'),
    (v({'OpacityZeroStart': True}), 'OpacityZeroStart set but'),
    (v({'AttnOpacityEvery': 2}), 'AttnOpacity is off'),
    (v({'AttnOpacity': True, 'AttnOpacityHeadDivisor': 3}), 'must divide NumHeads'),
    (v({'AttnOpacity': True, 'AttnOpacityEvery': 0}), 'integer >= 1'),
    (_plain_net({'AttnOpacity': True, 'SmolgenOpacity': True, 'SmolgenDimPerSquare': 16, 'SmolgenDim': 64}),
     'AttnOpacity does not combine with SmolgenOpacity'),
    (_plain_net({'UseRPE': True, 'UseRPE_V': True, 'RPEQueryOnly': True}), 'UseRPE_V false'),
    (_plain_net({**SMOP, 'SmolgenOpacityScale': 0}), 'SmolgenOpacityScale must be > 0'),
    (_plain_net({**SMOP, 'SmolgenOpacityScale': -4.0}), 'SmolgenOpacityScale must be > 0'),
    (_plain_net({'SmolgenOpacity': 'false'}), 'true or false'),
    (_plain_net({'EmbeddingFFNMultiplier': 1.5, 'FFNActivationType': 'Mish'}), 'integer'),
    (_plain_net({'EmbeddingFFNMultiplier': 2}), 'not with FFNActivationType SwiGLU'),
    (v({'GlobalPreprocessDim': 8, 'BT6Embedding': 'bt6'}), "BT6Embedding 'linear'"),
    ({**{k: x for k, x in VDEEP_NET.items() if k not in ('BT6NativeLayers', 'BT6TermsLayers', 'AttnTemplates', 'AttnTemplateScope')},
      'AttnOpacity': True}, 'AttnOpacity on a BT6Hybrid net needs BT6NativeLayers'),
    (v({'AttnOpacity': True, 'AttentionNorm': 'softpick'}), 'softpick'),
  ]
  for net_def, what in cases:
    try:
      _config(net_def)
    except (ValueError, AssertionError) as e:
      assert what in str(e), (what, str(e)[:200])
    else:
      raise AssertionError(f'not refused: {what}')
  print(f'  (d) {len(cases)} config refusals')


if __name__ == '__main__':
  test_module_reference()
  test_nets()
  test_1224_options_and_integration()
  test_zero_start()
  test_cheaper_forms()
  if '--no-onnx' not in sys.argv:
    test_onnx()
  test_refusals()
  print('test_opacity: ALL OK')
