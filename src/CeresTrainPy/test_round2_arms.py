"""Round-2 puzzle-ladder arms (2026-11-28): MoveTokenKingState / MoveTokenKingOffsetBias ("kanc", move_tokens.py),
ParallelBlocks ("par", encoder_layer.py), ResidualOutScale / LayerNormScaling ("dinit", ceres_net.py /
encoder_layer.py), and AttentionNorm 'softpick' on the BT6NativeLayers term layers (bt6_net.attention_core).
CPU only, FP32.

  (a) the flat-BT6 configs 256 x 8 (ctl) and 256 x 24 (vdeep) without the keys build with the parameter count,
      initial-parameter digest and outputs of the code before these keys existed (recorded 2026-11-28, the REF of
      test_side_registers.py); every key set to false is identical
  (b) kanc zero-init: every control tensor identical at init; with the live control loaded, outputs == the control's
      exactly (eval + train); dinit: every tensor is the control's, W_h / linear2 weights exactly x the factor
  (c) kanc: the king vectors == explicit indexing, the offset logits == an explicit per-token table lookup, live
      tensors change the outputs and every new tensor gets gradient (also at init); parallel layer == an explicit
      reference (hooks on the real net) and, with every attention output zeroed, the parallel net == the serial net;
      dinit stds; LayerNormScaling == a scaled reference; softpick: attention_core == the Softpick module reference,
      custom backward == autograd, every term layer of the net runs softpick and the outputs differ from softmax;
      weight-decay / Muon partitions
  (d) ONNX export (onnxruntime == torch FP32) of kanc (+ offset bias), par, LayerNormScaling and softpick on the
      256 x 8 arm, also with move tokens capped at 80, and the real save_model path with CERES_MT_EXPORT_MAX=80
      (needs onnx_ir: server only; skipped where torch.onnx cannot export)
  (e) config refusals

  python test_round2_arms.py [--no-onnx]
"""
import copy
import math
import os
import sys

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_ffn_moe import (VDEEP_NET, build, n_params, param_digest, make_live, output_digest, records, quiet,
                          _export_and_compare, _config, _plain_net, _close)
from test_side_registers import REF, ARMS, CTL, sha_outputs, _muon_preds

KANC = {'MoveTokenKingState': True}
KOB = {'MoveTokenKingOffsetBias': True}
PAR = {'ParallelBlocks': True}
DINIT = {'ResidualOutScale': True}
LNS = {'LayerNormScaling': True}
SP = {'AttentionNorm': 'softpick'}
OFF = [{'MoveTokenKingState': False}, {'MoveTokenKingOffsetBias': False}, {'ParallelBlocks': False},
       {'ResidualOutScale': False}, {'LayerNormScaling': False}, {'AttentionNorm': 'softmax'}]


def _new_keys(asd, csd):
  return sorted(set(asd) - set(csd))


# --------------------------------------------------------------------------- (a) nets without the keys unchanged
def test_controls_unchanged():
  exact = sys.platform == 'win32'
  for name, over in ARMS.items():
    ref = REF[name]
    net, _ = build(over)
    assert n_params(net) == ref['params'], (name, n_params(net))
    assert _close(param_digest(net), ref['digest'], 1e-9), (name, param_digest(net))
    s0 = sha_outputs(net)
    make_live(net)
    s1 = sha_outputs(net)
    for i, (g, r) in enumerate(zip(output_digest(net), ref['live'])):
      assert _close(g[0], r[0], 1e-6) and _close(g[1], r[1], 1e-6), (name, i, g, r)
    if exact:
      assert (s0, s1) == (ref['sha_init'], ref['sha_live']), (name, s0, s1)
    for off in OFF:
      n0, _ = build({**over, **off})
      assert n_params(n0) == ref['params'] and param_digest(n0) == param_digest(build(over)[0]), (name, off)
      assert sha_outputs(n0) == s0, (name, off)
    print(f'(a) {name}: {ref["params"]:,} params, parameter digest, live output digest '
          f'{"and exact output sha" if exact else "(sha Windows-only)"} == pre-change code; all {len(OFF)} keys set '
          f'false / softmax identical')


# --------------------------------------------------------------------------- (b) zero-init identity, dinit tensors
def _eq_outputs(a_net, b_net, sq):
  n = 0
  for mode in ('eval', 'train'):
    outs = []
    for net in (a_net, b_net):
      net.train(mode == 'train')
      torch.manual_seed(5)
      with torch.no_grad():
        outs.append(net(sq, None))
    for i, (a, b) in enumerate(zip(*outs)):
      if torch.is_tensor(a):
        assert torch.equal(a, b), (mode, i)
        n += 1
  return n


def test_kanc_zero_init():
  for name, over in ARMS.items():
    ctl, _ = build(over)
    arm, cfg = build({**over, **KANC, **KOB})
    S, dm = 256, int(cfg.NetDef_MoveTokenDim)
    exp = REF[name]['params'] + 2 * S * dm + 6 * 225
    assert n_params(arm) == exp, (name, n_params(arm), exp)
    csd, asd = ctl.state_dict(), arm.state_dict()
    new = _new_keys(asd, csd)
    assert new == ['move_tokens.kanc_enemy', 'move_tokens.kanc_offset', 'move_tokens.kanc_own'], new
    assert not (set(csd) - set(asd))
    for k, v in csd.items():
      assert torch.equal(v, asd[k]), (name, k)
    make_live(ctl)
    missing, unexpected = arm.load_state_dict(ctl.state_dict(), strict=False)
    assert sorted(missing) == new and not unexpected
    n_eq = _eq_outputs(ctl, arm, records(8))
    print(f'(b) {name}+kanc+offset: {n_params(arm):,} params (= {REF[name]["params"]:,} + 2 x {S} x {dm} + 6 x 225); '
          f'all {len(csd)} control tensors identical at init; live control loaded: {n_eq} outputs (eval + train) bit-identical')


def test_dinit_tensors():
  for name, over in ARMS.items():
    ctl, cfg0 = build(over)
    L = int(cfg0.NetDef_NumLayers)
    for val, fac in ((True, 1.0 / math.sqrt(2 * L)), (0.5, 0.5)):
      arm, cfg = build({**over, 'ResidualOutScale': val})
      assert cfg.NetDef_ResidualOutScale == fac
      csd, asd = ctl.state_dict(), arm.state_dict()
      assert set(csd) == set(asd)
      scaled = {f'transformer_layer.{i}.{t}.weight' for i in range(L) for t in ('attention.W_h', 'mlp.linear2')}
      ratios = []
      for k, v in csd.items():
        if k in scaled:
          assert torch.equal(asd[k], v * fac), k
          ratios.append(float(asd[k].std() / v.std()))
        else:
          assert torch.equal(asd[k], v), k        # biases, every other tensor (RNG stream unchanged)
      assert len(ratios) == 2 * L and all(abs(r - fac) < 1e-6 for r in ratios)
      w = arm.transformer_layer[0].attention.W_h.weight
      d_in = w.shape[1]
      print(f'(b) {name} ResidualOutScale {val!r}: factor {fac:.6f}; {2 * L} out-projection weights == control x factor '
            f'(std {float(ctl.transformer_layer[0].attention.W_h.weight.std()):.5f} -> {float(w.std()):.5f}, '
            f'kaiming-uniform std 1/sqrt(3 x {d_in}) = {1 / math.sqrt(3 * d_in):.5f}); all {len(csd) - 2 * L} other '
            f'tensors (biases included) identical')


# --------------------------------------------------------------------------- (c) kanc semantics, live, gradients
def _mt_inputs(seed=3):
  sq = records(8)
  g = torch.Generator().manual_seed(seed)
  flow = torch.randn(sq.shape[0], 64, 256, generator=g)
  return sq, sq[:, :, 0:13].float(), flow


def test_kanc_semantics():
  arm, _ = build({**CTL, **KANC, **KOB})
  mt = arm.move_tokens.eval()
  sq, s13, flow = _mt_inputs()
  g = torch.Generator().manual_seed(4)
  with torch.no_grad():
    mt.kanc_own.copy_(torch.randn(mt.kanc_own.shape, generator=g) * 0.05)
    mt.kanc_enemy.copy_(torch.randn(mt.kanc_enemy.shape, generator=g) * 0.05)
    kt = mt._king_tokens(s13, flow, flow.dtype)
  ok = s13[:, :, 6].argmax(1)
  ek = s13[:, :, 12].argmax(1)
  assert bool((s13[:, :, 6].sum(1) == 1).all() and (s13[:, :, 12].sum(1) == 1).all())
  b = torch.arange(flow.shape[0])
  ref = flow[b, ok] @ mt.kanc_own + flow[b, ek] @ mt.kanc_enemy
  dk = float((kt[:, 0] - ref).abs().max())
  assert kt.shape == (flow.shape[0], 1, mt.dm) and dk < 1e-5, dk
  # offset bias: table with a known pattern; pol delta == table[mover, offset] on the valid tokens' moves, 0 elsewhere
  with torch.no_grad():
    mt.kanc_own.zero_(); mt.kanc_enemy.zero_()
  e_fix = torch.randn(flow.shape[0], 64, 64, mt.edge_dim, generator=torch.Generator().manual_seed(9))
  with torch.no_grad():
    pol0 = mt(s13, flow, edge=e_fix)[0]
    tab = torch.arange(6 * 225, dtype=torch.float32).reshape(6, 225) * 1e-3 + 0.1
    mt.kanc_offset.copy_(tab)
    pol1, _, _, sel, valid = mt(s13, flow, edge=e_fix)[:5]
  delta = pol1 - pol0
  pairs = mt.mv_pair_flat
  n_chk = 0
  for bi in range(flow.shape[0]):
    ksq = int(ek[bi])
    tok_pairs = {int(p) for p, v in zip(sel[bi], valid[bi]) if bool(v)}
    for mi in range(1858):
      pr = int(pairs[mi])
      if pr in tok_pairs:
        f, t = pr // 64, pr % 64
        mover = int(s13[bi, f, 1:7].argmax())
        off = (t // 8 - ksq // 8 + 7) * 15 + (t % 8 - ksq % 8 + 7)
        assert abs(float(delta[bi, mi]) - float(tab[mover, off])) < 1e-5, (bi, mi, float(delta[bi, mi]), float(tab[mover, off]))
        n_chk += 1
      else:
        assert float(delta[bi, mi]) == 0.0, (bi, mi)
  print(f'(c) king vectors == flow[own king] @ kanc_own + flow[enemy king] @ kanc_enemy (max |diff| {dk:.1e}); '
        f'offset bias == table[mover, to - enemy king] on all {n_chk} valid-token moves of 8 positions, 0 on the rest')


def test_kanc_live_and_gradients():
  from wd_partition import partition_weight_decay
  arm, _ = build({**CTL, **KANC, **KOB})
  sq = records(8)
  arm.train()
  torch.manual_seed(5)
  ret = arm(sq, None)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  names = ('kanc_own', 'kanc_enemy', 'kanc_offset')
  for n in names:
    gr = getattr(arm.move_tokens, n).grad
    assert gr is not None and float(gr.abs().sum()) > 0, n
  arm.zero_grad(set_to_none=True)
  # the rest of the net live (value inject etc.), kanc zero again: the reference; then kanc live
  make_live(arm)
  with torch.no_grad():
    for n in names:
      getattr(arm.move_tokens, n).zero_()
  torch.manual_seed(5)
  with torch.no_grad():
    ret = arm(sq, None)
  ref_pol, ref_val = ret[0].detach().clone(), ret[1].detach().clone()
  g = torch.Generator().manual_seed(11)
  with torch.no_grad():
    for n in names:
      p = getattr(arm.move_tokens, n)
      p.copy_(torch.randn(p.shape, generator=g) * 0.05)
  torch.manual_seed(5)
  ret = arm(sq, None)
  dp, dv = float((ret[0] - ref_pol).abs().max()), float((ret[1] - ref_val).abs().max())
  assert dp > 1e-3 and dv > 1e-4, (dp, dv)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  for n in names:
    assert float(getattr(arm.move_tokens, n).grad.abs().sum()) > 0, n
  decay, no_decay = partition_weight_decay(arm)
  for n in names:
    assert f'move_tokens.{n}' in no_decay
  preds = _muon_preds()
  pd = dict(arm.named_parameters())
  for scope, use in preds.items():
    for n in names:
      assert not use(f'move_tokens.{n}', pd[f'move_tokens.{n}']), (scope, n)
  print(f'(c) kanc live: policy max |diff| {dp:.3f}, value {dv:.4f} vs zero-init; gradient on kanc_own / kanc_enemy / '
        f'kanc_offset at init and live; no_decay; AdamW in every Muon scope ({", ".join(preds)})')


# --------------------------------------------------------------------------- (c) parallel blocks
def test_parallel_reference():
  par, cfg = build({**CTL, **PAR})
  ctl, _ = build(CTL)
  L = int(cfg.NetDef_NumLayers)
  assert n_params(par) == REF['ctl']['params'] - L * 256
  assert all(not hasattr(l, 'ln2') and l.parallel for l in par.transformer_layer)
  # every tensor of the parallel net is the serial net's (the norms draw no RNG)
  psd, csd = par.state_dict(), ctl.state_dict()
  assert set(csd) - set(psd) == {f'transformer_layer.{i}.ln2.scale' for i in range(L)} and not set(psd) - set(csd)
  assert all(torch.equal(v, csd[k]) for k, v in psd.items())
  make_live(par)
  g = torch.Generator().manual_seed(13)
  with torch.no_grad():
    for l in par.transformer_layer:
      l.ln1.scale.copy_(1.0 + 0.1 * torch.randn(256, generator=g))
  # (1) hooks: each layer's output == x + Attn(ln1 x) + FFN(ln1 x), written out from the layer's submodules
  rec = []
  hooks = [l.register_forward_hook(lambda m, a, kw, out: rec.append((m, a, kw, out)), with_kwargs=True)
           for l in par.transformer_layer]
  par.eval()
  with torch.no_grad():
    par(records(4), None)
  for h in hooks:
    h.remove()
  worst = 0.0
  with torch.no_grad():
    for m, a, kw, out in rec:
      x = a[0]
      out = out[0] if isinstance(out, tuple) else out
      n = m.ln1(x)
      prb = kw.get('piece_relation_bias', None)
      if m.tmix is not None:
        tb = m.tmix(n, kw.get('tpl_pos', None))
        prb = tb if prb is None else prb + tb
      att = m.attention(n, n, n, x, piece_relation_bias=prb, bt6_terms=kw.get('bt6_terms', None))
      ffn = m.mlp.linear2(torch.nn.functional.silu(m.mlp.linear1(n)) * m.mlp.linear3(n))
      ref = x + att + ffn
      worst = max(worst, float((ref - out).abs().max()) / max(1.0, float(out.abs().max())))
  assert len(rec) == L and worst < 1e-5, (len(rec), worst)
  # (2) with every attention output zeroed (and equal norm gains), parallel == serial exactly: serial reads
  #     FFN(ln2(x + 0)) = FFN(ln1 x)
  ctl2, _ = build(CTL)
  make_live(ctl2)
  with torch.no_grad():
    for l in ctl2.transformer_layer:
      l.attention.W_h.weight.zero_(); l.attention.W_h.bias.zero_()
  par2, _ = build({**CTL, **PAR})
  missing, unexpected = par2.load_state_dict(ctl2.state_dict(), strict=False)
  assert not missing and sorted(unexpected) == sorted(f'transformer_layer.{i}.ln2.scale' for i in range(L))
  n_eq = _eq_outputs(ctl2, par2, records(8))
  # (3) live: differs from the serial net with the same weights; trains (gradient on every tensor that gets one serially)
  ctl3, _ = build(CTL)
  make_live(ctl3)
  par3, _ = build({**CTL, **PAR})
  par3.load_state_dict(ctl3.state_dict(), strict=False)
  par3.eval(); ctl3.eval()
  with torch.no_grad():
    dd = float((par3(records(8), None)[0] - ctl3(records(8), None)[0]).abs().max())
  assert dd > 1e-3, dd
  par3.train()
  ret = par3(records(8), None)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  dead = [k for k, p in par3.named_parameters() if k.startswith('transformer_layer.') and (p.grad is None or float(p.grad.abs().sum()) == 0)]
  assert not dead, dead[:5]
  print(f'(c) ParallelBlocks 256x8: {n_params(par):,} params (control - {L} x 256 ln2 gains), every other tensor the '
        f'control\'s; all {L} layers == x + Attn(ln1 x) + FFN(ln1 x) (hooks, BT6 terms + templates, worst rel {worst:.1e}); '
        f'attention outputs zeroed: == the serial net on {n_eq} outputs exactly; live: policy differs by {dd:.3f} from '
        f'serial, every trunk tensor gets gradient')


def test_layernorm_scaling():
  lns, cfg = build({**CTL, **LNS})
  ctl, _ = build(CTL)
  L = int(cfg.NetDef_NumLayers)
  assert n_params(lns) == REF['ctl']['params'] and param_digest(lns) == param_digest(ctl)
  sc = [l.ln_out_scale for l in lns.transformer_layer]
  assert sc == [1.0 / math.sqrt(i + 1) for i in range(L)], sc
  make_live(lns)
  rec = []
  hooks = [l.register_forward_hook(lambda m, a, kw, out: rec.append((m, a, kw, out)), with_kwargs=True)
           for l in lns.transformer_layer]
  lns.eval()
  with torch.no_grad():
    lns(records(4), None)
  for h in hooks:
    h.remove()
  worst = 0.0
  with torch.no_grad():
    for m, a, kw, out in rec:
      x = a[0]
      out = out[0] if isinstance(out, tuple) else out
      s = m.ln_out_scale
      n = m.ln1(x) * s
      prb = kw.get('piece_relation_bias', None)
      if m.tmix is not None:
        tb = m.tmix(n, kw.get('tpl_pos', None))
        prb = tb if prb is None else prb + tb
      x1 = x + m.attention(n, n, n, x, piece_relation_bias=prb, bt6_terms=kw.get('bt6_terms', None))
      n2 = m.ln2(x1) * s
      ref = x1 + m.mlp.linear2(torch.nn.functional.silu(m.mlp.linear1(n2)) * m.mlp.linear3(n2))
      worst = max(worst, float((ref - out).abs().max()) / max(1.0, float(out.abs().max())))
  assert len(rec) == L and worst < 1e-5, worst
  make_live(ctl)
  ctl.eval()
  with torch.no_grad():
    dd = float((lns(records(8), None)[0] - ctl(records(8), None)[0]).abs().max())
  assert dd > 1e-3
  print(f'(c) LayerNormScaling 256x8: same {n_params(lns):,} params and init; ln_out_scale 1/sqrt(l+1) = '
        f'{sc[0]:.3f}..{sc[-1]:.3f}; every layer == the scaled-norm reference (worst rel {worst:.1e}); outputs differ from '
        f'the control by {dd:.3f} (with UseQKNorm the q / k scale cancels: it acts on V and the FFN input)')


# --------------------------------------------------------------------------- (c) softpick on the term layers
def test_softpick_core():
  from bt6_net import attention_core
  from dot_product_attention import Softpick
  g = torch.Generator().manual_seed(21)
  B, h, hd = 2, 4, 16
  L = torch.randn(B, h, 64, 64, generator=g) * 2
  L[0, 0, 0] = -torch.rand(64, generator=g) - 0.1                                        # attend-nowhere row
  door = torch.randn(B, h, 64, 64, generator=g) * 0.1
  gl = torch.randn(B, h, 64, 64, generator=g)
  v = torch.randn(B, h, 64, hd, generator=g)
  with torch.no_grad():
    out, H = attention_core(L, door, gl, v, custom=False, norm='softpick')
    Hr = L * (1 + door)
    ref = torch.matmul(Softpick()(Hr) * (2 * torch.sigmoid(gl)), v)
    sm, _ = attention_core(L, door, gl, v, custom=False)
  d = float((out - ref).abs().max())
  assert d < 1e-5 and float((sm - out).abs().max()) > 1e-2, d
  # custom backward == plain autograd of the same statements
  grads = []
  for custom in (True, False):
    ts = [t.clone().requires_grad_(True) for t in (L, door, gl, v)]
    o, Hh = attention_core(*ts, custom=custom, norm='softpick')
    (o.square().sum() + 0.1 * Hh.square().sum()).backward()
    grads.append([t.grad for t in ts])
  gd = max(float((a - b).abs().max()) / max(1e-6, float(b.abs().max())) for a, b in zip(*grads))
  assert gd < 1e-4, gd
  print(f'(c) attention_core softpick == Softpick module reference (max |diff| {d:.1e}), differs from softmax; custom '
        f'backward == autograd on L, door, gate, V (worst rel {gd:.1e})')


def test_softpick_in_net():
  import bt6_net
  for name, over in ARMS.items():
    ctl, _ = build(over)
    sp, cfg = build({**over, **SP})
    assert n_params(sp) == n_params(ctl) and param_digest(sp) == param_digest(ctl)
    n_terms = sum(1 for l in sp.transformer_layer if getattr(l.attention, 'bt6t', None) is not None)
    assert n_terms == int(cfg.NetDef_NumLayers)
    calls = []
    orig = bt6_net._normalize
    bt6_net._normalize = lambda H, wide, norm: (calls.append(norm), orig(H, wide, norm))[1]
    try:
      sp.eval(); ctl.eval()
      with torch.no_grad():
        a = sp(records(8), None)
      n_sp = calls.count('softpick')
      calls.clear()
      with torch.no_grad():
        b = ctl(records(8), None)
      n_sm = calls.count('softmax')
    finally:
      bt6_net._normalize = orig
    assert n_sp == n_terms and n_sm == n_terms, (n_sp, n_sm, n_terms)
    dp, dv = float((a[0] - b[0]).abs().max()), float((a[1] - b[1]).abs().max())
    assert dp > 1e-3 and dv > 1e-5, (dp, dv)
    # training: the custom autograd function path, finite, gradient to the trunk
    sp.train()
    ret = sp(records(8), None)
    (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
    gq = sp.transformer_layer[0].attention.qkv.weight.grad
    assert gq is not None and bool(torch.isfinite(gq).all()) and float(gq.abs().sum()) > 0
    print(f'(c) {name}+softpick: same params / init; all {n_terms} term layers normalise with softpick '
          f'(control: softmax); policy max |diff| {dp:.3f}, value {dv:.2e} vs softmax; train step finite')


# --------------------------------------------------------------------------- (d) ONNX
def _onnx_available():
  try:
    import onnx_ir  # noqa: F401  (torch 2.10's exporter needs it)
    import onnxruntime  # noqa: F401
    return True
  except ImportError:
    return False


def test_onnx():
  sq = records(8)
  for tag, over in (('kanc+offset', {**KANC, **KOB}), ('par', PAR), ('lns', LNS), ('softpick', SP), ('dinit', DINIT)):
    net, _ = build({**CTL, **over})
    make_live(net)
    net.eval()
    w, n_cmp, ref, ops = _export_and_compare(net, tag, sq)
    capped = copy.deepcopy(net)
    quiet(capped.move_tokens.set_export_max, 80)
    w80, n80, _, _ = _export_and_compare(capped.eval(), tag + '80', sq, ref_out=ref)
    print(f'(d) 256x8+{tag}: ONNX FP32 == torch on {n_cmp} outputs (worst rel {w:.1e}); move tokens capped at 80: '
          f'{n80} outputs (worst rel {w80:.1e}), policy / value == uncapped')


def test_save_model_m80():
  import shutil, tempfile
  import numpy as np
  import onnxruntime as ort
  from save_model import save_model
  for tag, over in (('kanc', {**KANC, **KOB}), ('par', PAR), ('softpick', SP)):
    net, cfg = build({**CTL, **over})
    make_live(net)
    d = tempfile.mkdtemp(prefix='r2_save_')
    old = os.environ.get('CERES_MT_EXPORT_MAX')
    os.environ['CERES_MT_EXPORT_MAX'] = '80'
    try:
      os.makedirs(os.path.join(d, 'nets'))
      _, log = quiet(save_model, 'r2_' + tag, d, cfg, net, {}, '0', True)
      onnx_files = [f for f in os.listdir(os.path.join(d, 'nets')) if f.endswith('.onnx')]
      assert onnx_files, 'save_model wrote no .onnx:\n' + '\n'.join(l for l in log.splitlines() if 'arn' in l or 'rror' in l)
      assert 'MT_EXPORT_MAX=80' in log
      sess = ort.InferenceSession(os.path.join(d, 'nets', onnx_files[0]), providers=['CPUExecutionProvider'])
      inp = sess.get_inputs()[0]
      x = records(8).numpy().astype(np.float16 if 'float16' in inp.type else np.float32)
      outs = sess.run(None, {inp.name: x})
      assert all(np.isfinite(o.astype(np.float32)).all() for o in outs if o.dtype.kind == 'f')
      net.eval()
      with torch.no_grad():
        v = net(records(8), None)[1].float().numpy()
      names = [o.name for o in sess.get_outputs()]
      dv = float(np.abs(outs[names.index('value')].astype(np.float32) - v).max())
      assert dv < 0.1, dv
      print(f'(d) save_model {tag} with CERES_MT_EXPORT_MAX=80: {onnx_files[0]} ({inp.type}) runs in onnxruntime, value '
            f'vs torch FP32 max |diff| {dv:.1e}')
    finally:
      if old is None:
        os.environ.pop('CERES_MT_EXPORT_MAX', None)
      else:
        os.environ['CERES_MT_EXPORT_MAX'] = old
      shutil.rmtree(d, ignore_errors=True)


def test_served_export_refusals():
  from bt6_terms_export import _refuse_unexported_blocks
  for tag, over, needle in (('kanc', KANC, 'MoveTokenKingState'), ('kob', KOB, 'MoveTokenKingState'),
                            ('par', PAR, 'ParallelBlocks'), ('lns', LNS, 'LayerNormScaling'),
                            ('softpick', SP, 'softpick')):
    net, _ = build({**CTL, **over})
    try:
      _refuse_unexported_blocks(net, 'export_served_flat')
    except NotImplementedError as e:
      assert needle in str(e), (tag, str(e))
    else:
      raise AssertionError(f'served export not refused: {tag}')
  _refuse_unexported_blocks(build({**CTL, **DINIT})[0], 'export_served_flat')    # init only: served as usual
  print('(e) the kernel-form served export (bt6_terms_export) refuses kanc / offset bias / ParallelBlocks / '
        'LayerNormScaling / softpick; ResidualOutScale (init only) passes')


# --------------------------------------------------------------------------- (e) refusals
# a net without the decoder: no decoder-only optimizer keys (None = key removed)
NOMT_OPT = {'MuonAdamWScope': 'all-non-trunk', 'LossMoveTokenValueOrderMultiplier': None, 'MoveTokenValueOrderTopK': None,
            'PolicyPLWeight': None, 'PolicyPLTopK': None}


def _config_opt(net_full, opt_over):
  """test_ffn_moe._config with optimizer overrides (a net without the decoder needs another Muon scope)."""
  import json, shutil, tempfile
  from config import Configuration
  from test_ffn_moe import VDEEP_OPT, VDEEP_DATA, EXEC_CPU
  d = tempfile.mkdtemp(prefix='r2_cfg_')
  try:
    opt = {k: x for k, x in {**VDEEP_OPT, **opt_over}.items() if x is not None or k not in opt_over}
    for suf, obj in (('net', net_full), ('opt', opt), ('data', VDEEP_DATA), ('exec', EXEC_CPU),
                     ('monitoring', {})):
      with open(os.path.join(d, f'moe_test_ceres_{suf}.json'), 'w') as f:
        json.dump(obj, f)
    return quiet(Configuration, d, 'moe_test')[0]
  finally:
    shutil.rmtree(d, ignore_errors=True)


def test_refusals():
  v = lambda over: {**VDEEP_NET, **over}
  nbt = {'NBTInnerLayers': 2, 'NBTWidthDivisor': 2, 'NBTInnerHeads': 8, 'NBTInnerPreNorm': True}
  nomt = {k: x for k, x in _plain_net({}).items() if not k.startswith('MoveToken')}
  nomt['UseMoveTokens'] = False
  notpl = lambda over: {**{k: x for k, x in _plain_net({}).items() if not k.startswith('AttnTemplate')}, **over}
  bt6h_nonnative = {**{k: x for k, x in VDEEP_NET.items() if not k.startswith('AttnTemplate') and k != 'BT6TermsLayers'},
                    'NBTInnerLayers': 2, 'NBTWidthDivisor': 2, 'NBTInnerHeads': 8, 'NBTInnerPreNorm': True,
                    'BT6NativeLayers': False}
  cases = [
    (v({'MoveTokenKingState': 1}), 'MoveTokenKingState', 'true or false'),
    (v({'MoveTokenKingOffsetBias': 'yes'}), 'MoveTokenKingOffsetBias', 'true or false'),
    (v({'ParallelBlocks': 1}), 'ParallelBlocks', 'true or false'),
    (v({'LayerNormScaling': 0}), 'LayerNormScaling', 'true or false'),
    (v({'ResidualOutScale': 0}), 'ResidualOutScale', '(0, 1]'),
    (v({'ResidualOutScale': 1.5}), 'ResidualOutScale', '(0, 1]'),
    (v({'ResidualOutScale': 'depth'}), 'ResidualOutScale', '(0, 1]'),
    ({**nomt, **KANC}, 'MoveTokenKingState', 'UseMoveTokens'),
    ({**nomt, **KOB}, 'MoveTokenKingOffsetBias', 'UseMoveTokens'),
    (_plain_net({**nbt, **PAR}), 'ParallelBlocks', 'NBTInnerLayers 0'),
    (_plain_net({**nbt, **DINIT}), 'ResidualOutScale', 'NBTInnerLayers 0'),
    (_plain_net({**nbt, **LNS}), 'LayerNormScaling', 'NBTInnerLayers 0'),
    (_plain_net({'LoopCount': 2, **PAR}), 'ParallelBlocks', 'LoopCount 1'),
    (_plain_net({'LoopCount': 2, **LNS}), 'LayerNormScaling', 'LoopCount 1'),
    (notpl({'PreNorm': False, **PAR}), 'ParallelBlocks', 'PreNorm'),
    (notpl({'PreNorm': False, **LNS}), 'LayerNormScaling', 'PreNorm'),
    (_plain_net({'DeepNorm': True, **DINIT}), 'ResidualOutScale', 'DeepNorm'),
    (_plain_net({'LoRARankDivisor': 4, **PAR}), 'ParallelBlocks', 'LoRA'),
    (_plain_net({'FFNMoEExperts': 4, **PAR}), 'ParallelBlocks', 'FFNMoEExperts'),
    (_plain_net({'FFNMoEExperts': 4, **DINIT}), 'ResidualOutScale', 'FFNMoEExperts'),
    (_plain_net({'TSBConfig': {'Enabled': True, 'FFNMultiplier': 1, 'GateBiasInit': -4, 'GateMLPHiddenDivisor': 8}, **PAR}),
     'ParallelBlocks', 'TSBConfig'),
    (_plain_net({'FFNUseGlobalEveryNLayers': 2, **PAR}), 'ParallelBlocks', 'FFNUseGlobalEveryNLayers'),
    (v({'BT6FusedAttention': True, **SP}), 'AttentionNorm softpick', 'BT6FusedAttention'),
    ({**bt6h_nonnative, **SP}, 'AttentionNorm softpick', 'BT6Layer'),
  ]
  n_own = n_early = 0
  for net_full, key, needle in cases:
    try:
      _config_opt(net_full, NOMT_OPT if not net_full.get('UseMoveTokens', False) else {})
    except ValueError as e:
      if str(e).startswith(key) and needle in str(e):
        n_own += 1
      else:
        n_early += 1
        print(f'    {key} / {needle}: refused by an earlier check: {str(e)[:110]}')
    else:
      raise AssertionError(f'not refused: {key} / {needle}')
  # the bases alone are accepted (so the refusals above come from the new checks or a named earlier one)
  for base in (_plain_net(nbt), _plain_net({'LoopCount': 2}), notpl({'PreNorm': False}), nomt,
               _plain_net({'FFNUseGlobalEveryNLayers': 2}), _plain_net({'DeepNorm': True}), bt6h_nonnative):
    _config_opt(base, NOMT_OPT if not base.get('UseMoveTokens', False) else {})
  _config(v({**KANC, **KOB, **PAR, **LNS, **DINIT, **SP}))
  print(f'(e) {n_own + n_early} combinations refused ({n_own} by the new checks): key types, ResidualOutScale range, kanc '
        f'without the decoder, NBT / LoopCount / post-norm / DeepNorm / LoRA / FFN MoE / TSB / FFN-global trunks, '
        f'softpick with BT6FusedAttention or BT6Layer inner layers; all keys together on vdeep accepted')


if __name__ == '__main__':
  no_onnx = '--no-onnx' in sys.argv
  test_controls_unchanged()
  test_kanc_zero_init()
  test_dinit_tensors()
  test_kanc_semantics()
  test_kanc_live_and_gradients()
  test_parallel_reference()
  test_layernorm_scaling()
  test_softpick_core()
  test_softpick_in_net()
  test_served_export_refusals()
  test_refusals()
  if no_onnx or not _onnx_available():
    print('(d) ONNX tests SKIPPED (' + ('--no-onnx' if no_onnx else 'onnx_ir / onnxruntime not installed') + ')')
  else:
    test_onnx()
    test_save_model_m80()
  print('ALL OK')
