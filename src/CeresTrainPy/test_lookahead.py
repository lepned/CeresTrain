"""One-move lookahead in the graph (lookahead.py; config Lookahead / LookaheadK / LookaheadLayers / LookaheadDim /
LookaheadToValue). CPU only, FP32.

  (a) the flat-BT6 configs pz2_ctl (256 x 8) and pz2_vdeep (256 x 24) without the keys build with the parameter count,
      initial-parameter digest and outputs of the code before the lookahead existed (the numbers recorded for
      test_side_registers from that code); Lookahead false is identical
  (b) zero-init: the arms keep every control tensor (same RNG stream); with the control's tensors loaded (made live
      first) their outputs == the control's exactly, eval and train mode (full width and LookaheadDim 128)
  (c) candidate selection == the decoder's top-K valid moves (independent reference); the afterstate == an explicit
      per-candidate construction; live: outputs change, only the K candidates' logits move, gradients reach every new
      tensor; at init the zero-init policy weight / value inject get gradient; weight-decay and Muon partitions
  (d) ONNX export of the 256 x 8 arm: onnxruntime == torch (FP32), also with the move tokens capped at 80, and the real
      save_model path with CERES_MT_EXPORT_MAX=80; added ops = 1 TopK + 2 ScatterElements, no NonZero / Loop / If
  (e) config refusals
  cost: extra MACs per position (FLOP counter on the real forward) for the arms in the report

  python test_lookahead.py            (d) needs onnx / onnxruntime (and onnx_ir for the exporter)
"""
import copy
import os
import sys

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_ffn_moe import (VDEEP_NET, build, n_params, param_digest, make_live, output_digest, records, quiet,
                          _export_and_compare, _config, _plain_net, _close)
from test_side_registers import REF, CTL, sha_outputs, _muon_preds

ARMS = {'ctl': CTL, 'vdeep': {}}
LA4 = {'Lookahead': True, 'LookaheadK': 4, 'LookaheadLayers': 4}
LA4S = {**LA4, 'LookaheadDim': 128}


def _new_keys(sd):
  return [k for k in sd if k.startswith('lookahead.')]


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
    net0, _ = build({**over, 'Lookahead': False})
    assert n_params(net0) == ref['params'] and param_digest(net0) == param_digest(build(over)[0])
    assert sha_outputs(net0) == s0
    print(f'(a) {name}: {ref["params"]:,} params, parameter digest, live output digest '
          f'{"and exact output sha (init " + s0 + ", live " + s1 + ")" if exact else "(sha check is Windows-only)"} '
          f'== pre-change code; Lookahead false identical')


# --------------------------------------------------------------------------- (b) zero-init identity
def test_zero_init_identity():
  counts = {}
  for name, over in ARMS.items():
    for tag, la in (('la4', LA4), ('la4s', LA4S)):
      ctl, _ = build(over)
      arm, cfg = build({**over, **la})
      csd, asd = ctl.state_dict(), arm.state_dict()
      new = _new_keys(asd)
      assert sorted(set(asd) - set(csd)) == sorted(new) and not (set(csd) - set(asd)), name
      for k, v in csd.items():
        assert torch.equal(v, asd[k]), (name, k)
      n_new = n_params(arm) - REF[name]['params']
      assert n_new == sum(p.numel() for p in arm.lookahead.parameters())
      counts[f'{name}+{tag}'] = (n_params(arm), n_new)
      arm2, _ = build({**over, **la}, seed=778)
      assert not torch.equal(arm2.lookahead.e_empty, arm.lookahead.e_empty)   # the init follows the run seed
      make_live(ctl)
      missing, unexpected = arm.load_state_dict(ctl.state_dict(), strict=False)
      assert sorted(missing) == sorted(new) and not unexpected, (missing, unexpected)
      assert sha_outputs(arm) == sha_outputs(ctl), (name, tag)
      sq = records(8)
      n_eq = 0
      for mode in ('eval', 'train'):
        outs = []
        for net in (ctl, arm):
          net.train(mode == 'train')
          torch.manual_seed(5)
          with torch.no_grad():
            outs.append(net(sq, None))
        for i, (a, b) in enumerate(zip(*outs)):
          if torch.is_tensor(a):
            assert torch.equal(a, b), (name, tag, mode, i)
            n_eq += 1
      print(f'(b) {name}+{tag}: {n_params(arm):,} params (= {REF[name]["params"]:,} + {n_new:,}); all {len(csd)} control '
            f'tensors identical at init; with the live control loaded, {n_eq} outputs (eval + train) bit-identical')
  return counts


# --------------------------------------------------------------------------- (c) selection, afterstate, live, gradients
def _decoder_out(arm, sq):
  """The decoder's outputs exactly as the net's forward feeds the lookahead (hook on the lookahead's inputs)."""
  got = {}
  h = arm.lookahead.register_forward_hook(lambda m, inp, out: got.update(inp=inp, out=out))
  try:
    with torch.no_grad():
      ret = arm(sq, None)
  finally:
    h.remove()
  return got['inp'], got['out'], ret


def test_selection_and_afterstate():
  from lc0_moves_1858 import FROM_1858, TO_1858
  arm, _ = build({**CTL, **LA4})
  make_live(arm)
  arm.eval()
  sq = records(8)
  (flow, pol, sel, valid, xo), _, _ = _decoder_out(arm, sq)
  la = arm.lookahead
  idx, c_valid, _ = la.select(pol, sel, valid)
  n_checked = 0
  for b in range(pol.shape[0]):
    tok_pairs = {int(p) for p, v in zip(sel[b], valid[b]) if bool(v)}
    moves = [i for i in range(1858) if FROM_1858[i] * 64 + TO_1858[i] in tok_pairs]
    ref = sorted(moves, key=lambda i: -float(pol[b, i]))[:la.k]
    got = [int(i) for i, v in zip(idx[b], c_valid[b]) if bool(v)]
    assert got == ref, (b, got, ref)
    n_checked += len(ref)
  # afterstate built square by square (explicit edit), through the light trunk: == the module's policy add
  with torch.no_grad():
    h = la.in_proj(la.in_norm(flow))
    pol_add = la(flow, pol, sel, valid, xo)[0]
    b = 0
    kids = []
    for k in range(la.k):
      i = int(idx[b, k]); f, t = FROM_1858[i], TO_1858[i]
      x = h[b].clone()
      x[f] = la.e_empty + la.from_proj(h[b, f])
      x[t] = la.e_arrive + la.arrive_proj(h[b, f]) + la.e_promo[int(la.mv_slot[i])]
      tok = [m for m in range(sel.shape[1]) if int(sel[b, m]) == f * 64 + t][0]
      kids.append(x + la.move_proj(xo[b, tok]))
    x = torch.stack(kids)
    for layer in la.layers:
      x = layer(x)
    s = la.score_out(torch.nn.functional.silu(la.score_hidden(la.out_norm(x).mean(1)))).squeeze(-1)
    ref_add = torch.zeros(1858)
    for k in range(la.k):
      ref_add[int(idx[b, k])] = float(la.policy_w) * float(s[k]) * float(c_valid[b, k])
    d = float((pol_add[b] - ref_add).abs().max())
    assert d < 1e-4, d
  print(f'(c) selection == the decoder top-{la.k} valid moves by its own logits on all 8 positions ({n_checked} '
        f'candidates, independent loop); explicit square-by-square afterstates through the light trunk == the module policy add '
        f'(max |diff| {d:.1e})')


def test_live_and_gradients():
  from wd_partition import partition_weight_decay
  arm, cfg = build({**CTL, **LA4})
  sq = records(8)
  arm.train()
  torch.manual_seed(5)
  ret = arm(sq, None)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  la = arm.lookahead
  assert float(la.policy_w.grad.abs().sum()) > 0 and float(la.value_inject.weight.grad.abs().sum()) > 0
  arm.zero_grad(set_to_none=True)
  ref_pol, ref_val = ret[0].detach().clone(), ret[1].detach().clone()
  g = torch.Generator().manual_seed(11)
  with torch.no_grad():
    for k, p in arm.named_parameters():
      if k.startswith('lookahead.') and float(p.abs().max()) == 0.0:
        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
  torch.manual_seed(5)
  ret = arm(sq, None)
  dp, dv = float((ret[0] - ref_pol).abs().max()), float((ret[1] - ref_val).abs().max())
  assert dp > 1e-3 and dv > 1e-3, (dp, dv)
  changed = (ret[0] - ref_pol).abs() > 0
  assert int(changed.sum(dim=1).max()) <= la.k, int(changed.sum(dim=1).max())
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  new = [(k, p) for k, p in arm.named_parameters() if k.startswith('lookahead.')]
  dead = [k for k, p in new if p.grad is None or float(p.grad.abs().sum()) == 0.0]
  assert not dead, dead
  print(f'(c) 256x8+la4 live: policy max |diff| {dp:.3f} (at most {la.k} logits per position move), value {dv:.3f}; '
        f'gradient on all {len(new)} new tensors; at init on policy_w and the value inject')
  decay, no_decay = partition_weight_decay(arm)
  for k in ('lookahead.e_empty', 'lookahead.e_arrive', 'lookahead.e_promo', 'lookahead.policy_w',
            'lookahead.in_norm.scale', 'lookahead.layers.0.ln1.scale'):
    assert k in no_decay, k
  for k in ('lookahead.in_proj.weight', 'lookahead.move_proj.weight', 'lookahead.layers.0.attention.qkv.weight',
            'lookahead.layers.3.mlp.linear2.weight', 'lookahead.value_inject.weight', 'lookahead.score_out.weight'):
    assert k in decay, k
  preds = _muon_preds()
  pd = dict(arm.named_parameters())
  lay2d = [k for k in pd if k.startswith('lookahead.layers.') and pd[k].ndim == 2]
  rest2d = [k for k in pd if k.startswith('lookahead.') and not k.startswith('lookahead.layers.') and pd[k].ndim == 2]
  for scope in ('all-non-trunk', 'all-non-trunk+decoder', 'final-only'):
    use = preds[scope]
    assert lay2d and all(use(k, pd[k]) for k in lay2d), scope
    assert not any(use(k, pd[k]) for k in rest2d), scope
    assert not use('lookahead.policy_w', pd['lookahead.policy_w'])
  print(f'(c) weight-decay partition complete (raw vectors / policy_w / norms no_decay, Linears decay); Muon scopes: the '
        f'{len(lay2d)} light-trunk matrices in Muon, the {len(rest2d)} afterstate / score / inject matrices AdamW')


# --------------------------------------------------------------------------- (d) ONNX
def test_onnx():
  arm, _ = build({**CTL, **LA4})
  make_live(arm)
  arm.eval()
  sq = records(8)
  w, n_cmp, ref, ops = _export_and_compare(arm, 'la96', sq)
  ctl, _ = build(CTL)
  ctl.eval()
  _, _, _, ops_c = _export_and_compare(ctl, 'ctl', sq)
  added = {op: ops.count(op) - ops_c.count(op) for op in sorted(set(ops) | set(ops_c)) if ops.count(op) != ops_c.count(op)}
  for op in ('NonZero', 'ScatterND', 'Loop', 'If', 'Einsum'):
    assert ops.count(op) == ops_c.count(op), (op, ops.count(op), ops_c.count(op))
  assert ops.count('TopK') == ops_c.count('TopK') + 1, (ops.count('TopK'), ops_c.count('TopK'))
  print(f'(d) 256x8+la4 ONNX FP32 == torch on {n_cmp} outputs, worst rel diff {w:.1e}; ops added vs control: {added}')
  capped = copy.deepcopy(arm)
  quiet(capped.move_tokens.set_export_max, 80)
  w80, n_cmp, _, _ = _export_and_compare(capped.eval(), 'la80', sq, ref_out=ref)
  print(f'(d) same net, move tokens capped at 80: ONNX == torch on {n_cmp} outputs, worst rel diff {w80:.1e}; policy / '
        f'value == the uncapped net')


def test_save_model_m80():
  import shutil, tempfile
  import numpy as np
  import onnxruntime as ort
  from save_model import save_model
  for tag, la in (('la4', LA4), ('la4s', LA4S)):
    net, cfg = build({**CTL, **la})
    make_live(net)
    d = tempfile.mkdtemp(prefix='la_save_')
    old = os.environ.get('CERES_MT_EXPORT_MAX')
    os.environ['CERES_MT_EXPORT_MAX'] = '80'
    try:
      os.makedirs(os.path.join(d, 'nets'))
      _, log = quiet(save_model, f'{tag}_m80', d, cfg, net, {}, '0', True)
      onnx_files = [f for f in os.listdir(os.path.join(d, 'nets')) if f.endswith('.onnx')]
      assert onnx_files, 'save_model wrote no .onnx:\n' + '\n'.join(l for l in log.splitlines() if 'arn' in l or 'rror' in l)
      assert 'MT_EXPORT_MAX=80' in log
      sess = ort.InferenceSession(os.path.join(d, 'nets', onnx_files[0]), providers=['CPUExecutionProvider'])
      inp = sess.get_inputs()[0]
      sq = records(8).numpy().astype(np.float16 if 'float16' in inp.type else np.float32)
      outs = sess.run(None, {inp.name: sq})
      assert all(np.isfinite(o.astype(np.float32)).all() for o in outs if o.dtype.kind == 'f')
      net.eval()
      with torch.no_grad():
        r = net(records(8), None)
      names = [o.name for o in sess.get_outputs()]
      dv = float(np.abs(outs[names.index('value')].astype(np.float32) - r[1].float().numpy()).max())
      assert dv < 0.1, dv
      # policy: same top move as torch FP32 on every position
      po = outs[names.index('policy')].astype(np.float32)
      same_top = int((po.argmax(1) == r[0].float().numpy().argmax(1)).sum())
      print(f'(d) {tag}: save_model with CERES_MT_EXPORT_MAX=80: {onnx_files[0]} ({inp.type}) runs in onnxruntime, value '
            f'vs torch FP32 max |diff| {dv:.1e}, top policy move equal on {same_top}/8')
    finally:
      if old is None:
        os.environ.pop('CERES_MT_EXPORT_MAX', None)
      else:
        os.environ['CERES_MT_EXPORT_MAX'] = old
      shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- (e) refusals
def test_refusals():
  v = lambda over: {**VDEEP_NET, **over}
  nbt = {'NBTInnerLayers': 2, 'NBTWidthDivisor': 2, 'NBTInnerHeads': 8, 'NBTInnerPreNorm': True}
  cases = [
    (v({'LookaheadK': 4}), 'LookaheadK set but Lookahead is false', None),
    (v({'Lookahead': False, 'LookaheadDim': 128}), 'LookaheadDim set but Lookahead is false', None),
    (v({'LookaheadToValue': True}), 'LookaheadToValue set but Lookahead is false', None),
    (v({'LookaheadLayers': 2}), 'LookaheadLayers set but Lookahead is false', None),
    (v({'Lookahead': 1}), 'true or false', None),
    (v({'Lookahead': True, 'LookaheadK': 0}), '[1, 32]', None),
    (v({'Lookahead': True, 'LookaheadK': 33}), '[1, 32]', None),
    (v({'Lookahead': True, 'LookaheadK': 2.0}), 'integer', None),
    (v({'Lookahead': True, 'LookaheadLayers': 0}), '[1, 12]', None),
    (v({'Lookahead': True, 'LookaheadLayers': 13}), '[1, 12]', None),
    (v({'Lookahead': True, 'LookaheadDim': -32}), '>= 0', None),
    (v({'Lookahead': True, 'LookaheadDim': 100}), 'multiple of the head width', None),
    (v({'Lookahead': True, 'LookaheadToValue': 1}), 'true or false', None),
    (v({'Lookahead': True, 'MoveTokenMax': 4, 'LookaheadK': 8}), 'MoveTokenMax', None),
    ({**{k: x for k, x in VDEEP_NET.items() if not k.startswith('MoveToken')}, 'UseMoveTokens': False, 'Lookahead': True},
     'needs the move-token decoder', 'UseMoveTokens is off'),
    (v({'Lookahead': True, 'ValueHeadFry': True}), 'ValueHeadFry', None),
    (v({'Lookahead': True, 'PolicyHeadFry': True}), 'PolicyHeadFry', 'PolicyHeadFry'),
    (v({'Lookahead': True, 'LoRARankDivisor': 4}), 'LoRA', None),
    (_plain_net({'LoopCount': 2, 'Lookahead': True}), 'LoopCount 1', None),
    (_plain_net({**nbt, 'Lookahead': True}), 'NBTInnerLayers 0', None),
    (_plain_net({'FryInput': True, 'Lookahead': True}), 'FryInput', None),
    (_plain_net({'TrainOn4BoardSequences': True, 'Lookahead': True}), 'TrainOn4BoardSequences', 'ValueHLGaussServe: TrainOn4BoardSequences'),
    ({**{k: x for k, x in VDEEP_NET.items() if not k.startswith('AttnTemplate')}, 'BT6NativeLayers': False, 'Lookahead': True},
     'BT6NativeLayers', 'BT6Hybrid: a flat trunk'),
  ]
  n_own = n_early = 0
  for net_full, needle, alt in cases:
    try:
      _config(net_full)
    except ValueError as e:
      if str(e).startswith('Lookahead') and needle in str(e):
        n_own += 1
      elif alt is not None and alt in str(e):
        n_early += 1
        print(f'    {needle}: refused by an earlier check: {str(e)[:100]}')
      else:
        raise AssertionError((needle, str(e)))
    else:
      raise AssertionError(f'not refused: {needle}')
  _config(_plain_net({'LoopCount': 2}))
  _config(_plain_net(nbt))
  _config(_plain_net({'Lookahead': True}))     # a plain (non-BT6) encoder trunk with the decoder is accepted
  _config(v(LA4S))
  print(f'(e) {n_own + n_early} combinations refused ({n_own} by the Lookahead checks): stray keys with Lookahead false, '
        f'types / ranges of K, layers, dim (head-width multiple), K > MoveTokenMax, no decoder, ValueHeadFry, '
        f'PolicyHeadFry, LoRA, LoopCount, NBT, FryInput, TrainOn4BoardSequences, BT6 without native layers')


# --------------------------------------------------------------------------- cost (informational)
def cost_table():
  from torch.utils.flop_counter import FlopCounterMode
  from lookahead import lookahead_macs
  rows = []
  for name, over in ARMS.items():
    base, cfg = build(over)
    base.eval()
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
      base(records(1), None)
    tot = fc.get_total_flops() / 2
    _fcd = {k: sum(d.values()) / 2 for k, d in fc.get_flop_counts().items()}
    # main trunk = the whole control forward minus the decoder and the heads (embedding + trunk layers + BT6 terms)
    trunk = tot - sum(v for k, v in _fcd.items() if k.count('.') == 1 and not k.endswith('embedding_layer'))
    L = int(cfg.NetDef_NumLayers)
    for tag, la in (('D256 K4 L4', LA4), ('D128 K4 L4', LA4S), ('D128 K2 L2', {**LA4S, 'LookaheadK': 2, 'LookaheadLayers': 2})):
      arm, _ = build({**over, **la})
      arm.eval()
      fa = FlopCounterMode(display=False)
      with torch.no_grad(), fa:
        arm(records(1), None)
      la_m = sum(v for k, d in fa.get_flop_counts().items() if k.endswith('lookahead') and k.count('.') <= 1 for v in d.values()) / 2
      est = lookahead_macs(int(la.get('LookaheadDim', 256)), la['LookaheadK'], la['LookaheadLayers'])
      rows.append((name, tag, la_m, est, 100 * la_m / trunk, 100 * la_m / tot, la['LookaheadLayers'], L, n_params(arm) - n_params(base)))
    print(f'cost {name}: main trunk (embedding + layers) {trunk / 1e6:.0f}M MACs, decoder {_fcd.get("CeresNet.move_tokens", 0) / 1e6:.0f}M, '
          f'whole net {tot / 1e6:.0f}M MACs per position (FLOP counter, CPU forward, batch 1)')
  for r in rows:
    print(f'cost {r[0]:5s} {r[1]}: +{r[2] / 1e6:.0f}M MACs/position (formula {r[3] / 1e6:.0f}M) = {r[4]:.0f}% of the main trunk, '
          f'{r[5]:.0f}% of the whole net; +{r[6]} sequential layers on {r[7]}; +{r[8]:,} params')


if __name__ == '__main__':
  test_controls_unchanged()
  test_zero_init_identity()
  test_selection_and_afterstate()
  test_live_and_gradients()
  test_refusals()
  if '--no-onnx' not in sys.argv:
    test_onnx()
    test_save_model_m80()
  cost_table()
  print('ALL OK')
