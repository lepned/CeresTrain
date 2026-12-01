"""Side registers (side_registers.py; config SideRegisters / SideRegisterLayers / SideRegisterDim / SideRegisterToValue).
CPU only, FP32.

  (a) the flat-BT6 configs pzc256x8d2_ctl (256 x 8) and pzc256x8d2_vdeep (256 x 24) without the keys build with the
      parameter count, initial-parameter digest and outputs of the code before side registers existed (recorded
      2026-11-28 from that code); SideRegisters 0 is identical
  (b) zero-init: the SideRegisters 8 arm keeps every control tensor (same RNG stream); with the control's tensors
      loaded (made live first) its outputs == the control's exactly, eval and train mode
  (c) the folded block == the textbook cross-attention; with the zero-init tensors made live the outputs change and
      gradients reach every new tensor; at init the zero-init write / value injects get gradient; weight-decay and
      Muon partitions (the trainer's own predicate code)
  (d) ONNX export of the 256 x 8 arm: onnxruntime == torch (FP32), also with the move tokens capped at 80, and the real
      save_model path with CERES_MT_EXPORT_MAX=80; no data-dependent ops added
  (e) config refusals

  python test_side_registers.py
"""
import copy
import hashlib
import os
import sys
import textwrap

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_ffn_moe import (VDEEP_NET, VDEEP_OPT, build, n_params, param_digest, make_live, output_digest, records, quiet,
                          _export_and_compare, _config, _plain_net, _close)

CTL = {'NumLayers': 8, 'BT6TermsLayers': list(range(8)), 'BT6EdgeSites': [1, 3, 5]}
SR8 = {'SideRegisters': 8}

# Recorded 2026-11-28 from the code BEFORE side registers existed (test_ffn_moe.build, torch seed 777, CPU FP32,
# 8 fallback FENs). sha = sha256 of the eval outputs' float32 bytes (exact; recorded on Windows, torch 2.10 CPU).
REF = {
  'ctl': dict(params=9_780_291, digest=47702781.04868401, sha_init='b2a8243eb3dec4db', sha_live='b7ec2dfcbf048997',
              live=[(-435548.3492647206, 435578.9279595049), (-26.915239810943604, 26.915239810943604),
                    (0.07739494368433952, 0.13300766423344612), (0.07739494368433952, 0.13300766423344612),
                    (-26.915239810943604, 26.915239810943604), (-0.07535311952233315, 0.296086672693491),
                    (0.15452596172690392, 0.15452596172690392), (-0.27237823605537415, 0.294503103941679),
                    (0.07739494368433952, 0.13300766423344612), (0.07739494368433952, 0.13300766423344612),
                    (0.07739494368433952, 0.13300766423344612)]),
  'vdeep': dict(params=20_846_275, digest=220789626.04606596, sha_init='242f531d0365531a', sha_live='8f15b66dbe963046',
                live=[(-435558.3830104291, 435570.03147148644), (-27.133519887924194, 27.133519887924194),
                      (-0.8056958056986332, 0.8056958056986332), (-0.8056958056986332, 0.8056958056986332),
                      (-27.133519887924194, 27.133519887924194), (-0.0942307859659195, 0.26092464476823807),
                      (-0.1277237944304943, 0.23536933586001396), (0.24960722029209137, 0.24960722029209137),
                      (-0.8056958056986332, 0.8056958056986332), (-0.8056958056986332, 0.8056958056986332),
                      (-0.8056958056986332, 0.8056958056986332)]),
}
ARMS = {'ctl': CTL, 'vdeep': {}}


def sr_params(L, D=256, rdim=256, R=8, hm=4, to_value=True):
  """Expected new parameters: per block 4 norms + read (q, k, v, o) + FFN (2x) + write (q, k, v, o); the initial
  registers; the final-register norm and the flattened [R d_r -> 64 hm] value inject (value2 / training-only HL-Gauss
  heads are off in these configs: ValueHLGaussServe, LossValue2Multiplier 0)."""
  block = (D + 3 * rdim) + (2 * rdim * rdim + 2 * D * rdim) + 2 * rdim * 2 * rdim + (2 * rdim * rdim + 2 * D * rdim)
  return L * block + R * rdim + ((rdim + R * rdim * 64 * hm) if to_value else 0)


def sha_outputs(net, sq=None):
  net.eval()
  with torch.no_grad():
    ret = net(records(8) if sq is None else sq, None)
  h = hashlib.sha256()
  for t in ret:
    if torch.is_tensor(t):
      h.update(t.detach().float().contiguous().numpy().tobytes())
  return h.hexdigest()[:16]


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
    got = output_digest(net)
    for i, (g, r) in enumerate(zip(got, ref['live'])):
      assert _close(g[0], r[0], 1e-6) and _close(g[1], r[1], 1e-6), (name, i, g, r)
    if exact:
      assert (s0, s1) == (ref['sha_init'], ref['sha_live']), (name, s0, s1)
    net0, _ = build({**over, 'SideRegisters': 0})
    assert n_params(net0) == ref['params'] and param_digest(net0) == param_digest(build(over)[0])
    assert sha_outputs(net0) == s0
    print(f'(a) {name}: {ref["params"]:,} params, parameter digest, live output digest '
          f'{"and exact output sha (init " + s0 + ", live " + s1 + ")" if exact else "(sha check is Windows-only)"} '
          f'== pre-change code; SideRegisters 0 identical')


# --------------------------------------------------------------------------- (b) zero-init identity
def _sr_keys(sd):
  return [k for k in sd if k.startswith('side_registers.') or k.startswith('sreg_')]


def test_zero_init_identity():
  for name, over in ARMS.items():
    ctl, _ = build(over)
    arm, cfg = build({**over, **SR8})
    L = int(cfg.NetDef_NumLayers)
    exp = REF[name]['params'] + sr_params(L)
    assert n_params(arm) == exp, (name, n_params(arm), exp)
    csd, asd = ctl.state_dict(), arm.state_dict()
    new = _sr_keys(asd)
    assert sorted(set(asd) - set(csd)) == sorted(new) and not (set(csd) - set(asd)), name
    for k, v in csd.items():
      assert torch.equal(v, asd[k]), (name, k)       # RNG stream unchanged: every control tensor identical at init
    # the side-register init follows the run seed
    arm2, _ = build({**over, **SR8}, seed=778)
    assert not torch.equal(arm2.side_registers.init_regs, arm.side_registers.init_regs)
    # live control, loaded into the arm: outputs exactly equal (eval + train)
    make_live(ctl)
    missing, unexpected = arm.load_state_dict(ctl.state_dict(), strict=False)
    assert sorted(missing) == sorted(new) and not unexpected, (missing, unexpected)
    assert sha_outputs(arm) == sha_outputs(ctl), name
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
          assert torch.equal(a, b), (name, mode, i)
          n_eq += 1
    print(f'(b) {name}+sreg8: {n_params(arm):,} params (= {REF[name]["params"]:,} + {sr_params(L):,}); all {len(csd)} control '
          f'tensors identical at init; with the live control loaded, {n_eq} outputs (eval + train) bit-identical')


# --------------------------------------------------------------------------- (c) folded == reference, live, gradients
def test_block_reference():
  from side_registers import SideRegisterBlock
  g = torch.Generator().manual_seed(3)
  for D, rdim, R in ((256, 256, 8), (64, 32, 5)):
    blk = SideRegisterBlock(D, rdim)
    with torch.no_grad():
      blk.write_o.weight.normal_(0, 0.05, generator=g)
    x = torch.randn(3, 64, D, generator=g) * 2.0
    r = torch.randn(3, R, rdim, generator=g)
    with torch.no_grad():
      x1, r1 = blk(x, r)
      x2, r2 = blk.forward_reference(x, r)
    dx, dr = float((x1 - x2).abs().max()), float((r1 - r2).abs().max())
    assert dx < 1e-4 and dr < 1e-4, (dx, dr)
    assert float((x1 - x).abs().max()) > 1e-3
    print(f'(c) block D {D}, d_r {rdim}, R {R}: folded forward == textbook cross-attention (max |diff| x {dx:.1e}, r {dr:.1e})')


def _muon_preds():
  """The trainer's Muon scope predicates, taken from train.py's source (the code the optimizer build runs)."""
  src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py'), encoding='utf-8').read()
  a = src.index('    def _use_muon_final_only(n, p):')
  b = src.index('    if _muon_scope not in _SCOPE_PREDS:')
  from bt6_hybrid import bt6_muon_excluded, bt6_is_ffn_kernel
  ns = {'_bt6_no_muon': bt6_muon_excluded, '_bt6_ffn': bt6_is_ffn_kernel}
  exec(textwrap.dedent(src[a:b]), ns)
  return ns['_SCOPE_PREDS']


def test_live_and_gradients():
  from wd_partition import partition_weight_decay
  arm, cfg = build({**CTL, **SR8})
  sq = records(8)
  # at init: the zero-init write / value inject get gradient (learning starts); upstream tensors cannot yet
  arm.train()
  torch.manual_seed(5)
  ret = arm(sq, None)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  for i in cfg.NetDef_SideRegisterLayers:
    assert float(arm.side_registers.blocks[str(i)].write_o.weight.grad.abs().sum()) > 0, i
  assert float(arm.sreg_value_inject.weight.grad.abs().sum()) > 0
  arm.zero_grad(set_to_none=True)
  # live: outputs change, every new tensor gets gradient
  ref_pol, ref_val = ret[0].detach().clone(), ret[1].detach().clone()
  g = torch.Generator().manual_seed(11)
  with torch.no_grad():
    for k, p in arm.named_parameters():
      if (k.startswith('side_registers.') or k.startswith('sreg_')) and float(p.abs().max()) == 0.0:
        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
  torch.manual_seed(5)
  ret = arm(sq, None)
  dp, dv = float((ret[0] - ref_pol).abs().max()), float((ret[1] - ref_val).abs().max())
  assert dp > 1e-3 and dv > 1e-3, (dp, dv)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  new = [(k, p) for k, p in arm.named_parameters() if k.startswith('side_registers.') or k.startswith('sreg_')]
  dead = [k for k, p in new if p.grad is None or float(p.grad.abs().sum()) == 0.0]
  assert not dead, dead
  # value-only reach: with every write zero, the value head still reads the registers (SideRegisterToValue)
  with torch.no_grad():
    for i in cfg.NetDef_SideRegisterLayers:
      arm.side_registers.blocks[str(i)].write_o.weight.zero_()
  torch.manual_seed(5)
  with torch.no_grad():
    r2 = arm(sq, None)
  assert torch.equal(r2[0], ref_pol) and float((r2[1] - ref_val).abs().max()) > 1e-3
  print(f'(c) writes zeroed, value inject live: policy == the zero-init net exactly, value differs (registers reach '
        f'the value head only through SideRegisterToValue)')
  print(f'(c) 256x8+sreg8 live: policy max |diff| {dp:.3f}, value {dv:.3f} vs zero-init; gradient on all {len(new)} new '
        f'tensors; at init on write_o (all {len(cfg.NetDef_SideRegisterLayers)} layers) and the value inject')
  # partitions
  decay, no_decay = partition_weight_decay(arm)
  assert 'side_registers.init_regs' in no_decay
  assert 'side_registers.blocks.0.read_k.weight' in decay and 'side_registers.blocks.7.write_o.weight' in decay
  assert 'side_registers.blocks.0.norm_sq.scale' in no_decay and 'sreg_out_norm.scale' in no_decay
  assert 'sreg_value_inject.weight' in decay
  preds = _muon_preds()
  pd = dict(arm.named_parameters())
  for scope in ('all-non-trunk', 'all-non-trunk+decoder', 'final-only'):
    use = preds[scope]
    blk2d = [k for k in pd if k.startswith('side_registers.blocks.') and pd[k].ndim == 2]
    assert len(blk2d) == 8 * 10 and all(use(k, pd[k]) for k in blk2d), scope
    for k in ('side_registers.init_regs', 'sreg_value_inject.weight', 'side_registers.blocks.0.norm_sq.scale'):
      assert not use(k, pd[k]), (scope, k)
  print('(c) weight-decay partition complete (init_regs / norms no_decay, block Linears decay); Muon scopes '
        'all-non-trunk(+decoder) / final-only: the 80 block matrices in Muon, init_regs / value inject / norms AdamW')


# --------------------------------------------------------------------------- (d) ONNX
def test_onnx():
  import onnx
  arm, _ = build({**CTL, **SR8})
  make_live(arm)
  arm.eval()
  sq = records(8)
  w, n_cmp, ref, ops = _export_and_compare(arm, 'sreg96', sq)
  ctl, _ = build(CTL)
  ctl.eval()
  _, _, _, ops_c = _export_and_compare(ctl, 'ctl', sq)
  added = {op: ops.count(op) - ops_c.count(op) for op in sorted(set(ops)) if ops.count(op) != ops_c.count(op)}
  for op in ('NonZero', 'ScatterElements', 'ScatterND', 'Where', 'TopK', 'Loop', 'If', 'Einsum'):
    assert ops.count(op) == ops_c.count(op), (op, ops.count(op), ops_c.count(op))
  print(f'(d) 256x8+sreg8 ONNX FP32 == torch on {n_cmp} outputs, worst rel diff {w:.1e}; ops added vs control: {added}')
  capped = copy.deepcopy(arm)
  quiet(capped.move_tokens.set_export_max, 80)
  w80, n_cmp, _, _ = _export_and_compare(capped.eval(), 'sreg80', sq, ref_out=ref)
  print(f'(d) same net, move tokens capped at 80: ONNX == torch on {n_cmp} outputs, worst rel diff {w80:.1e}; policy / '
        f'value == the uncapped net')


def test_save_model_m80():
  import shutil, tempfile
  import numpy as np
  import onnxruntime as ort
  from save_model import save_model
  net, cfg = build({**CTL, **SR8})
  make_live(net)
  d = tempfile.mkdtemp(prefix='sreg_save_')
  old = os.environ.get('CERES_MT_EXPORT_MAX')
  os.environ['CERES_MT_EXPORT_MAX'] = '80'
  try:
    os.makedirs(os.path.join(d, 'nets'))
    _, log = quiet(save_model, 'sreg_m80', d, cfg, net, {}, '0', True)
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
      v = net(records(8), None)[1].float().numpy()
    names = [o.name for o in sess.get_outputs()]
    dv = float(np.abs(outs[names.index('value')].astype(np.float32) - v).max())
    assert dv < 0.1, dv
    print(f'(d) save_model with CERES_MT_EXPORT_MAX=80: {onnx_files[0]} ({inp.type}) runs in onnxruntime, value vs torch '
          f'FP32 max |diff| {dv:.1e}')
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
  notpl = lambda over: {**{k: x for k, x in _plain_net({}).items() if not k.startswith('AttnTemplate')}, **over}
  # (net, needle in our message, prefix of an earlier check that may refuse the same combination first)
  cases = [
    (v({'SideRegisterLayers': 'all'}), 'SideRegisterLayers set but SideRegisters is 0', None),
    (v({'SideRegisters': 0, 'SideRegisterDim': 128}), 'SideRegisterDim set but SideRegisters is 0', None),
    (v({'SideRegisterToValue': False}), 'SideRegisterToValue set but SideRegisters is 0', None),
    (v({'SideRegisters': -1}), 'must be in [0, 64]', None),
    (v({'SideRegisters': 65}), 'must be in [0, 64]', None),
    (v({'SideRegisters': 8, 'SideRegisterLayers': 'odd'}), "'all' or a list", None),
    (v({'SideRegisters': 8, 'SideRegisterLayers': []}), 'non-empty', None),
    (v({'SideRegisters': 8, 'SideRegisterLayers': [24]}), 'distinct layer indices', None),
    (v({'SideRegisters': 8, 'SideRegisterLayers': [3, 3]}), 'distinct layer indices', None),
    (v({'SideRegisters': 8, 'SideRegisterLayers': [1.0]}), 'integer', None),
    (v({'SideRegisters': 8, 'SideRegisterDim': 130}), 'divisible by 4', None),
    (v({'SideRegisters': 8, 'SideRegisterDim': -4}), 'int >= 0', None),
    (v({'SideRegisters': 8, 'SideRegisterToValue': 1}), 'true or false', None),
    (v({'SideRegisters': 8, 'ValueHeadFry': True}), 'ValueHeadFry', None),
    (_plain_net({'LoopCount': 2, **SR8}), 'LoopCount 1', None),
    (_plain_net({**nbt, **SR8}), 'NBTInnerLayers 0', None),
    (notpl({'RegisterTokens': 4, **SR8}), 'RegisterTokens', None),
    (_plain_net({'DenseFormer': True, **SR8}), 'DenseFormer', None),
    (_plain_net({'FryInput': True, **SR8}), 'FryInput', None),
    (_plain_net({'TrainOn4BoardSequences': True, **SR8}), 'TrainOn4BoardSequences', 'ValueHLGaussServe: TrainOn4BoardSequences'),
    # a flat BT6 trunk without native layers is refused by the BT6 checks before ours is reached
    ({**{k: x for k, x in VDEEP_NET.items() if not k.startswith('AttnTemplate')}, 'BT6NativeLayers': False, **SR8},
     'BT6NativeLayers', 'BT6Hybrid: a flat trunk'),
  ]
  n_own = n_early = 0
  for net_full, needle, alt in cases:
    try:
      _config(net_full)
    except ValueError as e:
      if str(e).startswith('SideRegisters') and needle in str(e):
        n_own += 1
      elif alt is not None and str(e).startswith(alt):
        n_early += 1
        print(f'    {needle}: refused by an earlier check: {str(e)[:100]}')
      else:
        raise AssertionError((needle, str(e)))
    else:
      raise AssertionError(f'not refused: {needle}')
  _config(_plain_net({'LoopCount': 2}))
  _config(_plain_net(nbt))
  _config(_plain_net(SR8))     # a plain (non-BT6) encoder trunk is accepted
  print(f'(e) {n_own + n_early} combinations refused ({n_own} by the SideRegisters checks): stray keys with SideRegisters 0, R range, layer list form / range / '
        f'duplicates, dim, ToValue type, BT6 without native layers, ValueHeadFry, LoopCount, NBT, RegisterTokens, '
        f'DenseFormer, FryInput')


if __name__ == '__main__':
  test_controls_unchanged()
  test_zero_init_identity()
  test_block_reference()
  test_live_and_gradients()
  test_onnx()
  test_save_model_m80()
  test_refusals()
  print('ALL OK')
