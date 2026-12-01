"""Move stream in the trunk (move_stream.py; config MoveStream / MoveStreamStart / MoveStreamDim / MoveStreamHeads /
MoveStreamRelations / MoveStreamWriteBack). CPU only, FP32.

  (a) the flat-BT6 configs 256 x 8 (ctl) and 256 x 24 (vdeep) without the keys build with the parameter count,
      initial-parameter digest and outputs recorded before the stream existed (test_side_registers.REF); MoveStream
      false is identical
  (b) zero-init: every arm keeps every control tensor (forked RNG); with the live control loaded its outputs == the
      control's exactly, eval and train mode (relations on / off, write-back on / off, MoveStreamDim 128)
  (c) the stream's candidate set == the decoder's own (the control decoder's sel / valid, independent of the stream);
      the write-back relation term == an explicit loop; live: outputs change, gradients reach every new tensor; at init
      the zero-init write-back / handover get gradient; weight-decay and Muon partitions (the trainer's predicate code)
  (d) ONNX export of a 256 x 8 arm (stream start 3): onnxruntime == torch (FP32), also with the move tokens capped at
      80, and the real save_model path with CERES_MT_EXPORT_MAX=80
  (e) config refusals
  cost: MACs per position (FLOP counter vs move_stream_macs) and the saved-activation bytes of a training forward

  python test_move_stream.py [--no-onnx]      (d) needs onnx / onnxruntime (and onnx_ir for the exporter)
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
MS = {'MoveStream': True}                        # start NumLayers // 3, relations + write-back on (defaults)
MS_CTL = {**MS, 'MoveStreamStart': 3}
MS_VDEEP = {**MS, 'MoveStreamStart': 8}
VARIANTS = {'ms': {}, 'msnr': {'MoveStreamRelations': False}, 'msnowb': {'MoveStreamWriteBack': False},
            'ms128': {'MoveStreamDim': 128}}


def _new_keys(sd):
  return [k for k in sd if k.startswith('move_stream.')]


def _arm(name):
  return {**ARMS[name], **(MS_CTL if name == 'ctl' else MS_VDEEP)}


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
    net0, _ = build({**over, 'MoveStream': False})
    assert n_params(net0) == ref['params'] and param_digest(net0) == param_digest(build(over)[0])
    assert sha_outputs(net0) == s0
    print(f'(a) {name}: {ref["params"]:,} params, parameter digest, live output digest '
          f'{"and exact output sha (init " + s0 + ", live " + s1 + ")" if exact else "(sha check is Windows-only)"} '
          f'== pre-change code; MoveStream false identical')


# --------------------------------------------------------------------------- (b) zero-init identity
def test_zero_init_identity():
  counts = {}
  for name in ARMS:
    for tag, var in VARIANTS.items():
      if name == 'vdeep' and tag in ('msnowb',):
        continue
      ctl, _ = build(ARMS[name])
      arm, cfg = build({**_arm(name), **var})
      csd, asd = ctl.state_dict(), arm.state_dict()
      new = _new_keys(asd)
      assert sorted(set(asd) - set(csd)) == sorted(new) and not (set(csd) - set(asd)), name
      for k, v in csd.items():
        assert torch.equal(v, asd[k]), (name, tag, k)
      n_new = n_params(arm) - REF[name]['params']
      assert n_new == sum(p.numel() for p in arm.move_stream.parameters())
      counts[f'{name}+{tag}'] = (n_params(arm), n_new)
      arm2, _ = build({**_arm(name), **var}, seed=778)
      assert not torch.equal(arm2.move_stream.w_in.weight, arm.move_stream.w_in.weight)   # the init follows the run seed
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


# --------------------------------------------------------------------------- (c) candidate set, relation term, live
def _hook_decoder(net, sq):
  got = {}
  h = net.move_tokens.register_forward_hook(lambda m, a, kw, out: got.update(kw=kw, out=out), with_kwargs=True)
  try:
    with torch.no_grad():
      net(sq, None)
  finally:
    h.remove()
  return got


def test_candidate_set():
  for name in ARMS:
    ctl, _ = build(ARMS[name])
    arm, _ = build(_arm(name))
    make_live(arm)
    ctl.eval(); arm.eval()
    sq = records(8)
    gc, ga = _hook_decoder(ctl, sq), _hook_decoder(arm, sq)
    assert 'pre' not in gc['kw'] and 'pre' in ga['kw']
    sel_c, val_c = gc['out'][3], gc['out'][4]
    sel_a, val_a = ga['kw']['pre']['sel'], ga['kw']['pre']['valid']
    assert torch.equal(sel_c, sel_a) and torch.equal(val_c, val_a), name
    assert torch.equal(ga['out'][3], sel_a)
    # the policy positions without a token stay at the floor in both nets
    fl_c = (gc['out'][0] <= -29.0).sum(); fl_a = (ga['out'][0] <= -29.0).sum()
    print(f'(c) {name}: stream candidate set == the control decoder set on 8 positions ({int(val_c.sum())} valid tokens of '
          f'{val_c.numel()}, M {sel_c.shape[1]}; same sel order, same validity); the decoder reuses it; floor logits '
          f'{int(fl_c)} / {int(fl_a)}')


def test_write_relation_term():
  arm, _ = build(MS_CTL | CTL)
  make_live(arm)
  blk = arm.move_stream.blocks['3']
  g = torch.Generator().manual_seed(3)
  B, M, H, dk = 2, 7, blk.h, blk.dk
  kh = torch.randn(B, H, M, dk, generator=g)
  R = (torch.rand(B, M, 6, 64, generator=g) > 0.7).float()
  with torch.no_grad():
    got = blk.rel_w.bias(kh, R).transpose(2, 3)                                 # [B, H, 64, M]
  ref = torch.zeros(B, H, 64, M)
  for b in range(B):
    for h in range(H):
      for m in range(M):
        coef = (blk.rel_w.C1[h] + (blk.rel_w.Pq[h] @ kh[b, h, m])).detach()     # [6]
        ref[b, h, :, m] = (coef.unsqueeze(-1) * R[b, m]).sum(0)
  d = float((got - ref).abs().max())
  assert d < 1e-4, d
  print(f'(c) write-back relation term (square j <- move m: sum_c (C1 + k_m . Pq) R[m, c, j]) == explicit loop (max |diff| {d:.1e})')


def test_live_and_gradients():
  from wd_partition import partition_weight_decay
  arm, cfg = build({**CTL, **MS_CTL})
  sq = records(8)
  arm.train()
  torch.manual_seed(5)
  ret = arm(sq, None)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  ms = arm.move_stream
  at_init = ['ho.weight'] + [f'blocks.{l}.wo.weight' for l in ms.blocks]
  pd = dict(ms.named_parameters())
  for k in at_init:
    assert pd[k].grad is not None and float(pd[k].grad.abs().sum()) > 0, k
  arm.zero_grad(set_to_none=True)
  arm.eval()
  with torch.no_grad():
    ref = arm(sq, None)
  g = torch.Generator().manual_seed(11)
  with torch.no_grad():
    for k, p in arm.named_parameters():
      if k.startswith('move_stream.') and float(p.abs().max()) == 0.0:
        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
  with torch.no_grad():
    live = arm(sq, None)
  dp, dv = float((live[0] - ref[0]).abs().max()), float((live[1] - ref[1]).abs().max())
  assert dp > 1e-3 and dv > 1e-3, (dp, dv)
  arm.train()
  torch.manual_seed(5)
  ret = arm(sq, None)
  (ret[0].float().square().mean() + ret[1].float().square().mean()).backward()
  new = [(k, p) for k, p in arm.named_parameters() if k.startswith('move_stream.')]
  dead = [k for k, p in new if p.grad is None or float(p.grad.abs().sum()) == 0.0]
  assert not dead, dead
  print(f'(c) 256x8+ms live: policy max |diff| {dp:.3f}, value {dv:.3f}; gradient on all {len(new)} new tensors; at '
        f'init on the handover and all {len(ms.blocks)} zero-init write-back projections')
  decay, no_decay = partition_weight_decay(arm)
  for k in ('move_stream.w_edge', 'move_stream.mrel.count_w', 'move_stream.blocks.3.rel_x.C1', 'move_stream.blocks.3.rel_x.Pq',
            'move_stream.blocks.7.rel_w.C1', 'move_stream.ln_in.scale', 'move_stream.blocks.3.ln_s.scale',
            'move_stream.w_in.bias', 'move_stream.out_ln.scale'):
    assert k in no_decay, k
  for k in ('move_stream.w_in.weight', 'move_stream.blocks.3.xkv.weight', 'move_stream.blocks.3.qkv.weight',
            'move_stream.blocks.7.ffn_out.weight', 'move_stream.blocks.7.wo.weight', 'move_stream.ho.weight'):
    assert k in decay, k
  preds = _muon_preds()
  pdn = dict(arm.named_parameters())
  muon_k = [k for k in pdn if k.startswith('move_stream.') and pdn[k].ndim == 2
            and not any(t in k for t in ('.rel_x.', '.rel_w.', '.mrel.', 'w_edge', '.ho.'))]
  adam_k = [k for k in pdn if k.startswith('move_stream.') and pdn[k].ndim == 2 and k not in muon_k]
  for scope in ('all-non-trunk', 'all-non-trunk+decoder', 'final-only'):
    use = preds[scope]
    assert muon_k and all(use(k, pdn[k]) for k in muon_k), (scope, [k for k in muon_k if not use(k, pdn[k])])
    assert adam_k and not any(use(k, pdn[k]) for k in adam_k), (scope, [k for k in adam_k if use(k, pdn[k])])
  print(f'(c) weight-decay partition complete (relation / count tables, edge coupling, norms, biases no_decay; Linears '
        f'decay); Muon scopes all-non-trunk(+decoder) / final-only: the {len(muon_k)} stream matrices (w_in, block '
        f'Linears incl. the zero-init wo) in Muon, the {len(adam_k)} relation C1 / count / edge / handover tables AdamW')


# --------------------------------------------------------------------------- (d) ONNX
def test_onnx():
  for tag, var in (('ms', {}), ('msnr', {'MoveStreamRelations': False})):
    arm, _ = build({**CTL, **MS_CTL, **var})
    make_live(arm)
    arm.eval()
    sq = records(8)
    w, n_cmp, ref, ops = _export_and_compare(arm, tag + '96', sq)
    ctl, _ = build(CTL)
    ctl.eval()
    _, _, _, ops_c = _export_and_compare(ctl, 'ctl', sq)
    added = {op: ops.count(op) - ops_c.count(op) for op in sorted(set(ops) | set(ops_c)) if ops.count(op) != ops_c.count(op)}
    for op in ('NonZero', 'ScatterND', 'Loop', 'If', 'TopK'):
      assert ops.count(op) == ops_c.count(op), (op, ops.count(op), ops_c.count(op))
    print(f'(d) 256x8+{tag} (start 3) ONNX FP32 == torch on {n_cmp} outputs, worst rel diff {w:.1e}; {len(ops)} nodes '
          f'(control {len(ops_c)}); same TopK count (the decoder one moved), no NonZero / Loop / If; ops added: {added}')
    capped = copy.deepcopy(arm)
    quiet(capped.move_tokens.set_export_max, 80)
    w80, n_cmp, _, _ = _export_and_compare(capped.eval(), tag + '80', sq, ref_out=ref)
    print(f'(d) same net, move tokens capped at 80: ONNX == torch on {n_cmp} outputs, worst rel diff {w80:.1e}; policy / '
          f'value == the uncapped net')


def test_save_model_m80():
  import shutil, tempfile
  import numpy as np
  import onnxruntime as ort
  from save_model import save_model
  net, cfg = build({**CTL, **MS_CTL})
  make_live(net)
  d = tempfile.mkdtemp(prefix='ms_save_')
  old = os.environ.get('CERES_MT_EXPORT_MAX')
  os.environ['CERES_MT_EXPORT_MAX'] = '80'
  try:
    os.makedirs(os.path.join(d, 'nets'))
    _, log = quiet(save_model, 'ms_m80', d, cfg, net, {}, '0', True)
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
    po = outs[names.index('policy')].astype(np.float32)
    same_top = int((po.argmax(1) == r[0].float().numpy().argmax(1)).sum())
    print(f'(d) save_model with CERES_MT_EXPORT_MAX=80: {onnx_files[0]} ({inp.type}) runs in onnxruntime, value vs torch '
          f'FP32 max |diff| {dv:.1e}, top policy move equal on {same_top}/8')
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
  _pn = lambda over: {k: x for k, x in _plain_net(over).items() if not k.startswith('AttnTemplate')}   # no 64x64 tables
  cases = [
    (v({'MoveStreamStart': 8}), 'MoveStreamStart set but MoveStream is false', None),
    (v({'MoveStream': False, 'MoveStreamDim': 128}), 'MoveStreamDim set but MoveStream is false', None),
    (v({'MoveStreamRelations': True}), 'MoveStreamRelations set but MoveStream is false', None),
    (v({'MoveStreamWriteBack': False}), 'MoveStreamWriteBack set but MoveStream is false', None),
    (v({'MoveStreamHeads': 4}), 'MoveStreamHeads set but MoveStream is false', None),
    (v({'MoveStream': 1}), 'true or false', None),
    (v({'MoveStream': True, 'MoveStreamStart': 24}), '[0, NumLayers - 1]', None),
    (v({'MoveStream': True, 'MoveStreamStart': -1}), '[0, NumLayers - 1]', None),
    (v({'MoveStream': True, 'MoveStreamStart': 8.0}), 'integer', None),
    (v({'MoveStream': True, 'MoveStreamDim': -8}), '>= 0', None),
    (v({'MoveStream': True, 'MoveStreamDim': 100}), 'divisible by MoveStreamHeads', None),
    (v({'MoveStream': True, 'MoveStreamHeads': -1}), '>= 0', None),
    (v({'MoveStream': True, 'MoveStreamRelations': 1}), 'true or false', None),
    (v({'MoveStream': True, 'MoveStreamWriteBack': 'yes'}), 'true or false', None),
    ({**{k: x for k, x in VDEEP_NET.items() if not k.startswith('MoveToken')}, 'UseMoveTokens': False, 'MoveStream': True},
     'needs the move-token decoder', 'UseMoveTokens is off'),
    (v({'MoveStream': True, 'PolicyHeadFry': True}), 'PolicyHeadFry', 'PolicyHeadFry'),
    (v({'MoveStream': True, 'LoRARankDivisor': 4}), 'LoRA', None),
    (_plain_net({'LoopCount': 2, 'MoveStream': True}), 'LoopCount 1', None),
    (_plain_net({**nbt, 'MoveStream': True}), 'NBTInnerLayers 0', None),
    (_plain_net({'FryInput': True, 'MoveStream': True}), 'FryInput', None),
    (_pn({'PieceTokens': 32, 'MoveStream': True}), 'PieceTokens', None),
    (_pn({'RegisterTokens': 4, 'MoveStream': True}), 'RegisterTokens', None),
    (_pn({'DenseFormer': True, 'MoveStream': True}), 'DenseFormer', None),
    (_pn({**nbt, 'NBTHyperConn': 2, 'MoveStream': True}), 'NBTInnerLayers 0', None),
    (_plain_net({'TrainOn4BoardSequences': True, 'MoveStream': True}), 'TrainOn4BoardSequences', 'ValueHLGaussServe: TrainOn4BoardSequences'),
    ({**{k: x for k, x in VDEEP_NET.items() if not k.startswith('AttnTemplate')}, 'BT6NativeLayers': False, 'MoveStream': True},
     'BT6NativeLayers', 'BT6Hybrid: a flat trunk'),
  ]
  n_own = n_early = 0
  for net_full, needle, alt in cases:
    try:
      _config(net_full)
    except ValueError as e:
      if str(e).startswith('MoveStream') and needle in str(e):
        n_own += 1
      elif alt is not None and alt in str(e):
        n_early += 1
        print(f'    {needle}: refused by an earlier check: {str(e)[:100]}')
      else:
        raise AssertionError((needle, str(e)))
    else:
      raise AssertionError(f'not refused: {needle}')
  _config(v({'MoveStream': True}))
  _config(v({'MoveStream': True, 'MoveStreamStart': 0, 'MoveStreamDim': 128, 'MoveStreamHeads': 4}))
  _config(_plain_net({'MoveStream': True}))      # a plain (non-BT6) encoder trunk with the decoder is accepted
  # plain trunk: build + forward (the plain-loop hook)
  from ceres_net import CeresNet
  cfg = _config(_plain_net({'MoveStream': True, 'MoveStreamStart': 1}))
  torch.manual_seed(777)
  net = quiet(CeresNet, None, cfg, policy_loss_weight=1, value_loss_weight=0.1, moves_left_loss_weight=0, unc_loss_weight=0,
              value2_loss_weight=0, q_deviation_loss_weight=0, value_diff_loss_weight=0, value2_diff_loss_weight=0,
              action_loss_weight=0, uncertainty_policy_weight=0, action_uncertainty_loss_weight=0, q_ratio=1.0)[0]
  assert net.move_stream is not None and net.bt6h is None
  net.eval()
  with torch.no_grad():
    out = net(records(4), None)
  assert all(torch.isfinite(o).all() for o in out if torch.is_tensor(o) and o.is_floating_point())
  print(f'(e) {n_own + n_early} combinations refused ({n_own} by the MoveStream checks): stray keys with MoveStream '
        f'false, types / ranges of start, dim, heads, flags, no decoder, PolicyHeadFry, LoRA, LoopCount, NBT, FryInput, '
        f'PieceTokens, RegisterTokens, DenseFormer, NBTHyperConn, TrainOn4BoardSequences, BT6 without native layers; a '
        f'plain (non-BT6) 4-layer trunk with the stream builds and runs')


# --------------------------------------------------------------------------- cost (informational)
def _saved_bytes(net, B=8):
  """Bytes of the tensors autograd saves for backward in one training forward (FP32 CPU; a proxy for the activation
  memory of the GPU run, which scales with it)."""
  tot = [0]
  seen = set()
  def pack(t):
    k = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
    if k not in seen:
      seen.add(k); tot[0] += k[1]
    return t
  net.train()
  with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    ret = net(records(B), None)
    del ret
  return tot[0]


def cost_table():
  from torch.utils.flop_counter import FlopCounterMode
  from move_stream import move_stream_macs
  for name in ARMS:
    base, cfg = build(ARMS[name])
    base.eval()
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
      base(records(1), None)
    tot = fc.get_total_flops() / 2
    _fcd = {k: sum(d.values()) / 2 for k, d in fc.get_flop_counts().items()}
    trunk = tot - sum(v for k, v in _fcd.items() if k.count('.') == 1 and not k.endswith('embedding_layer'))
    L = int(cfg.NetDef_NumLayers)
    mem0 = _saved_bytes(base)
    print(f'cost {name}: main trunk {trunk / 1e6:.0f}M MACs, decoder {_fcd.get("CeresNet.move_tokens", 0) / 1e6:.0f}M, whole '
          f'net {tot / 1e6:.0f}M MACs per position; saved activations {mem0 / 8 / 1e6:.2f} MB / position (FP32)')
    for tag, var in VARIANTS.items():
      arm, acfg = build({**_arm(name), **var})
      arm.eval()
      fa = FlopCounterMode(display=False)
      with torch.no_grad(), fa:
        arm(records(1), None)
      ta = fa.get_total_flops() / 2
      nb = L - int(acfg.NetDef_MoveStreamStart)
      est = move_stream_macs(256, int(acfg.NetDef_MoveStreamDim), int(acfg.NetDef_MoveTokenMax), nb,
                             heads=int(acfg.NetDef_MoveStreamHeads), relations=acfg.NetDef_MoveStreamRelations,
                             write_back=acfg.NetDef_MoveStreamWriteBack)
      mem = _saved_bytes(arm)
      print(f'cost {name}+{tag}: +{(ta - tot) / 1e6:.0f}M MACs/position (formula move_stream_macs '
            f'{est / 1e6:.0f}M) = {100 * (ta - tot) / trunk:.0f}% of the main trunk, {100 * (ta - tot) / tot:.0f}% of the '
            f'whole net; {nb} stream blocks; +{n_params(arm) - n_params(base):,} params; saved activations x{mem / mem0:.2f}')
  # serving at production widths (formula): trunk layer = 64 (4 D^2 + 3 D F) + 2 64^2 D, stream at d_s 256, M 80
  from lookahead import trunk_layer_macs
  for D, L, S in ((1024, 10, 3), (1920, 12, 4), (1920, 24, 8)):
    for ds in (256, 128):
      st = move_stream_macs(D, ds, 80, L - S, heads=8)
      tr = L * trunk_layer_macs(D)
      print(f'cost production {D} x {L} (start {S}, {L - S} blocks), d_s {ds}, M 80: stream {st / 1e6:.0f}M MACs vs trunk '
            f'layers {tr / 1e6:.0f}M = +{100 * st / tr:.0f}%')


if __name__ == '__main__':
  test_controls_unchanged()
  test_zero_init_identity()
  test_candidate_set()
  test_write_relation_term()
  test_live_and_gradients()
  test_refusals()
  if '--no-onnx' not in sys.argv:
    test_onnx()
    test_save_model_m80()
  cost_table()
  print('ALL OK')
