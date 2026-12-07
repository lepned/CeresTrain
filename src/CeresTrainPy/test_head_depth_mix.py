"""Head depth mix (head_depth_mix.py; NetDef HeadDepthMix 'static' / 'attn', HeadDepthMixLayers; 2026-12-04). CPU.

The net is a small one (64 wide, 4 layers) with the feature set of the flat BT6 production form: BT6Hybrid +
BT6NativeLayers with term layers everywhere and an edge site, the move-token decoder (post-move, edge input) as policy
owner, the move stream (relations, write-back), grouped-query attention with per-layer query / key widths, attention
templates, QK-norm, pre-norm RMSNorm, SwiGLU, served HL-Gauss value head, uncertainty and q-deviation heads.

  (a) off: HeadDepthMix absent == 'none': same state-dict keys, same initial values, same outputs
  (b) on ('static' and 'attn', K = 3 of 4 layers): every control tensor keeps its init (forked RNG); the new keys are
      exactly head_depth_mix.*; with the control's (made live) weights loaded non-strictly every output equals the
      control's bit for bit, eval and train mode, FP32, and under bf16 autocast
  (c) the readers read what the module says: the decoder's square input == the policy reader's output, the head front
      end's input == the value reader's output (+ nothing else), recomputed from hooks on the trunk layers; the depth
      states are the states AFTER the move stream's write-back of their layer; separation: the value reader does not
      reach the policy; the policy reader reaches the value only through the decoder's pooled value inject
  (d) gradients of a combined policy + value loss: AT INIT the parameters behind the zero gate of 'attn' (wq, wk,
      depth_bias) and the depth-norm gains (behind the zero coefficients / gate) have gradient exactly 0, the
      coefficients / gates themselves have a non-zero gradient; once the mix parameters are off zero EVERY new
      parameter has a non-zero gradient; no parameter of the net is without gradient (DDP participation)
  (e) optimizer: weight-decay partition complete (coef / gate / depth_bias / norm gains in no_decay, wq / wk in decay),
      none of it under Muon in any scope, all of it in the heads LR family
  (f) torch.compile forward + backward == eager; bf16 autocast forward finite and close to FP32 with live mix
  (g) export: TorchScript trace of the whole net behind the squares-only wrapper == eager, also with the move tokens
      capped at 80 (the CERES_MT_EXPORT_MAX path); the module alone through the legacy ONNX exporter in onnxruntime
      (when onnx / onnxruntime are installed). The whole-net ONNX export (dynamo exporter, save_model.py) is NOT
      run here
  (h) config refusals (K > NumLayers, K < 2, stray HeadDepthMixLayers, unknown mode, incompatible options)
  cost: added parameters for 256 x 8 and 768 x 24 (formula checked against the built small net)

  python test_head_depth_mix.py
"""
import copy
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_bt6_hybrid import batch_for, run_loss
from test_ffn_moe import VDEEP_NET, _SquaresOnly, _config, build, make_live, n_params, quiet, records
from test_side_registers import _muon_preds
from head_depth_mix import ATTN_DIM

L, D, K = 4, 64, 3
SMALL = {'ModelDim': D, 'NumLayers': L, 'NumHeads': 16, 'AttnKVHeads': 8, 'AttnQKDims': [4, 4, 8, 8],
         'BT6TermsLayers': list(range(L)), 'BT6EdgeSites': [1], 'AttnTemplates': 8,
         'MoveTokenDim': 32, 'MoveTokenLayers': 2, 'MoveTokenHeads': 4, 'MoveTokenPostMove': True, 'MoveTokenEdgeInput': True,
         'MoveStream': True, 'MoveStreamStart': 1, 'MoveStreamDim': 32, 'MoveStreamRelations': True,
         'MoveStreamWriteBack': True, 'ValueHLGaussServe': True}
OPT = {}   # the opt config of the production form (test_ffn_moe.VDEEP_OPT: Muon, HL-Gauss, depth probes, value order)
MODES = ('static', 'attn')


def arm(mode, k=K):
  return {**SMALL, 'HeadDepthMix': mode, 'HeadDepthMixLayers': k}


def forward(net, sq, train=False, bf16=False):
  net.train(train)
  torch.manual_seed(5)
  with torch.no_grad():
    if bf16:
      with torch.autocast('cpu', dtype=torch.bfloat16):
        return net(sq, None)
    return net(sq, None)


def tensors(ret):
  return [t for t in ret if torch.is_tensor(t)]


def perturb(net, seed=13, scale=0.2):
  """The mix parameters off their zero init (coefficients, gates, depth bias); norm gains off 1."""
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for n, p in net.head_depth_mix.named_parameters():
      if n.endswith(('.coef', '.gate', '.depth_bias')):
        p.copy_(torch.randn(p.shape, generator=g) * scale)
      elif n.startswith('norms.'):
        p.add_(torch.randn(p.shape, generator=g) * 0.1)


# --------------------------------------------------------------------------- (a) off == the net without the keys
def test_off():
  ctl, _ = build(SMALL, OPT)
  off, _ = build({**SMALL, 'HeadDepthMix': 'none'}, OPT)
  a, b = ctl.state_dict(), off.state_dict()
  assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
  assert ctl.head_depth_mix is None and off.head_depth_mix is None
  assert not any('head_depth_mix' in k for k in a)
  sq = records(8)
  for x, y in zip(tensors(forward(ctl, sq)), tensors(forward(off, sq))):
    assert torch.equal(x, y)
  print(f"(a) HeadDepthMix absent == 'none': {len(a)} state-dict keys, initial values and outputs identical "
        f'({n_params(ctl):,} params)')
  return ctl


# --------------------------------------------------------------------------- (b) identity at init
def test_identity_at_init():
  nets = {}
  for mode in MODES:
    ctl, _ = build(SMALL, OPT)
    net, _ = build(arm(mode), OPT)
    csd, asd = ctl.state_dict(), net.state_dict()
    new = [k for k in asd if k not in csd]
    assert new and all(k.startswith('head_depth_mix.') for k in new) and not (set(csd) - set(asd)), new
    assert all(torch.equal(v, asd[k]) for k, v in csd.items()), 'a control tensor initialised differently'
    assert [k for k in asd if k in csd] == list(csd), 'key order of the control tensors changed'
    n_new = n_params(net) - n_params(ctl)
    assert n_new == sum(p.numel() for p in net.head_depth_mix.parameters()) == expected_params(mode, D, K)
    make_live(ctl)       # every zero-init tensor of the control non-trivial (write-backs, handover, tables)
    missing, unexpected = net.load_state_dict(ctl.state_dict(), strict=False)
    assert sorted(missing) == sorted(new) and not unexpected, (missing, unexpected)
    sq = records(8)
    n_eq = 0
    for train in (False, True):
      for bf16 in (False, True):
        for i, (x, y) in enumerate(zip(tensors(forward(ctl, sq, train, bf16)), tensors(forward(net, sq, train, bf16)))):
          assert torch.equal(x, y), (mode, train, bf16, i, float((x.float() - y.float()).abs().max()))
          n_eq += 1
    print(f'(b) {mode}: +{n_new:,} params in {len(new)} tensors (head_depth_mix.*); all {len(csd)} control tensors keep '
          f'their init; with the live control loaded, {n_eq} output comparisons (eval / train x FP32 / bf16 autocast) '
          f'bit-identical')
    nets[mode] = (ctl, net)
  return nets


def expected_params(mode, d, k, policy_reader=True, norm_gain=True):
  readers = 2 if policy_reader else 1
  per_reader = (k - 1) if mode == 'static' else (2 * d * ATTN_DIM + k + d)
  return (k - 1) * d * int(norm_gain) + readers * per_reader


# --------------------------------------------------------------------------- (c) which tensors the readers mix
def test_readers(nets):
  sq = records(8)
  for mode in MODES:
    net = copy.deepcopy(nets[mode][1])
    perturb(net)
    net.eval()
    got = {'layers': [], 'ms': {}}
    hooks = [layer.register_forward_hook(lambda m, a, o, i=i: got['layers'].append((i, o[0] if isinstance(o, tuple) else o)))
             for i, layer in enumerate(net.transformer_layer)]
    ms_step = net.move_stream.step
    def step(i, flow, st):
      out = ms_step(i, flow, st)
      got['ms'][i] = (flow, out[0])
      return out
    net.move_stream.step = step
    hooks.append(net.move_tokens.register_forward_hook(lambda m, a, kw, o: got.update(dec_in=a[1]), with_kwargs=True))
    hooks.append(net.headPremap.register_forward_hook(lambda m, a, o: got.update(head_in=a[0])))
    hooks.append(net.trunk_end_norm.register_forward_hook(lambda m, a, o: got.update(end_in=a[0], end_out=o)))
    hooks.append(net.head_depth_mix.register_forward_hook(lambda m, a, o: got.update(mix_in=a, mix_out=o)))
    try:
      with torch.no_grad():
        net(sq, None)
    finally:
      for h in hooks:
        h.remove()
      del net.move_stream.step
    # state after layer i = the layer's output after the move stream's write-back of that layer
    assert sorted(got['ms']) == list(range(net.move_stream.start, L))
    after = []
    for i, x in got['layers']:
      if i in got['ms']:
        assert got['ms'][i][0] is x, 'the stream step reads the layer output'
        assert not torch.equal(got['ms'][i][1], x), 'live write-back changes the squares'
        x = got['ms'][i][1]
      after.append(x)
    states = got['mix_in'][1]
    assert len(states) == L + 1 and all(states[i + 1] is after[i] for i in range(L)), 'depth states != post-write-back states'
    assert got['end_in'] is after[-1] and got['mix_in'][0] is got['end_out']
    # the module's result from first principles
    hdm = net.head_depth_mix
    last = got['end_out']
    earlier = [hdm.norms[j](after[L - K + j]) for j in range(K - 1)]
    def reference(reader):
      if mode == 'static':
        return last + sum(reader.coef[j] * (earlier[j] - last) for j in range(K - 1))
      q = reader.wq(last)
      sc = torch.stack([(q * reader.wk(s)).sum(-1) for s in earlier + [last]], dim=-1) * ATTN_DIM ** -0.5 + reader.depth_bias
      al = torch.softmax(sc, dim=-1)
      mix = sum(al[..., j:j + 1] * s for j, s in enumerate(earlier + [last]))
      return last + reader.gate * (mix - last)
    with torch.no_grad():
      ref_p, ref_v = reference(hdm.policy), reference(hdm.value)
    assert got['dec_in'] is got['mix_out'][0] and got['head_in'] is got['mix_out'][1]   # no decoder square write-back here
    dp, dv = float((got['dec_in'] - ref_p).abs().max()), float((got['head_in'] - ref_v).abs().max())
    assert dp < 1e-5 and dv < 1e-5, (mode, dp, dv)
    assert float((ref_p - last).abs().max()) > 1e-3 and float((ref_v - ref_p).abs().max()) > 1e-3
    # separation. The value reader never reaches the policy. The policy reader moves the policy and, through the
    # decoder's pooled value inject (MoveTokenValueInject, move_tokens.v_inject: the value head reads the decoder's
    # tokens), the value; the heads that read only the head front end (uncertainty, q-deviation) do not move.
    base = tensors(forward(net, sq))
    names = ['policy', 'value', 'mlh', 'unc', 'value2', 'qdev_lower', 'qdev_upper', 'unc_policy']
    front_end_only = {'unc', 'qdev_lower', 'qdev_upper', 'unc_policy'}
    for which in ('policy', 'value'):
      alt = copy.deepcopy(net)
      with torch.no_grad():
        for n, p in getattr(alt.head_depth_mix, which).named_parameters():
          if n in ('coef', 'gate'):
            p.mul_(-1.5)
      out = tensors(forward(alt, sq))
      changed = {nm for nm, x, y in zip(names, base, out) if not torch.equal(x, y)}
      if which == 'policy':
        assert 'policy' in changed and not (changed & front_end_only), (mode, which, changed)
        assert changed <= {'policy', 'value', 'value2'}, (mode, which, changed)
      else:
        assert 'policy' not in changed and {'value'} | front_end_only <= changed, (mode, which, changed)
    print(f'(c) {mode}: depth states = layer outputs after the move-stream write-back (layers {L - K}..{L - 1}); decoder '
          f'squares == policy reader (max diff {dp:.1e}), head front end input == value reader ({dv:.1e}); the value '
          f'reader does not reach the policy; the policy reader moves the policy and (through the pooled value inject of the decoder) '
          f'the value, not the heads that read only the front end')


# --------------------------------------------------------------------------- (d) gradients
def grads(net, sq, batch):
  net.train()
  net.zero_grad(set_to_none=True)
  run_loss(net, batch, sq).backward()
  return {n: (None if p.grad is None else float(p.grad.abs().max())) for n, p in net.named_parameters()}


def test_gradients(nets):
  sq, batch = records(8), batch_for(8)
  for mode in MODES:
    net = copy.deepcopy(nets[mode][1])
    g0 = {n: v for n, v in grads(net, sq, batch).items() if n.startswith('head_depth_mix.')}
    assert all(v is not None for v in g0.values()), 'a new parameter is outside the graph at init'
    lead = [n for n in g0 if n.endswith(('.coef', '.gate'))]
    assert len(lead) == 2 and all(g0[n] > 0 for n in lead), g0
    zero_at_init = sorted(n for n, v in g0.items() if v == 0.0)
    expect_zero = sorted(n for n in g0 if n not in lead)     # norm gains; attn: + wq / wk / depth_bias
    assert zero_at_init == expect_zero, (zero_at_init, expect_zero)
    perturb(net)
    g1 = grads(net, sq, batch)
    assert not [n for n, v in g1.items() if v is None], [n for n, v in g1.items() if v is None]
    dead = [n for n, v in g1.items() if n.startswith('head_depth_mix.') and not v > 0]
    assert not dead, dead
    print(f'(d) {mode}: at init the gradient is non-zero on {", ".join(n.split("head_depth_mix.")[1] for n in lead)} and '
          f'exactly 0 on {", ".join(n.split("head_depth_mix.")[1] for n in zero_at_init)} (behind the zero coefficient / '
          f'gate); with the mix parameters off zero all {len(g0)} new tensors have a non-zero gradient; no parameter of '
          f'the net is without gradient ({len(g1)} tensors)')


# --------------------------------------------------------------------------- (e) optimizer partition
def test_partition(nets):
  from wd_partition import head_weight_matrix_names, partition_weight_decay
  preds = _muon_preds()
  src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py'), encoding='utf-8').read()
  fam = src[src.index('_HEAD_FAMILY = ('):src.index('_COUPLING_FAMILY = (')]
  assert "'head_depth_mix.'," in fam
  for mode in MODES:
    net = nets[mode][1]
    decay, no_decay = partition_weight_decay(net)     # asserts completeness
    new = {n: p for n, p in net.named_parameters() if n.startswith('head_depth_mix.')}
    in_decay = sorted(n for n in new if n in decay)
    assert in_decay == sorted(n for n in new if n.endswith(('.wq.weight', '.wk.weight'))), in_decay
    assert all(n in no_decay for n in new if n not in in_decay)
    assert not [n for n in head_weight_matrix_names(net, decay) if 'head_depth_mix' in n]
    for scope, pred in preds.items():
      for prefix in ('', '_orig_mod.', 'module._orig_mod.'):
        assert not [n for n, p in new.items() if pred(prefix + n, p)], (mode, scope)
    print(f'(e) {mode}: wd partition complete; decay: {[n.split("head_depth_mix.")[1] for n in in_decay] or "none"}; '
          f'no_decay: {len(new) - len(in_decay)} tensors (coefficients / gates / depth bias / depth-norm gains); AdamW '
          f'(not Muon) in all {len(preds)} Muon scopes; in the heads LR family')


# --------------------------------------------------------------------------- (f) compile, autocast
def test_compile_and_autocast(nets):
  sq, batch = records(8), batch_for(8)
  dynamo_off = os.environ.get('TORCHDYNAMO_DISABLE', '0') not in ('0', '')
  for mode in MODES:
    net = copy.deepcopy(nets[mode][1])
    perturb(net)
    net.train()
    eager = float(run_loss(net, batch, sq).detach())
    cnet = torch.compile(net)
    loss = run_loss(cnet, batch, sq)
    loss.backward()
    assert torch.isfinite(loss) and abs(float(loss.detach()) - eager) < 1e-4
    ref = tensors(forward(net, sq))
    out = tensors(forward(net, sq, bf16=True))
    assert all(torch.isfinite(o.float()).all() for o in out)
    rel = max(float((a.float() - b).abs().max() / (b.abs().max() + 1e-6)) for a, b in zip(out[:2], ref[:2]))
    assert rel < 0.15, rel
    print(f'(f) {mode}: torch.compile forward + backward loss {float(loss.detach()):.5f} == eager {eager:.5f}'
          f'{" (TORCHDYNAMO_DISABLE set: the compiled call ran eagerly)" if dynamo_off else ""}; bf16 autocast forward '
          f'finite, policy / value within {rel:.3f} (relative) of FP32')


# --------------------------------------------------------------------------- (g) export
class _MixOnly(torch.nn.Module):
  """HeadDepthMix alone as a graph: (trunk-end state, K-1 earlier raw states) -> (decoder squares, head squares)."""
  def __init__(self, hdm):
    super().__init__()
    self.hdm = hdm

  def forward(self, last, earlier):
    states = [earlier[:, j] for j in range(earlier.shape[1])]
    return self.hdm(last, states + [last])     # the final entry (trunk output before the final norm) is not read


def onnx_module(hdm, seed=3):
  """The module's own ops through the legacy (TorchScript-based) ONNX exporter, run in onnxruntime (FP32, dynamic
  batch). The WHOLE net is not exported to ONNX here: the legacy exporter writes a broken graph for this trunk form with
  or without HeadDepthMix (a baked shape in transformer_layer.0), and the production exporter (dynamo, save_model.py)
  needs onnxscript / onnx_ir."""
  import shutil
  import tempfile
  import onnx
  import onnxruntime as ort
  g = torch.Generator().manual_seed(seed)
  d_model = D
  mk = lambda b: (torch.randn(b, 64, d_model, generator=g), torch.randn(b, hdm.K - 1, 64, d_model, generator=g) * 3)
  d = tempfile.mkdtemp(prefix='hdm_onnx_')
  try:
    path = os.path.join(d, 'm.onnx')
    m = _MixOnly(hdm).eval()
    quiet(torch.onnx.export, m, mk(16), path, dynamo=False, do_constant_folding=True, export_params=True,
          opset_version=18, input_names=['last', 'earlier'], output_names=['decoder_squares', 'head_squares'],
          dynamic_axes={'last': {0: 'batch_size'}, 'earlier': {0: 'batch_size'}})
    last, earlier = mk(5)
    outs = ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'last': last.numpy(), 'earlier': earlier.numpy()})
    with torch.no_grad():
      want = m(last, earlier)
    worst = max(float((torch.from_numpy(o) - t).abs().max()) for o, t in zip(outs, want))
    assert worst < 1e-4, worst
    return worst, sorted({n.op_type for n in onnx.load(path).graph.node})
  finally:
    shutil.rmtree(d, ignore_errors=True)


def test_export(nets):
  sq = records(8)
  try:
    import onnx          # noqa: F401
    import onnxruntime   # noqa: F401
    have_onnx = True
  except ImportError:
    have_onnx = False
  for mode in MODES:
    net = copy.deepcopy(nets[mode][1])
    perturb(net)
    net.eval()
    ref = None
    for cap in (0, 80):
      m = copy.deepcopy(net)
      if cap:
        quiet(m.move_tokens.set_export_max, cap)
      m.eval()
      with torch.no_grad():
        want = tensors(m(sq, None))
        ts, _ = quiet(torch.jit.trace, _SquaresOnly(m).eval(), (torch.rand(16, 64, sq.shape[-1]),), check_trace=False)
        got = tensors(ts(sq))
      worst = max(float((a - b).abs().max()) / max(1.0, float(b.abs().max())) for a, b in zip(got, want))
      assert len(got) == len(want) and worst < 1e-5, (mode, cap, worst)
      if ref is None:
        ref = want
      else:
        assert all(float((a - b).abs().max()) < 1e-5 for a, b in zip(want[:2], ref[:2])), 'capped != uncapped'
      line = f'(g) {mode}, move tokens {"capped at 80" if cap else "uncapped (96)"}: TorchScript trace (batch 16) == eager on batch 8, worst rel diff {worst:.1e}'
      print(line)
    if have_onnx:
      w, ops = onnx_module(net.head_depth_mix)
      print(f'(g) {mode}: the module alone through the legacy ONNX exporter (opset 18, dynamic batch) in onnxruntime == '
            f'torch, max diff {w:.1e}; op types: {", ".join(ops)}')
  if not have_onnx:
    print('(g) onnx / onnxruntime not installed: ONNX NOT exercised')


# --------------------------------------------------------------------------- (h) refusals
def test_refusals():
  full = lambda over: {**VDEEP_NET, **SMALL, **over}
  cases = [
    ({'HeadDepthMix': 'static', 'HeadDepthMixLayers': L + 1}, 'HeadDepthMixLayers must be in [2, NumLayers]'),
    ({'HeadDepthMix': 'attn', 'HeadDepthMixLayers': 1}, 'HeadDepthMixLayers must be in [2, NumLayers]'),
    ({'HeadDepthMix': 'attn', 'HeadDepthMixLayers': 2.0}, 'must be an integer'),
    ({'HeadDepthMixLayers': 3}, 'HeadDepthMix is off'),
    ({'HeadDepthMix': 'softmax'}, "must be 'none', 'static' or 'attn'"),
    ({'HeadDepthMix': 'static', 'PolicyDepthAttention': 1}, 'PolicyDepthAttention'),
  ]
  for over, what in cases:
    net_def = full(over)
    try:
      _config(net_def)
    except ValueError as e:
      assert what in str(e), (what, str(e))
    else:
      raise AssertionError(f'not refused: {over}')
  cfg = _config(full({'HeadDepthMix': 'static'}))
  assert cfg.NetDef_HeadDepthMix == 'static' and cfg.NetDef_HeadDepthMixLayers == 4          # default K
  cfg = _config(full({}))
  assert cfg.NetDef_HeadDepthMix == 'none' and cfg.NetDef_HeadDepthMixLayers == 0
  print(f'(h) {len(cases)} refusals (K > NumLayers, K < 2, non-integer K, stray K, unknown mode, PolicyDepthAttention); '
        f'default K = 4')


def cost_table():
  print('cost (K = 4, two readers, RMSNorm depth norms): added parameters')
  for d, layers in ((256, 8), (768, 24)):
    print(f'  {d} x {layers}: static {expected_params("static", d, 4):,}; attn {expected_params("attn", d, 4):,}')


if __name__ == '__main__':
  torch.set_num_threads(8)
  test_off()
  nets = test_identity_at_init()
  test_readers(nets)
  test_gradients(nets)
  test_partition(nets)
  test_compile_and_autocast(nets)
  test_export(nets)
  test_refusals()
  cost_table()
  print('test_head_depth_mix: OK')
