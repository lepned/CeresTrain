"""Unit tests of QK-norm without a learnable gain (NetDef QKNormLearnableScale false; rms_norm.RMSNorm
learnable_scale, dot_product_attention qLN / kLN). Small nets, CPU.

  (a) RMSNorm(learnable_scale=False): no parameter, `scale` a persistent buffer of ones, forward bit-identical to the
      learnable form at initialisation, no gradient reaches it
  (b) net with the key false vs the default: same state-dict keys and values at initialisation, bit-identical
      forward; the ONLY parameters that disappear are the qLN / kLN gains; the default net is unchanged
  (c) weight-decay partition complete without the gains; the Muon scope predicates and train.py's 'fry' no-decay set
      do not need them; Muon steps train the net and leave the fixed gains at exactly 1
  (d) QK-clip: the monitor stashes, apply_qk_clip is inert on QK-norm layers (as before) and resets the stash; with a
      fixed gain the q.k logits are bounded by sqrt(q/k width)
  (e) grouped-query attention and the BT6 flat form with the key false; refusals
  (f) exports: state dict round trip (also learnable checkpoint -> fixed net: keys match), ONNX == net, the BT6 terms
      export (reads qLN.scale / kLN.scale) == net

  python test_qknorm_fixed_scale.py
"""
import math
import os
import re
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')   # muon.py compiles its Newton-Schulz step: run it eagerly (no C compiler needed)

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_bt6_hybrid import batch_for, run_loss
from test_fry_blocks import ALL, OPT, OPT_HLG, PLAIN, build, game_boards, recs_of, refused
from rms_norm import RMSNorm

FIXED = {'QKNormLearnableScale': False}


def qk_norms(net):
  return [(n, m) for n, m in net.named_modules() if n.endswith('.qLN') or n.endswith('.kLN')]


def test_rmsnorm():
  a, b = RMSNorm(24, eps=1e-5), RMSNorm(24, eps=1e-5, learnable_scale=False)
  assert [n for n, _ in a.named_parameters()] == ['scale'] and list(b.parameters()) == []
  assert list(a.state_dict()) == list(b.state_dict()) == ['scale']
  assert torch.equal(b.scale, torch.ones(24)) and not b.scale.requires_grad
  x = torch.randn(5, 7, 24, generator=torch.Generator().manual_seed(1)) * 3
  assert torch.equal(a(x), b(x)), 'forward differs from the learnable form at initialisation'
  xg = x.clone().requires_grad_(True)
  b(xg).sum().backward()
  assert xg.grad is not None and b.scale.grad is None
  b.load_state_dict(a.state_dict())
  assert RMSNorm(24).learnable_scale and not b.learnable_scale
  print('(a) RMSNorm(learnable_scale=False): no parameter, buffer of ones under the same state-dict key, forward '
        'bit-identical at initialisation')


def test_net_identity():
  sq = recs_of(game_boards(6))
  for tag, base in (('plain', PLAIN), ('all Fry blocks (grouped-query, own q/k width)', ALL)):
    opt = OPT_HLG if base is ALL else OPT
    learn, fixed = build(base, opt), build({**base, **FIXED}, opt)
    sd_l, sd_f = learn.state_dict(), fixed.state_dict()
    assert list(sd_l) == list(sd_f), 'state-dict keys differ'
    assert all(torch.equal(sd_l[k], sd_f[k]) for k in sd_l), 'initial values differ (RNG stream moved?)'
    pl, pf = dict(learn.named_parameters()), dict(fixed.named_parameters())
    gone = sorted(set(pl) - set(pf))
    assert not (set(pf) - set(pl))
    assert gone and all(re.fullmatch(r'transformer_layer\.\d+\.attention\.[qk]LN\.scale', n) for n in gone), gone
    assert len(gone) == 2 * len(learn.transformer_layer)
    assert all(not m.learnable_scale and not list(m.parameters()) for _, m in qk_norms(fixed))
    assert all(m.learnable_scale for _, m in qk_norms(learn))
    learn.eval(); fixed.eval()
    with torch.no_grad():
      ol, of = learn(sq, None), fixed(sq, None)
    assert all(torch.equal(x, y) for x, y in zip(ol, of) if torch.is_tensor(x)), 'forward differs at initialisation'
    print(f'(b) {tag}: same state-dict keys and initial values, bit-identical forward; parameters removed: '
          f'{len(gone)} (qLN / kLN gains only)')
  # default == explicit True
  a, b = build(PLAIN), build({**PLAIN, 'QKNormLearnableScale': True})
  assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]


def test_optimizer():
  from muon import Muon
  from wd_partition import partition_weight_decay, norm_owned_param_names
  src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py'), encoding='utf-8').read()
  assert "any('.qLN.' in pn or 'input_skip' in pn for pn in param_dict)" in src, 'train.py: the fry no-decay guard changed'
  learn, net = build(PLAIN), build({**PLAIN, **FIXED})
  d0, nd0 = partition_weight_decay(learn)
  d1, nd1 = partition_weight_decay(net)           # asserts completeness
  qk = {n for n in nd0 if '.qLN.' in n or '.kLN.' in n}
  assert qk and d1 == d0 and nd1 == nd0 - qk, 'the partition must differ by the QK-norm gains only'
  assert not any('.qLN.' in n or '.kLN.' in n for n in norm_owned_param_names(net))
  named = dict(net.named_parameters())
  # train.py's 'fry' no-decay set and its guard: empty set, and the guard does not fire (no .qLN. / input_skip names)
  fry_nd = {pn for pn in named if '.qLN.' in pn or '.kLN.' in pn or pn.endswith('input_skip_a') or pn.endswith('input_skip_b')}
  assert not fry_nd and not any('.qLN.' in pn or 'input_skip' in pn for pn in named)
  # Muon / internal AdamW split as the 'all-non-trunk' scope forms it; no_decay honoured
  muon = [p for n, p in named.items() if p.ndim == 2 and 'embedding' not in n and 'transformer_layer' in n]
  mu_ids = {id(p) for p in muon}
  adamw = [p for p in named.values() if id(p) not in mu_ids]
  opt = Muon(lr=2e-3, wd=0.05, momentum=0.95, adamw_betas=(0.9, 0.999), muon_params=muon, adamw_params=adamw,
             wd_scales={named[n]: 0.0 for n in nd1})
  opt_ids = {id(p) for g in opt.param_groups for p in g['params']}
  for _, m in qk_norms(net):
    assert id(m.scale) not in opt_ids, 'a fixed QK-norm gain is in an optimizer group'
  sq, batch = recs_of(game_boards(8)), batch_for(8)
  net.train()
  losses = []
  for _ in range(6):
    opt.zero_grad()
    loss = run_loss(net, batch, sq)
    loss.backward()
    opt.step()
    losses.append(float(loss))
  assert all(math.isfinite(l) for l in losses) and losses[-1] < losses[0], losses
  assert all(torch.equal(m.scale, torch.ones_like(m.scale)) and m.scale.grad is None for _, m in qk_norms(net))
  print(f'(c) optimizer: partition complete and equal to the default minus {len(qk)} QK-norm gains; Muon + internal AdamW '
        f'take the net ({len(muon)} / {len(adamw)} tensors), loss {losses[0]:.4f} -> {losses[-1]:.4f}, fixed gains stay 1')


def test_qk_clip():
  net = build({**PLAIN, **FIXED})
  atts = [l.attention for l in net.transformer_layer]
  for a in atts:
    a.qk_clip_monitor = True
  sq = recs_of(game_boards(8))
  # large q / k projections: with a learnable gain at 1 or a fixed one the normalised logits cannot follow
  with torch.no_grad():
    for a in atts:
      a.qkv.weight.mul_(50.0)
  net.train()
  with torch.no_grad():
    net(sq, None)
  for a in atts:
    m = a._last_max_logit
    assert m is not None and m.shape == (a.num_heads,)
    width = a.qLN.d_model
    assert float(m.max()) <= math.sqrt(width) * (1 + 1e-4), (float(m.max()), math.sqrt(width))
    w0 = a.qkv.weight.detach().clone()
    assert a.apply_qk_clip(1e-3) == 0 and a._last_max_logit is None, 'QK-clip must stay inert under QK-norm and reset'
    assert torch.equal(a.qkv.weight, w0) and torch.equal(a.qLN.scale, torch.ones_like(a.qLN.scale))
  print(f'(d) QK-clip: monitor stashes per head; apply_qk_clip inert (weights and gains untouched) and resets; '
        f'max q.k logit <= sqrt(width) = {math.sqrt(atts[0].qLN.d_model):.2f} with the fixed gain')


def test_refusals():
  refused({**PLAIN, **FIXED, 'UseQKNorm': False}, 'needs UseQKNorm')
  refused({**PLAIN, **FIXED, 'NormType': 'LayerNorm'}, 'needs NormType RMSNorm')
  print('(e) refusals: QKNormLearnableScale false without UseQKNorm / with NormType LayerNorm')


class SquaresOnly(torch.nn.Module):
  def __init__(self, net):
    super().__init__()
    self.net = net

  def forward(self, squares):
    out = self.net(squares, None)
    return out[0], out[1]


def test_exports():
  import numpy as np
  import onnx
  import onnxruntime as ort
  sq = recs_of(game_boards(6))
  net = build({**PLAIN, **FIXED})
  net.eval()
  with torch.no_grad():
    ref = net(sq, None)
  # state dict round trip; a checkpoint of the LEARNABLE form loads into the fixed net (same keys)
  twin = build({**PLAIN, **FIXED})
  twin.load_state_dict(net.state_dict())
  twin.eval()
  with torch.no_grad():
    assert all(torch.equal(x, y) for x, y in zip(ref, twin(sq, None)) if torch.is_tensor(x))
  learn = build(PLAIN)
  missing, unexpected = twin.load_state_dict(learn.state_dict(), strict=True)
  assert not missing and not unexpected
  # ONNX: the gain stays in the graph as a constant of ones (the decomposed norm chain keeps its form)
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, 'net.onnx')
    torch.onnx.export(SquaresOnly(net), (sq[:2],), path, do_constant_folding=True, export_params=True, opset_version=18,
                      input_names=['squares'], output_names=['policy', 'value'], dynamo=False,
                      dynamic_axes={'squares': {0: 'b'}, 'policy': {0: 'b'}, 'value': {0: 'b'}})
    model = onnx.load(path)
    got = ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'squares': sq.numpy()})
  dp = float(np.abs(got[0] - ref[0].numpy()).max()); dv = float(np.abs(got[1] - ref[1].numpy()).max())
  assert dp < 1e-3 and dv < 1e-3, (dp, dv)
  ones = [t.name for t in model.graph.initializer if 'LN.scale' in t.name]
  print(f'(f) state dict round trip (and learnable checkpoint -> fixed net); ONNX == net (policy {dp:.1e}, value {dv:.1e}; '
        f'{len(ones)} qLN / kLN scale initializers kept by name)')
  # the BT6 terms export reads att.qLN / att.kLN through `.scale`
  import test_bt6_flat_export as X
  X.check('    BT6 terms export, fry form with fixed QK-norm gains', {**X.FRY, **FIXED})


if __name__ == '__main__':
  test_rmsnorm()
  test_net_identity()
  test_optimizer()
  test_qk_clip()
  test_refusals()
  test_exports()
  print('ALL OK')
