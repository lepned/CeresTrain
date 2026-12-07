"""test_ms_total_clip.py: the move stream's per-head clip covers the TOTAL logit (q.k + relation terms) and the norm-gain
cap (MoveStreamBlock._clip_relation_tables / clamp_norm_scales, 2026-12-07). CPU, a few seconds."""
import torch
from move_stream import MoveStreamBlock

torch.manual_seed(0)
B, M, S, DS, H = 4, 20, 96, 64, 8
blk = MoveStreamBlock(DS, S, H, 2, 'RMSNorm', relations=True, write_back=True).double()
with torch.no_grad():
  for rel in (blk.rel_x, blk.rel_w):
    rel.C1.normal_(0, 3.0); rel.Pq.normal_(0, 0.8)
  blk.wo.weight.normal_(0, 0.05)
  blk.ln_m.scale.mul_(torch.linspace(0.5, 9.0, DS, dtype=torch.float64))
x = torch.randn(B, M, DS, dtype=torch.float64); flow = torch.randn(B, 64, S, dtype=torch.float64)
kb = torch.zeros(B, 1, 1, M, dtype=torch.float64); kb[:, :, :, 15:] = -1e4
R = (torch.rand(B, M, 6, 64) < 0.2).double(); av = torch.ones(B, dtype=torch.bool)


def maxima():
  blk._last_max_logit = None; blk.train(); blk.qk_clip_monitor = True
  out = blk(x, flow, kb, av, R)
  return blk._last_max_logit.clone(), out


import copy
blk0 = copy.deepcopy(blk)
m0, _ = maxima()
# A clip of one attention changes the inputs of the later ones, so each direction is checked alone: only its heads are
# reported above tau (cross = slot 0, write = slot 2); every other head must keep its logits bit for bit.
for name, lo in (('cross', 0), ('write', 2 * H)):
  blk.load_state_dict(blk0.state_dict())
  tau = float(m0[lo:lo + H].min()) * 0.6
  fake = torch.full_like(m0, tau * 0.5); fake[lo:lo + H] = m0[lo:lo + H]
  blk._last_max_logit = fake
  n = blk.apply_qk_clip(tau)
  m1, _ = maxima()
  err = float((m1[lo:lo + H] - tau).abs().max())
  print(f'{name}: heads clipped {n} of {H}; tau {tau:.3f}; max total logit before {float(m0[lo:lo + H].max()):.3f} '
        f'after {float(m1[lo:lo + H].max()):.3f}; max |after - tau| {err:.2e}')
  assert n == H and err < 1e-5 * max(1.0, tau), 'the clip must scale the total logit of a clipped head to exactly tau'
  if lo > 0:
    assert torch.equal(m1[:lo], m0[:lo]), 'earlier attentions must be untouched'
blk._last_max_logit = torch.full_like(m0, 1.0); assert blk.apply_qk_clip(2.0) == 0
# norm-gain cap
before = blk.ln_m.scale.clone(); k = blk.clamp_norm_scales(4.0)
assert k == int((before.abs() > 4).sum()) and float(blk.ln_m.scale.abs().max()) <= 4.0
assert torch.equal(blk.ln_m.scale[before.abs() <= 4], before[before.abs() <= 4]) and blk.clamp_norm_scales(4.0) == 0
print(f'norm gains clamped {k}; PASS')
