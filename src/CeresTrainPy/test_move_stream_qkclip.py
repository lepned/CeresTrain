"""QK-clip and max-logit monitor of the move stream (move_stream.MoveStreamBlock; 2026-12-01).

Background: a 768x24 run with the move stream collapsed at ~107M positions, 7M after reaching peak LR. The first gradient
blow-up was in the last stream blocks' write-back attention, which (like the stream's cross and self attentions) had no
QK-norm, no QK-clip and no logit monitor; its max q.k logit sat at 46-56 against 21-33 for the other attentions. The block
now carries the same per-head QK-clip interface as DotProductAttention (num_heads, _last_max_logit, apply_qk_clip), and
train.py arms it with the trunk's QKClipTau and logs MSQK lines / TB ms_qk_max_*.

Checks (CPU, float32): (1) the monitor only reads: outputs with the monitor on equal the outputs with it off, in train and
eval mode; (2) the stash equals a hand-computed max of the pure q.k score per head (invalid move tokens masked as keys and
queries, relation terms excluded) for all three attentions; (3) apply_qk_clip brings exactly the heads above tau down to
tau and leaves the rest untouched; (4) the [3 x heads] stash property round-trips (the DDP sync writes it back).

  python test_move_stream_qkclip.py
"""
import torch
import torch.nn.functional as F

from move_stream import MoveStreamBlock


def _inputs(B=6, M=80, ds=256, S=768, seed=0):
  g = torch.Generator().manual_seed(seed)
  x = torch.randn(B, M, ds, generator=g); flow = torch.randn(B, 64, S, generator=g)
  valid = torch.rand(B, M, generator=g) < 0.5
  valid[0] = False                      # a board without candidates
  valid[1, :3] = True
  key_bias = ((~valid).float() * -1e4).reshape(B, 1, 1, M)
  R = (torch.rand(B, M, 6, 64, generator=g) < 0.2).float()
  return x, flow, key_bias, valid.any(1), R


def _hand_max(blk, x, flow, key_bias, R):
  h, sc = blk._heads, blk.scale
  fn = blk.ln_s(flow); qmask = key_bias.transpose(2, 3)
  qh = h(blk.xq(blk.ln1(x))); k, v = blk.xkv(fn).chunk(2, dim=-1)
  s0 = torch.matmul(qh, h(k).transpose(2, 3)) * sc + qmask
  x1 = x + blk.xproj(blk._attn(qh, h(k), h(v), blk.rel_x.bias(qh, R)))
  q, k, v = blk.qkv(blk.ln2(x1)).chunk(3, dim=-1)
  s1 = torch.matmul(h(q), h(k).transpose(2, 3)) * sc + key_bias + qmask
  x2 = x1 + blk.proj(blk._attn(h(q), h(k), h(v), key_bias))
  g, u = blk.ffn_in(blk.ln3(x2)).chunk(2, dim=-1)
  x3 = x2 + blk.ffn_out(F.silu(g) * u)
  k, v = blk.wkv(blk.ln_m(x3)).chunk(2, dim=-1)
  s2 = torch.matmul(h(blk.wq(fn)), h(k).transpose(2, 3)) * sc + key_bias
  return torch.cat([s.amax(dim=(0, 2, 3)) for s in (s0, s1, s2)])


def main():
  torch.manual_seed(0)
  H = 8
  blk = MoveStreamBlock(256, 768, H, 2, 'RMSNorm', True, True)
  with torch.no_grad():
    for p in blk.parameters():
      p.normal_(0, 0.08)               # every weight non-zero, incl. the zero-init write-back output and relation terms
  x, flow, key_bias, any_valid, R = _inputs()

  for mode in ('train', 'eval'):
    getattr(blk, mode)()
    blk.qk_clip_monitor = False
    xa, fa = blk(x, flow, key_bias, any_valid, R)
    blk.qk_clip_monitor = True
    xb, fb = blk(x, flow, key_bias, any_valid, R)
    assert torch.equal(xa, xb) and torch.equal(fa, fb), f'{mode}: the monitor changed the outputs'
    if mode == 'eval':
      assert blk._last_max_logit is not None, 'stash kept from the train-mode call'
  print('1 monitor is read-only (train and eval): ok')

  st = blk._last_max_logit
  assert st.shape == (3 * H,), st.shape
  blk.qk_clip_monitor = False
  with torch.no_grad():
    hm = _hand_max(blk, x, flow, key_bias, R)
  assert torch.allclose(st, hm, atol=1e-5, rtol=1e-5), float((st - hm).abs().max())
  print(f'2 stash == hand-computed masked q.k max for cross / self / write: ok (max diff {float((st - hm).abs().max()):.1e})')

  tau = float(st.median()) * 0.97
  blk._last_max_logit = st.clone()
  n = blk.apply_qk_clip(tau)
  assert blk._last_max_logit is None, 'apply_qk_clip must reset the stash'
  with torch.no_grad():
    hm2 = _hand_max(blk, x, flow, key_bias, R)
  expect = torch.minimum(st, torch.full_like(st, tau))
  assert n == int((st > tau * 1.0001).sum()), n
  assert torch.allclose(hm2, expect, atol=1e-4, rtol=1e-4), float((hm2 - expect).abs().max())
  print(f'3 clip at tau {tau:.4f}: {n} heads clipped to tau, others unchanged: ok')

  v = torch.arange(3 * H, dtype=torch.float32)
  blk._last_max_logit = v
  assert torch.equal(blk._last_max_logit, v) and torch.equal(blk._mx2, v[2 * H:])
  blk._mx1 = None
  assert torch.equal(blk._last_max_logit[H:2 * H], torch.zeros(H))
  print('4 stash property round-trips: ok')
  print('ALL PASS')


if __name__ == '__main__':
  main()
