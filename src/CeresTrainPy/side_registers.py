"""Side registers (2026-11-28; NetDef SideRegisters / SideRegisterLayers / SideRegisterDim / SideRegisterToValue).

R learned global register vectors that live OUTSIDE the 64 x 64 square attention: they are never part of the trunk's
token sequence, so the square attention (and every kernel / plugin that implements it) is unchanged. After a selected
trunk layer has done its normal square update:

  READ   r <- r + O_r MHA(q = Q_r rms(r), k = K_r rms(x), v = V_r rms(x))      R x 64 cross-attention
         r <- r + W_2 SiLU(W_1 rms(r))                                          register FFN
  WRITE  x <- x + O_w MHA(q = Q_w rms(x), k = K_w rms(r), v = V_w rms(r))      64 x R cross-attention, O_w ZERO-INIT

so at init the squares (and every output) equal the net without side registers exactly. rms(x) is one square norm per
block, shared by the read's keys / values and the write's queries.

The square-side projections are folded onto the register side (exact linear algebra, not an approximation):
  read scores  q_h . (K_h x_s)        = (K_h^T q_h) . x_s          -> R x D per head instead of 64 x d_r
  read values  A_h (x V_h^T)          = (A_h x) V_h^T
  write scores (Q_h x_s) . k_h        = x_s . (Q_h^T k_h)
  write output O_w [A_h v_h]_h        = sum_h A_h (v_h O_h^T)        (all heads in one [64, H R] x [H R, D] MatMul)
so no projection ever runs over the 64 squares: per layer 4 MatMuls of 64 x (H R) x D plus R-row GEMMs
(see side_register_macs).

Initial registers: R learned vectors, std 0.02, drawn from a forked RNG stream (ceres_net). They are not projected
from the board: the first READ makes them position-dependent, so a pooled-board initialisation would duplicate it.
The queries are RMS-normalised, so the init scale only sets how much the learned prior weighs against the content
read into the residual; small = the registers start as summaries of the squares.

Export: MatMul / Softmax / Reshape / Transpose / Mul / Sigmoid only; static shapes (R fixed), no data-dependent ops.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rms_norm import RMSNorm

SIDE_REGISTER_HEADS = 4
SIDE_REGISTER_INIT_STD = 0.02


class SideRegisterBlock(nn.Module):
  def __init__(self, dim: int, rdim: int, heads: int = SIDE_REGISTER_HEADS, eps: float = 1e-6, ffn_mult: int = 2):
    super().__init__()
    assert rdim % heads == 0, f'SideRegisterDim {rdim} must be divisible by {heads} heads'
    self.dim, self.rdim, self.heads, self.hd = dim, rdim, heads, rdim // heads
    self.scale = 1.0 / math.sqrt(self.hd)
    self.norm_sq = RMSNorm(dim, eps)
    # READ (registers <- squares)
    self.norm_read = RMSNorm(rdim, eps)
    self.read_q = nn.Linear(rdim, rdim, bias=False)
    self.read_k = nn.Linear(dim, rdim, bias=False)
    self.read_v = nn.Linear(dim, rdim, bias=False)
    self.read_o = nn.Linear(rdim, rdim, bias=False)
    # register FFN
    self.norm_ffn = RMSNorm(rdim, eps)
    self.ffn_in = nn.Linear(rdim, ffn_mult * rdim, bias=False)
    self.ffn_out = nn.Linear(ffn_mult * rdim, rdim, bias=False)
    # WRITE (squares <- registers)
    self.norm_write = RMSNorm(rdim, eps)
    self.write_q = nn.Linear(dim, rdim, bias=False)
    self.write_k = nn.Linear(rdim, rdim, bias=False)
    self.write_v = nn.Linear(rdim, rdim, bias=False)
    self.write_o = nn.Linear(rdim, dim, bias=False)
    nn.init.zeros_(self.write_o.weight)

  def _heads(self, t):
    """[B, R, d_r] -> [B, H, R, hd]"""
    B, R, _ = t.shape
    return t.reshape(B, R, self.heads, self.hd).transpose(1, 2)

  def forward(self, x, r):
    """x [B, 64, D] square states (after the layer), r [B, R, d_r] registers -> (x', r')."""
    B, S, D = x.shape
    R, H, hd = r.shape[1], self.heads, self.hd
    xn = self.norm_sq(x)
    xn_t = xn.transpose(1, 2)                                                           # [B, D, 64]

    # READ: scores_h = (K_h^T q_h) . xn ; output_h = (A_h xn) V_h^T
    q = self._heads(self.read_q(self.norm_read(r)))                                   # [B, H, R, hd]
    qk = torch.matmul(q, self.read_k.weight.reshape(H, hd, D)) * self.scale             # [B, H, R, D]
    a = torch.softmax(torch.matmul(qk.reshape(B, H * R, D), xn_t), dim=-1)            # [B, H R, 64]
    ctx = torch.matmul(a, xn).reshape(B, H, R, D)                                      # [B, H, R, D]
    o = torch.matmul(ctx, self.read_v.weight.reshape(H, hd, D).transpose(1, 2))         # [B, H, R, hd]
    r = r + self.read_o(o.transpose(1, 2).reshape(B, R, self.rdim)).to(r.dtype)
    r = r + self.ffn_out(F.silu(self.ffn_in(self.norm_ffn(r)))).to(r.dtype)

    # WRITE: scores_h = xn . (Q_h^T k_h) ; output = sum_h A_h (v_h O_h^T)
    rn = self.norm_write(r)
    k = self._heads(self.write_k(rn))                                                  # [B, H, R, hd]
    kq = torch.matmul(k, self.write_q.weight.reshape(H, hd, D)) * self.scale            # [B, H, R, D]
    s = torch.matmul(xn, kq.reshape(B, H * R, D).transpose(1, 2))                      # [B, 64, H R]
    a = torch.softmax(s.reshape(B, S, H, R), dim=-1).reshape(B, S, H * R)
    v = self._heads(self.write_v(rn))                                                  # [B, H, R, hd]
    vo = torch.matmul(v, self.write_o.weight.t().reshape(H, hd, D))                    # [B, H, R, D]
    y = torch.matmul(a, vo.reshape(B, H * R, D))                                       # [B, 64, D]
    return x + y.to(x.dtype), r

  def forward_reference(self, x, r):
    """The same block written the textbook way (square-side projections, per-head attention): for the tests."""
    B, S, D = x.shape
    R, H, hd = r.shape[1], self.heads, self.hd
    xn = self.norm_sq(x)
    q = self._heads(self.read_q(self.norm_read(r)))
    k = self._heads(self.read_k(xn))
    v = self._heads(self.read_v(xn))
    a = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)       # [B, H, R, 64]
    r = r + self.read_o(torch.matmul(a, v).transpose(1, 2).reshape(B, R, self.rdim))
    r = r + self.ffn_out(F.silu(self.ffn_in(self.norm_ffn(r))))
    rn = self.norm_write(r)
    q = self._heads(self.write_q(xn))
    k = self._heads(self.write_k(rn))
    v = self._heads(self.write_v(rn))
    a = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)       # [B, H, 64, R]
    return x + self.write_o(torch.matmul(a, v).transpose(1, 2).reshape(B, S, self.rdim)), r


class SideRegisters(nn.Module):
  """The initial registers and one SideRegisterBlock per selected trunk layer (keys = layer index as str)."""
  def __init__(self, dim: int, num_registers: int, rdim: int, layers, eps: float = 1e-6):
    super().__init__()
    self.num_registers, self.rdim, self.layers = num_registers, rdim, list(layers)
    self.init_regs = nn.Parameter(torch.randn(num_registers, rdim) * SIDE_REGISTER_INIT_STD)
    self.blocks = nn.ModuleDict({str(i): SideRegisterBlock(dim, rdim, eps=eps) for i in self.layers})

  def start(self, batch_size: int, dtype):
    return self.init_regs.to(dtype).unsqueeze(0).expand(batch_size, -1, -1)

  def has(self, i: int) -> bool:
    return str(i) in self.blocks

  def step(self, i: int, x, r):
    return self.blocks[str(i)](x, r)


def side_register_macs(dim: int, rdim: int, num_registers: int, heads: int = SIDE_REGISTER_HEADS, ffn_mult: int = 2,
                       squares: int = 64):
  """Multiply-accumulates per position of one SideRegisterBlock (the folded forward above)."""
  R, D, H = num_registers, dim, heads
  proj_r = R * rdim * rdim                        # one d_r x d_r projection on the registers
  fold = R * rdim * D                             # one per-head fold (K^T q, Q^T k, v O^T, ctx V^T)
  attn = squares * H * R * D                      # one [64 x H R] x D matmul (scores or weighted sum)
  read = 2 * proj_r + 2 * fold + 2 * attn         # read_q, read_o; qk, ctx V^T; scores, A xn
  ffn = 2 * R * rdim * ffn_mult * rdim
  write = 2 * proj_r + 2 * fold + 2 * attn        # write_k, write_v; kq, vo; scores, A vo
  return read + ffn + write
