"""Board-geometry mixing blocks for the trunk (2026-11-28, puzzle-ladder night builds). Both run AFTER chosen trunk
layers and add to the residual through a zero-initialised output projection, so a net with them equals its control
at init. Square order = the record's: token t = square t of the side-to-move frame board (a1 = 0, file = t % 8,
rank = t // 8).

BoardConv (NetDef BoardConvLayers / BoardConvChannels):
  u = W_in rms(x)                       [B, 64, C]
  u -> [B, C, 8, 8]; c = depthwise 5 x 5 convolution whose kernel has only 17 live taps: the 3 x 3 king zone (centre
      included) and the 8 knight offsets; the kernel [C, 17] is laid into 5 x 5 by a fixed 0/1 matrix [17, 25]
  y = W_out SiLU(W_mix c)               W_out zero-init
  Convolutions SUM over neighbours, so they can count (king zone, flights, pawn chains); attention averages.

RayScan (NetDef RayScanLayers / RayScanChannels):
  Per square s and each of the 8 directions d, the squares r_1, r_2, ... (up to 7) along the ray from s.
  u = W_u rms(x), g = sigmoid(W_g rms(x)), both [B, 64, 8, C] (per direction its own C channels).
  h[s, d] = u[r_1] + g[r_1] u[r_2] + g[r_1] g[r_2] u[r_3] + ...       (a gated linear recurrence along the ray,
            run from the far end inwards: h_k = u_k + g_k h_{k+1}; a gate near 0 on a square hides what lies behind)
  Computed without a loop over squares: h = u[next] + g[next] h[next] with next = the neighbour along d (the
  first gather masked to 0 off the board), solved by 3 pointer-doubling steps over FIXED index tables (next^1, ^2, ^4):
      b <- b + A * b[P_k],  A <- A * A[P_k]          (8 >= 7 steps covered)
  every step one index_select of the flattened (square, direction) rows; then y = W_out h (zero-init).
  Direction order is the point: attention cannot tell "in front of" from "behind".

Export: Gather / Mul / Add / MatMul / Conv / Sigmoid only; no loops.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rms_norm import RMSNorm

# 8 directions as (file step, rank step): N, S, E, W, NE, NW, SE, SW
RAY_DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1))
KNIGHT_OFFSETS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))   # (file, rank)
KING_ZONE = tuple((df, dr) for dr in (-1, 0, 1) for df in (-1, 0, 1))                         # 9 taps, centre = 4
CONV_TAPS = KING_ZONE + KNIGHT_OFFSETS                                                        # 17 taps


def ray_next_table():
  """[8, 65] long: next[d, s] = the square one step from s in direction d, 64 when off the board (64 -> 64)."""
  t = torch.full((8, 65), 64, dtype=torch.long)
  for d, (df, dr) in enumerate(RAY_DIRS):
    for s in range(64):
      f, r = s % 8 + df, s // 8 + dr
      if 0 <= f < 8 and 0 <= r < 8:
        t[d, s] = r * 8 + f
  return t


def ray_squares(s, d):
  """Reference helper: the squares along direction d from s, nearest first."""
  out = []
  df, dr = RAY_DIRS[d]
  f, r = s % 8 + df, s // 8 + dr
  while 0 <= f < 8 and 0 <= r < 8:
    out.append(r * 8 + f)
    f, r = f + df, r + dr
  return out


def conv_tap_matrix():
  """[17, 25] 0/1: tap k of CONV_TAPS -> its cell of the 5 x 5 kernel. conv2d is a cross-correlation:
  y[r, f] = sum w[i, j] x[r + i - 2, f + j - 2], so the tap (df, dr) sits at row dr + 2 (rank), column df + 2 (file)."""
  m = torch.zeros(len(CONV_TAPS), 25)
  for k, (df, dr) in enumerate(CONV_TAPS):
    m[k, (dr + 2) * 5 + (df + 2)] = 1.0
  return m


class BoardConv(nn.Module):
  def __init__(self, dim: int, channels: int = 128, eps: float = 1e-6):
    super().__init__()
    self.dim, self.C = dim, channels
    self.norm = RMSNorm(dim, eps)
    self.w_in = nn.Linear(dim, channels, bias=False)
    # [C, 1, 17]: 3-D so that no optimiser scope treats it as a weight matrix (Muon takes 2-D only)
    self.kernel = nn.Parameter(torch.randn(channels, 1, len(CONV_TAPS)) / math.sqrt(len(CONV_TAPS)))
    self.w_mix = nn.Linear(channels, channels)
    self.w_out = nn.Linear(channels, dim, bias=False)
    nn.init.zeros_(self.w_out.weight)
    self.register_buffer('taps', conv_tap_matrix(), persistent=False)

  def kernel5(self, dtype):
    return torch.matmul(self.kernel.to(dtype), self.taps.to(dtype)).reshape(self.C, 1, 5, 5)

  def depthwise(self, u, kernel5):
    """u [B, 64, C] -> [B, 64, C]: per channel the 17-tap neighbourhood sum on the 8 x 8 board."""
    B = u.shape[0]
    v = u.transpose(1, 2).reshape(B, self.C, 8, 8)
    c = F.conv2d(v, kernel5.to(v.dtype), padding=2, groups=self.C)
    return c.reshape(B, self.C, 64).transpose(1, 2)

  def forward(self, x):
    u = self.w_in(self.norm(x))
    c = self.depthwise(u, self.kernel5(u.dtype))
    return self.w_out(F.silu(self.w_mix(c)))


class RayScan(nn.Module):
  def __init__(self, dim: int, channels: int = 32, eps: float = 1e-6):
    super().__init__()
    self.dim, self.C = dim, channels
    self.norm = RMSNorm(dim, eps)
    self.w_u = nn.Linear(dim, 8 * channels, bias=False)
    self.w_g = nn.Linear(dim, 8 * channels)
    self.w_out = nn.Linear(8 * channels, dim, bias=False)
    nn.init.zeros_(self.w_out.weight)
    nxt = ray_next_table()                                   # [8, 65]
    p = [nxt]
    for _ in range(2):                                       # next^2, next^4
      q = p[-1]
      p.append(torch.stack([q[d][q[d]] for d in range(8)]))
    sq = torch.arange(64).unsqueeze(0).expand(8, 64)
    d_idx = torch.arange(8).unsqueeze(1)
    for k, q in enumerate(p):
      # flattened row index of (square, direction) = square * 8 + d, laid out [64, 8] -> [512]; an off-board target
      # points at the row itself (any finite row works: see scan)
      q64 = q[:, :64]
      tgt = torch.where(q64 == 64, sq, q64)
      self.register_buffer(f'ptr{k}', (tgt * 8 + d_idx).t().reshape(-1).contiguous(), persistent=False)
    self.register_buffer('mask0', (nxt[:, :64] != 64).float().t().reshape(512, 1).contiguous(), persistent=False)

  def scan(self, u, g):
    """u, g [B, 64, 8, C] -> h [B, 64, 8, C], h[s, d] = sum_k (prod_{j<k} g[r_j]) u[r_k] along the ray of (s, d).
    State after k doubling steps: h[s] = b[s] + A[s] * h[P_k(s)], A[s] = product of g over the next 2^k squares.
    Only the first gather is masked (off-board next square: b = A = 0); afterwards A[s] = 0 whenever P_k(s) is off the
    board (the product already contains an off-board factor), so the row P_k points at there is irrelevant."""
    B = u.shape[0]
    U = u.reshape(B, 512, self.C)
    G = g.reshape(B, 512, self.C)
    m0 = self.mask0.to(U.dtype)
    b = U.index_select(1, self.ptr0) * m0                    # u[next]
    A = G.index_select(1, self.ptr0) * m0.to(G.dtype)        # g[next]
    for k, ptr in enumerate((self.ptr0, self.ptr1, self.ptr2)):
      b = b + A * b.index_select(1, ptr)
      if k < 2:
        A = A * A.index_select(1, ptr)
    return b.reshape(B, 64, 8, self.C)

  def forward(self, x):
    B = x.shape[0]
    n = self.norm(x)
    u = self.w_u(n).reshape(B, 64, 8, self.C)
    g = torch.sigmoid(self.w_g(n)).reshape(B, 64, 8, self.C)
    h = self.scan(u, g)
    return self.w_out(h.reshape(B, 64, 8 * self.C))
