"""Post-move relation masks for the move-token decoder (NetDef MoveTokenRelations, 2026-11-28): "BT6 for moves".

For every candidate move token m = (from f, to t) the board AFTER the move is built implicitly (f emptied, the mover
on t; a pawn reaching the last rank is scored as a QUEEN), and six exact 0/1 masks over the 64 squares j are computed
in-graph from the one-hot piece planes (frame of the side to move: 1..6 ours, 7..12 theirs):

    channel      j is marked when (all on the board after the move)
    0 att_to     the moved piece on t attacks j                                     python-chess: after.attacks(t)
    1 discovered one of OUR other pieces (not on t) attacks j through the vacated f: some our piece on a != t with
                 f in between(a, j) and j in after.attacks(a)                         (lines opened by the move)
    2 check_line j is a checker of their king or strictly between a slider checker and the king
                 (the capture / interposition squares of a check): union over c in after.checkers() of {c} | between(c, K)
    3 flights    j is a king square of theirs left: adjacent to their king, not occupied by their own piece, not attacked
                 by us with their king removed (= their legal king moves after the move, castling aside)
    4 capturers  j holds a piece of theirs attacking t                               after.attackers(them, t)
    5 defenders  j holds a piece of ours (not the mover) attacking t                 after.attackers(us, t)

Exact on every legal move except: en-passant captures (the captured pawn stays on the board), under-promotions (scored
as a queen), castling tokens (king -> own rook: all masks 0). Pins are not applied anywhere (pseudo-attacks, the
python-chess attackers() / attacks() rule); flights are exact (they are legal king moves by construction).

Consumers (move_tokens.py):
  * every selected decoder block's token -> square attention (the post-move attention when the block has one, else
    the plain cross-attention) adds per head h, channel c:
        s[h, m, j] += (C1[h, c] + q[h, m] . Pq[h, c]) * R[m, c, j]          (BT6's constant + query-side relation term)
    C1, Pq zero-init: step 0 equals the control exactly (adding 0.0 to a finite score is exact).
  * optionally (MoveTokenRelationsCounts) every token's input embedding += sum_c count_w[c, min(8, |R[m, c]|)], one
    zero-init [6 * 9, dm] table (e.g. "this check leaves 0 flights and 1 capturer").

Ops: constant [65 x 65] / [65 x 8 x 7] tables gathered by square; per POSITION the first two pieces on the 8 rays of
every square (a min over the 7 steps, twice) on two boards (as is, and without their king); per TOKEN only gathers /
compares / where on [B, M, 8] and [B, M, 8, 8] tensors (the board after the move is never materialised: the first piece on a ray after a
one-square removal and one-square placement is read from the first two pieces before it) and [B, M, 64] mask
assembly. Static shapes, no data-dependent control flow, no loops over positions; integer / boolean logic only (no
boolean Where: onnxruntime's CPU provider has none). The masks carry no gradient.

Cost per position, independent of the trunk width: the terms add per block h * M * (dk * C + C * 64) MACs (8 heads,
M 80, dk 32, C 6: 0.37M) plus one [h, M, 64] add; the mask build is ~0.5M elementwise integer ops, shared by all
blocks. The ONNX graph grows by ~460 small nodes (gathers / compares / where; 1718 -> 2178 on 256 x 8), which a fused
kernel would collapse.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from square_features import DIRECTIONS, KNIGHT_JUMPS, _step_table

CHANNELS = ('att_to', 'discovered', 'check_line', 'flights', 'capturers', 'defenders')
NUM_CHANNELS = len(CHANNELS)
COUNT_CAP = 8                      # count rows 0..8 per channel
OPPOSITE = (1, 0, 3, 2, 7, 6, 5, 4)   # DIRECTIONS index of the opposite direction


def _tables():
  """[65, 65] direction (8 = none) / distance (0) / knight / our-pawn-attack / king-adjacency tables; 64 = off board."""
  dirt = torch.full((65, 65), 8, dtype=torch.long)
  dist = torch.zeros(65, 65, dtype=torch.long)
  kn = torch.zeros(65, 65, dtype=torch.long)
  pawn = torch.zeros(65, 65, dtype=torch.long)       # our pawn on a attacks b (upward)
  adj = torch.zeros(65, 65, dtype=torch.long)
  for a in range(64):
    fa, ra = a % 8, a // 8
    for d, (df, dr) in enumerate(DIRECTIONS):
      for k in range(1, 8):
        f, r = fa + df * k, ra + dr * k
        if not (0 <= f < 8 and 0 <= r < 8):
          break
        dirt[a, r * 8 + f] = d
        dist[a, r * 8 + f] = k
        if k == 1:
          adj[a, r * 8 + f] = 1
    for df, dr in KNIGHT_JUMPS:
      f, r = fa + df, ra + dr
      if 0 <= f < 8 and 0 <= r < 8:
        kn[a, r * 8 + f] = 1
    for df in (-1, 1):
      f, r = fa + df, ra + 1
      if 0 <= f < 8 and 0 <= r < 8:
        pawn[a, r * 8 + f] = 1
  return dirt, dist, kn, pawn, adj


def _pad_row(t: torch.Tensor, value: int) -> torch.Tensor:
  """[64, ...] -> [65, ...] with an extra row (index 64 = off board / absent) filled with `value`."""
  return torch.cat([t, torch.full((1,) + tuple(t.shape[1:]), value, dtype=t.dtype)], dim=0)


class MoveRelations(nn.Module):
  """masks(squares13 [B,64,13], fr [B,M], to [B,M], valid [B,M]) -> R [B, M, 6, 64] in {0, 1} (float32).
  count_embed(R) -> [B, M, dm] (zero-init table; only with counts)."""

  def __init__(self, dm: int, counts: bool) -> None:
    super().__init__()
    dirt, dist, kn, pawn, adj = _tables()
    geo = torch.stack([dirt, dist, kn, pawn, adj], dim=-1)                                # [65, 65, 5]
    self.register_buffer('geo', geo.reshape(65 * 65, 5), persistent=False)                # (a, b) pair -> 5 facts
    self.register_buffer('geo_rows', geo[:, :64].reshape(65, 64 * 5).contiguous(), persistent=False)   # a -> all b
    self.register_buffer('ray_idx', _pad_row(_step_table(DIRECTIONS, 7), 64), persistent=False)          # [65, 8, 7]
    self.register_buffer('knight_idx', _pad_row(_step_table(KNIGHT_JUMPS, 1)[:, :, 0], 64), persistent=False)   # [65, 8]
    self.register_buffer('king_idx', _pad_row(_step_table(DIRECTIONS, 1)[:, :, 0], 64), persistent=False)      # [65, 8]
    self.register_buffer('is_orth', torch.tensor([d < 4 for d in range(8)] + [False]), persistent=False)     # [9]
    self.register_buffer('pawn_ours_dir', torch.tensor([d in (6, 7) for d in range(8)] + [False]), persistent=False)
    self.register_buffer('pawn_theirs_dir', torch.tensor([d in (4, 5) for d in range(8)] + [False]), persistent=False)
    self.register_buffer('opposite', torch.tensor(OPPOSITE), persistent=False)
    self.register_buffer('dar', torch.arange(8), persistent=False)
    self.register_buffer('steps', torch.arange(1, 8), persistent=False)
    self.register_buffer('codes_ar', torch.arange(13), persistent=False)
    self.counts = bool(counts)
    # plain zeros, no RNG draw: switching the key on leaves every other init unchanged
    self.count_w = nn.Parameter(torch.zeros(NUM_CHANNELS * (COUNT_CAP + 1), dm)) if self.counts else None
    self.register_buffer('count_base', torch.arange(NUM_CHANNELS) * (COUNT_CAP + 1), persistent=False)

  # ------------------------------------------------------------------------------------------------ helpers
  def _pair(self, a, b):
    """(direction, distance) of b seen from a (broadcast long tensors; 64 = off board) -> two tensors of the broadcast
    shape (direction 8 = not on a line). One gather."""
    idx = a * 65 + b
    g = self.geo.index_select(0, idx.reshape(-1)).reshape(idx.shape + (5,))
    return g[..., 0], g[..., 1]

  def _rows(self, a):
    """a [B, T] source squares -> direction, distance, knight, our-pawn-attack, king-adjacency of every square j from
    a: five [B, T, 64] tensors. One gather."""
    g = self.geo_rows.index_select(0, a.reshape(-1)).reshape(a.shape + (64, 5))
    return tuple(g[..., i] for i in range(5))

  def _scan2(self, cx):
    """cx [B, 65] codes (index 64 = 0) -> first and second piece on each ray of every square: code / distance
    [B, 65, 8] (code 0 and distance 8 when there is none; row 64 = none)."""
    B = cx.shape[0]
    rc = cx.index_select(1, self.ray_idx.reshape(-1)).reshape(B, 65, 8, 7)
    occ = rc > 0
    kk = self.steps                                                                       # [7] = 1..7
    eight = torch.full_like(rc, 8)
    d1 = torch.where(occ, kk.expand_as(rc), eight).amin(dim=-1)                           # nearest piece (8 none)
    c1 = (rc * (kk == d1.unsqueeze(-1)).to(rc.dtype)).sum(dim=-1)
    d2 = torch.where(occ & (kk > d1.unsqueeze(-1)), kk.expand_as(rc), eight).amin(dim=-1)  # the next one
    c2 = (rc * (kk == d2.unsqueeze(-1)).to(rc.dtype)).sum(dim=-1)
    return c1, d1, c2, d2

  def _edit(self, scan, dir_f, dist_f, dir_t, dist_t, mover):
    """First piece on each ray after removing the piece on f and placing `mover` on t. scan = (c1, d1, c2, d2) [..., 8];
    dir_* / dist_* the direction / distance of f and t seen from the ray source, mover the new code on t (all broadcast
    against [..., 1]); dir 8 = not on a ray of the source. -> (distance [..., 8] (8 none), code [..., 8], t is first)."""
    c1, d1, c2, d2 = scan
    f_first = (dir_f == self.dar) & (dist_f == d1)
    bd = torch.where(f_first, d2, d1)
    bc = torch.where(f_first, c2, c1)
    t_hit = (dir_t == self.dar) & (dist_t <= bd)
    first = torch.where(t_hit, dist_t.expand_as(bd), bd)
    code = torch.where(t_hit, mover.expand_as(bc), bc)
    return first, code, t_hit

  @staticmethod
  def _slider_ours(code, orth):
    return (code == 5) | ((code == 4) & orth) | ((code == 3) & ~orth)

  @staticmethod
  def _slider_theirs(code, orth):
    return (code == 11) | ((code == 10) & orth) | ((code == 9) & ~orth)

  @staticmethod
  def _pad8(x, value):
    """[..., 8] -> [..., 9]: column 8 (direction 'none') = value."""
    return torch.cat([x, torch.full_like(x[..., :1], value)], dim=-1)

  def _by_dir(self, x9, dirs):
    """x9 [B, M, 9], dirs [B, M or 1, 64] direction indices -> [B, M, 64]."""
    return torch.gather(x9, 2, dirs.expand(x9.shape[0], x9.shape[1], 64))

  # ------------------------------------------------------------------------------------------------ masks
  @torch.no_grad()
  def masks(self, squares13, fr, to, valid):
    B, M = fr.shape
    dev = fr.device
    codes = (squares13[:, :, 0:13].float() * self.codes_ar.float()).sum(-1).round().to(torch.long)   # [B, 64]
    zero = torch.zeros(B, 1, dtype=torch.long, device=dev)
    cx = torch.cat([codes, zero], dim=1)                                                  # [B, 65]
    sq = torch.arange(64, device=dev)
    mover = torch.gather(codes, 1, fr)                                                    # [B, M]
    target = torch.gather(codes, 1, to)
    mover = torch.where((mover == 1) & (to >= 56), torch.full_like(mover, 5), mover)       # promotion as a queen
    live = valid & (mover >= 1) & (mover <= 6) & ~((target >= 1) & (target <= 6))          # castling tokens: 0
    K = torch.where(codes == 12, sq, torch.full_like(codes, 64)).amin(dim=1)              # [B] their king, 64 absent
    noK = torch.cat([torch.where(codes == 12, torch.zeros_like(codes), codes), zero], dim=1)
    S = self._scan2(cx)                                                                   # board as is
    Sk = self._scan2(noK)                                                                 # their king removed
    mv = mover.unsqueeze(-1)                                                              # [B, M, 1]
    sq64 = sq.view(1, 1, 64)
    # codes after the move on every square [B, M, 64] (+ an off-board column 64 = 0)
    ce = torch.where(sq64 == fr.unsqueeze(-1), torch.zeros_like(mv), codes.unsqueeze(1).expand(-1, M, -1))
    ce = torch.where(sq64 == to.unsqueeze(-1), mv.expand(-1, -1, 64), ce)
    ce65 = torch.cat([ce, torch.zeros(B, M, 1, dtype=torch.long, device=dev)], dim=2)
    orth8 = self.is_orth[:8]
    g8 = lambda x, s: torch.gather(x, 1, s.unsqueeze(-1).expand(-1, -1, 8))              # [B, 65, 8] at [B, M]
    none = torch.full_like(fr, 8).unsqueeze(-1)

    # ---- source t: the mover's attacks, capturers and defenders of t
    d_tf, s_tf = self._pair(to, fr)
    first_t, code_t, _ = self._edit(tuple(g8(x, to) for x in S), d_tf.unsqueeze(-1), s_tf.unsqueeze(-1), none, none, mv)
    dir_tj, dist_tj, kn_tj, pawn_tj, adj_tj = self._rows(to)                              # [B, M, 64] each
    orth_tj = self.is_orth.index_select(0, dir_tj.reshape(-1)).reshape(dir_tj.shape)
    online = dir_tj < 8
    reach = self._by_dir(self._pad8(first_t, 0), dir_tj)
    code_j = self._by_dir(self._pad8(code_t, 0), dir_tj)
    kn_tj = kn_tj > 0
    att_to = ((online & (dist_tj <= reach) & self._slider_ours(mv, orth_tj))
              | ((mv == 2) & kn_tj) | ((mv == 1) & (pawn_tj > 0)) | ((mv == 6) & (adj_tj > 0)))
    hit = online & (dist_tj == reach)
    near = hit & (dist_tj == 1)
    pdir_o = self.pawn_ours_dir.index_select(0, dir_tj.reshape(-1)).reshape(dir_tj.shape)
    pdir_t = self.pawn_theirs_dir.index_select(0, dir_tj.reshape(-1)).reshape(dir_tj.shape)
    capt = ((hit & self._slider_theirs(code_j, orth_tj)) | (near & (code_j == 7) & pdir_t) | (near & (code_j == 12))
            | (kn_tj & (ce == 8)))
    dfd = ((hit & self._slider_ours(code_j, orth_tj)) | (near & (code_j == 1) & pdir_o) | (near & (code_j == 6))
           | (kn_tj & (ce == 2)))

    # ---- source f: our other sliders seeing through the vacated square
    d_ft, s_ft = self._pair(fr, to)
    first_f, code_f, thit_f = self._edit(tuple(g8(x, fr) for x in S), none, none, d_ft.unsqueeze(-1), s_ft.unsqueeze(-1), mv)
    o_code = code_f.index_select(2, self.opposite)
    o_thit = thit_f.index_select(2, self.opposite)
    qual = (self._slider_ours(o_code, orth8) & ~o_thit).to(torch.long)                   # [B, M, 8] ray d opened
    dir_fj, dist_fj = self._rows(fr)[:2]
    disc = (self._by_dir(self._pad8(qual, 0), dir_fj) > 0) & (dist_fj <= self._by_dir(self._pad8(first_f, 0), dir_fj))

    # ---- source their king: check lines
    Kb = K.unsqueeze(1)                                                                   # [B, 1]
    SK = tuple(g8(x, Kb).expand(-1, M, -1) for x in S)
    d_kf, s_kf = self._pair(Kb, fr)
    d_kt, s_kt = self._pair(Kb, to)
    first_k, code_k, _ = self._edit(SK, d_kf.unsqueeze(-1), s_kf.unsqueeze(-1), d_kt.unsqueeze(-1), s_kt.unsqueeze(-1), mv)
    one = first_k == 1
    chk = (self._slider_ours(code_k, orth8) | (one & (code_k == 1) & self.pawn_ours_dir[:8]) | (one & (code_k == 6))).to(torch.long)
    dir_kj, dist_kj, kn_kj = self._rows(Kb)[:3]                                          # [B, 1, 64]
    check = ((self._by_dir(self._pad8(chk, 0), dir_kj) > 0) & (dist_kj <= self._by_dir(self._pad8(first_k, 0), dir_kj))
             | ((kn_kj > 0) & (ce == 2)))

    # ---- their king's ring: flights on the board after the move with their king removed
    ring = self.king_idx.index_select(0, K)                                               # [B, 8], 64 off board
    SR = tuple(torch.gather(x, 1, ring.unsqueeze(-1).expand(-1, -1, 8)).unsqueeze(1) for x in Sk)   # [B, 1, 8 ring, 8]
    rg = ring.unsqueeze(1)                                                                # [B, 1, 8]
    d_rf, s_rf = self._pair(rg, fr.unsqueeze(-1))                                         # [B, M, 8]
    d_rt, s_rt = self._pair(rg, to.unsqueeze(-1))
    first_r, code_r, _ = self._edit(SR, d_rf.unsqueeze(-1), s_rf.unsqueeze(-1), d_rt.unsqueeze(-1), s_rt.unsqueeze(-1),
                                    mv.unsqueeze(-1))                                     # [B, M, 8 ring, 8 dirs]
    one_r = first_r == 1
    att_r = (self._slider_ours(code_r, orth8) | (one_r & (code_r == 1) & self.pawn_ours_dir[:8])
             | (one_r & (code_r == 6))).any(dim=-1)                                       # [B, M, 8]
    kn_sq = self.knight_idx.index_select(0, ring.reshape(-1)).reshape(B, 1, 64).expand(-1, M, -1)   # [B, M, 8 ring x 8]
    att_kn = (torch.gather(ce65, 2, kn_sq) == 2).reshape(B, M, 8, 8).any(dim=-1)
    occ_r = torch.gather(ce65, 2, rg.expand(-1, M, -1))                                   # [B, M, 8]
    alive = (rg < 64) & (occ_r <= 6) & ~att_r & ~att_kn
    ring_oh = (ring.unsqueeze(-1) == sq.view(1, 1, 64)).to(torch.float32)                 # [B, 8, 64]
    flights = torch.matmul(alive.to(torch.float32), ring_oh) > 0.5                        # [B, M, 64]

    R = torch.stack([att_to, disc, check, flights, capt, dfd], dim=2)                     # [B, M, 6, 64] bool
    return (R & live.view(B, M, 1, 1)).to(torch.float32)

  def count_embed(self, R, dt):
    """R [B, M, 6, 64] -> [B, M, dm]: sum over channels of count_w[c, min(8, |R[:, :, c]|)]."""
    n = R.sum(dim=-1).round().to(torch.long).clamp(max=COUNT_CAP) + self.count_base        # [B, M, 6]
    return nn.functional.embedding(n, self.count_w).sum(dim=2).to(dt)


class MoveRelationTerms(nn.Module):
  """Per-head relation reads of one decoder attention (token queries, 64 square keys): C1 [heads, 6], Pq [heads, 6, dk],
  both zero-init (plain zeros, no RNG draw)."""

  def __init__(self, heads: int, head_dim: int) -> None:
    super().__init__()
    self.C1 = nn.Parameter(torch.zeros(heads, NUM_CHANNELS))
    self.Pq = nn.Parameter(torch.zeros(heads, NUM_CHANNELS, head_dim))

  def bias(self, q, R):
    """q [B, heads, M, dk] (the attention's own queries, unscaled), R [B, M, 6, 64] -> [B, heads, M, 64]:
    sum_c (C1[h, c] + q . Pq[h, c]) R[c, j]."""
    dt = q.dtype
    coef = torch.matmul(q, self.Pq.to(dt).transpose(1, 2).unsqueeze(0)) + self.C1.to(dt)[None, :, None, :]   # [B,h,M,C]
    return torch.matmul(coef.transpose(1, 2), R.to(dt)).transpose(1, 2)                  # [B,M,h,C] @ [B,M,C,64]
