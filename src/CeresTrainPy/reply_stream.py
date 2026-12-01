"""Reply stream (2026-11-28; NetDef ReplyStream / ReplyK / ReplyR / ReplyLayers / ReplyDim / ReplySoftMinTemp /
ReplyToValue / ReplyMateCheck / ReplyAuxWeight / ReplyScorerWeight): "part C" of the three-stream net as a trainable
component. Our K candidate moves are played EXACTLY in the graph, the opponent's LEGAL replies in each afterstate are
generated exactly, R of them become reply tokens that are refined by a small transformer over the trunk's square states,
each reply token scores "our value after this reply", and a soft minimum over the replies resolves each candidate move.
The resolved values feed back into the policy logits of the K moves and into the value head (zero-init couplings).

Motivation: a hand-built net with exact square maps, move tokens and reply tokens with a true minimum over all replies
(plus a mate-in-1 test after the reply) solves 97-99 % of hard mate-in-2 policy and 96 % value; the reply stage with a
true minimum was its largest single step. Softmax attention cannot form a minimum over replies in one layer; an earlier
lookahead (approximate afterstates of our top-4 moves through a light trunk, our side only, no reply minimum) learned
but gave nothing. This module avoids all three weaknesses: exact afterstates, the opponent's side, an explicit minimum.

PIPELINE (all exact rules work on integer piece codes in the frame of the side to move: 0 empty, 1..6 ours P N B R Q K,
7..12 theirs; castling as king-takes-rook, the 1858 / decoder convention; standard chess, not Chess960)
  0 ROOT       legal moves of the position (record bytes 0..12 pieces, 112..115 castling rights, 118 the pawn that just
               made a double step) -> the 1858 moves that are legal.
  1 SELECT     our K moves (detached, deterministic, TopK only): ceil(K/2) by the decoder's final 1858 logits among the
               legal moves, the rest by the same logits among the FORCING moves (captures, en passant, checks) not yet
               taken (when fewer forcing moves exist the slots fall back to the next moves by policy). A move is an 1858
               index, so the promotion piece is part of it.
  2 CHILD      the exact afterstate of each selected move (from emptied, mover or promotion piece on to, the captured piece
               removed incl. en passant, castling rook moved), turned into the opponent's frame (ranks mirrored, colours
               swapped), with the updated castling rights and en-passant square.
  3 REPLIES    the opponent's legal moves in each child (exact: pins, checks, double checks, king moves onto attacked
               squares, castling through attacked squares, en passant incl. the horizontal-pin case). If there are none,
               the child is checkmate (if in check) or stalemate: exact constants v = +1 / 0. Otherwise R replies are
               selected: all when <= R exist; else floor(R/2) by a forcing tier (when the child is in check every reply
               is forcing; otherwise captures by victim value, then checks) and the rest by a learned scorer among the
               remaining legal replies (cheap: a per-square from / to score read from the DETACHED trunk states plus a
               mover x victim table; trained by ReplyScorerWeight to predict the soft-min weights of the reply stage, so
               it learns which replies are refutations).
  4 GRANDCHILD the exact board after each selected reply, back in OUR frame (two mirrors = the root frame): our legal
               moves (-> we are checkmated: s = -1 exactly; stalemated: s = 0 exactly), both sides' attack maps, hanging
               pieces, material, king flights, recaptures. ReplyMateCheck: our checking moves in the grandchild (up to
               MATE_Q of them: safe checks first, then checks next to the king, heavier pieces, captures) are played and
               tested for checkmate exactly -> a mate in
               one for us after the reply: s = +1 exactly, and a token feature.
  5 TOKENS     one token per (our move m, reply r), K * R tokens: input = [parent move token state (the decoder token of
               m), trunk square states at the reply's from / to (rms, project-then-gather), 28 exact features of the
               reply and the board after it]. ReplyLayers blocks at width ReplyDim:
                 cross  reply -> 64 trunk squares, + per-head relation terms (C1 + q . Pq) * mask over six exact
                        after-reply masks (anchors: our move's and the reply's squares; the reply piece's attacks; our
                        attacked pieces; our hanging pieces; the check line on our king + our king's flights; our
                        attackers of the reply's to-square = recaptures)
                 self   reply <-> reply within the same parent move (the other parents' replies masked)
                 parent reply -> its parent move token (a single-key attention, i.e. a projection of the parent state)
                 FFN    SwiGLU
               s_r = tanh(MLP(rms(x))) = our value after the reply, our view, in (-1, 1); overridden by the exact
               constants above.
  6 RESOLVE    v_m = sum_r softmax_r(-s_r / T) s_r over the legal selected replies (a soft minimum: -> min_r s_r as
               T -> 0, always inside [min, mean], no bias from the number of replies unlike -T logsumexp), T = the
               learned ReplySoftMinTemp (log-parameterised, floor 0.01); no legal reply: +1 (mate) / 0 (stalemate).
  7 FEEDBACK   policy logit of each selected move += w * v_m (w a zero-init scalar); value: [soft max over m of v_m,
               v of the policy's top move, max_m v_m, any mate found, any stalemate, fraction of our moves with a mating
               reply against us, valid fraction, root in check, root mobility] -> zero-init Linear -> the value family's
               hidden pre-activation (value / value2 / a training-only HL-Gauss head). Step 0 == the control exactly.
  8 TRAINING   ReplyAuxWeight (default 0): v_m of the teacher's top move (when selected) regresses to the root value
               target's W - L. ReplyScorerWeight (default 0.1; 0 = no learned scorer): the scorer distillation above.

EXACTNESS (test_reply_stream.py, vs python-chess): afterstate codes + castling rights + en-passant square, the legal
reply set (as from-to pairs, castling king-takes-rook, promotions collapsed), checkmate / stalemate flags, our legal move
sets in the grandchildren. Representations that are NOT the full chess move: a reply that promotes is played as a
queen promotion (the pair set is exact); the gives-check flag (forcing tiers / mate candidates only, never legality)
ignores castling checks and the discovered check through an en-passant victim; ReplyMateCheck tests at most MATE_Q
checking moves, never castling / en passant / under-promotion, and treats an en-passant capture of a checking pawn as
an escape -- so it can MISS a mate but never claims a false one (every claimed mate is verified exactly).

SERVING: static shapes (K, R, MATE_Q, 16 piece slots x 64 move slots + 4 special slots per board), TopK / Gather /
GatherElements / ScatterElements / Equal / Where (integer) / ReduceMin / MatMul / Softmax only; no data-dependent
control flow. The rules carry no gradient.
"""

from __future__ import annotations

import math

import torch


def _vflip(x):
  """Vertical square flip x ^ 56 for squares 0..63, written with + / * / floor-div (TensorRT has no BitwiseXor)."""
  return x + 56 - 16 * torch.div(x, 8, rounding_mode='floor')
import torch.nn as nn
import torch.nn.functional as F

from rms_norm import make_norm
from square_features import DIRECTIONS, KNIGHT_JUMPS, _step_table
from lc0_moves_1858 import FROM_1858, TO_1858, MOVES_1858

NPIECE = 16                       # piece slots per side (a side never has more than 16 pieces)
NRAY = 8 * 7                      # queen-like slots per piece: 8 directions x 7 steps
NKN = 8                           # knight slots per piece
SLOTS_PER_PIECE = NRAY + NKN      # 64
NSLOT = NPIECE * SLOTS_PER_PIECE + 4   # + castling king side / queen side, en passant from the left / right
MATE_Q = 4                        # checking moves tested per grandchild (ReplyMateCheck)
NUM_REPLY_FEATS = 31
NUM_VALUE_FEATS = 9
NUM_MASKS = 6
MASK = -1e4
PIECE_VALUE = (0, 1, 3, 3, 5, 9, 0, 1, 3, 3, 5, 9, 0)
SWAP_COLOUR = (0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6)
PROMO_CODE = (2, 5, 4, 3)         # 1858 promotion slot (0 bare = knight, 1 q, 2 r, 3 b) -> our piece code


def _pad_row(t: torch.Tensor, value: int) -> torch.Tensor:
  return torch.cat([t, torch.full((1,) + tuple(t.shape[1:]), value, dtype=t.dtype)], dim=0)


def _geo():
  """[65, 65, 4] direction (8 = none) / distance / knight relation / our-pawn-attack relation (a attacks b upward)."""
  g = torch.zeros(65, 65, 4, dtype=torch.long)
  g[..., 0] = 8
  for a in range(64):
    fa, ra = a % 8, a // 8
    for d, (df, dr) in enumerate(DIRECTIONS):
      for k in range(1, 8):
        f, r = fa + df * k, ra + dr * k
        if not (0 <= f < 8 and 0 <= r < 8):
          break
        g[a, r * 8 + f, 0] = d
        g[a, r * 8 + f, 1] = k
    for df, dr in KNIGHT_JUMPS:
      f, r = fa + df, ra + dr
      if 0 <= f < 8 and 0 <= r < 8:
        g[a, r * 8 + f, 2] = 1
    for df in (-1, 1):
      f, r = fa + df, ra + 1
      if 0 <= f < 8 and 0 <= r < 8:
        g[a, r * 8 + f, 3] = 1
  return g


class ChessRules(nn.Module):
  """Exact move rules on batches of boards (no parameters). All boards are in the frame of the side to move X (codes
  1..6), the opponent Y has codes 7..12. Shapes: codes [N, 64] long; castle [N, 2] bool (X king side / queen side);
  ep [N] long = the en-passant target square (40..47) or 64."""

  def __init__(self) -> None:
    super().__init__()
    ray = _pad_row(_step_table(DIRECTIONS, 7), 64)                                     # [65, 8, 7], 64 = off board
    kn = _pad_row(_step_table(KNIGHT_JUMPS, 1)[:, :, 0], 64)                           # [65, 8]
    self.register_buffer('ray', ray, persistent=False)
    self.register_buffer('ray_flat', ray[:64].reshape(-1).clone(), persistent=False)   # [64 * 56]
    self.register_buffer('kn', kn, persistent=False)
    self.register_buffer('kn_flat', kn[:64].reshape(-1).clone(), persistent=False)     # [64 * 8]
    self.register_buffer('geo', _geo().reshape(65 * 65, 4), persistent=False)
    self.register_buffer('steps', torch.arange(1, 8), persistent=False)
    self.register_buffer('dar', torch.arange(8), persistent=False)
    self.register_buffer('sq', torch.arange(64), persistent=False)
    self.register_buffer('flip', torch.arange(64) ^ 56, persistent=False)
    self.register_buffer('swap', torch.tensor(SWAP_COLOUR), persistent=False)
    self.register_buffer('pval', torch.tensor(PIECE_VALUE, dtype=torch.float32), persistent=False)
    self.register_buffer('orth9', torch.tensor([d < 4 for d in range(8)] + [False]), persistent=False)
    self.register_buffer('updiag', torch.tensor([d in (4, 5) for d in range(8)]), persistent=False)
    self.register_buffer('downdiag', torch.tensor([d in (6, 7) for d in range(8)]), persistent=False)
    # piece-slot layout: slot s of piece p -> (direction, step) for s < 56, knight jump s - 56 otherwise
    self.register_buffer('slot_k', torch.tensor([k + 1 for d in range(8) for k in range(7)] + [0] * 8), persistent=False)

  # ------------------------------------------------------------------------------------------------ primitives
  def pair(self, a, b):
    """(direction, distance, knight relation, our-pawn-attack relation) of b seen from a (broadcast long tensors)."""
    a, b = torch.broadcast_tensors(a, b)
    g = self.geo.index_select(0, (a * 65 + b).reshape(-1)).reshape(a.shape + (4,))
    return g[..., 0], g[..., 1], g[..., 2] > 0, g[..., 3] > 0

  def _first(self, rc, second: bool):
    """rc [..., 7] codes along a ray -> (c1, d1[, c2, d2]) of the nearest (next) piece; distance 8 / code 0 = none."""
    occ = rc > 0
    st = self.steps.expand_as(rc)
    eight = torch.full_like(rc, 8)
    d1 = torch.where(occ, st, eight).amin(dim=-1)
    c1 = (rc * (st == d1.unsqueeze(-1)).to(rc.dtype)).sum(dim=-1)
    if not second:
      return c1, d1
    d2 = torch.where(occ & (st > d1.unsqueeze(-1)), st, eight).amin(dim=-1)
    c2 = (rc * (st == d2.unsqueeze(-1)).to(rc.dtype)).sum(dim=-1)
    return c1, d1, c2, d2

  def scan_all(self, cx):
    """cx [N, 65] (index 64 = 0) -> c1, d1 [N, 64, 8]: nearest piece on each ray of every square."""
    N = cx.shape[0]
    return self._first(cx.index_select(1, self.ray_flat).reshape(N, 64, 8, 7), False)

  def scan_at(self, cx, src, second=False):
    """cx [N, 65], src [N, S] squares (64 = off board) -> c1, d1 (, c2, d2) [N, S, 8]."""
    N, S = src.shape
    idx = self.ray.index_select(0, src.reshape(-1)).reshape(N, S * 56)
    return self._first(torch.gather(cx, 1, idx).reshape(N, S, 8, 7), second)

  def _slider(self, code, orth, side):
    """code [..., 8 or broadcast] is a slider of `side` ('X' / 'Y') moving along a ray of orthogonality `orth`."""
    q, r, b = (5, 4, 3) if side == 'X' else (11, 10, 9)
    return (code == q) | ((code == r) & orth) | ((code == b) & ~orth)

  def _ray_attackers(self, c1, d1, side):
    """The nearest piece on ray d of a square attacks that square ([..., 8] -> [..., 8] bool): sliders by direction,
    king / pawn at distance 1 (an X pawn sits below its target: rays SE / SW; a Y pawn above it: NE / NW)."""
    orth = self.orth9[:8]
    one = d1 == 1
    if side == 'X':
      return self._slider(c1, orth, 'X') | (one & (c1 == 6)) | (one & (c1 == 1) & self.downdiag)
    return self._slider(c1, orth, 'Y') | (one & (c1 == 12)) | (one & (c1 == 7) & self.updiag)

  def attack_maps(self, cx, c1, d1, side):
    """[N, 64] bool: every square attacked by `side` (pseudo attacks, pins ignored: the python-chess attackers rule)."""
    N = cx.shape[0]
    knc = cx.index_select(1, self.kn_flat).reshape(N, 64, 8)
    return self._ray_attackers(c1, d1, side).any(dim=-1) | (knc == (2 if side == 'X' else 8)).any(dim=-1)

  def attack_counts(self, cx, c1, d1, side):
    """[N, 64] long: the number of `side` pieces attacking every square (x-rays not counted)."""
    N = cx.shape[0]
    knc = cx.index_select(1, self.kn_flat).reshape(N, 64, 8)
    return self._ray_attackers(c1, d1, side).sum(dim=-1) + (knc == (2 if side == 'X' else 8)).sum(dim=-1)

  def attacked_at(self, cx, src, side):
    """[N, S] bool: squares src attacked by `side` on board cx (one scan from the S squares)."""
    N, S = src.shape
    c1, d1 = self.scan_at(cx, src)
    knc = torch.gather(cx, 1, self.kn.index_select(0, src.reshape(-1)).reshape(N, S * 8)).reshape(N, S, 8)
    return self._ray_attackers(c1, d1, side).any(dim=-1) | (knc == (2 if side == 'X' else 8)).any(dim=-1)

  @staticmethod
  def _g9(x, dirs, fill):
    """x [N, 8] per direction, dirs [N, T] (8 = none) -> [N, T] (fill where dirs == 8)."""
    x9 = torch.cat([x, torch.full_like(x[:, :1], fill)], dim=1)
    return torch.gather(x9, 1, dirs)

  def king_square(self, codes, code):
    return torch.where(codes == code, self.sq.expand_as(codes), torch.full_like(codes, 64)).amin(dim=1)

  # ------------------------------------------------------------------------------------------------ move generation
  @torch.no_grad()
  def analyze(self, codes, castle, ep, maps=False):
    """Legal moves of X. Returns a dict of [N, NSLOT] slot tensors (fr, to, legal, mover, victim, castle_k (0 / 1 king
    side / 2 queen side), is_ep) and per-board facts (in_check, n_legal, kX, kY; attX / attY [N, 64] with maps)."""
    N = codes.shape[0]
    dev = codes.device
    zero1 = torch.zeros(N, 1, dtype=codes.dtype, device=dev)
    cx = torch.cat([codes, zero1], dim=1)                                                 # [N, 65]
    c1, d1 = self.scan_all(cx)                                                            # [N, 64, 8]
    attY = self.attack_maps(cx, c1, d1, 'Y')                                              # [N, 64]
    kX = self.king_square(codes, 6)
    kY = self.king_square(codes, 12)
    # ---- checks and pins on X's king (actual board)
    kc1, kd1, kc2, kd2 = (x.squeeze(1) for x in self.scan_at(cx, kX.unsqueeze(1), second=True))   # [N, 8]
    kray = self.ray.index_select(0, kX)                                                   # [N, 8, 7]
    kkn = self.kn.index_select(0, kX)                                                     # [N, 8]
    chk_ray = self._ray_attackers(kc1, kd1, 'Y')                                          # [N, 8]
    kn_chk = torch.gather(cx, 1, kkn) == 8
    n_chk = chk_ray.sum(dim=1) + kn_chk.sum(dim=1)
    in_check = n_chk > 0
    chk_dir = torch.where(chk_ray, self.dar.expand_as(kd1), torch.full_like(kd1, 8)).amin(dim=1)   # [N]
    chk_dist = self._g9(kd1, chk_dir.unsqueeze(1), 0).squeeze(1)
    kn_chk_sq = torch.where(kn_chk, kkn, torch.full_like(kkn, 64)).amin(dim=1)
    pin_here = (kc1 >= 1) & (kc1 <= 5) & self._slider(kc2, self.orth9[:8], 'Y')          # [N, 8]
    pin_at = torch.gather(kray, 2, (kd1.clamp(max=7) - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
    pin_sq = torch.where(pin_here, pin_at, torch.full_like(pin_at, 64))                   # [N, 8]
    # ---- piece slots: X pieces in square order (static 16)
    isX = (codes >= 1) & (codes <= 6)
    pscore = isX.to(torch.float32) * (2.0 - self.sq.to(torch.float32) / 64.0)
    psq = torch.topk(pscore, NPIECE, dim=1).indices                                       # [N, 16]
    pc = torch.gather(codes, 1, psq) * torch.gather(isX, 1, psq).to(codes.dtype)          # 0 when no piece
    d1p = torch.gather(d1, 1, psq.unsqueeze(-1).expand(-1, -1, 8))                        # [N, 16, 8]
    tg = self.ray.index_select(0, psq.reshape(-1)).reshape(N, NPIECE, 8, 7)
    tc = torch.gather(cx, 1, tg.reshape(N, -1)).reshape(N, NPIECE, 8, 7)
    st = self.steps.view(1, 1, 1, 7)
    on = tg < 64
    dd = d1p.unsqueeze(-1)
    enemy = tc >= 7
    empty = tc == 0
    reach = on & (st <= dd) & ((st < dd) | enemy)                                         # up to the first piece, a capture
    pcx = pc.view(N, NPIECE, 1, 1)
    orth = self.orth9[:8].view(1, 1, 8, 1)
    k1 = st == 1
    dN = (self.dar == 0).view(1, 1, 8, 1)
    dCap = self.updiag.view(1, 1, 8, 1)
    rank2 = (psq // 8 == 1).view(N, NPIECE, 1, 1)
    ray_ok = ((self._slider(pcx, orth, 'X') & reach) | ((pcx == 6) & k1 & reach)
              | ((pcx == 1) & ((dN & k1 & on & empty) | (dN & (st == 2) & rank2 & (dd > 2)) | (dCap & k1 & on & enemy))))
    ktg = self.kn.index_select(0, psq.reshape(-1)).reshape(N, NPIECE, 8)
    ktc = torch.gather(cx, 1, ktg.reshape(N, -1)).reshape(N, NPIECE, 8)
    kn_ok = (pc.unsqueeze(-1) == 2) & (ktg < 64) & ((ktc == 0) | (ktc >= 7))
    fr = psq.unsqueeze(-1).expand(-1, -1, SLOTS_PER_PIECE).reshape(N, -1)                 # [N, 1024]
    to = torch.cat([tg.reshape(N, NPIECE, NRAY), ktg], dim=2).reshape(N, -1)
    ok = torch.cat([ray_ok.reshape(N, NPIECE, NRAY), kn_ok], dim=2).reshape(N, -1)
    mover = pc.unsqueeze(-1).expand(-1, -1, SLOTS_PER_PIECE).reshape(N, -1)
    victim = torch.cat([tc.reshape(N, NPIECE, NRAY), ktc], dim=2).reshape(N, -1)
    # ---- legality: king moves (onto squares not attacked with the king removed), the rest (checks, pins)
    ring = kray[:, :, 0]                                                                  # [N, 8] = king slot (d, step 1)
    cxK = torch.where(cx == 6, torch.zeros_like(cx), cx)
    ring_att = self.attacked_at(cxK, ring, 'Y')                                           # [N, 8]
    king_ok = ray_ok[:, :, :, 0] & (pc.unsqueeze(-1) == 6) & ~ring_att.unsqueeze(1)       # [N, 16, 8]
    dkt, skt, _, _ = self.pair(kX.unsqueeze(1), to)                                       # [N, 1024]
    resolves = (((chk_dir < 8).unsqueeze(1) & (dkt == chk_dir.unsqueeze(1)) & (skt <= chk_dist.unsqueeze(1)))
                | (to == kn_chk_sq.unsqueeze(1)))
    check_ok = (n_chk == 0).unsqueeze(1) | ((n_chk == 1).unsqueeze(1) & resolves)
    pmatch = psq.unsqueeze(-1) == pin_sq.unsqueeze(1)                                     # [N, 16, 8]
    pin_d = torch.where(pmatch, self.dar.view(1, 1, 8).expand_as(pmatch).to(pin_sq.dtype),
                        torch.full_like(pmatch, 8, dtype=pin_sq.dtype)).amin(dim=-1)      # [N, 16]
    pin_d = pin_d.unsqueeze(-1).expand(-1, -1, SLOTS_PER_PIECE).reshape(N, -1)
    pin_ok = (pin_d == 8) | (dkt == pin_d)
    not_king = mover != 6
    legal = ok & not_king & check_ok & pin_ok
    king_slot = torch.zeros(N, NPIECE, 8, 7, dtype=torch.bool, device=dev)
    king_slot = torch.cat([king_ok.unsqueeze(-1), king_slot[..., 1:]], dim=-1)
    king_slot = torch.cat([king_slot.reshape(N, NPIECE, NRAY), torch.zeros(N, NPIECE, NKN, dtype=torch.bool, device=dev)],
                          dim=2).reshape(N, -1)
    legal = legal | king_slot
    # ---- castling (king-takes-rook), standard chess
    cs = lambda s: codes[:, s]
    a = lambda s: attY[:, s]
    ks = (castle[:, 0] & (cs(4) == 6) & (cs(7) == 4) & (cs(5) == 0) & (cs(6) == 0) & ~in_check & ~a(5) & ~a(6))
    qs = (castle[:, 1] & (cs(4) == 6) & (cs(0) == 4) & (cs(1) == 0) & (cs(2) == 0) & (cs(3) == 0) & ~in_check
          & ~a(3) & ~a(2))
    # ---- en passant: the explicit board after the capture, X's king tested
    epv = (ep >= 40) & (ep <= 47)
    epc = ep.clamp(max=63)
    efile = epc % 8
    ep_from = torch.stack([epc - 9, epc - 7], dim=1).clamp(0, 63)                         # [N, 2]
    side_ok = torch.stack([efile > 0, efile < 7], dim=1)
    ep_ok = (epv.unsqueeze(1) & side_ok & (torch.gather(codes, 1, ep_from) == 1)
             & (torch.gather(codes, 1, (epc - 8).clamp(min=0).unsqueeze(1)) == 7) & (torch.gather(codes, 1, epc.unsqueeze(1)) == 0))
    sq65 = torch.arange(65, device=dev).view(1, 1, 65)
    cxe = cx.unsqueeze(1).expand(-1, 2, -1)
    cxe = torch.where((sq65 == ep_from.unsqueeze(-1)) | (sq65 == (epc - 8).view(N, 1, 1)), torch.zeros_like(cxe), cxe)
    cxe = torch.where(sq65 == epc.view(N, 1, 1), torch.ones_like(cxe), cxe)
    after_chk = self.attacked_at(cxe.reshape(N * 2, 65), kX.view(N, 1).expand(-1, 2).reshape(N * 2, 1), 'Y').reshape(N, 2)
    ep_ok = ep_ok & ~after_chk
    # ---- all slots
    four = lambda v: torch.full((N, 4), v, dtype=codes.dtype, device=dev)
    fr = torch.cat([fr, four(4)[:, :2], ep_from], dim=1)
    to = torch.cat([to, torch.cat([four(7)[:, :1], four(0)[:, :1], epc.unsqueeze(1), epc.unsqueeze(1)], dim=1)], dim=1)
    legal = torch.cat([legal, ks.unsqueeze(1), qs.unsqueeze(1), ep_ok], dim=1)
    mover = torch.cat([mover, four(6)[:, :2], four(1)[:, :2]], dim=1)
    victim = torch.cat([victim, four(0)[:, :2], four(7)[:, :2]], dim=1)
    victim = victim * (victim >= 7).to(victim.dtype)                                      # own / empty -> 0
    castle_k = torch.cat([torch.zeros(N, NSLOT - 4, dtype=codes.dtype, device=dev),
                          torch.tensor([1, 2, 0, 0], dtype=codes.dtype, device=dev).expand(N, -1)], dim=1)
    is_ep = torch.cat([torch.zeros(N, NSLOT - 2, dtype=torch.bool, device=dev), torch.ones(N, 2, dtype=torch.bool, device=dev)], dim=1)
    out = dict(fr=fr, to=to, legal=legal, mover=mover, victim=victim, castle_k=castle_k, is_ep=is_ep,
               in_check=in_check, n_chk=n_chk, n_legal=legal.sum(dim=1), kX=kX, kY=kY, cx=cx, attY=attY,
               king_moves=king_ok.sum(dim=(1, 2)), ring=ring, king_dir_ok=king_ok.any(dim=1), chk_dir=chk_dir, chk_dist=chk_dist, kn_chk_sq=kn_chk_sq)
    if maps:
      out['attX'] = self.attack_maps(cx, c1, d1, 'X')
      out['c1'], out['d1'] = c1, d1
    return out

  @torch.no_grad()
  def gives_check(self, cx, kY, fr, to, piece):
    """[N, T] bool: X's move fr -> to, with `piece` standing on `to` afterwards, attacks Y's king kY (direct or
    discovered). Castling checks and the discovered check through an en-passant victim are not detected (callers mask
    castling slots)."""
    kc1, kd1, kc2, kd2 = (x.squeeze(1) for x in self.scan_at(cx, kY.unsqueeze(1), second=True))   # [N, 8]
    dt, st, _, _ = self.pair(kY.unsqueeze(1), to)
    df, sf, _, _ = self.pair(kY.unsqueeze(1), fr)
    _, _, knr, pwr = self.pair(to, kY.unsqueeze(1))                                       # piece on `to` -> king
    d1t, d2t = self._g9(kd1, dt, 8), self._g9(kd2, dt, 8)
    eff = torch.where((df == dt) & (sf == d1t), d2t, d1t)
    orth_t = self.orth9.index_select(0, dt.reshape(-1)).reshape(dt.shape)
    direct = (((dt < 8) & self._slider(piece, orth_t, 'X') & (st <= eff)) | ((piece == 2) & knr) | ((piece == 1) & pwr))
    d1f, c2f = self._g9(kd1, df, 8), self._g9(kc2, df, 0)
    orth_f = self.orth9.index_select(0, df.reshape(-1)).reshape(df.shape)
    disc = (df < 8) & (sf == d1f) & self._slider(c2f, orth_f, 'X') & (dt != df)
    return direct | disc

  @torch.no_grad()
  def play(self, codes, fr, to, piece, castle_k, is_ep):
    """Board after X's move (X's frame; codes [N, 64]; fr / to / piece / castle_k [N] long, is_ep [N] bool), then turned
    into Y's frame (ranks mirrored, colours swapped). piece = the code that lands on `to` (mover or promotion)."""
    sq = self.sq.view(1, 64)
    f, t = fr.unsqueeze(1), to.unsqueeze(1)
    out = torch.where(sq == f, torch.zeros_like(codes), codes)
    out = torch.where(sq == t, piece.unsqueeze(1).expand_as(codes), out)
    ck = castle_k.unsqueeze(1)
    for kind, kfrom, rfrom, kto, rto in ((1, 4, 7, 6, 5), (2, 4, 0, 2, 3)):
      m = ck == kind
      out = torch.where(m & ((sq == kfrom) | (sq == rfrom)), torch.zeros_like(out), out)
      out = torch.where(m & (sq == kto), torch.full_like(out, 6), out)
      out = torch.where(m & (sq == rto), torch.full_like(out, 4), out)
    out = torch.where(is_ep.unsqueeze(1) & (sq == t - 8), torch.zeros_like(out), out)
    return self.swap.index_select(0, out.index_select(1, self.flip).reshape(-1)).reshape(out.shape)

  @torch.no_grad()
  def checkmated(self, codes, ep):
    """[N] bool: X (to move) is checkmated. Lean exact test (no move list): in check, no king flight, and (double check
    or no piece that is not pinned can capture the checker / interpose). An en-passant capture of a checking pawn is
    counted as an escape whenever an X pawn stands beside it (conservative: never a false mate)."""
    N = codes.shape[0]
    dev = codes.device
    cx = torch.cat([codes, torch.zeros(N, 1, dtype=codes.dtype, device=dev)], dim=1)
    kX = self.king_square(codes, 6)
    kc1, kd1, kc2, kd2 = (x.squeeze(1) for x in self.scan_at(cx, kX.unsqueeze(1), second=True))
    kray = self.ray.index_select(0, kX)
    kkn = self.kn.index_select(0, kX)
    chk_ray = self._ray_attackers(kc1, kd1, 'Y')
    kn_chk = torch.gather(cx, 1, kkn) == 8
    n_chk = chk_ray.sum(dim=1) + kn_chk.sum(dim=1)
    ring = kray[:, :, 0]
    cxK = torch.where(cx == 6, torch.zeros_like(cx), cx)
    rcode = torch.gather(cx, 1, ring)
    flight = (ring < 64) & ((rcode == 0) | (rcode >= 7)) & ~self.attacked_at(cxK, ring, 'Y')
    # the single check's line: checker + squares between (ray checker), or the knight's square
    chk_dir = torch.where(chk_ray, self.dar.expand_as(kd1), torch.full_like(kd1, 8)).amin(dim=1)
    chk_dist = self._g9(kd1, chk_dir.unsqueeze(1), 0).squeeze(1)
    line = torch.gather(torch.cat([kray, torch.full_like(kray[:, :1], 64)], dim=1), 1,
                        chk_dir.view(N, 1, 1).expand(-1, 1, 7)).squeeze(1)               # [N, 7]
    line = torch.where(self.steps.view(1, 7) <= chk_dist.unsqueeze(1), line, torch.full_like(line, 64))
    kn_sq = torch.where(kn_chk, kkn, torch.full_like(kkn, 64)).amin(dim=1)
    line = torch.cat([line, kn_sq.unsqueeze(1)], dim=1)                                   # [N, 8] (64 = none)
    pin_here = (kc1 >= 1) & (kc1 <= 5) & self._slider(kc2, self.orth9[:8], 'Y')
    pin_at = torch.gather(kray, 2, (kd1.clamp(max=7) - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
    pin_sq = torch.where(pin_here, pin_at, torch.full_like(pin_at, 64))                   # [N, 8]
    # who of X (not the king, not pinned) can move to each line square s
    S = line.shape[1]
    sc1, sd1 = self.scan_at(cx, line)                                                     # [N, 8, 8]
    sray = self.ray.index_select(0, line.reshape(-1)).reshape(N, S, 8, 7)
    src = torch.gather(sray, 3, (sd1.clamp(max=7) - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)   # [N, S, 8]
    scode = torch.gather(cx, 1, line)                                                     # [N, S]
    occY = (scode >= 7).unsqueeze(-1)
    one = sd1 == 1
    mover_ok = (self._slider(sc1, self.orth9[:8], 'X') | (one & (sc1 == 1) & self.downdiag & occY))
    mover_ok = mover_ok & ~(src.unsqueeze(-1) == pin_sq.view(N, 1, 1, 8)).any(dim=-1)
    sk = self.kn.index_select(0, line.reshape(-1)).reshape(N, S, 8)
    skc = torch.gather(cx, 1, sk.reshape(N, -1)).reshape(N, S, 8)
    kn_ok = (skc == 2) & ~(sk.unsqueeze(-1) == pin_sq.view(N, 1, 1, 8)).any(dim=-1)
    # pawn pushes onto an empty line square: from s - 8, or from s - 16 (s on rank 4) over an empty s - 8
    s8 = (line - 8).clamp(min=0)
    s16 = (line - 16).clamp(min=0)
    c8, c16 = torch.gather(cx, 1, s8), torch.gather(cx, 1, s16)
    pinned8 = (s8.unsqueeze(-1) == pin_sq.unsqueeze(1)).any(dim=-1)
    pinned16 = (s16.unsqueeze(-1) == pin_sq.unsqueeze(1)).any(dim=-1)
    emptyS = (scode == 0) & (line < 64)
    push = emptyS & (((line >= 8) & (c8 == 1) & ~pinned8)
                     | ((line >= 24) & (line < 32) & (c8 == 0) & (c16 == 1) & ~pinned16))
    real = (line < 64)
    block = real & (mover_ok.any(dim=-1) | kn_ok.any(dim=-1) | push)
    # en passant of the checking pawn (conservative)
    epv = (ep >= 40) & (ep <= 47)
    epc = ep.clamp(max=63)
    vict = (epc - 8).clamp(min=0)
    efile = epc % 8
    lp = (efile > 0) & (torch.gather(codes, 1, (vict - 1).clamp(min=0).unsqueeze(1)).squeeze(1) == 1)
    rp = (efile < 7) & (torch.gather(codes, 1, (vict + 1).clamp(max=63).unsqueeze(1)).squeeze(1) == 1)
    ep_esc = epv & (lp | rp) & ((line == vict.unsqueeze(1)) | (line == epc.unsqueeze(1))).any(dim=1)
    escape = flight.any(dim=1) | ((n_chk == 1) & (block.any(dim=1) | ep_esc))
    return (n_chk > 0) & ~escape


def child_castle(castle_them, to):
  """The opponent's castling rights after our move (their frame): they lose a side when we capture its rook square."""
  return torch.stack([castle_them[:, 0] & (to != 63), castle_them[:, 1] & (to != 56)], dim=1)


def own_castle_after(castle_us, fr, mover):
  """Our castling rights after our own move (our frame): a king move loses both, a rook leaving h1 / a1 its side."""
  king = mover == 6
  return torch.stack([castle_us[:, 0] & ~king & (fr != 7), castle_us[:, 1] & ~king & (fr != 0)], dim=1)


def ep_after(fr, to, mover):
  """The en-passant target for the opponent after our move, in the opponent's frame (64 = none)."""
  dbl = (mover == 1) & (to - fr == 16)
  return torch.where(dbl, _vflip(fr + 8), torch.full_like(fr, 64))


# ==================================================================================================== the network
def _rep(x, n: int):
  """[A, ...] -> [A * n, ...]: every row repeated n times (a, a, ..., b, b, ...)."""
  return x.unsqueeze(1).expand(x.shape[0], n, *x.shape[1:]).reshape(x.shape[0] * n, *x.shape[1:])


class ReplyBlock(nn.Module):
  """reply -> squares cross-attention (+ relation terms on the six after-reply masks), reply <-> reply self-attention
  within each parent move, reply -> parent move token, SwiGLU FFN. Pre-norm residual sub-blocks at width D."""

  def __init__(self, D: int, s_dim: int, dm: int, heads: int, norm_type: str, ffn_mult: int = 2):
    super().__init__()
    from move_relations import MoveRelationTerms, NUM_CHANNELS
    assert NUM_CHANNELS == NUM_MASKS and D % heads == 0
    self.h, self.dk = heads, D // heads
    self.scale = self.dk ** -0.5
    self.ln_s = make_norm(norm_type, s_dim)
    self.ln1 = make_norm(norm_type, D)
    self.xq = nn.Linear(D, D, bias=False)
    self.xkv = nn.Linear(s_dim, 2 * D, bias=False)
    self.xproj = nn.Linear(D, D, bias=False)
    self.rel = MoveRelationTerms(heads, self.dk)                  # C1 [h, 6], Pq [h, 6, dk]: plain zeros, no RNG draw
    self.ln2 = make_norm(norm_type, D)
    self.qkv = nn.Linear(D, 3 * D, bias=False)
    self.proj = nn.Linear(D, D, bias=False)
    self.ln_p = make_norm(norm_type, dm)
    self.par = nn.Linear(dm, D, bias=False)                      # single-key attention to the parent = Wo Wv parent
    self.ln3 = make_norm(norm_type, D)
    self.ffn_in = nn.Linear(D, 2 * ffn_mult * D, bias=False)
    self.ffn_out = nn.Linear(ffn_mult * D, D, bias=False)

  def _heads(self, t):
    B, T, _ = t.shape
    return t.reshape(B, T, self.h, self.dk).transpose(1, 2)

  def _attn(self, qh, kh, vh, bias):
    s = torch.matmul(qh, kh.transpose(2, 3)) * self.scale + bias.to(qh.dtype)
    o = torch.matmul(torch.softmax(s, dim=-1), vh)
    B, _, T, _ = o.shape
    return o.transpose(1, 2).reshape(B, T, self.h * self.dk)

  def forward(self, x, flow, masks, grp_bias, parent, R: int):
    """x [B, T, D] (T = K R, parent-major), flow [B, 64, S], masks [B, T, 6, 64], grp_bias [B K, 1, 1, R] (-1e4 on
    illegal / unselected replies), parent [B, K, dm]."""
    B, T, D = x.shape
    K = T // R
    qh = self._heads(self.xq(self.ln1(x)))
    k, v = self.xkv(self.ln_s(flow)).chunk(2, dim=-1)
    x = x + self.xproj(self._attn(qh, self._heads(k), self._heads(v), self.rel.bias(qh, masks)))
    q, k, v = self.qkv(self.ln2(x)).reshape(B * K, R, 3 * D).chunk(3, dim=-1)
    x = x + self.proj(self._attn(self._heads(q), self._heads(k), self._heads(v), grp_bias).reshape(B, T, D))
    p = self.par(self.ln_p(parent))                                                          # [B, K, D]
    x = x + p.unsqueeze(2).expand(B, K, R, D).reshape(B, T, D)
    g, u = self.ffn_in(self.ln3(x)).chunk(2, dim=-1)
    return x + self.ffn_out(F.silu(g) * u)


class ReplyStream(nn.Module):
  """forward(flow, squares, pol, sel, valid, xo) -> (policy add [B, 1858], value / value2 / HL-Gauss injects or None).
  flow = the decoder's square input [B, 64, S]; squares = the input record; pol = the decoder's 1858 logits; sel /
  valid / xo = the decoder's token pairs, validity and final token states."""

  def __init__(self, s_dim: int, dm: int, dim: int, k: int, r: int, layers: int, norm_type: str, temp_init: float,
               to_value: bool, mate_check: bool, scorer: bool, inject_dim: int, value2: bool, hlg: bool):
    super().__init__()
    assert k >= 1 and r >= 1 and layers >= 1
    self.k, self.r, self.D = int(k), int(r), int(dim)
    self.k1, self.r1 = (self.k + 1) // 2, self.r // 2
    self.k2, self.r2 = self.k - self.k1, self.r - self.r1
    self.mate_check, self.use_scorer, self.to_value = bool(mate_check), bool(scorer), bool(to_value)
    self.rules = ChessRules()
    self.register_buffer('mv_pair_flat', torch.tensor([f * 64 + t for f, t in zip(FROM_1858, TO_1858)]), persistent=False)
    self.register_buffer('mv_from', torch.tensor(FROM_1858), persistent=False)
    self.register_buffer('mv_to', torch.tensor(TO_1858), persistent=False)
    self.register_buffer('mv_slot', torch.tensor([{'q': 1, 'r': 2, 'b': 3}.get(m[4], 0) if len(m) == 5 else 0
                                                  for m in MOVES_1858]), persistent=False)
    self.register_buffer('promo_code', torch.tensor(PROMO_CODE), persistent=False)
    self.register_buffer('ep_targets', torch.arange(40, 48), persistent=False)
    self.register_buffer('slot_tie', (NSLOT - torch.arange(NSLOT)).float() * 1e-5, persistent=False)
    self.register_buffer('pv_signed', torch.tensor([0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0], dtype=torch.float32),
                         persistent=False)
    D = self.D
    heads = max(1, D // 32)
    self.in_norm = make_norm(norm_type, s_dim)
    self.w_from = nn.Linear(s_dim, D, bias=False)
    self.w_to = nn.Linear(s_dim, D, bias=False)
    self.par_norm = make_norm(norm_type, dm)
    self.w_par = nn.Linear(dm, D, bias=False)
    self.w_feat = nn.Linear(NUM_REPLY_FEATS, D)
    self.blocks = nn.ModuleList([ReplyBlock(D, s_dim, dm, heads, norm_type) for _ in range(layers)])
    self.out_norm = make_norm(norm_type, D)
    self.score_hidden = nn.Linear(D, max(1, D // 2))
    self.score_out = nn.Linear(max(1, D // 2), 1)
    self.log_temp = nn.Parameter(torch.tensor([math.log(float(temp_init))]))
    self.policy_w = nn.Parameter(torch.zeros(1))                 # zero-init: step 0 == the control
    if self.use_scorer:
      self.sc_sq = nn.Linear(s_dim, 2, bias=False)               # per-square from / to score (detached trunk input)
      self.sc_type = nn.Parameter(torch.zeros(6 * 7))            # mover type x victim (none, P..K)
    self.value_inject = self.value2_inject = self.hlg_inject = None
    if self.to_value:
      self.log_temp_v = nn.Parameter(torch.tensor([math.log(0.1)]))
      self.value_inject = nn.Linear(NUM_VALUE_FEATS, inject_dim, bias=False)
      nn.init.zeros_(self.value_inject.weight)
      if value2:
        self.value2_inject = nn.Linear(NUM_VALUE_FEATS, inject_dim, bias=False)
        nn.init.zeros_(self.value2_inject.weight)
      if hlg:
        self.hlg_inject = nn.Linear(NUM_VALUE_FEATS, inject_dim, bias=False)
        nn.init.zeros_(self.hlg_inject.weight)
    self.keep_debug = False      # tests: keep the exact intermediate tensors in self._dbg
    self._dbg = None
    self._last = None            # training stash for the auxiliary losses

  # ------------------------------------------------------------------------------------------------ exact part
  @torch.no_grad()
  def root(self, squares):
    """Record [B, 64, >= 119] -> codes [B, 64], our / their castling rights [B, 2], en-passant target [B] (64 none)."""
    from square_features import codes_from_record
    codes = codes_from_record(squares)
    castle = squares[:, 0, 112:114] > 0
    them = squares[:, 0, 114:116] > 0
    pushed = squares[:, 32:40, 118] > 0
    ep = torch.where(pushed.any(dim=1), (pushed.to(torch.long) * self.ep_targets).amax(dim=1),
                     torch.full_like(codes[:, 0], 64))
    return codes, castle, them, ep

  @torch.no_grad()
  def select_moves(self, A, pol):
    """Our K moves: (idx [B, K] 1858 indices, valid [B, K], legal1858 [B, 1858], forcing1858 [B, 1858])."""
    rules = self.rules
    B = pol.shape[0]
    piece = torch.where((A['mover'] == 1) & (A['to'] >= 56), torch.full_like(A['mover'], 5), A['mover'])
    gc = rules.gives_check(A['cx'], A['kY'], A['fr'], A['to'], piece) & (A['castle_k'] == 0)
    pairs = torch.where(A['legal'], A['fr'] * 64 + A['to'], torch.full_like(A['fr'], 4096))
    ones = torch.ones(pairs.shape, dtype=torch.float32, device=pol.device)
    zero = torch.zeros(B, 4097, dtype=torch.float32, device=pol.device)
    # a promotion entry (q / r / b suffix) is a move only for a pawn (the bare pair is the knight promotion or the move)
    promo_ok = (self.mv_slot == 0) | (A['cx'].index_select(1, self.mv_from) == 1)
    legal1858 = (zero.scatter(1, pairs, ones).index_select(1, self.mv_pair_flat) > 0.5) & promo_ok
    fpairs = torch.where(A['legal'] & ((A['victim'] > 0) | gc), pairs, torch.full_like(pairs, 4096))
    forcing1858 = (zero.scatter(1, fpairs, ones).index_select(1, self.mv_pair_flat) > 0.5) & promo_ok
    pf = pol.detach().float()
    s1 = torch.where(legal1858, pf, torch.full_like(pf, MASK))
    idx = torch.topk(s1, self.k1, dim=1).indices
    if self.k2 > 0:
      s2 = torch.where(legal1858, pf + 1000.0 * forcing1858.to(pf.dtype), torch.full_like(pf, MASK))
      s2 = s2.scatter(1, idx, torch.full(idx.shape, 2 * MASK, dtype=pf.dtype, device=pf.device))
      idx = torch.cat([idx, torch.topk(s2, self.k2, dim=1).indices], dim=1)
    return idx, torch.gather(legal1858, 1, idx), legal1858, forcing1858

  @torch.no_grad()
  def move_parts(self, codes, idx):
    """1858 indices [B, K] of moves on boards codes -> fr, to, piece on to, castle kind, en passant, mover, victim."""
    fr = self.mv_from[idx]
    to = self.mv_to[idx]
    slot = self.mv_slot[idx]
    mover = torch.gather(codes, 1, fr)
    victim = torch.gather(codes, 1, to)
    piece = torch.where((mover == 1) & (to >= 56), self.promo_code[slot], mover)
    ck = torch.where((mover == 6) & (victim == 4), torch.where(to == 7, torch.ones_like(to), torch.full_like(to, 2)),
                     torch.zeros_like(to))
    is_ep = (mover == 1) & (victim == 0) & (((to - fr) == 7) | ((to - fr) == 9))
    return fr, to, piece, ck, is_ep, mover, victim

  def scorer_logits(self, flow, C, K: int):
    """Learned reply scorer [B K, NSLOT] (child-frame slots) from the DETACHED trunk states (None without a scorer).
    Gradient reaches only the scorer's own two tensors (through ReplyScorerWeight)."""
    if not self.use_scorer:
      return None
    fd = flow.detach().float()
    fn = fd * torch.rsqrt(fd.pow(2).mean(-1, keepdim=True) + 1e-6)
    a2 = F.linear(fn, self.sc_sq.weight.float()).index_select(1, self.rules.flip)          # [B, 64 child squares, 2]
    a2 = _rep(a2, K)
    vic = torch.where(C['victim'] > 0, C['victim'] - 6, torch.zeros_like(C['victim']))
    ty = (C['mover'].clamp(1, 6) - 1) * 7 + vic
    return (torch.gather(a2[..., 0], 1, C['fr'].clamp(max=63)) + torch.gather(a2[..., 1], 1, C['to'].clamp(max=63))
            + self.sc_type.float().index_select(0, ty.reshape(-1)).reshape(ty.shape))

  @torch.no_grad()
  def select_replies(self, C, lr):
    """R reply slots per child [B K, R]: floor(R/2) by the forcing tier (+ victim value, check, the scorer as a
    tie-break), the rest by the learned scorer among the remaining legal replies; all legal ones when <= R exist."""
    rules = self.rules
    piece = torch.where((C['mover'] == 1) & (C['to'] >= 56), torch.full_like(C['mover'], 5), C['mover'])
    gc = rules.gives_check(C['cx'], C['kY'], C['fr'], C['to'], piece) & (C['castle_k'] == 0)
    forcing = C['legal'] & (C['in_check'].unsqueeze(1) | (C['victim'] > 0) | gc)
    pv = rules.pval
    prio = 2.0 * pv[C['victim']] / 9.0 + gc.float() - 0.1 * pv[C['mover']] / 9.0
    lrd = torch.zeros_like(prio) if lr is None else lr.detach().float()
    s2 = torch.where(C['legal'], lrd + self.slot_tie, torch.full_like(prio, MASK))
    if self.r1 == 0:
      return torch.topk(s2, self.r2, dim=1).indices, gc
    s1 = torch.where(C['legal'], 8.0 * forcing.float() + prio + 0.5 * torch.tanh(lrd) + self.slot_tie,
                     torch.full_like(prio, MASK))
    rsel = torch.topk(s1, self.r1, dim=1).indices
    s2 = s2.scatter(1, rsel, torch.full(rsel.shape, 2 * MASK, dtype=s2.dtype, device=s2.device))
    return torch.cat([rsel, torch.topk(s2, self.r2, dim=1).indices], dim=1), gc

  @torch.no_grad()
  def mate_in_one(self, G, gcodes):
    """[N] bool: X (to move in G) has a checkmate in one among its first MATE_Q checking moves (exactly verified)."""
    rules = self.rules
    N = gcodes.shape[0]
    piece = torch.where((G['mover'] == 1) & (G['to'] >= 56), torch.full_like(G['mover'], 5), G['mover'])
    gcG = rules.gives_check(G['cx'], G['kY'], G['fr'], G['to'], piece) & (G['castle_k'] == 0) & G['legal']
    if not self.mate_check:
      return torch.zeros(N, dtype=torch.bool, device=gcodes.device), gcG.sum(dim=1)
    pv = rules.pval
    # priority among the checking moves (mates are mostly SAFE checks: the target not attacked by them, or defended by a
    # second piece of ours), then checks next to their king, then heavier pieces / captures
    nX = rules.attack_counts(G['cx'], G['c1'], G['d1'], 'X')
    to63 = G['to'].clamp(max=63)
    attY_t = torch.gather(G['attY'], 1, to63)
    safe = ~attY_t | (torch.gather(nX, 1, to63) >= 2)
    _, dist_k, _, _ = rules.pair(G['kY'].unsqueeze(1), to63)
    mp = (2.0 * safe.float() + 0.5 * (dist_k == 1).float() + 0.3 * pv[piece] / 9.0 + 0.2 * (G['victim'] > 0).float()
          + self.slot_tie)
    mp = torch.where(gcG, mp, torch.full_like(mp, MASK))
    mq = torch.topk(mp, MATE_Q, dim=1).indices                                            # [N, Q]
    g = lambda x: torch.gather(x, 1, mq).reshape(-1)
    fr, to, pc, isep, mv = g(G['fr']), g(G['to']), g(piece), g(G['is_ep']), g(G['mover'])
    gg = rules.play(_rep(gcodes, MATE_Q), fr, to, pc, torch.zeros_like(fr), isep)
    mated = rules.checkmated(gg, ep_after(fr, to, mv)).reshape(N, MATE_Q) & torch.gather(gcG, 1, mq)
    return mated.any(dim=1), gcG.sum(dim=1)

  @torch.no_grad()
  def _masks_feats(self, A_bal, f_m, land_m, C_in_check, r, G, gcodes, mate1, n_chk_moves):
    """The six after-reply masks [N2, 6, 64] and NUM_REPLY_FEATS features [N2, F] (grandchild = our frame)."""
    rules = self.rules
    N2 = gcodes.shape[0]
    sq = rules.sq.view(1, 64)
    pv = rules.pval
    land_c = torch.where(r['ck'] == 1, torch.full_like(r['to'], 6), torch.where(r['ck'] == 2, torch.full_like(r['to'], 2), r['to']))
    tg = _vflip(land_c)                                                                      # the reply's landing square
    fg = _vflip(r['fr'])
    isX = (gcodes >= 1) & (gcodes <= 6)
    isY = gcodes >= 7
    attX, attY = G['attX'], G['attY']
    # 0 anchors
    m0 = (sq == f_m.unsqueeze(1)) | (sq == land_m.unsqueeze(1)) | (sq == fg.unsqueeze(1)) | (sq == tg.unsqueeze(1))
    # 1 the reply piece's attacks after the reply, 5 our attackers of its square
    c1r = torch.gather(G['c1'], 1, tg.view(N2, 1, 1).expand(-1, 1, 8)).squeeze(1)       # [N2, 8]
    d1r = torch.gather(G['d1'], 1, tg.view(N2, 1, 1).expand(-1, 1, 8)).squeeze(1)
    dtj, stj, knr, _ = rules.pair(tg.unsqueeze(1), sq)                                    # [N2, 64]
    _, _, _, pw_rev = rules.pair(sq, tg.unsqueeze(1))                                     # an X pawn on j would attack tg
    p = torch.gather(gcodes, 1, tg.unsqueeze(1))                                          # [N2, 1] the reply piece (Y)
    orth = rules.orth9.index_select(0, dtj.reshape(-1)).reshape(dtj.shape)
    reach = stj <= rules._g9(d1r, dtj, 0)
    m1 = (((dtj < 8) & rules._slider(p, orth, 'Y') & reach) | ((p == 12) & (dtj < 8) & (stj == 1))
          | ((p == 8) & knr) | ((p == 7) & pw_rev))
    att_dir = rules._ray_attackers(c1r, d1r, 'X')                                         # [N2, 8]
    m5 = ((dtj < 8) & rules._g9(att_dir, dtj, False) & (stj == rules._g9(d1r, dtj, 0))) | (knr & (gcodes == 2))
    # 2 our attacked pieces, 3 our hanging pieces
    m2 = isX & attY
    m3 = m2 & ~attX & (gcodes != 6)
    # 4 the check line on our king + our king's flights
    dkj, skj, _, _ = rules.pair(G['kX'].unsqueeze(1), sq)
    cd = G['chk_dir'].unsqueeze(1)
    m4 = (cd < 8) & (dkj == cd) & (skj <= G['chk_dist'].unsqueeze(1)) | (sq == G['kn_chk_sq'].unsqueeze(1))
    m4 = m4 | ((G['ring'].unsqueeze(-1) == sq.unsqueeze(1)) & G['king_dir_ok'].unsqueeze(-1)).any(dim=1)
    masks = torch.stack([m0, m1, m2, m3, m4, m5], dim=1)                                  # [N2, 6, 64] bool
    # features
    bal = (self.pv_signed.index_select(0, gcodes.reshape(-1)).reshape(gcodes.shape)).sum(dim=1)
    hang_v = pv.index_select(0, gcodes.reshape(-1)).reshape(gcodes.shape)
    their_hang = isY & attX & ~attY & (gcodes != 12)
    mover1h = (r['mover'].unsqueeze(1) == torch.arange(1, 7, device=gcodes.device).view(1, 6)).float()
    nl = G['n_legal']
    f = [mover1h,
         (pv[r['victim']] / 9.0).unsqueeze(1),
         G['in_check'].float().unsqueeze(1),
         C_in_check.float().unsqueeze(1),
         (r['ck'] > 0).float().unsqueeze(1),
         r['is_ep'].float().unsqueeze(1),
         ((r['mover'] == 1) & (r['to'] >= 56)).float().unsqueeze(1),
         (G['n_chk'] >= 2).float().unsqueeze(1),
         (nl.float() / 40.0).unsqueeze(1),
         (G['king_moves'].float() / 8.0).unsqueeze(1),
         (G['in_check'] & (nl == 0)).float().unsqueeze(1),
         (~G['in_check'] & (nl == 0)).float().unsqueeze(1),
         mate1.float().unsqueeze(1),
         (bal / 39.0).unsqueeze(1),
         ((bal - A_bal) / 9.0).unsqueeze(1),
         (m3.float().sum(dim=1) / 4.0).unsqueeze(1),
         ((hang_v * m3.float()).amax(dim=1) / 9.0).unsqueeze(1),
         (their_hang.float().sum(dim=1) / 4.0).unsqueeze(1),
         ((hang_v * their_hang.float()).amax(dim=1) / 9.0).unsqueeze(1),
         torch.gather(attX, 1, tg.unsqueeze(1)).float(),
         torch.gather(attY, 1, tg.unsqueeze(1)).float(),
         (tg == land_m).float().unsqueeze(1),
         (n_chk_moves.float() / 8.0).unsqueeze(1),
         masks[:, [1, 2, 5]].float().sum(dim=-1) / 8.0]
    feats = torch.cat(f, dim=1)
    assert feats.shape[1] == NUM_REPLY_FEATS, feats.shape
    return masks, feats

  # ------------------------------------------------------------------------------------------------ forward
  def forward(self, flow, squares, pol, sel, valid, xo):
    rules = self.rules
    B, K, R = flow.shape[0], self.k, self.r
    N1 = B * K
    with torch.no_grad():
      codes, castle, them, ep = self.root(squares)
      A = rules.analyze(codes, castle, ep)
      idx, m_valid, legal1858, forcing1858 = self.select_moves(A, pol)
      f_m, t_m, piece_m, ck_m, ep_m, mover_m, _ = self.move_parts(codes, idx)
      fl, tl, ml = f_m.reshape(-1), t_m.reshape(-1), mover_m.reshape(-1)
      child = rules.play(_rep(codes, K), fl, tl, piece_m.reshape(-1), ck_m.reshape(-1), ep_m.reshape(-1))
      C = rules.analyze(child, child_castle(_rep(them, K), tl), ep_after(fl, tl, ml))
      ours_after = own_castle_after(_rep(castle, K), fl, ml)
    lr = self.scorer_logits(flow, C, K)                                                   # [N1, NSLOT] or None
    with torch.no_grad():
      rsel, gc_c = self.select_replies(C, lr)                                             # [N1, R]
      gr = lambda x: torch.gather(x, 1, rsel)
      tv = gr(C['legal']) & m_valid.reshape(N1, 1)                                         # token valid [N1, R]
      r = {k_: gr(C[k_]).reshape(-1) for k_ in ('fr', 'to', 'mover', 'victim', 'castle_k', 'is_ep')}
      r['ck'] = r.pop('castle_k')
      r['fr'], r['to'] = r['fr'].clamp(max=63), r['to'].clamp(max=63)                     # off-board slots: masked anyway
      r_piece = torch.where((r['mover'] == 1) & (r['to'] >= 56), torch.full_like(r['mover'], 5), r['mover'])
      gcodes = rules.play(_rep(child, R), r['fr'], r['to'], r_piece, r['ck'], r['is_ep'])
      G = rules.analyze(gcodes, child_castle(_rep(ours_after, R), r['to']), ep_after(r['fr'], r['to'], r['mover']), maps=True)
      mate1, n_chk_moves = self.mate_in_one(G, gcodes)
      A_bal = _rep(_rep(self.pv_signed.index_select(0, codes.reshape(-1)).reshape(codes.shape).sum(dim=1), K), R)
      land_m = torch.where(ck_m == 1, torch.full_like(t_m, 6), torch.where(ck_m == 2, torch.full_like(t_m, 2), t_m))
      masks, feats = self._masks_feats(A_bal, _rep(fl, R), _rep(land_m.reshape(-1), R), _rep(C['in_check'], R), r, G,
                                       gcodes, mate1, n_chk_moves)
      tvf = tv.reshape(-1, 1)
      masks = masks & tvf.unsqueeze(-1)
      feats = feats * tvf.to(feats.dtype)
      mated = (G['in_check'] & (G['n_legal'] == 0)).reshape(B, K, R)
      stale = (~G['in_check'] & (G['n_legal'] == 0)).reshape(B, K, R)
      win1 = mate1.reshape(B, K, R)
      no_reply = (C['n_legal'] == 0).reshape(B, K)
      c_chk = C['in_check'].reshape(B, K)
      r_fg = _vflip(r['fr']).reshape(B, K * R)
      land_c = torch.where(r['ck'] == 1, torch.full_like(r['to'], 6), torch.where(r['ck'] == 2, torch.full_like(r['to'], 2), r['to']))
      r_tg = (_vflip(land_c)).reshape(B, K * R)
      pair_m = self.mv_pair_flat[idx]                                                     # [B, K]
    if self.keep_debug:
      self._dbg = dict(codes=codes, castle=castle, them=them, ep=ep, A=A, idx=idx, m_valid=m_valid, legal1858=legal1858,
                       forcing1858=forcing1858, child=child, C=C, rsel=rsel, tv=tv, gcodes=gcodes, G=G, mate1=mate1,
                       masks=masks, feats=feats, ours_after=ours_after)
    # ---- reply tokens
    T = K * R
    fn = self.in_norm(flow)
    P = torch.cat([self.w_from(fn), self.w_to(fn)], dim=1)                                 # [B, 128, D]: project, gather
    g = torch.gather(P, 1, torch.cat([r_fg, r_tg + 64], dim=1).unsqueeze(-1).expand(-1, -1, self.D))
    x = g[:, :T] + g[:, T:]
    match = (sel.unsqueeze(1) == pair_m.unsqueeze(2)).to(xo.dtype)                         # [B, K, M]
    parent = torch.matmul(match, xo)                                                      # [B, K, dm] the decoder tokens
    x = x + self.w_par(self.par_norm(parent)).unsqueeze(2).expand(B, K, R, self.D).reshape(B, T, self.D)
    x = x + self.w_feat(feats.to(x.dtype)).reshape(B, T, self.D)
    mk = masks.reshape(B, T, NUM_MASKS, 64).to(x.dtype)
    grp_bias = ((~tv).to(x.dtype) * MASK).reshape(N1, 1, 1, R)
    for blk in self.blocks:
      x = blk(x, flow, mk, grp_bias, parent, R)
    s = torch.tanh(self.score_out(F.silu(self.score_hidden(self.out_norm(x))))).float().reshape(B, K, R)
    one = torch.ones_like(s)
    s = torch.where(mated, -one, torch.where(stale, torch.zeros_like(s), torch.where(win1, one, s)))
    tvr = tv.reshape(B, K, R)
    v, wmin = soft_min(s, tvr, torch.exp(self.log_temp.float()).clamp(min=0.01))       # [B, K]
    v = torch.where(no_reply, c_chk.to(v.dtype), v) * m_valid.to(v.dtype)               # exact mate +1 / stalemate 0
    pol_add = torch.zeros_like(pol).scatter(1, idx, (self.policy_w.float() * v).to(pol.dtype))
    if self.training:
      self._last = dict(v=v, idx=idx, m_valid=m_valid,
                        sc_logit=None if lr is None else torch.gather(lr, 1, rsel), sc_valid=tv,
                        sc_tgt=wmin.detach().reshape(N1, R),
                        sc_rows=(tv.sum(dim=1) >= 2) & ~no_reply.reshape(-1))
    if self.value_inject is None:
      return pol_add, None, None, None
    mv = m_valid.to(v.dtype)
    any_m = m_valid.any(dim=1, keepdim=True).to(v.dtype)
    tv2 = torch.exp(self.log_temp_v.float()).clamp(min=0.01)
    a = torch.softmax(torch.where(m_valid, v / tv2, torch.full_like(v, MASK)), dim=1) * any_m
    vmax = torch.where(m_valid, v, torch.full_like(v, -2.0)).amax(dim=1, keepdim=True) * any_m
    n_m = mv.sum(dim=1, keepdim=True)
    feat = torch.cat([(a * v).sum(dim=1, keepdim=True), v[:, :1] * mv[:, :1], vmax,
                      (m_valid & no_reply & c_chk).any(dim=1, keepdim=True).to(v.dtype),
                      (m_valid & no_reply & ~c_chk).any(dim=1, keepdim=True).to(v.dtype),
                      ((mated & tvr).any(dim=-1).to(v.dtype) * mv).sum(dim=1, keepdim=True) / n_m.clamp(min=1.0),
                      n_m / K, A['in_check'].to(v.dtype).unsqueeze(1), (A['n_legal'].to(v.dtype) / 40.0).unsqueeze(1)], dim=1)
    feat = feat.to(self.value_inject.weight.dtype)
    out = [m(feat) if m is not None else None for m in (self.value_inject, self.value2_inject, self.hlg_inject)]
    return (pol_add, *out)


# ==================================================================================================== losses / cost
def soft_min(s, valid, temp):
  """Soft minimum over the last axis: sum softmax(-s / T) s over the valid entries (0 where none is valid) and the
  weights. -> min as T -> 0; always inside [min, mean] (no count bias, unlike -T logsumexp(-s / T))."""
  w = torch.softmax(torch.where(valid, -s / temp, torch.full_like(s, MASK)), dim=-1) * valid.any(dim=-1, keepdim=True).to(s.dtype)
  return (w * s).sum(dim=-1), w


def reply_aux_loss(st, policy_target, value_target):
  """ReplyAuxWeight: the resolved value v_m of the teacher's top move (when it is among the selected moves) regresses to
  the root value target's W - L (mover's view). Rows without the move contribute nothing (participation 0 * v)."""
  top = policy_target.argmax(dim=1)
  hit = (st['idx'] == top.unsqueeze(1)) & st['m_valid']
  rows = hit.any(dim=1).float()
  v_sel = (st['v'] * hit.float()).sum(dim=1)
  q = (value_target[:, 0] - value_target[:, 2]).float()
  loss = ((v_sel - q).pow(2) * rows).sum() / rows.sum().clamp(min=1.0) + 0.0 * st['v'].sum()
  return loss, {'reply_aux_rows': rows.mean().detach()}


def reply_scorer_loss(st):
  """ReplyScorerWeight: KL(soft-min weights of the reply stage (detached) || softmax of the learned scorer over the same
  selected replies), over children with >= 2 legal selected replies."""
  lg, tv, tgt = st['sc_logit'].float(), st['sc_valid'], st['sc_tgt'].float()
  rows = st['sc_rows'].float()
  lp = torch.log_softmax(torch.where(tv, lg, torch.full_like(lg, MASK)), dim=-1)
  kl = (tgt * (torch.log(tgt.clamp(min=1e-9)) - lp) * tv.float()).sum(dim=-1)
  return (kl * rows).sum() / rows.sum().clamp(min=1.0) + 0.0 * lg.sum(), {'reply_scorer_rows': rows.mean().detach()}


def reply_stream_macs(s_dim: int, dm: int, D: int, k: int, r: int, layers: int, ffn_mult: int = 2, squares: int = 64):
  """Multiply-accumulates per position of the learned part (the exact rules are integer gathers / compares)."""
  T = k * r
  h = max(1, D // 32)
  dk = D // h
  inp = 2 * squares * s_dim * D + k * dm * D + T * NUM_REPLY_FEATS * D
  block = (T * D * D + squares * s_dim * 2 * D + 2 * T * squares * D + T * D * D + h * T * (dk * NUM_MASKS + NUM_MASKS * squares)
           + 3 * T * D * D + 2 * T * r * D + T * D * D + k * dm * D + 3 * T * D * ffn_mult * D)
  head = T * (D * (D // 2) + D // 2)
  return inp + layers * block + head + squares * s_dim * 2
