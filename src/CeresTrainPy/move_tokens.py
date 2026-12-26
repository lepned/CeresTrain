# License Notice
"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.
GNU GPL v3.0 — see <http://www.gnu.org/licenses/>.
"""
# End of License Notice

"""MOVE-TOKEN DECODER (design B, 2026-09-02) — an action-centric read-out.

After the square trunk encodes the board, one token per candidate MOVE
(pseudo-legal from-to pair, built in-graph) is refined by a small decoder
(self-attention among moves, cross-attention to the 64 squares, FFN) and read
out directly: the policy is one logit per move token, scattered into the
1858-way vector; the value heads get a zero-init inject of the pooled move state.

Evidence (this campaign): the dual-plane knockout showed the net moved its whole
policy function into a from-to bilinear decode; a second token set with
cross-talk (the piece plane) is worth 20-40 Elo; everything that adds RELATIONS to
square attention is a substitute — so spend compute in MOVE space instead.

Candidate construction (a SUPERSET of legal moves is what matters — a missing
legal move is un-representable, a spurious one is masked by the loss/serving):
  cand[from,to] = vis_stm_out[from,to] * (1 - own_occ[to])       (blocker-exact reach,
                                                                    own-target masked)
                + double pawn push (from on rank 1, from+8 and from+16 empty)   <- reviewer
                  finding: `vis` deliberately omits it; 3.4 % of legal moves.
                + castling as KING-TAKES-ROOK pairs (the TPG/Ceres encoding: e1h1, e1a1;
                  FRC-compatible): king square -> every own rook on the king's rank
                  (castling RIGHTS are not in the input; a phantom pair is harmless).
  Selection: TopK over the 4096 pairs of  cand + tie/4096*0.5  (tie < the 0/1 gate
  by construction — the fp16 tie-break lesson from dual_plane.py), M = MoveTokenMax.
  The decoder is permutation-equivariant and the scatter uses gathered indices, so
  only the selected SET matters (order flips under fp16 are harmless).

Promotions: 22 pairs carry 4 policy indices (bare = knight / rook lift, q, r, b).
The token head emits 4 logits per token and a constant [1858] promotion-slot
buffer selects the right one, so underpromotions are representable.

Absent moves (no token) get a floor of -30: exp(-30) ~ 1e-13 at serving, and a
missing legal move costs at most 30*p in the CE instead of destroying the logged
policy loss (a -1e4 floor would).

Everything is topk / gather / scatter / matmul / softmax (TRT-static, fixed M).
No per-sample weight matmuls (the dual_plane rel_gains 46x-slowdown class).
"""

import os
import torch
from torch import nn
import torch.nn.functional as F
from rms_norm import make_norm
from chess_geometry import VisibilityChannels
from lc0_moves_1858 import MOVES_1858, FROM_1858, TO_1858

MT_FLOOR = -30.0

# RELATIONAL BIAS among move tokens (2026-09-11 smoke) — CLOSED ARM: null on loss and TRT gate at 25M on the 256
# chassis (KLD worse, 0.91x EPS) despite large learned weights; kept for reuse of the relation plumbing, most likely
# will not move the needle (config.py prints the verdict when enabled). The decoder self-attention gets a learned
# per-head additive score bias over a few static pairwise MOVE relations (own moves A -> B):
REL_NAMES = ('same_from',        # same mover (alternatives of one piece)
             'same_to',          # same target square (two pieces can go there)
             'to_adj_to',        # destinations adjacent (king-distance 1)
             'to_align_to',      # destinations on one rank/file/diagonal, distance >= 2
             'to_adj_from',      # A lands next to B's piece
             'to_align_from',    # A lands on a line with B's piece
             'from_adj_from')    # the two movers are adjacent
NREL = len(REL_NAMES)


def _build_move_tables():
  """Constant tables: flat from*64+to per policy index, promotion slot per index
  (0 = bare/knight, 1 = q, 2 = r, 3 = b), and the [4096] from/to lookup."""
  pair_flat = [f * 64 + t for f, t in zip(FROM_1858, TO_1858)]
  slot = []
  for m in MOVES_1858:
    slot.append({'q': 1, 'r': 2, 'b': 3}.get(m[4], 0) if len(m) == 5 else 0)
  pf = torch.tensor(pair_flat, dtype=torch.long)
  sl = torch.tensor(slot, dtype=torch.long)
  return pf, sl, pf * 4 + sl


class MoveTokenBlock(nn.Module):
  """Pre-norm block: masked self-attention among move tokens, cross-attention
  from moves to the 64 square states, SwiGLU FFN. Plain matmul/softmax."""

  def __init__(self, dm: int, s_dim: int, heads: int, ffn_mult: int, norm_type: str,
               post_move: bool = False, rel_bias: bool = False):
    super().__init__()
    assert dm % heads == 0
    self.h, self.dk = heads, dm // heads
    # Relational self-attention bias (see REL_NAMES): [NREL*H] zero-init weights, kept 1-D so
    # every Muon scope routes them to AdamW; bias-like -> no_decay. Exact step-0 no-op.
    # LR family: decoder BODY (like the per-block pm_dk/pm_dv deltas), not the heads/readout
    # family the injects and mix gains sit in — it shapes attention inside the body.
    self.rel_bias = bool(rel_bias)
    if self.rel_bias:
      self.rel_w = nn.Parameter(torch.zeros(NREL * heads))
    # POST-MOVE square attention (2026-09-03, X-program item 3): a second cross-attention
    # from each move token to the 64 squares in which the two squares the move touches
    # are seen AFTER the move: the to-square's key/value get a learned per-piece delta
    # for the mover, the from-square's the 'now empty' delta. Exact and cheap: the base
    # scores/values are one shared matmul; the edits are two per-token rank-1 corrections
    # applied through one-hot masks (no [B,M,64,d] tensor, no scatter). This is the only
    # place in the net that can see a position one ply ahead.
    self.post_move = bool(post_move)
    if self.post_move:
      self.ln_pm = make_norm(norm_type, dm)
      self.pm_q = nn.Linear(dm, dm, bias=False)
      self.pm_kv = nn.Linear(s_dim, 2 * dm, bias=False)
      self.pm_proj = nn.Linear(dm, dm, bias=False)
      nn.init.zeros_(self.pm_proj.weight)              # exact step-0 no-op for the block
      # index 0 = 'empty' (the vacated from-square), 1..6 = mover piece type on the to-square
      self.pm_dk = nn.Parameter(torch.zeros(7, dm))
      self.pm_dv = nn.Parameter(torch.zeros(7, dm))
      with torch.no_grad():
        g = torch.Generator().manual_seed(0x0D0D)
        self.pm_dk.normal_(0.0, 0.02, generator=g); self.pm_dv.normal_(0.0, 0.02, generator=g)
    self.ln1 = make_norm(norm_type, dm)
    self.qkv = nn.Linear(dm, 3 * dm, bias=False)
    self.proj = nn.Linear(dm, dm, bias=False)
    self.ln2 = make_norm(norm_type, dm)
    self.ln_s = make_norm(norm_type, s_dim)
    self.xq = nn.Linear(dm, dm, bias=False)
    self.xkv = nn.Linear(s_dim, 2 * dm, bias=False)
    self.xproj = nn.Linear(dm, dm, bias=False)
    self.ln3 = make_norm(norm_type, dm)
    self.ffn_in = nn.Linear(dm, 2 * ffn_mult * dm, bias=False)     # SwiGLU: gate | up
    self.ffn_out = nn.Linear(ffn_mult * dm, dm, bias=False)

  def _attn(self, q, k, v, key_bias=None, tag=None, score_bias=None):
    B, Tq = q.shape[0], q.shape[1]
    Tk = k.shape[1]
    q = q.reshape(B, Tq, self.h, self.dk).transpose(1, 2)
    k = k.reshape(B, Tk, self.h, self.dk).transpose(1, 2)
    v = v.reshape(B, Tk, self.h, self.dk).transpose(1, 2)
    s = torch.matmul(q, k.transpose(2, 3))
    if not getattr(self, '_attn_scale_folded', False):
      s = s * (self.dk ** -0.5)                        # export_folds.py folds this into qkv/xq
    if key_bias is not None:
      s = s + key_bias.to(s.dtype)                     # [B,1,1,Tk]: -1e4 on padded keys
    if self.training and tag is not None:
      # LOGIT MONITOR (2026-09-04 ideation T0-2): the decoder has no softcap/QK-clip; the
      # trunk's clip tallies say nothing about it. Max pre-softmax score over the batch
      # (padded keys sit at -1e4 and never win). Read by MoveTokenDecoder.forward -> stats.
      setattr(self, '_amax_' + tag, s.detach().float().amax())
    if score_bias is not None:
      # [B,H,Tq,Tk] relational bias (self-attn only). Added AFTER the monitor so mt_qk_max_self
      # keeps measuring the QK score alone (rel_w magnitudes are logged separately).
      s = s + score_bias.to(s.dtype)
    a = torch.softmax(s, dim=-1)
    return torch.matmul(a, v).transpose(1, 2).reshape(B, Tq, self.h * self.dk)

  def _post_move_attn(self, h, k, v, oh_to, oh_from, mover, mrel_R=None):
    """h [B,M,dm] normed tokens; k,v [B,64,dm]; oh_to/oh_from [B,M,64] one-hots; mover [B,M] in 1..6.
    Scores s_tj = q_t.k_j + [j==to] q_t.dk[mover_t] + [j==from] q_t.dk[0]; values likewise."""
    B, M = h.shape[0], h.shape[1]
    q = self.pm_q(h).reshape(B, M, self.h, self.dk).transpose(1, 2)              # [B,h,M,dk]
    kh = k.reshape(B, 64, self.h, self.dk).transpose(1, 2)                       # [B,h,64,dk]
    vh = v.reshape(B, 64, self.h, self.dk).transpose(1, 2)
    dk_to = self.pm_dk[mover].to(q.dtype).reshape(B, M, self.h, self.dk).transpose(1, 2)   # [B,h,M,dk]
    dv_to = self.pm_dv[mover].to(q.dtype).reshape(B, M, self.h, self.dk).transpose(1, 2)
    dk_fr = self.pm_dk[0].to(q.dtype).reshape(1, self.h, 1, self.dk)
    dv_fr = self.pm_dv[0].to(q.dtype).reshape(1, self.h, 1, self.dk)
    scale = self.dk ** -0.5
    s = torch.matmul(q, kh.transpose(2, 3)) * scale                             # [B,h,M,64]
    c_to = (q * dk_to).sum(-1, keepdim=True) * scale                             # [B,h,M,1]
    c_fr = (q * dk_fr).sum(-1, keepdim=True) * scale
    s = s + c_to * oh_to.unsqueeze(1).to(s.dtype) + c_fr * oh_from.unsqueeze(1).to(s.dtype)
    if mrel_R is not None:
      s = s + self.mrel.bias(q, mrel_R)                                          # MoveTokenRelations (move_relations.py)
    a = torch.softmax(s, dim=-1)
    a_to = (a * oh_to.unsqueeze(1).to(a.dtype)).sum(-1, keepdim=True)            # [B,h,M,1]
    a_fr = (a * oh_from.unsqueeze(1).to(a.dtype)).sum(-1, keepdim=True)
    o = torch.matmul(a, vh) + a_to * dv_to + a_fr * dv_fr                        # [B,h,M,dk]
    return o.transpose(1, 2).reshape(B, M, self.h * self.dk)

  def forward(self, x, s_flow_n, key_bias, kv=None, pm=None, pm_kv=None, x_opp=None, opp_bias=None, rel=None, mrel_R=None):
    # mrel_R: MoveTokenRelations masks [B,M,6,64] (move_relations.py); read by this block's terms (`mrel`, set by the
    # decoder) on the attention named by `mrel_site` ('cross' or 'post_move'); None / no terms = the plain block.
    _mrel = getattr(self, 'mrel', None) if mrel_R is not None else None
    _mrel_site = getattr(self, 'mrel_site', None) if _mrel is not None else None
    h = self.ln1(x)
    sb = None
    if self.rel_bias:
      assert rel is not None and x_opp is None, 'relational bias needs the [B,M,M,NREL] relation tensor and own-move keys only'
      # [B,M,M,NREL] x [NREL,H] -> [B,M,M,H] -> [B,H,M,M]
      sb = torch.matmul(rel, self.rel_w.reshape(NREL, self.h).to(rel.dtype)).permute(0, 3, 1, 2)
    q, k, v = self.qkv(h).chunk(3, dim=-1)
    if x_opp is not None:
      # OPPONENT-REPLY KEYS (2026-09-04 ideation T1-2): the opponent's candidate moves are
      # extra KEYS/VALUES of the own-move self-attention, never refined themselves. They go
      # through this block's own norm and the K|V rows of the same qkv projection (no new
      # parameters), so an own move can read 'what the reply to me looks like' in move space.
      dm = k.shape[-1]
      ko, vo = torch.nn.functional.linear(self.ln1(x_opp), self.qkv.weight[dm:]).chunk(2, dim=-1)
      k = torch.cat([k, ko], dim=1); v = torch.cat([v, vo], dim=1)
      kb = torch.cat([key_bias, opp_bias], dim=-1)
    else:
      kb = key_bias
    x = x + self.proj(self._attn(q, k, v, kb, tag='self', score_bias=sb))
    h = self.ln2(x)
    # kv: precomputed [B,64,2dm] cross-attn keys|values (export-fused path, see
    # MoveTokenDecoder.forward); otherwise this block norms + projects the squares itself.
    k2, v2 = (self.xkv(s_flow_n) if kv is None else kv).chunk(2, dim=-1)
    if _mrel_site == 'cross':
      xq_h = self.xq(h)
      _qh = xq_h.reshape(xq_h.shape[0], xq_h.shape[1], self.h, self.dk).transpose(1, 2)
      if getattr(self, '_attn_scale_folded', False):
        _qh = _qh * (self.dk ** 0.5)                   # export_folds.py scaled xq by dk^-0.5: the terms read the raw q
      x = x + self.xproj(self._attn(xq_h, k2, v2, tag='cross', score_bias=_mrel.bias(_qh, mrel_R)))
    else:
      x = x + self.xproj(self._attn(self.xq(h), k2, v2, tag='cross'))
    if self.post_move:
      oh_to, oh_from, mover = pm
      k3, v3 = (self.pm_kv(s_flow_n) if pm_kv is None else pm_kv).chunk(2, dim=-1)
      x = x + self.pm_proj(self._post_move_attn(self.ln_pm(x), k3, v3, oh_to, oh_from, mover,
                                                mrel_R=(mrel_R if _mrel_site == 'post_move' else None)))
    h = self.ln3(x)
    g, u = self.ffn_in(h).chunk(2, dim=-1)
    x = x + self.ffn_out(torch.nn.functional.silu(g) * u)
    return x


class ValueQueryBlock(nn.Module):
  """LEARNED VALUE QUERY (2026-09-03, X-program item 4): one learned token that cross-attends
  to the (masked) move tokens and to the 64 squares, then an FFN. Its output joins the
  pooled move state that feeds the zero-init value inject: attention pooling instead of
  mean/max. Plain matmul/softmax; no per-sample weights."""

  def __init__(self, dm: int, s_dim: int, heads: int, ffn_mult: int, norm_type: str):
    super().__init__()
    assert dm % heads == 0
    self.h, self.dk, self.dm = heads, dm // heads, dm
    self.vq = nn.Parameter(torch.zeros(1, 1, dm))
    with torch.no_grad():
      self.vq.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(0x0A0A))
    self.ln1 = make_norm(norm_type, dm); self.q1 = nn.Linear(dm, dm, bias=False)
    self.kv1 = nn.Linear(dm, 2 * dm, bias=False); self.proj1 = nn.Linear(dm, dm, bias=False)
    self.ln2 = make_norm(norm_type, dm); self.q2 = nn.Linear(dm, dm, bias=False)
    self.ln_s = make_norm(norm_type, s_dim)
    self.kv2 = nn.Linear(s_dim, 2 * dm, bias=False); self.proj2 = nn.Linear(dm, dm, bias=False)
    self.ln3 = make_norm(norm_type, dm)
    self.ffn_in = nn.Linear(dm, 2 * ffn_mult * dm, bias=False)
    self.ffn_out = nn.Linear(ffn_mult * dm, dm, bias=False)

  def _attn(self, q, k, v, key_bias=None):
    B, Tk = k.shape[0], k.shape[1]
    q = q.reshape(B, 1, self.h, self.dk).transpose(1, 2)
    k = k.reshape(B, Tk, self.h, self.dk).transpose(1, 2)
    v = v.reshape(B, Tk, self.h, self.dk).transpose(1, 2)
    s = torch.matmul(q, k.transpose(2, 3)) * (self.dk ** -0.5)
    if key_bias is not None:
      s = s + key_bias.to(s.dtype)
    a = torch.softmax(s, dim=-1)
    return torch.matmul(a, v).transpose(1, 2).reshape(B, 1, self.h * self.dk)

  def forward(self, xo, key_bias, s_flow_n=None, kv2=None):
    """xo [B,M,dm] decoder output; key_bias [B,1,1,M]; squares via s_flow_n [B,64,S] or kv2 [B,64,2dm]."""
    B = xo.shape[0]
    x = self.vq.to(xo.dtype).expand(B, -1, -1)                                   # [B,1,dm]
    h = self.ln1(x); k1, v1 = self.kv1(xo).chunk(2, dim=-1)
    x = x + self.proj1(self._attn(self.q1(h), k1, v1, key_bias))
    h = self.ln2(x); k2, v2 = (self.kv2(s_flow_n) if kv2 is None else kv2).chunk(2, dim=-1)
    x = x + self.proj2(self._attn(self.q2(h), k2, v2))
    h = self.ln3(x); g, u = self.ffn_in(h).chunk(2, dim=-1)
    x = x + self.ffn_out(torch.nn.functional.silu(g) * u)
    return x.squeeze(1)                                                          # [B,dm]


class WriteBackBlock(nn.Module):
  """MOVE -> SQUARE WRITE-BACK (2026-09-04 ideation T1-3). One cross-attention in which
  the 64 square states are the queries and the (masked) move tokens are keys/values; the
  output projection is ZERO-INIT and the result is added to the trunk `flow` right before
  the head front-end (see ceres_net), so value/value2/unc read a per-square 'which of my
  candidate moves touch this square, and how do they look' signal instead of only the
  global mean|max bag. Exact step-0 no-op. Policy is unaffected (it reads the tokens)."""
  def __init__(self, dm: int, s_dim: int, heads: int, norm_type: str):
    super().__init__()
    assert dm % heads == 0
    self.h, self.dk = heads, dm // heads
    self.ln_q = make_norm(norm_type, s_dim)
    self.wq = nn.Linear(s_dim, dm, bias=False)
    self.wkv = nn.Linear(dm, 2 * dm, bias=False)
    self.wo = nn.Linear(dm, s_dim, bias=False)
    nn.init.zeros_(self.wo.weight)

  def forward(self, flow, xo, key_bias, any_valid):
    B = flow.shape[0]
    q = self.wq(self.ln_q(flow))                                             # [B,64,dm]
    k, v = self.wkv(xo).chunk(2, dim=-1)                                     # [B,M,dm] each
    M = k.shape[1]
    q = q.reshape(B, 64, self.h, self.dk).transpose(1, 2)
    k = k.reshape(B, M, self.h, self.dk).transpose(1, 2)
    v = v.reshape(B, M, self.h, self.dk).transpose(1, 2)
    s = torch.matmul(q, k.transpose(2, 3)) * (self.dk ** -0.5) + key_bias.to(q.dtype)
    a = torch.softmax(s, dim=-1)
    o = torch.matmul(a, v).transpose(1, 2).reshape(B, 64, self.h * self.dk)
    # no-candidate boards: every key is masked -> softmax is uniform garbage -> zero it.
    return self.wo(o) * any_valid.to(o.dtype).reshape(B, 1, 1)


class SquareUpdateBlock(nn.Module):
  """PER-BLOCK SQUARE UPDATE (2026-09-08, 'value in the decoder' arm 2). After each decoder
  block the 64 square states are the queries and the (masked, normed) move tokens are
  keys/values; the ZERO-INIT output projection is added to the square stream, and the NEXT
  block's cross-attention (and finally the value pool / head front-end) reads the updated
  squares. Write-back at every stage instead of once at the end: value gets the decoder's
  rounds of move-level reasoning, not only the pooled bag. Exact step-0 no-op."""
  def __init__(self, dm: int, s_dim: int, heads: int, norm_type: str):
    super().__init__()
    assert dm % heads == 0
    self.h, self.dk = heads, dm // heads
    self.ln_q = make_norm(norm_type, s_dim)
    self.ln_kv = make_norm(norm_type, dm)
    self.wq = nn.Linear(s_dim, dm, bias=False)
    self.wkv = nn.Linear(dm, 2 * dm, bias=False)
    self.wo = nn.Linear(dm, s_dim, bias=False)
    nn.init.zeros_(self.wo.weight)

  def forward(self, flow, x, key_bias, any_valid):
    B = flow.shape[0]
    q = self.wq(self.ln_q(flow))                                             # [B,64,dm]
    k, v = self.wkv(self.ln_kv(x)).chunk(2, dim=-1)                          # [B,M,dm] each
    M = k.shape[1]
    q = q.reshape(B, 64, self.h, self.dk).transpose(1, 2)
    k = k.reshape(B, M, self.h, self.dk).transpose(1, 2)
    v = v.reshape(B, M, self.h, self.dk).transpose(1, 2)
    s = torch.matmul(q, k.transpose(2, 3)) * (self.dk ** -0.5) + key_bias.to(q.dtype)
    a = torch.softmax(s, dim=-1)
    o = torch.matmul(a, v).transpose(1, 2).reshape(B, 64, self.h * self.dk)
    return self.wo(o) * any_valid.to(o.dtype).reshape(B, 1, 1)


class MoveTokenDecoder(nn.Module):
  def __init__(self, s_dim: int, norm_type: str, dm: int = 160, layers: int = 3,
               heads: int = 4, ffn_mult: int = 2, max_tokens: int = 128,
               value_inject_dim: int = 0, value2: bool = False, pol_bias: bool = True,
               rich_features: bool = False, value_pool: str = 'meanmax',
               value_pool_detach: bool = True, post_move: bool = False, post_move_blocks=None,
               value_query: bool = False, value_order: bool = False, soft_policy: bool = False,
               optimistic: bool = False, optimistic_blend: float = 0.0, optimistic_detach: bool = False,
               opp_max: int = 0, opp_pool: bool = False, write_back: bool = False,
               expected_value: bool = False, square_update: bool = False, trunk_mix: int = 0,
               minimax: bool = False,
               action_head: bool = False,
               reply_sup: bool = False,
               rel_bias: bool = False,
               edge_dim: int = 0,
               gives_check: bool = False,
               early_read: int = 0,
               edge_policy: bool = False,
               king_state: bool = False,
               king_offset_bias: bool = False,
               relations: bool = False, relations_counts: bool = True, relations_site: str = 'auto',
               relations_blocks=None):
    super().__init__()
    self.dm, self.M = dm, max_tokens
    # KING STATE (2026-11-28, NetDef MoveTokenKingState): every move token (own and opponent) also receives the final
    # square states of BOTH kings, found from the one-hot planes the decoder gets (squares13 channel 6 = own king,
    # 12 = enemy king; a plane-weighted sum of the squares, so no index op and a kingless record gives 0):
    #   x += flow[own king] @ kanc_own + flow[enemy king] @ kanc_enemy          (two zero-init [S, dm] tables)
    # The vector is the same for all tokens of a position; it acts through the blocks' norms / attention / FFN.
    # KING OFFSET BIAS (NetDef MoveTokenKingOffsetBias): every token's 4 slot logits += kanc_offset[mover, offset],
    # offset = the to-square's (rank, file) offset from the enemy king (15 x 15 = 225 cells), mover = the moving
    # piece type (P N B R Q K); one zero-init [6, 225] table. Both: plain zeros, no RNG draw (step 0 == the control).
    self.king_state = bool(king_state)
    self.kanc_own = nn.Parameter(torch.zeros(s_dim, dm)) if self.king_state else None
    self.kanc_enemy = nn.Parameter(torch.zeros(s_dim, dm)) if self.king_state else None
    self.king_offset_bias = bool(king_offset_bias)
    self.kanc_offset = nn.Parameter(torch.zeros(6, 225)) if self.king_offset_bias else None
    # GIVES CHECK (2026-11-27, NetDef MoveTokenGivesCheck): per token 0 none / 1 direct / 2 discovered / 3 both
    # (gives_check.py), a zero-init row of w_gc [4, dm] added to the token input (row 0 masked). No RNG draw.
    self.gives_check = bool(gives_check)
    if self.gives_check:
      from gives_check import GivesCheck
      self.gc = GivesCheck()
      self.w_gc = nn.Parameter(torch.zeros(4, dm))
    else:
      self.gc = None
      self.w_gc = None
    # EDGE INPUT (2026-10-08, NetDef MoveTokenEdgeInput): a move token IS a (from, to) pair, and the EGT edge stream
    # keeps a learned d_e state per pair. Each token (own and opponent) adds w_edge . rms(e_final[from, to]) to its input
    # embedding: one gather per token, zero-init (plain zeros: no RNG draw, so every other init is unchanged).
    self.edge_dim = int(edge_dim)
    self.w_edge = nn.Parameter(torch.zeros(self.edge_dim, dm)) if self.edge_dim > 0 else None
    # EDGE POLICY LOGITS (2026-11-28, NetDef EdgePolicyLogits): each token's 4 slot logits += rms(e_final[from, to]) . w_ep,
    # one zero-init [d_e, 1] projection (no RNG draw), so the pair state reaches the policy without passing the blocks.
    self.edge_policy = bool(edge_policy)
    assert not (self.edge_policy and self.w_edge is None), 'EdgePolicyLogits needs the edge input (MoveTokenEdgeInput)'
    self.w_ep = nn.Parameter(torch.zeros(self.edge_dim, 1)) if self.edge_policy else None
    # EARLY READ (2026-11-28, NetDef MoveTokenEarlyReadLayer): the decoder also gets an early trunk state (rms-normalised):
    #   square memory  flow + early_gain * rms(early)            (per-channel gain, zero-init: as MoveTokenTrunkMix)
    #   token input    x += early_from(rms(early))[from] + early_to(rms(early))[to]    (two zero-init S -> dm maps)
    # All zero-init (no RNG draw): step 0 == the plain decoder.
    #   2026-11-28b: several early states (MoveTokenEarlyReadLayer as a list): one gain / from / to set per state; the
    #   first set keeps the names early_gain / early_from / early_to, the others are early_gain_<i> / early_from_<i> / ...
    self.early_count = int(early_read)     # bool True = 1 (the one-state form, unchanged)
    self.early_read = self.early_count > 0
    for _i in range(self.early_count):
      _sfx = '' if _i == 0 else f'_{_i}'
      setattr(self, 'early_gain' + _sfx, nn.Parameter(torch.zeros(s_dim)))
      with torch.random.fork_rng(devices=[]):    # nn.Linear's own init draws RNG: keep the global stream untouched
        setattr(self, 'early_from' + _sfx, nn.Linear(s_dim, dm, bias=False))
        setattr(self, 'early_to' + _sfx, nn.Linear(s_dim, dm, bias=False))
      with torch.no_grad():
        getattr(self, 'early_from' + _sfx).weight.zero_()
        getattr(self, 'early_to' + _sfx).weight.zero_()
    # Relational self-attention bias (REL_NAMES): static square-pair tables (from the visibility
    # module, registered below once self.vis exists), gathered per token pair.
    self.rel_bias = bool(rel_bias)
    assert not (self.rel_bias and int(opp_max) > 0), 'MoveTokenRelBias with opponent keys: the bias covers own-move keys only'
    # 2026-09-11 TRUNK LAYER MIX — CLOSED ARM: null on loss and TRT gate at 25M on the 256 chassis (KLD worse,
    # 0.91x EPS); the gains grew (shallow layers most) but changed nothing => the decoder is not input-starved.
    # Kept for plumbing reuse; most likely will not move the needle (config.py prints the verdict when enabled).
    # Mechanism: the decoder reads `flow + sum_j g_j * rms(state_j)` where
    # state_j are intermediate trunk states (post-embedding and/or after chosen layers) and
    # g_j are per-channel gains, ZERO-INIT => bit-identical to the plain decoder at step 0
    # (a single zero factor: the gains get gradient from step 0, no product-rule canary).
    # Scale-free RMS per source (a post-norm trunk leaves intermediate layers at different
    # scales). Cost: one norm + one FMA per source over 64 tokens; no new projections or
    # keys, so the export-fused K|V path is untouched. ceres_net collects the states
    # (references only, alive for backward anyway) and passes them as `mix_states`.
    # The mix term is DECODER-INTERNAL: with square_update / write_back the returned delta is
    # (flow_cur - mixed flow), so the head front-end reads base flow + delta, never the mix.
    # Gain magnitudes are logged from ceres_net.compute_loss (mt_mix_gain_rms_<j>, log steps only).
    self.trunk_mix = int(trunk_mix)
    if self.trunk_mix > 0:
      self.mix_gain = nn.ParameterList([nn.Parameter(torch.zeros(s_dim)) for _ in range(self.trunk_mix)])
    # 2026-09-08 'value in the decoder' arms:
    #  expected_value: position value gets an additive term ev = sum_i softmax(policy)_i * u_i
    #    over the tokens (u = the per-token scalar; shared with the value-order head when that
    #    is on, else its own linear). Exported (matmul/softmax); the direction vector that maps
    #    ev onto the WDL logits lives in ceres_net (zero-init => exact step-0 no-op).
    #  square_update: SquareUpdateBlock after every decoder block (see class doc). Forces the
    #    per-block (unfused) square path since each block's cross-attn reads updated squares.
    self.expected_value = bool(expected_value)
    self.square_update = bool(square_update)
    self.minimax = bool(minimax)
    self.action_head = bool(action_head)
    # REPLY SUPERVISION (2026-09-18): the opponent-key branch gets a target from the v8 child table. For one head of the
    # LAST block's self-attention, the own-token -> opponent-token scores are trained (CE) toward the opponent token that
    # is the search's recorded reply to that move, and the attended opponent state is read out (rq_head) toward the
    # reply's q. Training-only: nothing is added to the served graph (the opponent keys themselves are the serving cost).
    self.reply_sup = bool(reply_sup)
    assert not (self.reply_sup and int(opp_max) <= 0), 'MoveTokenReplySup needs opponent tokens (MoveTokenOppMax > 0)'
    assert not (self.square_update and write_back), 'MoveTokenSquareUpdate already writes back at every block; MoveTokenWriteBack is redundant'
    # opp_max: number of OPPONENT candidate tokens offered as extra keys/values to the
    #   own-token self-attention (0 = off). opp_pool: also mean|max-pool them into the
    #   value inject (+2dm). write_back: WriteBackBlock (see class doc).
    self.M_opp = int(opp_max)
    self.opp_pool = bool(opp_pool) and self.M_opp > 0
    self.write_back = bool(write_back)
    assert not (self.M_opp > 0 and rich_features), 'rich features are own-move features; not defined for opponent tokens'
    # value_order: training-only scalar per token (`vord`), trained by ListMLE toward the
    # target's visit order (see move_token_value_order_loss). Never exported: the eval
    # graph is unchanged, so nets with/without it are bit-paired at serving.
    self.value_order = bool(value_order)
    self._last_vord = None
    # soft_policy: training-only second 4-slot readout (`spol` + its own per-move bias), trained toward the
    # temperature-flattened policy target (config Opt_LossMoveTokenSoftPolicyMultiplier). Never exported.
    self.soft_policy = bool(soft_policy)
    self._last_spol = None
    # optimistic (2026-12-26; config Opt_LossMoveTokenOptimisticPolicyMultiplier): a second 4-slot readout `pol_opt`
    # (+ its own per-move bias) on the same tokens, trained with the optimistic weighting (ceres_net: only where the
    # value head underestimates the outcome, in units of the net's own uncertainty). In training it is a stash like
    # the soft policy. At eval with optimistic_blend l > 0 the SERVED policy is the logit blend
    #   (1 - l) * vanilla + l * optimistic
    # written as ONE readout with the blended weight and bias, so the exported graph has the shape of the plain net.
    self.optimistic = bool(optimistic)
    self.optimistic_blend = float(optimistic_blend)
    # optimistic_detach (MoveTokenOptimisticDetach): the readout reads the DETACHED token states, so its loss trains
    # only the readout and its bias -- no gradient into the decoder or the trunk; every other parameter trains exactly
    # as without the readout.
    self.optimistic_detach = bool(optimistic_detach)
    self._last_pol_opt = None
    assert 0.0 <= self.optimistic_blend <= 1.0 and (self.optimistic or self.optimistic_blend == 0.0), \
        'MoveTokenOptimisticServeBlend: in [0, 1], and the optimistic readout must exist'
    # 2026-09-02 evening knobs (X-program items 1 and 3):
    #  rich_features: +17 per-token inputs derived in-graph from the board and the
    #    visibility maps - mover one-hot (6), captured one-hot (6), promotion-rank flag
    #    (1), and four attack/defence counts (to attacked by opp, to defended by own
    #    excluding the mover, from attacked by opp, from defended by own), each /4.
    #  value_pool: 'meanmax' (X form, [mean,max] = 2dm) | 'policy' ([mean, policy-
    #    weighted pool] = 2dm, param-matched to X) | 'both' ([mean,max,polpool] = 3dm).
    #    The policy-weighted pool = sum_i softmax(token score)_i * x_i - value looks at
    #    'what my likely move does' (a one-ply proxy). Weights are DETACHED by default
    #    so value cannot reshape the policy through them.
    assert value_pool in ('meanmax', 'policy', 'both'), value_pool
    self.rich_features = bool(rich_features)
    self.value_pool = value_pool
    self.value_pool_detach = bool(value_pool_detach)
    self.rich_dim = 17 if self.rich_features else 0
    self.value_query = bool(value_query)
    # 2026-09-15 POST-MOVE BLOCK SUBSET: post_move_blocks = iterable of block indices that get the post-move
    # cross-attention (None = every block when post_move is on). Full form measured 12.5 % EPS on 256x10
    # (all 4 blocks); the last-block-only form is the cheap candidate. Blocks outside the set are plain.
    if post_move and post_move_blocks is None:
      self.pm_blocks = set(range(layers))
    elif post_move:
      self.pm_blocks = set(int(i) for i in post_move_blocks)
      assert self.pm_blocks and all(0 <= i < layers for i in self.pm_blocks), f'post_move_blocks {sorted(self.pm_blocks)} out of range for {layers} blocks'
    else:
      self.pm_blocks = set()
    self.post_move = len(self.pm_blocks) > 0
    self.pool_dim = (3 * dm if value_pool == 'both' else 2 * dm) + (dm if self.value_query else 0) \
                    + (2 * dm if self.opp_pool else 0)
    # EXPORT-FUSED eval path (2026-09-03, TRT profile: decoder is launch-bound, ~101
    # kernels). Function-identical rewrites used when not training:
    #  * ONE shared RMS normalisation of the 64 squares + ONE GEMM producing every
    #    block's cross-attn K|V (each block's ln_s scale is folded into its xkv weight:
    #    W_kv (n * s) == (W_kv * s^T) n), instead of L norms + L GEMMs;
    #  * one gather for (from,to) and one gather for the two square embeddings;
    #  * PROJECT-THEN-GATHER for w_in: the 64 squares are projected through w_in's
    #    from/to column blocks ONCE and the gather then moves dm-wide rows instead of
    #    s_dim-wide ones (4x less traffic at 1024->256; the [B,M,2*s_dim] token tensor
    #    never exists), with the projection shared by the opponent branch. Exact, not
    #    an approximation -- see _w_in_squares. Motivated by the 2026-09-13 TRT
    #    profile: token assembly was the single costliest decoder-region layer.
    # Only for RMSNorm blocks. CERES_MT_FUSED_EXPORT=0 disables (A/B timing).
    self.export_fused = (os.environ.get('CERES_MT_FUSED_EXPORT', '1') or '1').strip() not in ('0', '')
    # Candidate source: private visibility module ('vis' family only). Its
    # construction runs a random probe -> fork_rng keeps the global stream
    # untouched (bit-pairing with the control; the edge-aux lesson).
    with torch.random.fork_rng(devices=[]):
      self.vis = VisibilityChannels(families=('vis',))
    if self.rel_bias:
      # ADJ = king adjacency (chebyshev 1); ALIGN = rook|bishop line minus adjacency (distance >= 2).
      # One [4096, 2] table => one gather per square pair in relations().
      _k = self.vis.vc_king.float()
      _al = (self.vis.vc_rook_line.float() + self.vis.vc_bish_line.float()).clamp(max=1.0) * (1.0 - _k)
      self.register_buffer('rel_adj', _k.reshape(-1).clone(), persistent=False)
      self.register_buffer('rel_align', _al.reshape(-1).clone(), persistent=False)
      self.register_buffer('rel_tab', torch.stack([_k.reshape(-1), _al.reshape(-1)], dim=1).contiguous(), persistent=False)
    pf, sl, pfs = _build_move_tables()
    self.register_buffer('mv_pair_flat', pf, persistent=False)      # [1858] from*64+to
    self.register_buffer('mv_pair_slot', pfs, persistent=False)     # [1858] (from*64+to)*4+slot
    ar = torch.arange(4096, dtype=torch.long)
    self.register_buffer('pair_from', ar // 64, persistent=False)   # [4096]
    self.register_buffer('pair_to', ar % 64, persistent=False)
    self.register_buffer('pair_ft', torch.stack([ar // 64, ar % 64], dim=1), persistent=False)   # [4096,2]
    # Deterministic tie-break: kept as an INT buffer and turned into fp32 at use
    # time (review B3: a float buffer is downcast under BFloat16Pure and ~4000 of
    # the 4096 tie levels collapse; fp32 ulp at 1.0 is 1.2e-7, so a 1e-4 step is
    # safe there). Max 0.5 < the 0/1 candidate gate.
    self.register_buffer('tie_rank', ar, persistent=False)
    # CASTLING = KING-TAKES-ROOK in the TPG/Ceres move encoding (e1h1 / e1a1, FRC-
    # style), NOT e1g1/e1c1 — measured on real T91 data 2026-09-02: 100 % of the
    # 1.6 % missing-target cases were king(ch 6) -> own rook(ch 4). Candidate
    # pairs: king square -> every own rook on the king's rank (superset; covers
    # Chess960). Constant same-rank table, Mul+Add only.
    sr = torch.zeros(64, 64)
    for k in range(64):
      for r in range(64):
        if k // 8 == r // 8:
          sr[k, r] = 1.0
    self.register_buffer('same_rank', sr, persistent=False)
    # Double pawn push table: from on rank 1 (squares 8..15) -> from+16.
    dbl = torch.zeros(64, 64)
    for f in range(8, 16):
      dbl[f, f + 16] = 1.0
    self.register_buffer('dbl_push', dbl, persistent=False)
    self.register_buffer('rank1', (ar[:64] // 8 == 1).float(), persistent=False)   # [64]
    # Opponent mirror (board is STM-oriented; opp pawns move DOWN): rank 6 -> from-16, mid from-8.
    dblo = torch.zeros(64, 64)
    for f in range(48, 56):
      dblo[f, f - 16] = 1.0
    self.register_buffer('dbl_push_opp', dblo, persistent=False)
    self.register_buffer('rank6', (ar[:64] // 8 == 6).float(), persistent=False)
    self.register_buffer('push_mid_opp', (ar[:64] - 8).clamp(min=0), persistent=False)
    mid = torch.arange(64, dtype=torch.long); mid = torch.where(mid < 48, mid + 8, mid)
    self.register_buffer('push_mid', mid, persistent=False)         # from -> from+8 (clamped)
    # Castling pairs (stm-relative: king e1=4, rooks h1=7 / a1=0).
    self.register_buffer('castle_pair', torch.tensor([4 * 64 + 6, 4 * 64 + 2], dtype=torch.long),
                         persistent=False)
    # Token init: concat(flow[from], flow[to], 4 vis channels of the pair).
    self.w_in = nn.Linear(2 * s_dim + 4 + self.rich_dim, dm)
    self.blocks = nn.ModuleList([MoveTokenBlock(dm, s_dim, heads, ffn_mult, norm_type, post_move=(i in self.pm_blocks),
                                                rel_bias=self.rel_bias)
                                 for i in range(layers)])
    # POST-MOVE RELATIONS (2026-11-28, NetDef MoveTokenRelations, move_relations.py): six exact masks of the board after
    # each candidate move (attacks from `to`, discovered lines through `from`, check lines, their king's flights,
    # capturers / defenders of `to`) steer the token -> square attention of the chosen blocks as BT6 terms do
    # (zero-init C1 + q.Pq per head and channel); site 'auto' = the block's post-move attention when it has one, else
    # its cross-attention. relations_counts: a zero-init per-channel count table into the token input. No RNG draw.
    self.mrel = None
    if relations:
      from move_relations import MoveRelations, MoveRelationTerms
      assert relations_site in ('auto', 'cross', 'post_move'), relations_site
      _rb = set(range(layers)) if relations_blocks is None else set(int(i) for i in relations_blocks)
      assert _rb and all(0 <= i < layers for i in _rb), f'MoveTokenRelationsBlocks {sorted(_rb)} out of range for {layers} blocks'
      self.mrel = MoveRelations(dm, counts=relations_counts)
      for _i in sorted(_rb):
        _blk = self.blocks[_i]
        _site = ('post_move' if _blk.post_move else 'cross') if relations_site == 'auto' else relations_site
        assert not (_site == 'post_move' and not _blk.post_move), f'MoveTokenRelationsSite post_move: block {_i} has no post-move attention'
        _blk.mrel = MoveRelationTerms(heads, dm // heads)
        _blk.mrel_site = _site
    self.out_ln = make_norm(norm_type, dm)
    if self.minimax:
      self.mm_v = nn.Linear(dm, 1, bias=False)
      self.mm_r = nn.Linear(dm, 1, bias=False)
      nn.init.uniform_(self.mm_v.weight, -0.02, 0.02)
      nn.init.uniform_(self.mm_r.weight, -0.02, 0.02)
      # Scalars, not vectors: one global mixing weight each, so what the arm tests is
      # whether an estimated minimax helps at all -- not a per-channel gate that could
      # absorb the effect into ordinary capacity.
      self.mm_alpha_v = nn.Parameter(torch.zeros(()))
      self.mm_alpha_r = nn.Parameter(torch.zeros(()))
      self._last_minimax = None
    if self.action_head:
      # ACTION HEAD (2026-09-17): a WDL readout per move token, exported as the 'action' output [B,1858,3] that Ceres
      # reads by name (TensorRT evaluator; used as the per-child FPU of UNVISITED children and for the first-visit
      # re-sort, gated by the ACTION_ENABLED build + UCI EnableActionHead). Trained on the v8 child table: the search's
      # q/d of every visited child, converted to the CHILD frame because Ceres stores (W,L) from the side to move AFTER
      # the move and negates it. Cost ~M*dm*3 MACs per position (the MLP action head on the trunk costs 9-12 % EPS).
      self.act = nn.Linear(dm, 3)
      nn.init.uniform_(self.act.weight, -0.02, 0.02)
      nn.init.zeros_(self.act.bias)
      self._last_act = None
    if self.reply_sup:
      self.rq_head = nn.Linear(dm // heads, 1)          # reads the reply-attended opponent state of ONE head
      nn.init.uniform_(self.rq_head.weight, -0.02, 0.02)
      nn.init.zeros_(self.rq_head.bias)
      self._last_reply = None
    if self.value_query:
      self.vq_block = ValueQueryBlock(dm, s_dim, heads, ffn_mult, norm_type)
    if self.M_opp > 0:
      # learned 'this is the opponent's move' vector added to the shared w_in embedding
      self.opp_side = nn.Parameter(torch.zeros(dm))
      with torch.no_grad():
        self.opp_side.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(0x0E0E))
      if self.opp_pool:
        self.opp_ln = make_norm(norm_type, dm)
    if self.write_back:
      self.wb = WriteBackBlock(dm, s_dim, heads, norm_type)
    if self.square_update:
      self.sq_upd = nn.ModuleList([SquareUpdateBlock(dm, s_dim, heads, norm_type) for _ in range(layers)])
    # Policy read: 4 logits per token (promotion slots). SMALL fixed-key init,
    # not zero: with both readers (pol, value inject) at zero the decoder body
    # receives no gradient at all at step 0 — the product-rule cascade this
    # campaign diagnosed (caught by test_move_tokens.py). The magnitude
    # trajectory of pol.weight remains the does-the-net-want-this diagnostic.
    # MINIMAX READOUT (2026-09-16). The decoder used to rank moves by one free score.
    # These give each move token an explicit VALUE and an explicit value-AFTER-THE-REPLY,
    # and fold both into the policy logit, so ranking is a function of an estimated
    # one-ply minimax rather than an unstructured preference. Both alphas are zero-init,
    # so the net is function-identical at the switch and the heads grow in.
    # Supervised by the v8 child table (q and reply_q); predicted, never given, at serving.
    self.pol = nn.Linear(dm, 4, bias=False)
    with torch.no_grad():
      self.pol.weight.uniform_(-0.02, 0.02, generator=torch.Generator().manual_seed(0x0B0B))
    if self.value_order:
      self.vord = nn.Linear(dm, 1, bias=False)
      with torch.no_grad():
        self.vord.weight.uniform_(-0.02, 0.02, generator=torch.Generator().manual_seed(0x0B0C))
    if self.expected_value and not self.value_order:
      self.ev_head = nn.Linear(dm, 1, bias=False)
      with torch.no_grad():
        self.ev_head.weight.uniform_(-0.02, 0.02, generator=torch.Generator().manual_seed(0x0B0D))
    if self.soft_policy:
      # The global RNG state is restored so that switching the readout on leaves every other init unchanged.
      _rng = torch.get_rng_state()
      self.spol = nn.Linear(dm, 4, bias=False)
      torch.set_rng_state(_rng)
      with torch.no_grad():
        self.spol.weight.uniform_(-0.02, 0.02, generator=torch.Generator().manual_seed(0x0B0E))
      self.mt_spol_bias = nn.Parameter(torch.zeros(1858))
    if self.optimistic:
      assert not (self.optimistic_blend > 0 and (self.value_pool != 'meanmax' or self.expected_value)), \
          'MoveTokenOptimisticServeBlend: the value pool / expected value would read a policy the value was not trained with'
      _rng = torch.get_rng_state()                      # as for spol: every other init stays unchanged
      self.pol_opt = nn.Linear(dm, 4, bias=False)
      torch.set_rng_state(_rng)
      with torch.no_grad():
        self.pol_opt.weight.uniform_(-0.02, 0.02, generator=torch.Generator().manual_seed(0x0B0F))
      self.mt_pol_opt_bias = nn.Parameter(torch.zeros(1858))
    # Per-move bias table (1858). pol_bias=False keeps it as a frozen zero BUFFER so the
    # graph/diagnostics are unchanged and the token features must carry the whole logit.
    if pol_bias:
      self.mt_pol_bias = nn.Parameter(torch.zeros(1858))
    else:
      self.register_buffer('mt_pol_bias', torch.zeros(1858), persistent=False)
    # Value inject (zero-init, separate per head — the dp_value_inject pattern).
    self.value_inject_dim = value_inject_dim
    if value_inject_dim > 0:
      self.v_inject = nn.Linear(self.pool_dim, value_inject_dim, bias=False)
      nn.init.zeros_(self.v_inject.weight)
      if value2:
        self.v2_inject = nn.Linear(self.pool_dim, value_inject_dim, bias=False)
        nn.init.zeros_(self.v2_inject.weight)

  def _fusable(self):
    from rms_norm import RMSNorm
    if getattr(self, 'square_update', False):
      return False   # each block reads UPDATED squares: no shared K|V precompute
    ok = all(isinstance(blk.ln_s, RMSNorm) for blk in self.blocks)
    if self.value_query:
      ok = ok and isinstance(self.vq_block.ln_s, RMSNorm)
    return ok

  def _w_in_squares(self, flow):
    """PROJECT-THEN-GATHER, half 1 of 2: push the 64 squares through w_in's from/to
    column blocks once, so the gather moves dm-wide rows instead of s_dim-wide ones.

    w_in is a Linear over concat(flow[from], flow[to], rest), and a linear map over a
    concatenation is the sum of its column blocks:

        w_in(cat(a, b, r)) == a @ W_from^T + b @ W_to^T + r @ W_rest^T + bias

    so projecting first and gathering second is the SAME function, not an
    approximation — no weight migration, no retrain, exact in real arithmetic (FP16
    differs only in accumulation order; verify with scripts/verify_serving_parity.py).

    The win is traffic, and it is why this is worth doing at all: the gathered/
    materialised token tensor drops from [B, M, 2*s_dim] to [B, M, dm] (1024 -> 256
    per half here, 4x), and the projection now runs over 64 squares once instead of
    over M move tokens — and is REUSED by the opponent branch, which gathers against
    the same squares. Returns [B, 128, dm]: rows 0..63 = from-projection, 64..127 =
    to-projection, stacked so one gather still serves both (see _w_in_fused).
    """
    S = flow.shape[2]
    W = self.w_in.weight
    return torch.cat([F.linear(flow, W[:, :S]), F.linear(flow, W[:, S:2 * S])], dim=1)

  def _w_in_fused(self, P, fr, to, rest, S):
    """PROJECT-THEN-GATHER, half 2 of 2: one gather over the stacked projection.

    `to + 64` indexes into the to-half of P, so the single gather of the existing
    fused path is preserved (same kernel count) while moving 4x fewer bytes.
    """
    dm = P.shape[-1]
    idx = torch.cat([fr, to + 64], dim=1)                                    # [B,2M]
    g = torch.gather(P, 1, idx.unsqueeze(-1).expand(-1, -1, dm))             # [B,2M,dm]
    m = fr.shape[1]
    return g[:, :m] + g[:, m:] + F.linear(rest, self.w_in.weight[:, 2 * S:], self.w_in.bias)

  def set_export_max(self, m: int):
    """EXPORT-TIME token cap. The decoder is permutation-equivariant with masking and
    no buffer depends on M, so a net trained at M=128 can be exported at a smaller M
    unchanged: identical outputs on every position whose candidate count fits, and
    only truncation (rarest moves dropped, floor logits) beyond it. Observed maximum
    over 100M T91 positions was 68 (mean 37). Apply to the EXPORT COPY only."""
    m = int(m)
    assert 1 <= m <= 4096, m
    old = self.M
    self.M = m
    print(f'[move_tokens] export token cap: M {old} -> {m} (trained at {old}; equivariant, '
          f'exact for positions with <= {m} candidates)')
    return old

  def relations(self, fr, to, dtype=torch.float32):
    """fr, to [B,M] long -> [B,M,M,NREL] pairwise move relations in `dtype` (static geometry, no
    parameters; the whole diagonal is zero so 'self' is not a relation). Three gathers on the
    [4096,2] (adj|align) table: (to,to), (to,from), (from,from)."""
    B, M = fr.shape
    fa, fb = fr.unsqueeze(2), fr.unsqueeze(1)                                # [B,M,1], [B,1,M]
    ta, tb = to.unsqueeze(2), to.unsqueeze(1)
    same_from, same_to = (fa == fb), (ta == tb)
    def tab2(a, b):
      return torch.index_select(self.rel_tab, 0, (a * 64 + b).reshape(-1)).reshape(B, M, M, 2).to(dtype)
    tt, tf, ff = tab2(ta, tb), tab2(ta, fb), tab2(fa, fb)
    feats = [same_from.to(dtype), same_to.to(dtype), tt[..., 0], tt[..., 1], tf[..., 0], tf[..., 1], ff[..., 0]]
    # Whole diagonal masked: a move's own from/to are always adjacent or aligned (non-knight),
    # which would otherwise hand every token a meaningless 'self' relation. Tokens are unique
    # (from,to) pairs (topk positions), so 'same from AND same to' is exactly the diagonal.
    noself = ~(same_from & same_to)
    return torch.stack(feats, dim=-1) * noself.unsqueeze(-1).to(dtype)

  def candidates(self, squares13):
    """squares13 [B,64,13] one-hot -> (cand [B,4096] in {0,1}, E [B,64,64,4])."""
    E = self.vis(squares13)                                   # [B,64,64,4]: stm_out, opp_out, stm_in, opp_in
    dt = E.dtype
    own = squares13[:, :, 1:7].sum(dim=2).clamp(max=1.0).to(dt)             # [B,64]
    empty = squares13[:, :, 0].to(dt)
    cand = E[..., 0] * (1.0 - own).unsqueeze(1)                             # own-target masked
    pawn = squares13[:, :, 1].to(dt)
    mid_empty = torch.gather(empty, 1, self.push_mid.unsqueeze(0).expand(empty.shape[0], -1))
    dbl_from = pawn * self.rank1.to(dt).unsqueeze(0) * mid_empty            # [B,64]
    cand = cand + dbl_from.unsqueeze(2) * self.dbl_push.to(dt).unsqueeze(0) * empty.unsqueeze(1)
    # Castling as king-takes-rook: cand[k, r] += king[k] * rook[r] * same_rank[k, r].
    king = squares13[:, :, 6].to(dt)                                        # [B,64]
    rook = squares13[:, :, 4].to(dt)
    cand = cand + king.unsqueeze(2) * rook.unsqueeze(1) * self.same_rank.to(dt).unsqueeze(0)
    return cand.reshape(-1, 4096).clamp(max=1.0), E

  def candidates_opp(self, squares13, E):
    """Opponent pseudo-legal candidate pairs [B,4096] from the opp_out visibility channel:
    mirror of candidates() (own-target mask on OPP pieces, opp double push, opp castling
    as king-takes-rook). Superset of the opponent's legal replies; ignores check legality."""
    dt = E.dtype
    opp = squares13[:, :, 7:13].sum(dim=2).clamp(max=1.0).to(dt)
    empty = squares13[:, :, 0].to(dt)
    cand = E[..., 1] * (1.0 - opp).unsqueeze(1)
    pawn = squares13[:, :, 7].to(dt)
    mid_empty = torch.gather(empty, 1, self.push_mid_opp.unsqueeze(0).expand(empty.shape[0], -1))
    dbl_from = pawn * self.rank6.to(dt).unsqueeze(0) * mid_empty
    cand = cand + dbl_from.unsqueeze(2) * self.dbl_push_opp.to(dt).unsqueeze(0) * empty.unsqueeze(1)
    king = squares13[:, :, 12].to(dt)
    rook = squares13[:, :, 10].to(dt)
    cand = cand + king.unsqueeze(2) * rook.unsqueeze(1) * self.same_rank.to(dt).unsqueeze(0)
    return cand.reshape(-1, 4096).clamp(max=1.0)

  def rich(self, squares13, E, fr, to):
    """[B,M,17] per-token features (see __init__). Gather/sum only (TRT-static)."""
    B, M = fr.shape
    dt = E.dtype
    own_pc = squares13[:, :, 1:7].to(dt)                                    # [B,64,6]
    opp_pc = squares13[:, :, 7:13].to(dt)
    mover = torch.gather(own_pc, 1, fr.unsqueeze(-1).expand(-1, -1, 6))      # [B,M,6]
    captured = torch.gather(opp_pc, 1, to.unsqueeze(-1).expand(-1, -1, 6))   # [B,M,6]
    promo = mover[:, :, 0] * (fr >= 48).to(dt)                              # pawn on rank 7 -> promotion
    own_out_cnt = E[..., 0].sum(dim=1)                                      # [B,64] own attackers of sq
    opp_out_cnt = E[..., 1].sum(dim=1)                                      # [B,64] opp attackers of sq
    att_to = torch.gather(opp_out_cnt, 1, to)
    att_from = torch.gather(opp_out_cnt, 1, fr)
    def_from = torch.gather(own_out_cnt, 1, fr)
    # own defenders of `to` EXCLUDING the mover's own attack on it (the pair bit).
    pair_own = torch.gather(E[..., 0].reshape(B, 4096), 1, fr * 64 + to)
    def_to = torch.gather(own_out_cnt, 1, to) - pair_own
    cnts = torch.stack([att_to, def_to, att_from, def_from], dim=-1) * 0.25   # [B,M,4]
    return torch.cat([mover, captured, promo.unsqueeze(-1), cnts], dim=-1)

  def _edge_rows(self, edge, sel):
    """edge [B,64,64,d_e] (EGT state after the last site), sel [B,T] pair indices (from*64+to) -> rms rows [B,T,d_e] fp32."""
    B = edge.shape[0]
    e_tok = torch.gather(edge.reshape(B, 4096, self.edge_dim), 1, sel.unsqueeze(-1).expand(-1, -1, self.edge_dim)).float()
    # contract guard: EGT already ends init/every site with an RMS norm (idempotent today), keeps w_edge's scale fixed
    # if the edge stream's output normalisation ever changes
    return e_tok * torch.rsqrt(e_tok.pow(2).mean(-1, keepdim=True) + 1e-6)

  def _edge_tokens(self, edge, sel, dt, rows=None):
    """edge [B,64,64,d_e], sel [B,T] -> [B,T,dm]. rows: the precomputed _edge_rows (same values)."""
    e_tok = self._edge_rows(edge, sel) if rows is None else rows
    return (e_tok.to(dt) @ self.w_edge.to(dt))

  def _king_tokens(self, squares13, flow, dt):
    """[B, 1, dm]: flow[own king] @ kanc_own + flow[enemy king] @ kanc_enemy (MoveTokenKingState)."""
    kings = torch.stack([squares13[:, :, 6], squares13[:, :, 12]], dim=1).to(flow.dtype)    # [B, 2, 64] one-hot
    xk = torch.matmul(kings, flow)                                                          # [B, 2, S]
    return (xk[:, 0:1].to(dt) @ self.kanc_own.to(dt)) + (xk[:, 1:2].to(dt) @ self.kanc_enemy.to(dt))

  def _king_offset_logits(self, squares13, fr, to, dt):
    """[B, M] MoveTokenKingOffsetBias: kanc_offset[mover piece type, (to rank - king rank + 7) * 15 + to file - king
    file + 7] with the enemy king's square from its one-hot plane (argmax; a kingless record reads square 0)."""
    B, M = fr.shape
    k = squares13[:, :, 12].argmax(dim=1).unsqueeze(1)                                      # [B, 1]
    kr = torch.div(k, 8, rounding_mode='floor')
    tr = torch.div(to, 8, rounding_mode='floor')
    off = (tr - kr + 7) * 15 + ((to - 8 * tr) - (k - 8 * kr) + 7)                           # [B, M] in 0..224
    mover = torch.gather(squares13[:, :, 1:7], 1, fr.unsqueeze(-1).expand(-1, -1, 6)).argmax(dim=-1)   # [B, M] 0..5
    idx = (mover * 225 + off).reshape(-1)
    return torch.index_select(self.kanc_offset.reshape(-1), 0, idx).reshape(B, M).to(dt)

  def _early_tokens(self, early_n, fr, to, dt):
    """early_n: list of [B,64,S] (rms-normalised early trunk states), fr / to [B,T] -> [B,T,dm]: per state, project the
    64 squares with its own from / to maps, then gather; the contributions of the states are summed."""
    out = None
    for _i, _en in enumerate(early_n):
      _sfx = '' if _i == 0 else f'_{_i}'
      _wf, _wt = getattr(self, 'early_from' + _sfx), getattr(self, 'early_to' + _sfx)
      S2 = _wf.weight.shape[0]
      pf = _wf(_en).to(dt)
      pt = _wt(_en).to(dt)
      _o = torch.gather(pf, 1, fr.unsqueeze(-1).expand(-1, -1, S2)) + torch.gather(pt, 1, to.unsqueeze(-1).expand(-1, -1, S2))
      out = _o if out is None else out + _o
    return out

  def forward(self, squares13, flow, mix_states=None, edge=None, early=None, want_tokens=False, pre=None, stream_add=None):
    """flow [B,64,S] (post trunk norm). Returns (policy_add [B,1858], pooled [B,pool_dim],
    stats dict, sel [B,M], valid [B,M], write_back [B,64,S] or None, ev [B] or None).
    mix_states: list of [B,64,S] intermediate trunk states (trunk_mix of them) or None.
    want_tokens (Lookahead, lookahead.py): also return the final token states xo [B,M,dm] as a 9th element.
    pre / stream_add (MoveStream, move_stream.py): the candidate set built by the move stream in the trunk (dict sel /
    valid / cand / E / R) is REUSED instead of recomputed, and stream_add [B,M,dm] (the stream's zero-init handover of
    the same tokens) is added to the token input."""
    B, S = flow.shape[0], flow.shape[2]
    if self.trunk_mix > 0:
      assert mix_states is not None and len(mix_states) == self.trunk_mix, \
          f'MoveTokenTrunkMix: expected {self.trunk_mix} trunk states, got {None if mix_states is None else len(mix_states)}'
      for st, g in zip(mix_states, self.mix_gain):
        st = st.to(flow.dtype)
        _r = torch.rsqrt(st.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(flow.dtype)
        flow = flow + (st * _r) * g.to(flow.dtype)
    early_n = None
    if self.early_read:
      assert early is not None, 'MoveTokenEarlyReadLayer: the decoder needs the early trunk state'
      _early = list(early) if isinstance(early, (list, tuple)) else [early]
      assert len(_early) == self.early_count, f'MoveTokenEarlyReadLayer: expected {self.early_count} early states, got {len(_early)}'
      early_n = []
      _dt = flow.dtype
      for _i, _e in enumerate(_early):
        _en = _e.to(_dt)
        _en = _en * torch.rsqrt(_en.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(_dt)
        early_n.append(_en)
        flow = flow + _en * getattr(self, 'early_gain' + ('' if _i == 0 else f'_{_i}')).to(_dt)
    if pre is None:
      cand, E = self.candidates(squares13)
      score = cand.float() + (self.tie_rank.float() * (0.5 / 4096.0)).unsqueeze(0)
      sel = torch.topk(score, self.M, dim=1).indices                          # [B,M]
      valid = torch.gather(cand, 1, sel) > 0.5                                 # [B,M]
    else:
      cand, E, sel, valid = pre['cand'], pre['E'], pre['sel'], pre['valid']   # the move stream's set (same function)
      assert sel.shape[1] == self.M, f'MoveStream token count {sel.shape[1]} != decoder M {self.M}'
    _fused = self.export_fused and not self.training and self._fusable()
    P = None
    if _fused:
      ft = torch.gather(self.pair_ft.unsqueeze(0).expand(B, -1, -1), 1, sel.unsqueeze(-1).expand(-1, -1, 2))
      fr, to = ft[..., 0], ft[..., 1]                                          # [B,M] each
      P = self._w_in_squares(flow)                                             # [B,128,dm]
    else:
      fr = torch.gather(self.pair_from.unsqueeze(0).expand(B, -1), 1, sel)   # [B,M]
      to = torch.gather(self.pair_to.unsqueeze(0).expand(B, -1), 1, sel)
      f_from = torch.gather(flow, 1, fr.unsqueeze(-1).expand(-1, -1, S))
      f_to = torch.gather(flow, 1, to.unsqueeze(-1).expand(-1, -1, S))
    e_pair = torch.gather(E.reshape(B, 4096, 4), 1, sel.unsqueeze(-1).expand(-1, -1, 4)).to(flow.dtype)
    rest = [e_pair]
    if self.rich_features:
      rest.append(self.rich(squares13, E, fr, to).to(flow.dtype))
    rest = torch.cat(rest, dim=-1) if len(rest) > 1 else rest[0]
    if _fused:
      x = self._w_in_fused(P, fr, to, rest, S)                               # [B,M,dm]
    else:
      x = self.w_in(torch.cat([f_from, f_to, rest], dim=-1))                 # [B,M,dm]
    e_rows = None
    if self.w_edge is not None:
      assert edge is not None, 'MoveTokenEdgeInput: the decoder needs the EGT edge state'
      e_rows = self._edge_rows(edge, sel)
      x = x + self._edge_tokens(edge, sel, x.dtype, rows=e_rows)
    if early_n is not None:
      x = x + self._early_tokens(early_n, fr, to, x.dtype)
    if self.w_gc is not None:
      _codes = (squares13[:, :, 0:13] * torch.arange(13, device=squares13.device, dtype=squares13.dtype)).sum(-1).round().to(torch.long)
      _gi = self.gc(_codes, fr, to)                                            # [B,M] 0..3
      x = x + F.embedding(_gi, self.w_gc).to(x.dtype) * (_gi > 0).unsqueeze(-1).to(x.dtype)
    king_tok = None
    if self.king_state:
      king_tok = self._king_tokens(squares13, flow, x.dtype)                     # [B, 1, dm], broadcast over tokens
      x = x + king_tok
    if stream_add is not None:
      x = x + stream_add.to(x.dtype)                                           # MoveStream handover (zero-init)
    mrel_R = None
    if self.mrel is not None:
      if pre is not None and pre.get('R') is not None:
        mrel_R = pre['R'].to(x.dtype)                                          # the stream's masks of the same tokens
      else:
        mrel_R = self.mrel.masks(squares13, fr, to, valid).to(x.dtype)          # [B,M,6,64] in {0,1}, no gradient
      if self.mrel.counts:
        x = x + self.mrel.count_embed(mrel_R, x.dtype)
    # Relations in the TOKEN-STREAM dtype (bf16 under autocast, not the fp32 residual dtype of
    # `flow`): one tensor shared by every block's bias matmul, no per-block autocast copies.
    rel = self.relations(fr, to, x.dtype) if self.rel_bias else None        # [B,M,M,NREL], computed once
    key_bias = ((~valid).to(flow.dtype) * -1e4).reshape(B, 1, 1, self.M)
    x_opp = opp_bias = None
    valid_o = None
    if self.M_opp > 0:
      cand_o = self.candidates_opp(squares13, E)
      score_o = cand_o.float() + (self.tie_rank.float() * (0.5 / 4096.0)).unsqueeze(0)
      sel_o = torch.topk(score_o, self.M_opp, dim=1).indices                 # [B,Mo]
      valid_o = torch.gather(cand_o, 1, sel_o) > 0.5
      fto = torch.gather(self.pair_ft.unsqueeze(0).expand(B, -1, -1), 1, sel_o.unsqueeze(-1).expand(-1, -1, 2))
      e_pair_o = torch.gather(E.reshape(B, 4096, 4), 1, sel_o.unsqueeze(-1).expand(-1, -1, 4)).to(flow.dtype)
      if _fused:
        # Reuses the SAME square projection as the own-move branch (P): the opponent
        # tokens gather against the same 64 squares, so this branch costs one gather
        # and no extra GEMM. (rich_features is asserted off whenever M_opp > 0, so
        # w_in's rest-block here is exactly the 4 e_pair columns.)
        x_opp = self._w_in_fused(P, fto[..., 0], fto[..., 1], e_pair_o, S)
      else:
        f_both_o = torch.gather(flow, 1, torch.cat([fto[..., 0], fto[..., 1]], dim=1).unsqueeze(-1).expand(-1, -1, S))
        x_opp = self.w_in(torch.cat([f_both_o[:, :self.M_opp], f_both_o[:, self.M_opp:], e_pair_o], dim=-1))
      if self.w_edge is not None:
        x_opp = x_opp + self._edge_tokens(edge, sel_o, x_opp.dtype)
      if early_n is not None:
        x_opp = x_opp + self._early_tokens(early_n, fto[..., 0], fto[..., 1], x_opp.dtype)
      if king_tok is not None:
        x_opp = x_opp + king_tok.to(x_opp.dtype)
      x_opp = x_opp + self.opp_side.to(flow.dtype)
      opp_bias = ((~valid_o).to(flow.dtype) * -1e4).reshape(B, 1, 1, self.M_opp)
    pm = None
    if self.post_move:
      ar64 = torch.arange(64, device=flow.device)
      oh_to = (ar64.reshape(1, 1, 64) == to.unsqueeze(-1)).to(flow.dtype)      # [B,M,64]
      oh_from = (ar64.reshape(1, 1, 64) == fr.unsqueeze(-1)).to(flow.dtype)
      own_pc = squares13[:, :, 1:7]
      mover = torch.gather(own_pc, 1, fr.unsqueeze(-1).expand(-1, -1, 6)).argmax(dim=-1) + 1   # [B,M] in 1..6
      pm = (oh_to, oh_from, mover)
    if _fused:
      eps = self.blocks[0].ln_s.eps
      n = flow * torch.rsqrt(flow.pow(2).mean(-1, keepdim=True) + eps)         # shared, scale-free RMS
      Ws = [blk.xkv.weight * blk.ln_s.scale.unsqueeze(0) for blk in self.blocks]
      _pm_idx = {}
      for blk_i, blk in enumerate(self.blocks):
        if blk.post_move:
          _pm_idx[blk_i] = len(Ws); Ws.append(blk.pm_kv.weight * blk.ln_s.scale.unsqueeze(0))
      if self.value_query:
        Ws.append(self.vq_block.kv2.weight * self.vq_block.ln_s.scale.unsqueeze(0))
      kv_all = torch.nn.functional.linear(n, torch.cat(Ws, dim=0).to(n.dtype))  # [B,64,sum]
      kvs = list(kv_all.split([w.shape[0] for w in Ws], dim=-1))
      x_last_in = None
      for i, blk in enumerate(self.blocks):
        if i == len(self.blocks) - 1:
          x_last_in = x
        x = blk(x, None, key_bias, kv=kvs[i], pm=pm, pm_kv=(kvs[_pm_idx[i]] if blk.post_move else None),
                x_opp=x_opp, opp_bias=opp_bias, rel=rel, mrel_R=mrel_R)
      vq_kv2 = kvs[-1] if self.value_query else None
    else:
      flow_cur = flow
      any_valid_early = valid.any(dim=1)                                      # [B]
      x_last_in = None
      for i, blk in enumerate(self.blocks):
        if i == len(self.blocks) - 1:
          x_last_in = x
        x = blk(x, blk.ln_s(flow_cur), key_bias, pm=pm, x_opp=x_opp, opp_bias=opp_bias, rel=rel, mrel_R=mrel_R)   # each block re-norms the squares under ITS norm (review B1)
        if self.square_update:
          flow_cur = flow_cur + self.sq_upd[i](flow_cur, x, key_bias, any_valid_early)
      vq_kv2 = None
    xo = self.out_ln(x)
    if self.reply_sup and self.training and x_opp is not None:
      # Recompute head 0 of the last block's own->opponent attention from the block's OWN q/k/v projections (no new
      # parameters besides rq_head), so the supervision lands on the weights the served graph uses.
      blk = self.blocks[-1]
      dm = x_opp.shape[-1]; dk = blk.dk
      hq = blk.ln1(x_last_in)
      q = torch.nn.functional.linear(hq, blk.qkv.weight[:dm], None if blk.qkv.bias is None else blk.qkv.bias[:dm])
      kv_o = torch.nn.functional.linear(blk.ln1(x_opp), blk.qkv.weight[dm:], None if blk.qkv.bias is None else blk.qkv.bias[dm:])
      ko, vo = kv_o.chunk(2, dim=-1)
      kv_own = torch.nn.functional.linear(hq, blk.qkv.weight[dm:], None if blk.qkv.bias is None else blk.qkv.bias[dm:])
      kw, vw = kv_own.chunk(2, dim=-1)
      # head 0 = columns [:dk] (the block reshapes (B,T,h,dk)); JOINT key row = own keys then opponent keys, exactly the
      # row the served attention softmaxes over, so the CE can only be satisfied by attending the reply among ALL keys.
      q0 = q[..., :dk].float()
      k0 = torch.cat([kw[..., :dk], ko[..., :dk]], dim=1).float()            # [B,M+Mo,dk]
      v0 = torch.cat([vw[..., :dk], vo[..., :dk]], dim=1)
      kb = torch.cat([key_bias.reshape(B, 1, self.M), opp_bias.reshape(B, 1, self.M_opp)], dim=-1).float()
      rl = torch.matmul(q0, k0.transpose(1, 2)) * (dk ** -0.5) + kb          # [B,M,M+Mo]
      rp = torch.softmax(rl, dim=-1)
      rq_pred = self.rq_head(torch.matmul(rp.to(v0.dtype), v0)).squeeze(-1)  # [B,M]
      self._last_reply = (rl, rq_pred, sel_o, valid_o)
    if self.value_order and self.training:
      # Stash the per-token order scalar for the loss (consumed in ceres_net). Not traced at export.
      self._last_vord = self.vord(xo).squeeze(-1)                           # [B,M]
    # Policy: 4 slot logits per token -> [B,4096,4] buffer at floor -> flat index_select.
    if self.minimax:
      # [B,M] each. Kept OUTSIDE the 4-slot promotion structure: a promotion's value
      # belongs to the move, but the value estimate is a property of the from-to token.
      v_tok = self.mm_v(xo).squeeze(-1)
      r_tok = self.mm_r(xo).squeeze(-1)
      if self.training:
        self._last_minimax = (v_tok, r_tok)
    _pol_bias = self.mt_pol_bias
    if self.optimistic and not self.training and self.optimistic_blend > 0:
      # served blend: one readout with the blended weight (and bias) -- the graph of the plain net
      tok = F.linear(xo, torch.lerp(self.pol.weight, self.pol_opt.weight, self.optimistic_blend))
      _pol_bias = torch.lerp(self.mt_pol_bias.to(self.mt_pol_opt_bias.dtype), self.mt_pol_opt_bias, self.optimistic_blend)
    else:
      tok = self.pol(xo)                                                     # [B,M,4]
    _tok_base = tok
    if self.w_ep is not None:
      tok = tok + (e_rows.to(tok.dtype) @ self.w_ep.to(tok.dtype))            # [B,M,1] onto the 4 slots
    if self.king_offset_bias:
      tok = tok + self._king_offset_logits(squares13, fr, to, tok.dtype).unsqueeze(-1)   # onto the 4 slots
    if self.minimax:
      # alpha zero-init => identity at the switch; the readout earns its weight.
      tok = tok + (self.mm_alpha_v * v_tok + self.mm_alpha_r * r_tok).unsqueeze(-1)
    if self.optimistic and not self.training:
      self._last_pol_opt = None
    if self.optimistic and self.training:
      # the optimistic logits share the vanilla readout's extra terms (edge / king-offset / minimax), detached: the
      # main policy loss owns them. Stashed for the loss (consumed in ceres_net). Not traced at export.
      _otok = self.pol_opt(xo.detach() if self.optimistic_detach else xo) + (tok - _tok_base).detach()
      _otok = torch.where(valid.unsqueeze(-1), _otok, torch.full_like(_otok, MT_FLOOR))
      _obuf = torch.full((B, 4096, 4), MT_FLOOR, device=tok.device, dtype=tok.dtype)
      _obuf = _obuf.scatter(1, sel.unsqueeze(-1).expand(-1, -1, 4), _otok)
      self._last_pol_opt = _obuf.reshape(B, 16384).index_select(1, self.mv_pair_slot) + self.mt_pol_opt_bias.to(tok.dtype)
    tok = torch.where(valid.unsqueeze(-1), tok, torch.full_like(tok, MT_FLOOR))
    buf = torch.full((B, 4096, 4), MT_FLOOR, device=tok.device, dtype=tok.dtype)
    buf = buf.scatter(1, sel.unsqueeze(-1).expand(-1, -1, 4), tok)
    pol = buf.reshape(B, 16384).index_select(1, self.mv_pair_slot) + _pol_bias.to(tok.dtype)
    if self.soft_policy and not self.training:
      self._last_spol = None   # never leave a stale training stash for an eval-mode loss (e.g. after a gradnorm pass)
    if self.soft_policy and self.training:
      # Same token -> [B,1858] layout as `pol`; stashed for the loss (consumed in ceres_net). Not traced at export.
      stok = torch.where(valid.unsqueeze(-1), self.spol(xo), torch.full_like(tok, MT_FLOOR))
      sbuf = torch.full((B, 4096, 4), MT_FLOOR, device=tok.device, dtype=tok.dtype)
      sbuf = sbuf.scatter(1, sel.unsqueeze(-1).expand(-1, -1, 4), stok)
      self._last_spol = sbuf.reshape(B, 16384).index_select(1, self.mv_pair_slot) + self.mt_spol_bias.to(tok.dtype)
    act = None
    if self.action_head:
      act_tok = self.act(xo)                                                 # [B,M,3] WDL logits (child frame)
      if self.training:
        self._last_act = act_tok                                             # consumed by move_token_action_loss
      # Absent tokens emit neutral logits (uniform WDL, never NaN); the four promotion variants of a pair share the
      # token's WDL (the value is a property of the from-to move; non-queen promotions are rare).
      act_tok = torch.where(valid.unsqueeze(-1), act_tok, torch.zeros_like(act_tok))
      abuf = torch.zeros((B, 4096, 3), device=act_tok.device, dtype=act_tok.dtype)
      abuf = abuf.scatter(1, sel.unsqueeze(-1).expand(-1, -1, 3), act_tok)
      act = abuf.index_select(1, self.mv_pair_flat)                          # [B,1858,3]
    # Pools over VALID tokens (mean + max).
    w = valid.to(xo.dtype).unsqueeze(-1)
    n_valid = w.sum(dim=1)                                                   # [B,1]
    mean_pool = (xo * w).sum(dim=1) / n_valid.clamp_min(1.0)
    # Max-pool guarded for the no-candidate case (mate/stalemate): without the
    # guard it would be ~-1e4 in every channel and feed the value head (review B2).
    max_pool = torch.where(n_valid > 0, (xo + (w - 1.0) * 1e4).amax(dim=1), torch.zeros_like(mean_pool))
    n_cand = cand.float().sum(dim=1)
    stats = {'mt_count_mean': n_cand.mean(), 'mt_count_max': n_cand.amax(),
             'mt_trunc_rate': (n_cand > self.M).float().mean()}
    if self.training:
      _am_s = [getattr(b, '_amax_self', None) for b in self.blocks]
      _am_c = [getattr(b, '_amax_cross', None) for b in self.blocks]
      if all(a is not None for a in _am_s):
        stats['mt_qk_max_self'] = torch.stack(_am_s).amax()
      if all(a is not None for a in _am_c):
        stats['mt_qk_max_cross'] = torch.stack(_am_c).amax()
    if self.M_opp > 0:
      n_cand_o = cand_o.float().sum(dim=1)
      stats['mt_opp_count_mean'] = n_cand_o.mean()
      stats['mt_opp_count_max'] = n_cand_o.amax()
      stats['mt_opp_trunc_rate'] = (n_cand_o > self.M_opp).float().mean()
    if self.value_pool == 'meanmax':
      pooled = torch.cat([mean_pool, max_pool], dim=-1)
    else:
      # Policy-weighted pool: token score = logsumexp over the 4 slot logits (fp32),
      # invalid tokens masked; softmax over the M tokens; zero on empty boards.
      score = torch.logsumexp(tok.float(), dim=-1)                           # [B,M]
      score = torch.where(valid, score, torch.full_like(score, -1e4))
      w_pol = torch.softmax(score, dim=1)
      if self.value_pool_detach:
        w_pol = w_pol.detach()
      w_pol = w_pol * (n_valid > 0).to(w_pol.dtype)
      pol_pool = (xo * w_pol.unsqueeze(-1).to(xo.dtype)).sum(dim=1)
      with torch.no_grad():
        _wp = w_pol.float().clamp_min(1e-9)
        stats['mt_polpool_entropy'] = (-(_wp * _wp.log()).sum(dim=1) * (n_valid.squeeze(1) > 0).float()).mean()
      if self.value_pool == 'policy':
        pooled = torch.cat([mean_pool, pol_pool], dim=-1)
      else:
        pooled = torch.cat([mean_pool, max_pool, pol_pool], dim=-1)
    if self.value_query:
      # Learned value query over tokens + squares; zero on empty boards (no valid token to attend to).
      vq_out = self.vq_block(xo, key_bias, s_flow_n=(None if vq_kv2 is not None else self.vq_block.ln_s(flow)), kv2=vq_kv2)
      vq_out = vq_out * (n_valid > 0).to(vq_out.dtype)
      pooled = torch.cat([pooled, vq_out], dim=-1)
    if self.opp_pool:
      xo_o = self.opp_ln(x_opp)
      w_o = valid_o.to(xo_o.dtype).unsqueeze(-1)
      n_valid_o = w_o.sum(dim=1)
      mean_o = (xo_o * w_o).sum(dim=1) / n_valid_o.clamp_min(1.0)
      max_o = torch.where(n_valid_o > 0, (xo_o + (w_o - 1.0) * 1e4).amax(dim=1), torch.zeros_like(mean_o))
      pooled = torch.cat([pooled, mean_o, max_o], dim=-1)
    wb = None
    if self.write_back:
      wb = self.wb(flow, xo, key_bias, n_valid.squeeze(1) > 0)               # [B,64,S], zero-init proj
    elif self.square_update:
      wb = flow_cur - flow                                                   # total per-block delta (zero at init)
    ev = None
    if self.expected_value:
      # Expected value under the (detached) policy over the tokens: one-ply lookahead readout.
      u = (self.vord(xo) if self.value_order else self.ev_head(xo)).squeeze(-1).float()   # [B,M]
      sc = torch.logsumexp(tok.float(), dim=-1)
      sc = torch.where(valid, sc, torch.full_like(sc, -1e4))
      w_ev = torch.softmax(sc, dim=1).detach() * (n_valid > 0).to(sc.dtype)
      ev = (w_ev * u).sum(dim=1)                                             # [B] fp32
      if self.training:
        stats['mt_ev_mean'] = ev.detach().mean()
        stats['mt_ev_absmean'] = ev.detach().abs().mean()
    if want_tokens:
      return pol, pooled, stats, sel, valid, wb, ev, act, xo
    return pol, pooled, stats, sel, valid, wb, ev, act


def _children_to_tokens(sel, valid, mv_pair_flat, child_idx, child_n, *child_vals):
  """Per-token view of the child table: for each move token, the values of the
  MOST-VISITED child on that token's from-to pair.

  Returns (tok_n, tok_val0, tok_val1, ...) all [B, M]. tok_n == 0 marks a token with no
  usable child, and every returned value is meaningless there.

  Why a gather and not a scatter. A from-to pair can carry several moves (promotions), so
  several children write to the same pair. The obvious `scatter_` with the slots reversed
  relies on "last write wins", which holds on CPU but is DOCUMENTED AS ARBITRARY for
  duplicate indices on CUDA -- and training runs on CUDA. Worse, separate scatters for q,
  n and reply_q race independently, so a token could receive the queen promotion's value
  with the knight promotion's visit weight. Found in review 2026-09-17; the earlier
  minimax/q-regression measurements were taken with that defect.

  `argmax` documents first-occurrence on ties, and the writer emits slots n_raw-descending
  (prior-descending on ties), so the winner is exactly the tiebreak the format intends.
  Costs a [B, M, S] boolean -- ~6 M elements at B=512, M=96, S=128.
  """
  live = child_idx >= 0
  SCRATCH = 4096
  pair_of = torch.where(live, mv_pair_flat[child_idx.clamp_min(0)],
                        torch.full_like(child_idx, SCRATCH))                  # [B,S]
  match = sel.unsqueeze(2) == pair_of.unsqueeze(1)                            # [B,M,S]
  key = child_n.float().unsqueeze(1) * match                                  # 0 where no match
  best = key.argmax(dim=2)                                                    # [B,M]
  tok_n = key.gather(2, best.unsqueeze(2)).squeeze(2) * valid.to(key.dtype)
  out = [tok_n]
  for v in child_vals:
    out.append(torch.gather(v.float(), 1, best))
  return tuple(out)


def move_token_minimax_loss(v_tok, r_tok, sel, valid, mv_pair_flat, child,
                            huber_delta: float = 0.2):
  """Supervise the decoder's per-move VALUE and value-AFTER-REPLY heads.

  These two scalars feed the policy logit (see MoveTokenMinimax), so this is not an
  auxiliary readout -- it is the training signal for a term the ranking actually uses.

  reply_q carries its own validity: a visited child need not have a recorded reply, and
  the loader marks those -2 (outside q's range). Training the reply head toward a zeroed
  sentinel would teach it that unrecorded replies are dead draws.
  """
  ci, cq, cn, crq = child
  w, t_v, t_r = _children_to_tokens(sel, valid, mv_pair_flat, ci, cn, cq, crq)
  w_r = w * (t_r > -1.5).to(torch.float32)          # reply recorded

  def huber(pred, tgt, wt):
    e = pred.float() - tgt
    a = e.abs()
    h = torch.where(a <= huber_delta, 0.5 * e * e, huber_delta * (a - 0.5 * huber_delta))
    ws = wt.sum(dim=1)
    rows = ws > 0
    per = (wt * h).sum(dim=1) / ws.clamp_min(1e-6)
    return (per[rows].mean() if rows.any() else pred.sum() * 0.0), rows.float().mean(),            ((wt * a).sum(dim=1) / ws.clamp_min(1e-6))[rows].mean() if rows.any() else torch.zeros((), device=pred.device)

  l_v, rows_v, mae_v = huber(v_tok, t_v, w)
  l_r, rows_r, mae_r = huber(r_tok, t_r, w_r)
  with torch.no_grad():
    diag = {'mt_mm_mae_v': mae_v, 'mt_mm_mae_r': mae_r,
            'mt_mm_rows_v': rows_v, 'mt_mm_rows_r': rows_r,
            'mt_mm_targets_per_row': (w > 0).float().sum(dim=1).mean()}
  return l_v + l_r, diag


def mirror_pair(pair):
  """from*64+to pair seen from the other side: LC0 move indices are always in the side-to-move frame, so a reply recorded
  in the child position sits on the root board mirrored rank-wise (square ^ 56)."""
  fr, to = pair // 64, pair % 64
  return (fr ^ 56) * 64 + (to ^ 56)


def reply_targets(sel, valid, sel_o, valid_o, mv_pair_flat, child):
  """Per own token: the JOINT key index (M + j) of the opponent token that is the search's recorded reply (-1 if the reply
  is not among the Mo opponent tokens), the reply's q (root frame; -2 = not recorded) and the child's visits.
  child = (idx, n, reply_idx, rq). `live` needs only a reply move; the q term masks rq separately."""
  ci, cn, crep, crq = child
  w, rep_f, rq = _children_to_tokens(sel, valid, mv_pair_flat, ci, cn, crep.float(), crq)   # [B,M]
  rep = rep_f.round().long()
  live = (w > 0) & (rep >= 0)
  rep_pair = mirror_pair(mv_pair_flat[rep.clamp_min(0)])                                    # root-frame from-to of the reply
  match = (sel_o.unsqueeze(1) == rep_pair.unsqueeze(2)) & valid_o.unsqueeze(1)             # [B,M,Mo]
  has = match.any(dim=2) & live
  tgt = torch.where(has, sel.shape[1] + match.float().argmax(dim=2), torch.full_like(rep, -1))   # joint index M + j
  return tgt, rq, w, live, has


def move_token_reply_loss(reply_logits, rq_pred, sel, valid, sel_o, valid_o, mv_pair_flat, child,
                          visit_pow: float = 0.5, huber_delta: float = 0.2):
  """(1) CE of the own->opponent attention scores (one head, last block) toward the recorded reply token, (2) Huber of the
  reply-attended readout toward the reply's q (root frame). Visit-weighted (n^visit_pow), row-normalised; tokens whose reply
  is not among the Mo opponent tokens are excluded (coverage is logged). Returns (ce, rq_loss, diag)."""
  tgt, rq, w, live, has = reply_targets(sel, valid, sel_o, valid_o, mv_pair_flat, child)
  wt = (w.pow(visit_pow) if visit_pow != 1.0 else w) * has
  ws = wt.sum(dim=1); rows = ws > 0
  logp = torch.log_softmax(reply_logits.float(), dim=-1)                                     # [B,M,M+Mo], joint row
  nll = -torch.gather(logp, 2, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
  ce = ((wt * nll).sum(dim=1) / ws.clamp_min(1e-6))[rows].mean() if rows.any() else reply_logits.sum() * 0.0
  wq = wt * (rq > -1.5)                                                                       # reply q recorded
  wqs = wq.sum(dim=1); rows_q = wqs > 0
  e = rq_pred.float() - rq
  a = e.abs()
  hub = torch.where(a <= huber_delta, 0.5 * e * e, huber_delta * (a - 0.5 * huber_delta))
  rq_loss = ((wq * hub).sum(dim=1) / wqs.clamp_min(1e-6))[rows_q].mean() if rows_q.any() else rq_pred.sum() * 0.0
  with torch.no_grad():
    zero = torch.zeros((), device=reply_logits.device)
    top1 = (reply_logits.argmax(dim=-1) == tgt) & has
    mass = torch.gather(logp.exp(), 2, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    diag = {'mt_rep_ce': ce.detach(), 'mt_rep_rq_loss': rq_loss.detach(),
            'mt_rep_top1': (top1.float().sum() / has.float().sum().clamp_min(1.0)),
            'mt_rep_joint_mass': ((mass * has).sum() / has.float().sum().clamp_min(1.0)),
            'mt_rep_coverage': (has.float().sum() / live.float().sum().clamp_min(1.0)),
            'mt_rep_targets_per_row': has.float().sum(dim=1).mean(),
            'mt_rep_rq_mae': ((wq * a).sum(dim=1) / wqs.clamp_min(1e-6))[rows_q].mean() if rows_q.any() else zero}
  return ce, rq_loss, diag


def move_token_action_loss(act_tok, sel, valid, mv_pair_flat, child, visit_pow: float = 0.5):
  """Supervise the per-token WDL action head with the v8 child table.

  child = (idx, q, d, n_raw), all [B,S], q/d in the ROOT frame (slot-0 q == best_q). The target is expressed in the
  CHILD frame, i.e. from the side to move after the move, because that is what Ceres stores and negates:
      W = (1 - q - d) / 2,   L = (1 + q - d) / 2,   D = d.
  Per token the most-visited child on its from-to pair supplies the target (_children_to_tokens). Loss = visit-weighted
  (n_raw ** visit_pow, row-normalised) cross-entropy MINUS the target entropy (house convention: the logged number is
  a KL, so a d-distribution shift between corpora does not read as a regression). Rows without a visited child
  contribute 0. Returns (loss, diagnostics)."""
  ci, cq, cd, cn = child
  w, q, d = _children_to_tokens(sel, valid, mv_pair_flat, ci, cn, cq, cd)           # [B,M]
  d = d.clamp(0.0, 1.0)
  W = ((1.0 - q - d) * 0.5).clamp(0.0, 1.0)
  L = ((1.0 + q - d) * 0.5).clamp(0.0, 1.0)
  D = (1.0 - W - L).clamp(0.0, 1.0)
  tgt = torch.stack([W, D, L], dim=-1)
  tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp_min(1e-6)
  logp = torch.log_softmax(act_tok.float(), dim=-1)
  kl = -(tgt * logp).sum(-1) + (tgt * tgt.clamp_min(1e-12).log()).sum(-1)          # [B,M] CE - H(target)
  wt = w.pow(visit_pow) if visit_pow != 1.0 else w
  ws = wt.sum(dim=1)
  rows = ws > 0
  per = (wt * kl).sum(dim=1) / ws.clamp_min(1e-6)
  loss = per[rows].mean() if rows.any() else act_tok.sum() * 0.0
  with torch.no_grad():
    v_pred = logp[..., 0].exp() - logp[..., 2].exp()                                 # W - L (child frame)
    v_tgt = tgt[..., 0] - tgt[..., 2]
    mae = ((wt * (v_pred - v_tgt).abs()).sum(dim=1) / ws.clamp_min(1e-6))[rows]
    zero = torch.zeros((), device=act_tok.device)
    diag = {'mt_act_kl': loss.detach(), 'mt_act_v_mae': mae.mean() if rows.any() else zero,
            'mt_act_targets_per_row': (w > 0).float().sum(dim=1).mean(), 'mt_act_rows': rows.float().mean()}
  return loss, diag


def move_token_q_regression_loss(u, sel, valid, mv_pair_flat, child, huber_delta: float = 0.2):
  """Regress the per-token scalar `u` onto the search's value for that move.

  Same head as the ranking loss, different question. ListMLE only ever learns ORDER and is
  invariant to any monotone transform of the target, so the token representation need only
  encode "which is bigger". Regression forces it to carry HOW MUCH better a move is -- and
  the policy logits read from that same representation.

  Weighted by visits. q from a 400-visit child is a real estimate; from a 3-visit child it
  is nearly noise, and weighting by n_raw is the natural way to say so in a regression
  (the ranking loss has to exclude such children instead). Weights are normalised per row
  so a position with a big visit budget does not dominate the batch.

  Huber rather than MSE: q is bounded in [-1, 1] but tablebase and mate scores sit exactly
  at the ends, and squared error on those swamps the ordinary positions.
  """
  ci, cq, cn = child
  w, tgt = _children_to_tokens(sel, valid, mv_pair_flat, ci, cn, cq)                   # [B,M]
  wsum = w.sum(dim=1, keepdim=True)
  rows = (wsum.squeeze(1) > 0)
  err = u.float() - tgt
  a = err.abs()
  hub = torch.where(a <= huber_delta, 0.5 * err * err, huber_delta * (a - 0.5 * huber_delta))
  per_row = (w * hub).sum(dim=1) / wsum.squeeze(1).clamp_min(1e-6)
  loss = per_row[rows].mean() if rows.any() else u.sum() * 0.0
  with torch.no_grad():
    n_t = (w > 0).float().sum(dim=1)
    mae = ((w * a).sum(dim=1) / wsum.squeeze(1).clamp_min(1e-6))[rows]
    diag = {'mt_qreg_mae': mae.mean() if rows.any() else torch.zeros((), device=u.device),
            'mt_qreg_targets_per_row': n_t.mean(),
            'mt_qreg_rows_with_target': rows.float().mean()}
  return loss, diag


def move_token_value_order_loss(u, sel, valid, policy_target, mv_pair_flat, topk: int,
                                min_mass: float = 0.0, child=None, min_visits: float = 0.0):
  """ListMLE (Plackett-Luce top-K) over the move TOKENS' order scalars `u` [B,M].

  TWO TARGETS, one tail. Which one is the whole experiment, so everything after the
  target is shared: same ranking loss, same masking structure, same diagnostics.

  `child is None` (today): rank toward the POLICY target's visit mass. Target mass per
    token = the target's mass on the token's from-to pair, promotion slots summed.
    Despite the head's name this is a VISIT order, not a value order.

  `child = (idx, q, n)` (v8 corpora): rank toward the search's actual per-move VALUE.
    Visits are the search's ESTIMATE of q, shaped by prior, cpuct and forced
    exploration — so this is an independent signal, not a relabelling.

  Two decisions the v8 path makes deliberately:
    * A from-to pair can carry up to 4 promotion moves. Policy mass SUMS over them;
      values cannot be summed. We take q of the MOST-VISITED move on the pair. Slots
      arrive n_raw-descending (the writer's contract), so scattering them in reverse
      leaves that move's value standing.
    * q is meaningful only where the search visited the move, so the mask becomes
      "visited" rather than "has target mass" — a DIFFERENT subset. The difference is
      exactly the moves the search looked at and rejected, which carry a real value and
      no policy mass.

  `min_mass`: a rank counts as a target only if its mass exceeds this (the TPG legal-move
  floor ~0.0005 must not produce ranked targets; see ceres_net.policy_rank_min_mass).
  Applies to the policy target only — a visited child is a legitimate target at any q.
  Returns (loss, diagnostics dict)."""
  B, M = u.shape[0], u.shape[1]
  if child is None:
    t = policy_target.float()
    pair_mass = torch.zeros(B, 4096, device=t.device, dtype=t.dtype).index_add_(1, mv_pair_flat, t)
    tok_t = torch.gather(pair_mass, 1, sel) * valid.to(t.dtype)                       # [B,M]
    tok_live = valid & (tok_t > 0)                    # participates in the ranking
    tok_rank = tok_t > float(min_mass)                # counts as a ranked target
    tok_key = tok_t
  else:
    ci, cq, cn = child                                                                # [B,S]
    tok_n, tok_key = _children_to_tokens(sel, valid, mv_pair_flat, ci, cn, cq)        # [B,M]
    tok_live = valid & (tok_n > 0)
    # min_visits: q from a child with 2-3 visits is nearly noise, and under a VALUE
    # ordering such a child can land in the supervised top-K above a well-searched move
    # -- something a visit ordering cannot do by construction. The floor is relative to
    # the best-searched child in the row, so it scales with the position's visit budget.
    if min_visits > 0:
      floor = min_visits * tok_n.max(dim=1, keepdim=True).values
      tok_rank = tok_live & (tok_n >= floor)
    else:
      tok_rank = tok_live
    tok_t = tok_key

  s_all = u.float().masked_fill(~tok_live, float('-inf'))
  # Dead tokens must sort LAST. For the policy target 0 already does that; for q, 0 is a
  # legitimate value (a drawn move), so the key has to be masked explicitly.
  order = torch.argsort(tok_key.float().masked_fill(~tok_live, float('-inf')),
                        dim=1, descending=True)
  s = torch.gather(s_all, 1, order)
  suf = torch.flip(torch.logcumsumexp(torch.flip(s, dims=[1]), dim=1), dims=[1])
  K = min(int(topk), s.shape[1])
  s_k, suf_k = s[:, :K], suf[:, :K]
  ok = torch.gather(tok_rank, 1, order)[:, :K] & torch.isfinite(s_k)
  terms = torch.where(ok, suf_k - s_k, torch.zeros_like(s_k))
  loss = terms.sum(dim=1).mean()
  with torch.no_grad():
    pred_top1 = s_all.argmax(dim=1)
    has = ok[:, 0]
    top1 = ((pred_top1 == order[:, 0]) & has).float().sum() / has.float().sum().clamp_min(1.0)
    diag = {'mt_vord_top1': top1, 'mt_vord_rows_with_target': has.float().mean(),
            'mt_vord_targets_per_row': tok_rank.float().sum(dim=1).mean()}
  return loss, diag
