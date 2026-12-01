"""One-move lookahead inside the graph (2026-11-28; NetDef Lookahead / LookaheadK / LookaheadLayers / LookaheadDim /
LookaheadToValue).

After the trunk and the move-token decoder, the net takes the decoder's top-K moves, builds each move's afterstate
from the trunk's final square states (no input planes are recomputed), runs a light shared-weight trunk over the K
afterstates and feeds what it finds back into the policy and value heads. Pure network architecture: a fixed K, a fixed
depth, one TopK; no search.

  CANDIDATES  the decoder's top-K moves by its own final 1858 logits (token slot logit + per-move bias), restricted to
              the moves that have a valid decoder token (the in-graph pseudo-legal superset; everything else is at the
              floor). Selection over the 1858 vector, so a candidate is a MOVE: the four promotion variants of a pair
              are separate candidates and the feedback lands on exactly the logit that was scored. The selection is a
              hard TopK on detached logits (no gradient through the choice). No teacher forcing: see DESIGN below.
  AFTERSTATE  in the light trunk's width D' (LookaheadDim): h = W_in rms(flow) [B, 64, D'] once per position, then per
              candidate (from f, to t, promotion slot p, decoder token x_c):
                square f   <- e_empty + U_from h[f]                       (vacated: the old state is replaced)
                square t   <- e_arrive + U_arrive h[f] + e_promo[p]       (the mover arrives; a capture is overwritten)
                every sq   += W_move x_c                                  (the move's decoder token, broadcast)
              built with one-hot masks (no scatter), [B, K, 64, D'] -> [B K, 64, D'].
              Special moves are approximated: castling is the king-takes-rook pair of the decoder (king lands on the
              rook square, its square is vacated, the rook's real destination is not written); en passant leaves the
              victim pawn's square as it was; the promotion piece enters through e_promo (slot 0 = knight or no
              promotion; the mover identity in x_c disambiguates). The decoder token x_c knows the mover, the target
              and (with the BT6 edge input) the pair state, so the move embedding carries what the square edit misses.
  SIDE TO MOVE  no square flip and no "opponent to move" vector. The light trunk is a plain encoder with no positional
              terms (square identity lives in the states, which come from the parent's frame) and the pooling is a
              mean, so mirroring the square order would be an exact no-op (permutation equivariance + invariant pool).
              Every sequence the light trunk ever sees is a child position, so a constant "opponent to move" marker
              would carry no information either. The child score s_c is read as the child's value from the opponent's
              view: the value read uses -s_c, the policy weight learns its sign.
  LIGHT TRUNK LookaheadLayers plain pre-norm EncoderLayers at D' (heads keep the main trunk's head width), shared over
              the K candidates, then rms + mean pool -> g_c [D'] and a small MLP -> s_c (scalar).
  FEEDBACK    policy:  logit[move_c] += w * s_c            (w a zero-init scalar)
              value:   [sum_c pi_c g_c, sum_c a_c g_c, sum_c pi_c (-s_c), sum_c a_c (-s_c)] -> zero-init Linear ->
                       the value family's hidden pre-activation (value; value2 / a training-only HL-Gauss head when
                       present), pi = softmax of the candidates' detached parent logits, a = softmax(-s) (soft max of
                       the parent's view over the children). Step 0 == the control exactly.

DESIGN: no teacher forcing. Forcing the target's best move into the candidate set in training would let the lookahead
"rescue" moves the base policy ranks outside its top K -- a rescue that cannot happen at serving, where the set is the
policy's own top K. The base policy would learn to lean on it (lower training loss, worse served policy), and the
child score would be trained on a candidate distribution the served net never shows it. Serving-consistent selection
keeps train == serve; the lookahead then specialises in re-ranking (and evaluating) the moves the policy already likes.

Export: TopK (K static), Gather, Equal, MatMul, one float ScatterElements onto the 4096 pair grid (the decoder's own
pattern) and one onto the 1858 policy (unique TopK indices); no data-dependent shapes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from rms_norm import RMSNorm
from lc0_moves_1858 import FROM_1858, TO_1858, MOVES_1858

LOOKAHEAD_VEC_INIT_STD = 0.02
LOOKAHEAD_MASK = -1e4


def _slots_1858():
  return [{'q': 1, 'r': 2, 'b': 3}.get(m[4], 0) if len(m) == 5 else 0 for m in MOVES_1858]


class Lookahead(nn.Module):
  def __init__(self, dim: int, token_dim: int, la_dim: int, k: int, make_layer, num_layers: int,
               inject_dim: int, to_value: bool, value2: bool, hlg: bool, eps: float = 1e-6):
    """make_layer(i) -> an EncoderLayer at width la_dim (built by ceres_net from the run's config)."""
    super().__init__()
    self.k, self.la_dim = int(k), int(la_dim)
    self.register_buffer('mv_pair_flat', torch.tensor([f * 64 + t for f, t in zip(FROM_1858, TO_1858)], dtype=torch.long),
                         persistent=False)
    self.register_buffer('mv_from', torch.tensor(FROM_1858, dtype=torch.long), persistent=False)
    self.register_buffer('mv_to', torch.tensor(TO_1858, dtype=torch.long), persistent=False)
    self.register_buffer('mv_slot', torch.tensor(_slots_1858(), dtype=torch.long), persistent=False)
    self.register_buffer('sq64', torch.arange(64, dtype=torch.long), persistent=False)
    D = self.la_dim
    # afterstate construction
    self.in_norm = RMSNorm(dim, eps)
    self.in_proj = nn.Linear(dim, D, bias=False)
    self.from_proj = nn.Linear(D, D, bias=False)
    self.arrive_proj = nn.Linear(D, D, bias=False)
    self.move_proj = nn.Linear(token_dim, D, bias=False)
    self.e_empty = nn.Parameter(torch.randn(D) * LOOKAHEAD_VEC_INIT_STD)
    self.e_arrive = nn.Parameter(torch.randn(D) * LOOKAHEAD_VEC_INIT_STD)
    self.e_promo = nn.Parameter(torch.randn(4, D) * LOOKAHEAD_VEC_INIT_STD)
    # light trunk + score head
    self.layers = nn.ModuleList([make_layer(i) for i in range(num_layers)])
    self.out_norm = RMSNorm(D, eps)
    self.score_hidden = nn.Linear(D, max(1, D // 2))
    self.score_out = nn.Linear(max(1, D // 2), 1)
    # feedback (zero-init: step 0 == the control)
    self.policy_w = nn.Parameter(torch.zeros(1))
    self.value_inject = self.value2_inject = self.hlg_inject = None
    if to_value:
      feat = 2 * D + 2
      self.value_inject = nn.Linear(feat, inject_dim, bias=False)
      nn.init.zeros_(self.value_inject.weight)
      if value2:
        self.value2_inject = nn.Linear(feat, inject_dim, bias=False)
        nn.init.zeros_(self.value2_inject.weight)
      if hlg:
        self.hlg_inject = nn.Linear(feat, inject_dim, bias=False)
        nn.init.zeros_(self.hlg_inject.weight)

  def select(self, pol, sel, valid):
    """pol [B, 1858] decoder logits, sel / valid [B, M] decoder tokens -> (idx [B, K] 1858 indices, c_valid [B, K] bool,
    logits [B, K] detached)."""
    B = pol.shape[0]
    vgrid = torch.zeros(B, 4096, dtype=pol.dtype, device=pol.device).scatter(1, sel, valid.to(pol.dtype))
    v1858 = vgrid.index_select(1, self.mv_pair_flat) > 0.5
    pf = pol.detach().float()                                                        # fp32 TopK (as the decoder's)
    score = torch.where(v1858, pf, torch.full_like(pf, LOOKAHEAD_MASK))
    top = torch.topk(score, self.k, dim=1)
    idx = top.indices
    return idx, torch.gather(v1858, 1, idx), top.values

  def forward(self, flow, pol, sel, valid, xo):
    """flow [B, 64, S] (the decoder's square input), pol [B, 1858], sel / valid [B, M], xo [B, M, dm] decoder tokens.
    Returns (pol_add [B, 1858] in pol's dtype, value_inject, value2_inject, hlg_inject) (None when absent)."""
    B, K, D = flow.shape[0], self.k, self.la_dim
    idx, c_valid, c_logit = self.select(pol, sel, valid)
    flat = idx.reshape(-1)
    fr = self.mv_from.index_select(0, flat).reshape(B, K)
    to = self.mv_to.index_select(0, flat).reshape(B, K)
    slot = self.mv_slot.index_select(0, flat).reshape(B, K)
    pair = self.mv_pair_flat.index_select(0, flat).reshape(B, K)
    # the candidate's decoder token: one-hot match over the M tokens (pairs in sel are unique)
    match = (sel.unsqueeze(1) == pair.unsqueeze(2)).to(xo.dtype)                    # [B, K, M]
    x_c = torch.matmul(match, xo)                                                    # [B, K, dm]

    h = self.in_proj(self.in_norm(flow))                                             # [B, 64, D]
    dt = h.dtype
    oh_f = (fr.unsqueeze(-1) == self.sq64).to(dt)                                    # [B, K, 64]
    oh_t = (to.unsqueeze(-1) == self.sq64).to(dt)
    h_f = torch.matmul(oh_f, h)                                                      # [B, K, D] mover's state
    new_f = self.e_empty.to(dt) + self.from_proj(h_f)
    new_t = self.e_arrive.to(dt) + self.arrive_proj(h_f) + F.embedding(slot, self.e_promo).to(dt)
    mv = self.move_proj(x_c.to(dt))
    keep = (1.0 - oh_f - oh_t).unsqueeze(-1)                                         # from != to for every 1858 move
    x = (h.unsqueeze(1) * keep + oh_f.unsqueeze(-1) * new_f.unsqueeze(2) + oh_t.unsqueeze(-1) * new_t.unsqueeze(2)
         + mv.unsqueeze(2))                                                          # [B, K, 64, D]
    x = x.reshape(B * K, 64, D)
    for layer in self.layers:
      x = layer(x)
    g = self.out_norm(x).mean(dim=1)                                                 # [B K, D]
    s = self.score_out(F.silu(self.score_hidden(g))).reshape(B, K).float()          # child value, opponent's view

    pa = (self.policy_w.float() * s) * c_valid.to(s.dtype)
    pol_add = torch.zeros_like(pol).scatter(1, idx, pa.to(pol.dtype))

    if self.value_inject is None:
      return pol_add, None, None, None
    any_v = c_valid.any(dim=1, keepdim=True).to(s.dtype)
    neg = -s
    pi = torch.softmax(torch.where(c_valid, c_logit.float(), torch.full_like(s, LOOKAHEAD_MASK)), dim=1) * any_v
    al = torch.softmax(torch.where(c_valid, neg, torch.full_like(s, LOOKAHEAD_MASK)), dim=1) * any_v
    gk = g.reshape(B, K, D).float()
    feat = torch.cat([(pi.unsqueeze(-1) * gk).sum(1), (al.unsqueeze(-1) * gk).sum(1),
                      (pi * neg).sum(1, keepdim=True), (al * neg).sum(1, keepdim=True)], dim=-1)
    feat = feat.to(self.value_inject.weight.dtype)                                   # autocast casts again as usual
    out = [m(feat) if m is not None else None for m in (self.value_inject, self.value2_inject, self.hlg_inject)]
    return (pol_add, *out)


def lookahead_macs(la_dim: int, k: int, layers: int, ffn_mult: float = 2.0, token_dim: int = 256, dim: int = 256,
                   squares: int = 64):
  """Multiply-accumulates per position of the lookahead (SwiGLU FFN: 3 matrices of D' x ffn_mult D')."""
  D = la_dim
  per_layer = squares * (4 * D * D + 3 * D * int(round(ffn_mult * D))) + 2 * squares * squares * D
  build = squares * dim * D + k * (2 * D * D + token_dim * D)
  head = k * (D * (D // 2) + D // 2)
  return k * layers * per_layer + build + head


def trunk_layer_macs(dim: int = 256, ffn_mult: float = 2.0, squares: int = 64):
  """One plain encoder layer at width dim (the main trunk's layers without the BT6 terms / edge sites)."""
  return squares * (4 * dim * dim + 3 * dim * int(round(ffn_mult * dim))) + 2 * squares * squares * dim
