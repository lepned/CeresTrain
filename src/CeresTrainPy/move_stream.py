"""Move stream in the trunk (2026-11-28; NetDef MoveStream / MoveStreamStart / MoveStreamDim / MoveStreamHeads /
MoveStreamRelations / MoveStreamWriteBack).

A third token stream, next to the 64 square tokens (and the BT6 edge stream): one token per candidate MOVE, born in the
middle of the trunk and refined in lockstep with the squares for the rest of the trunk, instead of move tokens appearing
only in the 2-block decoder at the end. Motivation: the nets read the static board well (hanging pieces) and fail where
the static board misleads (sacrifice, attraction, clearance); those need per-move reasoning over many layers -- what each
candidate changes, how candidates interact, which squares are threatened by which moves.

  BIRTH      just before trunk layer S = MoveStreamStart, from the square states entering that layer:
               candidate set   the decoder's own (MoveTokenDecoder.candidates + TopK over the same tie-broken score, M =
                               the decoder's current M, so CERES_MT_EXPORT_MAX caps both at once); the decoder later
                               REUSES this set (sel / valid / cand / E are handed over), so the two are identical by
                               construction, not by recomputation
               token input     w_in [rms(flow)[from], rms(flow)[to], 4 vis channels of the pair] (the decoder's form;
                               project-then-gather), + the BT6 / EGT edge state of the pair at that depth (zero-init,
                               when the decoder has MoveTokenEdgeInput), + the relation count table (zero-init, with
                               MoveStreamRelations)
  BLOCKS     after every trunk layer l = S .. NumLayers-1 (after the side registers of that layer, before BoardConv /
             RayScan and the depth-state collection), one block at width d_s = MoveStreamDim:
               1 cross    moves -> 64 squares (the state after layer l); per-head relation terms on the scores
               2 self     moves -> moves (invalid tokens masked as keys): two moves on one target, a move that deflects
                          a defender for another
               3 FFN      SwiGLU (MoveTokenFFNMult)
               4 write    (MoveStreamWriteBack) 64 squares -> moves, ZERO-INIT output projection added to the square
                          stream, so the next trunk layer sees "which candidate moves threaten me"; relation terms on
                          these scores too (key side: square j weighs move m by what m does to j after the move)
  HANDOVER   the decoder's token input += handover(rms(final stream state)) (zero-init [d_s -> MoveTokenDim]); same
             candidate indices, so it is an aligned add. Policy / value heads unchanged.

RELATIONS (MoveStreamRelations): the six exact after-move masks of move_relations.py (attacks from `to`, discovered
lines through `from`, check lines, the enemy king's flights, capturers / defenders of `to`), computed ONCE at birth from
the input planes and shared by every block (they depend only on the position and the move). Per block and direction a
MoveRelationTerms (zero-init C1 [H, 6] + q . Pq [H, 6, dk]) adds sum_c (C1 + q . Pq) R[m, c, j] to the scores.

STEP 0 == the control: write-back and handover are zero-init (so the squares and the decoder never see the stream), the
relation terms / count table / edge coupling are plain zeros, and the whole module is built under a forked RNG stream
(ceres_net), so every other tensor initialises exactly as without it. Gradient reaches the zero-init write-back /
handover from step 0; the stream body gets gradient from the first update on (the usual zero-init residual pattern).

SERVING: static shapes (M fixed at export), MatMul / Softmax / Gather / TopK (one, the decoder's, moved here) only; the
mask build is the decoder's MoveTokenRelations graph, computed once. Cost: see move_stream_macs (~M tokens x
(NumLayers - S) blocks at d_s); sequential depth +4 small attention/FFN sub-blocks per stream layer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from rms_norm import make_norm

MS_MASK = -1e4


class MoveStreamBlock(nn.Module):
  def __init__(self, ds: int, s_dim: int, heads: int, ffn_mult: int, norm_type: str, relations: bool, write_back: bool,
               opacity: float = 0.0, opacity_zero_start: bool = False):
    super().__init__()
    # MoveStreamOpacity (opacity.py, 2026-12-25; opacity = the scale, 0 = off): the opacity of the move's own path into
    # the token, and "what blocks the line from the move's to-square" as a bias on the cross / write-back scores
    self.opac = None
    if opacity:
      from opacity import MoveOpacity
      self.opac = MoveOpacity(s_dim, heads, ds, float(opacity), zero_start=opacity_zero_start)   # no RNG draw
    assert ds % heads == 0, f'MoveStreamDim {ds} must be divisible by MoveStreamHeads {heads}'
    self.h, self.dk = heads, ds // heads
    self.scale = self.dk ** -0.5
    self.ln_s = make_norm(norm_type, s_dim)          # the squares: shared by the cross keys / values and the write queries
    # 1 cross-attention moves -> squares
    self.ln1 = make_norm(norm_type, ds)
    self.xq = nn.Linear(ds, ds, bias=False)
    self.xkv = nn.Linear(s_dim, 2 * ds, bias=False)
    self.xproj = nn.Linear(ds, ds, bias=False)
    # 2 self-attention among moves
    self.ln2 = make_norm(norm_type, ds)
    self.qkv = nn.Linear(ds, 3 * ds, bias=False)
    self.proj = nn.Linear(ds, ds, bias=False)
    # 3 FFN
    self.ln3 = make_norm(norm_type, ds)
    self.ffn_in = nn.Linear(ds, 2 * ffn_mult * ds, bias=False)       # SwiGLU gate | up
    self.ffn_out = nn.Linear(ffn_mult * ds, ds, bias=False)
    self.rel_x = self.rel_w = None
    if relations:
      from move_relations import MoveRelationTerms
      self.rel_x = MoveRelationTerms(heads, self.dk)                   # plain zeros, no RNG draw
    # 4 write-back squares -> moves (zero-init output)
    self.write_back = bool(write_back)
    if self.write_back:
      self.ln_m = make_norm(norm_type, ds)
      self.wq = nn.Linear(s_dim, ds, bias=False)
      self.wkv = nn.Linear(ds, 2 * ds, bias=False)
      self.wo = nn.Linear(ds, s_dim, bias=False)
      nn.init.zeros_(self.wo.weight)
      if relations:
        from move_relations import MoveRelationTerms
        self.rel_w = MoveRelationTerms(heads, self.dk)
    # QK-clip / max-logit monitor (2026-12-01, after the 768x24 collapse at 107M: the stream's attentions had no QK-norm,
    # no QK-clip and no logit monitor). Three attentions per block -> num_heads = 3 * heads, stash order
    # [cross heads | self heads | write heads]; the logit is the pure q.k score (pre relation terms, invalid tokens masked).
    self.num_heads = 3 * heads
    self.qk_clip_monitor = False
    self._mx0 = self._mx1 = self._mx2 = None

  def _heads(self, t):
    B, T, _ = t.shape
    return t.reshape(B, T, self.h, self.dk).transpose(1, 2)            # [B, h, T, dk]

  @property
  def _last_max_logit(self):
    parts = (self._mx0, self._mx1, self._mx2)
    if all(p is None for p in parts):
      return None
    ref = next(p for p in parts if p is not None)
    return torch.cat([p if p is not None else torch.zeros_like(ref) for p in parts])

  @_last_max_logit.setter
  def _last_max_logit(self, v):
    if v is None:
      self._mx0 = self._mx1 = self._mx2 = None
    else:
      self._mx0, self._mx1, self._mx2 = v[:self.h], v[self.h:2 * self.h], v[2 * self.h:3 * self.h]

  @torch.no_grad()
  def apply_qk_clip(self, tau):
    """Per-head QK-clip (same rule as DotProductAttention.apply_qk_clip): a head whose max q.k logit exceeded tau gets
    its query and key projection rows scaled by sqrt(tau / max). Returns the number of heads clipped."""
    m = self._last_max_logit
    self._mx0 = self._mx1 = self._mx2 = None
    if m is None:
      return 0
    gamma = (tau / m.float().clamp(min=1e-6)).clamp(max=1.0)
    clipped = int((gamma < 0.9999).sum().item())
    if clipped == 0:
      return 0
    sq = gamma.sqrt()
    h, dk, ds = self.h, self.dk, self.h * self.dk

    def rows(w, off, sv):
      for i in range(h):
        if float(sv[i]) < 0.99995:
          w[off + i * dk: off + (i + 1) * dk].mul_(sv[i].to(w.dtype))
    rows(self.xq.weight, 0, sq[:h]); rows(self.xkv.weight, 0, sq[:h])                 # cross: q | k (first chunk)
    rows(self.qkv.weight, 0, sq[h:2 * h]); rows(self.qkv.weight, ds, sq[h:2 * h])       # self: q | k chunks
    if self.write_back:
      rows(self.wq.weight, 0, sq[2 * h:]); rows(self.wkv.weight, 0, sq[2 * h:])        # write: q | k (first chunk)
    self._clip_relation_tables(gamma, sq); return clipped

  def _attn(self, qh, kh, vh, bias=None, slot=None, kmask=None, qmask=None):
    s = torch.matmul(qh, kh.transpose(2, 3)) * self.scale
    if slot is not None and self.training and self.qk_clip_monitor:
      _m = (s if bias is None else s + bias.to(s.dtype)).detach().float()   # total logit: q.k + relation terms
      if kmask is not None:
        _m = _m + kmask.float()
      if qmask is not None:
        _m = _m + qmask.float()
      _mx = _m.amax(dim=(0, 2, 3))
      _prev = getattr(self, f'_mx{slot}')
      setattr(self, f'_mx{slot}', _mx if _prev is None else torch.maximum(_mx, _prev))
    if bias is not None:
      s = s + bias.to(s.dtype)
    a = torch.softmax(s, dim=-1)
    o = torch.matmul(a, vh)
    B, _, T, _ = o.shape
    return o.transpose(1, 2).reshape(B, T, self.h * self.dk)

  def forward(self, x, flow, key_bias, any_valid, R=None, ft=None):
    """x [B, M, d_s] move tokens, flow [B, 64, S] squares after the trunk layer, key_bias [B, 1, 1, M] (-1e4 on invalid
    tokens), any_valid [B] bool, R [B, M, 6, 64] relation masks or None -> (x', flow')."""
    fn = self.ln_s(flow)
    ob = None                                                                  # opacity bias [B, h, M, 64]
    if self.opac is not None:
      assert ft is not None, 'MoveStreamOpacity: the from / to squares of the tokens are missing'
      path, ob = self.opac(fn, ft[0], ft[1])
      x = x + path.to(x.dtype)
    # 1 cross
    qh = self._heads(self.xq(self.ln1(x)))
    k, v = self.xkv(fn).chunk(2, dim=-1)
    bias = self.rel_x.bias(qh, R) if (self.rel_x is not None and R is not None) else None
    if ob is not None:
      bias = ob if bias is None else bias + ob.to(bias.dtype)
    qmask = key_bias.transpose(2, 3)                                          # [B, 1, M, 1]: invalid move queries
    x = x + self.xproj(self._attn(qh, self._heads(k), self._heads(v), bias, slot=0, qmask=qmask))
    # 2 self
    q, k, v = self.qkv(self.ln2(x)).chunk(3, dim=-1)
    x = x + self.proj(self._attn(self._heads(q), self._heads(k), self._heads(v), key_bias, slot=1, kmask=key_bias,
                                 qmask=qmask))
    # 3 FFN
    g, u = self.ffn_in(self.ln3(x)).chunk(2, dim=-1)
    x = x + self.ffn_out(F.silu(g) * u)
    # 4 write-back
    if self.write_back:
      k, v = self.wkv(self.ln_m(x)).chunk(2, dim=-1)
      kh = self._heads(k)
      bias = key_bias
      if self.rel_w is not None and R is not None:
        bias = bias.to(kh.dtype) + self.rel_w.bias(kh, R).transpose(2, 3)    # [B, h, 64, M]
      if ob is not None:
        bias = bias.to(kh.dtype) + ob.transpose(2, 3).to(kh.dtype)
      o = self._attn(self._heads(self.wq(fn)), kh, self._heads(v), bias, slot=2, kmask=key_bias)
      # a board without candidates: every key is masked, the softmax is uniform garbage -> zero
      flow = flow + (self.wo(o) * any_valid.to(o.dtype).reshape(-1, 1, 1)).to(flow.dtype)
    return x, flow

  @torch.no_grad()
  def _clip_relation_tables(self, gamma, sq):
    """Relation part of the per-head clip (2026-12-07, after the 768x20 run: with only q.k clipped, the write heads of
    blocks 13 / 19 kept sharpening through the unclipped relation tables, max |C1|, |Pq| 1.5 -> 15 from 300M to 700M).
    The monitored logit is the total s = q.k + sum_c (C1 + q . Pq) R (the 'q' of the write direction is its key); with
    the q / k rows scaled by sqrt(gamma), C1 * gamma and Pq * sqrt(gamma) scale the total by exactly gamma."""
    h = self.h
    for rel, g, r in ((self.rel_x, gamma[:h], sq[:h]), (self.rel_w if self.write_back else None, gamma[2 * h:], sq[2 * h:])):
      if rel is None:
        continue
      on = (g < 0.9999).to(rel.C1.dtype)
      rel.C1.mul_((on * g.to(rel.C1.dtype) + (1 - on)).reshape(h, 1))
      rel.Pq.mul_((on * r.to(rel.Pq.dtype) + (1 - on)).reshape(h, 1, 1))

  @torch.no_grad()
  def clamp_norm_scales(self, smax):
    """Cap on |gain| of the block's norm layers (Opt MoveStreamNormScaleMax, 2026-12-07): the gains are outside the
    QK-clip and carry no effective decay, and ln_m (the write keys AND values) grew 2 -> 17.7 in block 19 from 300M to
    700M of the 768x20 run, undoing each clip and inflating the write-back. Returns the number of gains clamped."""
    n = 0
    for name in ('ln_s', 'ln1', 'ln2', 'ln3', 'ln_m'):
      sc = getattr(getattr(self, name, None), 'scale', None)
      if sc is not None:
        n += int((sc.abs() > smax).sum().item())
        sc.clamp_(min=-smax, max=smax)
    return n


class MoveStream(nn.Module):
  """begin(dec, squares13, flow, edge) -> state; step(i, flow, state) -> (flow, state); handover(state) -> [B, M, dm]."""

  def __init__(self, s_dim: int, ds: int, heads: int, ffn_mult: int, norm_type: str, start: int, num_layers: int,
               dec_dm: int, relations: bool, write_back: bool, edge_dim: int = 0, opacity: float = 0.0,
               opacity_zero_start: bool = False):
    super().__init__()
    self.start, self.num_layers, self.ds = int(start), int(num_layers), int(ds)
    assert 0 <= self.start < self.num_layers, (start, num_layers)
    self.relations, self.write_back = bool(relations), bool(write_back)
    self.ln_in = make_norm(norm_type, s_dim)
    self.w_in = nn.Linear(2 * s_dim + 4, ds)          # [flow[from], flow[to], 4 vis channels], the decoder's form
    self.edge_dim = int(edge_dim)
    self.w_edge = nn.Parameter(torch.zeros(self.edge_dim, ds)) if self.edge_dim > 0 else None
    self.mrel = None
    if self.relations:
      from move_relations import MoveRelations
      self.mrel = MoveRelations(ds, counts=True)         # buffers + the zero-init count table
    self.blocks = nn.ModuleDict({str(l): MoveStreamBlock(ds, s_dim, heads, ffn_mult, norm_type, relations, write_back,
                                                         opacity=opacity, opacity_zero_start=opacity_zero_start)
                                 for l in range(self.start, self.num_layers)})
    self.out_ln = make_norm(norm_type, ds)
    self.ho = nn.Linear(ds, dec_dm, bias=False)           # the zero-init handover projection
    nn.init.zeros_(self.ho.weight)

  def has(self, i: int) -> bool:
    return str(i) in self.blocks

  def begin(self, dec, squares13, flow, edge=None):
    """dec: the MoveTokenDecoder (candidate set, M, tables); squares13 [B, 64, 13]; flow [B, 64, S] the square states
    entering layer `start`; edge [B, 64, 64, d_e] channels-last (row = from) or None."""
    B, S = flow.shape[0], flow.shape[2]
    cand, E = dec.candidates(squares13)
    score = cand.float() + (dec.tie_rank.float() * (0.5 / 4096.0)).unsqueeze(0)
    sel = torch.topk(score, dec.M, dim=1).indices                              # [B, M]
    valid = torch.gather(cand, 1, sel) > 0.5
    ft = torch.gather(dec.pair_ft.unsqueeze(0).expand(B, -1, -1), 1, sel.unsqueeze(-1).expand(-1, -1, 2))
    fr, to = ft[..., 0], ft[..., 1]
    fn = self.ln_in(flow)
    W = self.w_in.weight
    P = torch.cat([F.linear(fn, W[:, :S]), F.linear(fn, W[:, S:2 * S])], dim=1)   # [B, 128, d_s]: project, then gather
    g = torch.gather(P, 1, torch.cat([fr, to + 64], dim=1).unsqueeze(-1).expand(-1, -1, self.ds))
    M = fr.shape[1]
    e_pair = torch.gather(E.reshape(B, 4096, 4), 1, sel.unsqueeze(-1).expand(-1, -1, 4)).to(fn.dtype)
    x = g[:, :M] + g[:, M:] + F.linear(e_pair, W[:, 2 * S:], self.w_in.bias)
    if self.w_edge is not None:
      assert edge is not None, 'MoveStream: the decoder has MoveTokenEdgeInput, so the stream needs the edge state'
      x = x + dec._edge_rows(edge, sel).to(x.dtype) @ self.w_edge.to(x.dtype)
    R = None
    if self.mrel is not None:
      R = self.mrel.masks(squares13, fr, to, valid)                             # [B, M, 6, 64] float32, no gradient
      x = x + self.mrel.count_embed(R, x.dtype)
    key_bias = ((~valid).to(fn.dtype) * MS_MASK).reshape(B, 1, 1, M)
    return {'x': x, 'sel': sel, 'valid': valid, 'cand': cand, 'E': E, 'R': R, 'key_bias': key_bias, 'ft': (fr, to),
            'any_valid': valid.any(dim=1), 'R_x': None if R is None else R.to(x.dtype)}   # R_x: cast once for all blocks

  def step(self, i: int, flow, st):
    x, flow = self.blocks[str(i)](st['x'], flow, st['key_bias'], st['any_valid'], st['R_x'], st['ft'])
    st['x'] = x
    return flow, st

  def handover(self, st):
    return self.ho(self.out_ln(st['x']))

  def decoder_pre(self, st):
    """What the decoder reuses: the candidate set (sel / valid / cand / E) and the relation masks."""
    return {k: st[k] for k in ('sel', 'valid', 'cand', 'E', 'R')}


def move_stream_macs(s_dim: int, ds: int, M: int, blocks: int, ffn_mult: int = 2, heads: int = 8, relations: bool = True,
                     write_back: bool = True, squares: int = 64, dec_dm: int = 256):
  """Multiply-accumulates per position of the stream (formula; the tests compare it with the FLOP counter)."""
  dk = ds // heads
  cross = M * ds * ds + squares * s_dim * 2 * ds + 2 * M * squares * ds + M * ds * ds
  selfa = M * ds * 3 * ds + 2 * M * M * ds + M * ds * ds
  ffn = 3 * M * ds * ffn_mult * ds
  wb = (squares * s_dim * ds + M * ds * 2 * ds + 2 * squares * M * ds + squares * ds * s_dim) if write_back else 0
  rel = (heads * M * (dk * 6 + 6 * squares)) * (2 if write_back else 1) if relations else 0
  birth = 2 * squares * s_dim * ds + M * 4 * ds
  return blocks * (cross + selfa + ffn + wb + rel) + birth + M * ds * dec_dm
