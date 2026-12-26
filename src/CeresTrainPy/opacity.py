"""Opacity as an attention bias of its own (2026-12-25; NetDef AttnOpacity* / MoveStreamOpacity).

SmolgenOpacity (dot_product_attention.py) reads dje's "small Smolgen + opacity" off his 256x10 net: the opacity numbers
are extra outputs of the smolgen's first Linear. This module is the same bias without the smolgen, so it can sit on any
of our attentions -- on the BT6 term layers (the bias joins the logit before the door), next to RPE (dje's "RPEOpacity"
for wide nets: query-term RPE + opacity), or alone -- and in the move stream.

  opacity     o[b, h, k] = softplus(proj(x)[b, k, h]) >= 0: how strongly square k blocks head h
  between     the fixed [64, 4096] geometry: square k lies strictly between squares i and j on a common rank, file or
              diagonal (the only chess knowledge here)
  bias        B[b, h, i, j] = -scale * S[b, h, i, j],   S = sum over the squares k between i and j of o[b, h, k]

Two extensions, each off by default:

  query gate  (AttnOpacityQueryGate) B *= g[b, h, i], g = 2 sigmoid(.) per QUERY square and head: the looking square
              decides how much blocking matters to it (a knight's square: not at all). g = 1 at initialisation.
  one blocker (AttnOpacityOneBlocker) pins, discovered attacks and x-rays are about EXACTLY one piece in between, which
              the sum cannot say (it only closes more the more is in the way). A second, independent opacity o2 gives
              per square the blocking probability p = 1 - exp(-o2); with independent squares
                  P(exactly one blocker between i and j) = exp(-S2) * sum_k expm1(o2[k])        (S2 = sum_k o2[k])
              and B += w[h] * that, w zero at initialisation (a head may learn either sign).

Zero start (OpacityZeroStart; for switching the bias on in a net that is already trained): the bias is multiplied
by a per-head gain that starts at 0, so the net computes exactly what it computed before; the gain has gradient
from the first step (the opacity behind it is not zero) and every head chooses how much blocking it wants.

Cost (the pair sums are one [B * channels, 64] x [64, 4096] product per attention, about two q.k products per head):
  head divisor  (AttnOpacityHeadDivisor d) heads / d opacity channels, each shared by d neighbouring heads: the product
                is d times smaller, the copy to the heads is a broadcast
  every N       (AttnOpacityEvery N) only the layers 0, N, 2N, ... compute a bias; the layers in between reuse the
                latest one (what blocks a line changes little from one layer to the next)
  one blocker   its two pair sums are one product on [o2 | expm1(o2)]

Initialisation: proj weight 0, opacity bias -2 (softplus = 0.13, the level the trained biases of dje's net sit at), so
the bias starts as a pure function of the number of squares between and no random number is drawn (every other tensor
of the net initialises as without the option).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

OPACITY_MAX = 8.0     # cap on every opacity after softplus. Two reasons: a served FP16 engine that computes softplus as
                      # log(1 + exp(x)) overflows above x = 11 (inf * 0 = NaN in the pair sums), and expm1(8) = 2980
                      # keeps the one-blocker sums (six squares between at most) far inside float16. 4 * 8 = 32 logits
                      # per blocking square is far beyond "closed".
ONE_BLOCKER_OPACITY_MAX = OPACITY_MAX
_BETWEEN = {}


def between(device, dtype, factor: float = 1.0) -> torch.Tensor:
  """The [64, 4096] geometry times `factor`, ONE tensor per (device, dtype, factor) for the whole process: not a
  buffer of every attention (a buffer per layer is broadcast by DDP in every forward and stored once per layer).
  factor = -scale gives the bias in ONE product (no separate multiply by the scale: in a served graph that multiply is
  a kernel of its own, a third of the opacity's cost on a small net)."""
  key = (str(device), dtype, float(factor))
  if key not in _BETWEEN:
    _BETWEEN[key] = (squares_between_matrix() * float(factor)).to(device=device, dtype=dtype)
  return _BETWEEN[key]


def prewarm(device, factors=(1.0,)) -> None:
  """Create the cached matrices for `device` now (float32 and the autocast dtypes). They must exist BEFORE a compiled
  forward runs: a tensor created inside a compiled graph and kept in the cache is that graph's output, and with CUDA
  graphs (compile mode reduce-overhead) the next run overwrites it."""
  for f in factors:
    for dt in (torch.float32, torch.bfloat16, torch.float16):
      between(device, dt, f)


class _Prewarmed(nn.Module):
  """Base of the opacity modules: the cache is filled at construction and whenever the module is moved (.to / .cuda)."""
  _between_factors = (1.0,)

  def _apply(self, fn, *args, **kwargs):
    r = super()._apply(fn, *args, **kwargs)
    p = next(self.parameters(), None)
    if p is not None:
      prewarm(p.device, self._between_factors)
    return r


def opacity_of(z: torch.Tensor) -> torch.Tensor:
  """Raw projection -> opacity in [0, OPACITY_MAX]."""
  return F.softplus(z).clamp(max=OPACITY_MAX)


def squares_between_matrix() -> torch.Tensor:
  """[64, 4096] float: entry [k, i * 64 + j] is 1 when square k lies strictly between squares i and j on a common
  rank, file or diagonal (square = rank * 8 + file), else 0."""
  m = torch.zeros(64, 64 * 64)
  for i in range(64):
    for j in range(64):
      df, dr = j % 8 - i % 8, j // 8 - i // 8
      if (df == 0 and dr == 0) or not (df == 0 or dr == 0 or abs(df) == abs(dr)): continue
      sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
      for t in range(1, max(abs(df), abs(dr))):
        m[(i // 8 + sr * t) * 8 + i % 8 + sf * t, i * 64 + j] = 1.0
  return m


class OpacityBias(_Prewarmed):
  """x [B, 64, d_in] -> the per-head attention bias [B, heads, 64 (query), 64 (key)]."""

  def __init__(self, d_in: int, heads: int, scale: float = 4.0, query_gate: bool = False, one_blocker: bool = False,
               init_bias: float = -2.0, zero_start: bool = False, head_divisor: int = 1) -> None:
    super().__init__()
    self.out_heads, self.head_divisor = int(heads), int(head_divisor)
    assert self.head_divisor >= 1 and self.out_heads % self.head_divisor == 0, (heads, head_divisor)
    # `heads` below = the number of opacity CHANNELS (= attention heads / head_divisor); forward expands to the heads
    self.heads, self.scale = self.out_heads // self.head_divisor, float(scale)
    self.query_gate, self.one_blocker = bool(query_gate), bool(one_blocker)
    # output layout: [opacity | query gate (optional) | second opacity (optional)], `heads` numbers each
    with torch.random.fork_rng(devices=[]):          # nn.Linear draws; the values are overwritten below
      self.proj = nn.Linear(d_in, self.heads * (1 + self.query_gate + self.one_blocker))
    with torch.no_grad():
      self.proj.weight.zero_()
      self.proj.bias.fill_(init_bias)
      if self.query_gate:
        self.proj.bias[self.heads:2 * self.heads].zero_()
    self.one_w = nn.Parameter(torch.zeros(self.heads)) if self.one_blocker else None
    self.gain = nn.Parameter(torch.zeros(self.heads)) if zero_start else None      # OpacityZeroStart: per-channel strength
    self._between_factors = (1.0, -self.scale)
    prewarm(self.proj.weight.device, self._between_factors)

  def opacity(self, x: torch.Tensor):
    """-> (o [B, channels, 64], z [B, 64, n] the raw projection)."""
    z = self.proj(x)
    return opacity_of(z[..., :self.heads]).transpose(1, 2), z

  def pair_sums(self, o: torch.Tensor) -> torch.Tensor:
    """o [B, heads, 64] -> [B, heads, 4096] (pair index i * 64 + j): the summed opacity of the squares between."""
    return torch.matmul(o, between(o.device, o.dtype))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    B, H = x.shape[0], self.heads
    o, z = self.opacity(x)
    bias = torch.matmul(o, between(o.device, o.dtype, -self.scale)).view(B, H, 64, 64)    # = -scale * pair sums
    if self.query_gate:
      g = 2.0 * torch.sigmoid(z[..., H:2 * H]).transpose(1, 2)                         # [B, heads, 64 query]
      bias = bias * g.unsqueeze(-1)
    if self.gain is not None:
      bias = bias * self.gain.to(bias.dtype).view(1, H, 1, 1)
    if self.one_blocker:
      # float32 island: under autocast a matmul runs in the autocast dtype whatever its inputs are, and the rounding
      # of these sums lands in an exponent
      with torch.autocast(device_type=x.device.type, enabled=False):
        o2 = opacity_of(z[..., -H:].float()).transpose(1, 2)
        both = torch.matmul(torch.cat([o2, torch.expm1(o2)], dim=1), between(x.device, torch.float32))   # one product
        one = torch.exp(-both[:, :H]) * both[:, H:]                                    # in [0, 1]
        one = self.one_w.float().view(1, H, 1, 1) * one.view(B, H, 64, 64)
      bias = bias + one.to(bias.dtype)
    if self.head_divisor > 1:                                                          # channels -> heads
      bias = bias.repeat_interleave(self.head_divisor, dim=1)
    return bias


class MoveOpacity(_Prewarmed):
  """Opacity for one move-stream block (MoveStreamOpacity). A move token has a from- and a to-square; with the
  opacities o of the square states the block reads (own projection per block):

    path    p[m, h] = S[from, to]: what stands on the move's own path (0 for a knight move, about 0 for a legal slider
            move -- and it says what the path is like one layer deeper than the legality mask). Enters the token
            through a zero-init Linear [heads -> d_s].
    sight   for key square j, what blocks the line from the move's TO-square to j once the move is made: the moved
            piece has left `from`, so
                S_to[m, j] = S[to, j] - o[from] * between[from; to, j]
            and -scale * S_to[m, j] is the bias of the cross attention (move m reads square j); its transpose is the
            bias of the write-back (square j reads move m).
  Captures need no correction (`to` is an end point, never between); the rook of a castling move and the pawn taken
  en passant are not removed.
  """

  def __init__(self, s_dim: int, heads: int, ds: int, scale: float = 4.0, init_bias: float = -2.0,
               zero_start: bool = False) -> None:
    super().__init__()
    self.heads, self.scale = int(heads), float(scale)
    with torch.random.fork_rng(devices=[]):
      self.proj = nn.Linear(s_dim, self.heads)
      self.path_in = nn.Linear(self.heads, ds, bias=False)
    with torch.no_grad():
      self.proj.weight.zero_()
      self.proj.bias.fill_(init_bias)
    nn.init.zeros_(self.path_in.weight)
    # OpacityZeroStart: per-head strength of the sight bias, 0 at the start (path_in is zero-init anyway)
    self.gain = nn.Parameter(torch.zeros(self.heads)) if zero_start else None
    prewarm(self.proj.weight.device, self._between_factors)

  def forward(self, fn: torch.Tensor, fr: torch.Tensor, to: torch.Tensor):
    """fn [B, 64, s_dim] normed square states, fr / to [B, M] int64 -> (token add [B, M, d_s],
    bias [B, heads, M, 64] for the cross attention; .transpose(2, 3) for the write-back)."""
    B, M, H = fr.shape[0], fr.shape[1], self.heads
    z = self.proj(fn)
    # float32 island (see OpacityBias): the sight is a difference of two sums, a low-precision sum can leave it < 0
    with torch.autocast(device_type=fn.device.type, enabled=False):
      o = opacity_of(z.float()).transpose(1, 2)                                        # [B, heads, 64]
      btw = between(fn.device, torch.float32)                                          # [64 k, 4096 (i * 64 + j)]
      S = torch.matmul(o, btw)                                                         # [B, heads, 4096]
      path = torch.gather(S, 2, (fr * 64 + to).unsqueeze(1).expand(B, H, M))           # [B, heads, M]
      S_to = torch.gather(S.view(B, H, 64, 64), 2, to.reshape(B, 1, M, 1).expand(B, H, M, 64))
      o_fr = torch.gather(o, 2, fr.unsqueeze(1).expand(B, H, M))                       # [B, heads, M]
      fr_between = btw.view(4096, 64)[fr * 64 + to]                                    # [B, M, 64]: from between (to, j)?
      sight = (S_to - o_fr.unsqueeze(-1) * fr_between.unsqueeze(1)).clamp(min=0.0)
      if self.gain is not None:
        sight = sight * self.gain.float().view(1, H, 1, 1)
    return self.path_in(path.transpose(1, 2).to(z.dtype)), ((-self.scale) * sight).to(z.dtype)
