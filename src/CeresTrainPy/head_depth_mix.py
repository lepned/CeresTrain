# License Notice
"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.
GNU GPL v3.0 — see <http://www.gnu.org/licenses/>.
"""
# End of License Notice

"""Head depth mix (2026-12-04; NetDef HeadDepthMix / HeadDepthMixLayers): the output heads read the trunk at the last K
depths instead of only at the last layer.

Motivation: the Lc0 training proposal "value depth attention / policy depth attention", and an interpretability result
that the layer where a tactic is decided moves deeper with its difficulty: an easy answer is ready several layers before
the end and later layers may overwrite parts of it. (Not the depth probes of Opt DepthProbe*Weight: those are
training-only losses; this changes the served function.)

States. s_1 .. s_K = the square states [B, 64, D] after the last K trunk layers, each taken after the layer's full
update (side registers, move-stream write-back, board mixers). s_K is the trunk output; x_K = trunk_end_norm(s_K) is the
tensor the heads read without the option. The K-1 earlier states get ONE NORM EACH (n_j = norm_j(s_j), the trunk's norm
type; not the final norm): in a pre-norm trunk the residual stream has a different scale and per-channel profile at
every depth, the final norm's gain is fitted to the last one, and sharing it would also let the earlier reads pull on
the gain every head depends on. The norms are shared by the readers (they describe the state, not the reader).

Readers. Each reader owns its mix parameters:
  value    the tensor of the shared head front end (headPremap / headSharedLinear) and of everything else that reads
           the trunk-end squares after the decoder: value, value2, HL-Gauss, uncertainty, moves-left, q-deviation heads
  policy   the square states the move-token decoder reads (cross-attention keys / values, token input gather); only
           built with the decoder. Without the decoder the policy head sits behind the shared head front end and
           there is one reader.

Modes (both EXACTLY the plain net at step 0, by a residual form around x_K):
  static   y = x_K + sum_j a_j * (n_j - x_K),  a = zeros(K-1)
           A learned affine combination over depth (weights 1 - sum a, a_1 .. a_{K-1}; they sum to 1). A softmax over K
           logits cannot equal the last layer exactly at finite logits, and the saturated init that comes close has
           vanishing gradients; here every a_j has a full gradient <dL/dy, n_j - x_K> at step 0 and nothing else is
           zero-initialised behind it. The coefficients are free (not confined to the simplex).
  attn     per square token: query wq(x_K), keys wk(n_1) .. wk(n_{K-1}), wk(x_K) (one small projection width), scores
           q.k / sqrt(d_a) + depth_bias, alpha = softmax over the K depths,
           y = x_K + gate * sum_j alpha_j * (n_j - x_K),  gate = zeros(D)
           (sum_j alpha_j n_j + alpha_K x_K - x_K written without the last term). At step 0 the gate has a full gradient
           (alpha is near uniform, the difference is not zero); wq / wk / depth_bias have gradient exactly 0 at step 0
           because they sit behind the zero gate, and start to train as soon as the gate has moved (their own init is
           the ordinary Linear init, so no product of two zeros).

Every parameter is on the path of the served outputs in train and eval mode alike (no conditional use: nothing for the
DDP reducer to miss), there is no data-dependent control flow, and the ops are Linear / Mul / Add / Softmax over a
static K (ONNX: no new op types).
"""

import torch
import torch.nn as nn

from rms_norm import make_norm

ATTN_DIM = 32   # query / key width of the 'attn' mode


class _StaticReader(nn.Module):
  def __init__(self, num_extra: int):
    super().__init__()
    self.coef = nn.Parameter(torch.zeros(num_extra))

  def forward(self, last, states):
    out = last
    coef = self.coef.to(last.dtype)
    for j, s in enumerate(states):
      out = out + coef[j] * (s - last)
    return out


class _AttnReader(nn.Module):
  def __init__(self, dim: int, num_extra: int):
    super().__init__()
    self.wq = nn.Linear(dim, ATTN_DIM, bias=False)
    self.wk = nn.Linear(dim, ATTN_DIM, bias=False)
    self.depth_bias = nn.Parameter(torch.zeros(num_extra + 1))
    self.gate = nn.Parameter(torch.zeros(dim))

  def forward(self, last, states):
    q = self.wq(last)                                                                     # [B, 64, d_a]
    scores = torch.cat([(q * self.wk(s)).sum(dim=-1, keepdim=True) for s in states]
                       + [(q * self.wk(last)).sum(dim=-1, keepdim=True)], dim=-1)          # [B, 64, K]
    alpha = torch.softmax(scores * (ATTN_DIM ** -0.5) + self.depth_bias.to(scores.dtype), dim=-1)
    ctx = alpha[..., 0:1] * (states[0] - last)
    for j in range(1, len(states)):
      ctx = ctx + alpha[..., j:j + 1] * (states[j] - last)                                # [B, 64, D]
    return last + self.gate.to(last.dtype) * ctx


class HeadDepthMix(nn.Module):
  """mode 'static' | 'attn'; num_layers = K (>= 2); policy_reader: build the decoder-side reader; depth_norms: one norm
  per earlier depth (pre-norm trunks; a post-norm trunk hands over normalised states)."""

  def __init__(self, dim: int, num_layers: int, mode: str, norm_type: str, norm_eps: float, policy_reader: bool,
               depth_norms: bool = True):
    super().__init__()
    assert mode in ('static', 'attn') and num_layers >= 2, (mode, num_layers)
    self.mode, self.K = mode, int(num_layers)
    n = self.K - 1
    self.norms = nn.ModuleList([make_norm(norm_type, dim, eps=norm_eps) for _ in range(n)]) if depth_norms else None
    make = (lambda: _StaticReader(n)) if mode == 'static' else (lambda: _AttnReader(dim, n))
    self.value = make()
    self.policy = make() if policy_reader else None

  def forward(self, last, depth_states):
    """last: the trunk-end state after the final norm [B, 64, D]; depth_states: every collected square state of the
    trunk (the last entry = the trunk output before the final norm). Returns (decoder squares, head squares)."""
    earlier = depth_states[len(depth_states) - self.K:len(depth_states) - 1]
    if self.norms is not None:
      earlier = [norm(s) for norm, s in zip(self.norms, earlier)]
    earlier = [s.to(last.dtype) for s in earlier]
    return (self.policy(last, earlier) if self.policy is not None else last), self.value(last, earlier)
