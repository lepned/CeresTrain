# License Notice

"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.

Ceres is free software distributed under the terms of the GNU General Public License v3.0.
You should have received a copy of the GNU General Public License along with CeresTrain.
If not, see <http://www.gnu.org/licenses/>.
"""

# End of License Notice

import os
import math
import numpy as np

import torch

from einops import einsum, rearrange, repeat
from rms_norm import RMSNorm, make_norm

from activation_functions import Swish, ReLUSquared
from lora import LoRALinear
from egt_edge import edge_gate_bias

# Vis edge-bias B/C gate fusion crossover (see forward): fusing both gate terms
# into one E contraction was measured −11% TRT engine time at C=12 per-layer
# but +6% at C=4 (cat/split overhead exceeds the saved E-read); measured on
# RTX 5090 / TRT 10.16, B=512. Only C=12 and C=4 were measured — C=8 takes the
# fused path by extrapolation. Re-measure if TRT/GPU generation changes.
VIS_GATE_FUSE_MIN_CHANNELS = 8

# Attention-LoRA gate. Reads CERES_LORA_ATTN_RANK_DIV first (specific knob),
# falls back to CERES_LORA_TRANSFORMER_RANK_DIV (legacy unified knob) for
# backward compatibility. Allows attention-only transformer-LoRA experiments
# (combine with CERES_LORA_FFN_RANK_DIV=0 in mlp2_layer.py).
# Optional layer-range gating via CERES_LORA_LAYER_MIN / CERES_LORA_LAYER_MAX
# (inclusive, 0-indexed). Layers outside the range receive no LoRA.
def _maybe_wrap_lora(layer, layer_num=None):
    n_attn  = os.environ.get("CERES_LORA_ATTN_RANK_DIV")
    n_legacy = os.environ.get("CERES_LORA_TRANSFORMER_RANK_DIV", "0")
    n = int((n_attn if n_attn is not None else n_legacy) or "0")
    if n <= 0:
      return layer
    if layer_num is not None:
      lo = os.environ.get("CERES_LORA_LAYER_MIN")
      hi = os.environ.get("CERES_LORA_LAYER_MAX")
      if lo is not None and layer_num < int(lo):
        return layer
      if hi is not None and layer_num > int(hi):
        return layer
    return LoRALinear(layer, n, True)


# Smolgen-LoRA gate. Wraps per-attention sm1/sm2/sm3 (and the shared
# smolgenPrepLayer in ceres_net.py) when CERES_LORA_SMOLGEN_RANK_DIV>0.
# Not subject to LAYER_MIN/MAX gating — smolgen is a network-wide attention
# bias mechanism, restricting it per-layer doesn't have a clean meaning.
from opacity import OpacityBias, between as opacity_between_matrix, opacity_of, prewarm as opacity_prewarm   # the fixed "squares between" geometry


def _maybe_wrap_smolgen_lora(layer):
    n = int(os.environ.get("CERES_LORA_SMOLGEN_RANK_DIV", "0") or "0")
    return LoRALinear(layer, n, True) if n > 0 else layer

class SmolgenPerLayerDelta(torch.nn.Module):
  """Per-layer low-rank zero-init delta added on top of the shared
  smolgenPrepLayer output.

  Variant A of the per-layer mini-smolgen experiment: the shared
  smolgenPrepLayer (the one architectural "concentration" point in the
  otherwise per-layer smolgen pipeline) is kept as-is; each layer additionally
  produces a small low-rank per-head correction `A_l @ B_l^T` from its own
  pre-prep per-head state, which is added to the prep-layer output before
  reshape.

  Zero-init: both W_A and W_B are zero-initialized so the delta is exactly 0
  at step 0 → model is bit-identical to baseline smolgen at init. Deltas grow
  from training signal if and only if per-layer output adaptation is useful;
  otherwise they remain near zero and the model degenerates to baseline.

  Parameters:
    sm_per_head_dim: per-head intermediate dim feeding smolgenPrepLayer
                     (smolgen_intermediate_dim // smolgen_head_divisor).
    num_heads: attention heads (delta is produced per head).
    num_tokens: square count (64 for chess).
    rank: low-rank factorization rank of the [64, 64] per-head delta.
    bottleneck: per-head compression dim before A/B projection.
  """
  def __init__(self, sm_per_head_dim, num_heads, num_tokens=64, rank=4, bottleneck=32):
    super().__init__()
    self.num_heads = num_heads
    self.num_tokens = num_tokens
    self.rank = rank
    # Per-head compression (weights shared across heads, applied to each
    # head's intermediate state independently).
    self.W_compress = torch.nn.Linear(sm_per_head_dim, bottleneck, bias=False)
    self.W_A = torch.nn.Linear(bottleneck, num_tokens * rank, bias=False)
    self.W_B = torch.nn.Linear(bottleneck, num_tokens * rank, bias=False)
    # LoRA-style init: zero-init only W_B; leave W_A and W_compress at
    # standard init. delta = (W_A·h) @ (W_B·h)^T = ... @ 0 = 0 at step 0
    # (bit-identical to baseline), but gradient flows: dL/dW_B is non-zero
    # because W_A is non-zero. Once W_B starts to move, W_A also receives
    # non-zero gradient. Double zero-init creates a dead-unit (neither
    # receives gradient) — that bug was caught by the post-train diagnostic
    # showing exact zeros on both matrices across all layers.
    torch.nn.init.xavier_uniform_(self.W_compress.weight)
    torch.nn.init.xavier_uniform_(self.W_A.weight)
    torch.nn.init.zeros_(self.W_B.weight)

  def forward(self, smolgen_per_head_state):
    # smolgen_per_head_state: [B, num_heads, sm_per_head_dim]
    h = self.W_compress(smolgen_per_head_state)                              # [B, H, bottleneck]
    A = self.W_A(h).reshape(-1, self.num_heads, self.num_tokens, self.rank)  # [B, H, T, r]
    B = self.W_B(h).reshape(-1, self.num_heads, self.num_tokens, self.rank)  # [B, H, T, r]
    delta = torch.matmul(A, B.transpose(-1, -2))                             # [B, H, T, T]
    return delta


class LinearWrapper:
  def __init__(self, linear_layer):
    self._layer = linear_layer

  @property
  def linear(self):
    return self._layer


class ParameterWrapper:
  def __init__(self, parameter):
    self._parameter = parameter

  @property
  def parameter(self):
    return self._parameter


class SinkSoftmax(torch.nn.Module):
  """Softmax over the last dim with one extra constant-0 logit appended and
  dropped after normalisation ("softmax-off-by-one"). Rows sum to <= 1, so a
  head can put its mass on nothing. Concat + slice only: TRT/ONNX-trivial."""

  def forward(self, scores):
    _z = torch.zeros_like(scores[..., :1])
    return torch.softmax(torch.cat([scores, _z], dim=-1), dim=-1)[..., :-1]


class Softpick(torch.nn.Module):
  """Rectified softmax (Softpick, arXiv 2504.20966): ReLU(e^x - 1) / (sum_j |e^x_j - 1| + eps) over the last dim.
  Stable form: numerator and denominator scaled by e^-m with m = max(rowmax, 0) (detached), so every exp is <= 1:
  ReLU(e^(x-m) - e^-m) / (sum |e^(x-m) - e^-m| + eps e^-m). Outputs lie in [0, 1], rows sum to <= 1; a row whose
  logits are all <= 0 is all zero (the head attends nowhere). Computed in fp32."""

  def __init__(self, eps: float = 1e-6):
    super().__init__()
    self.eps = eps

  def forward(self, scores):
    x = scores.float()
    m = x.amax(dim=-1, keepdim=True).clamp(min=0.0).detach()
    em = torch.exp(-m)
    d = torch.exp(x - m) - em
    out = torch.relu(d) / (d.abs().sum(dim=-1, keepdim=True) + self.eps * em)
    return out.to(scores.dtype)


class DotProductAttention(torch.nn.Module):
  """
  Implements (scaled) Dot Product Attention.

  Parameters:
      num_attention_heads (int): Number of attention heads in the module.
      kv_channels (int): Number of channels (dimensions) in each key and value vector.
      norm_type (str): Type of normalization to apply within the attention mechanism.
      layernorm_eps (float): Epsilon value for layer normalization to prevent division by zero.
      attention_multiplier (int, optional): Scaling factor for attention scores. Defaults to 1.
      smolgen_per_square_dim (int, optional): Dimensionality for Smolgen per-square processing. Defaults to 0.
      smolgen_intermediate_dim (int, optional): Intermediate dimensionality for Smolgen processing. Defaults to 0.
      smolgenPrepLayer: Optional layer for preprocessing in the Smolgen context.
  """
  def __init__(self, num_tokens_q : int, num_tokens_kv : int,
               num_attention_heads: int, kv_channels: int, norm_type : str, 
               layernorm_eps : float, 
               use_qkv : bool = True,
               softcap_cutoff : float = 0, 
               use_qk_norm : bool = False,
               attention_multiplier : int = 1,
               smolgen_per_square_dim : int = 0, smolgen_intermediate_dim : int = 0,
               smolgen_head_divisor : int = 1, smolgenPrepLayer = None,
               smolgen_activation_type : str = 'None',
               smolgen_delta_rank : int = 0,
               use_rpe : bool = False,
               use_rpe_v : bool = True,
               rpe_factor_shared  = None,
               use_nonlinear_attention: bool = False,
               use_rope : bool = False,
               test : bool = False,
               layer_num : int = None,
               rope_learnable : bool = False,
               rope_init : str = 'stratified', rope_freq_min : float = 1.0 / 16.0, rope_freq_max : float = 1.5707963267948966,
               use_diff_attention : bool = False,
               vis_gate_channels : int = 0,
               vis_gate_mode : str = 'qk',
               graph_route_channels : int = 0,
               softmin_heads : int = 0,
               softmax_agg_heads : int = 0,
               use_head_logit_temp : bool = False,
               attention_norm : str = 'softmax',
               smol_basis_k : int = 0, smol_basis_bank = None,
               smol_static_mode : int = 0, smol_static_bank = None, smol_rel_bins = None,
               gqa_kv_heads : int = 0, gqa_qk_dim : int = 0, gqa_v_dim : int = 0,
               qkv_bias : bool = False, qk_norm_eps : float = 1e-6,
               qk_norm_learnable_scale : bool = True,
               smolgen_opacity : float = 0.0,
               attn_opacity : float = 0.0, attn_opacity_query_gate : bool = False,
               attn_opacity_one_blocker : bool = False, attn_opacity_zero_start : bool = False,
               attn_opacity_head_divisor : int = 1, attn_opacity_reuse : bool = False,
               rpe_query_only : bool = False) -> None:
    super().__init__()

    self.num_tokens_q = num_tokens_q
    self.num_tokens_kv = num_tokens_kv
    self.num_heads = num_attention_heads
    self.attention_multiplier = attention_multiplier
    self.d_model = num_attention_heads * kv_channels
    self.d_output = num_attention_heads * kv_channels
    self.d_k = kv_channels
    # GROUPED-QUERY ATTENTION with its own query/key width (config AttnKVHeads / AttnQKDims / AttnValueDim,
    # 2026-11-26; after W. Gong's "Fry"): num_heads QUERY heads share kv_heads KEY/VALUE heads (query head h reads
    # key/value head h // (num_heads / kv_heads)); queries and keys are qk_width wide per head, values v_width,
    # independently. Separate q_proj / k_proj / v_proj Linears replace the fused `qkv` (each is its own matrix for
    # Muon). qk_width is also what the logit scale 1 / sqrt(.) and the QK-norm use. Off (all three 0): the module is
    # exactly its earlier self.
    self.gqa = bool(gqa_kv_heads or gqa_qk_dim or gqa_v_dim)
    self.kv_heads = int(gqa_kv_heads) or num_attention_heads
    self.qk_width = (int(gqa_qk_dim) or kv_channels * attention_multiplier) if self.gqa else kv_channels * attention_multiplier
    self.v_width = (int(gqa_v_dim) or kv_channels) if self.gqa else kv_channels * attention_multiplier
    self.d_hcat = num_attention_heads * self.v_width if self.gqa else self.d_output * attention_multiplier
    self.qk_div = math.sqrt(self.qk_width)     # the logit divisor sqrt(per-head q/k width)
    # SINK LOGIT (2026-09-02, config AttentionSinkLogit -> CERES_ATTENTION_SINK_LOGIT):
    # every softmax row gets one extra constant-0 logit that is dropped after
    # normalisation ("softmax-off-by-one"), so a head can attend NOWHERE for
    # free. Motivation (Kovax anatomy): ~1/3 of each block's attention output
    # is the same vector for all 64 squares and 8-16 head-slots per net act as
    # pure pooling sinks. Zero parameters; rows no longer sum to 1. Applies to
    # every softmax site in this module (standard + both diff-attention maps).
    self.use_sink_logit = int(os.environ.get('CERES_ATTENTION_SINK_LOGIT', '0') or 0) > 0
    self.softmax = SinkSoftmax() if self.use_sink_logit else torch.nn.Softmax(-1)
    self.attention_norm = attention_norm
    assert attention_norm in ('softmax', 'softpick'), f'bad attention_norm {attention_norm!r}'
    if attention_norm == 'softpick':
      assert not self.use_sink_logit, 'AttentionNorm softpick + AttentionSinkLogit: both are attend-nowhere mechanisms, pick one'
      assert not use_diff_attention, 'AttentionNorm softpick + DiffAttention unsupported'
      assert softmin_heads == 0 and softmax_agg_heads == 0, 'AttentionNorm softpick + SoftMin/SoftMaxAgg heads unsupported'
      self.softmax = Softpick()
      if not layer_num:
        print('[dot_product_attention] ATTENTION NORM softpick: ReLU(e^x-1)/(sum|e^x-1|+eps), rows sum <= 1')
    if self.use_sink_logit and not layer_num:
      print('[dot_product_attention] ATTENTION SINK LOGIT enabled: +1 constant-0 logit per softmax row, '
            'dropped after normalisation (rows sum <= 1); zero params')
    self.smolgen_head_divisor = smolgen_head_divisor
    self.test = test    
    self.use_qkv = use_qkv
    # SMOLBASIS: banken (delt, registrert i ceres_net) gjemmes i tuple saa den
    # ikke re-registreres per lag; per-lags koeffisient-linear er zero-init =>
    # smolgen-biaset er eksakt 0 ved step 0 (banken selv er randn — signalvei).
    self.smol_static_mode = int(smol_static_mode or 0)
    if self.smol_static_mode > 0 and smol_static_bank is not None:
      self._smol_static_ref = (smol_static_bank, smol_rel_bins)
    self.smol_basis_k = int(smol_basis_k or 0)
    if self.smol_basis_k > 0 and smol_basis_bank is not None:
      self._smol_basis_bank_ref = (smol_basis_bank,)
      self.smol_coeff_ln = make_norm(norm_type, kv_channels * num_attention_heads, eps=layernorm_eps)
      self.smol_coeff = torch.nn.Linear(kv_channels * num_attention_heads, num_attention_heads * self.smol_basis_k)
      torch.nn.init.zeros_(self.smol_coeff.weight)
      torch.nn.init.zeros_(self.smol_coeff.bias)
    self.use_smolgen = (smolgenPrepLayer is not None
                        or (self.smol_basis_k > 0 and smol_basis_bank is not None)
                        or (self.smol_static_mode > 0 and smol_static_bank is not None))    
    self.use_rpe = use_rpe
    self.rpe_query_only = bool(rpe_query_only)
    assert use_rpe or not rpe_query_only, 'RPEQueryOnly needs UseRPE'
    self.use_rpe_v = use_rpe_v
    # AttnOpacity (opacity.py): the opacity bias without a smolgen; attn_opacity = AttnOpacityScale (0 = off)
    # AttnOpacityEvery: the net's forward hands every trunk layer one list `opacity_carry` (local to that forward, no
    # module state); a layer that computes a bias stores it there, a layer with attn_opacity_reuse adds the latest
    # stored one instead of computing its own.
    self.attn_opacity = None
    self.opacity_reuse = bool(attn_opacity_reuse)
    if attn_opacity and not self.opacity_reuse:
      assert num_tokens_q == num_tokens_kv == 64, 'AttnOpacity: 64 square tokens'
      assert not smolgen_opacity, 'AttnOpacity + SmolgenOpacity: one opacity bias per attention'
      self.attn_opacity = OpacityBias(self.d_model, num_attention_heads, float(attn_opacity),
                                      query_gate=attn_opacity_query_gate, one_blocker=attn_opacity_one_blocker,
                                      zero_start=attn_opacity_zero_start, head_divisor=attn_opacity_head_divisor)
      if not layer_num:
        print(f'[dot_product_attention] ATTN OPACITY: {self.d_model} -> {self.attn_opacity.proj.out_features} per square; '
              f'logit -= {float(attn_opacity):g} * opacity summed over the squares between; query gate '
              f'{"ON" if attn_opacity_query_gate else "off"}; one-blocker channel {"ON" if attn_opacity_one_blocker else "off"}'
              + ('; ZERO START (per-head gain 0)' if attn_opacity_zero_start else ''))
    self.use_rope = use_rope
    self.use_nonlinear_attention = use_nonlinear_attention
    self.use_qk_norm = use_qk_norm
    self.softcap_cutoff = softcap_cutoff
    self.layer_num = layer_num

    # smolgen + RoPE coexistence allowed: RoPE rotates Q/K before scores;
    # smolgen adds learned bias to scores after. Compose cleanly (verified 2026-05-22).

    self.rope_learnable = bool(rope_learnable) and self.use_rope
    if self.rope_learnable:
      # KataGo-style learnable 2D RoPE: per-head, per-pair (omega_x, omega_y), own spectrum
      # per layer; tables rebuilt from the parameter each forward (see rope.LearnableRope2D).
      from rope import LearnableRope2D
      self.rope = LearnableRope2D(num_attention_heads, kv_channels * attention_multiplier, layer_num=layer_num or 0,
                                  init=rope_init, freq_min=rope_freq_min, freq_max=rope_freq_max)
    elif self.use_rope:
      from rope import precompute_rope_freqs
      d_per_head = kv_channels * attention_multiplier
      cos_table, sin_table = precompute_rope_freqs(d_per_head)
      # buffers, not parameters: move with module to GPU but no gradients
      self.register_buffer('rope_cos', cos_table, persistent=False)
      self.register_buffer('rope_sin', sin_table, persistent=False)
    
    if self.use_smolgen:
      if (smolgen_activation_type == 'None'):
        self.smolgen_activation_fn = torch.nn.Identity()
      elif (smolgen_activation_type == 'ReLU'):
        self.smolgen_activation_fn = torch.nn.ReLU()
      elif (smolgen_activation_type == 'ReLUSquared'):
        self.smolgen_activation_fn = ReLUSquared()
      elif (smolgen_activation_type == 'Swish'):
        self.smolgen_activation_fn = Swish()
      elif (smolgen_activation_type == 'SwiGLU'):
        self.smolgen_activation_fn = torch.nn.SiLU() # First of SwiGLU here
      else:
        raise Exception('Unknown activation type', smolgen_activation_type)


    # Implementations often but not always use no bias
    USE_BIAS = False

    if not self.use_qkv:
      assert self.use_smolgen, "smolgen must be used when not use_qkv"
      assert not self.use_nonlinear_attention, "nonlinear_attention not allowed when not use_qkv"

    # Fused Q, K, and V linear projection for improved efficiency.
    # DiffAttention V2 (Microsoft Apr 2026): doubles Q (Q1, Q2 split) while KV
    # stays single — produces two attention maps, subtracts with per-token
    # sigmoid(lambda) gate to cancel attention noise.
    self.use_diff_attention = use_diff_attention
    if not use_qkv:
      # Runde-3-guards (2026-08-29): V-only-modusen har Q=K=None — disse
      # kombinasjonene dereferer dem paa foerste forward.
      assert not use_qk_norm and not use_rope and vis_gate_channels == 0           and graph_route_channels == 0,           'use_qkv=False stoetter ikke qk-norm/rope/vis-gates/graph-route (Q/K er None)'
    if self.use_diff_attention:
      assert self.use_qkv, "DiffAttention requires use_qkv"
      # Fixed RoPE stays refused with every Diff mode. LEARNABLE RoPE is allowed with the
      # single-Q-tensor modes 3 (half-dim) and 4: the rotation is applied before the split, and
      # a learnable pair carries both (omega_x, omega_y) itself, so splitting the pairs between
      # the two maps loses no geometry (review 2026-09-30, finding 6).
      assert not use_rope or (rope_learnable and int(use_diff_attention) in (3, 4)), (
           'DiffAttention + RoPE unsupported: V2/nonlinear crashes on the Q-tuple, and half-dim would '
           'silently split FIXED RoPE file/rank geometry across the two maps (guard 2026-08-28); '
           'only RoPELearnable with UseDiffAttention 3 or 4 is allowed')
      assert not use_head_logit_temp, ('DiffAttention + UseHeadLogitTemp unsupported: temp is only applied in '
           'the standard path (param would be dead weight). (guard 2026-08-28)')
      # Runde-3-guards (2026-08-29): LSE-aggregering og graph-route finnes kun i
      # standardstien — kombinert med diff ville params staa utrente mens nettet
      # stille trener som plain-head. Vis-gates krasjer paa Q-tupelen i V2/nonlinear.
      assert softmin_heads == 0 and softmax_agg_heads == 0,           'DiffAttention + SoftMin/SoftMaxAgg heads unsupported: LSE-aggregeringen finnes ikke i diff-stiene'
      assert graph_route_channels == 0,           'DiffAttention + UseGraphRouteHeads unsupported: blendingen finnes ikke i diff-stiene'
      assert vis_gate_channels == 0,           'DiffAttention + vis edge gates unsupported (Q er tuple i V2/nonlinear-stiene)'
      assert attention_multiplier == 1,           'DiffAttention + AttentionMultiplier > 1 unsupported: diff-stienes skalering bruker sqrt(d_k) (runde-4-guard)'
      assert not use_rpe,           ('DiffAttention + RPE unsupported: sdp_diff never receives Q_rpe/K_rpe, so RPE '
           'would be SILENTLY dropped while its parameters still exist (unused). Set '
           'UseRPE false for diff arms, or extend sdp_diff first. (guard 2026-08-26)')
      # HALF-DIM-variant (UseDiffAttention: 3, 2026-08-26): PAPIRETS design —
      # standard 3-veis qkv; Q og K splittes per hode i to halvdeler ETTER
      # qk-norm, to kart aa halv dim => score-flops-PARITET med base og ingen
      # ekstra qkv-params. Arver ++-komponentene (lambda-plan + norm).
      # SMOLGEN-REFERANSE (UseDiffAttention: 4, 2026-08-27): kart 2 er IKKE et
      # Q2K-kart men softmax over selve smolgen-biasen — det posisjonsbetingede
      # prioret "dit man ser fra strukturen alene". attn = softmax(QK+smolgen)
      # - lambda*softmax(smolgen): subtraherer prior-massen, innholdsdrevet
      # oppmerksomhet staar igjen. INGEN ekstra projeksjoner (qkv=3), kun en
      # ekstra softmax paa eksisterende tensor => billigste diff-variant.
      self.diff_smolref = int(use_diff_attention) == 4
      self.diff_halfdim = int(use_diff_attention) == 3
      if self.diff_halfdim or self.diff_smolref:
        assert not use_nonlinear_attention, 'half-dim/smolref-diff stoetter kun linear QKV-sti'
        assert self.diff_smolref or (self.d_k * self.attention_multiplier) % 2 == 0, 'per-hode-dim maa vaere partall for half-dim diff'
        self.qkv_multiplier = 3
      else:
        self.qkv_multiplier = 4  # Q1, Q2, K, V (works in both linear and nonlinear QKV paths)
    else:
      self.qkv_multiplier = 3 if self.use_qkv else 1 # only contains V if not using QKV
    if self.gqa:
      assert num_attention_heads % self.kv_heads == 0, f'AttnKVHeads {self.kv_heads} must divide NumHeads {num_attention_heads}'
      assert (self.use_qkv and use_qk_norm and not use_nonlinear_attention and not use_diff_attention and attention_multiplier == 1
              and not use_rpe and not use_rope and vis_gate_channels == 0 and graph_route_channels == 0
              and softmin_heads == 0 and softmax_agg_heads == 0 and not use_head_logit_temp
              and int(os.environ.get('CERES_GATED_ATTENTION_OUTPUT', '0') or 0) == 0),         ('grouped-query / narrow-QK attention: plain QKV attention with UseQKNorm only (no nonlinear / diff attention, '
         'AttentionMultiplier 1, no RPE / RoPE / vis gates / graph-route / soft-agg heads / head temperature / gated output)')
      self.qkv = None            # readers of the fused projection (exports, per-head Muon, edge readback) fail loudly
      self.q_proj = torch.nn.Linear(self.d_model, num_attention_heads * self.qk_width, bias=bool(qkv_bias))
      self.k_proj = torch.nn.Linear(self.d_model, self.kv_heads * self.qk_width, bias=bool(qkv_bias))
      self.v_proj = torch.nn.Linear(self.d_model, self.kv_heads * self.v_width, bias=bool(qkv_bias))
    else:
      assert not qkv_bias, 'AttnQKVBias: grouped-query / narrow-QK attention only (the fused qkv keeps its historical no-bias form)'
      self.qkv = _maybe_wrap_lora(torch.nn.Linear(self.d_model, self.qkv_multiplier * self.d_model * self.attention_multiplier, bias = True if self.use_nonlinear_attention else USE_BIAS), self.layer_num)
    if self.use_diff_attention:
      # Per-token per-head lambda gate. Sigmoid output gives lambda in [0,1].
      # Bias init -2.2 → sigmoid ≈ 0.1 at start → small differential subtraction
      # initially (~pure attn1), training can grow lambda as the noise-cancellation
      # signal becomes useful. Zero-init weight keeps lambda input-independent at
      # init, layer-dependent via the bias only.
      self.lambda_proj = torch.nn.Linear(self.d_model, num_attention_heads, bias=True)
      torch.nn.init.zeros_(self.lambda_proj.weight)
      torch.nn.init.constant_(self.lambda_proj.bias, -2.2)
      # DIFF++ (2026-08-26, UseDiffAttention >= 2): de to komponentene fra
      # originalpapiret (2410.05258) som V2 mangler — (a) lambda-init-PLAN per
      # lag (0.2 -> 0.76 med dybden; papirets 0.8-0.6*exp(-0.3 l)) i stedet for
      # flat 0.1, (b) per-hode RMSNorm paa den kombinerte differansen skalert
      # med (1-lambda_init) (papirets GroupNorm — rapportert viktig for
      # stabilitet og gevinst). Delt K beholdes fra V2.
      self.diff_pp = int(use_diff_attention) >= 2
      if self.diff_pp:
        _l = self.layer_num if self.layer_num is not None else 0
        _p = 0.8 - 0.6 * math.exp(-0.3 * _l)
        torch.nn.init.constant_(self.lambda_proj.bias, math.log(_p / (1.0 - _p)))
        self.diff_norm = RMSNorm(self.d_k * self.attention_multiplier)  # HUS-norm, IKKE nn.RMSNorm: fused aten-op mangler ONNX-oversettelse og TRT kjoerer den i ren FP16 (se rms_norm.py)
        self.diff_norm_scale = 1.0 - _p
        if not self.layer_num:
          print(f'[dot_product_attention] DIFF++ enabled: lambda-init-plan per lag (l0 p=0.2 -> l9 p~0.76) '
                f'+ per-hode RMSNorm * (1-lambda_init) paa differansen')
    if self.gqa:
      self.W_h = torch.nn.Linear(self.d_hcat, self.d_output)
    else:
      self.W_h = _maybe_wrap_lora(torch.nn.Linear(self.d_model * self.attention_multiplier, self.d_output), self.layer_num)

    # Gated attention output (Kimi K3 "Gated MLA" / Qwen gated-attention family).
    # Env-gated: CERES_GATED_ATTENTION_OUTPUT=1 (default 0 = exactly current behavior).
    # Elementwise sigmoid gate computed from the attention INPUT, applied to the
    # concatenated head outputs before W_h. Softmax forces every head to put its
    # mass somewhere on every square; ungated heads therefore inject noise into the
    # residual stream on positions where they have nothing to say. The gate gives
    # each channel an explicit learned "stay silent here" option.
    # Init: zero weight + bias 4.0 -> gate = sigmoid(4) ~ 0.982 everywhere at step 0,
    # i.e. a near-identity, input-independent start (same pattern as lambda_proj);
    # channels close only where gradients ask for it.
    self.use_gated_attn_out = int(os.environ.get('CERES_GATED_ATTENTION_OUTPUT', '0') or 0) > 0
    self.gated_attn_out_headwise = int(os.environ.get('CERES_GATED_ATTENTION_OUTPUT_HEADWISE', '0') or 0) > 0
    if self.gated_attn_out_headwise and not self.use_gated_attn_out:
      raise ValueError('GatedAttentionOutputHeadwise requires GatedAttentionOutput (would be a silent no-op)')
    if self.use_gated_attn_out:
      # Bias init (config GatedAttentionOutputBiasInit, bridged to env): 4.0 keeps
      # the historical near-identity start; 0.0 is the Qwen/NeurIPS-25 form where
      # the gate starts at 0.5 and query-dependent sparsity (sink removal) can
      # emerge — the mechanism the paper credits for the gain and the higher-LR
      # tolerance. Zero weight either way (input-independent at step 0).
      _gate_bias = float(os.environ.get('CERES_GATED_ATTENTION_OUTPUT_BIAS', '4.0') or 4.0)
      # Headwise (config GatedAttentionOutputHeadwise, 2026-10-08): one gate per (square, head), applied to the head
      # output before the concat (like the EGT row-scale door) -- d_model x H params instead of d_model x d_model.
      _gate_out = self.num_heads if self.gated_attn_out_headwise else self.d_model * self.attention_multiplier
      self.attn_out_gate = torch.nn.Linear(self.d_model, _gate_out, bias=True)
      torch.nn.init.zeros_(self.attn_out_gate.weight)
      torch.nn.init.constant_(self.attn_out_gate.bias, _gate_bias)
      if not self.layer_num:  # print once (layer 0 or None), not per layer
        print(f'[dot_product_attention] GATED ATTENTION OUTPUT enabled: '
              f'{"headwise" if self.gated_attn_out_headwise else "elementwise"} sigmoid gate [{self.d_model} -> {_gate_out}] per layer, '
              f'zero-init weight / bias {_gate_bias} (gate~{1/(1+__import__("math").exp(-_gate_bias)):.3f} at step 0)')

    # Visibility edge-bias B/C content gates (Kovax visibility program,
    # VISIBILITY_PROGRAM.md sec. 4/16): per-layer, per-head LINEAR readout of
    # this layer's own Q (form B, query-gated) and/or K (form C, key-gated)
    # per-head content, contracted against the shared pairwise edge channels
    # E[b, q, k, c] and ADDED to the attention logits alongside the
    # content-free per-layer projection (form A) that lives in ceres_net:
    #   B: logits[h,q,k] += sum_c (Q[h,q,:] . gate_q[h,c,:]) * E[q,k,c]
    #   C: logits[h,q,k] += sum_c (K[h,k,:] . gate_k[h,c,:]) * E[q,k,c]
    # Zero-init => exact step-0 no-op; the terms are LINEAR in the gate params
    # so gradient flows from step 1 (no zero-times-zero trap — that only
    # afflicts the refuted multiplicative B*C form, which is deliberately not
    # implemented; B+C reached the same ceiling at half the complexity).
    # Gates read Q/K after qk_norm but BEFORE RoPE rotation (content, not
    # position, is what the gate is meant to condition on).
    self.vis_gate_channels = vis_gate_channels
    self.attack_gate_q = None
    self.attack_gate_k = None
    if vis_gate_channels > 0:
      assert self.use_qkv, 'vis edge gates require use_qkv'
      assert not use_diff_attention, 'vis edge gates unsupported with DiffAttention (Q is a tuple)'
      assert vis_gate_mode in ('q', 'k', 'qk'), f'bad vis_gate_mode: {vis_gate_mode}'
      # The raw-E gate formulations in forward contract with matmul batch dims
      # (B, Nq) resp. (B, Nk) against the SAME square E — self-attention only.
      assert num_tokens_q == num_tokens_kv, \
          'vis edge gates require num_tokens_q == num_tokens_kv (square E)'
      _dkm = self.d_k * self.attention_multiplier
      if 'q' in vis_gate_mode:
        self.attack_gate_q = torch.nn.Parameter(torch.zeros(self.num_heads, vis_gate_channels, _dkm))
      if 'k' in vis_gate_mode:
        self.attack_gate_k = torch.nn.Parameter(torch.zeros(self.num_heads, vis_gate_channels, _dkm))
        # out<->in channel swap: lets the C-term contract gate_k against the
        # raw shared E (see forward). The permutation and the emission-order
        # invariant it depends on are owned and construction-verified by
        # VisibilityChannels.
        from chess_geometry import VisibilityChannels
        self.register_buffer('vis_gate_swap_idx',
                             VisibilityChannels.out_in_swap_index(vis_gate_channels),
                             persistent=False)

    # Graph-route heads (2026-08 tactical program): per-head gated blend of the
    # softmax attention map with an EXACT row-stochastic routing matrix built
    # from the shared visibility edge channels E:
    #   A_hard[h] = rownorm( sum_c relu(w[h,c]) * E[:, :, c]  +  eps * I )
    #   A[h]      = A_soft[h] + tanh(g[h]) * (A_hard[h] - A_soft[h])
    # This upgrades the edge channels from a logit BIAS (which must out-shout
    # content scores inside softmax) to GUARANTEED routing: with the gate
    # open, information provably flows along attack/vis edges each layer, and
    # stacking layers gives exact multi-hop propagation over the attack graph
    # (exchange chains, coverage nets). Gate is tanh of a ZERO-INIT raw scalar
    # per head: exact step-0 no-op (the TSB/GTAB/vis convention) with full
    # gradient at init; the blend coefficient is sign-free during training
    # (negative = route AWAY from edges, the DiffAttention precedent for
    # signed attention). For gate in [0, 1] the blend stays row-stochastic.
    # relu on the mixture keeps A_hard nonnegative; the eps self-loop keeps
    # rows of empty squares well-defined. Post-softmax => no interaction with
    # QK-clip (which monitors pre-softmax logits) and composes with smolgen/
    # RPE/vis biases unchanged. Export: matmul/relu/tanh/div only.
    # NB LoRA-style two-phase start: dL/dw is ~0 while the gate is ~0, so the
    # gate moves first and w follows — the SmolgenPerLayerDelta pattern, not
    # a dead unit (the gate's own gradient is nonzero from step 1).
    self.graph_route_channels = graph_route_channels
    if graph_route_channels > 0:
      assert not use_diff_attention, 'graph-route heads unsupported with DiffAttention'
      self.graph_route_w = torch.nn.Parameter(
          torch.full((self.num_heads, graph_route_channels), 1.0 / graph_route_channels))
      self.graph_route_gate = torch.nn.Parameter(torch.zeros(self.num_heads))
      self.register_buffer('graph_route_eye', torch.eye(num_tokens_q), persistent=False)
      if not self.layer_num:
        print(f'[dot_product_attention] GRAPH-ROUTE HEADS enabled: {self.num_heads} gated '
              f'heads/layer over {graph_route_channels} edge channels, tanh gate zero-init (exact step-0 no-op)')

    # Soft-min ("AND-logic") value aggregation (2026-08 tactical program).
    # Coverage/safety facts are universally quantified — "no defender reaches
    # h7", "every flight square is covered" — and the softmax aggregation
    # H = A @ V can only express weighted ORs (means) over the attended set.
    # The measured check/flight value gain was exactly a HAND-CODED such AND
    # (flight = coverage closure of the enemy king's neighborhood); soft-min
    # heads make the AND learnable and motif-general instead. The FIRST
    # `softmin_heads` heads aggregate V with an attention-weighted soft
    # minimum in place of the weighted mean:
    #   H[i,c] = -(1/tau) * log( sum_j A[i,j] * exp(-tau * V[j,c]) )
    # Same A @ V' matmul as standard aggregation with exp before / log after,
    # so serving cost is ~0 (unlike the vis qk gates' E contraction). tau is
    # per-head learnable (log-parameterized, init tau=1): tau->0 recovers the
    # weighted mean exactly, tau->inf approaches the hard min over the
    # attention support, so each head interpolates mean<->min as training
    # asks. LSE max-shift for stability; computed in fp32 (tiny: k x 64 x d_k).
    # NOT a zero-init no-op: aggregation differs from step 0, so this is an
    # ARCH key (like NormType) — no resume fresh-init path, and strict load
    # correctly refuses warm starts across a SoftMinHeads config change.
    # Signed-tau generalization (T1.1): soft-min detects universally
    # quantified failures; the dual soft-MAX detects existential threats
    # ("SOME piece attacks h7" — one attacker suffices, the mean dilutes it).
    # Identical formula with tau < 0: heads [softmin_heads,
    # softmin_heads+softmax_agg_heads) use tau = -exp(log_tau), init -1.
    # Same ARCH-key semantics as SoftMinHeads (not a zero-init no-op).
    self.softmin_heads = softmin_heads
    self.softmax_agg_heads = softmax_agg_heads
    # NBTValueResidual / NBTHeadMix (enabled after construction by ceres_net, see enable_value_residual / enable_head_mix)
    self.value_residual = False
    self.vr_first = False
    self.head_mix = None
    self.head_mix_c = 0
    if softmin_heads > 0 or softmax_agg_heads > 0:
      assert not use_diff_attention, \
          'soft-agg heads unsupported with DiffAttention (differential A can be negative — log undefined)'
      assert graph_route_channels == 0, \
          ('soft-agg heads unsupported with graph-route heads: the route blend '
           'A + tanh(g)*(A_hard - A) can produce NEGATIVE attention entries for '
           'tanh(g) < 0, and the soft-agg log of an A-weighted sum silently NaNs on them')
      assert softmin_heads >= 0 and softmax_agg_heads >= 0 and \
          0 < softmin_heads + softmax_agg_heads <= self.num_heads, \
          (f'SoftMinHeads+SoftMaxAggHeads must total 1..{self.num_heads}, '
           f'got {softmin_heads}+{softmax_agg_heads}')
      if softmin_heads > 0:
        self.softmin_log_tau = torch.nn.Parameter(torch.zeros(softmin_heads))
      if softmax_agg_heads > 0:
        self.softmax_log_tau = torch.nn.Parameter(torch.zeros(softmax_agg_heads))
      if not self.layer_num:
        print(f'[dot_product_attention] SOFT-AGG HEADS enabled: {softmin_heads} soft-min '
              f'+ {softmax_agg_heads} soft-max of {self.num_heads} heads '
              f'(learnable per-head tau, init +1.0 / -1.0)')

    # Per-head logit temperature (2026-08 tactics toolbox T4.1): learnable
    # multiplicative sharpness on the fully-assembled pre-softmax logits.
    # Tactical attention must COMMIT (near-argmax routing); general attention
    # must blend — one global 1/sqrt(d_k) cannot serve both. temp =
    # exp(log_temp), init log 0 => temp 1 => EXACT step-0 bit-identity with
    # the baseline (unlike the soft-agg heads this IS a zero-effect init).
    # Applied BEFORE the QK-clip monitor stash, so QKClipTau sees the true
    # effective logits. ⚠ CAVEAT (review 2026-08-20 #8): the clip answers by
    # shrinking W_q/W_k only, while temp also scales the ADDITIVE bias terms
    # (smolgen/RPE/vis) the clip cannot touch — a persistently hot temp can
    # squeeze content attention toward the bias-only solution while the clip
    # counter looks healthy. Mechanism is parked (pht verdict); if revived,
    # consider clipping on the pre-temp content term instead.
    self.use_head_logit_temp = use_head_logit_temp
    if use_head_logit_temp:
      self.head_logit_temp = torch.nn.Parameter(torch.zeros(self.num_heads))
      if not self.layer_num:
        print(f'[dot_product_attention] PER-HEAD LOGIT TEMP enabled: {self.num_heads} heads/layer, '
              f'temp=exp(log_temp) init 1.0 (exact step-0 no-op), clamp exp(±2)')

    if self.use_nonlinear_attention:
      self.qkvLN = make_norm(norm_type, self.d_model * self.attention_multiplier)
      self.q2 = _maybe_wrap_lora(torch.nn.Linear(self.d_model * self.attention_multiplier, self.d_model * self.attention_multiplier, bias=USE_BIAS), self.layer_num)
      self.k2 = _maybe_wrap_lora(torch.nn.Linear(self.d_model * self.attention_multiplier, self.d_model * self.attention_multiplier, bias=USE_BIAS), self.layer_num)
      self.v2 = _maybe_wrap_lora(torch.nn.Linear(self.d_model * self.attention_multiplier, self.d_model * self.attention_multiplier, bias=USE_BIAS), self.layer_num)
      if self.use_diff_attention:
        # Second Q projection for the differential head, mirrors q2.
        self.q2b = _maybe_wrap_lora(torch.nn.Linear(self.d_model * self.attention_multiplier, self.d_model * self.attention_multiplier, bias=USE_BIAS), self.layer_num)

    # qk_norm_learnable_scale False (config QKNormLearnableScale, 2026-12-04): qLN / kLN without a learnable gain
    # (RMSNorm with `scale` as a buffer of ones; same eps and same forward at initialisation as the learnable form).
    self.qk_norm_learnable_scale = bool(qk_norm_learnable_scale)
    assert self.qk_norm_learnable_scale or (use_qk_norm and norm_type == 'RMSNorm'),         'qk_norm_learnable_scale False needs use_qk_norm and norm_type RMSNorm'
    if self.use_qk_norm:
      # extra layernorm for enahnced training stability
      if self.gqa:
        # per-head norm over the qk_width channels; one gain vector shared by all heads (as the plain form)
        _qk_norm_args = (self.qk_width, qk_norm_eps)
      else:
        _qk_norm_args = (self.d_k * self.attention_multiplier, 1e-6)   # (make_norm's default eps, as before)
      if self.qk_norm_learnable_scale:
        self.qLN = make_norm(norm_type, _qk_norm_args[0], eps=_qk_norm_args[1])
        self.kLN = make_norm(norm_type, _qk_norm_args[0], eps=_qk_norm_args[1])
      else:
        self.qLN = RMSNorm(_qk_norm_args[0], eps=_qk_norm_args[1], learnable_scale=False)
        self.kLN = RMSNorm(_qk_norm_args[0], eps=_qk_norm_args[1], learnable_scale=False)

    RPE_INNER_DIM = 16 # rounded up to power of 2 (there are only 15 possible values of a -  b where a and b are 0...7)

    if self.use_rpe:
      assert self.use_qkv, "rpe requires use_qkv"
      self.wrapped_rpe_factor_shared = ParameterWrapper(rpe_factor_shared) # wrap so shared layer is not re-registered
      self.rpe_q = torch.nn.Parameter(torch.zeros(self.d_k * self.attention_multiplier * self.num_heads, RPE_INNER_DIM * RPE_INNER_DIM))
      # RPEQueryOnly (2026-12-25; dje's "query-term RPE"): only the query term q_i . rpe_q[i, j]; no key term
      self.rpe_k = None if self.rpe_query_only else torch.nn.Parameter(torch.zeros(self.d_k * self.attention_multiplier * self.num_heads, RPE_INNER_DIM * RPE_INNER_DIM))
      self.rpe_v = torch.nn.Parameter(torch.zeros(self.d_k * self.attention_multiplier * self.num_heads, RPE_INNER_DIM * RPE_INNER_DIM)) if self.use_rpe_v else None

      torch.nn.init.kaiming_uniform_(self.rpe_q, a=0.1)
      if self.rpe_k is not None:
        torch.nn.init.kaiming_uniform_(self.rpe_k, a=0.1)
      if self.use_rpe_v:
        torch.nn.init.kaiming_uniform_(self.rpe_v, a=0.1)

    self.smolgen_per_square_dim = smolgen_per_square_dim
    self.smolgen_intermediate_dim = smolgen_intermediate_dim


    if self.use_smolgen and smolgenPrepLayer is not None:   # smolbasis-modus lager INGEN sm-lag
      self.wrapped_smolgen_prep_layer = LinearWrapper(smolgenPrepLayer) # wrap so shared layer is not re-registered
      # SmolgenOpacity (config, 2026-12-24; smolgen_opacity = SmolgenOpacityScale, 0 = off): num_heads extra outputs
      # of sm1 per square = how strongly the square blocks each head (softplus, >= 0). calc_smolgen subtracts, for
      # every pair of squares on a common line, scale * the summed opacity of the squares strictly between them.
      self.smolgen_opacity = float(smolgen_opacity)
      if self.smolgen_opacity:
        assert smolgen_delta_rank == 0, 'SmolgenOpacity + SmolgenDeltaRank unsupported'
        assert num_tokens_q == num_tokens_kv == 64, 'SmolgenOpacity: 64 square tokens'
        if not layer_num:
          print(f'[dot_product_attention] SMOLGEN OPACITY: sm1 {self.d_model} -> {smolgen_per_square_dim} + {num_attention_heads} '
                f'(softplus, one per head); logit -= {self.smolgen_opacity:g} * opacity summed over the squares between')
      # (with SmolgenOpacity: the plain sm1 is drawn first -- the control's draws -- and the num_heads opacity rows are
      # added from a forked stream, so every other tensor of the net starts as in the smolgen net without opacity)
      _sm1 = torch.nn.Linear(self.d_model, smolgen_per_square_dim)
      if self.smolgen_opacity:
        with torch.random.fork_rng(devices=[]):
          _wide = torch.nn.Linear(self.d_model, smolgen_per_square_dim + num_attention_heads)
        with torch.no_grad():
          _wide.weight[:smolgen_per_square_dim].copy_(_sm1.weight)
          _wide.bias[:smolgen_per_square_dim].copy_(_sm1.bias)
          # start nearly transparent (softplus(-2) = 0.13); the trained biases in dje's net sit around -2
          _wide.bias[smolgen_per_square_dim:].fill_(-2.0)
        _sm1 = _wide
      self.sm1 = _maybe_wrap_smolgen_lora(_sm1)
      self.sm2 = _maybe_wrap_smolgen_lora(torch.nn.Linear(num_tokens_q * smolgen_per_square_dim, smolgen_intermediate_dim))
      self.ln1 = make_norm(norm_type, smolgen_intermediate_dim, eps=layernorm_eps)
      self.sm3 = _maybe_wrap_smolgen_lora(torch.nn.Linear(smolgen_intermediate_dim, num_attention_heads * smolgen_intermediate_dim // smolgen_head_divisor))
      self.ln2 = make_norm(norm_type, num_attention_heads * smolgen_intermediate_dim // smolgen_head_divisor, eps=layernorm_eps)

    # Variant A: per-layer low-rank zero-init delta added to the shared
    # smolgenPrepLayer output. Only active when smolgen is on AND rank > 0.
    if smolgen_delta_rank > 0 and (self.smol_basis_k > 0 or self.smol_static_mode > 0):
      raise ValueError('SmolgenDeltaRank er inkompatibel med smolbasis/smbstatic (delta-modulene ville vaert doedvekt)')
    self.use_smolgen_delta = self.use_smolgen and smolgen_delta_rank > 0
    if self.use_smolgen_delta:
      self.smolgen_delta = SmolgenPerLayerDelta(
        sm_per_head_dim=smolgen_intermediate_dim // smolgen_head_divisor,
        num_heads=num_attention_heads,
        num_tokens=num_tokens_q,
        rank=smolgen_delta_rank,
        bottleneck=32,
      )



  # VALUE RESIDUAL (2026-11-08, NetDef NBTValueResidual; Zhou et al. 2024, arXiv 2410.17897): V_l = lambda_l * V_l +
  # (1 - lambda_l) * V_first, V_first = the V of the trunk's first inner layer (passed down by ceres_net / nbt_layer).
  # lambda init 1 => exact identity at step 0. Elementwise on V: the score path and the AV MatMul stay unchanged.
  def _apply(self, fn, *args, **kwargs):
    r = super()._apply(fn, *args, **kwargs)
    if getattr(self, 'smolgen_opacity', 0.0):     # SmolgenOpacity: its geometry matrix must exist before a compiled forward
      opacity_prewarm(next(self.parameters()).device, (-self.smolgen_opacity,))
    return r

  def opacity_bias_of(self, x, carry=None):
    """The AttnOpacity bias this attention adds for layer input x (None without the option): its own, also stored in
    `carry` for the layers that reuse it (AttnOpacityEvery), or the latest one stored there."""
    if self.attn_opacity is not None:
      ob = self.attn_opacity(x)
      if carry is not None:
        carry[0] = ob
      return ob
    if self.opacity_reuse:
      assert carry is not None and carry[0] is not None, 'AttnOpacityEvery: no bias carried to this layer (the first layer must compute one)'
      return carry[0]
    return None

  def enable_value_residual(self, first: bool):
    assert not self.gqa, 'NBTValueResidual: not with grouped-query / narrow-QK attention'
    assert self.use_qkv and not self.use_nonlinear_attention and not self.use_diff_attention,       'NBTValueResidual: standard QKV attention only'
    self.value_residual = True
    self.vr_first = first
    if not first:
      self.vr_lambda = torch.nn.Parameter(torch.ones(1))

  # HEAD MIXING (2026-11-08, NetDef NBTHeadMix; Multi-Token Attention, Golovneva et al. 2025, arXiv 2504.00927): within
  # groups of c heads, the content logits of head g become sum_h' M[g,h'] Q_h' K_h'^T (pre-softmax, before 1/sqrt(dk);
  # biases, temperature and softcap stay per head), so softmax(S_1 + S_2) ~ p_1 * p_2 -- an AND across heads. Computed as
  # one ordinary QK^T with c-times-wider heads (Q~_g = concat_h' M[g,h'] Q_h', K~_g = concat_h' K_h', elementwise ops in
  # front of the score MatMul), identical in training and export. M = I per group => exact identity at step 0.
  def enable_head_mix(self, group: int):
    assert not self.gqa, 'NBTHeadMix: not with grouped-query / narrow-QK attention'
    c = group or self.num_heads
    assert self.num_heads % c == 0, f'NBTHeadMixGroup {c} must divide the {self.num_heads} heads'
    # the mixed heads are c times wider (Q/K activations c x, QK^T GEMM c x); TensorRT's fused MHA takes head sizes
    # <= 256, so c * d_k > 256 would also unfuse every inner attention at serving (review 11-08)
    assert c * self.d_k * self.attention_multiplier <= 256, (
      f'NBTHeadMix: group {c} x head dim {self.d_k * self.attention_multiplier} = {c * self.d_k * self.attention_multiplier} > 256 '
      f'(set NBTHeadMixGroup to a smaller divisor of {self.num_heads}; NBTHeadMixGroup 0 = all heads)')
    assert self.use_qkv and not self.use_nonlinear_attention and not self.use_diff_attention and not self.use_rpe       and self.softmin_heads == 0 and self.softmax_agg_heads == 0,       'NBTHeadMix: standard QKV attention without RPE / diff / nonlinear / soft-aggregation heads only'
    self.head_mix_c = c
    self.head_mix = torch.nn.Parameter(torch.eye(c).repeat(self.num_heads // c, 1, 1))   # [G, c, c]

  def _head_mix_qk(self, Q, K):
    B, H, T, d = Q.shape
    c = self.head_mix_c
    G = H // c
    M = self.head_mix.to(Q.dtype).reshape(1, G, c, 1, c, 1)
    Qg = Q.reshape(B, G, c, T, d).permute(0, 1, 3, 2, 4).unsqueeze(2)                 # [B, G, 1, T, c, d]
    Qm = (M * Qg).reshape(B, H, T, c * d)                                             # head g: [M[g,h'] Q_h']_h'
    Kg = K.reshape(B, G, c, T, d).permute(0, 1, 3, 2, 4).reshape(B, G, 1, T, c * d)
    Km = Kg.expand(B, G, c, T, c * d).reshape(B, H, T, c * d)                          # group's K, concatenated
    return Qm, Km

  @property
  def smolgenPrepLayer(self):
    return self.wrapped_smolgen_prep_layer.linear

  @property
  def rpeFactorShared(self):
    # NB: return the parameter itself, NOT .data. The factor is a fixed constant
    # (requires_grad=False) so this is training-neutral, but .data detaches it into
    # a constant that torch.export lifts as a FakeTensor → ONNX save fails
    # ("Cannot take content out from the FakeTensor ... lifted_tensor_0").
    return self.wrapped_rpe_factor_shared.parameter

  # Per-head QK-clip (Kimi K2 "MuonClip", retained in the K3 recipe): if a head's
  # observed max attention logit exceeds tau, rescale that head's Q and K
  # projection rows by sqrt(tau/max) so the QK^T logits shrink by tau/max.
  # Weight-level: zero inference-graph footprint, no train/export divergence,
  # inert once training is stable (gamma clamps to 1). Called from train.py
  # after optimizer.step(); consumes the _last_max_logit stash.
  # Layout notes (mirrors the per-head Muon spec builder):
  #   nonlinear path: q2/k2 rows are head-major blocks of d_k*mult
  #   linear path:    fused qkv rows are per-head [Q|K|V] (or [Q1|Q2|K|V]) chunks
  #                   of d_k*mult each — scale all chunks except the final V chunk
  #   V-only path (no QK) and LoRA-wrapped layers: skipped
  # Known partial coverage: RPE/smolgen/rel-bias additive logit terms are not
  # rescaled (Q/K scaling shrinks the RPE cross terms by sqrt(gamma) only);
  # the monitored max is the FULL pre-softcap logit, so clipping is conservative.
  # The same applies to piece_relation_bias and everything folded into it (PRB,
  # ray bias, vis edge bias + B/C gates). ⚠ With QK-clip ARMED this is a real
  # feedback risk, not just waste: once a head's bias-driven max exceeds tau,
  # gamma < 1 every step and the clip multiplicatively shrinks that head's Q/K
  # rows while the additive bias does not shrink at all — progressive decay of
  # content attention toward the bias-only solution. If QKClipTau is combined
  # with large learnable logit biases, the monitor should stash the max BEFORE
  # the bias add (or those runs should not arm QK-clip).
  @torch.no_grad()
  def apply_qk_clip(self, tau):
    """Returns number of heads clipped this call (0 if none / not applicable)."""
    m = getattr(self, '_last_max_logit', None)
    # Reset FOER early-returns (runde-3): ellers akkumulerer qk-norm/-qkv-moduler
    # en hele-kjoeringen-max i stedet for per-vindu-max som kommentarene lover.
    self._last_max_logit = None
    if m is None or not self.use_qkv:
      return 0
    if self.use_qk_norm:
      # qLN/kLN renormalize Q/K after projection, so weight scaling cannot
      # change the logits — QK-clip is structurally ineffective here.
      return 0
    gamma = (tau / m.clamp(min=1e-6)).clamp(max=1.0)
    clipped = int((gamma < 0.9999).sum().item())
    if clipped == 0:
      return 0
    s = gamma.sqrt()
    dkm = self.d_k * self.attention_multiplier
    if self.use_nonlinear_attention:
      layers = [self.q2, self.k2] + ([self.q2b] if self.use_diff_attention else [])
      if not all(isinstance(l, torch.nn.Linear) for l in layers):
        return 0  # LoRA-wrapped: skip rather than corrupt adapter/base split
      for lin in layers:
        for h in range(self.num_heads):
          lin.weight[h * dkm:(h + 1) * dkm].mul_(s[h])
    else:
      if not isinstance(self.qkv, torch.nn.Linear):
        return 0
      w = self.qkv.weight
      per_head = self.qkv_multiplier * dkm
      for h in range(self.num_heads):
        base = h * per_head
        for j in range(self.qkv_multiplier - 1):  # every Q and K chunk, never V
          w[base + j * dkm: base + (j + 1) * dkm].mul_(s[h])
      if getattr(self, 'bt6t', None) is not None:
        # BT6 term reads (bt6_native_terms.py): the q/k-dependent relation terms shrink with the head's Q / K
        self.bt6t.scale_heads(s)
    return clipped

  # Function to cap logit scores (as used in the grok and gemma models).
  def soft_cap(self, score, softcap):
    score = score / softcap
    score = torch.tanh(score)
    score = score * softcap
    return score

 
  def sdp_diff_smolref(self, Q:torch.Tensor, K:torch.Tensor, V:torch.Tensor,
                       smolgen:torch.Tensor, x:torch.Tensor,
                       piece_relation_bias:torch.Tensor = None):
    """Smolgen-referanse-diff (UseDiffAttention: 4): kart 2 = softmax over
    smolgen-prioret selv. Ingen Q2 — billigste diff-variant."""
    scores1 = torch.matmul(Q, K.transpose(2, 3)) / math.sqrt(self.d_k)
    scores1 = scores1 + smolgen
    ref = smolgen
    if piece_relation_bias is not None:
      prb = piece_relation_bias.to(scores1.dtype)
      scores1 = scores1 + prb
      ref = ref + prb
    # QK-clip-monitor: kun kart 1 er QK-drevet (ref = smolgen-prior). PRE-softcap.
    if self.training and getattr(self, 'qk_clip_monitor', False):
      _mx = scores1.detach().amax(dim=(0, 2, 3))
      _prev = getattr(self, '_last_max_logit', None)
      # Max over ALLE mikro-batcher i akkumuleringsvinduet (bugfunn 2026-08-28:
      # ren overskriving lot 7/8 av vinduets spikes vaere usynlige for tau);
      # apply_qk_clip nullstiller stashen hvert optimizer-steg.
      self._last_max_logit = _mx if _prev is None else torch.maximum(_mx, _prev)
    if self.softcap_cutoff > 0:
      # Begge kart cappes (runde-2-funn: ref var ucappet — asymmetrisk baade
      # med sdp_diff og med standardstien, som capper smolgen-inklusive scores).
      scores1 = self.soft_cap(scores1, self.softcap_cutoff)
      ref = self.soft_cap(ref, self.softcap_cutoff)
    attn1 = self.softmax(scores1)
    attn2 = self.softmax(ref)
    lambda_t = torch.sigmoid(self.lambda_proj(x)).permute(0, 2, 1).unsqueeze(-1)
    attn = attn1 - lambda_t * attn2
    H = torch.matmul(attn, V)
    if getattr(self, 'diff_pp', False):
      H = self.diff_norm(H) * self.diff_norm_scale
    return H, attn


  def sdp_diff(self, Q1:torch.Tensor, Q2:torch.Tensor, K:torch.Tensor, V:torch.Tensor,
               smolgen:torch.Tensor, x:torch.Tensor,
               piece_relation_bias:torch.Tensor = None):
    """DiffAttention V2 (Microsoft Apr 2026): two attention maps from Q1 / Q2,
    differential subtraction with per-token sigmoid(lambda) gate cancels
    attention noise. Smolgen bias added to BOTH attention maps (Option A) —
    both branches inherit the same per-position smolgen prior; the differential
    cancels Q1-vs-Q2 noise on top of it. Softcap unsupported in this path
    (assert in __init__ if needed)."""
    # Two attention score matrices using the same K
    # Half-dim-modus: K kommer som tuple (K1, K2); hvert kart bruker sin
    # K-halvdel og skaleres med sqrt av HALV per-hode-dim.
    if isinstance(K, tuple):
      K1, K2 = K
      _dks = K1.shape[-1]
      scores1 = torch.matmul(Q1, K1.transpose(2, 3)) / math.sqrt(_dks)
      scores2 = torch.matmul(Q2, K2.transpose(2, 3)) / math.sqrt(_dks)
    else:
      scores1 = torch.matmul(Q1, K.transpose(2, 3)) / math.sqrt(self.d_k)
      scores2 = torch.matmul(Q2, K.transpose(2, 3)) / math.sqrt(self.d_k)

    # Smolgen bias added to BOTH branches (Option A)
    if smolgen is not None:
      assert self.num_tokens_q == self.num_tokens_kv, "use_smolgen requires equal number of tokens for Q and K"
      scores1 = scores1 + smolgen
      scores2 = scores2 + smolgen

    # Piece-relation bias also added to both (same rationale)
    if piece_relation_bias is not None:
      prb = piece_relation_bias.to(scores1.dtype)
      scores1 = scores1 + prb
      scores2 = scores2 + prb

    # QK-clip-monitor (bugfunn 2026-08-28: diff-stiene stashet aldri => klippen
    # var stille inert i alle diff-kjoeringer tross QKClipTau i configen).
    # Begge kart er QK-drevne — maks over begge. PRE-softcap, som standardstien.
    if self.training and getattr(self, 'qk_clip_monitor', False):
      _mx = torch.maximum(scores1.detach().amax(dim=(0, 2, 3)),
                          scores2.detach().amax(dim=(0, 2, 3)))
      _prev = getattr(self, '_last_max_logit', None)
      # Max over alle mikro-batcher i vinduet (jf. kommentaren i smolref-stien).
      self._last_max_logit = _mx if _prev is None else torch.maximum(_mx, _prev)
    # Softcap (bugfunn 2026-08-28: ble stille ignorert i diff-stiene tross
    # SoftCapCutoff i configen — husstandarden er 100). Anvendes paa begge kart
    # foer softmax, som i standardstien. Numerisk ~identitet for logits << cutoff.
    if self.softcap_cutoff > 0:
      scores1 = self.soft_cap(scores1, self.softcap_cutoff)
      scores2 = self.soft_cap(scores2, self.softcap_cutoff)
    attn1 = self.softmax(scores1)
    attn2 = self.softmax(scores2)

    # Per-token per-head lambda gate (sigmoid). x: [B, T, d_model].
    # lambda_proj outputs [B, T, H] → reshape to [B, H, T, 1] to broadcast over K-dim.
    lambda_t = torch.sigmoid(self.lambda_proj(x))           # [B, T, H]
    lambda_t = lambda_t.permute(0, 2, 1).unsqueeze(-1)      # [B, H, T, 1]

    attn = attn1 - lambda_t * attn2                          # [B, H, T_q, T_k]
    H = torch.matmul(attn, V)
    if getattr(self, 'diff_pp', False):
      H = self.diff_norm(H) * self.diff_norm_scale
    return H, attn

  def sdp_and_smol_or_rpe(self, Q:torch.Tensor, K:torch.Tensor, V:torch.Tensor, smolgen:torch.Tensor, piece_relation_bias:torch.Tensor = None,
                          Q_rpe:torch.Tensor = None, K_rpe:torch.Tensor = None,
                          rpe_precomputed:bool = False,
                          graph_route = None): # -> torch.Tensor, torch.Tensor:
    # Note that scaling could be done separately on Q and K to possibly improve stability. See:
    #   https://github.com/bigscience-workshop/Megatron-DeepSpeed/pull/118
    #scaleDivisor = 1 # math.pow(self.d_k, 0.25) # apply sqrt twice since we are dividing twice
    #Q = Q / scaleDivisor
    #K = K / scaleDivisor

    if self.use_qkv:
      scores = torch.matmul(Q, K.transpose(2, 3))

    # rpe_precomputed (RPE-fromEmb ARCHITECTED serving graph): the QK rpe terms
    # were computed in a generator phase by the parent (from static embedding
    # content) and arrive via piece_relation_bias — skip the in-attention einsums
    # entirely so the score path stays a plain fusable QK^T (+bias). rpe_v is
    # intentionally skipped too (measured dead weight, pvsmoke8).
    if self.use_rpe and not rpe_precomputed:
      rpe_q = self.rpe_q @ self.rpeFactorShared
      rpe_q = rpe_q.reshape(self.d_k * self.attention_multiplier, self.num_heads, 64, 64)

      if self.rpe_k is not None:
        rpe_k = self.rpe_k @ self.rpeFactorShared
        rpe_k = rpe_k.reshape(self.d_k * self.attention_multiplier, self.num_heads, 64, 64)
      
      # RPE-from-embedding experiment (2026-08): when Q_rpe/K_rpe are supplied
      # (projections of the LAYER-0 embedding through this layer's own qkv
      # weights), the RPE content-coupling reads STATIC input content instead of
      # layer-computed content. Measures how much of RPE's win needs per-layer
      # content — the discriminator between cheap once-materialized geometry
      # gating and expensive per-layer schemes.
      _Qr = Q if Q_rpe is None else Q_rpe
      _Kr = K if K_rpe is None else K_rpe
      scores = scores + einsum(_Qr, rpe_q, "b h q d, d h q k->b h q k")
      if self.rpe_k is not None:
        scores = scores + einsum(_Kr, rpe_k, "b h k d, d h q k->b h q k")
      # consider using scaling below as (3 * self.d_k) due to extra terms
       
    if self.use_qkv:
      # Runde-3-fiks: per-hode Q/K-dim er d_k*attention_multiplier — gammel
      # sqrt(d_k) kjoerte logits sqrt(mult) varme for multiplier > 1.
      scores = scores / self.qk_div

    if not self.use_qkv:
      scores = smolgen / math.sqrt(self.d_k)
    elif self.use_smolgen:
      assert self.num_tokens_q == self.num_tokens_kv, "use_smolgen requires equal number of tokens for Q and K"
      smolgen_logits_repeated = smolgen
      scores = scores + smolgen_logits_repeated

    # Plan 3: chess-specific piece-relation bias. Computed once per forward by
    # the parent network from the squares input and passed unchanged to every
    # encoder layer's attention. Shape [B, num_heads, 64, 64], same as scores.
    if piece_relation_bias is not None:
      scores = scores + piece_relation_bias.to(scores.dtype)

    # Per-head logit temperature (see __init__): scale the assembled logits
    # before the clip monitor and softcap, so both see effective magnitudes.
    if self.use_head_logit_temp:
      _temp = torch.exp(self.head_logit_temp.clamp(-2.0, 2.0)).reshape(1, self.num_heads, 1, 1)
      scores = scores * _temp.to(scores.dtype)

    # QK-clip monitor (K2 MuonClip / K3 recipe): stash the per-head max PRE-softcap
    # logit for the weight-level clip applied after the optimizer step (train.py).
    # Training-only attribute stash (placement-head pattern) — contributes NOTHING
    # to the eval/export graph, which is the whole point of weight-level clipping.
    if self.training and getattr(self, 'qk_clip_monitor', False) and self.head_mix is None:
      _mx = scores.detach().amax(dim=(0, 2, 3))  # [num_heads]
      _prev = getattr(self, '_last_max_logit', None)
      # Max over alle mikro-batcher i vinduet (jf. kommentaren i smolref-stien).
      self._last_max_logit = _mx if _prev is None else torch.maximum(_mx, _prev)

    if self.softcap_cutoff > 0:
      #softcap logits for enhanced training stability
      scores = self.soft_cap(scores, self.softcap_cutoff)

    A = self.softmax(scores)

    # Graph-route heads (see __init__): row-stochastic blend toward the exact
    # attack-graph routing matrix. Applied POST-softmax; the downstream V
    # aggregation and the rpe_v term read the blended A (intended — routed
    # heads route everything they carry).
    if graph_route is not None:
      _A_hard, _lam = graph_route          # [B, H, T, T], [1, H, 1, 1]
      A = A + _lam.to(A.dtype) * (_A_hard.to(A.dtype) - A)

    # Get the weighted average of the values. Soft-min heads (see __init__)
    # aggregate with an attention-weighted soft minimum instead: the same
    # matmul against exp-transformed V, log after, fp32 for the
    # transcendentals (k heads x 64 x d_k — negligible).
    if self.softmin_heads > 0 or self.softmax_agg_heads > 0:
      # Signed tau per soft-agg head: +exp for soft-min heads, -exp for
      # soft-max heads. The LSE identity below is sign-agnostic (max-shift
      # keeps exp in range either way): tau<0 turns the soft-min into its
      # dual soft-max exactly.
      k_agg = self.softmin_heads + self.softmax_agg_heads
      taus = []
      if self.softmin_heads > 0:
        taus.append(torch.exp(self.softmin_log_tau.clamp(-4.0, 4.0)))
      if self.softmax_agg_heads > 0:
        taus.append(-torch.exp(self.softmax_log_tau.clamp(-4.0, 4.0)))
      tau = torch.cat(taus).reshape(1, k_agg, 1, 1)
      A_agg = A[:, :k_agg].float()
      V_agg = V[:, :k_agg].float()
      negtv = -tau * V_agg
      m = negtv.amax(dim=2, keepdim=True)              # max over source tokens j
      s = torch.matmul(A_agg, torch.exp(negtv - m))    # rows of A sum to 1 -> s in (0, 1]
      H_agg = -(torch.log(s.clamp_min(1e-20)) + m) / tau
      H = torch.cat([H_agg.to(V.dtype), torch.matmul(A[:, k_agg:], V[:, k_agg:])], dim=1)
    else:
      H = torch.matmul(A, V)

    if self.use_rpe and self.use_rpe_v and not rpe_precomputed:
      rpe_v = self.rpe_v @ self.rpeFactorShared
      rpe_v = rpe_v.reshape(self.d_k * self.attention_multiplier, self.num_heads, 64, 64)

      _k_agg0 = self.softmin_heads + self.softmax_agg_heads
      if _k_agg0 > 0:
        # Soft-agg heads (review finding #7): the rpe_v term is a WEIGHTED-MEAN
        # positional add — splicing it onto an LSE min/max aggregate corrupts
        # the quantifier semantics. Apply it to the plain-mean heads only.
        _rpe_add = einsum(A[:, _k_agg0:], rpe_v[:, _k_agg0:], "b h q k, d h q k->b h q d")
        H = torch.cat([H[:, :_k_agg0], H[:, _k_agg0:] + _rpe_add], dim=1)
      else:
        H = H + einsum(A, rpe_v, "b h q k, d h q k->b h q d")

    return H, A
  

  def calc_smolgen(self, x:torch.Tensor) -> torch.Tensor:
    if self.smol_static_mode > 0:
      _bank, _bins = self._smol_static_ref
      if self.smol_static_mode == 2:
        # Review-funn 1: .to(device) BYTTER buffer-objekter (Parameter beholdes
        # in-place) => tuple-referansen holdt CPU-bins. Flytt ved bruk (billig).
        _t = _bank.index_select(1, _bins.to(_bank.device)).reshape(self.num_heads, self.num_tokens_q, self.num_tokens_q)
      else:
        _t = _bank.reshape(self.num_heads, self.num_tokens_q, self.num_tokens_q)
      _dt = torch.get_autocast_dtype('cuda') if (torch.is_autocast_enabled() and _t.is_cuda) else x.dtype
      return _t.unsqueeze(0).to(_dt).expand(x.shape[0], -1, -1, -1)   # review-funn 5: unngaa fp32-promotering av score-kjeden
    if self.smol_basis_k > 0:
      # SMOLBASIS: global mean-pool -> [B, H, K]-koeffisienter -> tabellbank.
      _g = self.smol_coeff_ln(x.mean(dim=1))                                 # [B, D] (normert — smbR-divergens-fiksen)
      _c = self.smol_coeff(_g).reshape(-1, self.num_heads, self.smol_basis_k)  # [B,H,K]
      _bank = self._smol_basis_bank_ref[0].to(_c.dtype)                      # [H,K,4096]
      _t = torch.matmul(_c.transpose(0, 1), _bank).transpose(0, 1)           # [B,H,4096]
      return _t.reshape(-1, self.num_heads, self.num_tokens_q, self.num_tokens_q)
    smolgen = self.sm1(x)
    opacity = None
    if getattr(self, 'smolgen_opacity', 0.0):
      # [B, T, heads] -> [B, heads, T]: for each head, how opaque every square is (>= 0)
      opacity = opacity_of(smolgen[:, :, self.smolgen_per_square_dim:]).transpose(1, 2)
      smolgen = smolgen[:, :, :self.smolgen_per_square_dim]
    smolgen = smolgen.reshape(-1, self.num_tokens_q * self.smolgen_per_square_dim)

    smolgen = self.sm2(smolgen)
    smolgen = self.smolgen_activation_fn(smolgen)
    smolgen = self.ln1(smolgen)

    smolgen = self.sm3(smolgen)
    smolgen = self.smolgen_activation_fn(smolgen)
    smolgen = self.ln2(smolgen)

    smolgen = smolgen.reshape(-1, self.num_heads, self.smolgen_intermediate_dim // self.smolgen_head_divisor)

    # Variant A: capture the per-head pre-prep state to feed the delta.
    # Compute delta BEFORE smolgenPrepLayer so both branches use the same
    # intermediate state. Branch is a no-op when delta is disabled.
    if self.use_smolgen_delta:
      delta = self.smolgen_delta(smolgen)  # [B, H, T, T]

    smolgen = self.smolgenPrepLayer(smolgen)
    if opacity is not None:
      # [B, heads, 64] @ [64, 4096]: per pair of squares, the summed opacity of the squares between them
      smolgen = smolgen + torch.matmul(opacity.to(smolgen.dtype), opacity_between_matrix(smolgen.device, smolgen.dtype, -self.smolgen_opacity))
    smolgen = smolgen.reshape(-1, self.num_heads, self.num_tokens_q, self.num_tokens_q)

    if self.use_smolgen_delta:
      smolgen = smolgen + delta

    return smolgen


  def project_gqa(self, x: torch.Tensor):
    """Grouped-query projections of the (normalised) layer input x [B, T, d_model] -> Q, K [B, heads, T, qk_width]
    (QK-normalised) and V [B, heads, T, v_width], heads on the left; the kv_heads key / value heads are repeated so
    that query head h reads key / value head h // (heads / kv_heads)."""
    B, T = x.shape[0], x.shape[1]
    H, G = self.num_heads, self.kv_heads
    Q = self.qLN(self.q_proj(x).reshape(B, T, H, self.qk_width).permute(0, 2, 1, 3))
    K = self.kLN(self.k_proj(x).reshape(B, T, G, self.qk_width).permute(0, 2, 1, 3))
    V = self.v_proj(x).reshape(B, T, G, self.v_width).permute(0, 2, 1, 3)
    if G != H:
      r = H // G
      K = K.unsqueeze(2).expand(B, G, r, T, self.qk_width).reshape(B, H, T, self.qk_width)
      V = V.unsqueeze(2).expand(B, G, r, T, self.v_width).reshape(B, H, T, self.v_width)
    return Q, K, V


  def forward(self, x:torch.Tensor, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
              piece_relation_bias: torch.Tensor = None, rpe_src: torch.Tensor = None,
              rpe_precomputed: bool = False, vis_edge: torch.Tensor = None,
              edge_scales = None, edge_gate = None, v_first: torch.Tensor = None, return_v: bool = False,
              bt6_terms = None, opacity_carry = None) -> torch.Tensor:
    # bt6_terms (config BT6NativeLayers; bt6_native_terms.py): (RelationContext, edge state, read state) for a layer
    # that carries BT6's term reads (self.bt6t); None for every other layer.
    batch_size = query.size(0)

    qkv_x = query    

    # Linear projections (Q, K, V jointly).
    qkv = None if self.gqa else self.qkv(qkv_x)

    if self.gqa:
      Q, K, V = self.project_gqa(qkv_x)
    elif not self.use_qkv:
      Q = None
      K = None
      V = qkv.reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier)
      V = V.permute(0, 2, 1, 3)
    elif not self.use_nonlinear_attention:
      if self.use_diff_attention and not getattr(self, 'diff_halfdim', False) and not getattr(self, 'diff_smolref', False):
        # DiffAttention V2: 4-way split (Q1, Q2, K, V); Q is doubled.
        qkv = qkv.reshape(batch_size, -1, self.num_heads, 4*self.d_k * self.attention_multiplier)
        qkv = qkv.permute(0, 2, 1, 3)
        Q1, Q2, K, V = qkv.chunk(4, dim=-1)
        Q = (Q1, Q2)  # pass as tuple; sdp_diff will unpack
      else:
        # Split apart Q, K, V (with heads on the left)
        qkv = qkv.reshape(batch_size, -1, self.num_heads, 3*self.d_k * self.attention_multiplier)
        qkv = qkv.permute(0, 2, 1, 3)
        Q, K, V = qkv.chunk(3, dim=-1)
    else:
      # Idea of introducing nonlinearity in the QKV was proposed in:
      #   "Neural Attention : Enhancing QKV Calculation in Self-Attention Mechanism with Neural Networks"
      #   Muhan Zhang, 2023
      if self.use_diff_attention:
        # 4-way split: q1, q2, k, v through shared LN+Mish, then per-stream Linear projections.
        qkv = qkv.reshape(batch_size, -1, 4, self.d_model * self.attention_multiplier)
        qkv = self.qkvLN(qkv)
        qkv = torch.nn.functional.mish(qkv)
        q1, q2, k, v = torch.unbind(qkv, dim=-2)
        Q1 = self.q2 (q1).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        Q2 = self.q2b(q2).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        K  = self.k2 (k ).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        V  = self.v2 (v ).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        Q = (Q1, Q2)
      else:
        qkv = qkv.reshape(batch_size, -1, 3, self.d_model * self.attention_multiplier)
        qkv = self.qkvLN(qkv)
        qkv = torch.nn.functional.mish(qkv)
        q, k, v = torch.unbind(qkv, dim=-2)

        Q = self.q2(q).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        K = self.k2(k).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        V = self.v2(v).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)

    # Value residual (see enable_value_residual): the first layer hands its raw V down, later layers mix it in.
    v_out = None
    if self.value_residual:
      if self.vr_first:
        v_out = V
      else:
        assert v_first is not None, 'NBTValueResidual: v_first missing (trunk did not pass the first layer V)'
        lam = self.vr_lambda.to(V.dtype)
        V = lam * V + (1.0 - lam) * v_first.to(V.dtype)

    if self.use_qk_norm and not self.gqa:     # (grouped-query: normalised in project_gqa, before the key heads are repeated)
      # Diff-attention baerer Q som tuple (Q1, Q2) — normer begge grenene med
      # samme qLN; delt K normeres en gang. Uten dette faar qLN en tuple og
      # krasjer (funnet 2026-08-26 ved QK-norm + diff++-stabilisering).
      if isinstance(Q, tuple):
        Q = (self.qLN(Q[0]), self.qLN(Q[1]))
      else:
        Q = self.qLN(Q)
      K = self.kLN(K)

    # EGT edge stream (egt_edge.py): separable premult as per-(head, square) scales on Q (rows) and K (columns).
    # Elementwise on Q/K, so the score path stays a plain QK^T (+ additive bias) that TRT can fuse.
    if edge_scales is not None:
      assert not isinstance(Q, tuple) and not self.gqa, 'EGT edge stream: standard (non-diff, non-grouped) attention only'
      Q = Q * edge_scales[0].unsqueeze(-1).to(Q.dtype)
      K = K * edge_scales[1].unsqueeze(-1).to(K.dtype)
    if edge_gate is not None:
      # EGT content gates (egt_edge.edge_gate_bias): additive, joins the per-head bias like smolgen / vis gates
      _gb = edge_gate_bias(Q, K, edge_gate)
      if _gb is not None:
        piece_relation_bias = _gb if piece_relation_bias is None else piece_relation_bias + _gb.to(piece_relation_bias.dtype)

    # RPE-from-embedding experiment: project the layer-0 embedding through THIS
    # layer's own qkv weights and route the results into the RPE einsums only
    # (zero new params; standard-path only). See sdp_and_smol_or_rpe.
    Q_rpe = None; K_rpe = None
    if self.use_rpe and rpe_src is not None:
      assert self.use_qkv and not self.use_diff_attention, \
        'rpe_src experiment: standard or nonlinear QKV paths only'
      if self.use_nonlinear_attention:
        qkv_e = self.qkv(rpe_src).reshape(batch_size, -1, 3, self.d_model * self.attention_multiplier)
        qkv_e = torch.nn.functional.mish(self.qkvLN(qkv_e))
        _qe, _ke, _ = torch.unbind(qkv_e, dim=-2)
        Q_rpe = self.q2(_qe).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        K_rpe = self.k2(_ke).reshape(batch_size, -1, self.num_heads, self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
      else:
        qkv_e = self.qkv(rpe_src)
        qkv_e = qkv_e.reshape(batch_size, -1, self.num_heads, 3*self.d_k * self.attention_multiplier).permute(0, 2, 1, 3)
        Q_rpe, K_rpe, _ = qkv_e.chunk(3, dim=-1)
      if self.use_qk_norm:
        Q_rpe = self.qLN(Q_rpe)
        K_rpe = self.kLN(K_rpe)

    # Visibility edge-bias B/C content gates (see __init__): contract this
    # layer's per-head Q/K content against the shared edge channels and fold
    # the result into piece_relation_bias (added to scores post-1/sqrt(d_k),
    # the same injection point as the source program). Matmul-only
    # formulations (no einsum) for export friendliness:
    #   gq[b,h,q,c] = Q[b,h,q,:] @ gate_q[h,c,:]^T
    #   B-term[b,h,q,k] = sum_c gq[b,h,q,c] * E[b,q,k,c]   (batch dims b,q)
    #   C-term[b,h,q,k] = sum_c gk[b,h,k,c] * E[b,q,k,c]   (batch dims b,k)
    # Both terms contract against the RAW shared E — no per-layer E permutes.
    # B-term: batch dim q is already E's leading square axis. C-term: the
    # transposed operand E.permute(0,2,1,3) equals E with out<->in channels
    # swapped (VisibilityChannels emits *_in = *_out^T), so the swap is folded
    # into gate_k via vis_gate_swap_idx (a constant gather on a parameter,
    # constant-folded at export) instead of materializing [B,64,64,C] per layer.
    if self.vis_gate_channels > 0 and vis_edge is not None:
      E = vis_edge.to(Q.dtype)                                    # [B, 64q, 64k, C]
      vis_gate_bias = None
      gqP = gkP = None
      if self.attack_gate_q is not None:
        gq = torch.matmul(Q, self.attack_gate_q.transpose(-1, -2).unsqueeze(0).to(Q.dtype))  # [B,H,64,C]
        gqP = gq.permute(0, 2, 3, 1)                              # [B, 64q, C, H]
      if self.attack_gate_k is not None:
        gk_w = self.attack_gate_k.index_select(1, self.vis_gate_swap_idx)  # [H, C, d], channels swapped
        gk = torch.matmul(K, gk_w.transpose(-1, -2).unsqueeze(0).to(K.dtype))  # [B,H,64,C]
        gkP = gk.permute(0, 2, 3, 1)                              # [B, 64k, C, H]
      if gqP is not None and gkP is not None and self.vis_gate_channels >= VIS_GATE_FUSE_MIN_CHANNELS:
        # qk mode, wide E: ONE E contraction for both terms — the [B,64,64,C]
        # re-read per matmul dominates the gate's serving cost when C is large,
        # so halving the number of E-reading matmuls halves it. First H outputs
        # read with batch dim = q (B-term), last H with batch dim = k (C-term).
        term = torch.matmul(E, torch.cat([gqP, gkP], dim=-1))     # [B, s1, s2, 2H]
        vis_gate_bias = (term[..., :self.num_heads].permute(0, 3, 1, 2)
                         + term[..., self.num_heads:].permute(0, 3, 2, 1))
      else:
        # B-term: batch dim = q. C-term: batch dim = k (channel-swapped gate).
        terms = []
        if gqP is not None:
          terms.append(torch.matmul(E, gqP).permute(0, 3, 1, 2))  # [B, H, 64q, 64k]
        if gkP is not None:
          terms.append(torch.matmul(E, gkP).permute(0, 3, 2, 1))  # [B, H, 64q, 64k]
        vis_gate_bias = terms[0] if len(terms) == 1 else terms[0] + terms[1]
      piece_relation_bias = vis_gate_bias if piece_relation_bias is None \
          else piece_relation_bias + vis_gate_bias

    # AttnOpacity (opacity.py, 2026-12-25): per-head bias from the layer input -- minus scale * the summed opacity of
    # the squares between two squares on a line. Joins the per-head bias like the vis gates; on a BT6 term layer it
    # enters the logit before the door.
    _ob = self.opacity_bias_of(x, opacity_carry)
    if _ob is not None:
      piece_relation_bias = _ob if piece_relation_bias is None else piece_relation_bias + _ob.to(piece_relation_bias.dtype)

    if self.use_rope:
      # Apply rotation to Q and K (not V). Position info is intrinsic to
      # rotated Q/K — no bias addition needed. Stays on the fast SDPA path.
      from rope import apply_rope
      if self.rope_learnable:
        # (H, 64, d) fp32 tables broadcast over B. Deliberately NOT cast to Q's dtype: the
        # fixed path multiplies fp32 tables into bf16 Q/K (promoting them to fp32), and the
        # two variants must rotate at the same precision to be A/B-comparable (review 09-30:
        # a bf16 rotation had 1.6x the score error of the fixed path).
        rope_cos, rope_sin = self.rope()
      else:
        rope_cos, rope_sin = self.rope_cos, self.rope_sin
      Q = apply_rope(Q, rope_cos, rope_sin)
      K = apply_rope(K, rope_cos, rope_sin)

    # Graph-route heads (see __init__): build the row-stochastic routing matrix
    # from the raw shared E once per layer. relu(w) mixture keeps entries
    # nonnegative; eps self-loop guarantees a nonzero row for squares with no
    # edges (empty board regions) so the normalization is well-defined.
    _graph_route = None
    if self.graph_route_channels > 0 and vis_edge is not None:
      _E_gr = vis_edge.to(self.graph_route_w.dtype)                         # [B, T, T, C]
      _M = torch.matmul(_E_gr, torch.relu(self.graph_route_w).transpose(0, 1))  # [B, T, T, H]
      _M = _M.permute(0, 3, 1, 2) + 1e-3 * self.graph_route_eye.to(_M.dtype)   # [B, H, T, T]
      _A_hard = _M / _M.sum(dim=-1, keepdim=True).clamp(min=1e-6)
      _lam = torch.tanh(self.graph_route_gate).reshape(1, self.num_heads, 1, 1)
      _graph_route = (_A_hard, _lam)

    if self.head_mix is not None:
      if self.training and getattr(self, 'qk_clip_monitor', False):
        # QK-clip with head mixing (review 11-08): apply_qk_clip shrinks head h's own Q/K rows, so it must see head h's
        # OWN (unmixed) content logits; the mixed scores' max may come from a neighbour's term that the clip cannot reach.
        with torch.no_grad():
          _mx = (torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_k * self.attention_multiplier)).amax(dim=(0, 2, 3))
        _prev = getattr(self, '_last_max_logit', None)
        self._last_max_logit = _mx if _prev is None else torch.maximum(_mx, _prev)
      Q, K = self._head_mix_qk(Q, K)

    if bt6_terms is not None:
      # BT6 term reads on this layer's own Q / K (bt6_native_terms.py): relation terms, pair-stream and edge read,
      # door, post-softmax gate. `piece_relation_bias` (the block's shared smolgen, ...) joins L before the door.
      # The options below reshape the score path in ways the term assembly does not model: refused, not ignored.
      assert (self.use_qkv and not self.use_smolgen and not self.use_rpe and not self.use_rope
              and not self.use_diff_attention and self.head_mix is None and self.softcap_cutoff == 0
              and not self.use_head_logit_temp and self.softmin_heads == 0 and self.softmax_agg_heads == 0
              and edge_scales is None and edge_gate is None and _graph_route is None and not self.value_residual
              and not isinstance(Q, tuple)), 'BT6NativeLayers: plain QKV attention only in a term layer'
      # AttentionNorm (softmax / softpick) is passed on: the term layer's normalizer is this layer's (2026-11-28; before
      # that the term path always ran softmax, so softpick was silently ignored on every term layer)
      H_cat, _bt6_H = self.bt6t.attend(Q, K, V, piece_relation_bias, bt6_terms[0], bt6_terms[1], bt6_terms[2],
                                       norm=self.attention_norm)
      if self.training and getattr(self, 'qk_clip_monitor', False):
        # QK-clip monitor: the logits that enter the softmax (post-door), as BT6Layer stashes them
        _mx = _bt6_H.detach().amax(dim=(0, 2, 3)).float()
        _prev = getattr(self, '_last_max_logit', None)
        self._last_max_logit = _mx if _prev is None else torch.maximum(_mx, _prev)
    elif self.use_smolgen:
      smolgen = self.calc_smolgen(x)
      if self.use_diff_attention:
        if getattr(self, 'diff_smolref', False):
          H_cat, A = self.sdp_diff_smolref(Q, K, V, smolgen, qkv_x, piece_relation_bias=piece_relation_bias)
        elif getattr(self, 'diff_halfdim', False):
          # Split ETTER qk-norm: full Q/K er normert, halvdelene arver det.
          _h = (self.d_k * self.attention_multiplier) // 2
          Q1, Q2 = Q[..., :_h], Q[..., _h:]
          K = (K[..., :_h], K[..., _h:])
          H_cat, A = self.sdp_diff(Q1, Q2, K, V, smolgen, qkv_x, piece_relation_bias=piece_relation_bias)
        else:
          Q1, Q2 = Q  # unpack tuple
          H_cat, A = self.sdp_diff(Q1, Q2, K, V, smolgen, qkv_x, piece_relation_bias=piece_relation_bias)
      else:
        H_cat, A = self.sdp_and_smol_or_rpe(Q, K, V, smolgen, piece_relation_bias=piece_relation_bias, Q_rpe=Q_rpe, K_rpe=K_rpe, rpe_precomputed=rpe_precomputed, graph_route=_graph_route)
    else:
      # Always route through the explicit Q·Kᵀ → softmax → ·V form. The previous
      # branch called torch.nn.functional.scaled_dot_product_attention, which
      # PyTorch ≥ 2.10's dynamo ONNX exporter auto-fuses into the opset-23
      # `Attention` op — and TRT 10.15's Attention plugin requires the network
      # to be built in strongly-typed mode, which the C++ wrapper does not use,
      # so engine build aborts with API Usage Error 3.
      # The explicit form is mathematically equivalent (no mask, no dropout),
      # exports cleanly to opset 23 as MatMul→Softmax→MatMul, and also gains
      # softcap support that the F.sdpa path was lacking.
      if self.use_diff_attention:
        assert not getattr(self, 'diff_smolref', False), 'smolref-diff krever smolgen'
        if getattr(self, 'diff_halfdim', False):
          _h = (self.d_k * self.attention_multiplier) // 2
          Q1, Q2 = Q[..., :_h], Q[..., _h:]
          K = (K[..., :_h], K[..., _h:])
        else:
          Q1, Q2 = Q  # unpack tuple
        H_cat, A = self.sdp_diff(Q1, Q2, K, V, None, qkv_x, piece_relation_bias=piece_relation_bias)
      else:
        H_cat, A = self.sdp_and_smol_or_rpe(Q, K, V, None, piece_relation_bias=piece_relation_bias, Q_rpe=Q_rpe, K_rpe=K_rpe, rpe_precomputed=rpe_precomputed, graph_route=_graph_route)

    # EGT edge stream: the post-softmax door as a per-(head, row) scale on the head output.
    if edge_scales is not None:
      H_cat = H_cat * edge_scales[2].unsqueeze(-1).to(H_cat.dtype)

    if self.use_gated_attn_out and self.gated_attn_out_headwise:
      # headwise G1 gate: [B,64,H] -> [B,H,64,1] on the per-head output
      H_cat = H_cat * torch.sigmoid(self.attn_out_gate(qkv_x)).transpose(1, 2).unsqueeze(-1).to(H_cat.dtype)

    # Put all the heads back together by concat (with heads moved back to the right)
    H_cat =  H_cat.transpose(1, 2).contiguous().view(batch_size, -1, self.d_hcat)

    # Gated attention output (see __init__): per-channel sigmoid gate from the
    # attention input scales head outputs before the final projection.
    if self.use_gated_attn_out and not self.gated_attn_out_headwise:
      H_cat = H_cat * torch.sigmoid(self.attn_out_gate(qkv_x))

    # Final linear layer
    H = self.W_h(H_cat)

    return (H, v_out) if return_v else H



