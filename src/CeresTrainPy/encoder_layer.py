# License Notice

"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.

Ceres is free software distributed under the terms of the GNU General Public License v3.0.
You should have received a copy of the GNU General Public License along with CeresTrain.
If not, see <http://www.gnu.org/licenses/>.
"""

# End of License Notice

from typing import Callable, Optional, Tuple

import torch

from activation_functions import Swish, ReLUSquared
from rms_norm import RMSNorm, make_norm
from soft_moe_batched_dual import SoftMoEBatchedDual
from mlp2_layer import MLP2Layer, TSBSwiGLU
from dot_product_attention import DotProductAttention
from nbt_layer import NestedBottleneckLayer   # its _raw_logits: the q.k + bias an edge site reads (want_logits)


class EncoderLayer(torch.nn.Module):
  def __init__(self, trunk_type : str, 
               num_tokens_q : int, num_tokens_kv : int,
               num_layers: int, hidden_size: int, ffn_hidden_size: int, 
               use_qkv : bool, softcap_cutoff: float, use_qk_norm : bool, 
                num_attention_heads: int,  ffn_activation_type : str, norm_type : str, layernorm_eps : float = 1e-5,
                use_global : bool = False,
                smolgen_per_square_dim : int = 0, smolgen_intermediate_dim : int = 0,
                smolgen_head_divisor : int = 1, smolgenPrepLayer = None,
                smol_basis_k : int = 0, smol_basis_bank = None,
                smol_static_mode : int = 0, smol_static_bank = None, smol_rel_bins = None,
                smolgen_activation_type : str = 'None',
                smolgen_delta_rank : int = 0,
                attention_multiplier : int = 1,
                smolgen_opacity : float = 0.0,
                attn_opacity : float = 0.0, attn_opacity_query_gate : bool = False,
                attn_opacity_one_blocker : bool = False, rpe_query_only : bool = False,
                attn_opacity_zero_start : bool = False,
                attn_opacity_head_divisor : int = 1, attn_opacity_reuse : bool = False,
                smoe_mode : str = 'None', smoe_num_experts : int = 0,
                smoe_expert_input_dim : int = 0,
                alpha : float = 1, layerNum : int = 0, dropout_rate : float = 0,
                use_rpe : bool = False, 
                use_rpe_v : bool = True,
                rpe_factor_shared  = None,
                use_nonlinear_attention: bool = False,
                use_rope: bool = False,
                test : bool = False,
                use_diff_attention : bool = False,
                rope_learnable : bool = False,
                rope_init : str = 'stratified', rope_freq_min : float = 1.0 / 16.0, rope_freq_max : float = 1.5707963267948966,
                tsb_enabled : bool = False, tsb_ffn_multiplier : int = 1,
                tsb_gate_bias_init : float = -4.0, tsb_gate_mlp_hidden_divisor : int = 8,
                vis_gate_channels : int = 0, vis_gate_mode : str = 'qk',
                graph_route_channels : int = 0,
                softmin_heads : int = 0,
                softmax_agg_heads : int = 0,
                use_head_logit_temp : bool = False,
                attention_norm : str = 'softmax',
                pre_norm : bool = False,
                gqa_kv_heads : int = 0, gqa_qk_dim : int = 0, gqa_v_dim : int = 0, qkv_bias : bool = False,
                qk_norm_eps : float = 1e-6, extra_tokens : int = 0, ffn_bias : bool = None,
                moe_experts : int = 0, moe_top_k : int = 2, moe_expert_hidden : int = 0, moe_init_seed : int = None,
                parallel : bool = False, ln_out_scale : float = 1.0,
                qk_norm_learnable_scale : bool = True):
    super().__init__()
    # parallel (config ParallelBlocks, 2026-11-28): PaLM-style parallel layer y = x + Attn(ln1 x) + FFN(ln1 x), ONE
    #   shared pre-norm (ln2 is not built). Pre-norm, alpha 1, dense FFN only (config.py refuses the rest).
    # ln_out_scale (config LayerNormScaling, 2026-11-28; "The Curse of Depth", 2025): every pre-norm output of this
    #   layer is multiplied by this constant (1 / sqrt(layer index + 1)); 1.0 = off (no Mul in the graph). A constant
    #   factor after the norm's own gain: foldable into the gain at export.
    self.parallel = bool(parallel)
    self.ln_out_scale = float(ln_out_scale)
    assert not self.parallel or (pre_norm and alpha == 1 and ffn_hidden_size > 0 and smoe_num_experts == 0
                                 and not tsb_enabled and moe_experts == 0),         'ParallelBlocks: pre-norm, alpha 1 (no DeepNorm), a dense FFN (no SoftMoE / TSB / FFN MoE)'
    assert self.ln_out_scale == 1.0 or pre_norm, 'LayerNormScaling: pre-norm layers only'

    assert ffn_activation_type in ('ReLUSquared', 'ReLU', 'SwiGLU', 'Swish', 'Mish')
    assert norm_type in ('LayerNorm', 'RMSNorm', 'Derf', 'DyT') # None not supported

    self.trunk_type = trunk_type
    self.test = test
    self.layerNum = layerNum
    self.numLayers = num_layers
    self.use_global = use_global
    self.alpha = alpha
    self.pre_norm = pre_norm
    self.num_attention_heads = num_attention_heads
    self.dim_per_head = hidden_size // num_attention_heads
    self.use_qkv = use_qkv
    self.attention_multiplier = attention_multiplier
    self.dropout_rate = dropout_rate
    self.ffn_hidden_size = ffn_hidden_size
    
    self.ln1 = make_norm(norm_type, hidden_size, eps=layernorm_eps)
    self.attention = DotProductAttention(num_tokens_q, num_tokens_kv,  num_attention_heads, self.dim_per_head, norm_type, layernorm_eps,
                                         use_qkv,softcap_cutoff, use_qk_norm, attention_multiplier,
                                         smolgen_per_square_dim, smolgen_intermediate_dim, smolgen_head_divisor, smolgenPrepLayer, smolgen_activation_type,
                                         smolgen_delta_rank,
                                         use_rpe, use_rpe_v, rpe_factor_shared, use_nonlinear_attention, use_rope, test, layer_num=layerNum,
                                         use_diff_attention=use_diff_attention,
                                         rope_learnable=rope_learnable, rope_init=rope_init,
                                         rope_freq_min=rope_freq_min, rope_freq_max=rope_freq_max,
                                         vis_gate_channels=vis_gate_channels, vis_gate_mode=vis_gate_mode,
                                         graph_route_channels=graph_route_channels,
                                         softmin_heads=softmin_heads,
                                         softmax_agg_heads=softmax_agg_heads,
                                         use_head_logit_temp=use_head_logit_temp,
                                         attention_norm=attention_norm,
                                         smol_basis_k=smol_basis_k, smol_basis_bank=smol_basis_bank,
                                         smol_static_mode=smol_static_mode, smol_static_bank=smol_static_bank,
                                         smol_rel_bins=smol_rel_bins,
                                         **({'smolgen_opacity': smolgen_opacity} if smolgen_opacity else {}),
                                         **({'attn_opacity': attn_opacity, 'attn_opacity_query_gate': attn_opacity_query_gate,
                                             'attn_opacity_one_blocker': attn_opacity_one_blocker,
                                             'attn_opacity_zero_start': attn_opacity_zero_start,
                                             'attn_opacity_head_divisor': attn_opacity_head_divisor,
                                             'attn_opacity_reuse': attn_opacity_reuse} if attn_opacity else {}),
                                         **({'rpe_query_only': True} if rpe_query_only else {}),
                                         **({'gqa_kv_heads': gqa_kv_heads, 'gqa_qk_dim': gqa_qk_dim, 'gqa_v_dim': gqa_v_dim,
                                             'qkv_bias': qkv_bias, 'qk_norm_eps': qk_norm_eps}
                                            if (gqa_kv_heads or gqa_qk_dim or gqa_v_dim) else {}),
                                         **({} if qk_norm_learnable_scale else {'qk_norm_learnable_scale': False}))
    # FryInput (ceres_net): the last `extra_tokens` tokens of x are metadata tokens. They take part in the attention
    # and the FFN like any token; the per-square template bias is 0 on their rows and columns.
    self.extra_tokens = int(extra_tokens)
    if self.ffn_hidden_size > 0 and not self.parallel:
      self.ln2 = make_norm(norm_type, hidden_size, eps=layernorm_eps)     # (a norm draws no RNG: parallel keeps the stream)

    if self.dropout_rate > 0:
      self.dropout_attn = torch.nn.Dropout(self.dropout_rate)
      self.dropout_mlp = torch.nn.Dropout(self.dropout_rate)

    SMOE_SLOTS_PER_EXPERT = 1
    SMOE_USE_NORMALIZATION = False
    SMOE_ONLY_SECOND_LAYER = smoe_mode in ('AddLinearSecondLayer', 'ReplaceLinearSecondLayer')
    SMOE_USE_BIAS = True
    self.smoe_mode = smoe_mode
    self.ffn_activation_type = ffn_activation_type
    
    if (smoe_num_experts > 0 and layerNum % 2 == 1):
      self.moe = SoftMoEBatchedDual(dim=hidden_size, ffn_dim=ffn_hidden_size,
                                    num_experts=smoe_num_experts, slots_per_expert=SMOE_SLOTS_PER_EXPERT,
                                    use_normalization=SMOE_USE_NORMALIZATION, only_second_layer=SMOE_ONLY_SECOND_LAYER,
                                    bias = SMOE_USE_BIAS,
                                    expert_input_dim = smoe_expert_input_dim)
    else:
      self.moe = None

    if ffn_hidden_size > 0:
      self.mlp = MLP2Layer(model_dim=hidden_size, ffn_inner_dim=ffn_hidden_size, out_dim = hidden_size, activation_type=ffn_activation_type, norm_type=norm_type, use_global=use_global, use_te = False, layer_num=layerNum,
                           **({} if ffn_bias is None else {'bias': ffn_bias}))
      if moe_experts > 0:
        # Top-k routed MoE FFN (ffn_moe.py, config FFNMoE*): replaces the dense FFN. The dense FFN above is still built
        # (and dropped) so the global RNG stream of everything after this point is the dense net's; the MoE module is
        # built under fork_rng and initialised from its own seeded generator.
        from ffn_moe import FFNMoE
        assert self.moe is None and not use_global, 'FFNMoE: not with SoftMoE / FFN global'
        with torch.random.fork_rng(devices=[]):
          self.mlp = FFNMoE(hidden_size, moe_expert_hidden, moe_experts, moe_top_k,
                            ffn_activation_type, norm_type, layer_num=layerNum, ffn_bias=ffn_bias, init_seed=moe_init_seed)

    # Tactical SwiGLU Bypass (TSB): parallel frozen-base + tactical-branch design.
    # Per-block parallel SwiGLU FFN (smaller than the SP FFN by tsb_ffn_multiplier)
    # plus a per-block scalar gate. Output is sp_ffn + g * tactical_ffn.
    # Initialized to zero output so forward is bit-identical to non-TSB at step 0.
    # Runde-3-guard: TSB krever SwiGLU — stille ignorering gjorde at en
    # «TSB-arm» kunne trene uten TSB uten varsel.
    assert not (bool(tsb_enabled) and (ffn_activation_type != 'SwiGLU' or ffn_hidden_size <= 0)),         'TSBConfig.Enabled krever FFNActivationType SwiGLU og ffn_hidden_size > 0 (var: %s / %s)' % (ffn_activation_type, ffn_hidden_size)
    self.tsb_enabled = bool(tsb_enabled) and ffn_activation_type == 'SwiGLU' and ffn_hidden_size > 0
    if self.tsb_enabled:
      tsb_ffn_inner = hidden_size * int(tsb_ffn_multiplier)
      self.tsb = TSBSwiGLU(model_dim=hidden_size,
                           ffn_inner_dim=tsb_ffn_inner,
                           activation_type='SwiGLU',
                           gate_hidden_divisor=int(tsb_gate_mlp_hidden_divisor),
                           gate_bias_init=float(tsb_gate_bias_init))
    else:
      self.tsb = None

    # AttnTemplates on a PLAIN encoder trunk (attn_templates.py; set by ceres_net, None otherwise and always None for
    # NBT inner layers, whose block owns the mixers): this layer's per-square mix of the shared tables, read from its
    # own pre-attention norm output, added to the per-head logit bias.
    self.tmix = None


  def forward(self, x: torch.Tensor, piece_relation_bias: torch.Tensor = None,
              film: Tuple[torch.Tensor, torch.Tensor] = None,
              rpe_src: torch.Tensor = None,
              rpe_precomputed: bool = False,
              vis_edge: torch.Tensor = None,
              edge_scales = None, edge_gate = None, v_first: torch.Tensor = None,
              return_v: bool = False, return_branch: bool = False, bt6_terms = None,
              want_logits: bool = False, tpl_pos: torch.Tensor = None,
              opacity_carry = None) -> Tuple[torch.Tensor, torch.Tensor]:
    # tpl_pos (TemplatesPieceQuery / TemplatesPieceKey, attn_templates.py): the position's piece maps [B, 64, T, 64],
    # gathered once per forward by the net; None = plain templates (the control path, unchanged).
    # want_logits (BT6 edge site after this layer on a FLAT trunk, ceres_net BT6TermsLayers): also return the layer's
    # pre-softmax q.k / sqrt(hd) + per-head bias (templates included), exactly what a site reads from an NBT block's
    # last inner layer (nbt_layer.NestedBottleneckLayer._raw_logits). Returns (out, logits).
    # return_branch (NBTHyperConnInner, nbt_layer.py): return the layer's residual branch attn + ffn instead of x + branch,
    # so the caller can add it to its own residual streams. Pre-norm, alpha 1 only (the branch is then well defined:
    # y = x + attn(ln1 x) + ffn(ln2(x + attn(ln1 x)))); the FFN still reads x + attn exactly as in the plain layer.
    assert not return_branch or (self.pre_norm and self.alpha == 1), 'return_branch: pre-norm inner layers, alpha 1 (no DeepNorm)'
    # Pre-norm vs post-norm differ ONLY in WHERE the norm sits relative to the
    # residual. NormType (LayerNorm/RMSNorm/Derf) is orthogonal — applies the
    # same in both. Pre-norm: y = x + Sub(norm(x)). Post-norm: y = norm(x + Sub(x)).
    if self.pre_norm:
      attn_input = self.ln1(x)
      if self.ln_out_scale != 1.0:
        attn_input = attn_input * self.ln_out_scale
      if self.tmix is not None:
        if self.extra_tokens:
          _nsq = attn_input.shape[1] - self.extra_tokens
          tb = torch.nn.functional.pad(self.tmix(attn_input[:, :_nsq], tpl_pos), (0, self.extra_tokens, 0, self.extra_tokens))
        else:
          tb = self.tmix(attn_input, tpl_pos)
        piece_relation_bias = tb if piece_relation_bias is None else piece_relation_bias + tb.to(piece_relation_bias.dtype)
      attn_output = self.attention(attn_input, attn_input, attn_input, x, opacity_carry=opacity_carry, piece_relation_bias=piece_relation_bias, rpe_src=rpe_src, rpe_precomputed=rpe_precomputed, vis_edge=vis_edge, edge_scales=edge_scales, edge_gate=edge_gate, v_first=v_first, return_v=return_v, bt6_terms=bt6_terms)
    else:
      assert self.tmix is None, 'AttnTemplates on a plain encoder layer need pre-norm'
      assert tpl_pos is None, 'TemplatesPiece*: pre-norm only'
      attn_output = self.attention(x, x, x, x, opacity_carry=opacity_carry, piece_relation_bias=piece_relation_bias, rpe_src=rpe_src, rpe_precomputed=rpe_precomputed, vis_edge=vis_edge, edge_scales=edge_scales, edge_gate=edge_gate, v_first=v_first, return_v=return_v, bt6_terms=bt6_terms)
    v_out = None
    if return_v:
      attn_output, v_out = attn_output

    if (self.dropout_rate > 0):
      attn_output = self.dropout_attn(attn_output)

    if self.pre_norm:
      out1 = x * self.alpha + attn_output
    else:
      out1 = self.ln1(x * self.alpha + attn_output)

    if self.parallel:
      # ParallelBlocks: the FFN reads the SAME normalised input as the attention (templates do not touch attn_input)
      mlp_output = self.mlp(attn_input)[1]
      if film is not None:
        mlp_output = mlp_output * (1.0 + film[0]) + film[1]
      if self.dropout_rate > 0:
        mlp_output = self.dropout_mlp(mlp_output)
      self._last_tsb_gate = None
      out2 = out1 + mlp_output
    elif self.ffn_hidden_size > 0:
      mlp_input = self.ln2(out1) if self.pre_norm else out1
      if self.ln_out_scale != 1.0:
        mlp_input = mlp_input * self.ln_out_scale

      if self.moe and self.smoe_mode == 'ReplaceLinear':
        assert self.ffn_activation_type in ('ReLUSquared',)  # tuple, ikke streng-substring (bugfunn 2026-08-28) # SoftMoEBatchedDual currently only supports ReLUSquared
        mlp_output = self.moe(mlp_input)
      else:
        (mlp_before_linear2, mlp_output) = self.mlp(mlp_input)
        if self.moe:
          if self.smoe_mode == 'AddLinearSecondLayer':
            mlp_output += self.moe(mlp_before_linear2)
          elif self.smoe_mode == 'ReplaceLinearSecondLayer':
            mlp_output = self.moe(mlp_before_linear2)
          else:
            assert False, f"Invalid smoe_mode {self.smoe_mode}"

        # TSB: additive residual from a parallel tactical FFN, gated per-block.
        # At init the tactical output is zero, so this is a no-op regardless of g.
        if self.tsb is not None:
          tactical_out, gate_value = self.tsb(mlp_input)
          mlp_output = mlp_output + gate_value * tactical_out
          self._last_tsb_gate = gate_value if self.training else None  # training-gated (dynamo-eksport; bugfunn 2026-08-28)
        else:
          self._last_tsb_gate = None

        # Phase-FiLM (see ceres_net __init__): per-layer, per-channel scale/shift
        # conditioned on the position's piece census. gamma/beta are [B, 1, D]
        # (broadcast over squares); zero-init upstream makes this an exact no-op
        # at step 0. Pure elementwise — fuses into the FFN epilogue under TRT.
        if film is not None:
          mlp_output = mlp_output * (1.0 + film[0]) + film[1]

        if self.dropout_rate > 0:
          mlp_output = self.dropout_mlp(mlp_output)

        if self.pre_norm:
          out2 = out1 * self.alpha + mlp_output
        else:
          out2 = self.ln2(out1 * self.alpha + mlp_output)
    else:
      out2 = out1

    if want_logits:
      assert not self.extra_tokens, 'want_logits (edge-site readback): not with FryInput (the edge state is 64 x 64)'
      assert not (return_branch or return_v or edge_scales is not None or edge_gate is not None),           'want_logits: not combined with return_branch / return_v / EGT edge scales or gates'
      # _raw_logits recomputes Q / K from x through this layer's own ln1 (pre-norm) and qkv / QK-norm (one extra qkv
      # GEMM per site, as on NBT): the attention's fused score path and its signature stay unchanged
      _prb = piece_relation_bias
      if getattr(self.attention, 'opacity_reuse', False):
        # AttnOpacityEvery: this layer added the carried bias, so the readback gets it too
        _prb = opacity_carry[0] if _prb is None else _prb + opacity_carry[0].to(_prb.dtype)
      return out2, NestedBottleneckLayer._raw_logits(self, x, _prb, None)
    if return_branch:
      br = attn_output + mlp_output if self.ffn_hidden_size > 0 else attn_output
      return (br, v_out) if return_v else br
    return (out2, v_out) if return_v else out2

