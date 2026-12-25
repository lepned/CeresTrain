"""Serving export (kernel-builder carrier) of the two NBT-BT6 "terms" variants WITH the move-token decoder.

Sibling of `bt6_hybrid.export_served_hybrid` (which serves the original hybrid: BT6 layers, BT6 policy head, no
decoder, and refuses these two). Export code only: nothing here is on the training path.

  variant "bt"  (BT6Hybrid + UseMoveTokens):  the inner layers are bt6_net.BT6Layer (LayerNorm eps 1e-3, q / k / v / g,
                2 * sigmoid output gate, sigmoid GLU of hidden BT6FFNMultiplier x inner width); the block's shared
                smolgen (BT6SharedSmolgen) biases the TERM-FREE layers only.
  variant "nt"  (BT6Hybrid + BT6NativeLayers [+ UseMoveTokens]): the inner layers are our own EncoderLayer (RMSNorm,
                joint qkv, SwiGLU); the block's shared smolgen (NBTSharedSmolgen) biases ALL inner layers; the term
                positions carry BT6's term reads on their own Q / K (bt6_native_terms.BT6NativeTerms):
                    L = t_node (Q.K / sqrt(hd) + relation terms + pair read) + t_edge (edge read) + bias
                    H = L (1 + door);   A = softmax(H) * 2 sigmoid(gate);   no output gate.

    export_served_terms(net)                  -> {carrier name: numpy array}
    served_terms_meta(net)                    -> what the kernel-form forward needs besides the tensors
    tokens_from_squares(net, squares)         -> uint8 [B, M, 4] move tokens, the program's /input/move_tokens
    forward_served_terms(t, squares, meta, tokens) -> the forward computed from the SERVED tensors, in kernel form

NAME PLAN (dense weights [in, out] FP16; relation / edge tables FP32, as the hybrid's carrier):
  /prologue/*                                 as export_served_hybrid (BT6Net.export_served, prologue part)
  /embed/linear/{w,b}, /embed/norm/scale      linear embedding + outer norm
  /nbt{b}/norm_in/scale, /nbt{b}/down/w, /nbt{b}/norm_out/scale, /nbt{b}/up/w
  /nbt{b}/smolgen/{compress,dense1,dense2}/{w,b}, /nbt{b}/smolgen/{ln1,ln2}/scale, /smolgen/prep/{w,b}
  /encoder{i}/mha/egt/{qk_scale, attack, key, query, scaled_coefficients, constant_bias, edge_read/w, door/w, gate/w,
                       gate/b}                FP32, for EVERY inner layer i = b * K + j, with BT6's folds; a term-free
                                              layer has qk_scale = 1 / sqrt(hd) and zero tables
  /encoder{i}/edge_site/*                     FP32, i = b * K + K - 1 for the site blocks
  variant bt, per layer: BT6's names -- /encoder{i}/ln{1,2}/{scale,bias}, mha/qkvg/{w,b}, mha/out/{w,b}, mha/alpha/w,
                         ffn/dense1/{w [d, 2 hid] = [gate | up], b = [0 | up bias]}, ffn/dense2/{w [hid, d], b},
                         ffn/alpha/w
  variant nt, per layer: /encoder{i}/ln{1,2}/scale, mha/qkv/w [d, 3 d] = Q | K | V with the heads side by side inside
                         each (the trainer's rows are interleaved per head), NO bias and NOT scaled (the 1 / sqrt(hd)
                         is in qk_scale), mha/out/{w,b}, ffn/dense1/{w [d, 2 ffn] = [SiLU gate | up],
                         b = [gate bias | 0]}, ffn/dense2/{w [ffn, d], b}
  /trunk/final_norm/scale
  /head/premap/{w,b}, /head/shared/{w,b}, /head/{value,value2,unc}/{fc,out}/{w,b}    (value2/fc/w is [F + 2, hidden]:
                         the last two rows are the two blunder inputs)
  /const/one [1]                              1.0: the residual scale of the skip GEMMs
  no-triplet sites (BT6Triplet false)         /encoder{i}/edge_site/ has readback and ffn tensors only (no triplet/*)
  /mt/w_edge/w [d_e, dm] FP32                 only with MoveTokenEdgeInput: token input += rms(e_final[from, to]) @ w
  /mt/...                                     the move-token decoder, exactly the names, shapes and folds of the
                         kernel builder's Ceres front end (lczero_triton/ceres/_names.py plan_decoder_buffers,
                         carrier.py decoder_tensors_from_state_dict): w_in split into its from | to square blocks,
                         every block's square-norm gain folded into xkv / pm_kv and all of them concatenated into
                         /mt/kv/w, 1 / sqrt(head depth) folded into the query rows, mt_pol_bias re-indexed by
                         (from * 64 + to) * 4 + slot (FP32).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bt6_hybrid import pieces_from_squares, served_meta
from bt6_net import BT6Config, BT6Net, _dense, rms, served_layer, served_prologue, served_site
from bt6_relations import BT6Relations

MT = "/mt"
MT_FLOOR = -30.0
ONE = "/const/one"


def is_flat(net) -> bool:
  """A plain (flat) encoder trunk: NBTInnerLayers 0, with or without the BT6 parts (BT6TermsLayers)."""
  return bool(getattr(net, "bt6_flat", False)) or (getattr(net, "bt6h", None) is None
                                                   and int(getattr(net.config, "NetDef_NBTInnerLayers", 0) or 0) == 0)


def variant_of(net) -> str:
  """'nt' (our own layers with BT6 term reads), 'bt' (BT6 layers) or 'flat' (a flat trunk of our own layers, with or
  without BT6 term reads; 2026-11-23)."""
  if is_flat(net):
    return "flat"
  assert getattr(net, "bt6h", None) is not None, "not a BT6Hybrid net"
  return "nt" if getattr(net, "bt6_native", False) else "bt"


def qkv_permutation(heads: int, head_depth: int) -> np.ndarray:
  """Row order turning the trainer's per-head [Q | K | V] qkv rows into Q | K | V with the heads inside each."""
  width = heads * head_depth
  order = np.empty(3 * width, dtype=np.int64)
  for part in range(3):
    for head in range(heads):
      source = head * 3 * head_depth + part * head_depth
      target = part * width + head * head_depth
      order[target:target + head_depth] = np.arange(source, source + head_depth)
  return order


# ====================================================================================================================
# Export
# ====================================================================================================================
@torch.no_grad()
def _refuse_unexported_blocks(net, who: str) -> None:
  """The served programs know none of these parts: exporting such a net would succeed and then serve a DIFFERENT
  net (e.g. without its square-feature table), so refuse. The ordinary ONNX export handles all of them."""
  found = []
  if getattr(net, "square_features", None) is not None:
    found.append("SquareFeatures")
  if getattr(net, "fry_input", None) is not None:
    found.append("FryInput")
  if getattr(net, "fry_policy", None) is not None:
    found.append("PolicyHeadFry")
  if bool(getattr(net, "hlg_fry", False)):
    found.append("ValueHeadFry")
  if any(bool(getattr(getattr(layer, "attention", None), "gqa", False)) for layer in getattr(net, "transformer_layer", [])):
    found.append("grouped-query attention (AttnKVHeads / AttnQKDims / AttnValueDim)")
  if float(getattr(net.config, "NetDef_NormEps", 0.0) or 0.0) > 0.0:
    found.append("NormEps")
  if bool(getattr(net.config, "NetDef_InputSkipLayer0", False)):
    found.append("InputSkipLayer0")
  if getattr(net, "board_conv", None) is not None:
    found.append("BoardConvLayers")
  if getattr(net, "ray_scan", None) is not None:
    found.append("RayScanLayers")
  _mt = getattr(net, "move_tokens", None)
  if _mt is not None and bool(getattr(_mt, "early_read", False)):
    found.append("MoveTokenEarlyReadLayer")
  if _mt is not None and bool(getattr(_mt, "edge_policy", False)):
    found.append("EdgePolicyLogits")
  if getattr(net, "ffn_moe_layers", None):
    found.append("FFNMoEExperts")
  # 2026-11-28 (round-2 arms): the served programs compute softmax, serial layers, unscaled norms and a decoder
  # without king inputs
  if str(getattr(net.config, "NetDef_AttentionNorm", "softmax")) == "softpick":
    found.append("AttentionNorm softpick")
  if bool(getattr(net.config, "NetDef_ParallelBlocks", False)):
    found.append("ParallelBlocks")
  if bool(getattr(net.config, "NetDef_LayerNormScaling", False)):
    found.append("LayerNormScaling")
  if _mt is not None and (bool(getattr(_mt, "king_state", False)) or bool(getattr(_mt, "king_offset_bias", False))):
    found.append("MoveTokenKingState / MoveTokenKingOffsetBias")
  if getattr(net, "side_registers", None) is not None:
    found.append("SideRegisters")
  if getattr(net, "lookahead", None) is not None:
    found.append("Lookahead")
  # 2026-12-25: the opacity biases and the 12-24 embedding options are not in the served programs
  _layers = list(getattr(net, "transformer_layer", []))
  if any(getattr(getattr(layer, "attention", None), "attn_opacity", None) is not None for layer in _layers):
    found.append("AttnOpacity")
  if any(float(getattr(getattr(layer, "attention", None), "smolgen_opacity", 0.0) or 0.0) for layer in _layers):
    found.append("SmolgenOpacity")
  _ms = getattr(net, "move_stream", None)
  if _ms is not None and any(getattr(b, "opac", None) is not None for b in _ms.blocks.values()):
    found.append("MoveStreamOpacity")
  if getattr(net, "globalPreprocess", None) is not None:
    found.append("GlobalPreprocessDim")
  if getattr(net, "embedFFN1", None) is not None:
    found.append("EmbeddingFFNMultiplier")
  if found:
    raise NotImplementedError(f"{who}: not exported: {', '.join(found)}")


def export_served_terms(net) -> dict:
  """Served tensors of a BT6-hybrid CeresNet of variant "bt" or "nt" with the move-token decoder, or of a flat
  trunk (variant "flat", `export_served_flat`)."""
  _refuse_unexported_blocks(net, "export_served_terms")
  if is_flat(net):
    return export_served_flat(net)
  hybrid = net.bt6h
  variant = variant_of(net)
  if hybrid.policy is not None or getattr(net, "move_tokens", None) is None:
    raise NotImplementedError("export_served_terms: the net must have the move-token decoder and no BT6 policy head "
                              "(the original hybrid is served by bt6_hybrid.export_served_hybrid)")
  if hybrid.embed is not None:
    raise NotImplementedError("export_served_terms: only the linear embedding (BT6Embedding 'linear') is exported")
  if hybrid.share_readers:
    raise NotImplementedError("export_served_terms: BT6ShareReadersPerBlock is not exported")
  if getattr(net, "bt6_flat", False):
    raise NotImplementedError("export_served_terms: BT6 parts on a flat trunk (BT6TermsLayers) have no lc0ex front end "
                              "yet (read these nets through the ONNX export)")
  if getattr(net, "attn_templates", None) is not None or getattr(net, "input_skip_a", None) is not None:
    raise NotImplementedError("export_served_terms: AttnTemplates / NBTInputSkip have no lc0ex front end yet "
                              "(read these nets through the ONNX export)")
  cfg = hybrid.layer_config
  blocks = list(net.transformer_layer)
  K = len(blocks[0].inner)
  heads, hd = cfg.heads, cfg.head_dim

  shell = BT6Net.__new__(BT6Net)
  nn.Module.__init__(shell)
  shell.config = BT6Config(**{**cfg.__dict__, "layers": len(blocks) * K,
                              "edge_sites": tuple(b * K + K - 1 for b in hybrid.site_blocks)})
  shell.relations = hybrid.relations
  shell.prologue = hybrid.prologue
  if variant == "bt":
    # exactly export_served_hybrid's route: BT6Net.export_served folds the prologue, every layer and every site
    shell.layers = nn.ModuleList([layer for block in blocks for layer in block.inner])
    shell.sites = nn.ModuleDict({str(b * K + K - 1): hybrid.sites[str(b)] for b in hybrid.site_blocks})
    out = shell.export_served(parts=("prologue", "layers"))
  else:
    out = shell.export_served(parts=())      # the prologue tensors (always written)
  out.pop("/policy/qk_scale", None)          # BT6's policy head is not part of these nets

  def f64(tensor):
    return tensor.detach().double().cpu()

  def put(name, tensor, dtype=np.float16):
    array = (tensor if isinstance(tensor, np.ndarray) else f64(tensor).numpy()).astype(np.float64)
    with np.errstate(over="ignore"):
      converted = array.astype(dtype)
    if not np.isfinite(converted).all():
      raise ValueError(f"{name}: a value does not fit {np.dtype(dtype).name}")
    out[name] = np.ascontiguousarray(converted)

  def dense(prefix, linear, bias=True):
    put(f"{prefix}/w", linear.weight.T)
    if linear.bias is not None:
      assert bias, f"{prefix}: unexpected bias"
      put(f"{prefix}/b", linear.bias)
    else:
      assert not bias, f"{prefix}: the plan has a bias, the module has none"

  def scale(prefix, module):
    assert getattr(module, "bias", None) is None and hasattr(module, "scale"), f"{prefix}: an RMSNorm is expected"
    assert not getattr(module, "_scale_folded", False)
    put(f"{prefix}/scale", module.scale)

  put(ONE, torch.ones(1))
  dense("/embed/linear", net.embedding_layer)
  scale("/embed/norm", net.embedding_norm)
  for b, block in enumerate(blocks):
    assert not block.proj_activation_shift and block.down.bias is None and block.up.bias is None
    scale(f"/nbt{b}/norm_in", block.norm_in)
    dense(f"/nbt{b}/down", block.down, bias=False)
    scale(f"/nbt{b}/norm_out", block.norm_out)
    dense(f"/nbt{b}/up", block.up, bias=False)
    smolgen = getattr(block, "shared_smolgen", None)
    assert smolgen is not None, "the block has no shared smolgen (BT6SharedSmolgen / NBTSharedSmolgen)"
    dense(f"/nbt{b}/smolgen/compress", smolgen.sm1)
    dense(f"/nbt{b}/smolgen/dense1", smolgen.sm2)
    scale(f"/nbt{b}/smolgen/ln1", smolgen.ln1)
    dense(f"/nbt{b}/smolgen/dense2", smolgen.sm3)
    scale(f"/nbt{b}/smolgen/ln2", smolgen.ln2)
  dense("/smolgen/prep", net.smolgenPrepLayer)
  scale("/trunk/final_norm", net.trunk_end_norm)

  if variant == "nt":
    pro = hybrid.prologue
    D, T = f64(pro.D), f64(pro.T)
    offsets = T.T[:, pro.relidx.cpu()]                                        # [P, 64, 64]
    order = qkv_permutation(heads, hd)
    for b, block in enumerate(blocks):
      for j, layer in enumerate(block.inner):
        i = b * K + j
        p = f"/encoder{i}"
        att = layer.attention
        assert layer.pre_norm and layer.alpha == 1 and att.use_qkv and att.qkv.bias is None
        assert not att.use_smolgen and not att.use_rpe and not att.use_rope and att.softcap_cutoff == 0
        assert not getattr(att, "use_gated_attn_out", False) and not att.use_qk_norm
        scale(f"{p}/ln1", layer.ln1)
        put(f"{p}/mha/qkv/w", f64(att.qkv.weight)[torch.from_numpy(order)].T)
        dense(f"{p}/mha/out", att.W_h)
        scale(f"{p}/ln2", layer.ln2)
        mlp = layer.mlp
        assert mlp.linear3.bias is None
        put(f"{p}/ffn/dense1/w", torch.cat((f64(mlp.linear1.weight).T, f64(mlp.linear3.weight).T), dim=1))
        put(f"{p}/ffn/dense1/b", torch.cat((f64(mlp.linear1.bias), torch.zeros_like(f64(mlp.linear1.bias)))))
        dense(f"{p}/ffn/dense2", mlp.linear2)
        g = f"{p}/mha/egt"
        terms = getattr(att, "bt6t", None)
        if terms is not None and getattr(terms, "Ue", None) is not None:
          raise NotImplementedError("BT6EdgeValues (edge message Ue) has no lc0ex front end; serve the plain ONNX")
        if terms is None:
          z = lambda *shape: torch.zeros(*shape, dtype=torch.float64)
          put(f"{g}/qk_scale", torch.full((heads,), 1.0 / math.sqrt(hd), dtype=torch.float64), np.float32)
          put(f"{g}/attack", z(heads, cfg.relation_channels), np.float32)
          put(f"{g}/key", z(heads, cfg.relation_channels, hd), np.float32)
          put(f"{g}/query", z(heads, cfg.relation_channels, hd), np.float32)
          put(f"{g}/scaled_coefficients", z(heads, cfg.relation_channels), np.float32)
          put(f"{g}/constant_bias", z(heads, 64, 64), np.float32)
          put(f"{g}/edge_read/w", z(heads, cfg.edge_channels), np.float32)
          put(f"{g}/door/w", z(heads, cfg.edge_channels), np.float32)
          put(f"{g}/gate/w", z(heads, cfg.edge_channels), np.float32)
          put(f"{g}/gate/b", z(heads), np.float32)
        else:
          # BT6's folds (bt6_net.BT6Net.export_served), on the term module's tensors
          t_node, t_edge, C2 = f64(terms.t_node), f64(terms.t_edge), f64(terms.C2)
          put(f"{g}/qk_scale", t_node * (1.0 / math.sqrt(hd)), np.float32)
          put(f"{g}/attack", t_node[:, None] * f64(terms.C1), np.float32)
          put(f"{g}/key", t_node[:, None, None] * f64(terms.Pk), np.float32)
          put(f"{g}/query", t_node[:, None, None] * f64(terms.Pq), np.float32)
          put(f"{g}/scaled_coefficients", t_node[:, None] * (C2 @ D.T), np.float32)
          put(f"{g}/constant_bias", t_node[:, None, None] * torch.einsum("ht,trc->hrc", C2, offsets), np.float32)
          put(f"{g}/edge_read/w", t_edge[:, None] * f64(terms.We), np.float32)
          put(f"{g}/door/w", terms.Wm, np.float32)
          put(f"{g}/gate/w", terms.Wg, np.float32)
          put(f"{g}/gate/b", terms.bg, np.float32)
    assert cfg.rev_edge, "the edge-site export expects the reverse edge"
    for b in hybrid.site_blocks:
      site, s = hybrid.sites[str(b)], f"/encoder{b * K + K - 1}/edge_site"
      put(f"{s}/readback/w", site.readback, np.float32)
      if cfg.triplet:                          # BT6Triplet false: the site has no triplet branch and no such tensors
        put(f"{s}/triplet/value/w", site.triplet_value, np.float32)
        put(f"{s}/triplet/gate/w", site.triplet_gate, np.float32)
        put(f"{s}/triplet/gate/b", site.triplet_gate_bias, np.float32)
        put(f"{s}/triplet/out/w", site.triplet_out, np.float32)
      put(f"{s}/ffn/dense1/w", site.ffn_in, np.float32)
      put(f"{s}/ffn/dense1/b", site.ffn_in_bias, np.float32)
      put(f"{s}/ffn/dense1_rev/w", site.ffn_rev, np.float32)
      put(f"{s}/ffn/dense2/w", site.ffn_out, np.float32)

  _export_heads_decoder(net, put, dense, scale, cfg.edge_channels)
  return out


def _export_heads_decoder(net, put, dense, scale, edge_channels: int) -> None:
  """The heads and the move-token decoder (shared by every variant)."""
  def f64(tensor):
    return tensor.detach().double().cpu()

  # ---- heads
  dense("/head/premap", net.headPremap)
  dense("/head/shared", net.headSharedLinear)
  for name in ("value", "value2", "unc"):
    head = getattr(net, f"{name}_head", None)
    if head is not None and (name != "value2" or net.value2_loss_weight > 0):
      dense(f"/head/{name}/fc", head.fc)
      dense(f"/head/{name}/out", head.fcFinal)
  if getattr(net, "hlg_serve", False):
    # ValueHLGaussServe: the HL-Gauss head (same input and decoder value inject as /head/value) and its bucket centres;
    # served value = log-WDL from Q = sum softmax(hlg) * centres and D = the WDL head's draw prob (served_wdl_logits)
    dense("/head/hlg/fc", net.hlg_head.fc)
    dense("/head/hlg/out", net.hlg_head.fcFinal)
    put("/head/hlg/centers", net.hlg_centers, np.float32)

  # ---- move-token decoder (the folds of the builder's ceres/carrier.py decoder_tensors_from_state_dict)
  mt = net.move_tokens
  for flag in ("rich_features", "value_query", "write_back", "square_update", "rel_bias", "minimax", "action_head",
               "opp_pool", "expected_value", "reply_sup"):
    assert not getattr(mt, flag, False), f"export_served_terms: MoveToken option {flag} is not exported"
  assert mt.M_opp == 0 and mt.trunk_mix == 0 and mt.post_move and mt.value_pool == "meanmax"
  d = net.embedding_layer.out_features
  dm = mt.w_in.out_features
  w_in = f64(mt.w_in.weight)
  assert w_in.shape == (dm, 2 * d + 4), f"move_tokens.w_in is {tuple(w_in.shape)}; expected {(dm, 2 * d + 4)}"
  put(f"{MT}/w_in/squares/w", torch.cat((w_in[:, :d].T, w_in[:, d:2 * d].T), dim=1))
  put(f"{MT}/w_in/rest/w", w_in[:, 2 * d:].T)
  put(f"{MT}/w_in/b", mt.w_in.bias)
  if mt.w_edge is not None:
    # MoveTokenEdgeInput: each token adds rms(e_final[:, from, to]) @ w_edge to its input embedding (FP32 table)
    assert tuple(mt.w_edge.shape) == (edge_channels, dm), f"move_tokens.w_edge is {tuple(mt.w_edge.shape)}"
    put(f"{MT}/w_edge/w", mt.w_edge, np.float32)
  put(f"{MT}/kv/norm/scale", torch.ones(d))
  cross, post = [], []
  for index, blk in enumerate(mt.blocks):
    p = f"{MT}/block{index}"
    qscale = blk.dk ** -0.5
    assert not getattr(blk, "_attn_scale_folded", False) and blk.post_move
    gain = f64(blk.ln_s.scale)[None, :]
    cross.append((f64(blk.xkv.weight) * gain).T)
    post.append((f64(blk.pm_kv.weight) * gain).T)
    qkv = f64(blk.qkv.weight).clone()
    qkv[:dm] *= qscale
    ffn = blk.ffn_in.out_features // 2
    scale(f"{p}/ln1", blk.ln1)
    put(f"{p}/qkv/w", qkv.T)
    put(f"{p}/proj/w", blk.proj.weight.T)
    scale(f"{p}/ln2", blk.ln2)
    put(f"{p}/xq/w", (f64(blk.xq.weight) * qscale).T)
    put(f"{p}/xproj/w", blk.xproj.weight.T)
    scale(f"{p}/ln_pm", blk.ln_pm)
    put(f"{p}/pm_q/w", (f64(blk.pm_q.weight) * qscale).T)
    put(f"{p}/pm_proj/w", blk.pm_proj.weight.T)
    put(f"{p}/pm_dk", blk.pm_dk)
    put(f"{p}/pm_dv", blk.pm_dv)
    scale(f"{p}/ln3", blk.ln3)
    put(f"{p}/ffn/dense1/w", blk.ffn_in.weight.T)
    put(f"{p}/ffn/dense1/b", torch.zeros(2 * ffn))
    put(f"{p}/ffn/dense2/w", blk.ffn_out.weight.T)
  put(f"{MT}/kv/w", torch.cat(cross + post, dim=1))
  scale(f"{MT}/out_ln", mt.out_ln)
  put(f"{MT}/pol/w", mt.pol.weight.T)
  table = torch.zeros(64 * 64 * 4, dtype=torch.float64)
  table[mt.mv_pair_slot.cpu().long()] = f64(mt.mt_pol_bias)
  put(f"{MT}/pol/bias_table", table, np.float32)
  put(f"{MT}/v_inject/w", mt.v_inject.weight.T)
  if net.value2_loss_weight > 0:
    put(f"{MT}/v2_inject/w", mt.v2_inject.weight.T)


# ====================================================================================================================
# Flat trunk (2026-11-23): NBTInnerLayers 0, pre-norm encoder layers of our own, optional QK-norm, AttnTemplates
# (scope 'layer'), optional BT6 term reads (BT6TermsLayers) and edge sites after layers (BT6EdgeSites)
# ====================================================================================================================
#
# NAME PLAN (in addition to / instead of the NBT names above):
#   no /nbt{b}/*, no smolgen tensors
#   /embed/linear/{w,b}, /embed/norm/scale     InputHistoryKeep >= 0 is FOLDED into /embed/linear/w (the reduced input
#                                              is a fixed channel gather + mask of the record, a linear map; BT6 nets
#                                              with InputHistoryKeep are refused: their relations read the history)
#   /encoder{i}/ln{1,2}/scale, mha/qkv/w, mha/out/{w,b}, ffn/*          as variant nt, i = the layer
#   /encoder{i}/mha/qk_norm/{q,k}/scale [hd]   UseQKNorm: per-head RMSNorm (eps 1e-6) of Q and K, one gain shared by
#                                              the heads, applied before q.k and before the term reads
#   /encoder{i}/tpl/mix/{w [D, heads * T], b}  AttnTemplates: c[b, i, h, t] = ln1(x)[b, i] @ w + b (column h * T + t)
#   /tpl/table [T, 64, 64] FP32                bias[b, h, i, j] = sum_t c[b, i, h, t] table[t, i, j]  (joins L before
#                                              the door, unscaled -- the per-head bias of the layer)
#   /encoder{i}/mha/egt/qk_scale [heads]       every layer: t_node / sqrt(hd) on a term layer, 1 / sqrt(hd) otherwise
#   /encoder{i}/mha/egt/*                      the other term tables on the term layers only (folds as variant nt)
#   /encoder{i}/edge_site/*                    for every i in BT6EdgeSites; the site reads the layer's RAW logits
#                                              q.k / sqrt(hd) + bias (no terms, no t_node, no door: the trainer's
#                                              nbt_layer._raw_logits), with QK-norm applied
#   /prologue/*                                BT6 nets only
@torch.no_grad()
def export_served_flat(net) -> dict:
  _refuse_unexported_blocks(net, "export_served_flat")
  hybrid = getattr(net, "bt6h", None)
  config = net.config
  if getattr(net, "move_tokens", None) is None:
    raise NotImplementedError("export_served_flat: the net must have the move-token decoder")
  if hybrid is not None and (hybrid.policy is not None or hybrid.embed is not None):
    raise NotImplementedError("export_served_flat: BT6 policy head / BT6Embedding 'bt6' are not exported")
  if getattr(net, "input_skip_a", None) is not None:
    raise NotImplementedError("export_served_flat: NBTInputSkip is not exported")
  templates = getattr(net, "attn_templates", None)
  if templates is not None and getattr(templates, "has_piece", False):
    raise NotImplementedError("export_served_flat: TemplatesPieceQuery / TemplatesPieceKey are not exported "
                              "(read these nets through the ONNX export)")
  history_keep = int(getattr(net, "history_keep", -1))
  if hybrid is not None and history_keep >= 0:
    raise NotImplementedError("export_served_flat: InputHistoryKeep with BT6 parts (the relations read the history)")
  layers = list(net.transformer_layer)
  att0 = layers[0].attention
  heads, hd = att0.num_heads, att0.d_k
  out = {}
  if hybrid is not None:
    cfg = hybrid.layer_config
    assert cfg.heads == heads and cfg.head_dim == hd, (cfg.heads, cfg.head_dim, heads, hd)
    shell = BT6Net.__new__(BT6Net)
    nn.Module.__init__(shell)
    shell.config = BT6Config(**{**cfg.__dict__, "layers": len(layers), "edge_sites": tuple(hybrid.site_blocks)})
    shell.relations = hybrid.relations
    shell.prologue = hybrid.prologue
    out = shell.export_served(parts=())
    out.pop("/policy/qk_scale", None)

  def f64(tensor):
    return tensor.detach().double().cpu()

  def put(name, tensor, dtype=np.float16):
    array = (tensor if isinstance(tensor, np.ndarray) else f64(tensor).numpy()).astype(np.float64)
    with np.errstate(over="ignore"):
      converted = array.astype(dtype)
    if not np.isfinite(converted).all():
      raise ValueError(f"{name}: a value does not fit {np.dtype(dtype).name}")
    out[name] = np.ascontiguousarray(converted)

  def dense(prefix, linear, bias=True):
    put(f"{prefix}/w", linear.weight.T)
    if linear.bias is not None:
      assert bias, f"{prefix}: unexpected bias"
      put(f"{prefix}/b", linear.bias)
    else:
      assert not bias, f"{prefix}: the plan has a bias, the module has none"

  def scale(prefix, module):
    assert getattr(module, "bias", None) is None and hasattr(module, "scale"), f"{prefix}: an RMSNorm is expected"
    assert not getattr(module, "_scale_folded", False)
    put(f"{prefix}/scale", module.scale)

  put(ONE, torch.ones(1))
  # the 1 / sqrt(hd) of the raw logits an edge site reads after a TERM layer (whose qk_scale carries t_node)
  put("/flat/raw_qk_scale", torch.full((heads,), 1.0 / math.sqrt(hd), dtype=torch.float64), np.float32)
  emb_w = f64(net.embedding_layer.weight)                                     # [D, F]
  if history_keep >= 0:
    # reduced[c] = record[hist_idx[c]] * hist_mask[c]  =>  W' [:, j] = sum_{c: hist_idx[c] = j} hist_mask[c] W[:, c]
    idx, mask = net.hist_idx.cpu().long(), f64(net.hist_mask)
    folded = torch.zeros_like(emb_w)
    folded.index_add_(1, idx, emb_w * mask[None, :])
    emb_w = folded
  put("/embed/linear/w", emb_w.T)
  put("/embed/linear/b", net.embedding_layer.bias)
  scale("/embed/norm", net.embedding_norm)
  if templates is not None:
    put("/tpl/table", templates.table, np.float32)
  order = qkv_permutation(heads, hd)
  term_layers = set() if hybrid is None else set(net.bt6_terms_layers)
  if hybrid is not None:
    pro = hybrid.prologue
    D, T = f64(pro.D), f64(pro.T)
    offsets = T.T[:, pro.relidx.cpu()]
  for i, layer in enumerate(layers):
    p = f"/encoder{i}"
    att = layer.attention
    assert layer.pre_norm and layer.alpha == 1 and att.use_qkv and att.qkv.bias is None
    assert att.num_heads == heads and att.d_k == hd and att.attention_multiplier == 1
    assert not att.use_smolgen and not att.use_rpe and not att.use_rope and att.softcap_cutoff == 0
    assert not getattr(att, "use_gated_attn_out", False) and not getattr(att, "use_diff_attention", False)
    assert not getattr(att, "use_head_logit_temp", False) and getattr(att, "head_mix", None) is None
    assert getattr(layer, "tsb", None) is None and getattr(layer, "moe", None) is None
    scale(f"{p}/ln1", layer.ln1)
    put(f"{p}/mha/qkv/w", f64(att.qkv.weight)[torch.from_numpy(order)].T)
    dense(f"{p}/mha/out", att.W_h)
    if att.use_qk_norm:
      scale(f"{p}/mha/qk_norm/q", att.qLN)
      scale(f"{p}/mha/qk_norm/k", att.kLN)
    tmix = getattr(layer, "tmix", None)
    if tmix is not None:
      assert templates is not None and tmix.bank is templates and tmix.heads == heads
      dense(f"{p}/tpl/mix", tmix.mix)
    scale(f"{p}/ln2", layer.ln2)
    mlp = layer.mlp
    assert mlp.linear3.bias is None
    put(f"{p}/ffn/dense1/w", torch.cat((f64(mlp.linear1.weight).T, f64(mlp.linear3.weight).T), dim=1))
    put(f"{p}/ffn/dense1/b", torch.cat((f64(mlp.linear1.bias), torch.zeros_like(f64(mlp.linear1.bias)))))
    dense(f"{p}/ffn/dense2", mlp.linear2)
    g = f"{p}/mha/egt"
    terms = getattr(att, "bt6t", None)
    if terms is not None and getattr(terms, "Ue", None) is not None:
      raise NotImplementedError("BT6EdgeValues (edge message Ue) has no lc0ex front end; serve the plain ONNX")
    assert (terms is not None) == (i in term_layers), f"layer {i}: term reads {terms is not None}, plan {i in term_layers}"
    if terms is None:
      put(f"{g}/qk_scale", torch.full((heads,), 1.0 / math.sqrt(hd), dtype=torch.float64), np.float32)
    else:
      t_node, t_edge, C2 = f64(terms.t_node), f64(terms.t_edge), f64(terms.C2)
      put(f"{g}/qk_scale", t_node * (1.0 / math.sqrt(hd)), np.float32)
      put(f"{g}/attack", t_node[:, None] * f64(terms.C1), np.float32)
      put(f"{g}/key", t_node[:, None, None] * f64(terms.Pk), np.float32)
      put(f"{g}/query", t_node[:, None, None] * f64(terms.Pq), np.float32)
      put(f"{g}/scaled_coefficients", t_node[:, None] * (C2 @ D.T), np.float32)
      put(f"{g}/constant_bias", t_node[:, None, None] * torch.einsum("ht,trc->hrc", C2, offsets), np.float32)
      put(f"{g}/edge_read/w", t_edge[:, None] * f64(terms.We), np.float32)
      put(f"{g}/door/w", terms.Wm, np.float32)
      put(f"{g}/gate/w", terms.Wg, np.float32)
      put(f"{g}/gate/b", terms.bg, np.float32)
  edge_channels = 16
  if hybrid is not None:
    cfg = hybrid.layer_config
    edge_channels = cfg.edge_channels
    assert cfg.rev_edge, "the edge-site export expects the reverse edge"
    for i in hybrid.site_blocks:
      site, s = hybrid.sites[str(i)], f"/encoder{i}/edge_site"
      put(f"{s}/readback/w", site.readback, np.float32)
      if cfg.triplet:
        put(f"{s}/triplet/value/w", site.triplet_value, np.float32)
        put(f"{s}/triplet/gate/w", site.triplet_gate, np.float32)
        put(f"{s}/triplet/gate/b", site.triplet_gate_bias, np.float32)
        put(f"{s}/triplet/out/w", site.triplet_out, np.float32)
      put(f"{s}/ffn/dense1/w", site.ffn_in, np.float32)
      put(f"{s}/ffn/dense1/b", site.ffn_in_bias, np.float32)
      put(f"{s}/ffn/dense1_rev/w", site.ffn_rev, np.float32)
      put(f"{s}/ffn/dense2/w", site.ffn_out, np.float32)
  scale("/trunk/final_norm", net.trunk_end_norm)
  _export_heads_decoder(net, put, dense, scale, edge_channels)
  return out


def _flat_meta(net) -> dict:
  hybrid = getattr(net, "bt6h", None)
  config = net.config
  att0 = net.transformer_layer[0].attention
  cfg = None
  if hybrid is not None:
    cfg = BT6Config(**{**hybrid.layer_config.__dict__, "layers": len(net.transformer_layer),
                       "edge_sites": tuple(hybrid.site_blocks)})
  return {
    "variant": "flat", "layer_config": cfg, "layers": len(net.transformer_layer), "heads": att0.num_heads,
    "head_dim": att0.d_k, "bt6": hybrid is not None,
    "term_layers": tuple(sorted(net.bt6_terms_layers)) if hybrid is not None else (),
    "site_layers": tuple(hybrid.site_blocks) if hybrid is not None else (),
    "qk_norm": bool(att0.use_qk_norm), "templates": getattr(net, "attn_templates", None) is not None,
    "outer_norm": config.NetDef_NormType, "outer_norm_eps": 1e-6, "embedding": "linear",
    "heads_activation": config.NetDef_HeadsActivationType, "head_front_act": bool(net.head_front_act),
    "premap_per_square": net.HEAD_PREMAP_PER_SQUARE, "value2": net.value2_loss_weight > 0,
    "mlh": net.moves_left_loss_weight > 0, "hlg_serve": bool(getattr(net, "hlg_serve", False)),
  }


def served_flat_layer(t: dict, index: int, x, E, S, e, meta: dict, terms: bool):
  """One flat layer from /encoder{index}/... : x [B, 64, D] -> (x, raw logits q.k / sqrt(hd) + bias)."""
  batch, heads, hd = x.shape[0], meta["heads"], meta["head_dim"]
  width = heads * hd
  p = f"/encoder{index}"
  g = f"{p}/mha/egt"
  y = _rms_norm(x, t[f"{p}/ln1/scale"])
  lanes = (y @ t[f"{p}/mha/qkv/w"]).view(batch, 64, 3, heads, hd)
  q, k, v = lanes[:, :, 0], lanes[:, :, 1], lanes[:, :, 2]
  if f"{p}/mha/qk_norm/q/scale" in t:
    q = _rms_norm(q, t[f"{p}/mha/qk_norm/q/scale"])
    k = _rms_norm(k, t[f"{p}/mha/qk_norm/k/scale"])
  bias = None
  if f"{p}/tpl/mix/w" in t:
    c = (_dense(y, t, f"{p}/tpl/mix")).view(batch, 64, heads, -1)               # [B, i, h, T]
    bias = torch.einsum("biht,tij->bhij", c, t["/tpl/table"])
  qk = torch.einsum("bihd,bjhd->bhij", q, k)
  raw = qk / math.sqrt(hd) + (bias if bias is not None else 0.0)
  scores = qk * t[f"{g}/qk_scale"].view(1, heads, 1, 1)
  if terms:
    row = torch.einsum("bihd,hcd->bhic", q, t[f"{g}/query"]) + t[f"{g}/attack"][None, :, None, :]
    column = torch.einsum("bjhd,hcd->bhjc", k, t[f"{g}/key"])
    scores = scores + torch.einsum("bhic,bcij->bhij", row, E) + torch.einsum("bhjc,bcij->bhij", column, E)
    scores = scores + S[:, None] * (torch.einsum("hc,bcij->bhij", t[f"{g}/scaled_coefficients"], E)
                                    + t[f"{g}/constant_bias"])
  if bias is not None:
    scores = scores + bias
  if terms:
    read = torch.einsum("hc,bcij->bhij", t[f"{g}/edge_read/w"], e)
    door = torch.einsum("hc,bcij->bhij", t[f"{g}/door/w"], e)
    gate = torch.einsum("hc,bcij->bhij", t[f"{g}/gate/w"], e) + t[f"{g}/gate/b"].view(1, heads, 1, 1)
    A = torch.softmax((scores + read) * (1.0 + door), dim=-1) * (2.0 * torch.sigmoid(gate))
  else:
    A = torch.softmax(scores, dim=-1)
  attended = torch.einsum("bhij,bjhd->bihd", A, v).reshape(batch, 64, width)
  x = x + _dense(attended, t, f"{p}/mha/out")
  f = _rms_norm(x, t[f"{p}/ln2/scale"])
  gate, up = _dense(f, t, f"{p}/ffn/dense1").chunk(2, dim=-1)
  x = x + _dense(F.silu(gate) * up, t, f"{p}/ffn/dense2")
  return x, raw


@torch.no_grad()
def served_hlg_value(t: dict, front, pooled, act, wdl_logits):
  """ValueHLGaussServe (ceres_net.served_wdl_logits): log-WDL from the HL-Gauss Q and the WDL head's draw probability."""
  hlg = _dense(act(_dense(front, t, "/head/hlg/fc") + pooled @ t[f"{MT}/v_inject/w"]), t, "/head/hlg/out")
  q = (torch.softmax(hlg.double(), dim=-1) * t["/head/hlg/centers"].double()).sum(dim=-1, keepdim=True)
  d = torch.minimum(torch.softmax(wdl_logits.double(), dim=-1)[:, 1:2], 1.0 - q.abs())
  return torch.log(torch.cat([0.5 * (1.0 - d + q), d, 0.5 * (1.0 - d - q)], dim=-1).clamp_min(1e-7)).to(wdl_logits.dtype)


def forward_served_flat(t: dict, squares: torch.Tensor, meta: dict, tokens: torch.Tensor, taps: dict | None = None) -> dict:
  from activation_functions import to_activation
  batch = squares.shape[0]
  squares = squares.float()
  assert meta["outer_norm"] == "RMSNorm" and meta["embedding"] == "linear"
  eps = meta["outer_norm_eps"]

  def keep(name, value):
    if taps is not None:
      taps[name] = value
    return value

  E = S = e = None
  cfg = meta["layer_config"]
  if meta["bt6"]:
    pieces, previous = pieces_from_squares(squares)
    E_bool = BT6Relations().to(squares.device)(pieces, previous)
    E = E_bool.float()
    S, e = served_prologue(t, E_bool, cfg)
    keep("edge_norm", S)
    keep("state_seed", e)
  blunders = squares[:, 0, 119:121]
  record = torch.cat((squares[:, :, :119], torch.zeros_like(squares[:, :, 119:121]), squares[:, :, 121:]), dim=2)
  x = keep("embedding", _rms_norm(_dense(record, t, "/embed/linear"), t["/embed/norm/scale"], eps))
  for i in range(meta["layers"]):
    x, raw = served_flat_layer(t, i, x, E, S, e, meta, i in meta["term_layers"])
    keep(f"layer{i}", x)
    if i in meta["site_layers"]:
      keep(f"logits{i}", raw)
      e = keep(f"state{i}", served_site(t, i, e, raw, cfg))
  x = keep("trunk_norm", _rms_norm(x, t["/trunk/final_norm/scale"], eps))
  token_logits, pooled = served_decoder(t, x, tokens, meta, edge=e)
  keep("mt_pooled", pooled)
  out = {"policy_tokens": token_logits,
         "policy": policy_from_tokens(t, token_logits, tokens, meta["mv_pair_slot"])}
  act = to_activation(meta["heads_activation"])
  front = _dense(x, t, "/head/premap")
  front = act(front) if meta["head_front_act"] else front
  front = _dense(front.reshape(batch, -1), t, "/head/shared")
  front = keep("head_shared", act(front) if meta["head_front_act"] else front)
  out["value"] = _dense(act(_dense(front, t, "/head/value/fc") + pooled @ t[f"{MT}/v_inject/w"]), t, "/head/value/out")
  if meta.get("hlg_serve", False):
    out["value"] = served_hlg_value(t, front, pooled, act, out["value"])
  if meta["value2"]:
    hidden = _dense(torch.cat((front, blunders), dim=-1), t, "/head/value2/fc") + pooled @ t[f"{MT}/v2_inject/w"]
    out["value2"] = _dense(act(hidden), t, "/head/value2/out")
  elif meta.get("hlg_serve", False):
    out["value2"] = out["value"]          # ValueHLGaussServe: value2 exports the served WDL (as the trainer aliases)
  return out


def served_terms_meta(net) -> dict:
  """bt6_hybrid.served_meta plus the variant and the decoder facts."""
  mt = net.move_tokens
  if is_flat(net):
    meta = _flat_meta(net)
    meta.update({"mt_layers": len(mt.blocks), "mt_heads": mt.blocks[0].h,
                 "mv_pair_slot": mt.mv_pair_slot.detach().cpu().long()})
    return meta
  meta = served_meta(net)
  meta.update({
    "variant": variant_of(net), "mt_layers": len(mt.blocks), "mt_heads": mt.blocks[0].h,
    "mv_pair_slot": mt.mv_pair_slot.detach().cpu().long(),
    "smolgen_activation": (net.config.NetDef_SmolgenActivationType if variant_of(net) == "nt"
                           else getattr(net.config, "NetDef_BT6SmolgenActivation", "Swish")),
  })
  return meta


@torch.no_grad()
def tokens_from_squares(net, squares: torch.Tensor) -> torch.Tensor:
  """The decoder's own candidate selection as the program's /input/move_tokens: uint8 [B, M, 4] = from, to, flags
  (bit 0 valid, bits 1..4 the pair's four visibility bits), mover piece type 1..6; padding tokens are 0, 0, 0, 1."""
  mt = net.move_tokens
  squares13 = squares[:, :, 0:13].float()
  B = squares13.shape[0]
  cand, E = mt.candidates(squares13)
  score = cand.float() + (mt.tie_rank.float() * (0.5 / 4096.0)).unsqueeze(0)
  sel = torch.topk(score, mt.M, dim=1).indices
  valid = torch.gather(cand, 1, sel) > 0.5
  fr, to = sel // 64, sel % 64
  bits = (torch.gather(E.reshape(B, 4096, 4), 1, sel.unsqueeze(-1).expand(-1, -1, 4)) > 0.5).long()
  mover = torch.gather(squares13[:, :, 1:7], 1, fr.unsqueeze(-1).expand(-1, -1, 6)).argmax(dim=-1) + 1
  flags = valid.long() | (bits[..., 0] << 1) | (bits[..., 1] << 2) | (bits[..., 2] << 3) | (bits[..., 3] << 4)
  tokens = torch.stack((fr, to, flags, mover), dim=-1)
  padding = torch.tensor([0, 0, 0, 1], device=tokens.device)
  return torch.where(valid.unsqueeze(-1), tokens, padding).to(torch.uint8)


# ====================================================================================================================
# The forward from the served tensors, in kernel form
# ====================================================================================================================
def _rms_norm(x, scale, eps=1e-6):
  return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * scale


def served_native_layer(t: dict, index: int, x, E, S, e, cfg: BT6Config, bias, terms: bool):
  """One inner layer of variant "nt" from /encoder{index}/... (our pre-norm layer; kernel `attention_terms`):
  x [B, 64, d] -> (x, H). `bias` [B, heads, 64, 64] is the block's smolgen bias (added on every layer, unscaled)."""
  batch, heads, hd, width = x.shape[0], cfg.heads, cfg.head_dim, cfg.d_model
  p = f"/encoder{index}"
  g = f"{p}/mha/egt"
  y = _rms_norm(x, t[f"{p}/ln1/scale"])
  lanes = (y @ t[f"{p}/mha/qkv/w"]).view(batch, 64, 3, heads, hd)
  q, k, v = lanes[:, :, 0], lanes[:, :, 1], lanes[:, :, 2]
  scores = torch.einsum("bihd,bjhd->bhij", q, k) * t[f"{g}/qk_scale"].view(1, heads, 1, 1)
  if terms:
    row = torch.einsum("bihd,hcd->bhic", q, t[f"{g}/query"]) + t[f"{g}/attack"][None, :, None, :]
    column = torch.einsum("bjhd,hcd->bhjc", k, t[f"{g}/key"])
    scores = scores + torch.einsum("bhic,bcij->bhij", row, E) + torch.einsum("bhjc,bcij->bhij", column, E)
    scores = scores + S[:, None] * (torch.einsum("hc,bcij->bhij", t[f"{g}/scaled_coefficients"], E)
                                    + t[f"{g}/constant_bias"])
  if bias is not None:
    scores = scores + bias
  if terms:
    read = torch.einsum("hc,bcij->bhij", t[f"{g}/edge_read/w"], e)
    door = torch.einsum("hc,bcij->bhij", t[f"{g}/door/w"], e)
    gate = torch.einsum("hc,bcij->bhij", t[f"{g}/gate/w"], e) + t[f"{g}/gate/b"].view(1, heads, 1, 1)
    H = (scores + read) * (1.0 + door)
    gate = 2.0 * torch.sigmoid(gate)
    if cfg.gate_cap:
      gate = gate.clamp(max=1.0)
    A = torch.softmax(H, dim=-1) * gate
  else:
    H = scores
    A = torch.softmax(H, dim=-1)
  attended = torch.einsum("bhij,bjhd->bihd", A, v).reshape(batch, 64, width)
  x = x + _dense(attended, t, f"{p}/mha/out")
  f = _rms_norm(x, t[f"{p}/ln2/scale"])
  gate, up = _dense(f, t, f"{p}/ffn/dense1").chunk(2, dim=-1)
  x = x + _dense(F.silu(gate) * up, t, f"{p}/ffn/dense2")
  return x, H


def served_decoder(t: dict, x, tokens: torch.Tensor, meta: dict, edge=None):
  """The move-token decoder from /mt/... (the builder's ceres/network.py `_decoder`): trunk state after the trunk norm
  [B, 64, D] and the tokens uint8 [B, M, 4] -> (token logits [B, M, 4] incl. the per-move bias, -30 on invalid tokens;
  pooled [B, 2 dm]). `edge` [B, d_e, 64, 64] (row = from, column = to): the BT6 edge state after the last site, read
  when the carrier has /mt/w_edge/w (MoveTokenEdgeInput; kernel `mt_edge_input`). A padding token reads the pair
  (0, 0); it is masked everywhere downstream, as its whole embedding is."""
  B, M = tokens.shape[0], tokens.shape[1]
  layers, heads = meta["mt_layers"], meta["mt_heads"]
  tok = tokens.long()
  fr, to, flags, mover = tok[..., 0], tok[..., 1], tok[..., 2], tok[..., 3]
  valid = (flags & 1) > 0
  bits = torch.stack([(flags >> s) & 1 for s in (1, 2, 3, 4)], dim=-1).to(x.dtype)
  dm = t[f"{MT}/w_in/b"].shape[0]
  dk = dm // heads
  P = x @ t[f"{MT}/w_in/squares/w"]                                           # [B, 64, 2 dm]
  take = lambda src, idx: torch.gather(src, 1, idx.unsqueeze(-1).expand(-1, -1, src.shape[-1]))
  h = take(P[..., :dm], fr) + take(P[..., dm:], to) + bits @ t[f"{MT}/w_in/rest/w"] + t[f"{MT}/w_in/b"]
  if f"{MT}/w_edge/w" in t:
    assert edge is not None, "the carrier has /mt/w_edge/w: the decoder needs the final edge state"
    e_tok = take(edge.float().flatten(2).transpose(1, 2), fr * 64 + to)        # [B, M, d_e]
    e_tok = e_tok * torch.rsqrt(e_tok.pow(2).mean(-1, keepdim=True) + 1e-6)
    h = h + e_tok @ t[f"{MT}/w_edge/w"]
  n = _rms_norm(x, t[f"{MT}/kv/norm/scale"])
  KV = n @ t[f"{MT}/kv/w"]                                                    # [B, 64, 4 L dm]
  key_bias = (~valid).to(x.dtype).view(B, 1, 1, M) * -1e4
  ar64 = torch.arange(64, device=x.device).view(1, 1, 64)
  oh_to = (ar64 == to.unsqueeze(-1)).to(x.dtype).unsqueeze(1)                 # [B, 1, M, 64]
  oh_from = (ar64 == fr.unsqueeze(-1)).to(x.dtype).unsqueeze(1)

  def split(a):
    return a.reshape(a.shape[0], a.shape[1], heads, dk).transpose(1, 2)

  def merge(a):
    return a.transpose(1, 2).reshape(B, M, dm)

  for b in range(layers):
    p = f"{MT}/block{b}"
    q, k, v = (_rms_norm(h, t[f"{p}/ln1/scale"]) @ t[f"{p}/qkv/w"]).chunk(3, dim=-1)
    a = torch.softmax(split(q) @ split(k).transpose(2, 3) + key_bias, dim=-1)
    h = h + merge(a @ split(v)) @ t[f"{p}/proj/w"]
    q = _rms_norm(h, t[f"{p}/ln2/scale"]) @ t[f"{p}/xq/w"]
    k, v = KV[..., b * 2 * dm:b * 2 * dm + dm], KV[..., b * 2 * dm + dm:(b + 1) * 2 * dm]
    a = torch.softmax(split(q) @ split(k).transpose(2, 3), dim=-1)
    h = h + merge(a @ split(v)) @ t[f"{p}/xproj/w"]
    q = split(_rms_norm(h, t[f"{p}/ln_pm/scale"]) @ t[f"{p}/pm_q/w"])           # the scale is folded into pm_q
    o = (layers + b) * 2 * dm
    k, v = split(KV[..., o:o + dm]), split(KV[..., o + dm:o + 2 * dm])
    dk_to, dv_to = split(t[f"{p}/pm_dk"][mover]), split(t[f"{p}/pm_dv"][mover])
    dk_fr, dv_fr = t[f"{p}/pm_dk"][0].view(1, heads, 1, dk), t[f"{p}/pm_dv"][0].view(1, heads, 1, dk)
    s = q @ k.transpose(2, 3) + (q * dk_to).sum(-1, keepdim=True) * oh_to + (q * dk_fr).sum(-1, keepdim=True) * oh_from
    a = torch.softmax(s, dim=-1)
    out = a @ v + (a * oh_to).sum(-1, keepdim=True) * dv_to + (a * oh_from).sum(-1, keepdim=True) * dv_fr
    h = h + merge(out) @ t[f"{p}/pm_proj/w"]
    gate, up = (_rms_norm(h, t[f"{p}/ln3/scale"]) @ t[f"{p}/ffn/dense1/w"] + t[f"{p}/ffn/dense1/b"]).chunk(2, dim=-1)
    h = h + (F.silu(gate) * up) @ t[f"{p}/ffn/dense2/w"]
  xo = _rms_norm(h, t[f"{MT}/out_ln/scale"])
  slots = (fr * 64 + to).unsqueeze(-1) * 4 + torch.arange(4, device=x.device)
  logits = xo @ t[f"{MT}/pol/w"] + t[f"{MT}/pol/bias_table"][slots]
  logits = torch.where(valid.unsqueeze(-1), logits, torch.full_like(logits, MT_FLOOR))
  w = valid.to(xo.dtype).unsqueeze(-1)
  count = w.sum(dim=1)
  mean_pool = (xo * w).sum(dim=1) / count.clamp_min(1.0)
  max_pool = torch.where(count > 0, (xo + (w - 1.0) * 1e4).amax(dim=1), torch.zeros_like(mean_pool))
  return logits, torch.cat((mean_pool, max_pool), dim=-1)


def policy_from_tokens(t: dict, token_logits: torch.Tensor, tokens: torch.Tensor, mv_pair_slot: torch.Tensor):
  """Token logits [B, M, 4] (incl. bias) -> the net's [B, 1858] policy output (floor + bias on absent moves)."""
  B = tokens.shape[0]
  tok = tokens.long()
  pair = tok[..., 0] * 64 + tok[..., 1]
  valid = (tok[..., 2] & 1) > 0
  table = t[f"{MT}/pol/bias_table"].view(4096, 4)
  raw = torch.where(valid.unsqueeze(-1), token_logits - table[pair], torch.full_like(token_logits, MT_FLOOR))
  buf = torch.full((B, 4097, 4), MT_FLOOR, dtype=token_logits.dtype, device=token_logits.device)
  index = torch.where(valid, pair, torch.full_like(pair, 4096))               # padding tokens go to a spare row
  buf = buf.scatter(1, index.unsqueeze(-1).expand(-1, -1, 4), raw)[:, :4096]
  slot = mv_pair_slot.to(token_logits.device)
  return buf.reshape(B, 16384).index_select(1, slot) + table.reshape(-1).index_select(0, slot)


@torch.no_grad()
def forward_served_terms(t: dict, squares: torch.Tensor, meta: dict, tokens: torch.Tensor, taps: dict | None = None) -> dict:
  """The forward of a "bt" / "nt" terms net computed from the SERVED tensors (export_served_terms), in kernel form.
  `t`: {name: float32 tensor} (bt6_net.served_to_torch); `squares` [B, 64, F] as the net receives it (byte / 100);
  `tokens` uint8 [B, M, 4] (tokens_from_squares, or what the engine builds). Returns policy [B, 1858] (the net's
  output layout), policy_tokens [B, M, 4], value, value2 [B, 3] (WDL logits, decoder injects included)."""
  from activation_functions import to_activation

  if meta["variant"] == "flat":
    return forward_served_flat(t, squares, meta, tokens, taps)
  cfg = meta["layer_config"]
  variant = meta["variant"]
  batch = squares.shape[0]
  squares = squares.float()
  assert meta["outer_norm"] == "RMSNorm" and meta["embedding"] == "linear" and not meta["proj_shift"]
  eps = meta["outer_norm_eps"]
  project = to_activation(meta["proj_activation"])
  smol_act = to_activation(meta["smolgen_activation"])

  def keep(name, value):
    if taps is not None:
      taps[name] = value
    return value

  pieces, previous = pieces_from_squares(squares)
  E_bool = BT6Relations().to(squares.device)(pieces, previous)
  E = E_bool.float()
  S, e = served_prologue(t, E_bool, cfg)
  keep("edge_norm", S)
  keep("state_seed", e)

  blunders = squares[:, 0, 119:121]
  record = torch.cat((squares[:, :, :119], torch.zeros_like(squares[:, :, 119:121]), squares[:, :, 121:]), dim=2)
  x = keep("embedding", _rms_norm(_dense(record, t, "/embed/linear"), t["/embed/norm/scale"], eps))

  K = meta["inner_layers"]
  term_positions = meta["terms_inner_layers"]
  for b in range(meta["blocks"]):
    n_in = _rms_norm(x, t[f"/nbt{b}/norm_in/scale"], eps)
    p = f"/nbt{b}/smolgen"
    s = _dense(n_in, t, f"{p}/compress").reshape(batch, -1)
    s = _rms_norm(smol_act(_dense(s, t, f"{p}/dense1")), t[f"{p}/ln1/scale"], eps)
    s = _rms_norm(smol_act(_dense(s, t, f"{p}/dense2")), t[f"{p}/ln2/scale"], eps)
    bias = keep(f"smolgen{b}", _dense(s.reshape(batch, cfg.heads, -1), t, "/smolgen/prep").reshape(batch, cfg.heads, 64, 64))
    h = keep(f"block_in{b}", project(n_in) @ t[f"/nbt{b}/down/w"])
    H = None
    for j in range(K):
      i = b * K + j
      if variant == "bt":
        h, H = served_layer(t, i, h, E, S, e, cfg, bias=None if j in term_positions else bias)
      else:
        h, H = served_native_layer(t, i, h, E, S, e, cfg, bias, j in term_positions)
      keep(f"layer{i}", h)
    x = keep(f"block{b}", x + project(_rms_norm(h, t[f"/nbt{b}/norm_out/scale"], eps)) @ t[f"/nbt{b}/up/w"])
    if b in meta["site_blocks"]:
      keep(f"logits{b * K + K - 1}", H)
      e = keep(f"state{b}", served_site(t, b * K + K - 1, e, H, cfg))
  x = keep("trunk_norm", _rms_norm(x, t["/trunk/final_norm/scale"], eps))

  token_logits, pooled = served_decoder(t, x, tokens, meta, edge=e)
  keep("mt_pooled", pooled)
  out = {"policy_tokens": token_logits,
         "policy": policy_from_tokens(t, token_logits, tokens, meta["mv_pair_slot"])}
  act = to_activation(meta["heads_activation"])
  front = _dense(x, t, "/head/premap")
  front = act(front) if meta["head_front_act"] else front
  front = _dense(front.reshape(batch, -1), t, "/head/shared")
  front = keep("head_shared", act(front) if meta["head_front_act"] else front)
  out["value"] = _dense(act(_dense(front, t, "/head/value/fc") + pooled @ t[f"{MT}/v_inject/w"]), t, "/head/value/out")
  if meta.get("hlg_serve", False):
    out["value"] = served_hlg_value(t, front, pooled, act, out["value"])
  if meta["value2"]:
    hidden = _dense(torch.cat((front, blunders), dim=-1), t, "/head/value2/fc") + pooled @ t[f"{MT}/v2_inject/w"]
    out["value2"] = _dense(act(hidden), t, "/head/value2/out")
  elif meta.get("hlg_serve", False):
    out["value2"] = out["value"]          # ValueHLGaussServe: value2 exports the served WDL (as the trainer aliases)
  return out
