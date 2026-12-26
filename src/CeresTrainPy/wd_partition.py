# License Notice
"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.
GNU GPL v3.0 — see <http://www.gnu.org/licenses/>.
"""
# End of License Notice

"""Weight-decay partition (decay / no_decay) of a CeresNet's parameters.

Factored out of train.py (2026-09-02) so a unit test can run the SAME loop the
optimizer build runs. Motivation: the edge-aux readout (`dp_eaux_w/b`, raw
nn.Parameters, boelge 13) reached the bench as `ea4fe1a` and died before step 0
with "parameters were not fully partitioned" — the smoke test built the net and
computed the loss but never touched this partition. Any new raw nn.Parameter
(not owned by an nn.Linear / norm / embedding) needs an explicit branch here,
and `assert_partition_complete` is what the tests call to prove it has one.

Based on the minGPT recipe (https://github.com/karpathy/minGPT).
NB: under Muon the no_decay set is INERT unless Opt_MuonHonorNoDecay is on (muon.py
applies the group weight decay to everything it owns; HonorNoDecay passes per-param
wd scale 0 for this set); the partition still has to be complete or the assert fires.

2026-09-11 fix: norm-module parameters (RMSNorm.scale, LayerNorm.weight, DyT/Derf
alpha/gamma/beta) are resolved FIRST, by ownership, wherever they live. Before this
the `"transformer_layer" in fpn` catch-all sent every trunk norm gain to `decay`
(the isinstance(BLACKLIST) rule sat below it and never saw them), so HonorNoDecay
freed biases/embeddings/decoder norms but kept decaying the trunk gains — the
asymmetric half-measure diagnosed on the 8B run's seg2 (09-10/11).
NB this is NOT Muon-only: the AdamW-family optimizers build their two param groups
from these sets, so from this fix on they also stop decaying trunk norm gains
(the minGPT convention the BLACKLIST always intended). Consequences: (1) post-fix
AdamW runs differ from pre-fix ones in that respect — train.py logs the count;
(2) resuming a PRE-fix AdamW-family checkpoint changes the per-group sizes, which
train.py's resume path treats as a group mismatch => optimizer state starts fresh
(it says so). Muon is unaffected (single group; wd scales fixed at construction).
"""

import torch

from rms_norm import NORM_MODULE_TYPES
from soft_moe_batched_dual import SoftMoEBatchedDual
from multi_expert import MultiExpertLayer
from bt6_hybrid import is_bt6_layer_reader as _is_bt6_layer_reader, is_bt6_hybrid_param as _is_bt6_hybrid_param

WHITELIST_WEIGHT_MODULES = (torch.nn.Linear, SoftMoEBatchedDual, MultiExpertLayer)
# Embedding only: norm types are claimed by ownership (norm_owned_param_names)
# before any name rule, so listing them here would be dead code.
BLACKLIST_WEIGHT_MODULES = (torch.nn.Embedding,)


def norm_owned_param_names(model):
  """Full names of every parameter owned DIRECTLY by a norm module
  (NORM_MODULE_TYPES; recurse=False so a container that merely contains a norm
  does not match). These are gains/offsets, never weight matrices."""
  names = set()
  for mn, m in model.named_modules():
      if isinstance(m, NORM_MODULE_TYPES):
          for pn, _ in m.named_parameters(recurse=False):
              names.add('%s.%s' % (mn, pn) if mn else pn)
  return names


# Output-head families whose 2-D weight matrices take Opt WeightDecayHeads (2026-12-04) instead of WeightDecay:
# the policy / value / value2 / HL-Gauss / uncertainty / moves-left / q-deviation heads (ceres_net.Head: fc and
# fcFinal; ValueHeadFry / PolicyHeadFry: their Linears), the BT6-hybrid attention policy head, and the move-token
# decoder's policy readout. Matched as the LEADING components of the parameter name (after torch.compile / DDP
# prefixes), so 'value_head.' does not catch 'placement_value_head.' or 'stvalue_head.'. Not in the list on purpose:
# the shared head front end (headPremap / headSharedLinear), the zero-init value injects and the training-only
# auxiliary readouts (couplings and probes, not the heads' own matrices).
HEAD_WEIGHT_DECAY_FAMILY = ('policy_head.', 'value_head.', 'value2_head.', 'hlg_head.', 'unc_head.', 'unc_policy.',
                            'mlh_head.', 'qdev_upper.', 'qdev_lower.', 'fry_policy.', 'bt6h.policy.',
                            'move_tokens.pol.', 'move_tokens.pol_opt.')
_NAME_PREFIXES = ('_orig_mod.', 'module.')


def head_weight_matrix_names(model, decay):
  """Full names of the head weight matrices that take WeightDecayHeads: trainable 2-D parameters of the families in
  HEAD_WEIGHT_DECAY_FAMILY that are in `decay` (the decay set of partition_weight_decay), so biases, norm gains, raw
  tables and LoRA adapters -- everything the partition keeps out of decay -- are never included."""
  def bare(pn):
    stripped = True
    while stripped:
      stripped = False
      for pre in _NAME_PREFIXES:
        if pn.startswith(pre):
          pn, stripped = pn[len(pre):], True
    return pn
  return sorted(pn for pn, p in model.named_parameters()
                if pn in decay and p.requires_grad and p.ndim == 2 and bare(pn).startswith(HEAD_WEIGHT_DECAY_FAMILY))


def _lookahead_cls():
  from lookahead import Lookahead
  return Lookahead


def _reply_stream_cls():
  from reply_stream import ReplyStream
  return ReplyStream


def partition_weight_decay(model):
  """Returns (decay, no_decay): two sets of full parameter names covering EVERY
  parameter of `model` exactly once. Raises AssertionError otherwise."""
  decay = set()
  no_decay = set()

  # Norm gains are resolved by OWNERSHIP before any name-based rule, so trunk
  # norms ("transformer_layer.N.ln*") are not swept into `decay` by the catch-all
  # below. Keep this the first branch: anything inserted above it re-opens the bug.
  norm_owned = norm_owned_param_names(model)

  for mn, m in model.named_modules():
      for pn, p in m.named_parameters():
          fpn = '%s.%s' % (mn, pn) if mn else pn # full param name
          if pn.endswith('bias') or fpn in norm_owned:
              no_decay.add(fpn)
          elif _is_bt6_layer_reader(fpn):
              # NBT-BT6 hybrid (2026-11-13, bt6_hybrid.py): the relation / pair / edge READER tables and scales of
              # a BT6 inner layer (t_node, t_edge, C1, Pk, Pq, C2, We, Wm, Wg, bg): raw nn.Parameters inside
              # transformer_layer, mostly zero-init. Never decayed, as Kovax trains them (his decay selector is
              # Linear kernels only). Must sit above the "transformer_layer" catch-all.
              no_decay.add(fpn)
          elif _is_bt6_hybrid_param(fpn):
              # The hybrid container bt6h.*: prologue tables (D, T, Pin, Toff), edge-site channel maps, the policy
              # heads' pair-stream reads (mix) and the record embedding's per-square gate / position tables are raw
              # parameters -> no_decay; its nn.Linear kernels (policy embedding / Q / K / promotion, the embedding's
              # dense layers and GLU) are ordinary weight matrices -> decay. (Biases and norm gains were taken above.
              # Without this rule the name-based "embedding" branch below would put the policy embedding kernel and
              # the 25 M whole-board dense in no_decay.)
              if isinstance(m, torch.nn.Linear) and pn == 'weight':
                  decay.add(fpn)
              elif isinstance(m, (torch.nn.Linear, torch.nn.LayerNorm)):
                  pass   # reached through the owning module's own iteration
              elif '.' not in pn:
                  no_decay.add(fpn)
          elif (fpn.endswith('attn_templates.table') or fpn.endswith('attn_templates.piece_query')
                or fpn.endswith('attn_templates.piece_key') or fpn.endswith('input_skip_a') or fpn.endswith('input_skip_b')
                or fpn.endswith('square_features.table') or fpn.endswith('position_outcome.table')
                or fpn.endswith('position_outcome.vh_table') or fpn.endswith('sqf_reinject_gain')):
              # (square_features.table, 2026-11-26: SquareFeatures' zero-init [1735, D] lookup table -- embedding class.
              #  Fry's own partition decays it: Opt WeightDecayScheme 'fry', applied in train.py.)
              # (attn_templates.piece_query / piece_key, 2026-11-27: the piece-dependent [T, 13, 64, 64] parts, same class.)
              # AttnTemplates (2026-11-20, attn_templates.py): the shared zero-init 64x64 logit tables [T, 64, 64] at
              # the net root -- raw logit tables, the class of the BT6 reader tables / smol_*_bank -> no_decay.
              # NBTInputSkip: per-block mixing scalars (a = 1, b = 0 at init), never decayed (a decay on `a` would
              # pull the residual stream toward 0). The mixers' Linear kernels (transformer_layer.N.tmix.J.mix.weight)
              # are ordinary weight matrices and take the "transformer_layer" catch-all -> decay.
              no_decay.add(fpn)
          elif fpn.endswith('.rope.freqs'):
              # Learnable 2D RoPE frequencies (rope.LearnableRope2D, 2026-09-30): a 3-D
              # (H, pairs, 2) table of rotation rates, not a weight matrix. KataGo trains
              # these with plain Adam and ~zero weight decay. NB no_decay is inert under
              # Muon (see module docstring); train.py therefore gives `.rope.freqs` Muon wd
              # scale 0 unconditionally. Must sit above the "transformer_layer" catch-all.
              no_decay.add(fpn)
          elif "rpe" in fpn:
              decay.add(fpn)
          elif "lora" in fpn:
              no_decay.add(fpn)
          elif fpn.endswith('softmin_log_tau') or fpn.endswith('softmax_log_tau') \
                or fpn.endswith('head_logit_temp'):
              # (Flyttet HIT 2026-08-28 — bugfunn: grenen laa ETTER catch-all-en
              # og var doed, stikk i strid med sin egen 2026-08-20#6-kommentar.)
              no_decay.add(fpn)
          elif fpn.endswith('head_mix') or fpn.endswith('attn_opacity.one_w') or fpn.endswith('attn_opacity.gain') or fpn.endswith('.opac.gain') or fpn.endswith('vr_lambda') or fpn.endswith('carry_gate') or fpn.endswith('reread_gate') or 'mid_dec_gain' in fpn                 or (fpn.replace('_orig_mod.', '').startswith('hyper_conn') or '.hyper_conn_inner' in fpn):
              # NBT head-mixing matrices / value-residual lambdas (inside transformer_layer, so above the catch-all) and
              # the hyper-connection read/write/mixing params (2026-11-08): mixing coefficients, never decayed.
              no_decay.add(fpn)
          elif "transformer_layer" in fpn:
              decay.add(fpn)
          elif "rpe_factor" in fpn:
              pass
          elif "alphas" in fpn: # for Denseformer
              decay.add(fpn)
          elif "vda_query" in fpn: # depth-attention pseudo-query (bare 1-D vector, bias-like)
              no_decay.add(fpn)
          elif fpn.endswith("register_tokens"): # learned register tokens [R, D] (RegisterTokens): embedding-like, no decay
              no_decay.add(fpn)
          elif fpn.endswith("side_registers.init_regs"): # SideRegisters initial registers [R, d_r]: embedding-like, no decay
              no_decay.add(fpn)
          elif isinstance(m, _lookahead_cls()) and "." not in pn:
              no_decay.add(fpn)  # Lookahead raw vectors (e_empty / e_arrive / e_promo) and the zero-init policy_w scalar
          elif "reply_stream." in fpn and (".rel." in fpn or (isinstance(m, _reply_stream_cls()) and "." not in pn)):
              # ReplyStream (reply_stream.py, 2026-11-28): the per-block relation reader tables C1 / Pq (the decoder's .mrel.
              # class) and the module's raw parameters (zero-init policy_w, the log temperatures, the scorer's mover x victim
              # table) -> no_decay. Its Linears (incl. the zero-init value injects) take the whitelist -> decay.
              no_decay.add(fpn)
          elif "rc_btype" in fpn or "rc_u" in fpn or "rc_v" in fpn or "rc_w" in fpn: # ray-context bare vectors (bias-like)
              no_decay.add(fpn)
          elif "rc_W" in fpn: # ray-context projections (plain Linear weights)
              decay.add(fpn)
          elif "dual_plane" in fpn and "log_tau" in fpn:
              # P-plane soft-min temperatures: bias-like 1-D log params.
              no_decay.add(fpn)
          elif ("board_conv." in fpn or "ray_scan." in fpn) and fpn.endswith(".kernel"):
              decay.add(fpn)    # BoardConv depthwise kernel [C, 1, 17] (board_mixers.py): a weight, decayed like the Linears
          elif "move_stream." in fpn and (".rel_x." in fpn or ".rel_w." in fpn or ".mrel." in fpn or fpn.endswith("move_stream.w_edge")):
              # MoveStream (move_stream.py, 2026-11-28): the per-block relation reader tables C1 / Pq, the zero-init count
              # table and the zero-init edge coupling -- the classes of the decoder's .mrel. tables and w_edge -> no_decay.
              # The stream's Linears (incl. the zero-init write-back wo and handover) take the whitelist -> decay.
              no_decay.add(fpn)
          elif "move_tokens." in fpn and ".mrel." in fpn:
              # MoveTokenRelations (move_relations.py, 2026-11-28): per-block relation reader tables C1 / Pq (the class
              # of the BT6 reader tables) and the zero-init count table -> no_decay
              no_decay.add(fpn)
          elif "move_tokens.early_" in fpn or fpn.endswith("move_tokens.w_ep") or "move_tokens.kanc_" in fpn:
              # early read gain / zero-init projections, edge-policy projection, king-state tables / king-offset table
              # (MoveTokenKingState / MoveTokenKingOffsetBias, 2026-11-28): zero-init couplings like w_edge
              no_decay.add(fpn)
          elif "head_depth_mix." in fpn and (fpn.endswith(".coef") or fpn.endswith(".gate")):
              # HeadDepthMix (head_depth_mix.py, 2026-12-04): the zero-init depth coefficients [K-1] ('static') and the
              # zero-init per-channel gate [D] ('attn'): mixing coefficients on normalised states, the class of
              # mix_gain / input_skip_a -> no_decay (a decay would pull the readers back to "last layer only" for
              # free). depth_bias takes the bias rule, the depth norms the norm-ownership rule; the query / key
              # Linears (wq / wk) are ordinary weight matrices -> decay through the whitelist.
              no_decay.add(fpn)
          elif "move_tokens.mix_gain" in fpn:
              # 2026-09-11 trunk-layer-mix gains: zero-init per-channel gains on RMS-normalised
              # trunk states = the norm-gain class -> no_decay (1-D, so AdamW under every Muon scope).
              no_decay.add(fpn)
          elif "move_tokens." in fpn and (fpn.endswith(".pm_dk") or fpn.endswith(".pm_dv") or fpn.endswith("vq_block.vq")
                                           or fpn.endswith(".opp_side") or fpn.endswith(".rel_w")
                                           or fpn.endswith(".w_edge") or fpn.endswith(".w_gc")):
              # (.w_edge, 2026-10-08: zero-init EGT edge -> token input coupling, MoveTokenEdgeInput; same class)
              # Move-token post-move deltas (per-piece key/value edits) and the learned value
              # query token (2026-09-03): raw nn.Parameters, embedding-like -> no_decay.
              no_decay.add(fpn)
          elif "dp_eaux_" in fpn:
              # Edge-aux readout (boelge 13): raw nn.Parameters [T,C] + [T], NOT an
              # nn.Linear (fixed-key init, no global RNG draw), so no catch-all
              # sees them. no_decay, per the bench's fix (09-02): (1) it is a
              # training-only PROBE readout, and WD shrinking its logit scale would
              # damp the `_sep` decodability metric in both arms — the very
              # measurement the arm exists for; (2) follows the raw-table
              # convention (cbk_*, smol_*_bank). Hits B and C identically.
              # NB inert under Muon anyway (group wd) — completeness is the point.
              no_decay.add(fpn)
          elif ("cq_abs_head." in fpn or "cq_gap_head." in fpn) and (
                fpn.endswith(".w_bins") or fpn.endswith(".w_promo") or fpn.endswith(".pos_w") or fpn.endswith(".pos_b")):
              # Child-q distribution heads (2026-10-07): zero-init raw readout tables, not nn.Linear
              # weights. no_decay, as Kovax runs them (his decay selector is '**/kernel' = Linear
              # kernels only); the heads' own Linears (tokens/q/k) fall through to the whitelist.
              no_decay.add(fpn)
          elif fpn.replace("_orig_mod.", "").startswith("egt."):     # torch.compile prefixes names with _orig_mod.
              # EGT edge stream (2026-10-07, egt_edge.py): raw edge-space tables and gains (readers zero-init),
              # not nn.Linear weights. no_decay, as Kovax runs them (his decay selector is '**/kernel').
              no_decay.add(fpn)
          elif fpn.endswith("mm_alpha_v") or fpn.endswith("mm_alpha_r"):
              # 2026-09-16 minimax readout: two zero-init SCALARS mixing the per-move value
              # and value-after-reply estimates into the policy logit. Scalars are not
              # weight matrices -- decaying them would pull the readout back toward "ignore
              # the value estimate" for free, which is exactly the hypothesis under test.
              # (Inert under Muon's group wd, but the partition must be complete: a bare
              # nn.Parameter belongs to no module class and is otherwise MISSED, which
              # aborted both minimax arms at startup.)
              no_decay.add(fpn)
          elif fpn.endswith("mt_ev_dir"):
              # 2026-09-08 expected-value readout: zero-init 3-vector mapping the decoder's
              # expected value onto the WDL logits. A raw direction/gain, not a weight matrix
              # -> no_decay (inert under Muon anyway; keeps it out of orthogonalization).
              no_decay.add(fpn)
          elif "smol_basis_bank" in fpn or "smol_static_bank" in fpn:
              # Smolbasis/smbstatic-tabellbankene: raa logit-tabeller, ikke
              # projeksjonsvekter — embedding-konvensjonen (no decay). NB
              # no_decay er INERT under Muon (muon.py bruker gruppe-wd paa alt);
              # Muon-ortogonaliserings-unntaket haandteres separat i
              # _use_muon_final_only (review-funn 3/4 2026-09-01).
              no_decay.add(fpn)
          elif "cbk_keys" in fpn or "cbk_vals" in fpn:
              # Tactical-codebook motif tables: embedding-like raw matrices
              # (row = motif), not projection weights — follow the embedding
              # convention (no decay; also keeps them out of Muon's
              # orthogonalization, which targets true weight matrices).
              no_decay.add(fpn)
          elif ".mem_" in fpn:
              decay.add(fpn)
          elif "mlp.linear" in fpn:
              decay.add(fpn)
          elif "qkv" in fpn:
              decay.add(fpn)
          elif "embedding" in fpn:
              no_decay.add(fpn)
          elif isinstance(m, BLACKLIST_WEIGHT_MODULES):
              no_decay.add(fpn)
          elif isinstance(m, WHITELIST_WEIGHT_MODULES):
              decay.add(fpn)

  assert_partition_complete(model, decay, no_decay)
  return decay, no_decay


def assert_partition_complete(model, decay, no_decay):
  param_dict = {pn: p for pn, p in model.named_parameters()}
  inter_params = decay & no_decay
  union_params = decay | no_decay
  assert len(inter_params) == 0, "parameters %s appear in both decay/no_decay sets" % (str(inter_params), )
  assert len(param_dict.keys() - union_params) == 0, "parameters %s were not fully partitioned into decay/no_decay sets" \
                                              % (str(param_dict.keys() - union_params), )
  # Owner-based invariant (2026-09-11): every param directly owned by a norm or
  # embedding module must be in no_decay, wherever it lives in the tree. This is
  # the check the tests inherit; it is independent of the rule order above.
  owned_nodecay = set(norm_owned_param_names(model))
  for mn, m in model.named_modules():
      if isinstance(m, BLACKLIST_WEIGHT_MODULES):
          for pn, _ in m.named_parameters(recurse=False):
              owned_nodecay.add('%s.%s' % (mn, pn) if mn else pn)
  leaked = owned_nodecay & decay
  assert not leaked, "norm/embedding-owned parameters landed in the decay set: %s" % (sorted(leaked),)
