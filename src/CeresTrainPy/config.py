# License Notice

"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.

Ceres is free software distributed under the terms of the GNU General Public License v3.0.
You should have received a copy of the GNU General Public License along with CeresTrain.
If not, see <http://www.gnu.org/licenses/>.
"""

# End of License Notice

import math
import os
import json
from lr_schedule import validate_knots as _validate_lr_knots   # pure module, no torch

"""
Global constants.
"""
NUM_TOKENS_INPUT = 64 # Raw input number of tokens
NUM_TOKENS_NET = 64 # Number of tokens used by net
NUM_INPUT_BYTES_PER_SQUARE = 137 # Raw input width per token

# Optional augmented input features computed in DataLoader from the per-square
# piece-one-hot information. V3 layout (post-2026-06-01 cleanup) exposes 4 channels —
# tactical-motif features that earned their place via ablation:
#   [0]=mobility            (pseudo-legal moves per piece)
#   [1]=defender_count      (same-color attackers of piece)
#   [2]=is_pinned           (boolean: piece pinned to own king by opp slider)
#   [3]=is_threatened       (boolean: attacked by strictly-lower-value opp piece)
# When > 0, the dataset's squares tensor is widened by this many extra channels per
# square and the embedding layer input dim grows correspondingly.
# DEFAULTS TO 4 (full V3). The TPG reader (tpg_dataset.py) is V3-only — every
# record carries 141 bytes/square = 137 base + these 4 baked aux channels — so a
# model that consumes them is the right default for all current data. Overriding
# to 0 builds a legacy 137-channel model that IGNORES the aux features (use only
# for deliberate no-aux ablations or to resume a pre-aux 137-channel net).
# Toggle via env var: CERES_AUX_FEATURES_PER_SQUARE=4 (full V3, default) / =0 (legacy)
# / =N to use the first N aux channels. Legacy CERES_AUG_FEATURES_PER_SQUARE also honored.
# This is the SINGLE SOURCE OF TRUTH — tpg_dataset.py imports this value rather than
# re-reading the env, so the model width and data width can never disagree.
NUM_AUX_FEATURES_PER_SQUARE = int(os.environ.get('CERES_AUX_FEATURES_PER_SQUARE',
                                  os.environ.get('CERES_AUG_FEATURES_PER_SQUARE', '4')) or 4)
TOTAL_INPUT_FEATURES_PER_SQUARE = NUM_INPUT_BYTES_PER_SQUARE + NUM_AUX_FEATURES_PER_SQUARE
if NUM_AUX_FEATURES_PER_SQUARE > 0:
  print(f'[config] AUX_FEATURES enabled: +{NUM_AUX_FEATURES_PER_SQUARE} channels per square, '
        f'total = {TOTAL_INPUT_FEATURES_PER_SQUARE} per square')


def read_config(file_path):
  """Reads a JSON configuration file and returns a dictionary."""
  with open(file_path, 'r') as file:
      return json.load(file)

def split_roots(dirs):
  """THE definition of how a ';'-separated TrainingFilesDirectory value is
  parsed into a list of roots. All consumers (train.py validation,
  v6_dataset enumeration) must use this so startup validation cannot approve
  a different directory set than the loader enumerates (review 2026-08-21
  finding 14)."""
  return [d.strip() for d in str(dirs).split(';') if d.strip()]

class Configuration:
  """
    Initializes the Configuration object by loading various configuration settings from JSON files.

    This method reads multiple configuration files corresponding to different aspects of the training 
    process (execution, data handling, optimization, and network definition). Each configuration file 
    is identified by the provided 'id'. The method loads these settings into the object's attributes 
    for easy access throughout the program.

    Parameters:
        config_files_dir (str): The directory path where configuration files are stored.
        id (str): A unique identifier used to specify which configuration files to load. 
                    This ID is appended to each config file's base name.
  """
    
  def __init__(self, config_files_dir : str, id : str):
    self.id = id

    print('READING CONFIG FILES FOR TRAINING RUN", id, "FROM DIRECTORY', config_files_dir)
    config_data_file = os.path.join(config_files_dir, id + '_ceres_data.json')
    config_exec_file = os.path.join(config_files_dir, id + '_ceres_exec.json')
    config_opt_file = os.path.join(config_files_dir,  id + '_ceres_opt.json')
    config_net_def_file = os.path.join(config_files_dir, id + '_ceres_net.json')

    config_exec = read_config(config_exec_file)
    config_data = read_config(config_data_file)
    config_opt = read_config(config_opt_file)
    config_net_def = read_config(config_net_def_file)

    # Initialize class members from config_data
    self.Data_SourceType = config_data.get('SourceType', 'DirectFromPositionGenerator')
    self.Data_PositionGenerator = config_data.get('PositionGenerator', {})
    self.Data_TrainingFilesDirectory = config_data.get('TrainingFilesDirectory', None)
    self.Data_NumTPGFilesToSkip = config_data.get('NumTPGFilesToSkip', 0)
    # NumTPGFilesToSkipAfterShuffle (2026-09-05): skip the first N shards of the SHUFFLED
    # order (same ShuffleSeed) = continue a resumed run's data stream where the original
    # left off, instead of replaying it from index 0 (reference_resume_data_stream_offset).
    # N = shards the original run had consumed at the resume point (count the distinct
    # 'PROCESSING TPG FILE' lines in its log). Pick N so that (num_shards - N) is divisible by
    # world_size, or the rank partition drops the remainder. NumTPGFilesToSkip, by contrast,
    # removes N shards BEFORE the shuffle (permanently, from the corpus).
    self.Data_NumTPGFilesToSkipAfterShuffle = int(config_data.get('NumTPGFilesToSkipAfterShuffle', 0) or 0)
    self.Data_FractionQ = config_data.get('FractionQ', 0.0)
    self.Data_WDLLabelSmoothing = config_data.get('WDLLabelSmoothing', 0.0)
    # HistoryMaskFraction (2026-12-04; after Chessformer): in TRAINING batches each position has, independently with
    # this probability, its history hidden: history boards 1..7 := the current board and the repetition flags 104..111
    # := 0 (exactly a position without history under the loaders' fill-in convention; see history_mask.py). Applied by
    # train.py to the fetched batch on the device, for TPG and DirectFromV6 sources alike; the net, eval and export are
    # untouched. 0 / absent = off (nothing is drawn, the batch is not touched).
    self.Data_HistoryMaskFraction = float(config_data.get('HistoryMaskFraction', 0) or 0)
    if not 0.0 <= self.Data_HistoryMaskFraction <= 1.0:
      raise ValueError(f'HistoryMaskFraction must be in [0, 1], got {self.Data_HistoryMaskFraction}')
    # SquareBytesUnsigned (2026-11-13): read the TPG square bytes as UNSIGNED (byte / 100), as both engines feed
    # them. Default False = the loader's historical signed view (bytes above 127 become negative: the rule-50
    # channel 116 for counts >= 64), so existing configs and checkpoints are unaffected. Applies to TPGDataset
    # (primary and secondary). The DirectFromV6 loader builds its floats itself and has always produced the
    # unsigned value for rule-50 (min(count, 100) / 50), so it is unaffected by this key -- with False a TPG run and
    # a V6 run therefore differ on that channel, with True they agree. A net must be SERVED with the conversion it
    # was trained with (the lc0ex builder front end converts signed today and needs the matching switch).
    self.Data_SquareBytesUnsigned = bool(config_data.get('SquareBytesUnsigned', False))
    # Optional secondary TPG dir for mixed-corpus training. When set, batches are
    # interleaved with the primary at the configured ratio (e.g. 19 → 19 primary
    # batches per 1 secondary). Default: None / 0 = single-source (legacy behaviour).
    self.Data_TrainingFilesDirectory2 = config_data.get('TrainingFilesDirectory2', None)
    self.Data_RatioSet1ToSet2 = int(config_data.get('RatioSet1ToSet2', 0))
    # 2026-09-09: on CheckpointResumeFromFileName, continue every corpus's shard stream
    # exactly where the checkpoint left it (reads <ckpt>.datastream.json written next to
    # each checkpoint; consumed shards excluded, in-progress shards fast-forwarded).
    # Default on; set false to get the old behaviour (stream restarts at shard 0).
    self.Data_ResumeDataStream = bool(config_data.get('ResumeDataStream', True))
    # DirectFromV6 knobs (v6_dataset.py); None = fall back to env/default.
    # These live in the DATA config (review finding 15: the opt-config
    # bootstrap bridge alone made the recipe's data-config examples no-ops).
    self.Data_V6SkipCount = config_data.get('V6SkipCount', None)
    self.Data_V6SampleSlots = config_data.get('V6SampleSlots', None)   # rotating disjoint slots (v6_dataset), 0 = off
    # q-deviation targets computed per game by the V6 loader (ported from the TPG generator,
    # 2026-10-05). Opt-in: false keeps the old behaviour (loss scaled to 0 on V6).
    _qd = config_data.get('V6QDeviationTargets', False)
    if not isinstance(_qd, bool):
      raise ValueError(f'V6QDeviationTargets must be a JSON boolean, got {_qd!r}')
    self.Data_V6QDeviationTargets = _qd
    self.Data_V6ShufflePool = config_data.get('V6ShufflePool', None)
    self.Data_V6StreamPool = config_data.get('V6StreamPool', None)       # streaming shuffle pool (v6_dataset), steady output
    self.Data_V6MaxResultQDelta = config_data.get('V6MaxResultQDelta', None)

    # Initialize class members from config_exec
    self.Exec_ID = config_exec.get('ID', 'TEST')
    self.Exec_DeviceType = config_exec.get('DeviceType', 'CUDA')
    self.Exec_DeviceIDs = config_exec.get('DeviceIDs', [0])
    self.Exec_DataType = config_exec.get('DataType', 'BFloat16')
    self.Exec_UseFP8 = config_exec.get('UseFP8', False)
    # One-off torch.profiler window on rank 0 (2026-10-07; train.py): ProfileSteps micro-batches starting at micro-batch
    # ProfileStartBatch, report to <OUTPUTS>/logs/<ID>_profile.txt; training continues normally. 0 = off.
    self.Exec_ProfileSteps = int(config_exec.get('ProfileSteps', 0) or 0)
    self.Exec_ProfileStartBatch = int(config_exec.get('ProfileStartBatch', 300) or 300)
    self.Exec_DropoutRate = config_exec.get('DropoutRate', 0)
    self.Exec_DropoutDuringInference = config_exec.get('DropoutDuringInference', False)
    self.Exec_EngineType = config_exec.get('EngineType', 0)
    self.Exec_SaveNetwork1FileName = config_exec.get('SaveNetwork1FileName', None)
    self.Exec_SaveNetwork2FileName = config_exec.get('SaveNetwork2FileName', None)
    self.Exec_ActivationMonitorDumpSkipCount = config_exec.get('ActivationMonitorDumpSkipCount', 0)
    self.Exec_SupplementaryStat = config_exec.get('SupplementaryStat', None)
    self.Exec_TrackFinalLayerIntrinsicDimensionality = config_exec.get('TrackFinalLayerIntrinsicDimensionality', False)
    self.Exec_MonitorActivationStats = config_exec.get('MonitorActivationStats', False)
    self.Exec_ExportOnly = config_exec.get('ExportOnly', False)
    self.Exec_TestFlag = config_exec.get('TestFlag', False)
    self.Exec_TestValue = config_exec.get('TestValue', 0)
    # Optional post-export command per checkpoint ONNX (serving_export.py); absent = no-op.
    self.Exec_ServingExportCommand = config_exec.get('ServingExportCommand', None)
    self.Exec_ServingExportTimeoutSeconds = int(config_exec.get('ServingExportTimeoutSeconds', 3600) or 3600)

    # Initialize class members from config_opt
    self.Opt_LoRARankDivisor = config_opt.get('LoRARankDivisor', 0)
    self.Opt_LoRARestrictPolicyValueOnly = config_opt.get('LoRARestrictPolicyValueOnly', False)
    self.Opt_LoRARestrictValueOnly = config_opt.get('LoRARestrictValueOnly', False)
    self.Opt_NumTrainingPositions = config_opt.get('NumTrainingPositions', 10_000_000)
    self.Opt_BatchSizeForwardPass = config_opt.get('BatchSizeForwardPass', 2048)
    self.Opt_BatchSizeBackwardPass = config_opt.get('BatchSizeBackwardPass', 2048)
    self.Opt_Optimizer = config_opt.get('Optimizer', 'AdamW')
    self.Opt_CheckpointResumeFromFileName = config_opt.get('CheckpointResumeFromFileName')
    # CheckpointResumeAllowNewParameters (2026-11-13, resume_new_params.py): allow CheckpointResumeFromFileName to load
    # a checkpoint that LACKS exactly the parameters a newly enabled net switch adds (NBT-BT6 hybrid: reader
    # parameters of inner layers that gain the relation / pair / edge terms, the shared smolgen). Those start at
    # their from-scratch init, which is an exact identity (checked); every other mismatch is refused. The optimiser
    # state of all existing parameters is kept, the new ones start without state. Default false = strict load.
    # Leaving it true on later resumes of the same run is harmless (nothing is new then).
    self.Opt_CheckpointResumeAllowNewParameters = bool(config_opt.get('CheckpointResumeAllowNewParameters', False))
    if self.Opt_CheckpointResumeAllowNewParameters and not self.Opt_CheckpointResumeFromFileName:
      raise ValueError('CheckpointResumeAllowNewParameters needs CheckpointResumeFromFileName')
    self.Opt_CheckpointFrequencyNumPositions = config_opt.get('CheckpointFrequencyNumPositions', 200_000_000)
    self.Opt_PyTorchCompileMode = config_opt.get('PyTorchCompileMode', "max-autotune")
    self.Opt_WeightDecay = config_opt.get('WeightDecay', 0.01)
    # WeightDecayHeads (2026-12-04): decoupled weight decay of the 2-D weight matrices of the OUTPUT HEADS (policy,
    # value, value2, HL-Gauss, uncertainty, moves-left, q-deviation heads and the move-token policy readout; the list
    # is wd_partition.HEAD_WEIGHT_DECAY_FAMILY), used INSTEAD of WeightDecay for those tensors. Biases, norm gains and
    # everything outside the list keep their treatment. The decay per step is lr * wd with the tensor's own lr (any
    # LearningRateHeadsRatio / LearningRateBaseHeads included). None / absent = off (WeightDecay everywhere, the same
    # optimizer groups as before). Under Muon it is a per-tensor scale on the group decay: needs WeightDecay > 0.
    _wdh = config_opt.get('WeightDecayHeads', None)
    self.Opt_WeightDecayHeads = None if _wdh is None else float(_wdh)
    if self.Opt_WeightDecayHeads is not None and self.Opt_WeightDecayHeads < 0:
      raise ValueError(f'WeightDecayHeads must be >= 0 (or null = off), got {self.Opt_WeightDecayHeads}')
    self.Opt_LearningRateBase = config_opt.get('LearningRateBase', 0.0005)
    # LR-decay shape and floor (TRAINING_RECOMMENDATIONS.md §4). 'linear'
    # (default) = legacy behavior; 'cosine' = half-cosine from the decay start
    # to the floor — combined with LRBeginDecayAtFractionComplete 0.0 this is
    # the reference no-plateau shape (warmup, then cosine over the whole run).
    # LRMinFactor = floor as a fraction of peak (legacy hardcoded 0.05;
    # reference practice 0.10).
    self.Opt_LRDecayShape = (config_opt.get('LRDecayShape', 'linear') or 'linear').strip().lower()
    assert self.Opt_LRDecayShape in ('linear', 'cosine'), f"LRDecayShape must be 'linear' or 'cosine', got {self.Opt_LRDecayShape!r}"
    _lrmf = config_opt.get('LRMinFactor')   # (_cfg_num is defined further down)
    self.Opt_LRMinFactor = 0.05 if _lrmf is None else float(_lrmf)
    # Split-LR (Muon only): separate absolute rate for the internal-AdamW group
    # (heads/embeddings/norms/biases); the Muon trunk keeps LearningRateBase.
    # None/absent = legacy single-rate. CONFIG-ONLY (no env override by design).
    self.Opt_LearningRateBaseHeads = config_opt.get('LearningRateBaseHeads', None)
    # Family LR ratios (split-LR program 2026-08-20): multiplicative on base LR,
    # name-family targeted regardless of Muon/AdamW membership (Kovax runs 1/3
    # on heads). Mutually exclusive with LearningRateBaseHeads.
    self.Opt_LearningRateHeadsRatio = config_opt.get('LearningRateHeadsRatio', None)
    self.Opt_LearningRateCouplingsRatio = config_opt.get('LearningRateCouplingsRatio', None)
    # Third LR group (2026-08-24, dev-box finding on the srv_576_16 A/B): absolute
    # peak LR for tensors the ACTIVE MuonAdamWScope moved OUT of Muon relative to
    # the reference partition ('all-non-trunk') — under 'ffn-only' the attention
    # qkv/proj and smolgen matrices. Without this they run in the internal-AdamW
    # group at the MUON base rate (or at LearningRateBaseHeads, dragging heads
    # along), so partition and LR were not separable in the A/B. None/absent =
    # legacy behavior. CONFIG-ONLY (no env override by design).
    self.Opt_LearningRateBaseMovedAdamW = config_opt.get('LearningRateBaseMovedAdamW', None)
    # Muon momentum decoupling (Muon only): historically Beta1 fed BOTH the
    # Muon SGD-momentum and the internal-AdamW beta1, so the reference combo
    # (Muon momentum 0.95 + Adam beta1 0.9, Kovax live configs) was
    # inexpressible. MuonMomentum overrides the Muon side only; None/absent =
    # legacy coupling (momentum = Beta1). MuonAdamWEps exposes the internal
    # AdamW epsilon (legacy hardcoded 1e-8; reference uses 1e-7).
    _mm = config_opt.get('MuonMomentum')
    self.Opt_MuonMomentum = None if _mm is None else float(_mm)
    _mae = config_opt.get('MuonAdamWEps')
    self.Opt_MuonAdamWEps = None if _mae is None else float(_mae)
    # MuonHonorNoDecay (Muon only, 2026-09-10): apply weight decay only to the
    # decay partition of wd_partition.py (2-D weights); norm gains, biases and the
    # zero-init couplings get wd 0 as under AdamW. Legacy/absent = False (Muon
    # decays every parameter; both 640x12 prod runs and hr07 up to 1.1B trained so).
    _hnd = config_opt.get('MuonHonorNoDecay')
    self.Opt_MuonHonorNoDecay = False if _hnd is None else bool(_hnd)
    # MuonHonorNoDecayScope (2026-09-12): which part of the no_decay set the flag
    # honours. 'all' (default) = every no_decay param at wd 0. 'trunk' = only the
    # trunk family (transformer_layer.* and embedding_layer.*) at wd 0; everything
    # under move_tokens.* and the heads keeps the group wd. Motivation: on the 8B
    # run 'all' freed the decoder's biases/norms and the per-move policy bias
    # (mt_pol_bias RMS +48 % in 400M) and policy regressed both on puzzles and
    # in-distribution while value gained; 'trunk' keeps the trunk freeing (the
    # plausible value source) and re-regularises the policy path. CONFIG-ONLY.
    _hnds = (config_opt.get('MuonHonorNoDecayScope', 'all') or 'all').strip().lower()
    assert _hnds in ('all', 'trunk'), f"MuonHonorNoDecayScope must be 'all' or 'trunk', got {_hnds!r}"
    if _hnds != 'all' and not self.Opt_MuonHonorNoDecay:
      print(f"[config] WARNING: MuonHonorNoDecayScope={_hnds!r} is INERT because MuonHonorNoDecay is false "
            f"(nothing is exempted from weight decay)", flush=True)
    self.Opt_MuonHonorNoDecayScope = _hnds
    # MuonHyperball (Muon only, 2026-09-10, arXiv 2606.16899): the Muon-partition matrices
    # (minus the no_decay/embedding-like set) train on a fixed-Frobenius-norm sphere with a
    # fixed relative update norm instead of weight decay. HyperballRelativeLR = the paper's
    # learning rate = relative step per optimizer step at peak (scheduled like LearningRateBase).
    # Reference for our recipe: the hr07 1.0B ckpt runs at a median relative Muon step of
    # 0.0014 (p10 0.0012, p90 0.0023) under lr 8e-4 / wd 0.01; a from-scratch 256x10 at lr 8e-4
    # starts at ~0.003. Required (no default) when enabled.
    _hb = config_opt.get('MuonHyperball')
    self.Opt_MuonHyperball = False if _hb is None else bool(_hb)
    _hbl = config_opt.get('HyperballRelativeLR')
    self.Opt_HyperballRelativeLR = None if _hbl is None else float(_hbl)
    if self.Opt_MuonHyperball:
      assert self.Opt_HyperballRelativeLR is not None and self.Opt_HyperballRelativeLR > 0, \
        'MuonHyperball requires HyperballRelativeLR (relative step per optimizer step at peak, e.g. 0.0014)'
    # Muon partition scope (Muon only): which params the internal AdamW gets.
    #   'all-non-trunk' (legacy default): everything outside transformer_layer —
    #       whole heads (incl. hidden 2-D fc), embeddings, norms, biases.
    #   'final-only' (dje-style): only final output layers (fcFinal / single-Linear
    #       aux heads), embeddings, LoRA adapters and 1-D params; head hidden
    #       matrices train under Muon like the trunk.
    #   'all-non-trunk+decoder' (2026-09-04 ideation T1-1): as all-non-trunk PLUS the move-token
    #       decoder body (block matrices, w_in, write-back q/kv) under Muon. Without it the
    #       decoder trains under the internal AdamW group at the MUON peak rate (the 576-A/B trap).
    self.Opt_MuonAdamWScope = config_opt.get('MuonAdamWScope', 'all-non-trunk')
    # LearningRateDecoderRatio (2026-09-04 ideation T1-1): per-param LR ratio for every
    # `move_tokens.` parameter (both optimizer branches), riding the schedule. None = off.
    _dr = config_opt.get('LearningRateDecoderRatio', None)
    self.Opt_LearningRateDecoderRatio = None if _dr is None else float(_dr)
    # (UseMoveTokens guard for this key lives in the NetDef section: the opt block is parsed first.)
    if 'LRWarmupPhaseMultiplier' in config_opt:
      # Present in older prod configs; read by NOTHING in train.py (warmup = min(100M, 5 %)).
      print('[config] WARNING: LRWarmupPhaseMultiplier is not implemented and is IGNORED (warmup = num_warmup_positions())', flush=True)
    # Hard-position replay buffer (0 = off). An online ring buffer of the
    # highest-value-KL batch rows (measured by the LIVE net each step); a
    # fraction of every subsequent batch is replaced with buffered hard rows so
    # difficult positions are revisited under evolving trunk states instead of
    # seen once. Buffer churns continuously (unlike a fixed replay set, which
    # is the known puzzle-overfit failure mode). CONFIG-ONLY by design.
    #   HardReplayBufferSize: max rows held (CPU memory ~40KB/row).
    #   HardReplayFraction:   share of each batch replaced by replayed rows.
    #   HardReplayMaxReuse:   evict an entry after this many replays.
    # NOTE on parsing: `x or default` is only used where 0 IS the off-switch;
    # parameters where an explicit 0 is a plausible intentional value use
    # None-checked parsing so user zeros are respected.
    def _cfg_num(key, default, cast=float):
      _v = config_opt.get(key)
      return cast(default if _v is None else _v)
    self.Opt_HardReplayBufferSize = int(config_opt.get('HardReplayBufferSize', 0) or 0)
    self.Opt_HardReplayFraction = _cfg_num('HardReplayFraction', 0.125)
    self.Opt_HardReplayMaxReuse = _cfg_num('HardReplayMaxReuse', 8, int)
    # ---- Selection / dosing (see train.py replay block) -------------------
    # HardReplayMinKL: ABSOLUTE admission floor on per-row value KL (0 = off,
    # legacy relative top-k). The legacy selector is a pure RANK: it always fills
    # its quota, so as the net improves "the hardest 12.5%" becomes progressively
    # less hard and the buffer fills with almost-understood rows. Measured
    # 2026-08-19 on T91: at a 12.5% quota the LOWEST admitted row had KL 0.124
    # against a corpus median of 0.012. Learnability rises monotonically with
    # ABSOLUTE KL and has no upper cutoff (improvement vs corpus baseline, top
    # band = most learnable):
    #     KL 0.00-0.05 (74.2% of rows) 0.6x | 0.05-0.15 1.8x | 0.15-0.40 2.1x
    #     KL 0.40-1.00 ( 2.8% of rows) 2.8x | 1.00-2.50 5.2x
    # 0.4 excludes everything at or below 2.1x and admits ~3.4% of the stream.
    # An absolute floor also makes the treatment SELF-LIMITING: admissions fall
    # as the net improves, instead of permanently displacing 12.5% of every batch
    # (the fixed displacement is the surviving explanation for why the 2026-08-18
    # arm generalised worse while fitting its own distribution fine).
    self.Opt_HardReplayMinKL = _cfg_num('HardReplayMinKL', 0.0)
    # HardReplayReuseTarget: desired mean reuse (0 = off, legacy fixed injection
    # at HardReplayFraction). Mean reuse is EXACTLY injected/admitted by flow
    # conservation, so injection is sized as target x realised admissions rather
    # than as a fixed batch share -- which both pins the dose and lets replay
    # VOLUME taper with the floor above. HardReplayFraction remains a hard cap on
    # injection. NOTE: buffer size does NOT affect reuse (it cancels); it only
    # sets residency/diversity. HardReplayMaxReuse must stay comfortably ABOVE
    # this target -- at MaxReuse == target occupancy is a neutral random walk and
    # below it the buffer starves and injection silently falls under the cap.
    self.Opt_HardReplayReuseTarget = _cfg_num('HardReplayReuseTarget', 0.0)
    # HardReplayStartFraction: hold replay OFF until this fraction of training is
    # done (0 = from step 0). Measured 2026-08-19 on the 1B ctrl checkpoints: the
    # hard set TURNS OVER early, so focusing on it early wastes the budget on rows
    # ordinary training resolves by itself. Of the rows hardest at 100M, 54.3% had
    # fallen below KL 0.4 by 900M (median 0.890 -> 0.354). Stability of the top-3%
    # set, measured against the 900M net: 45.7% @100M, 46.7% @300M, 64.9% @500M,
    # 76.4% @700M — the jump is between 300M and 500M, which is why 0.5 is the
    # natural cut rather than an arbitrary one.
    self.Opt_HardReplayStartFraction = _cfg_num('HardReplayStartFraction', 0.0)
    # HardReplaySelector: what makes a row "hard".
    #   'valuekl' (default): per-row value-KL vs the search target, admitted above
    #       HardReplayMinKL. Measured result (2026-08-19, two arms): this diet
    #       damages value calibration — the selected rows are value-extreme and
    #       8x oversampling shifts the value head's gradient composition.
    #   'topn': the position has a CLEAR solution the net misranks. Admission:
    #       target's best move prob > HardReplayTopNPBest (unambiguous answer)
    #       AND |W-L| > HardReplayTopNMinAbsQ (not a drawish position where many
    #       moves tie and the target argmax is search noise)
    #       AND the best move is NOT among the net's HardReplayTopN highest-
    #       ranked moves. "Ranked moves" means moves with SEARCH VISITS
    #       (target > 0) — a visited-moves proxy for legality, the same
    #       convention as losses.py and the offline calibration, and strictly
    #       conservative (can only under-admit) vs a true legal mask. Changing
    #       it to true legality would silently invalidate the calibration below.
    #       Measured on ctrl@600M (N=3, pbest 0.5, absq 0.4): 1.45% of the
    #       stream (dose 8 feasible), value-EASY (median value-KL 0.0023 vs
    #       0.0102 corpus — no value-diet damage), and ~70% of the population
    #       is STILL misranked at 1B under ordinary training: real headroom,
    #       unlike the value-hard set where 54% self-resolved.
    #   Internal score = top-N margin: logit(Nth best ranked move) minus
    #   logit(target best move). >0 = fails containment (admit); exit on
    #   re-score when contained by more than HardReplayTopNExitMargin
    #   (hysteresis, same role as the 0.5x floor drop in 'valuekl' mode).
    #   NOTE parse rule: None-checked (a user zero must reach the validator and
    #   fail loudly there, not be silently replaced by the default).
    _sel_raw = config_opt.get('HardReplaySelector')
    self.Opt_HardReplaySelector = 'valuekl' if _sel_raw is None else str(_sel_raw)
    self.Opt_HardReplayTopN = _cfg_num('HardReplayTopN', 3, int)
    self.Opt_HardReplayTopNPBest = _cfg_num('HardReplayTopNPBest', 0.5)
    self.Opt_HardReplayTopNMinAbsQ = _cfg_num('HardReplayTopNMinAbsQ', 0.4)
    self.Opt_HardReplayTopNExitMargin = _cfg_num('HardReplayTopNExitMargin', 0.5)
    # For the selector-mismatch guard in train.py: were any topn knobs
    # EXPLICITLY present in the json (as opposed to defaulted)?
    self.Opt_HardReplayTopNKeysPresent = any(
      k in config_opt for k in ('HardReplayTopN', 'HardReplayTopNPBest',
                                'HardReplayTopNMinAbsQ', 'HardReplayTopNExitMargin'))
    # EMA / SWA weight averaging (lc0-style capped running average; 0 = off).
    # Every EMAPeriodSteps optimizer steps: ema = ema*(n/(n+1)) + w*(1/(n+1)),
    # n = min(n+1, EMAMaxN) — i.e. an EMA whose momentum saturates at
    # 1 - 1/(EMAMaxN+1). Each checkpoint additionally exports the EMA weights
    # as <name>_<numpos>ema.onnx alongside the raw ones. lc0's TF reference
    # ships swa_steps=100 / swa_max_n=10 and PUBLISHES the averaged nets
    # ("-swa-" files); our post-hoc 3-ckpt averaging measured +34/+29 Elo value
    # at zero policy cost on collapse-phase endpoints (2026-08-06). EMA state
    # is NOT persisted across resume (re-warms from current weights, ~1k steps).
    self.Opt_EMAPeriodSteps = int(config_opt.get('EMAPeriodSteps', 0) or 0)
    self.Opt_EMAMaxN = _cfg_num('EMAMaxN', 10, int)
    # HL-Gauss categorical value head (0 = off): auxiliary softmax-CE over a
    # Gaussian histogram of q = w - l in [-1,1] — fine-grained value-resolution
    # signal (see ceres_net.py). Training-only head, stripped at export.
    self.Opt_HLGaussWeight = float(config_opt.get('HLGaussWeight', 0) or 0)
    self.Opt_HLGaussBuckets = int(config_opt.get('HLGaussBuckets', 32) or 32)
    self.Opt_HLGaussSigmaScale = _cfg_num('HLGaussSigmaScale', 0.75)  # explicit 0 = one-hot buckets (lc0 degenerate case)
    # Mirror-consistency value regularizer + focal value weighting: config is
    # authoritative; the CERES_VALUE_MIRROR_CONS_* / CERES_VALUE_FOCAL_GAMMA
    # env vars remain as FALLBACK (used only when the config field is 0/absent)
    # so launch scripts from the env era keep working across resumes.
    self.Opt_MirrorConsWeight = float(config_opt.get('MirrorConsistencyWeight', 0) or 0)
    self.Opt_MirrorConsFraction = float(config_opt.get('MirrorConsistencyFraction', 0) or 0)
    # Mirror-consistency HYSTERESIS controller ("symmetry thermostat"; 0 =
    # static always-on). When the smoothed mirror loss falls below AutoLow the
    # term drops to a probe every ProbeSteps optimizer steps (~0.1-0.5% cost);
    # if a probe's smoothed level exceeds AutoHigh (e.g. decay-phase sharpening
    # reintroduces asymmetry) full per-step enforcement resumes automatically.
    # Thresholds calibrated against s6 (2026-08-07): highest observed smoothed
    # mirror loss WITH enforcement active was 0.0035 — so High sits just below
    # that (drift alarm before reaching known-bad territory) and Low well
    # below the normal operating level.
    # PRIVATE VALUE FRONT-END (2026-08-09 comparative audit, finding #1;
    # 0 = legacy shared front-end). When > 0, the value family (value1,
    # value2, unc, hlg) reads its OWN per-square projection D -> C channels
    # (flattened 64*C), lc0-style, instead of the policy-shared doubly-
    # compressed headPremap/headSharedLinear vector. The shared front-end is
    # optimized predominantly by the policy gradient, so the legacy value
    # head drinks through policy's straw (typ. 256-dim shared vs lc0's 2048
    # private) — the suspected structural seat of the value deficit.
    # Reference C=32. Incompatible with vda/gtab modes (asserted).
    self.Opt_ValueHeadChannels = int(config_opt.get('ValueHeadChannels', 0) or 0)
    # How the private channels reach the value heads:
    #   'replace' (default, from-scratch): value_head/value2/unc/hlg read the
    #       private 64*C vector INSTEAD of the shared one. Changes head input
    #       widths, so a checkpoint that predates the flag cannot be loaded —
    #       correct for from-scratch, useless for fine-tuning an existing net.
    #   'inject' (fine-tune): head input widths are UNCHANGED. The private
    #       vector goes through its own zero-initialized projection that is
    #       ADDED to the value head's hidden pre-activation. Algebraically this
    #       is exactly concatenating the private features onto the head's input
    #       (fc([shared, priv]) == fc_shared(shared) + W_priv @ priv), but as a
    #       separate module it needs no weight surgery: every pre-existing key
    #       loads unchanged and the net is BIT-IDENTICAL to the base at step 0
    #       (zero-init), which is what a LoRA/fine-tune resume requires.
    #       Applies to value1 + value2 only (the heads the hypothesis is about);
    #       unc/hlg keep the shared input so a served net's aux-head calibration
    #       is not disturbed. The injectors are full-rank and NOT LoRA-wrapped —
    #       they start at exactly zero contribution, so they cannot damage the
    #       base net no matter how hard they train, and rank-limiting them would
    #       throttle the very pathway under test.
    self.Opt_ValueHeadChannelsMode = str(config_opt.get('ValueHeadChannelsMode', 'replace') or 'replace').lower()
    if self.Opt_ValueHeadChannelsMode not in ('replace', 'inject'):
      raise ValueError(f"Unsupported ValueHeadChannelsMode: {self.Opt_ValueHeadChannelsMode!r} (use 'replace' or 'inject')")
    # Uncertainty head SELF-ERROR mode (audit finding #2; 0 = legacy): train
    # unc toward the STUDENT's own realized squared value error
    # (q_pred - q_target)^2, detached — lc0 semantics — instead of the
    # teacher-time |DeltaQVersusV| data field. Self-calibrating; downstream
    # sigma consumers (optimistic policy) then use sqrt(unc). SERVING NOTE:
    # the exported ONNX 'unc' output changes UNITS in this mode (sigma^2, not
    # |dQ| sigma-scale) with no marker in the artifact — any serving-side
    # UncertaintyV consumer must sqrt() it. Document per-net when serving.
    self.Opt_UncSelfError = int(config_opt.get('UncSelfError', 0) or 0)
    # Optimistic-policy aux head (lc0 vdapda-branch port; 0 = off): a separate
    # training-only policy head whose CE is weighted sigmoid((z - Strength) *
    # Alpha) with z = (target_q - predicted_q) / (predicted_sigma + 1e-5) —
    # i.e. trained only where the value head UNDERESTIMATES the outcome,
    # in units of the net's own uncertainty (unc head). lc0 defaults 2.0/3.0.
    self.Opt_OptimisticPolicyWeight = float(config_opt.get('OptimisticPolicyWeight', 0) or 0)
    self.Opt_OptimisticPolicyStrength = _cfg_num('OptimisticPolicyStrength', 2.0)
    self.Opt_OptimisticPolicyAlpha = _cfg_num('OptimisticPolicyAlpha', 3.0)
    # Serve-time blend of the optimistic head into the exported policy output
    # (0 = pure vanilla, 1 = full swap — what lc0 ships). Logit-space blend
    # applied ONLY in eval/export mode, BEFORE any ray-context add (rc stays
    # unscaled). Training is untouched. Baked into the ONNX graph at export,
    # so per-lambda comparisons = re-export the same checkpoint with different
    # values (ExportOnly). Requires OptimisticPolicyWeight > 0 (head must
    # exist and be trained).
    self.Opt_OptimisticPolicyServeBlend = _cfg_num('OptimisticPolicyServeBlend', 0.0)
    # Data-format / survival-sidecar settings (TPGV3, AuxFeaturesPerSquare,
    # SquareBytes, SquareBytes2, AuxChannelIndices, ShuffleSeed,
    # TargetSidecar, V7XSidecar, SurvivalHorizon, SurvivalTargetWeight,
    # SurvivalLossBuckets, SurvivalCaptureWeight), the stream-routing keys
    # (SecondaryLoss*Mult, MixProloguePositions, FileMirrorAug, KeepDrawProb)
    # and the generic "Env" object are NOT parsed here: they are consumed at
    # import time by module-level reads, so train.py bridges them from this
    # JSON into os.environ BEFORE importing those modules (see the config->env
    # bootstrap at the top of train.py; JSON booleans/int-floats/lists are
    # normalized to the string forms the consumers parse). CERES_* env vars
    # remain as fallback for keys absent from the config.
    # CAVEAT: only train.py has the bootstrap — standalone tools
    # (recover_export*.py, reconvert_onnx.py, scripts/*) are still env-only
    # and need the CERES_* vars exported manually.
    # Soft-policy aux head (KataGo "auxiliary soft policy target"): config-first
    # with env fallback (CERES_SOFT_POLICY_WEIGHT/_TEMP). ServeBlend composes
    # with the optimistic blend as a three-way logit mix (sum of blends <= 1).
    self.Opt_SoftPolicyWeight = float(config_opt.get('SoftPolicyWeight', 0) or 0)
    self.Opt_SoftPolicyTemp = float(config_opt.get('SoftPolicyTemp', 0) or 0)  # 0 = env/default 4
    self.Opt_SoftPolicyServeBlend = _cfg_num('SoftPolicyServeBlend', 0.0)
    self.Opt_MirrorConsProbeSteps = int(config_opt.get('MirrorConsProbeSteps', 0) or 0)
    self.Opt_MirrorConsAutoLow = _cfg_num('MirrorConsAutoLow', 0.0015)
    self.Opt_MirrorConsAutoHigh = _cfg_num('MirrorConsAutoHigh', 0.003)
    self.Opt_ValueFocalGamma = float(config_opt.get('ValueFocalGamma', 0) or 0)
    # Run seed for weight init / dropout / sampling (see train.py). None = the
    # historical behaviour of no seeding at all. Pair with the ShuffleSeed key
    # (bridged to CERES_SHUFFLE_SEED, governs data order) when two arms must
    # differ only by the mechanism under test.
    self.Opt_TorchSeed = config_opt.get('TorchSeed', None)
    # DDP communication tuning — only matters when the run is comm-bound, which
    # in practice means ranks spanning more than one NVLink island (see
    # DDP_MULTI_GPU.md). Both default to the previous behaviour.
    #   DDPBucketCapMB   gradient bucket size in MB (0/absent = PyTorch's 25)
    #   DDPBF16Compress  send gradients as bf16 (halves the payload)
    self.Opt_DDPBucketCapMB = config_opt.get('DDPBucketCapMB', 0)
    self.Opt_DDPBF16Compress = bool(config_opt.get('DDPBF16Compress', False))
    # DDPManualGradSync (2026-10-07, grad_sync.py): no DDP wrapper; gradients accumulate locally and are averaged across
    # ranks ONCE per optimizer step (DDP static_graph all-reduces every micro-step). DDPBF16Compress applies to it too.
    self.Opt_DDPManualGradSync = bool(config_opt.get('DDPManualGradSync', False))
    # MuonDistributed (2026-10-07, muon.py enable_distributed): Newton-Schulz per matrix on one owner rank, updates
    # broadcast; bit-identical to the replicated step, ~1/world of the NS compute per rank.
    self.Opt_MuonDistributed = bool(config_opt.get('MuonDistributed', False))
    # Per-head Muon (Muon only, Kimi K3-style): orthogonalize each attention head's
    # projection block independently (qkv per-head x per-projection on the linear
    # path / per-projection on the nonlinear path; q2/k2/v2/q2b per-head rows;
    # W_h per-head input columns) instead of one NS step over the full fused matrix.
    # False/absent = legacy full-matrix orthogonalization.
    self.Opt_MuonPerHeadAttention = bool(config_opt.get('MuonPerHeadAttention', False))
    # Per-head QK-clip (Kimi K2 MuonClip, kept in the K3 recipe): after each
    # optimizer step, any attention head whose max pre-softcap logit exceeded
    # this threshold gets its Q/K projection rows rescaled by sqrt(tau/max).
    # Weight-level -> zero inference cost, no export divergence, inert once
    # training is stable. 0/null/absent = off. Typical tau ~ SoftCapCutoff
    # territory (e.g. 100); ineffective (and skipped) under UseQKNorm.
    self.Opt_QKClipTau = float(config_opt.get('QKClipTau', 0) or 0)
    # MoveStreamNormScaleMax (2026-12-07): cap on |gain| of the move-stream blocks' norm layers, applied after every
    # optimizer step (MoveStreamBlock.clamp_norm_scales). 0 / absent = off. The gains sit outside the QK-clip and grew
    # without bound in the write attention of the 768x20 run (2 -> 17.7 from 300M to 700M).
    self.Opt_MoveStreamNormScaleMax = float(config_opt.get('MoveStreamNormScaleMax', 0) or 0)
    if self.Opt_MoveStreamNormScaleMax < 0:
      raise ValueError(f'MoveStreamNormScaleMax must be >= 0 (0 = off), got {self.Opt_MoveStreamNormScaleMax}')
    # POLICY/VALUE GRADIENT-CONFLICT PROBE (0/absent = off): every N optimizer steps,
    # differentiate the policy-family and value-family loss subtotals SEPARATELY and
    # report the cosine between the two gradients on the parameters they share, plus
    # the value/policy gradient-norm ratio. Measures the late-phase see-saw directly
    # instead of inferring it from gate tables, and — because the trunk, the shared
    # head front-end and the embedding are reported separately — says WHERE the two
    # objectives compete: a negative cosine confined to headPremap/headSharedLinear
    # is the shared-front-end bottleneck, a negative cosine in the trunk is not
    # fixable by any head-side change.
    #
    # Costs two extra backward passes on probe steps only (~2/N overhead; N=500 is
    # well under 1%), measured on the first micro-batch of the accumulation group.
    # Purely diagnostic: it uses torch.autograd.grad, which returns gradients instead of
    # accumulating into .grad — verified by snapshotting every parameter's .grad across
    # the probe block and finding it unchanged on every probe step. (A run-level A/B
    # cannot show this: two byte-identical runs of this trainer already diverge on their
    # own, so a probe-on/probe-off weight comparison measures only that noise.)
    #
    # READ IT BINNED. The per-step cosine is genuinely noisy — a 5-probe toy run spanned
    # -0.44 to +0.53 on the trunk — because each probe is one micro-batch. The signal
    # being hunted (does the angle go negative as the anneal proceeds?) is a trend over
    # tens of probes, so average over bins exactly as with the TRAIN-log diagnostics.
    #
    # Requires single GPU and PyTorchCompileMode off (same constraints as the older
    # per-head gradient-norm logging: extra backwards desync DDP's reducer, and
    # compiled autograd rejects the retained graph). To read a production run's LATE
    # phase, resume its checkpoint uncompiled for a few million positions with this on.
    self.Opt_GradConflictProbeSteps = int(config_opt.get('GradConflictProbeSteps', 0) or 0)
    self.Opt_LRBeginDecayAtFractionComplete = config_opt.get('LRBeginDecayAtFractionComplete', 0.25)
    # LRKnots (2026-09-11, optional): [[fraction_complete, factor], ...] = piecewise-
    # linear LR between the hold and the final decay (see lr_schedule.py). The last
    # knot's fraction must equal LRBeginDecayAtFractionComplete; the final decay
    # (LRDecayShape) then runs from the last knot's factor to LRMinFactor. Absent =
    # legacy hold-then-decay. CONFIG-ONLY.
    self.Opt_LRKnots = _validate_lr_knots(config_opt.get('LRKnots'), self.Opt_LRBeginDecayAtFractionComplete,
                                          self.Opt_LRMinFactor, self.Opt_NumTrainingPositions)
    # One-off mid-run REWARM (2026-10-07; lr_schedule.rewarm_factor): LR x linear ramp LRRewarmMinFactor -> 1 over
    # [LRRewarmStartPos, LRRewarmStartPos + LRRewarmPositions). Absolute window, so a later crash-resume past it is
    # unaffected. For resuming with a fresh optimizer state (new head => param-group mismatch). 0 = off.
    from lr_schedule import validate_rewarm as _validate_rewarm
    _rmf = config_opt.get('LRRewarmMinFactor', None)
    (self.Opt_LRRewarmStartPos, self.Opt_LRRewarmPositions, self.Opt_LRRewarmMinFactor) = _validate_rewarm(
        config_opt.get('LRRewarmStartPos', 0), config_opt.get('LRRewarmPositions', 0), 0.1 if _rmf is None else _rmf,
        self.Opt_NumTrainingPositions)
    self.Opt_Beta1 = config_opt.get('Beta1', 0.90)
    self.Opt_Beta2 = config_opt.get('Beta2', 0.98)
    self.Opt_Beta3 = config_opt.get('Beta3', 0.9999)
    self.Opt_Alpha = config_opt.get('Alpha', 5)
    self.Opt_GradientClipLevel = config_opt.get('GradientClipLevel', 1.0)
    self.Opt_LossValueMultiplier = config_opt.get('LossValueMultiplier', 0.5)
    self.Opt_LossValue2Multiplier = config_opt.get('LossValue2Multiplier', 0.0)
    self.Opt_LossValueDMultiplier = config_opt.get('LossValueDMultiplier', 0.0)
    self.Opt_LossValue2DMultiplier = config_opt.get('LossValue2DMultiplier', 0.0)
    self.Opt_LossUncertaintyPolicyMultiplier = config_opt.get('LossUncertaintyPolicyMultiplier', 0.0)
    self.Opt_LossActionMultiplier = config_opt.get('LossActionMultiplier', 0.0)
    self.Opt_LossActionUncertaintyMultiplier = config_opt.get('LossActionUncertaintyMultiplier', 0.0)
    self.Opt_LossQDeviationMultiplier = config_opt.get('LossQDeviationMultiplier', 0.0)    
    self.Opt_LossPolicyMultiplier = config_opt.get('LossPolicyMultiplier', 1)
    self.Opt_LossMLHMultiplier = config_opt.get('LossMLHMultiplier', 0)
    self.Opt_LossUNCMultiplier = config_opt.get('LossUNCMultiplier', 0)

    # KL-divergence anchor (RLHF-style reference-model regularization).
    # When KLAnchorRefCheckpoint is set and at least one weight is > 0,
    # train.py loads a frozen reference and adds beta * KL(student || ref) per batch.
    self.Opt_KLAnchorRefCheckpoint = config_opt.get('KLAnchorRefCheckpoint', None)
    self.Opt_KLAnchorPolicyWeight = config_opt.get('KLAnchorPolicyWeight', 0.0)
    self.Opt_KLAnchorValueWeight = config_opt.get('KLAnchorValueWeight', 0.0)

    self.Opt_TestValue = config_opt.get('TestValue', 0)

    # Initialize class members from config_net_def
    self.NetDef_TrainOn4BoardSequences = config_net_def.get('TrainOn4BoardSequences', False)
    if not self.NetDef_TrainOn4BoardSequences:
      self.Opt_LossActionMultiplier = 0
      self.Opt_LossActionUncertaintyMultiplier = 0
      self.Opt_LossValueDMultiplier = 0
      self.Opt_LossValue2DMultiplier = 0

    self.NetDef_ModelDim = config_net_def.get('ModelDim', 256)
    self.NetDef_NumLayers = config_net_def.get('NumLayers', 8)
    # Plan 3: per-position chess-specific attention bias (piece-attack patterns
    # + static square-pair geometry). When True, a single PieceRelationBias
    # module is constructed and its output is added to attention logits in
    # every encoder layer. Default False reduces to baseline behaviour.
    self.NetDef_UsePieceRelationBias = config_net_def.get('UsePieceRelationBias', False)
    # Visibility edge bias v2 (Kovax visibility program): pairwise edge channels
    # + per-layer form-A attention-logit bias, optional B/C content gates.
    # CONFIG-ONLY by design (no env override): these change the parameter tree,
    # so they must live in the net config for checkpoints to be reloadable and
    # re-exportable from config alone (same rationale as LearningRateBaseHeads).
    # Ray attention bias (the pre-VisEdge slider-only edge bias). Config field
    # added 2026-08-14 per the config-over-env rule; the legacy
    # CERES_RAY_ATTENTION_BIAS env var is RETIRED and asserts in ceres_net
    # (the transitional fallback ended with the 2026-08 prod ray6 200M run).
    self.NetDef_UseRayAttentionBias = config_net_def.get('UseRayAttentionBias', False)
    self.NetDef_UseVisEdgeBias = config_net_def.get('UseVisEdgeBias', False)
    self.NetDef_VisEdgeFamilies = config_net_def.get('VisEdgeFamilies', 'vis,xray,pinray')
    self.NetDef_VisEdgeGates = config_net_def.get('VisEdgeGates', '')
    self.NetDef_VisEdgeSharedProjection = config_net_def.get('VisEdgeSharedProjection', False)
    # Graph-route heads (2026-08 tactical program): gated exact routing over the
    # visibility edge channels; requires UseVisEdgeBias (see ceres_net).
    self.NetDef_UseGraphRouteHeads = config_net_def.get('UseGraphRouteHeads', False)
    # Soft-min ("AND-logic") value-aggregation heads (2026-08 tactical program):
    # first k heads/layer aggregate V by attention-weighted soft minimum.
    # ARCH key (changes aggregation from step 0), not a zero-init add-on. 0 = off.
    self.NetDef_SoftMinHeads = config_net_def.get('SoftMinHeads', 0)
    self.NetDef_SoftMaxAggHeads = config_net_def.get('SoftMaxAggHeads', 0)
    self.NetDef_UseHeadLogitTemp = config_net_def.get('UseHeadLogitTemp', False)
    # Attention normalizer of the trunk attentions (2026-10-08): 'softmax' (default) or 'softpick' = rectified softmax
    # (arXiv 2504.20966): ReLU(e^x - 1) / (sum |e^x - 1| + eps). Rows may sum to < 1 (a head can attend nowhere: no
    # attention sinks / massive activations). ARCH key (changes the function from step 0). Not with SinkLogit,
    # DiffAttention or SoftMin/SoftMaxAgg heads.
    self.NetDef_AttentionNorm = str(config_net_def.get('AttentionNorm', 'softmax') or 'softmax').lower()
    if self.NetDef_AttentionNorm not in ('softmax', 'softpick'):
      raise ValueError(f"AttentionNorm must be 'softmax' or 'softpick' (got {self.NetDef_AttentionNorm!r})")
    self.NetDef_UseTacticalCodebook = config_net_def.get('UseTacticalCodebook', False)
    self.NetDef_UseKingDistChannels = config_net_def.get('UseKingDistChannels', False)
    self.NetDef_UseSpectralPE = config_net_def.get('UseSpectralPE', False)
    self.NetDef_UseDualPlane = config_net_def.get('UseDualPlane', False)
    self.NetDef_DualPlaneSoftMinHeads = config_net_def.get('DualPlaneSoftMinHeads', 2)
    self.NetDef_DualPlanePolicyDecode = config_net_def.get('DualPlanePolicyDecode', False)
    self.NetDef_DualPlaneDim = config_net_def.get('DualPlaneDim', 128)
    self.NetDef_DualPlaneLayers = config_net_def.get('DualPlaneLayers', 2)
    self.NetDef_DualPlaneInterleave = config_net_def.get('DualPlaneInterleave', False)
    self.NetDef_DualPlaneSurvivalAux = config_net_def.get('DualPlaneSurvivalAux', 0.0)
    self.NetDef_DualPlaneSurvivalK = config_net_def.get('DualPlaneSurvivalK', 4)
    self.NetDef_DualPlaneValueAttention = config_net_def.get('DualPlaneValueAttention', 0)
    # Candidate-value read (N3, 2026-08-25): K>0 = value1/value2 read the top-K
    # DETACHED policy candidates (mover-token + move-edge + degrees), zero-init.
    self.NetDef_DualPlaneCandidateValue = config_net_def.get('DualPlaneCandidateValue', 0)
    # Candidate-attention re-score (N1, 2026-08-25): K>0 = top-K detached policy
    # candidates become move tokens with mutual attention (+ piece tokens); a
    # zero-init scalar re-score is added onto the K logits. Architecture-side
    # comparative move scoring — no loss/target change.
    self.NetDef_DualPlaneCandidateAttention = config_net_def.get('DualPlaneCandidateAttention', 0)
    # Check-chain decode (N2, 2026-08-25): composed check/flight move channels
    # (mate-pattern geometry), zero-init into the move score.
    self.NetDef_DualPlaneCheckChain = config_net_def.get('DualPlaneCheckChain', False)
    # Gated plane-injects (A, 2026-08-25): sigma(W_g*fS_value) x value pool-injects.
    self.NetDef_DualPlaneGatedInjects = config_net_def.get('DualPlaneGatedInjects', False)
    self.NetDef_DualPlaneVictimDecode = config_net_def.get('DualPlaneVictimDecode', False)
    self.NetDef_MoveEdgeDecode = config_net_def.get('MoveEdgeDecode', False)
    self.NetDef_DualPlaneRelDegrees = config_net_def.get('DualPlaneRelDegrees', False)
    self.NetDef_MoveDegreeDecode = config_net_def.get('MoveDegreeDecode', False)
    # ⛔ TRT-UNSERVABLE: 46x slower under TensorRT (measured 2026-08-22, matched
    # pair, cached engine, both orders, independently reproduced). ORT shows the
    # arithmetic is free — it is the per-sample weight matmul that TRT cannot
    # compile well. Research-only; never enable for a net that will be served.
    # Full analysis and servable redesigns in dual_plane.py.
    self.NetDef_DualPlaneRelGains = config_net_def.get('DualPlaneRelGains', False)
    self.NetDef_DualPlaneRelDegrees2 = config_net_def.get('DualPlaneRelDegrees2', False)
    # Boelge 1 (2026-08-28): vektdelt blokk-dybde i P-planet. (Diff-attention i
    # P-blokkene ble bygget og SLETTET samme dag: policy-noeytral @10M og
    # TRT-doed 54x — RelGains-klassen.)
    # SMOLBASIS (2026-08-31, Kovax-idé): K>0 erstatter smolgen-generatoren med
    # statisk tabellbank + per-lags koeffisienter.
    self.NetDef_SmolgenStaticBasisK = int(config_net_def.get('SmolgenStaticBasisK', 0) or 0)
    self.NetDef_SmolgenStaticMode = int(config_net_def.get('SmolgenStaticMode', 0) or 0)
    # PDA config-ifisert 2026-08-31 (vda-laerdommen: mekanismer skal ha config-
    # noekkel, ikke env-only). None-sjekket: eksplisitt 0 slaar env-fallbacken.
    _pda = config_net_def.get('PolicyDepthAttention', None)
    self.NetDef_PolicyDepthAttention = None if _pda is None else int(_pda)
    # Boelge 9 (2026-08-30): levende kanter som trunk-attention-bias (fase-splittet plan).
    self.NetDef_DualPlaneEdgeToTrunkMask = config_net_def.get('DualPlaneEdgeToTrunkMask', False)
    # FJERNET 09-01 (boelge 10-12-fasit): trunk-EGT (begge dietter), begge
    # doer-formene og triangel-formen skuffet paa gates/EPS og er SLETTET.
    # Hoylytt avvisning (BlockRepeat-konvensjonen): gamle configs skal feile
    # synlig, ikke stille miste mekanismen sin.
    for _dead in ('DualPlaneTrunkEGT', 'DualPlaneTrunkEGTLogit',
                  'DualPlaneMultDoor', 'DualPlaneMultDoorPostNorm',
                  'DualPlaneTriangle'):
      if config_net_def.get(_dead):
        raise ValueError(_dead + ' er FJERNET (boelge 10-12, 2026-09-01): mekanismen er slettet - '
                         'se project_dual_plane_concept for fasit. Fjern noekkelen fra configen.')
    # Boelge 12-overlever: trippel-ATTENTION i planet (TGT ICML-24-vinnerformen,
    # replikert > triangel hos oss). bool True = alle P-blokker; int N = siste N.
    self.NetDef_DualPlaneTripletAttention = config_net_def.get('DualPlaneTripletAttention', False)
    if (not isinstance(self.NetDef_DualPlaneTripletAttention, bool)
        and int(self.NetDef_DualPlaneTripletAttention) < 0):
      raise ValueError('DualPlaneTripletAttention: int-formen maa vaere >= 0 (N = siste N P-blokker)')
    self.NetDef_DualPlaneTripletHeads = int(config_net_def.get('DualPlaneTripletHeads', 4) or 4)
    # Boelge 13 / P3 (2026-09-02): trippel-FORM. '' / 'tgt' = dagens additive
    # score + verdi fra EN kant (naermest TGTs aggregasjonsform); 'et' = Edge-
    # Transformer-formen (q.k-score over delt node + KOMPONERT verdi V1 E_ik (.) V2 E_kj).
    self.NetDef_DualPlaneTripletForm = str(config_net_def.get('DualPlaneTripletForm', '') or '')
    # Boelge 13 / P2: ikke-null fast-noekkel-init av kant-LESERNE (rel_proj, eu_out,
    # eu_deg, ta_out, e2t_proj) — bryter produktregel-kaskaden. 0 = null-init (default).
    self.NetDef_DualPlaneReaderInit = float(config_net_def.get('DualPlaneReaderInit', 0) or 0)
    # MOVE-TOKEN DECODER (design B, 2026-09-02, move_tokens.py): action-centric
    # read-out — one token per in-graph pseudo-legal from-to pair, small decoder
    # (self-attn among moves + cross-attn to squares + FFN), policy = per-token
    # logits scattered to 1858 (owns the policy; MLP head bypassed), value =
    # zero-init inject of pooled move state. Config-only.
    self.NetDef_UseMoveTokens = bool(config_net_def.get('UseMoveTokens', False))
    self.NetDef_MoveTokenDim = int(config_net_def.get('MoveTokenDim', 160) or 160)
    self.NetDef_MoveTokenLayers = int(config_net_def.get('MoveTokenLayers', 3) or 3)
    self.NetDef_MoveTokenHeads = int(config_net_def.get('MoveTokenHeads', 4) or 4)
    self.NetDef_MoveTokenFFNMult = int(config_net_def.get('MoveTokenFFNMult', 2) or 2)
    self.NetDef_MoveTokenMax = int(config_net_def.get('MoveTokenMax', 128) or 128)
    self.NetDef_MoveTokenValueInject = bool(config_net_def.get('MoveTokenValueInject', True))
    self.NetDef_MoveTokenPolBias = bool(config_net_def.get('MoveTokenPolBias', True))
    self.NetDef_MoveTokenRichFeatures = bool(config_net_def.get('MoveTokenRichFeatures', False))
    self.NetDef_MoveTokenValuePool = str(config_net_def.get('MoveTokenValuePool', 'meanmax') or 'meanmax')
    self.NetDef_MoveTokenValuePoolDetach = bool(config_net_def.get('MoveTokenValuePoolDetach', True))
    # X-program items 3/4 (2026-09-03): post-move square attention per block; learned value query token.
    self.NetDef_MoveTokenPostMove = bool(config_net_def.get('MoveTokenPostMove', False))
    # 2026-09-15: MoveTokenPostMoveBlocks = list of decoder block indices that get post-move ('all'/absent = every
    # block). Last-block-only ([MoveTokenLayers-1]) is the cheap serving form (full form: 12.5 % EPS on 256x10).
    _pmb = config_net_def.get('MoveTokenPostMoveBlocks', None)
    if _pmb in (None, 'all', ''):
      self.NetDef_MoveTokenPostMoveBlocks = None
    else:
      if not self.NetDef_MoveTokenPostMove:
        raise ValueError('MoveTokenPostMoveBlocks is set but MoveTokenPostMove is off (silent no-op refused)')
      if not isinstance(_pmb, (list, tuple)):
        raise ValueError(f"MoveTokenPostMoveBlocks must be 'all' or a list of block indices, got {_pmb!r}")
      _pmb = [int(i) for i in _pmb]
      _nl = int(self.NetDef_MoveTokenLayers)
      if not _pmb or len(set(_pmb)) != len(_pmb) or any(i < 0 or i >= _nl for i in _pmb):
        raise ValueError(f'MoveTokenPostMoveBlocks must be unique block indices in [0, MoveTokenLayers={_nl}), got {_pmb!r}')
      self.NetDef_MoveTokenPostMoveBlocks = sorted(_pmb)
    self.NetDef_MoveTokenValueQuery = bool(config_net_def.get('MoveTokenValueQuery', False))
    # 2026-09-04 ideation T1-2 / T1-3: opponent-reply keys in the decoder self-attention
    # (MoveTokenOppMax = number of opponent candidate tokens, 0 = off; MoveTokenOppPool =
    # also pool them into the value inject) and the move->square write-back before the heads.
    self.NetDef_MoveTokenOppMax = int(config_net_def.get('MoveTokenOppMax', 0) or 0)
    self.NetDef_MoveTokenOppPool = bool(config_net_def.get('MoveTokenOppPool', False))
    self.NetDef_MoveTokenWriteBack = bool(config_net_def.get('MoveTokenWriteBack', False))
    # 2026-09-08 'value in the decoder' arms (see move_tokens.py): expected value under the
    # policy over the tokens added to the WDL logits (zero-init direction), and per-block
    # square update (write-back after every decoder block, next block reads updated squares).
    self.NetDef_MoveTokenExpectedValue = bool(config_net_def.get('MoveTokenExpectedValue', False))
    self.NetDef_MoveTokenSquareUpdate = bool(config_net_def.get('MoveTokenSquareUpdate', False))
    # 2026-09-11 RELATIONAL BIAS (move_tokens.REL_NAMES) — CLOSED ARM, null at 25M/256, kept for plumbing reuse (boot WARNING
    # states the verdict). Learned per-head additive score bias in the
    # decoder self-attention over static pairwise move relations (same mover / same target / adjacency /
    # alignment of the squares involved). Zero-init, TRT-static, a few dozen params per block.
    self.NetDef_MoveTokenRelBias = bool(config_net_def.get('MoveTokenRelBias', False))
    if self.NetDef_MoveTokenRelBias:
      print('[config] WARNING: MoveTokenRelBias is a ' + 'CLOSED ARM (2026-09-11, 256x10 + dm256x4 @25M vs bit-paired control): NULL on training loss and on the TensorRT puzzle gate (policy/pT3 |z| < 2, mate value z -2.0), rg2700 KLD worse (+0.04), 0.91x EPS, although the relation weights grow large (same_to/same_from RMS ~0.8). The decoder is not relation-starved. Kept for reuse of the relation plumbing only; enabling it most likely will NOT move the needle.', flush=True)
    if self.NetDef_MoveTokenRelBias and self.NetDef_MoveTokenOppMax > 0:
      raise ValueError('MoveTokenRelBias with MoveTokenOppMax > 0: the bias covers own-move keys only (refused)')
    # 2026-09-11 TRUNK LAYER MIX (see move_tokens.py) — CLOSED ARM, null at 25M/256, kept for plumbing reuse (boot WARNING
    # states the verdict). The decoder reads the final trunk state plus
    # zero-init per-channel-gained, RMS-normalised intermediate states. 'all' = post-embedding +
    # after every layer except the last; or a list of effective layer indices k (0 = post-
    # embedding, k = after layer k, 1 <= k < NumLayers; the final layer is the base). Absent = off.
    _mix_raw = config_net_def.get('MoveTokenTrunkMix', None)
    _n_layers = int(self.NetDef_NumLayers)   # effective depth (LoopCount-expanded), parsed above with its default
    if _mix_raw in (None, False, 0, '', [], 'none', 'off'):
      self.NetDef_MoveTokenTrunkMix = []
    elif _mix_raw == 'all':
      if _n_layers < 2:
        raise ValueError(f"MoveTokenTrunkMix 'all' needs NumLayers >= 2 (got {_n_layers}): no intermediate state to mix")
      self.NetDef_MoveTokenTrunkMix = list(range(0, _n_layers))
    elif isinstance(_mix_raw, (list, tuple)):
      _ks = [int(k) for k in _mix_raw]
      if len(set(_ks)) != len(_ks) or any(k < 0 or k >= _n_layers for k in _ks):
        raise ValueError(f'MoveTokenTrunkMix must be unique layer indices in [0, NumLayers) (0 = post-embedding; '
                         f'the final layer is the base), got {_mix_raw!r} with NumLayers {_n_layers}')
      self.NetDef_MoveTokenTrunkMix = sorted(_ks)
    else:
      raise ValueError(f"MoveTokenTrunkMix must be 'all' or a list of layer indices, got {_mix_raw!r}")
    if self.NetDef_MoveTokenTrunkMix:
      print('[config] WARNING: MoveTokenTrunkMix is a ' + 'CLOSED ARM (2026-09-11, 256x10 + dm256x4 @25M vs bit-paired control): NULL on training loss and on the TensorRT puzzle gate (policy/pT3 |z| < 2), rg2700 KLD worse (+0.04), 0.91x EPS. The decoder is not input-starved. Kept for reuse of the plumbing only; enabling it most likely will NOT move the needle.', flush=True)
    if self.NetDef_MoveTokenSquareUpdate and self.NetDef_MoveTokenWriteBack:
      raise ValueError('MoveTokenSquareUpdate writes back at every block; MoveTokenWriteBack is redundant (refused)')
    # EXPORT-TIME GRAPH FOLDS (export_folds.py; 2026-09-04): 'none' | 'mt' | 'ffn' | 'all'.
    # 'mt' = decoder attention-scale + pre-norm scale folds: exact, measured +6-8 % EPS in EB
    # on the 700M prod net. 'ffn' (SwiGLU gate|up fusion) measured EPS-neutral/negative; kept
    # for A/B only. Applies to every export of the run (train-time and recover_export).
    # ExportFP32Islands (2026-10-01, TRT-11 / strongly-typed serving): which subgraphs of the exported
    # FP16 ONNX are wrapped in Cast(fp32)..Cast(fp16) pairs (fp32_islands.py). 'norms' (default) =
    # every RMSNorm chain -- the protection a pre-norm/NBT trunk needs (x*x overflows fp16 past |x|>256);
    # 'softmax' is a separate, default-OFF island because Casts around Softmax block TensorRT's fused
    # MHA kernel. Env CERES_EXPORT_FP32_ISLANDS overrides the config (e.g. for A/B exports).
    _isl_raw = config_net_def.get('ExportFP32Islands', 'norms')
    _isl = ','.join(_isl_raw) if isinstance(_isl_raw, (list, tuple)) else str(_isl_raw or 'none')
    _isl = _isl.replace(' ', '').lower()
    self.NetDef_ExportFP32Islands = tuple(sorted(set(x for x in _isl.split(',') if x and x != 'none')))
    if any(x not in ('norms', 'softmax') for x in self.NetDef_ExportFP32Islands):
      raise ValueError(f"ExportFP32Islands must be a comma list of norms|softmax or 'none', got {_isl!r}")
    self.NetDef_ExportFolds = str(config_net_def.get('ExportFolds', 'none') or 'none')
    if self.NetDef_ExportFolds not in ('none', 'mt', 'ffn', 'all'):
      raise ValueError(f"ExportFolds must be none|mt|ffn|all, got {self.NetDef_ExportFolds!r}")
    if self.NetDef_ExportFolds in ('mt', 'all') and not self.NetDef_UseMoveTokens:
      raise ValueError(f"ExportFolds={self.NetDef_ExportFolds!r} but UseMoveTokens is off (nothing to fold there; use 'ffn' or 'none')")
    if os.environ.get('CERES_EXPORT_FOLD'):
      raise ValueError('CERES_EXPORT_FOLD is retired: set "ExportFolds" in the NetDef config (none|mt|ffn|all)')
    if self.NetDef_MoveTokenOppPool and self.NetDef_MoveTokenOppMax <= 0:
      raise ValueError('MoveTokenOppPool is set but MoveTokenOppMax is 0 (silent no-op refused)')
    if self.NetDef_MoveTokenOppMax > 0 and self.NetDef_MoveTokenRichFeatures:
      raise ValueError('MoveTokenOppMax with MoveTokenRichFeatures: rich features are own-move features (not defined for opponent tokens)')
    if self.NetDef_MoveTokenValuePool not in ('meanmax', 'policy', 'both'):
      raise ValueError(f'MoveTokenValuePool must be meanmax|policy|both, got {self.NetDef_MoveTokenValuePool!r}')
    if not self.NetDef_UseMoveTokens:
      # Prefix rule (2026-09-11 review): every NetDef MoveToken* key is a decoder knob, so a hand-kept
      # tuple only drifts; this also catches misspelt MoveToken* keys.
      _stray = sorted(k for k in config_net_def if k.startswith('MoveToken'))
      if _stray:
        raise ValueError(f'{", ".join(_stray)} is set but UseMoveTokens is off — silent no-op refused')
      if getattr(self, 'Opt_LearningRateDecoderRatio', None) is not None:
        raise ValueError('LearningRateDecoderRatio is set but UseMoveTokens is off (silent no-op refused)')
      if getattr(self, 'Opt_MuonAdamWScope', None) == 'all-non-trunk+decoder':
        raise ValueError("MuonAdamWScope 'all-non-trunk+decoder' but UseMoveTokens is off (silent no-op refused)")
    self.NetDef_DualPlaneEdgeToTrunk = config_net_def.get('DualPlaneEdgeToTrunk', False)
    # Boelge 6 (2026-08-29): laert kant-oppdatering i P-blokkene (EGT-halvdelen).
    self.NetDef_DualPlaneEdgeUpdate = config_net_def.get('DualPlaneEdgeUpdate', False)
    # BOELGE 13 / P1 (2026-09-02, "Edge Stream Diagnosis"): PAR-SUPERVISJON paa
    # planets laerte kant-tilstand. Diagnosen: kantene har aldri hatt et eget
    # treningsmaal (TGT mister 13 % uten avstandstapet; AF2 distogram; EGT
    # aux-avstand) — hos oss naar gradienten kantene bare via null-initierte
    # lesere -> softmax -> e2t (160 params). Tre noekler:
    #   DualPlaneEdgeAuxWithhold  familier (subset av VisEdgeFamilies) som
    #       FJERNES fra planets input og i stedet blir BCE-MAAL for kant-
    #       tilstanden (Kovax' anti-substitusjonsform: maalet kan bare naas
    #       ved aa KOMPONERE det, ikke lese det av). Uten aux-vekt = "withheld
    #       control"-armen (samme input, ingen supervisjon).
    #   DualPlaneEdgeAuxDetach    probe-modus: hodet trener, planet faar INGEN
    #       gradient fra aux (stop-gradient) — maaler dekodbarhet, ikke laering.
    #   opt LossDualPlaneEdgePiMultiplier   pi-kant: soeke-policyens masse paa
    #       brikke-par-trekk (fra-brikke -> til-brikke) + null-boette, CE.
    #   opt LossDualPlaneEdgeRelMultiplier  BCE paa de tilbakeholdte familiene.
    # Kun trening; eksportgrafen er uendret (null serving-kost).
    self.NetDef_DualPlaneEdgeAuxWithhold = str(config_net_def.get('DualPlaneEdgeAuxWithhold', '') or '')
    self.NetDef_DualPlaneEdgeAuxDetach = bool(config_net_def.get('DualPlaneEdgeAuxDetach', False))
    self.Opt_LossDualPlaneEdgePiMultiplier = float(config_opt.get('LossDualPlaneEdgePiMultiplier', 0) or 0)
    # X-program item 2 (2026-09-02): auxiliary CE on the bypassed MLP policy head while
    # move tokens own the served policy - the trunk gets the old dense policy gradient
    # in addition to the token path. Training-only; zero serving cost.
    self.Opt_LossMoveTokenAuxMLPMultiplier = float(config_opt.get('LossMoveTokenAuxMLPMultiplier', 0) or 0)
    if self.Opt_LossMoveTokenAuxMLPMultiplier > 0 and not self.NetDef_UseMoveTokens:
      raise ValueError('LossMoveTokenAuxMLPMultiplier > 0 but UseMoveTokens is off - the MLP head IS the policy there (silent no-op refused)')
    # Value-ORDER head on the move tokens (2026-09-04 ideation T1-4): a training-only
    # scalar per token trained with the Plackett-Luce/ListMLE order loss toward the
    # target's top-K visit order. Routes the PXpl value gain around the policy
    # softmax (PL 1.0 on the policy logits hurt CE calibration; this scalar is never
    # served). 0 = off.
    self.Opt_LossMoveTokenValueOrderMultiplier = float(config_opt.get('LossMoveTokenValueOrderMultiplier', 0) or 0)
    self.Opt_MoveTokenValueOrderTopK = int(config_opt.get('MoveTokenValueOrderTopK', 5) or 5)
    if self.Opt_LossMoveTokenValueOrderMultiplier > 0 and not self.NetDef_UseMoveTokens:
      raise ValueError('LossMoveTokenValueOrderMultiplier > 0 but UseMoveTokens is off (silent no-op refused)')
    if 'MoveTokenValueOrderTopK' in config_opt and self.Opt_LossMoveTokenValueOrderMultiplier <= 0:
      raise ValueError('MoveTokenValueOrderTopK is set but LossMoveTokenValueOrderMultiplier is 0 (silent no-op refused)')
    # 2026-09-16: rank the move tokens toward the search's per-move VALUE (v8 child
    # table) instead of its visit mass. Needs a v8 corpus via DirectFromV6 — nothing
    # else can supply child_q. Verified at the call site, not here, because only the
    # dataset knows what it actually produced.
    self.Opt_MoveTokenValueOrderUseChildQ = bool(config_opt.get('MoveTokenValueOrderUseChildQ', False))
    if self.Opt_MoveTokenValueOrderUseChildQ and self.Opt_LossMoveTokenValueOrderMultiplier <= 0:
      raise ValueError('MoveTokenValueOrderUseChildQ is set but LossMoveTokenValueOrderMultiplier is 0 (silent no-op refused)')
    if self.Opt_MoveTokenValueOrderUseChildQ and self.Data_SourceType != 'DirectFromV6':
      raise ValueError(f'MoveTokenValueOrderUseChildQ requires SourceType DirectFromV6 with a v8 corpus '
                       f'(got {self.Data_SourceType!r}; TPG records carry no per-move q)')
    # Relative visit floor for a slot to be a RANKED target (child-q ordering only).
    # 0.05 = the child must have at least 5 % of the best-searched child's visits.
    self.Opt_MoveTokenValueOrderMinVisits = float(config_opt.get('MoveTokenValueOrderMinVisits', 0) or 0)
    if self.Opt_MoveTokenValueOrderMinVisits > 0 and not self.Opt_MoveTokenValueOrderUseChildQ:
      raise ValueError('MoveTokenValueOrderMinVisits needs MoveTokenValueOrderUseChildQ (silent no-op refused)')
    # SOFT-POLICY READOUT ON THE MOVE TOKENS (2026-11-12): a second, training-only 4-slot readout on the decoder's
    # output tokens, trained by CE toward the temperature-flattened policy target (p^(1/T), renormalized; the
    # KataGo / Lc0-BT4 auxiliary soft policy, weight 8 and T 4 there). Unlike SoftPolicyWeight (a flat MLP head on
    # the shared head front-end, which a move-token net's policy never reads) this puts the dense move-ordering
    # gradient into the decoder and the trunk states the real policy readout uses. Never exported.
    # UNVISITED moves get soft target 0 (still unmasked), as in Lc0 where they are 0 in the data. Our targets floor
    # every legal move instead: the TPG corpora at the row's one-visit unit (measured on T80_v2 11-12: ~0.0015-0.0025,
    # 18 of 28 legal moves per row sit on it), the V6 loader at 0.0005. p^(1/4) would lift that floor to ~0.2 of the
    # top move's weight PER legal move, i.e. a near-uniform target. Rule (ceres_net): entries at the row minimum
    # (within 2 %) are the floor when at least two moves share it and it is not the whole row. Genuine one-visit
    # moves in TPG data are indistinguishable from the floor and are dropped with it.
    self.Opt_LossMoveTokenSoftPolicyMultiplier = float(config_opt.get('LossMoveTokenSoftPolicyMultiplier', 0) or 0)
    self.Opt_MoveTokenSoftPolicyTemp = float(config_opt.get('MoveTokenSoftPolicyTemp', 4))
    if self.Opt_LossMoveTokenSoftPolicyMultiplier < 0 or self.Opt_MoveTokenSoftPolicyTemp < 1:
      raise ValueError('LossMoveTokenSoftPolicyMultiplier must be >= 0 and MoveTokenSoftPolicyTemp >= 1')
    if self.Opt_LossMoveTokenSoftPolicyMultiplier > 0 and not self.NetDef_UseMoveTokens:
      raise ValueError('LossMoveTokenSoftPolicyMultiplier > 0 but UseMoveTokens is off (silent no-op refused)')
    if 'MoveTokenSoftPolicyTemp' in config_opt and self.Opt_LossMoveTokenSoftPolicyMultiplier <= 0:
      raise ValueError('MoveTokenSoftPolicyTemp is set but LossMoveTokenSoftPolicyMultiplier is 0 (silent no-op refused)')
    # OPTIMISTIC POLICY in the move-token decoder (2026-12-26). The flat optimistic head (OptimisticPolicyWeight) cannot
    # be served on a move-token net; this is the same idea as a second readout of the decoder's tokens:
    #   LossMoveTokenOptimisticPolicyMultiplier  weight of w * CE on the readout, w = sigmoid((z - Strength) * Alpha),
    #       z = (target q - predicted q) / predicted sigma (OptimisticPolicyStrength / OptimisticPolicyAlpha, lc0 2 / 3):
    #       trained only where the value head underestimates the outcome. Needs the uncertainty head.
    #   MoveTokenOptimisticServeBlend  l in [0, 1]: served policy = (1 - l) * vanilla + l * optimistic (logits), written
    #       into the export as one readout with blended weights. 0 = the plain net. One checkpoint can be exported at
    #       several l.
    self.Opt_LossMoveTokenOptimisticPolicyMultiplier = float(config_opt.get('LossMoveTokenOptimisticPolicyMultiplier', 0) or 0)
    self.Opt_MoveTokenOptimisticServeBlend = float(config_opt.get('MoveTokenOptimisticServeBlend', 0) or 0)
    #   MoveTokenOptimisticDetach  (bool, default false) the readout reads the detached token states: its loss trains
    #       only the readout, the rest of the net trains exactly as without it (for switching it on in a running net).
    self.Opt_MoveTokenOptimisticDetach = config_opt.get('MoveTokenOptimisticDetach', False)
    if not isinstance(self.Opt_MoveTokenOptimisticDetach, bool):
      raise ValueError(f'MoveTokenOptimisticDetach must be true or false, got {self.Opt_MoveTokenOptimisticDetach!r}')
    if self.Opt_MoveTokenOptimisticDetach and self.Opt_LossMoveTokenOptimisticPolicyMultiplier <= 0:
      raise ValueError('MoveTokenOptimisticDetach is set but LossMoveTokenOptimisticPolicyMultiplier is 0 (silent no-op refused)')
    if self.Opt_LossMoveTokenOptimisticPolicyMultiplier < 0 or not 0.0 <= self.Opt_MoveTokenOptimisticServeBlend <= 1.0:
      raise ValueError('LossMoveTokenOptimisticPolicyMultiplier must be >= 0 and MoveTokenOptimisticServeBlend in [0, 1]')
    if self.Opt_LossMoveTokenOptimisticPolicyMultiplier > 0:
      if not self.NetDef_UseMoveTokens:
        raise ValueError('LossMoveTokenOptimisticPolicyMultiplier > 0 but UseMoveTokens is off (silent no-op refused)')
      if not float(config_opt.get('LossUNCMultiplier', 0) or 0) > 0:
        raise ValueError('LossMoveTokenOptimisticPolicyMultiplier needs the uncertainty head (LossUNCMultiplier > 0)')
    elif self.Opt_MoveTokenOptimisticServeBlend > 0:
      raise ValueError('MoveTokenOptimisticServeBlend is set but LossMoveTokenOptimisticPolicyMultiplier is 0 (no readout to blend)')
    # MINIMAX READOUT: per-move value and value-after-reply heads folded into the policy
    # logit (architecture, not an aux readout). NetDef because it changes the graph.
    self.NetDef_MoveTokenMinimax = bool(config_net_def.get('MoveTokenMinimax', False))
    self.Opt_LossMoveTokenMinimaxMultiplier = float(config_opt.get('LossMoveTokenMinimaxMultiplier', 0) or 0)
    if self.NetDef_MoveTokenMinimax and not self.NetDef_UseMoveTokens:
      raise ValueError('MoveTokenMinimax needs UseMoveTokens (silent no-op refused)')
    if self.Opt_LossMoveTokenMinimaxMultiplier > 0 and not self.NetDef_MoveTokenMinimax:
      raise ValueError('LossMoveTokenMinimaxMultiplier > 0 but MoveTokenMinimax is off '
                       '(nothing to supervise; silent no-op refused)')
    if self.Opt_LossMoveTokenMinimaxMultiplier > 0 and self.Data_SourceType != 'DirectFromV6':
      raise ValueError('LossMoveTokenMinimaxMultiplier > 0 requires DirectFromV6 with a v8 corpus')
    # Regress the per-token scalar onto child q instead of ranking it. Mutually exclusive
    # with the ranking target: one scalar, one loss.
    self.Opt_LossMoveTokenQRegressionMultiplier = float(config_opt.get('LossMoveTokenQRegressionMultiplier', 0) or 0)
    if self.Opt_LossMoveTokenQRegressionMultiplier > 0:
      if self.Opt_LossMoveTokenValueOrderMultiplier > 0:
        raise ValueError('LossMoveTokenQRegressionMultiplier and LossMoveTokenValueOrderMultiplier both > 0 '
                         '(one scalar per token cannot serve both a ranking and a regression loss)')
      if not self.NetDef_UseMoveTokens:
        raise ValueError('LossMoveTokenQRegressionMultiplier > 0 but UseMoveTokens is off (silent no-op refused)')
      if self.Data_SourceType != 'DirectFromV6':
        raise ValueError(f'LossMoveTokenQRegressionMultiplier > 0 requires SourceType DirectFromV6 with a v8 '
                         f'corpus (got {self.Data_SourceType!r})')
    self.Opt_LossDualPlaneEdgeRelMultiplier = float(config_opt.get('LossDualPlaneEdgeRelMultiplier', 0) or 0)
    # DualPlaneBlockRepeat SLETTET 2026-08-29 (boelge 5): vektdelt dybde SKADET
    # den rike planen 2v2-seeds (mate-value 58/38 vs kzcaps 80/82) og var
    # noeytral paa fattig base — intet brukstilfelle igjen.
    assert int(config_net_def.get('DualPlaneBlockRepeat', 1) or 1) == 1,         'DualPlaneBlockRepeat er fjernet (falsifisert boelge 5) — bruk kz+dp192-oppskriften'
    self.NetDef_DualPlaneKingFlight = config_net_def.get('DualPlaneKingFlight', False)
    self.NetDef_DualPlaneKingZone = config_net_def.get('DualPlaneKingZone', False)
    self.NetDef_DualPlanePolicyGradScale = config_net_def.get('DualPlanePolicyGradScale', 1.0)
    # Opponent-policy aux (v7 OppPlayedIndex target; DirectFromV6 sources only)
    self.Opt_LossOppPolicyMultiplier = config_opt.get('LossOppPolicyMultiplier', 0)
    # Played-move action training (v7 q_after_played target; head is exported)
    self.Opt_LossActionPlayedMultiplier = config_opt.get('LossActionPlayedMultiplier', 0)
    # MOVE-TOKEN ACTION HEAD (2026-09-17): per-token WDL exported as the 'action' output Ceres consumes (TensorRT;
    # per-child FPU of unvisited children). NetDef because it changes the graph; the loss needs the v8 child table.
    self.NetDef_MoveTokenActionHead = bool(config_net_def.get('MoveTokenActionHead', False))
    self.Opt_LossMoveTokenActionMultiplier = float(config_opt.get('LossMoveTokenActionMultiplier', 0) or 0)
    if self.NetDef_MoveTokenActionHead and not self.NetDef_UseMoveTokens:
      raise ValueError('MoveTokenActionHead needs UseMoveTokens (silent no-op refused)')
    if self.Opt_LossMoveTokenActionMultiplier > 0 and not self.NetDef_MoveTokenActionHead:
      raise ValueError('LossMoveTokenActionMultiplier > 0 but MoveTokenActionHead is off (nothing to supervise)')
    if self.NetDef_MoveTokenActionHead and self.Opt_LossMoveTokenActionMultiplier <= 0:
      raise ValueError('MoveTokenActionHead is on but LossMoveTokenActionMultiplier is 0: an untrained head would be '
                       'exported as the action output Ceres acts on (silent no-op refused)')
    if self.Opt_LossMoveTokenActionMultiplier > 0 and self.Data_SourceType != 'DirectFromV6':
      raise ValueError(f'LossMoveTokenActionMultiplier > 0 requires SourceType DirectFromV6 with a v8 corpus '
                       f'(got {self.Data_SourceType!r}; the child table is the only per-move value target)')
    # Re-initialize parameters on resume (2026-10-05): name prefixes of model_nocompile parameters
    # (e.g. ["qdev_upper.", "qdev_lower."]) that get their FRESH construction-time init back after the
    # checkpoint load, with their optimizer state cleared. For heads that drifted untrained (q-deviation
    # heads on a V6 stretch) before their loss is switched back on. Every prefix must match.
    # ONE-SHOT (review 2026-10-05): applied only when the resumed checkpoint's file name equals
    # ReinitParamsOnResumeCheckpoint, so a later crash-resume with the same config does not wipe the heads again.
    self.Opt_ReinitParamsOnResume = list(config_opt.get('ReinitParamsOnResume', []) or [])
    self.Opt_ReinitParamsOnResumeCheckpoint = config_opt.get('ReinitParamsOnResumeCheckpoint', None)
    if not all(isinstance(x, str) and x for x in self.Opt_ReinitParamsOnResume):
      raise ValueError(f'ReinitParamsOnResume must be a list of non-empty name prefixes, got {self.Opt_ReinitParamsOnResume!r}')
    if self.Opt_ReinitParamsOnResume:
      if not self.Opt_ReinitParamsOnResumeCheckpoint or not isinstance(self.Opt_ReinitParamsOnResumeCheckpoint, str):
        raise ValueError('ReinitParamsOnResume needs ReinitParamsOnResumeCheckpoint = the checkpoint file name it applies to (one-shot)')
      if not self.Opt_CheckpointResumeFromFileName:
        raise ValueError('ReinitParamsOnResume needs CheckpointResumeFromFileName (fresh heads are already fresh)')
      if self.Opt_LoRARankDivisor:
        raise ValueError('ReinitParamsOnResume and LoRA are mutually exclusive (a re-initialized frozen base is not a fresh head)')
    # POST-HOC ACTION HEAD (2026-09-26): freeze EVERYTHING except move_tokens.act and train only the head on a
    # finished net, so policy/value stay bit-identical to the base checkpoint. No LoRA needed to trigger the freeze.
    self.Opt_TrainOnlyActionHead = bool(config_opt.get('TrainOnlyActionHead', False))
    if self.Opt_TrainOnlyActionHead:
      if not self.NetDef_MoveTokenActionHead or self.Opt_LossMoveTokenActionMultiplier <= 0:
        raise ValueError('TrainOnlyActionHead needs MoveTokenActionHead and LossMoveTokenActionMultiplier > 0')
      if not self.Opt_CheckpointResumeFromFileName:
        raise ValueError('TrainOnlyActionHead needs CheckpointResumeFromFileName (a head on a random net is meaningless)')
      if self.Opt_LoRARankDivisor:
        raise ValueError('TrainOnlyActionHead and LoRA are mutually exclusive (both decide what trains)')
      if self.Opt_QKClipTau > 0:
        raise ValueError('TrainOnlyActionHead needs QKClipTau 0: QK-clip rescales frozen attention weights after the '
                         'optimizer step, which would silently change the base net')
    # REPLY SUPERVISION of the opponent keys (2026-09-18): CE of one attention head toward the search's recorded reply +
    # Huber of the reply-attended readout toward reply q. Training-only losses; needs MoveTokenOppMax > 0 and a v8 corpus.
    self.NetDef_MoveTokenReplySup = bool(config_net_def.get('MoveTokenReplySup', False))
    self.Opt_LossMoveTokenReplyMultiplier = float(config_opt.get('LossMoveTokenReplyMultiplier', 0) or 0)
    self.Opt_LossMoveTokenReplyQMultiplier = float(config_opt.get('LossMoveTokenReplyQMultiplier', 0) or 0)
    _rep_any = self.Opt_LossMoveTokenReplyMultiplier > 0 or self.Opt_LossMoveTokenReplyQMultiplier > 0
    if self.NetDef_MoveTokenReplySup and not self.NetDef_UseMoveTokens:
      raise ValueError('MoveTokenReplySup needs UseMoveTokens (silent no-op refused)')
    if self.NetDef_MoveTokenReplySup and int(getattr(self, 'NetDef_MoveTokenOppMax', 0) or 0) <= 0:
      raise ValueError('MoveTokenReplySup needs MoveTokenOppMax > 0 (it supervises the opponent keys)')
    if _rep_any and not self.NetDef_MoveTokenReplySup:
      raise ValueError('LossMoveTokenReply*Multiplier > 0 but MoveTokenReplySup is off (nothing to supervise)')
    if self.NetDef_MoveTokenReplySup and not _rep_any:
      raise ValueError('MoveTokenReplySup is on but both LossMoveTokenReply*Multiplier are 0 (silent no-op refused)')
    if _rep_any and self.Data_SourceType != 'DirectFromV6':
      raise ValueError(f'LossMoveTokenReply*Multiplier > 0 requires SourceType DirectFromV6 with a v8 corpus (got {self.Data_SourceType!r})')
    # POLICY-LOSS RESHAPING from the v8 child table (2026-09-17, policy_v8.py): loss/target-side only, no serving change.
    self.Opt_PolicyLossQGapLambda = float(config_opt.get('PolicyLossQGapLambda', 0) or 0)        # only-move weight
    self.Opt_PolicyLossSurpriseRefKL = float(config_opt.get('PolicyLossSurpriseRefKL', 0) or 0)  # search-vs-prior weight (ref = corpus median KL)
    self.Opt_PolicyTargetQBeta = float(config_opt.get('PolicyTargetQBeta', 0) or 0)              # completed-Q target sharpening
    # Grill et al. (2020) RPO target on the visited children (policy_v8.grill_target): lambda = c*sqrt(N)/(N+|A|); 0 = off.
    # Also reorders the Plackett-Luce ranking loss (PL after Grill, as Kovax runs it).
    self.Opt_PolicyTargetGrillC = float(config_opt.get('PolicyTargetGrillC', 0) or 0)
    # Mode 'completed' (default, Kovax 10-02): completed-Q over every stored move + visit blend (policy_v8.grill_completed_target);
    # 'visited': plain Grill on the visited children only, visited mass kept (policy_v8.grill_target).
    self.Opt_PolicyTargetGrillMode = str(config_opt.get('PolicyTargetGrillMode', 'completed') or 'completed')
    _gb = config_opt.get('PolicyTargetGrillBeta', None); _gn = config_opt.get('PolicyTargetGrillN0', None)
    self.Opt_PolicyTargetGrillBeta = 0.25 if _gb is None else float(_gb)     # visit-blend weight (completed)
    self.Opt_PolicyTargetGrillN0 = 1.0 if _gn is None else float(_gn)        # q_hat pseudo-count (completed)
    self.Opt_PolicyTargetGrillVisits = str(config_opt.get('PolicyTargetGrillVisits', 'deforced') or 'deforced')  # KataGo: forced playouts out
    if self.Opt_PolicyTargetGrillMode not in ('completed', 'visited'):
      raise ValueError(f"PolicyTargetGrillMode must be 'completed' or 'visited' (got {self.Opt_PolicyTargetGrillMode!r})")
    if self.Opt_PolicyTargetGrillVisits not in ('deforced', 'raw'):
      raise ValueError(f"PolicyTargetGrillVisits must be 'deforced' or 'raw' (got {self.Opt_PolicyTargetGrillVisits!r})")
    if not (0.0 <= self.Opt_PolicyTargetGrillBeta <= 1.0) or self.Opt_PolicyTargetGrillN0 <= 0:
      # n0 = 0 makes q_hat = 0/0 on every stored slot without (de-forced) visits (review 2026-10-02)
      raise ValueError('PolicyTargetGrillBeta must be in [0,1] and PolicyTargetGrillN0 > 0')
    if self.Opt_PolicyTargetGrillC > 0 and self.Opt_PolicyTargetQBeta > 0:
      raise ValueError('PolicyTargetGrillC and PolicyTargetQBeta both replace the policy target; choose one')
    for _k, _v in (('PolicyLossQGapLambda', self.Opt_PolicyLossQGapLambda), ('PolicyLossSurpriseRefKL', self.Opt_PolicyLossSurpriseRefKL),
                   ('PolicyTargetQBeta', self.Opt_PolicyTargetQBeta), ('PolicyTargetGrillC', self.Opt_PolicyTargetGrillC)):
      if _v < 0:
        raise ValueError(f'{_k} must be >= 0 (got {_v})')
      if _v > 0 and self.Data_SourceType != 'DirectFromV6':
        raise ValueError(f'{_k} > 0 requires SourceType DirectFromV6 with a v8 corpus (got {self.Data_SourceType!r})')
    # CHILD-Q DISTRIBUTION heads (2026-10-07, childq_dist.py; port of Kovax' cq_abs/cq_gap): per stored child an HL-Gauss
    # histogram over its q, read from the TRUNK through an own embedding. Training-only. 0 = off.
    self.Opt_ChildQDistAbsWeight = float(config_opt.get('ChildQDistAbsWeight', 0) or 0)
    self.Opt_ChildQDistGapWeight = float(config_opt.get('ChildQDistGapWeight', 0) or 0)
    self.Opt_ChildQDistBins = int(config_opt.get('ChildQDistBins', 33) or 33)
    _cqk = config_opt.get('ChildQDistKappa', None)
    self.Opt_ChildQDistKappa = 2.0 if _cqk is None else float(_cqk)          # child weight n/(n+kappa)
    self.Opt_ChildQDistDim = int(config_opt.get('ChildQDistDim', 128) or 128)
    self.Opt_ChildQDistEmbed = int(config_opt.get('ChildQDistEmbed', 0) or 0)  # 0 = trunk width
    _cqs = config_opt.get('ChildQDistSigmaRatio', None); _cqt = config_opt.get('ChildQDistEdgeTaper', None)
    self.Opt_ChildQDistSigmaRatio = 0.75 if _cqs is None else float(_cqs)
    self.Opt_ChildQDistEdgeTaper = 0.1875 if _cqt is None else float(_cqt)
    self.Opt_ChildQDistPositionBias = bool(config_opt.get('ChildQDistPositionBias', True))
    if self.Opt_ChildQDistAbsWeight < 0 or self.Opt_ChildQDistGapWeight < 0:
      raise ValueError('ChildQDistAbsWeight / ChildQDistGapWeight must be >= 0')
    if (self.Opt_ChildQDistAbsWeight > 0 or self.Opt_ChildQDistGapWeight > 0):
      if self.Data_SourceType != 'DirectFromV6':
        raise ValueError(f'ChildQDist*Weight > 0 requires SourceType DirectFromV6 with a v8 corpus (got {self.Data_SourceType!r})')
      if self.Opt_ChildQDistKappa < 0 or self.Opt_ChildQDistSigmaRatio <= 0 or self.Opt_ChildQDistEdgeTaper < 0:
        raise ValueError('ChildQDistKappa >= 0, ChildQDistSigmaRatio > 0 and ChildQDistEdgeTaper >= 0 required')
    # GRILL AS AN EXTRA POLICY HEAD (2026-10-07, Kovax' 'grill' head): a training-only policy head trained by CE against
    # policy_v8.grill_completed_target; the main policy target and the PL ranking are untouched (contrast:
    # PolicyTargetGrillC REPLACES the main target). Defaults = Kovax' run: c 2.5, n0 2, raw visits, v = orig_q, blend 0.25.
    self.Opt_GrillAuxHeadWeight = float(config_opt.get('GrillAuxHeadWeight', 0) or 0)
    _gac = config_opt.get('GrillAuxC', None); _gab = config_opt.get('GrillAuxBeta', None); _gan = config_opt.get('GrillAuxN0', None)
    self.Opt_GrillAuxC = 2.5 if _gac is None else float(_gac)
    self.Opt_GrillAuxBeta = 0.25 if _gab is None else float(_gab)
    self.Opt_GrillAuxN0 = 2.0 if _gan is None else float(_gan)
    self.Opt_GrillAuxVisits = str(config_opt.get('GrillAuxVisits', 'raw') or 'raw')
    self.Opt_GrillAuxValue = str(config_opt.get('GrillAuxValue', 'orig') or 'orig')    # v in v_mix: 'orig' (orig_q) | 'root'
    # fewer VISITED children => plain target. Kovax' check counts STORED moves (n_actions >= 2); identical on cv4,
    # where every legal move is stored and visited (review 2026-10-07), stricter on sparse-visit data.
    self.Opt_GrillAuxMinVisited = int(config_opt.get('GrillAuxMinVisited', 2) or 2)
    if self.Opt_GrillAuxHeadWeight < 0:
      raise ValueError('GrillAuxHeadWeight must be >= 0')
    if self.Opt_GrillAuxHeadWeight > 0:
      if self.Data_SourceType != 'DirectFromV6':
        raise ValueError(f'GrillAuxHeadWeight > 0 requires SourceType DirectFromV6 with a v8 corpus (got {self.Data_SourceType!r})')
      if self.Opt_GrillAuxVisits not in ('raw', 'deforced'):
        raise ValueError(f"GrillAuxVisits must be 'raw' or 'deforced' (got {self.Opt_GrillAuxVisits!r})")
      if self.Opt_GrillAuxValue not in ('orig', 'root'):
        raise ValueError(f"GrillAuxValue must be 'orig' or 'root' (got {self.Opt_GrillAuxValue!r})")
      if self.Opt_GrillAuxC <= 0 or not (0.0 <= self.Opt_GrillAuxBeta <= 1.0) or self.Opt_GrillAuxN0 <= 0 or self.Opt_GrillAuxMinVisited < 1:
        raise ValueError('GrillAuxC > 0, GrillAuxBeta in [0,1], GrillAuxN0 > 0 and GrillAuxMinVisited >= 1 required')
    # SHORT-TERM VALUE aux head weight (censored q_st/d_st). Was env-only (CERES_STVALUE_WEIGHT): retired, config only.
    if os.environ.get('CERES_STVALUE_WEIGHT') not in (None, ''):
      raise ValueError('CERES_STVALUE_WEIGHT is retired: set "LossSTValueMultiplier" in the opt config')
    self.Opt_LossSTValueMultiplier = float(config_opt.get('LossSTValueMultiplier', 0) or 0)
    # DEPTH PROBES (per-depth deep supervision, training-only; ceres_net): config only since 2026-10-07 (env
    # CERES_DEPTH_PROBES / _POLICY_WEIGHT / _VALUE_WEIGHT retired). Enabled when either weight > 0. With the move-token
    # decoder the VALUE probes are the relevant half (the decoder does its own policy refinement).
    for _env in ('CERES_DEPTH_PROBES', 'CERES_DEPTH_PROBE_POLICY_WEIGHT', 'CERES_DEPTH_PROBE_VALUE_WEIGHT'):
      if os.environ.get(_env) not in (None, ''):
        raise ValueError(f'{_env} is retired: set "DepthProbePolicyWeight" / "DepthProbeValueWeight" in the opt config')
    self.Opt_DepthProbePolicyWeight = float(config_opt.get('DepthProbePolicyWeight', 0) or 0)
    self.Opt_DepthProbeValueWeight = float(config_opt.get('DepthProbeValueWeight', 0) or 0)
    if self.Opt_DepthProbePolicyWeight < 0 or self.Opt_DepthProbeValueWeight < 0:
      raise ValueError('DepthProbePolicyWeight / DepthProbeValueWeight must be >= 0')
    # MID-DEPTH DECODER POLICY (deep supervision through the REAL policy path, training-only; ceres_net): the
    # move-token decoder (shared weights) is also run on the trunk state after each listed block (after the shared
    # trunk-end norm) and its policy logits get a policy-target CE at weight MidDecoderPolicyWeight (mean over the
    # listed blocks). Unlike the pooled depth probe this keeps the move information per square, where the decoder
    # reads it. Block indices are 0-based effective trunk layers; the last block is excluded (== the main path).
    self.Opt_MidDecoderPolicyWeight = float(config_opt.get('MidDecoderPolicyWeight', 0) or 0)
    _mdb = config_opt.get('MidDecoderPolicyBlocks', None)
    self.Opt_MidDecoderPolicyBlocks = [int(b) for b in _mdb] if _mdb else []
    if self.Opt_MidDecoderPolicyWeight < 0:
      raise ValueError('MidDecoderPolicyWeight must be >= 0')
    if self.Opt_MidDecoderPolicyWeight > 0:
      if not self.NetDef_UseMoveTokens:
        raise ValueError('MidDecoderPolicyWeight > 0 needs the move-token decoder (UseMoveTokens)')
      if not self.Opt_MidDecoderPolicyBlocks:
        raise ValueError('MidDecoderPolicyWeight > 0 needs MidDecoderPolicyBlocks (e.g. [5] for a 12-block trunk)')
      _n_eff = int(self.NetDef_NumLayers)
      if len(set(self.Opt_MidDecoderPolicyBlocks)) != len(self.Opt_MidDecoderPolicyBlocks) \
         or any(b < 0 or b >= _n_eff - 1 for b in self.Opt_MidDecoderPolicyBlocks):
        raise ValueError(f'MidDecoderPolicyBlocks must be unique block indices in [0, {_n_eff - 1}) '
                         f'(the last block is the main policy path), got {self.Opt_MidDecoderPolicyBlocks}')
      if self.NetDef_MoveTokenTrunkMix or bool(config_net_def.get('MoveTokenEdgeInput', False)) \
         or int(config_net_def.get('PieceTokens', 0) or 0):
        raise ValueError('MidDecoderPolicyWeight: not combinable with MoveTokenTrunkMix / MoveTokenEdgeInput / '
                         'PieceTokens (their decoder inputs are defined only at the final depth)')
    elif self.Opt_MidDecoderPolicyBlocks:
      raise ValueError('MidDecoderPolicyBlocks set but MidDecoderPolicyWeight is 0 (silent no-op refused)')
    if self.Opt_LossSTValueMultiplier < 0:
      raise ValueError('LossSTValueMultiplier must be >= 0')
    if self.NetDef_MoveTokenActionHead and (float(self.Opt_LossActionMultiplier or 0) > 0
                                            or float(self.Opt_LossActionPlayedMultiplier or 0) > 0):
      raise ValueError('MoveTokenActionHead and the MLP action head (LossActionMultiplier / LossActionPlayedMultiplier) '
                       'both fill the single exported action output; choose one. NOTE they are NOT interchangeable: '
                       'the played-move MLP target is W=(1+q_after-d)/2 with q_after = -next.best_q (root/mover frame), '
                       'the move-token head targets the CHILD frame Ceres stores and negates (verify before serving either)')
    # Value min/max pool side-channels (2026-08 tactics toolbox T1.2): trunk
    # amin/amax over squares into the value family's hidden pre-activation.
    # Zero-init no-op add-on (the 'inject' class).
    self.NetDef_ValueHeadMinMaxPool = config_net_def.get('ValueHeadMinMaxPool', False)
    self.NetDef_ValueHeadPoolChannels = config_net_def.get('ValueHeadPoolChannels', False)
    # ValueHLGaussServe (2026-11-23; Fry's value head, variant B; ceres_net.served_wdl_logits): the HL-Gauss head
    # (HLGaussWeight / HLGaussBuckets) is THE served Q; the WDL value head is trained only for the draw probability
    # (LossValueMultiplier, keep it low) and value2 exports the same served WDL (LossValue2Multiplier must be 0).
    self.NetDef_ValueHLGaussServe = bool(config_net_def.get('ValueHLGaussServe', False))
    if self.NetDef_ValueHLGaussServe:
      for _cond, _what in (
          (float(self.Opt_HLGaussWeight) <= 0, 'needs HLGaussWeight > 0 (the HL-Gauss head is the served Q)'),
          (float(self.Opt_LossValue2Multiplier or 0) != 0,
           'needs LossValue2Multiplier 0 (value2 exports the served WDL; a trained value2 head would not be served)'),
          (float(self.Opt_LossValueMultiplier or 0) <= 0 and str(config_net_def.get('ValueHLGaussServeDraw', 'wdl') or 'wdl') != 'none',
           'needs LossValueMultiplier > 0 (the WDL head supplies the served draw probability)'),
          (float(self.Opt_LossValueMultiplier or 0) != 0 and str(config_net_def.get('ValueHLGaussServeDraw', 'wdl') or 'wdl') == 'none',
           "with ValueHLGaussServeDraw 'none' the WDL head is not served: LossValueMultiplier must be 0"),
          (bool(self.NetDef_MoveTokenExpectedValue), 'MoveTokenExpectedValue adds to the WDL logits: not wired with it'),
          (bool(self.NetDef_TrainOn4BoardSequences), 'TrainOn4BoardSequences (value-diff losses) is not wired with it'),
          # review 11-23: sigma 0 = one-hot buckets -> NaN in the HL-Gauss target; the lc0ex kernel needs a
          # power-of-two bucket count; value losses that would train through the served log-WDL are refused
          (self.Opt_HLGaussSigmaScale is not None and float(self.Opt_HLGaussSigmaScale) <= 0,
           'needs HLGaussSigmaScale > 0 (one-hot buckets are not supported for the served head)'),
          (int(self.Opt_HLGaussBuckets) < 2 or int(self.Opt_HLGaussBuckets) & (int(self.Opt_HLGaussBuckets) - 1),
           f'HLGaussBuckets must be a power of two >= 2 (got {self.Opt_HLGaussBuckets}; the lc0ex kernel needs it)'),
          (float(os.environ.get('CERES_VALUE_RANK_WEIGHT', '0') or 0) > 0, 'CERES_VALUE_RANK_WEIGHT > 0 is not wired with it'),
          (float(self.Opt_MirrorConsWeight or 0) > 0 or float(os.environ.get('CERES_VALUE_MIRROR_CONS_WEIGHT', '0') or 0) > 0,
           'MirrorConsistencyWeight > 0 is not wired with it'),
          (float(self.Opt_KLAnchorValueWeight or 0) > 0, 'KLAnchorValueWeight > 0 is not wired with it'),
      ):
        if _cond:
          raise ValueError(f'ValueHLGaussServe: {_what}')
    # Iterated tactic refiner (see tactical_refiner.py): 0 = off.
    self.NetDef_RefinerIters = config_net_def.get('RefinerIters', 0)
    self.NetDef_RefinerDim = config_net_def.get('RefinerDim', 128)
    self.NetDef_RefinerHeads = config_net_def.get('RefinerHeads', 4)
    self.NetDef_RefinerFFNMult = config_net_def.get('RefinerFFNMult', 2)
    self.NetDef_RefinerDeepSupWeight = config_net_def.get('RefinerDeepSupWeight', 0.0)
    # Looped transformer: NumLayers represents the EFFECTIVE depth (number of
    # encoder layer applications). LoopCount controls weight tying — when >1,
    # NumLayers/LoopCount distinct EncoderLayer modules are constructed and each
    # is applied LoopCount times in sequence. LoopCount=1 (default) is the
    # standard untied behaviour. NumLayers must be divisible by LoopCount.
    self.NetDef_LoopCount = config_net_def.get('LoopCount', 1)
    if self.NetDef_NumLayers % self.NetDef_LoopCount != 0:
      raise ValueError(
        f"NumLayers ({self.NetDef_NumLayers}) must be divisible by LoopCount "
        f"({self.NetDef_LoopCount}) for looped transformer.")
    self.NetDef_NumHeads = config_net_def.get('NumHeads', 8)
    self.NetDef_UseQKV = config_net_def.get('UseQKV', True)
    # DualAttentionMode SLETTET 2026-08-29 (runde 3): posisjonsarg-drift gjorde
    # modusen krasjende ved konstruksjon; uoevd gjennom flere signatur-migreringer.
    assert config_net_def.get('DualAttentionMode', 'None') in ('None', None, ''),         'DualAttentionMode er fjernet (doede moduser slettes per repo-policy)'
    self.NetDef_PreNorm = config_net_def.get('PreNorm', False)
    self.NetDef_NormType = config_net_def.get('NormType', 'LayerNorm')
    self.NetDef_AttentionMultiplier = config_net_def.get('AttentionMultiplier', 1)
    self.NetDef_NonLinearAttention = config_net_def.get('NonLinearAttention', False)
    self.NetDef_FFNMultiplier = config_net_def.get('FFNMultiplier', 1)
    # Nested bottleneck trunk (KataGo v1.17 transformers, see nbt_layer.py): 0 = off (plain
    # layers). N > 0 makes EVERY trunk layer a block that projects ModelDim down to
    # ModelDim / NBTWidthDivisor, runs N ordinary encoder layers (attention + FFN, same
    # FFNMultiplier; heads/norm/projection activation per NBTInnerHeads, NBTInnerPreNorm,
    # NBTProjActivation below) there, and projects back up (zero-init).
    self.NetDef_NBTInnerLayers = int(config_net_def.get('NBTInnerLayers', 0))
    self.NetDef_NBTWidthDivisor = int(config_net_def.get('NBTWidthDivisor', 2))
    # NBTMidDim: the validated inner width, read by ceres_net (0 when NBT is off).
    self.NetDef_NBTMidDim = 0
    if self.NetDef_NBTInnerLayers < 0:
      raise ValueError(f"NBTInnerLayers must be >= 0 (was {self.NetDef_NBTInnerLayers})")
    if self.NetDef_NBTInnerLayers > 0:
      _div = self.NetDef_NBTWidthDivisor
      if _div < 1 or self.NetDef_ModelDim % _div != 0:
        raise ValueError(f"NBTWidthDivisor ({_div}) must be >= 1 and divide ModelDim ({self.NetDef_ModelDim})")
      self.NetDef_NBTMidDim = self.NetDef_ModelDim // _div
      # NBTInnerWidth (2026-11-13): an explicit inner width for widths ModelDim / integer cannot express
      # (e.g. 2048 outer / 896 inner = 28 heads x 32). 0 / absent = ModelDim // NBTWidthDivisor as before.
      _inner_w = int(config_net_def.get('NBTInnerWidth', 0) or 0)
      if _inner_w:
        if not (8 <= _inner_w <= self.NetDef_ModelDim):
          raise ValueError(f"NBTInnerWidth ({_inner_w}) must be in [8, ModelDim {self.NetDef_ModelDim}]")
        self.NetDef_NBTMidDim = _inner_w
    elif int(config_net_def.get('NBTInnerWidth', 0) or 0):
      raise ValueError('NBTInnerWidth set but NBTInnerLayers is 0 (silent no-op refused)')
    # KataGo-style knobs (their nbt transformers: head dim 32 at the inner width, pure pre-norm
    # inner stream, norm -> activation -> 1x1 on both projections). Defaults keep the first port.
    # NBTInnerHeads: attention heads in the inner layers (0 = NumHeads). NBTProjActivation uses
    # the FFNActivationType vocabulary (activation_functions.to_activation: Swish = SiLU).
    _nbt_heads_raw = int(config_net_def.get('NBTInnerHeads', 0) or 0)
    if _nbt_heads_raw < 0:
      raise ValueError(f"NBTInnerHeads must be >= 0 (was {_nbt_heads_raw})")
    self.NetDef_NBTInnerHeads = _nbt_heads_raw or self.NetDef_NumHeads
    # NBTInnerPreNorm absent = inherit the trunk's PreNorm (review 2026-09-28: a False default
    # silently forced post-norm inner layers into a PreNorm trunk).
    _nbt_prenorm_raw = config_net_def.get('NBTInnerPreNorm', None)
    self.NetDef_NBTInnerPreNorm = bool(self.NetDef_PreNorm if _nbt_prenorm_raw is None else _nbt_prenorm_raw)
    self.NetDef_NBTProjActivation = config_net_def.get('NBTProjActivation', 'None') or 'None'
    if self.NetDef_NBTProjActivation not in ('None', 'Swish', 'Mish', 'ReLU'):
      raise ValueError(f"NBTProjActivation must be None, Swish, Mish or ReLU (was {self.NetDef_NBTProjActivation!r})")
    # NBTProjNorm: 'Norm' (NormType, default) or 'Affine' (KataGo's fixscale NormMask: fixed
    # constant x (1+gamma) + beta, no statistics) in front of the two projections.
    # NBTFixupInit: KataGo's LEGACY fixup scaling of the down projection init,
    # (1/sqrt(num blocks))^(1/(1+NBTInnerLayers)); their trained transformer nets use
    # fixscaleonenorm instead (KataGoMethods.md: fixup "NOT used any more").
    self.NetDef_NBTProjNorm = config_net_def.get('NBTProjNorm', 'Norm') or 'Norm'
    # NBTProjActivationShift (arXiv 2610.14500 "adaptive shift"): subtract each token's mean over
    # channels from the projection activation output, so the down/up linears see zero-mean inputs
    # (Swish has a positive mean; RMSNorm never removes it). Per token, no statistics => identical
    # in training and inference. Requires a non-None NBTProjActivation.
    self.NetDef_NBTProjActivationShift = bool(config_net_def.get('NBTProjActivationShift', False))
    if self.NetDef_NBTProjActivationShift and self.NetDef_NBTProjActivation == 'None':
      raise ValueError('NBTProjActivationShift requires NBTProjActivation != None')
    if self.NetDef_NBTProjNorm not in ('Norm', 'Affine'):
      raise ValueError(f"NBTProjNorm must be Norm or Affine (was {self.NetDef_NBTProjNorm!r})")
    self.NetDef_NBTFixupInit = bool(config_net_def.get('NBTFixupInit', False))
    # NBTSharedSmolgen (2026-10-01): ONE smolgen generator per NBT block on the block input,
    # shared by its inner layers (nbt_layer.SharedSmolgen); the inner layers get no smolgen of
    # their own. NBTSharedSmolgenDim = its sm2 width (0 = SmolgenDim). Needs smolgen on.
    self.NetDef_NBTSharedSmolgen = bool(config_net_def.get('NBTSharedSmolgen', False))
    self.NetDef_NBTSharedSmolgenDim = int(config_net_def.get('NBTSharedSmolgenDim', 0) or 0)
    # PIECE TOKENS (2026-11-07, piece_tokens.py; NBT trunks only): the trunk runs on PieceTokens (32) of the 64 squares,
    # chosen inside the graph (occupied now > occupied on the previous board > square index), and a narrow
    # cross-attention (PieceTokenDecompressDim wide, 0 = NBTMidDim) rebuilds the 64 square states before the heads.
    # 0 = off. Cuts the trunk's per-token GEMM work by 64/PieceTokens.
    self.NetDef_PieceTokens = int(config_net_def.get('PieceTokens', 0) or 0)
    self.NetDef_PieceTokenDecompressDim = int(config_net_def.get('PieceTokenDecompressDim', 0) or 0)
    # PieceTokensFromBlock: hybrid -- blocks before it run on all 64 squares (they build the empty-square state the
    # decompression later starts from), the rest on the piece tokens. 64 tokens = all squares (equivalence check).
    self.NetDef_PieceTokensFromBlock = int(config_net_def.get('PieceTokensFromBlock', 0) or 0)
    # PieceTokensToBlock: tail hybrid -- blocks [PieceTokensFromBlock, PieceTokensToBlock) run on the piece tokens; there
    # the token states are scattered back onto the 64 squares (through the decompression cross-attention, which seeds the
    # empties) and blocks [PieceTokensToBlock, NumLayers) run on all 64 squares again, so the move targets (mostly empty
    # squares) get real trunk computation on the final piece states. 0 = piece tokens to the end. A resume from a
    # checkpoint without it is not function-identical (the tail blocks then see 64 squares).
    self.NetDef_PieceTokensToBlock = int(config_net_def.get('PieceTokensToBlock', 0) or 0)
    if not (self.NetDef_PieceTokens == 0 or 1 <= self.NetDef_PieceTokens <= 64):
      raise ValueError(f"PieceTokens must be 0 (off) or in [1, 64] (was {self.NetDef_PieceTokens})")
    # PieceTokenSmolgenFill: what the shared smolgen sees at non-token squares -- 'zero' (default) or 'stale' (sm1 of
    # the 64-square state at the switch to piece tokens; for converting a net trained on all 64 squares).
    self.NetDef_PieceTokenSmolgenFill = config_net_def.get('PieceTokenSmolgenFill', 'zero') or 'zero'
    if self.NetDef_PieceTokenSmolgenFill not in ('zero', 'stale'):
      raise ValueError(f"PieceTokenSmolgenFill must be zero or stale (was {self.NetDef_PieceTokenSmolgenFill!r})")
    if self.NetDef_PieceTokenSmolgenFill != 'zero' and not self.NetDef_PieceTokens:
      raise ValueError('PieceTokenSmolgenFill set but PieceTokens is off (silent no-op refused)')
    if self.NetDef_PieceTokensFromBlock and not self.NetDef_PieceTokens:
      raise ValueError('PieceTokensFromBlock set but PieceTokens is off (silent no-op refused)')
    if self.NetDef_PieceTokensToBlock and not self.NetDef_PieceTokens:
      raise ValueError('PieceTokensToBlock set but PieceTokens is off (silent no-op refused)')
    if self.NetDef_PieceTokensToBlock and not (self.NetDef_PieceTokensFromBlock < self.NetDef_PieceTokensToBlock < self.NetDef_NumLayers):
      raise ValueError(f'PieceTokensToBlock must be in (PieceTokensFromBlock, NumLayers) (was {self.NetDef_PieceTokensToBlock}; '
                       f'0 = piece tokens to the end)')
    if self.NetDef_PieceTokens and self.NetDef_PieceTokens < 32:
      raise ValueError(f"PieceTokens < 32 would drop pieces (max 32 on the board), was {self.NetDef_PieceTokens}")
    # NBT MIXTURE-OF-DEPTHS (2026-11-07, Raposo et al. 2024): in the blocks listed in NBTMoDBlocks (empty = all), a
    # learned router picks NBTMoDCapacity of the 64 squares; only those run the block (output scaled by 2*sigmoid(router
    # score), which also trains the router), the others pass through unchanged on the residual. 0 = off.
    self.NetDef_NBTMoDCapacity = int(config_net_def.get('NBTMoDCapacity', 0) or 0)
    _mod_blocks = config_net_def.get('NBTMoDBlocks', []) or []
    if isinstance(_mod_blocks, str):
      _mod_blocks = [int(t) for t in _mod_blocks.split(',') if t.strip()]
    self.NetDef_NBTMoDBlocks = [int(t) for t in _mod_blocks]
    if not (0 <= self.NetDef_NBTMoDCapacity < 64):
      raise ValueError(f"NBTMoDCapacity must be in [0, 63] (was {self.NetDef_NBTMoDCapacity})")
    if self.NetDef_PieceTokenDecompressDim and not self.NetDef_PieceTokens:
      raise ValueError('PieceTokenDecompressDim set but PieceTokens is off (silent no-op refused)')
    if self.NetDef_NBTMoDBlocks and not self.NetDef_NBTMoDCapacity:
      raise ValueError('NBTMoDBlocks set but NBTMoDCapacity is 0 (silent no-op refused)')
    if self.NetDef_NBTMoDCapacity and self.NetDef_PieceTokens:
      raise ValueError('NBTMoDCapacity and PieceTokens are alternatives, not combinable')
    # REGISTER TOKENS (2026-11-07, Darcet et al. 2023 "Vision Transformers Need Registers"; NBT trunks): RegisterTokens
    # learned tokens join the 64 squares (or the piece tokens) in the trunk as global scratch memory -- the shared
    # smolgen bias is 0 on their rows/columns -- and are dropped before the heads. RegisterTokensToValue: the final
    # registers also feed the value/value2 hidden pre-activation (zero-init inject, the ValueHeadMinMaxPool pattern).
    self.NetDef_RegisterTokens = int(config_net_def.get('RegisterTokens', 0) or 0)
    self.NetDef_RegisterTokensToValue = bool(config_net_def.get('RegisterTokensToValue', False))
    if not (0 <= self.NetDef_RegisterTokens <= 32):
      raise ValueError(f"RegisterTokens must be in [0, 32] (was {self.NetDef_RegisterTokens})")
    if self.NetDef_RegisterTokensToValue and not self.NetDef_RegisterTokens:
      raise ValueError('RegisterTokensToValue set but RegisterTokens is 0 (silent no-op refused)')
    if self.NetDef_RegisterTokens and self.NetDef_NBTMoDCapacity:
      raise ValueError('RegisterTokens and NBTMoDCapacity do not combine (the router would route the registers)')
    # NBT HYPER-CONNECTIONS (2026-11-08, hyper_conn.py; mHC, DeepSeek arXiv 2512.24880): NBTHyperConn n (0 = off; 2, 4
    # or 8) parallel residual streams of width ModelDim on the outer NBT residual; block l reads stream l % n, writes to
    # all, streams mixed by a doubly-stochastic (Sinkhorn, NBTHyperConnSinkhornIters) static matrix; trunk end reads the
    # mean. NBTHyperConnDynamic 'prepost' adds input-dependent read/write weights (zero-init). Step 0 == the plain trunk.
    self.NetDef_NBTHyperConn = int(config_net_def.get('NBTHyperConn', 0) or 0)
    self.NetDef_NBTHyperConnDynamic = config_net_def.get('NBTHyperConnDynamic', 'none') or 'none'
    self.NetDef_NBTHyperConnSinkhornIters = int(config_net_def.get('NBTHyperConnSinkhornIters', 20) or 0)
    if self.NetDef_NBTHyperConn not in (0, 2, 4, 8):
      raise ValueError(f"NBTHyperConn must be 0 (off), 2, 4 or 8 (was {self.NetDef_NBTHyperConn})")
    if self.NetDef_NBTHyperConnDynamic not in ('none', 'prepost'):
      raise ValueError(f"NBTHyperConnDynamic must be none or prepost (was {self.NetDef_NBTHyperConnDynamic!r})")
    if self.NetDef_NBTHyperConnDynamic != 'none' and not self.NetDef_NBTHyperConn:
      raise ValueError('NBTHyperConnDynamic set but NBTHyperConn is 0 (silent no-op refused)')
    # NBTHyperConnInner (2026-11-08): the same n streams on the INNER residual of every NBT block (n x NBT mid width,
    # rebuilt per block; inner layers read/write through them). NBTHyperConnInnerDynamic as NBTHyperConnDynamic.
    # Shares NBTHyperConnSinkhornIters. Needs pre-norm inner layers (NBTInnerPreNorm) and no DeepNorm, no MoD.
    self.NetDef_NBTHyperConnInner = int(config_net_def.get('NBTHyperConnInner', 0) or 0)
    self.NetDef_NBTHyperConnInnerDynamic = config_net_def.get('NBTHyperConnInnerDynamic', 'none') or 'none'
    if self.NetDef_NBTHyperConnInner not in (0, 2, 4, 8):
      raise ValueError(f"NBTHyperConnInner must be 0 (off), 2, 4 or 8 (was {self.NetDef_NBTHyperConnInner})")
    if self.NetDef_NBTHyperConnInnerDynamic not in ('none', 'prepost'):
      raise ValueError(f"NBTHyperConnInnerDynamic must be none or prepost (was {self.NetDef_NBTHyperConnInnerDynamic!r})")
    if self.NetDef_NBTHyperConnInnerDynamic != 'none' and not self.NetDef_NBTHyperConnInner:
      raise ValueError('NBTHyperConnInnerDynamic set but NBTHyperConnInner is 0 (silent no-op refused)')
    if self.NetDef_NBTHyperConnInner and self.NetDef_NBTInnerLayers < 1:
      raise ValueError('NBTHyperConnInner needs an NBT trunk (NBTInnerLayers >= 1)')
    # inner layer j reads stream j % n at init: with n > NBTInnerLayers some streams are never read and stay exact twins
    # of another (identical gradients forever; review 11-08: n=4 and n=8 at 3 inner layers are both 3 effective streams)
    if self.NetDef_NBTHyperConnInner > max(1, self.NetDef_NBTInnerLayers):
      raise ValueError(f'NBTHyperConnInner {self.NetDef_NBTHyperConnInner} > NBTInnerLayers {self.NetDef_NBTInnerLayers}: '
                       'unread streams would be exact twins (effective n = NBTInnerLayers)')
    if self.NetDef_NBTHyperConnInner and not self.NetDef_NBTInnerPreNorm:
      raise ValueError('NBTHyperConnInner needs pre-norm inner layers (NBTInnerPreNorm)')
    if 'NBTHyperConnSinkhornIters' in config_net_def and not (self.NetDef_NBTHyperConn or self.NetDef_NBTHyperConnInner):
      raise ValueError('NBTHyperConnSinkhornIters set but NBTHyperConn and NBTHyperConnInner are 0 (silent no-op refused)')
    # NBTCarry (2026-11-08, nbt_layer.py): mid-width side channel through the NBT trunk (running sum of the inner
    # branches, read by every later block through a zero-init gate). Not with PieceTokens (token count changes) or MoD.
    self.NetDef_NBTCarry = bool(config_net_def.get('NBTCarry', False))
    if self.NetDef_NBTCarry and self.NetDef_NBTInnerLayers < 1:
      raise ValueError('NBTCarry needs an NBT trunk (NBTInnerLayers >= 1)')
    if self.NetDef_NBTCarry and self.NetDef_NumLayers // max(1, int(config_net_def.get('LoopCount', 1) or 1)) < 2:
      raise ValueError('NBTCarry needs >= 2 distinct blocks (no block would read the carry: silent no-op refused)')
    if self.NetDef_NBTCarry and (config_net_def.get('PieceTokens', 0) or config_net_def.get('NBTMoDCapacity', 0)):
      raise ValueError('NBTCarry does not combine with PieceTokens or NBTMoDCapacity (the token set changes between blocks)')
    # NBTReRead (2026-11-09, nbt_layer.py): a second down projection per block (down2: D -> mid) reading the SAME
    # block input u = act(norm_in(x)) with its own rows, added before inner layer k as g * down2(u), g a zero-init
    # scalar gate (exact identity at step 0). Value = k, the inner-layer index (1 .. NBTInnerLayers-1); 0 = off.
    # Motivation: each block's 640-row read captures only ~55 % of the trunk input variance (12x3 analysis 11-09).
    self.NetDef_NBTReRead = int(config_net_def.get('NBTReRead', 0) or 0)
    if self.NetDef_NBTReRead:
      if self.NetDef_NBTInnerLayers < 2:
        raise ValueError('NBTReRead needs an NBT trunk with NBTInnerLayers >= 2')
      if not (1 <= self.NetDef_NBTReRead <= self.NetDef_NBTInnerLayers - 1):
        raise ValueError(f'NBTReRead must be an inner-layer index in [1, {self.NetDef_NBTInnerLayers - 1}] '
                         f'(0 = off; index 0 would duplicate the block entry read), got {self.NetDef_NBTReRead}')
    # AttnTemplates (2026-11-20, attn_templates.py; after W. Gong's "Fry"): T shared zero-init 64x64 logit tables,
    # mixed per QUERY SQUARE and head by one small Linear per site; the bias is added to the inner attentions'
    # logits on the smolgen path. 0 = off. Meant as a REPLACEMENT for the shared smolgen (set SmolgenDimPerSquare 0,
    # SmolgenDim 0, NBTSharedSmolgen false), but the two may be combined (the biases add).
    # AttnTemplateScope: 'layer' (default; one mixer per inner layer on its pre-attention norm output, Fry's form)
    #                    'block' (one mixer per NBT block on the normalised block input, bias to all its inner layers).
    self.NetDef_AttnTemplates = int(config_net_def.get('AttnTemplates', 0) or 0)
    self.NetDef_AttnTemplateScope = str(config_net_def.get('AttnTemplateScope', 'layer') or 'layer')
    if self.NetDef_AttnTemplates:
      def _tpl_refuse(cond, what):
        if cond:
          raise ValueError(f'AttnTemplates: {what}')
      _tpl_refuse(self.NetDef_AttnTemplates < 0, 'must be >= 0')
      _tpl_refuse(self.NetDef_AttnTemplateScope not in ('layer', 'block'),
                  f"AttnTemplateScope must be 'layer' or 'block' (got {self.NetDef_AttnTemplateScope!r})")
      # Plain encoder trunk (NBTInnerLayers 0, 2026-11-22): one mixer per encoder layer on its pre-attention norm
      # output (Fry's own form); needs PreNorm, scope 'layer' only (there are no blocks), 64 tokens.
      _tpl_plain = self.NetDef_NBTInnerLayers < 1
      _tpl_refuse(_tpl_plain and self.NetDef_AttnTemplateScope != 'layer',
                  "plain encoder trunk: AttnTemplateScope must be 'layer' (there are no NBT blocks)")
      _tpl_refuse(_tpl_plain and not self.NetDef_PreNorm,
                  'plain encoder trunk needs PreNorm (the mixer reads the layer\'s pre-attention norm)')
      _tpl_refuse(_tpl_plain and bool(self.NetDef_TrainOn4BoardSequences), 'TrainOn4BoardSequences (the tables are 64 x 64)')
      _tpl_refuse(not _tpl_plain and self.NetDef_AttnTemplateScope == 'layer' and not self.NetDef_NBTInnerPreNorm,
                  "AttnTemplateScope 'layer' needs NBTInnerPreNorm (the mixer reads the layer's pre-attention norm)")
      _tpl_refuse(self.NetDef_AttnTemplateScope == 'block' and self.NetDef_NBTProjNorm != 'Norm',
                  "AttnTemplateScope 'block' needs NBTProjNorm Norm (the mixer reads the normalised block input)")
      _tpl_refuse(self.NetDef_PieceTokens > 0 or self.NetDef_RegisterTokens > 0 or self.NetDef_NBTMoDCapacity > 0
                  or self.NetDef_NBTHyperConnInner > 0,
                  'no piece tokens / register tokens / MoD routing / inner hyper-connections (the tables are 64 x 64)')
      _tpl_refuse(bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)),
                  'not wired for BT6Layer inner layers (use BT6NativeLayers)')
    elif 'AttnTemplateScope' in config_net_def:
      raise ValueError('AttnTemplateScope set but AttnTemplates is 0 (silent no-op refused)')
    # TemplatesPieceQuery / TemplatesPieceKey (2026-11-27, attn_templates.py): piece-dependent template maps,
    # table[t, i, j] + D[t, code(i), i, j] (query) / + D[t, code(j), i, j] (key), D a full zero-init [T, 13, 64, 64]
    # table shared by all layers like the templates. Off by default; plain encoder trunk only (NBTInnerLayers 0).
    self.NetDef_TemplatesPieceQuery = bool(config_net_def.get('TemplatesPieceQuery', False))
    self.NetDef_TemplatesPieceKey = bool(config_net_def.get('TemplatesPieceKey', False))
    if self.NetDef_TemplatesPieceQuery or self.NetDef_TemplatesPieceKey:
      if not self.NetDef_AttnTemplates:
        raise ValueError('TemplatesPieceQuery / TemplatesPieceKey need AttnTemplates > 0')
      if self.NetDef_NBTInnerLayers >= 1:
        raise ValueError('TemplatesPieceQuery / TemplatesPieceKey: plain encoder trunk only (NBTInnerLayers 0)')
      if int(self.NetDef_LoopCount) != 1:
        raise ValueError('TemplatesPieceQuery / TemplatesPieceKey: LoopCount 1 only')
    # NBTInputSkip (2026-11-20; Fry's per-layer input skip at block level): NBT block i >= 1 reads
    # a_i * stream + b_i * (post-embedding state), two learned scalars per block (1 / 0 at init = identity).
    # On a plain encoder trunk (NBTInnerLayers 0, 2026-11-22) the same per encoder layer = Fry's form.
    self.NetDef_NBTInputSkip = bool(config_net_def.get('NBTInputSkip', False))
    if self.NetDef_NBTInputSkip:
      if (self.NetDef_LoopCount != 1 or self.NetDef_PieceTokens > 0 or self.NetDef_RegisterTokens > 0
          or self.NetDef_NBTHyperConn > 0 or bool(config_net_def.get('DenseFormer', False))):
        raise ValueError('NBTInputSkip: LoopCount 1, no piece / register tokens, no hyper-connections, no DenseFormer '
                         '(the post-embedding state must have the shape of the stream at every block)')
      if bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)):
        raise ValueError('NBTInputSkip is not wired for BT6Layer inner layers (use BT6NativeLayers)')
    # InputHistoryKeep (2026-11-22; Fry trains without history): number of REAL history boards the net sees besides the
    # current one. -1 = off (all 7). k in 0..6: history boards k+1..7 are replaced by board k (the input convention
    # for missing history) and their repetition flags (104+k+1..111) are zeroed, inside forward (so the exported
    # graph carries the reduction and the serving input is unchanged). 0 = no history (BT6 gained / lost = 0) and
    # no repetition flags at all (104..111 := 0, also the current position's), 1 = previous move only.
    self.NetDef_InputHistoryKeep = int(config_net_def.get('InputHistoryKeep', -1))
    if not -1 <= self.NetDef_InputHistoryKeep <= 6:
      raise ValueError(f'InputHistoryKeep must be -1 (off) or 0..6, got {self.NetDef_InputHistoryKeep}')
    if (self.NetDef_NBTHyperConn or self.NetDef_NBTHyperConnInner) and self.NetDef_NBTHyperConnSinkhornIters < 1:
      raise ValueError('NBTHyperConnSinkhornIters must be >= 1')
    if self.NetDef_NBTHyperConn and self.NetDef_PieceTokens:
      raise ValueError('NBTHyperConn and PieceTokens do not combine (the token gather/decompression is single-stream)')
    # NBT VALUE RESIDUAL (2026-11-08; arXiv 2410.17897): every inner attention layer after the trunk's first mixes in
    # the first layer's V, V_l = lambda_l V_l + (1 - lambda_l) V_first, lambda init 1 (step 0 == the plain trunk).
    self.NetDef_NBTValueResidual = bool(config_net_def.get('NBTValueResidual', False))
    if self.NetDef_NBTValueResidual and (self.NetDef_PieceTokens or self.NetDef_NBTMoDCapacity):
      raise ValueError('NBTValueResidual: no PieceTokens / NBTMoDCapacity (the token set changes along the trunk)')
    # NBT HEAD MIXING (2026-11-08; Multi-Token Attention arXiv 2504.00927): pre-softmax mixing of the QK^T content logits
    # within groups of NBTHeadMixGroup inner heads (0 = all heads), identity init. Not with EGT (its readback recomputes
    # the unmixed logits) or RPE.
    self.NetDef_NBTHeadMix = bool(config_net_def.get('NBTHeadMix', False))
    self.NetDef_NBTHeadMixGroup = int(config_net_def.get('NBTHeadMixGroup', 0) or 0)
    if self.NetDef_NBTHeadMixGroup and not self.NetDef_NBTHeadMix:
      raise ValueError('NBTHeadMixGroup set but NBTHeadMix is off (silent no-op refused)')
    if self.NetDef_NBTHeadMixGroup > 8:
      raise ValueError(f'NBTHeadMixGroup {self.NetDef_NBTHeadMixGroup} > 8: the mixed heads are group-times wider')
    # EGT EDGE STREAM in TRT-servable form (2026-10-07, egt_edge.py; NBT trunks only): a learned edge state read once per
    # NBT block (additive bias + log-door, separable q/k premult, row-scale door) and updated (readback, path triplet,
    # edge FFN) after the blocks listed in EGTEdgeSites. Zero-init readers: step 0 == the net without it.
    self.NetDef_EGTEdgeStream = bool(config_net_def.get('EGTEdgeStream', False))
    self.NetDef_EGTEdgeDim = int(config_net_def.get('EGTEdgeDim', 16) or 16)
    _egt_sites = config_net_def.get('EGTEdgeSites', [2, 5])
    if isinstance(_egt_sites, str):
      _egt_sites = [int(t) for t in _egt_sites.split(',') if t.strip()]
    self.NetDef_EGTEdgeSites = [int(t) for t in _egt_sites]
    self.NetDef_EGTEdgeFFNMult = int(config_net_def.get('EGTEdgeFFNMult', 2) or 2)
    self.NetDef_EGTEdgeTripletHeads = int(config_net_def.get('EGTEdgeTripletHeads', 4) or 4)
    self.NetDef_EGTEdgeFamilies = str(config_net_def.get('EGTEdgeFamilies', 'vis,xray,pinray,check,flight'))
    # content-dependent edge gates (Kovax' attack key/query gates, read from the edge state): '' | 'q' | 'k' | 'qk'
    self.NetDef_EGTEdgeGates = str(config_net_def.get('EGTEdgeGates', '') or '')
    if self.NetDef_EGTEdgeGates not in ('', 'q', 'k', 'qk'):
      raise ValueError(f"EGTEdgeGates must be '', 'q', 'k' or 'qk' (got {self.NetDef_EGTEdgeGates!r})")
    # 'layer' = from every inner layer's Q/K (expensive in TRT); 'block' = from the NBT block input, once per block;
    # 'scale' = block input into the separable q/k score scales only (no extra pairwise tensor)
    # No default: the scopes differ ~0.69x..0.97x in served EPS, so gates on REQUIRE an explicit scope (review 10-08).
    self.NetDef_EGTEdgeGateScope = str(config_net_def.get('EGTEdgeGateScope', '') or '')
    if self.NetDef_EGTEdgeGates:
      if self.NetDef_EGTEdgeGateScope not in ('layer', 'block', 'scale'):
        raise ValueError(f"EGTEdgeGates {self.NetDef_EGTEdgeGates!r} needs EGTEdgeGateScope 'layer', 'block' or 'scale' "
                         f"(got {self.NetDef_EGTEdgeGateScope!r})")
    elif self.NetDef_EGTEdgeGateScope:
      raise ValueError(f"EGTEdgeGateScope {self.NetDef_EGTEdgeGateScope!r} without EGTEdgeGates would be a silent no-op")
    # Move-token decoder reads the final EGT edge state of each token's (from, to) pair (2026-10-08)
    self.NetDef_MoveTokenEdgeInput = bool(config_net_def.get('MoveTokenEdgeInput', False))
    # 2026-11-17: also with the NBT-BT6 hybrid's edge state (BT6Hybrid; the state after the last BT6 edge site).
    if self.NetDef_MoveTokenEdgeInput and not ((self.NetDef_EGTEdgeStream or bool(config_net_def.get('BT6Hybrid', False)))
                                               and self.NetDef_UseMoveTokens):
      raise ValueError('MoveTokenEdgeInput requires an edge stream (EGTEdgeStream or BT6Hybrid) and the move-token decoder')
    if not self.NetDef_EGTEdgeStream and self.NetDef_EGTEdgeGates:
      raise ValueError('EGTEdgeGates requires EGTEdgeStream (the gates read the edge stream; would be a silent no-op)')
    if self.NetDef_EGTEdgeStream:
      if self.NetDef_NBTInnerLayers <= 0:
        raise ValueError('EGTEdgeStream requires an NBT trunk (NBTInnerLayers > 0)')
      if not self.NetDef_EGTEdgeSites:
        raise ValueError('EGTEdgeStream needs at least one EGTEdgeSites entry (the readback/triplet/FFN update sites)')
      if self.NetDef_EGTEdgeDim % self.NetDef_EGTEdgeTripletHeads != 0:
        raise ValueError('EGTEdgeDim must be divisible by EGTEdgeTripletHeads')
    if self.NetDef_NBTInnerLayers > 0:
      if self.NetDef_NBTMidDim % self.NetDef_NBTInnerHeads != 0:
        raise ValueError(f"NBT inner width {self.NetDef_NBTMidDim} must be divisible by the inner head count ({self.NetDef_NBTInnerHeads})")
      if self.NetDef_NBTSharedSmolgen:
        # smolgen / diff / qkv fields are parsed further down: the cross-checks live in the
        # post-validation block after UseDiffAttention (search NBTSharedSmolgen there).
        if self.NetDef_NBTSharedSmolgenDim < 0:
          raise ValueError('NBTSharedSmolgenDim must be >= 0 (0 = SmolgenDim)')
      elif self.NetDef_NBTSharedSmolgenDim:
        raise ValueError('NBTSharedSmolgenDim requires NBTSharedSmolgen: true')
    elif (_nbt_heads_raw or _nbt_prenorm_raw is not None or self.NetDef_NBTProjActivation != 'None'
          or self.NetDef_NBTProjNorm != 'Norm' or self.NetDef_NBTFixupInit or self.NetDef_NBTSharedSmolgen
          or self.NetDef_NBTSharedSmolgenDim or self.NetDef_NBTProjActivationShift):
      # Refuse a silent no-op: these knobs only exist inside NBT blocks.
      raise ValueError("NBTInnerHeads / NBTInnerPreNorm / NBTProjActivation(Shift) / NBTProjNorm / NBTFixupInit / NBTSharedSmolgen(Dim) require NBTInnerLayers > 0")
    # NBT TRUNK GROW on resume (2026-09-29): the checkpoint has NumLayers - len(list) blocks; a fresh block
    # (zero-init up projection = exact identity) is inserted after each listed CHECKPOINT block index
    # (-1 = before block 0; repeats insert several). The grown net is function-identical at the switch.
    # One-shot: REMOVE the key before any later resume of the grown run (its checkpoint already has NumLayers
    # blocks; nbt_grow raises on the count mismatch rather than guessing).
    _grow = config_opt.get('TrunkGrowInsertAfter', None)
    self.Opt_TrunkGrowInsertAfter = None if _grow is None else [int(v) for v in _grow]
    if self.Opt_TrunkGrowInsertAfter:
      if self.NetDef_NBTInnerLayers <= 0:
        raise ValueError('TrunkGrowInsertAfter requires an NBT trunk (NBTInnerLayers > 0): only NBT blocks start as an identity')
      if not self.Opt_CheckpointResumeFromFileName:
        raise ValueError('TrunkGrowInsertAfter requires CheckpointResumeFromFileName (growing a random net is meaningless)')
      _n_old = self.NetDef_NumLayers - len(self.Opt_TrunkGrowInsertAfter)
      if _n_old < 1 or any(v < -1 or v >= _n_old for v in self.Opt_TrunkGrowInsertAfter):
        raise ValueError(f'TrunkGrowInsertAfter {self.Opt_TrunkGrowInsertAfter}: indices must lie in [-1, {_n_old - 1}] '
                         f'(checkpoint blocks = NumLayers {self.NetDef_NumLayers} - {len(self.Opt_TrunkGrowInsertAfter)} inserted)')
    self.NetDef_FFNActivationType = config_net_def.get('FFNActivationType', 'ReLUSquared')
    if getattr(self, 'NetDef_ExportFolds', 'none') in ('ffn', 'all'):
      # export_folds.py only fuses plain SwiGLU FFNs; anything else would make the fold a no-op
      # that save_model refuses at the FIRST checkpoint save (review 2026-09-04 finding 6).
      if self.NetDef_FFNActivationType != 'SwiGLU' or (os.environ.get('CERES_FFN_SOFTCAP', '0') or '0') != '0':
        raise ValueError(f"ExportFolds={self.NetDef_ExportFolds!r} needs a plain SwiGLU FFN (no CERES_FFN_SOFTCAP); use 'mt' or 'none'")
    self.NetDef_FFNUseGlobalEveryNLayers = config_net_def.get('FFNUseGlobalEveryNLayers', 0)
    self.NetDef_HeadsActivationType = config_net_def.get('HeadsActivationType', 'ReLU')
    # Runde-3: 'SwiGLU' i hodene var stille ren SiLU (ingen gate-linear i Head)
    # — navnet loey om arkitekturen. Avvis; bruk 'Mish'/'SiLU' e.l. eksplisitt.
    assert self.NetDef_HeadsActivationType != 'SwiGLU',         "HeadsActivationType 'SwiGLU' er ugyldig (ingen gate i Head — det ville vaert ren SiLU)"
    # Default 0, NOT 64. At >0 the net gains a second ONNX input ('prior_state')
    # for which Ceres never binds an address, so TensorRT fails CUDA-graph capture
    # on every batch profile and the engine silently answers nothing ("No search
    # info received from engine") — i.e. the net cannot be served at all, and the
    # failure appears only at inference, after training. Omitting the field used to
    # turn the feature ON; an absent field now means off. Set it explicitly to opt in.
    self.NetDef_PriorStateDim = config_net_def.get('PriorStateDim', 0)
    self.NetDef_DeepNorm = config_net_def.get('DeepNorm', False) 
    self.NetDef_DenseFormer = config_net_def.get('DenseFormer', False) 
    self.NetDef_SmolgenDimPerSquare = config_net_def.get('SmolgenDimPerSquare', 32)
    self.NetDef_SmolgenDim = config_net_def.get('SmolgenDim', 512)
    self.NetDef_SmolgenToHeadDivisor = config_net_def.get('SmolgenToHeadDivisor', 2)
    self.NetDef_SmolgenActivationType = config_net_def.get('SmolgenActivationType', 'None')
    # Variant A per-layer smolgen delta: per-encoder-layer low-rank zero-init
    # additive correction on top of the shared smolgenPrepLayer output. 0 = off
    # (baseline smolgen). > 0 = enable with that rank (typically 4 or 8). Only
    # active when smolgen itself is enabled (SmolgenDim and SmolgenDimPerSquare
    # both > 0). Module is zero-initialized so model is bit-identical to
    # baseline at training step 0.
    self.NetDef_SmolgenDeltaRank = config_net_def.get('SmolgenDeltaRank', 0)
    # Three input / attention-bias options read off the graph of dje's station_SP_256_10 net (2026-12-24), all off
    # by default (absent = the net is exactly its earlier self):
    #   SmolgenOpacity (bool; dje's name, his "small Smolgen + opacity"): sm1 gives num_heads extra numbers per square,
    #     softplus-ed = how strongly the square blocks each head (>= 0). For every pair of squares (i, j) on a common
    #     rank, file or diagonal the opacities of the squares strictly between them are summed and SmolgenOpacityScale
    #     (4.0, the value in his trained net) times that sum is subtracted from the head's attention logit: a blocked
    #     line is attended less. Only the board geometry is fixed; what blocks is learned per layer and head. Needs the
    #     plain smolgen (his 256x10: SmolgenDimPerSquare 16, SmolgenDim 64, SmolgenToHeadDivisor 1, Swish).
    #     (His "RPEOpacity" for wide nets -- query-term RPE + the same opacity, no smolgen: UseRPE + UseRPE_V false + RPEQueryOnly +
    #     AttnOpacity, below.)
    #   GlobalPreprocessDim (int, 0 = off): one Linear over the 13 piece planes of the whole board (64 * 13 numbers)
    #     -> 64 * dim; every square gets its dim numbers appended to its input record before the embedding.
    #   EmbeddingFFNMultiplier (int, 0 = off): activation (FFNActivationType) between the embedding Linear and its
    #     norm, then one residual FFN (D -> mult * D -> D) with its own norm, before the first trunk layer.
    _so = config_net_def.get('SmolgenOpacity', False)
    if not isinstance(_so, bool):
      raise ValueError(f'SmolgenOpacity must be true or false, got {_so!r}')
    self.NetDef_SmolgenOpacity = _so
    self.NetDef_SmolgenOpacityScale = float(config_net_def.get('SmolgenOpacityScale', 4.0))
    if self.NetDef_SmolgenOpacityScale <= 0:
      raise ValueError(f'SmolgenOpacityScale must be > 0, got {self.NetDef_SmolgenOpacityScale}')
    for _k in ('GlobalPreprocessDim', 'EmbeddingFFNMultiplier'):
      _v = config_net_def.get(_k, 0) or 0
      if isinstance(_v, bool) or not isinstance(_v, int) or _v < 0:
        raise ValueError(f'{_k} must be an integer >= 0, got {_v!r}')
    self.NetDef_GlobalPreprocessDim = int(config_net_def.get('GlobalPreprocessDim', 0) or 0)
    self.NetDef_EmbeddingFFNMultiplier = int(config_net_def.get('EmbeddingFFNMultiplier', 0) or 0)
    if self.NetDef_GlobalPreprocessDim or self.NetDef_EmbeddingFFNMultiplier:
      # both live in the plain Linear embedding: with another embedding they would be silently absent
      if bool(config_net_def.get('FryInput', False)):
        raise ValueError('GlobalPreprocessDim / EmbeddingFFNMultiplier do not combine with FryInput (no Linear embedding)')
      if bool(config_net_def.get('BT6Hybrid', False)) and str(config_net_def.get('BT6Embedding', 'bt6')).lower() != 'linear':
        raise ValueError("GlobalPreprocessDim / EmbeddingFFNMultiplier need BT6Embedding 'linear' on a BT6Hybrid net "
                         "(the BT6-form embedding replaces the Linear embedding)")
    if self.NetDef_EmbeddingFFNMultiplier and str(config_net_def.get('FFNActivationType', '')) == 'SwiGLU':
      raise ValueError('EmbeddingFFNMultiplier: a plain two-Linear FFN, not with FFNActivationType SwiGLU')
    for _k in ('OpacityRPE', 'OpacityRPEPerSquare', 'OpacityRPEDim'):
      if _k in config_net_def:
        raise ValueError(f'{_k} is not a config key: use SmolgenOpacity with SmolgenDimPerSquare / SmolgenDim')
    if self.NetDef_SmolgenOpacity:
      if not (self.NetDef_SmolgenDim > 0 and self.NetDef_SmolgenDimPerSquare > 0):
        raise ValueError('SmolgenOpacity needs smolgen (SmolgenDim and SmolgenDimPerSquare > 0)')
      for _k in ('SmolgenDeltaRank', 'SmolgenStaticBasisK', 'SmolgenStaticMode', 'NBTSharedSmolgen', 'BT6SharedSmolgen'):
        if config_net_def.get(_k, 0):
          raise ValueError(f'SmolgenOpacity does not combine with {_k}')
    elif 'SmolgenOpacityScale' in config_net_def:
      raise ValueError('SmolgenOpacityScale set but SmolgenOpacity is off (silent no-op refused)')
    # Opacity as an attention bias of its own (opacity.py, 2026-12-25), all off by default:
    #   AttnOpacity (bool): every trunk attention gets its own Linear [D -> heads] (softplus = opacity per square and
    #     head) and subtracts AttnOpacityScale (4.0) * the summed opacity of the squares between two squares on a line
    #     from the logit -- SmolgenOpacity's bias without the smolgen. Combines with the BT6 term layers (the bias
    #     enters the logit before the door), with RPE, or stands alone.
    #   AttnOpacityQueryGate (bool): the bias is multiplied by 2 sigmoid(.) per query square and head (1 at init).
    #   AttnOpacityOneBlocker (bool): a second opacity per square and head gives P(exactly one blocker between) and a
    #     per-head weight (zero at init) adds it to the logit: pins, discovered attacks, x-rays.
    #   RPEQueryOnly (bool; needs UseRPE and UseRPE_V false): only the query term of the RPE (q_i . rpe_q[i, j]), no
    #     key term and no value term. With AttnOpacity this is dje's "RPEOpacity".
    #   MoveStreamOpacity (bool; needs MoveStream): per stream block, the opacity of the move's own path into the
    #     token and "what blocks the line from the move's to-square" as a bias on the cross / write-back scores
    #     (scale = AttnOpacityScale).
    #   AttnOpacityHeadDivisor (int, default 1): heads / d opacity channels, each shared by d neighbouring heads (the
    #     pair-sum product is d times smaller).
    #   AttnOpacityEvery (int, default 1): only the trunk layers 0, N, 2N, ... compute a bias; the layers in between
    #     reuse the latest one. Flat trunks only (NBTInnerLayers 0).
    #   OpacityZeroStart (bool; with AttnOpacity and / or MoveStreamOpacity): the bias is multiplied by a per-head gain
    #     that starts at 0, so the net with the option equals the net without it at the first step. For switching
    #     opacity on at a resume of a trained net (opt CheckpointResumeAllowNewParameters); a net trained from
    #     scratch does not need it.
    def _op_bool(key):
      v = config_net_def.get(key, False)
      if not isinstance(v, bool):
        raise ValueError(f'{key} must be true or false, got {v!r}')
      return v
    self.NetDef_AttnOpacity = _op_bool('AttnOpacity')
    self.NetDef_AttnOpacityQueryGate = _op_bool('AttnOpacityQueryGate')
    self.NetDef_AttnOpacityOneBlocker = _op_bool('AttnOpacityOneBlocker')
    self.NetDef_RPEQueryOnly = _op_bool('RPEQueryOnly')
    self.NetDef_MoveStreamOpacity = _op_bool('MoveStreamOpacity')
    for _k in ('AttnOpacityHeadDivisor', 'AttnOpacityEvery'):
      _v = config_net_def.get(_k, 1)
      if isinstance(_v, bool) or not isinstance(_v, int) or _v < 1:
        raise ValueError(f'{_k} must be an integer >= 1, got {_v!r}')
      if _v > 1 and not self.NetDef_AttnOpacity:
        raise ValueError(f'{_k} set but AttnOpacity is off (silent no-op refused)')
    self.NetDef_AttnOpacityHeadDivisor = int(config_net_def.get('AttnOpacityHeadDivisor', 1))
    self.NetDef_AttnOpacityEvery = int(config_net_def.get('AttnOpacityEvery', 1))
    if int(config_net_def.get('NumHeads', 1)) % self.NetDef_AttnOpacityHeadDivisor != 0:
      raise ValueError(f'AttnOpacityHeadDivisor {self.NetDef_AttnOpacityHeadDivisor} must divide NumHeads')
    if self.NetDef_AttnOpacityEvery > 1 and int(config_net_def.get('NBTInnerLayers', 0) or 0) > 0:
      raise ValueError('AttnOpacityEvery needs a flat trunk (NBTInnerLayers 0)')
    self.NetDef_OpacityZeroStart = _op_bool('OpacityZeroStart')
    if self.NetDef_OpacityZeroStart and not (self.NetDef_AttnOpacity or self.NetDef_MoveStreamOpacity):
      raise ValueError('OpacityZeroStart set but AttnOpacity and MoveStreamOpacity are off (silent no-op refused)')
    self.NetDef_AttnOpacityScale = float(config_net_def.get('AttnOpacityScale', 4.0))
    if self.NetDef_AttnOpacityScale <= 0:
      raise ValueError(f'AttnOpacityScale must be > 0, got {self.NetDef_AttnOpacityScale}')
    if not self.NetDef_AttnOpacity:
      for _k in ('AttnOpacityQueryGate', 'AttnOpacityOneBlocker'):
        if config_net_def.get(_k, False):
          raise ValueError(f'{_k} set but AttnOpacity is off (silent no-op refused)')
      if 'AttnOpacityScale' in config_net_def and not self.NetDef_MoveStreamOpacity:
        raise ValueError('AttnOpacityScale set but AttnOpacity and MoveStreamOpacity are off (silent no-op refused)')
    elif self.NetDef_SmolgenOpacity:
      raise ValueError('AttnOpacity does not combine with SmolgenOpacity (one opacity bias per attention)')
    if self.NetDef_RPEQueryOnly and not config_net_def.get('UseRPE', False):
      raise ValueError('RPEQueryOnly needs UseRPE')
    if self.NetDef_RPEQueryOnly and config_net_def.get('UseRPE_V', True) is not False:
      # UseRPE_V defaults to true: the value-side RPE term would silently stay in a "query term only" net
      raise ValueError('RPEQueryOnly needs UseRPE_V false (set it explicitly): query term only, no key and no value term')
    if self.NetDef_AttnOpacity:
      if bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)):
        raise ValueError('AttnOpacity on a BT6Hybrid net needs BT6NativeLayers (BT6Layer inner layers have no opacity bias)')
      if int(config_net_def.get('NBTMoDCapacity', 0) or 0) > 0:
        raise ValueError('AttnOpacity does not combine with NBTMoDCapacity (the bias needs all 64 squares)')
      if str(config_net_def.get('AttentionNorm', 'softmax') or 'softmax').lower() == 'softpick':
        raise ValueError('AttnOpacity does not combine with AttentionNorm softpick (most blocked pairs would start at weight 0)')
    if self.NetDef_MoveStreamOpacity and not config_net_def.get('MoveStream', False):
      raise ValueError('MoveStreamOpacity needs MoveStream')
    if (self.NetDef_AttnOpacity or self.NetDef_MoveStreamOpacity) and (
        int(config_net_def.get('PieceTokens', 0) or 0) > 0 or int(config_net_def.get('RegisterTokens', 0) or 0) > 0
        or bool(config_net_def.get('FryInput', False))):
      raise ValueError('AttnOpacity / MoveStreamOpacity: 64 square tokens only (no PieceTokens / RegisterTokens / FryInput)')
    self.NetDef_HeadWidthMultiplier = config_net_def.get('HeadWidthMultiplier', 4)
    # Width of the SHARED head front-end: HEAD_IN_SIZE = 64 * (HEAD_PREMAP_PER_SQUARE //
    # HeadSharedLinearDiv). 4 = the long-standing hardcoded value, so absent/4 reproduces
    # every existing net exactly; 2 doubles the vector every head reads, 1 quadruples it.
    #
    # Why it is a knob now: the gradient-conflict probe showed the value family sends ~11x
    # MORE gradient magnitude through headPremap/headSharedLinear than the policy family
    # does, with a cosine of ~0 between them — so the shared front-end is not a site where
    # policy crowds value out, and the private-value-head hypothesis reduces to a claim
    # about WIDTH (256 dims at D=256/mult 4, vs lc0's 2048-dim private per-square vector).
    # Width is testable directly and symmetrically: if value gains as much from a wider
    # SHARED front-end as from a private one, "private" was never the operative word.
    # Note this widens the input of every head, so any gain must be read against the
    # parameters added (policy is the internal control: a front-end-specific effect should
    # move value more than policy).
    self.NetDef_HeadSharedLinearDiv = int(config_net_def.get('HeadSharedLinearDiv', 4) or 4)
    if self.NetDef_HeadSharedLinearDiv < 1:
      raise ValueError(f"HeadSharedLinearDiv must be >= 1, got {self.NetDef_HeadSharedLinearDiv}")
    # HeadFrontActivation: HeadsActivationType after headPremap and after headSharedLinear (default off = the plain
    # net: three linear maps in a row in front of each head's activation). No new parameters; see ceres_net.
    self.NetDef_HeadFrontActivation = bool(config_net_def.get('HeadFrontActivation', False))
    self.NetDef_UseRPE = config_net_def.get('UseRPE', False)
    self.NetDef_UseRPE_V = config_net_def.get('UseRPE_V', True)
    # UseRelBias SLETTET 2026-08-29 (runde 3): modusen refererte self.rpe_factor
    # som ALDRI ble tildelt — den har aldri kunnet kjoere. RPE superseder.
    assert not config_net_def.get('UseRelBias', False), 'UseRelBias er fjernet (virket aldri) — bruk UseRPE'
    self.NetDef_UseRoPE = config_net_def.get('UseRoPE', False)
    # RoPELearnable (2026-09-30): KataGo-style learnable 2D RoPE -- per head / dim pair / layer
    # frequency vectors (omega_x, omega_y) instead of the fixed file+rank spectrum (rope.py
    # LearnableRope2D). Only meaningful with UseRoPE; without it the key would be a silent
    # no-op, so it is refused. RoPELearnableInit 'stratified' (default: geometric magnitude bank
    # per head, random directions) | 'loguniform' (KataGo); RoPELearnableFreqMin/Max in rad/square,
    # default 1/16 .. pi/2 for the 8x8 board (KataGo: 1/50 .. 1, calibrated on 19x19; 09-30 assessment).
    self.NetDef_RoPELearnable = bool(config_net_def.get('RoPELearnable', False))
    self.NetDef_RoPELearnableInit = config_net_def.get('RoPELearnableInit', 'stratified') or 'stratified'
    self.NetDef_RoPELearnableFreqMin = float(config_net_def.get('RoPELearnableFreqMin', 1.0 / 16.0))
    self.NetDef_RoPELearnableFreqMax = float(config_net_def.get('RoPELearnableFreqMax', math.pi / 2))
    if self.NetDef_RoPELearnable:
      if not self.NetDef_UseRoPE:
        raise ValueError('RoPELearnable requires UseRoPE: true')
      if self.NetDef_RoPELearnableInit not in ('loguniform', 'stratified'):
        raise ValueError(f"RoPELearnableInit must be loguniform or stratified (was {self.NetDef_RoPELearnableInit!r})")
      if not (0 < self.NetDef_RoPELearnableFreqMin < self.NetDef_RoPELearnableFreqMax):
        raise ValueError('RoPELearnableFreqMin/Max must satisfy 0 < min < max')
      if getattr(self, 'Exec_DataType', 'BFloat16') == 'BFloat16Pure':
        # bf16 storage without an fp32 master copy: a +8e-4 Adam step rounds away for every
        # |omega| above ~0.25, i.e. a third of the frequencies could never move (review 09-30).
        raise ValueError('RoPELearnable requires DataType BFloat16 (autocast); under BFloat16Pure the frequencies cannot train')
    elif any(k in config_net_def for k in ('RoPELearnableInit', 'RoPELearnableFreqMin', 'RoPELearnableFreqMax')):
      raise ValueError('RoPELearnableInit / RoPELearnableFreqMin / RoPELearnableFreqMax require RoPELearnable: true')
    # Differential Attention V2 (Microsoft Apr 2026): doubles Q heads (Q1, Q2
    # split), computes two attention maps, subtracts with per-token sigmoid(λ)
    # gate to cancel attention noise. When smolgen is on, bias is added to both
    # attention maps (Option A — both branches inherit same per-position prior;
    # differential cancels Q1-vs-Q2 noise on top). Untested with RoPE / softcap.
    self.NetDef_UseDiffAttention = config_net_def.get('UseDiffAttention', False)
    # NBTSharedSmolgen cross-checks (fields above are now parsed; review 2026-10-01):
    if self.NetDef_NBTSharedSmolgen:
      if not (int(self.NetDef_SmolgenDimPerSquare or 0) > 0 and int(self.NetDef_SmolgenDim or 0) > 0):
        raise ValueError('NBTSharedSmolgen needs smolgen on (SmolgenDimPerSquare and SmolgenDim > 0): the shared prep layer comes from there')
      if (int(config_net_def.get('SmolgenStaticBasisK', 0) or 0) > 0 or int(config_net_def.get('SmolgenStaticMode', 0) or 0) > 0
          or int(config_net_def.get('SmolgenDeltaRank', 0) or 0) > 0):
        raise ValueError('NBTSharedSmolgen is incompatible with SmolgenStaticBasisK / SmolgenStaticMode / SmolgenDeltaRank')
      if not self.NetDef_UseQKV:
        raise ValueError('NBTSharedSmolgen requires UseQKV: true (the V-only attention path needs its own smolgen)')
      if int(self.NetDef_UseDiffAttention or 0) == 4:
        raise ValueError('NBTSharedSmolgen is incompatible with UseDiffAttention 4 (smolref-diff needs per-layer smolgen)')
      if self.NetDef_NBTProjNorm == 'Affine':
        raise ValueError('NBTSharedSmolgen requires NBTProjNorm Norm (the generator reads the normalized block input)')
      if self.NetDef_SmolgenActivationType not in ('None', 'ReLU', 'ReLUSquared', 'Swish', 'SwiGLU'):
        raise ValueError(f'NBTSharedSmolgen: SmolgenActivationType must be one of the per-layer smolgen set (was {self.NetDef_SmolgenActivationType!r})')
      if int(os.environ.get('CERES_LORA_SMOLGEN_RANK_DIV', '0') or 0) > 0:
        raise ValueError('NBTSharedSmolgen is incompatible with CERES_LORA_SMOLGEN_RANK_DIV (the shared generator is not LoRA-wrapped)')
    self.NetDef_UseQKNorm = config_net_def.get('UseQKNorm', False)
    # QKNormLearnableScale (2026-12-04): True (default) = the QK-norms of the trunk attention (qLN / kLN) carry a
    # learnable per-channel gain, as before. False = the gain is fixed at 1: `scale` is a buffer of ones, not a
    # parameter (not trained, in no optimizer group; the state-dict key and the exported graph keep their form, and
    # the forward equals the learnable form at initialisation). Needs UseQKNorm and NormType RMSNorm.
    _qkls = config_net_def.get('QKNormLearnableScale', True)
    self.NetDef_QKNormLearnableScale = True if _qkls is None else bool(_qkls)
    if not self.NetDef_QKNormLearnableScale:
      if not self.NetDef_UseQKNorm:
        raise ValueError('QKNormLearnableScale false needs UseQKNorm (silent no-op refused)')
      if self.NetDef_NormType != 'RMSNorm':
        raise ValueError(f'QKNormLearnableScale false needs NormType RMSNorm (got {self.NetDef_NormType!r})')
    self.NetDef_SoftCapCutoff = config_net_def.get('SoftCapCutoff', 100)
    # TRUNK BLOCK FREEZE (2026-09-29): train ONLY the up projection of the listed NBT blocks (current model
    # indices) until num_pos reaches TrunkFreezeUntilPositions. For grown blocks: under Muon the tiny, noisy
    # gradients of a near-silent block become full-size steps, the inner layers wander and `up` never finds a
    # stable target. Frozen down/inner/norms give `up` fixed features to learn against.
    self.Opt_TrunkFreezeBlocks = [int(v) for v in (config_opt.get('TrunkFreezeBlocks') or [])]
    self.Opt_TrunkFreezeUntilPositions = int(config_opt.get('TrunkFreezeUntilPositions', 0) or 0)
    if self.Opt_TrunkFreezeBlocks:
      if self.NetDef_NBTInnerLayers <= 0:
        raise ValueError('TrunkFreezeBlocks requires an NBT trunk (NBTInnerLayers > 0)')
      if any(v < 0 or v >= self.NetDef_NumLayers for v in self.Opt_TrunkFreezeBlocks):
        raise ValueError(f'TrunkFreezeBlocks {self.Opt_TrunkFreezeBlocks}: indices must lie in [0, {self.NetDef_NumLayers - 1}]')
      if self.Opt_TrunkFreezeUntilPositions <= 0:
        raise ValueError('TrunkFreezeBlocks needs TrunkFreezeUntilPositions > 0 (absolute position where the freeze ends)')

    # TrunkGrowInsertAfter identity guards (review 2026-09-29): these settings hold per-layer constants
    # OUTSIDE the state dict (DeepNorm alpha from NumLayers, Affine fixscale from the block index, Diff++
    # norm scale from the layer index), so moving a trained block to a new index would silently change it.
    if self.Opt_TrunkGrowInsertAfter:
      if self.NetDef_DeepNorm and not self.NetDef_NBTInnerPreNorm:
        raise ValueError('TrunkGrowInsertAfter with DeepNorm post-norm inner layers: alpha depends on NumLayers, the grown net would not be an identity')
      if self.NetDef_NBTProjNorm == 'Affine':
        raise ValueError("TrunkGrowInsertAfter with NBTProjNorm 'Affine': the fixscale depends on the block index, moved blocks would change")
      if int(self.NetDef_UseDiffAttention or 0) >= 2:
        raise ValueError('TrunkGrowInsertAfter with UseDiffAttention >= 2: the Diff++ norm scale depends on the layer index')
      if self.NetDef_LoopCount != 1:
        raise ValueError('TrunkGrowInsertAfter requires LoopCount 1')

    self.NetDef_TestValue = config_net_def.get('TestValue', 0)

    # SoftMoEConfig is a nested structure, so it requires special handling
    soft_moe_config = config_net_def.get('SoftMoEConfig', {})
    self.NetDef_SoftMoE_MoEMode = soft_moe_config.get('MoEMode', 'None')
    self.NetDef_SoftMoE_OnlyForAlternatingLayers = soft_moe_config.get('OnlyForAlternatingLayers', True)
    self.NetDef_SoftMoE_NumExperts = soft_moe_config.get('NumExperts', 0)
    self.NetDef_SoftMoE_NumSlotsPerExpert = soft_moe_config.get('NumSlotsPerExpert', 0)
    self.NetDef_SoftMoE_UseNormalization = soft_moe_config.get('UseNormalization', False)
    self.NetDef_SoftMoE_UseBias = soft_moe_config.get('UseBias', True)
    # Runde-3-validering: NumExperts>0 med MoEMode 'None' krasjet foerst ved
    # forward (assert i encoder_layer); motsatt kombinasjon var stille no-op.
    _moe_on = str(self.NetDef_SoftMoE_MoEMode) not in ('None', '', 'none')
    assert _moe_on == (int(self.NetDef_SoftMoE_NumExperts or 0) > 0),         (f'SoftMoEConfig inkonsistent: MoEMode={self.NetDef_SoftMoE_MoEMode!r} '
         f'med NumExperts={self.NetDef_SoftMoE_NumExperts} — sett begge eller ingen')
    # Fine-grained MoE: pre-projects ffn_dim -> ExpertInputDim before phi
    # routing + expert processing. Only meaningful in ReplaceLinearSecondLayer
    # mode. 0 disables (default — experts process full ffn_dim).
    self.NetDef_SoftMoE_ExpertInputDim = soft_moe_config.get('ExpertInputDim', 0)

    # TSB (Tactical SwiGLU Bypass) — nested config block.
    # Per-block parallel SwiGLU FFN + scalar gate added beside the orig FFN.
    # When Enabled=false (default), all TSB code paths are no-ops.
    tsb_config = config_net_def.get('TSBConfig', {})
    self.NetDef_TSB_Enabled = tsb_config.get('Enabled', False)
    self.NetDef_TSB_FFNMultiplier = tsb_config.get('FFNMultiplier', 1)
    self.NetDef_TSB_GateBiasInit = tsb_config.get('GateBiasInit', -4.0)
    self.NetDef_TSB_GateMLPHiddenDivisor = tsb_config.get('GateMLPHiddenDivisor', 8)

    # NBT-BT6 HYBRID (2026-11-13, bt6_hybrid.py / bt6_net.py; BT6_INTEGRATION_NOTES.txt). An NBT trunk whose inner
    # layers are Lc0 BT6 layers (LayerNorm eps 1e-3, QKVG with the 2*sigmoid output gate, sigmoid GLU with hidden =
    # inner width, per-layer relation terms C1/Pk/Pq, pair-stream read C2, edge read / door / post-softmax gate), the
    # static pair stream and edge state built from the 34 BT6 relation channels of OUR record, edge sites after the
    # last inner layer of the blocks in BT6EdgeSites, BT6's attention policy head on the trunk-end state, our value
    # heads. No smolgen, no move-token decoder. The BT6 parts are the classes verified against the real BT6 program.
    self.NetDef_BT6Hybrid = bool(config_net_def.get('BT6Hybrid', False))
    _bt6_sites = config_net_def.get('BT6EdgeSites', None)
    if isinstance(_bt6_sites, str):
      _bt6_sites = [int(t) for t in _bt6_sites.split(',') if t.strip()]
    if _bt6_sites is None:
      # default: BT6 has five sites over its 24 layers (after layers 4, 8, 12, 16, 20). 10 blocks (the 1536 / 768
      # 10 x 3 target): every second block boundary, after blocks 0, 2, 4, 6, 8 -- five sites as BT6, regular.
      # 8 blocks: BT6's positions moved to the nearest boundaries (0, 2, 3, 4, 6). Otherwise every boundary.
      _nb = int(self.NetDef_NumLayers) // max(1, int(self.NetDef_LoopCount))
      _bt6_sites = {10: [0, 2, 4, 6, 8], 8: [0, 2, 3, 4, 6]}.get(_nb, list(range(max(0, _nb - 1))))
    self.NetDef_BT6EdgeSites = [int(t) for t in _bt6_sites]
    self.NetDef_BT6EdgeDim = int(config_net_def.get('BT6EdgeDim', 16) or 16)
    self.NetDef_BT6PairChannels = int(config_net_def.get('BT6PairChannels', 16) or 16)
    self.NetDef_BT6SiteHidden = int(config_net_def.get('BT6SiteHidden', 64) or 64)
    self.NetDef_BT6TripletHeads = int(config_net_def.get('BT6TripletHeads', 4) or 4)
    # BT6Triplet (2026-11-16): false builds the edge sites WITHOUT the triplet branch (readback + edge FFN only).
    # Knockout of the nt arm @100M: the triplet was the least used part of the sites. Default true (as BT6).
    self.NetDef_BT6Triplet = bool(config_net_def.get('BT6Triplet', True))
    self.NetDef_BT6RevEdge = bool(config_net_def.get('BT6RevEdge', True))
    self.NetDef_BT6GateCap = bool(config_net_def.get('BT6GateCap', False))
    # BT6EdgeValues (2026-11-25): the term layers add the attention-weighted edge state to A @ V (edge message,
    # bt6_native_terms.BT6NativeTerms.enable_edge_values; zero-init projection Ue = identity at init). Needs
    # BT6NativeLayers. Not in the TensorRT plugin yet (plain ONNX serves it).
    self.NetDef_BT6EdgeValues = bool(config_net_def.get('BT6EdgeValues', False))
    self.NetDef_BT6OutputGateScale = float(config_net_def.get('BT6OutputGateScale', 2.0))
    self.NetDef_BT6InnerNormEps = float(config_net_def.get('BT6InnerNormEps', 1e-3))
    # BT6LogitAssembly (2026-11-13, speed work): precision of the attention LOGIT ASSEMBLY of the BT6 inner layers
    # under bf16 autocast -- q.k, relation / pair terms, edge read, door product. 'autocast' = the autocast dtype
    # (bf16 compute, as BT6 is trained); 'float32' = float32 (about 2x the memory traffic of the pairwise tensors).
    # Softmax, the post-softmax gate, the output gate and every rms are float32 in both; H is cast to float32 before
    # the softmax. Same function either way; without autocast (CPU, export) everything is float32.
    self.NetDef_BT6LogitAssembly = str(config_net_def.get('BT6LogitAssembly', 'autocast') or 'autocast')
    if self.NetDef_BT6LogitAssembly not in ('autocast', 'float32'):
      raise ValueError(f"BT6LogitAssembly must be 'autocast' or 'float32' (got {self.NetDef_BT6LogitAssembly!r})")
    # ---- CONFIG LEVERS for training speed (2026-11-13). All default OFF = exact BT6 inner layers. Each one changes
    # the net's function or its training numerics; REPORT_hybrid_speed.txt has the measured table.
    # BT6TermsInnerLayers: inner-layer positions (0-based, within each block) that carry the relation / pair / edge
    #   terms (C1, Pk, Pq, C2, edge read, door, post-softmax gate). The other inner layers are plain QKVG attention
    #   with the output gate, LayerNorm and sigmoid GLU (= a BT6 layer with zero tables; exported as such; they hold
    #   no reader parameters). None = all positions (BT6). An edge site reads the logits of the block's LAST inner
    #   layer; when that layer has no terms the site reads its q.k / sqrt(head_dim).
    _bt6_terms = config_net_def.get('BT6TermsInnerLayers', None)
    if isinstance(_bt6_terms, str):
      _bt6_terms = [int(t) for t in _bt6_terms.strip('[]').split(',') if t.strip()]
    self.NetDef_BT6TermsInnerLayers = None if _bt6_terms is None else [int(t) for t in _bt6_terms]
    # BT6TermsLayers (2026-11-23; FLAT trunk only, NBTInnerLayers 0 + BT6NativeLayers): the plain encoder layers
    #   (0-based) whose attention carries BT6's term reads. None = every layer. On a flat trunk BT6EdgeSites are
    #   LAYER indices (a site after layer i, read by the layers after it); a site reads the layer's q.k / sqrt(hd)
    #   plus its per-head bias (templates), as a site on an NBT block reads its last inner layer.
    _bt6_terms_l = config_net_def.get('BT6TermsLayers', None)
    if isinstance(_bt6_terms_l, str):
      _bt6_terms_l = [int(t) for t in _bt6_terms_l.strip('[]').split(',') if t.strip()]
    self.NetDef_BT6TermsLayers = None if _bt6_terms_l is None else [int(t) for t in _bt6_terms_l]
    # BT6ShareReadersPerBlock: ONE set of reader parameters per block (t_node, t_edge, C1, C2, We, Wm, Wg, bg),
    #   used by all its inner layers that carry terms; the tensors that depend only on E, Z0 and the edge state are
    #   computed once per block. Pk / Pq stay per layer.
    self.NetDef_BT6ShareReadersPerBlock = bool(config_net_def.get('BT6ShareReadersPerBlock', False))
    # BT6StackReadsPerBlock: function-PRESERVING arrangement switch: the K per-layer read / door / gate matmuls of
    #   a block run as one stacked matmul (same parameters, same outputs up to rounding).
    self.NetDef_BT6StackReadsPerBlock = bool(config_net_def.get('BT6StackReadsPerBlock', False))
    # BT6PairDtype: 'float32' (BT6: softmax and post-softmax gate in float32) | 'autocast' (training numerics only:
    #   under autocast the door product, softmax and gate stay in the autocast dtype). Needs BT6LogitAssembly autocast.
    self.NetDef_BT6PairDtype = str(config_net_def.get('BT6PairDtype', 'float32') or 'float32')
    if self.NetDef_BT6PairDtype not in ('float32', 'autocast'):
      raise ValueError(f"BT6PairDtype must be 'float32' or 'autocast' (got {self.NetDef_BT6PairDtype!r})")
    # BT6SharedSmolgen (2026-11-13; default off = unchanged net; can be added to a trained net as an identity): one
    #   nbt_layer.SharedSmolgen per NBT block on the normalised block input; its [B, heads, 64, 64] bias is added to
    #   the attention logits (before the softmax) of the TERM-FREE inner layers only (needs BT6TermsInnerLayers that
    #   leaves at least one such layer); the term layers are untouched. The one prep layer (net.smolgenPrepLayer,
    #   Linear(BT6SmolgenHeadDim -> 4096), shared by all blocks) is zero-initialised: exact identity at insertion.
    #   An edge site reading a term-free layer reads q.k / sqrt(head_dim) + bias (as _raw_logits did).
    #   BT6SharedSmolgenDim = the generator's hidden width (sm2), BT6SmolgenPerSquareDim = sm1 width per square,
    #   BT6SmolgenHeadDim = per-head width into the prep layer (our old nets: SmolgenDim 256 / divisor 4 = 64).
    self.NetDef_BT6SharedSmolgen = bool(config_net_def.get('BT6SharedSmolgen', False))
    self.NetDef_BT6SharedSmolgenDim = int(config_net_def.get('BT6SharedSmolgenDim', 512) or 512)
    self.NetDef_BT6SmolgenPerSquareDim = int(config_net_def.get('BT6SmolgenPerSquareDim', 32) or 32)
    self.NetDef_BT6SmolgenHeadDim = int(config_net_def.get('BT6SmolgenHeadDim', 64) or 64)
    self.NetDef_BT6SmolgenActivation = str(config_net_def.get('BT6SmolgenActivation', 'Swish') or 'Swish')
    self.NetDef_BT6PolicyWidth = int(config_net_def.get('BT6PolicyWidth', 1024) or 1024)
    # Soft-policy auxiliary head on the SHARED policy embedding (own Q / K at this width; training-only, never
    # exported). Built only when Opt SoftPolicyWeight > 0; target = ceres_net.soft_policy_target(policy, SoftPolicyTemp).
    self.NetDef_BT6SoftPolicyWidth = int(config_net_def.get('BT6SoftPolicyWidth', 256) or 256)
    # 'bt6' = BT6's embedding form on our bytes (whole-board dense on the 12 current piece bytes -> 64 x
    # BT6EmbeddingDense, concatenated with the per-square record, Mish, LayerNorm, multiplicative gate + positional
    # table, GLU FFN of hidden BT6EmbeddingFFNHidden (0 = ModelDim), LayerNorm); 'linear' = our Linear + norm.
    self.NetDef_BT6Embedding = str(config_net_def.get('BT6Embedding', 'bt6') or 'bt6')
    self.NetDef_BT6EmbeddingDense = int(config_net_def.get('BT6EmbeddingDense', 512) or 512)
    self.NetDef_BT6EmbeddingFFNHidden = int(config_net_def.get('BT6EmbeddingFFNHidden', 0) or 0)
    # Gradient checkpoint per NBT block (training only): the block (its K inner layers and its edge site) is
    # recomputed in backward, so only block-boundary tensors stay alive. Needed for the 8 x 3 target at forward
    # batch 1536 (the pairwise float32 tensors of one BT6 layer are ~6 GiB there). Same outputs with it on or off.
    self.NetDef_BT6CheckpointBlocks = bool(config_net_def.get('BT6CheckpointBlocks', False))
    # BT6SiteDtype (2026-11-16, training speed): 'float32' (default: the whole edge site in float32, as served) |
    #   'autocast' (under autocast the site's channel maps, triplet contractions and edge FFN run in the autocast
    #   dtype; the edge state, every rms, softmax and sigmoid stay float32 -- "BF16 compute with f32 softmax / gates /
    #   rms", as BT6 is trained). Training numerics only: no parameter changes, export unchanged.
    self.NetDef_BT6SiteDtype = str(config_net_def.get('BT6SiteDtype', 'float32') or 'float32')
    if self.NetDef_BT6SiteDtype not in ('float32', 'autocast'):
      raise ValueError(f"BT6SiteDtype must be 'float32' or 'autocast' (got {self.NetDef_BT6SiteDtype!r})")
    # BT6FFNMultiplier (2026-11-16; default 1 = BT6: GLU hidden = inner width): GLU hidden width of the inner layers
    # as a multiple of the inner width. Changes the shapes of ffn.gate / ffn.up / ffn.down: not resumable across.
    self.NetDef_BT6FFNMultiplier = float(config_net_def.get('BT6FFNMultiplier', 1) or 1)
    # BT6NativeLayers (2026-11-16; bt6_native_terms.py): the inner layers stay OUR encoder layers (NormType norms,
    # our FFN, NBTSharedSmolgen as in the plain NBT nets); the layers at BT6TermsInnerLayers get BT6's term reads on
    # their attention logits (relation terms, pair-stream and edge read, door, post-softmax gate), and the edge
    # sites read the logits of the block's last inner layer. Identity at initialisation. Prologue, sites, relation
    # channels and (without UseMoveTokens) BT6's policy head are the hybrid's.
    self.NetDef_BT6NativeLayers = bool(config_net_def.get('BT6NativeLayers', False))
    if self.NetDef_BT6EdgeValues and not self.NetDef_BT6NativeLayers:
      raise ValueError('BT6EdgeValues needs BT6NativeLayers (the edge message is added in the native term layers)')
    # BT6FusedAttention (2026-11-23; bt6_fused_attn.py): the term layers' attention (relation terms, edge / pair read,
    # door, softmax, post-softmax gate, A.v) as ONE Triton kernel per (position, head), forward and backward, on CUDA.
    # Same function; CPU and ONNX export use the reference path. Needs BT6NativeLayers, no gate cap, no pair autocast.
    self.NetDef_BT6FusedAttention = bool(config_net_def.get('BT6FusedAttention', False))
    if self.NetDef_BT6FusedAttention and not self.NetDef_BT6NativeLayers:
      raise ValueError('BT6FusedAttention needs BT6NativeLayers (the kernel is the attention of the native term layers)')
    if self.NetDef_BT6FusedAttention and (bool(config_net_def.get('BT6GateCap', False))
                                          or str(config_net_def.get('BT6PairDtype', 'float32')) == 'autocast'):
      raise ValueError('BT6FusedAttention: BT6GateCap and BT6PairDtype autocast are not supported by the kernel')
    if self.NetDef_BT6FusedAttention and self.NetDef_BT6EdgeValues:
      raise ValueError('BT6FusedAttention and BT6EdgeValues together: the Triton kernel has no edge message')
    _bt6_keys = [k for k in config_net_def if k.startswith('BT6') and k != 'BT6Hybrid']
    if not self.NetDef_BT6Hybrid:
      if _bt6_keys:
        raise ValueError(f'{_bt6_keys} set but BT6Hybrid is off (silent no-op refused)')
    else:
      def _bt6_refuse(cond, what):
        if cond:
          raise ValueError(f'BT6Hybrid: {what}')
      # FLAT trunk (2026-11-23, NBTInnerLayers 0): the BT6 parts on the plain encoder layers. Only the BT6NativeLayers
      # form exists there (BT6Layer inner layers are an NBT construction); blocks = layers for the site indices.
      _bt6_flat = self.NetDef_NBTInnerLayers < 1
      _bt6_refuse(_bt6_flat and not bool(config_net_def.get('BT6NativeLayers', False)),
                  'a flat trunk (NBTInnerLayers 0) needs BT6NativeLayers true (BT6Layer inner layers need an NBT trunk)')
      _bt6_refuse(_bt6_flat and self.NetDef_BT6TermsInnerLayers is not None,
                  'BT6TermsInnerLayers is for NBT blocks; on a flat trunk use BT6TermsLayers')
      _bt6_refuse(not _bt6_flat and self.NetDef_BT6TermsLayers is not None,
                  'BT6TermsLayers is for a flat trunk (NBTInnerLayers 0); on an NBT trunk use BT6TermsInnerLayers')
      _bt6_refuse(self.NetDef_LoopCount != 1, 'requires LoopCount 1')
      _nb = int(self.NetDef_NumLayers)
      if _bt6_flat:
        _bt6_refuse(int(self.NetDef_ModelDim) % int(self.NetDef_NumHeads) != 0, 'NumHeads must divide ModelDim')
        _bt6_fl = self.NetDef_BT6TermsLayers
        _bt6_refuse(_bt6_fl is not None and (len(set(_bt6_fl)) != len(_bt6_fl) or any(not (0 <= t < _nb) for t in _bt6_fl)),
                    f'BT6TermsLayers {_bt6_fl} must be distinct layer indices in 0..{_nb - 1}')
        _bt6_refuse(_bt6_fl is not None and len(_bt6_fl) == 0, 'BT6TermsLayers is empty (no layer reads the BT6 terms)')
        # every edge state a site writes must be read (otherwise its parameters get no gradient: DDP fails): the last
        # site needs a term layer after it, or the decoder reading the final edge state (MoveTokenEdgeInput)
        _bt6_terms_all = list(range(_nb)) if _bt6_fl is None else _bt6_fl
        _bt6_refuse(bool(self.NetDef_BT6EdgeSites) and not bool(config_net_def.get('MoveTokenEdgeInput', False))
                    and not any(t > max(self.NetDef_BT6EdgeSites) for t in _bt6_terms_all),
                    f'BT6EdgeSites {self.NetDef_BT6EdgeSites}: no term layer after the last site reads its edge state '
                    '(add one to BT6TermsLayers or set MoveTokenEdgeInput)')
        _bt6_refuse(self.NetDef_BT6SharedSmolgen or self.NetDef_BT6CheckpointBlocks or self.NetDef_BT6ShareReadersPerBlock
                    or self.NetDef_BT6StackReadsPerBlock or bool(config_net_def.get('NBTSharedSmolgen', False)),
                    'flat trunk: BT6SharedSmolgen / BT6CheckpointBlocks / BT6ShareReadersPerBlock / BT6StackReadsPerBlock '
                    '/ NBTSharedSmolgen are NBT-block levers')
      else:
        _bt6_refuse(self.NetDef_NBTMidDim % int(self.NetDef_NBTInnerHeads) != 0, 'NBTInnerHeads must divide the inner width')
      _bt6_refuse(sorted(set(self.NetDef_BT6EdgeSites)) != sorted(self.NetDef_BT6EdgeSites)
                  or any(not (0 <= s < _nb - 1) for s in self.NetDef_BT6EdgeSites),
                  f'BT6EdgeSites {self.NetDef_BT6EdgeSites} must be distinct block indices in 0..{_nb - 2} '
                  '(a site after the last block has no reader: the policy head reads only the static pair stream)')
      _bt6_refuse(self.NetDef_BT6EdgeDim % self.NetDef_BT6TripletHeads != 0, 'BT6EdgeDim must be divisible by BT6TripletHeads')
      _bt6_tl = self.NetDef_BT6TermsInnerLayers
      _bt6_refuse(_bt6_tl is not None and (len(set(_bt6_tl)) != len(_bt6_tl)
                                           or any(not (0 <= t < self.NetDef_NBTInnerLayers) for t in _bt6_tl)),
                  f'BT6TermsInnerLayers {_bt6_tl} must be distinct inner-layer positions in 0..{self.NetDef_NBTInnerLayers - 1}')
      _bt6_refuse(self.NetDef_BT6PairDtype == 'autocast' and self.NetDef_BT6LogitAssembly != 'autocast',
                  "BT6PairDtype 'autocast' needs BT6LogitAssembly 'autocast'")
      _bt6_refuse(self.NetDef_BT6SharedSmolgen and (_bt6_tl is None or len(set(_bt6_tl)) >= self.NetDef_NBTInnerLayers),
                  'BT6SharedSmolgen needs term-free inner layers (its bias goes to their logits): set BT6TermsInnerLayers '
                  'to fewer positions than NBTInnerLayers')
      _bt6_refuse(self.NetDef_BT6ShareReadersPerBlock and _bt6_tl is not None and len(_bt6_tl) == 0,
                  'BT6ShareReadersPerBlock with an empty BT6TermsInnerLayers: there are no readers to share')
      _bt6_refuse(self.NetDef_BT6Embedding not in ('bt6', 'linear'), f"BT6Embedding must be 'bt6' or 'linear' (got {self.NetDef_BT6Embedding!r})")
      _bt6_refuse(self.NetDef_BT6PolicyWidth < 8 or self.NetDef_BT6SoftPolicyWidth < 8, 'policy widths must be >= 8')
      _bt6_ffn_hidden = self.NetDef_BT6FFNMultiplier * self.NetDef_NBTMidDim
      _bt6_refuse(self.NetDef_BT6FFNMultiplier <= 0 or _bt6_ffn_hidden != int(_bt6_ffn_hidden),
                  f'BT6FFNMultiplier {self.NetDef_BT6FFNMultiplier} must give a whole GLU hidden width (inner width '
                  f'{self.NetDef_NBTMidDim})')
      if self.NetDef_UseMoveTokens:
        # --- hybrid WITH the move-token decoder (2026-11-16): the decoder owns the policy and feeds the value heads
        # exactly as in the plain NBT nets; BT6's attention policy head and its soft-policy twin are not built.
        _bt6_refuse(float(config_opt.get('SoftPolicyWeight', 0) or 0) > 0,
                    'SoftPolicyWeight is the BT6 soft-policy head, which reads the BT6 policy embedding; with the '
                    'move-token decoder use LossMoveTokenSoftPolicyMultiplier')
        _bt6_refuse(float(config_opt.get('LossMoveTokenAuxMLPMultiplier', 0) or 0) > 0,
                    'LossMoveTokenAuxMLPMultiplier needs the flat policy MLP, which a hybrid net does not build')
        _bt6_refuse(bool(self.NetDef_MoveTokenTrunkMix) or float(config_opt.get('MidDecoderPolicyWeight', 0) or 0) > 0,
                    'MoveTokenTrunkMix / MidDecoderPolicyWeight are not wired for the hybrid trunk')
      else:
        # --- the decoder is absent: every decoder-bound key is refused, not ignored
        _mt_net = sorted(k for k in config_net_def if k.startswith('MoveToken'))
        _bt6_refuse(bool(_mt_net), f'decoder-bound net keys {_mt_net} are set but there is no move-token decoder in this net; remove them')
        _mt_opt = sorted(k for k in config_opt if ('MoveToken' in k) or k in ('LearningRateDecoderRatio', 'TrainOnlyActionHead'))
        _mt_opt = [k for k in _mt_opt if config_opt.get(k) not in (None, 0, 0.0, False, '', [])]
        _bt6_refuse(bool(_mt_opt), f'decoder-bound optimisation keys {_mt_opt} are set but there is no move-token decoder in this '
                    'net (the decoder soft-policy, Plackett-Luce / value-order, minimax, q-regression, action and reply '
                    'losses read decoder tokens). Use SoftPolicyWeight / SoftPolicyTemp for the BT6 soft-policy head.')
        _bt6_refuse(str(getattr(self, 'Opt_MuonAdamWScope', '') or '') == 'all-non-trunk+decoder',
                    "MuonAdamWScope 'all-non-trunk+decoder' needs a decoder; use 'all-non-trunk' or 'ffn-only'")
      # --- trunk options that assume ordinary encoder layers or a per-head 64x64 bias of ours
      _smolgen_on = int(self.NetDef_SmolgenDimPerSquare or 0) > 0 and int(config_net_def.get('SmolgenDim', 0) or 0) > 0
      _bt6_native = self.NetDef_BT6NativeLayers
      if _bt6_native:
        # our own inner layers: the switches that rearrange or replace BT6Layer internals have nothing to act on
        for _cond, _what in (
            (self.NetDef_BT6SharedSmolgen, 'BT6NativeLayers: use NBTSharedSmolgen (our own block smolgen), not BT6SharedSmolgen'),
            (self.NetDef_BT6FFNMultiplier != 1, 'BT6NativeLayers: the FFN is our own (FFNMultiplier); BT6FFNMultiplier must be 1'),
            (self.NetDef_BT6CheckpointBlocks or self.NetDef_BT6ShareReadersPerBlock or self.NetDef_BT6StackReadsPerBlock,
             'BT6NativeLayers: BT6CheckpointBlocks / BT6ShareReadersPerBlock / BT6StackReadsPerBlock are not wired'),
            (_smolgen_on and not self.NetDef_NBTSharedSmolgen,
             'BT6NativeLayers: per-layer smolgen is not supported in a term layer; '
             + ('a flat trunk has no smolgen option with BT6 (set SmolgenDimPerSquare 0 and SmolgenDim 0)'
                if int(self.NetDef_NBTInnerLayers) < 1 else 'use NBTSharedSmolgen')),
            # QK-norm is allowed (2026-11-23): the term reads take the layer's Q / K after qLN / kLN, i.e. the same
            # Q / K its own q.k uses. QK-clip is inert on QK-norm layers (apply_qk_clip returns before scaling), so
            # Pq / Pk are not scaled there either -- the same rule as for the layer's own Q / K rows.
            (bool(self.NetDef_UseDiffAttention) or float(self.NetDef_SoftCapCutoff or 0) > 0
             or bool(self.NetDef_NonLinearAttention) or not bool(self.NetDef_UseQKV),
             'BT6NativeLayers: plain QKV attention only (no diff attention, soft cap, nonlinear attention)'),
        ):
          _bt6_refuse(_cond, _what)
      for _cond, _what in (
          ((_smolgen_on or self.NetDef_NBTSharedSmolgen) and not _bt6_native,
           'no smolgen (set SmolgenDimPerSquare 0 and SmolgenDim 0, NBTSharedSmolgen off)'),
          (self.NetDef_UseRPE or self.NetDef_UseRoPE, 'no RPE / RoPE'),
          # 2026-11-23 (review): the BT6 trunk loops (NBT-native and flat) call the layers without these inputs, so
          # their parameters would get no gradient (silent no-op, DDP unused-parameter error) -- refuse them.
          (bool(self.NetDef_UseVisEdgeBias) or bool(self.NetDef_UseRayAttentionBias) or bool(self.NetDef_UseGraphRouteHeads),
           'UseVisEdgeBias / UseRayAttentionBias / UseGraphRouteHeads are not wired for the BT6 trunk'),
          (int(os.environ.get('CERES_PHASE_FILM', '0') or 0) > 0, 'CERES_PHASE_FILM is not wired for the BT6 trunk'),
          (self.NetDef_EGTEdgeStream, 'EGTEdgeStream must be off (BT6\'s own edge stream replaces it)'),
          (bool(self.NetDef_UsePieceRelationBias), 'UsePieceRelationBias must be off'),
          (bool(self.NetDef_UseDualPlane), 'UseDualPlane must be off'),
          (self.NetDef_PieceTokens > 0 or self.NetDef_RegisterTokens > 0 or self.NetDef_NBTMoDCapacity > 0,
           'no piece tokens / register tokens / MoD routing (the relation tensors are 64 x 64)'),
          (self.NetDef_NBTHyperConn > 0 or self.NetDef_NBTHyperConnInner > 0, 'no hyper-connections'),
          (self.NetDef_NBTCarry or self.NetDef_NBTReRead > 0, 'NBTCarry / NBTReRead are not wired for BT6 inner layers'),
          (self.NetDef_NBTValueResidual or self.NetDef_NBTHeadMix, 'NBTValueResidual / NBTHeadMix must be off'),
          (bool(self.NetDef_DenseFormer), 'DenseFormer must be off'),
          (int(self.NetDef_RefinerIters or 0) > 0, 'RefinerIters must be 0 (it reads the flat policy head)'),
          (int(self.NetDef_PriorStateDim or 0) > 0, 'PriorStateDim must be 0'),
          (self.NetDef_NBTProjNorm != 'Norm', "NBTProjNorm must be 'Norm' (real norms around the inner stream)"),
          (bool(self.NetDef_TSB_Enabled), 'TSB must be off'),
          (float(getattr(self, 'Opt_SoftPolicyServeBlend', 0) or 0) != 0, 'SoftPolicyServeBlend must be 0'),
      ):
        _bt6_refuse(_cond, _what)

    # ------------------------------------------------------------------ Fry building blocks (2026-11-26)
    # Four blocks after W. Gong's "Fry" chess transformer, each behind its own key, all off by default
    # (FRY_BLOCKS_NOTES.md; square_features.py, fry_input.py, fry_heads.py, dot_product_attention.project_gqa).
    #
    # SquareFeatures: per square the sum of 23 rows of one zero-init [1735, ModelDim] table (offsets to the kings and
    #   queens, the 8 neighbours, first piece and distance on 8 rays, knight-attack counts, nearest pawn up / down the
    #   file), computed inside forward from record bytes 0..12 and added to the embedding (after its norm). Works on
    #   every trunk and every embedding (Linear, BT6-form, FryInput).
    self.NetDef_SquareFeatures = bool(config_net_def.get('SquareFeatures', False))
    # Extended square features (2026-11-27, square_features_plus.py; puzzle-only ladder). Each its own key, all off.
    for _k in ('DropNeighbours', 'LinePairs', 'CheapestAttackers', 'AttackCounts', 'KingSafety', 'Ray2'):
      setattr(self, 'NetDef_SquareFeatures' + _k, bool(config_net_def.get('SquareFeatures' + _k, False)))
    if self.NetDef_SquareFeaturesDropNeighbours and not self.NetDef_SquareFeatures:
      raise ValueError('SquareFeaturesDropNeighbours needs SquareFeatures (silent no-op refused)')
    # SquareFeaturesReinject (2026-11-27b): list of layer indices; before each, the square-feature table sum is added
    # to the stream again, times a learned per-layer scalar (init 1; the table is zero-init, so step 0 is unchanged).
    self.NetDef_SquareFeaturesReinject = [int(i) for i in (config_net_def.get('SquareFeaturesReinject', None) or [])]
    if self.NetDef_SquareFeaturesReinject:
      _sqf_any = bool(config_net_def.get('SquareFeatures', False)) or any(
          bool(config_net_def.get('SquareFeatures' + _k, False)) for _k in ('LinePairs', 'CheapestAttackers', 'AttackCounts', 'KingSafety', 'Ray2'))
      if not _sqf_any:
        raise ValueError('SquareFeaturesReinject needs a square-feature table (silent no-op refused)')
      _nl = int(config_net_def.get('NumLayers', 0))
      if any(i < 1 or i >= _nl for i in self.NetDef_SquareFeaturesReinject) or len(set(self.NetDef_SquareFeaturesReinject)) != len(self.NetDef_SquareFeaturesReinject):
        raise ValueError(f'SquareFeaturesReinject {self.NetDef_SquareFeaturesReinject}: distinct layer indices in 1..NumLayers-1')
    # Board-geometry mixing blocks (2026-11-28, board_mixers.py; puzzle-ladder night builds). Off by default; each runs
    # AFTER the listed trunk layers and adds to the residual through a zero-init output projection (identity at init).
    #   BoardConvLayers / BoardConvChannels (default 128): 8 x 8 depthwise convolution, king zone 3 x 3 + knight taps.
    #   RayScanLayers / RayScanChannels (default 32 per direction): gated linear scan along the 8 rays of every square.
    # MoveTokenEarlyReadLayer (layer index, default None = off): the move-token decoder also reads the trunk state after
    #   that layer (rms-normalised): per-channel zero-init gain into its square memory, and a zero-init from / to
    #   projection into every move token's input.
    # EdgePolicyLogits: every move token's 4 slot logits += rms(edge[from, to]) . w (one zero-init [d_e, 1] projection
    #   of the final edge state of its pair); needs MoveTokenEdgeInput (the decoder then already receives that state).
    _nl_mix = int(config_net_def.get('NumLayers', 0))
    for _mk in ('BoardConv', 'RayScan'):
      _ml = [int(i) for i in (config_net_def.get(_mk + 'Layers', None) or [])]
      if _ml and (any(i < 0 or i >= _nl_mix for i in _ml) or len(set(_ml)) != len(_ml)):
        raise ValueError(f'{_mk}Layers {_ml}: distinct layer indices in 0..NumLayers-1')
      setattr(self, f'NetDef_{_mk}Layers', sorted(_ml))
      _mc = config_net_def.get(_mk + 'Channels', None)
      if _mc is not None and not _ml:
        raise ValueError(f'{_mk}Channels set without {_mk}Layers (silent no-op refused)')
      setattr(self, f'NetDef_{_mk}Channels', int(_mc) if _mc is not None else (128 if _mk == 'BoardConv' else 32))
    # 2026-11-28b: also a list of layer indices (the decoder reads every listed state, one zero-init set per state).
    #   NetDef_MoveTokenEarlyReadLayers is the list; NetDef_MoveTokenEarlyReadLayer stays the first index (or None).
    _er = config_net_def.get('MoveTokenEarlyReadLayer', None)
    if _er is None or (isinstance(_er, (list, tuple)) and len(_er) == 0):
      self.NetDef_MoveTokenEarlyReadLayers = []
    elif isinstance(_er, (list, tuple)):
      self.NetDef_MoveTokenEarlyReadLayers = [int(t) for t in _er]
    else:
      self.NetDef_MoveTokenEarlyReadLayers = [int(_er)]
    self.NetDef_MoveTokenEarlyReadLayer = self.NetDef_MoveTokenEarlyReadLayers[0] if self.NetDef_MoveTokenEarlyReadLayers else None
    if self.NetDef_MoveTokenEarlyReadLayers:
      if not self.NetDef_UseMoveTokens:
        raise ValueError('MoveTokenEarlyReadLayer needs UseMoveTokens (silent no-op refused)')
      _erl = self.NetDef_MoveTokenEarlyReadLayers
      if len(set(_erl)) != len(_erl) or any(not (0 <= t < _nl_mix - 1) for t in _erl):
        raise ValueError(f'MoveTokenEarlyReadLayer {_er}: distinct layer indices in 0..NumLayers-2 '
                         f'(the state after the last layer is what the decoder reads already)')
    self.NetDef_EdgePolicyLogits = bool(config_net_def.get('EdgePolicyLogits', False))
    if self.NetDef_EdgePolicyLogits and not (self.NetDef_UseMoveTokens and self.NetDef_MoveTokenEdgeInput):
      raise ValueError('EdgePolicyLogits needs the move-token decoder with MoveTokenEdgeInput (an edge stream)')
    if self.NetDef_BoardConvLayers or self.NetDef_RayScanLayers or self.NetDef_MoveTokenEarlyReadLayer is not None:
      _bm_bad = []
      if int(self.NetDef_LoopCount) != 1: _bm_bad.append('LoopCount 1')
      if self.NetDef_PieceTokens > 0 or self.NetDef_RegisterTokens > 0: _bm_bad.append('no piece / register tokens')
      if self.NetDef_NBTHyperConn > 0: _bm_bad.append('no hyper-connections')
      if bool(config_net_def.get('DenseFormer', False)): _bm_bad.append('no DenseFormer')
      if bool(config_net_def.get('FryInput', False)): _bm_bad.append('no FryInput (70 tokens)')
      if bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)):
        _bm_bad.append('BT6Hybrid needs BT6NativeLayers')
      if bool(config_net_def.get('TrainOn4BoardSequences', False)): _bm_bad.append('no TrainOn4BoardSequences')
      if _bm_bad:
        raise ValueError('BoardConvLayers / RayScanLayers / MoveTokenEarlyReadLayer need: ' + ', '.join(_bm_bad))
    if self.NetDef_MoveTokenEarlyReadLayer is not None and self.Opt_MidDecoderPolicyWeight > 0:
      raise ValueError('MoveTokenEarlyReadLayer: not wired with the mid-depth decoder')
    # Position-level outcome facts (2026-11-27b, position_outcome.py): to every square / to the value heads' input.
    self.NetDef_PositionOutcomeFeatures = bool(config_net_def.get('PositionOutcomeFeatures', False))
    self.NetDef_PositionOutcomeToValueHead = bool(config_net_def.get('PositionOutcomeToValueHead', False))
    # Gives-check row on every move token (2026-11-27, gives_check.py); needs UseMoveTokens.
    self.NetDef_MoveTokenGivesCheck = bool(config_net_def.get('MoveTokenGivesCheck', False))
    # FryInput: 70 tokens = 64 squares + 6 metadata tokens (colour, 4 castling rights, en passant), token + position
    #   embedding INSTEAD of the Linear embedding and its norm; the metadata tokens run through the trunk, attention
    #   templates are 0 on their rows / columns, the heads read the 64 square states (ValueHeadFry reads all 70).
    #   Plain pre-norm encoder trunk only.
    self.NetDef_FryInput = bool(config_net_def.get('FryInput', False))
    # Grouped-query attention with its own query / key width:
    #   AttnKVHeads   number of key / value heads shared by the NumHeads query heads (0 = off = NumHeads)
    #   AttnQKDims    per-head query / key width: one int for all layers or a list with one int per layer (0 / absent
    #                 = ModelDim / NumHeads)
    #   AttnValueDim  per-head value width (0 = ModelDim / NumHeads)
    #   AttnQKVBias   bias on the three projections (Fry has it; our fused qkv has none)
    #   Needs UseQKNorm (per-head RMSNorm of q and k over the q/k width, one gain vector for all heads, then 1 / sqrt(width)).
    self.NetDef_AttnKVHeads = int(config_net_def.get('AttnKVHeads', 0) or 0)
    _qkd = config_net_def.get('AttnQKDims', 0) or 0
    self.NetDef_AttnQKDims = [int(v) for v in _qkd] if isinstance(_qkd, (list, tuple)) else int(_qkd)
    self.NetDef_AttnValueDim = int(config_net_def.get('AttnValueDim', 0) or 0)
    self.NetDef_AttnQKVBias = bool(config_net_def.get('AttnQKVBias', False))
    self.NetDef_AttnGQA = bool(self.NetDef_AttnKVHeads or self.NetDef_AttnQKDims or self.NetDef_AttnValueDim)
    # PolicyHeadFry: from-square x to-square bilinear head with the promotion term, on our 1858 moves (fry_heads.py).
    #   PolicyHeadFryKingCastling: e1h1 / e1a1 read the king's two-square pairs (for loading Fry's own weights only).
    self.NetDef_PolicyHeadFry = bool(config_net_def.get('PolicyHeadFry', False))
    self.NetDef_PolicyHeadFryKingCastling = bool(config_net_def.get('PolicyHeadFryKingCastling', False))
    # ValueHeadFry: the HL-Gauss head's body becomes Fry's (per token ModelDim -> 16, GELU, flatten, -> ValueHeadFryHidden
    #   (0 = ModelDim), GELU, -> HLGaussBuckets). With ValueHLGaussServe it is the served Q and the WDL head supplies D
    #   (the engines need W/D/L). ValueHLGaussServeDraw 'none': served D := 0, W = (1 + Q) / 2, L = (1 - Q) / 2 -- his
    #   head alone; the WDL head is then not trained (LossValueMultiplier must be 0).
    self.NetDef_ValueHeadFry = bool(config_net_def.get('ValueHeadFry', False))
    self.NetDef_ValueHeadFryHidden = int(config_net_def.get('ValueHeadFryHidden', 0) or 0)
    self.NetDef_ValueHLGaussServeDraw = str(config_net_def.get('ValueHLGaussServeDraw', 'wdl') or 'wdl')
    # InputSkipLayer0: with NBTInputSkip on a plain trunk, layer 0 gets the two scalars as well (Fry: every layer;
    #   layer 0 then reads (a_0 + b_0) * embedding). a = 1, b = 0 at init: the function at init is unchanged.
    self.NetDef_InputSkipLayer0 = bool(config_net_def.get('InputSkipLayer0', False))
    # NormEps: epsilon of every trunk norm (ln1 / ln2, trunk-end norm) and of the grouped-query QK-norm. None = the
    #   historical 1e-6 (Fry: 1e-5).
    # FFNNoBias: no bias on the FFN's first and last Linear (Fry's SwiGLU has none; ours has them by default).
    self.NetDef_FFNNoBias = bool(config_net_def.get('FFNNoBias', False))
    _neps = config_net_def.get('NormEps', None)
    self.NetDef_NormEps = None if _neps is None else float(_neps)
    # Opt: WeightDecayScheme 'fry' = decay EVERYTHING (norm gains, biases, embeddings, tables included) except the
    #   QK-norm gains and the input-skip scalars, in both optimizers. WeightDecayFromSchedule c (Fry: 0.17):
    #   WeightDecay := 1 / (c * LearningRateBase * steps), steps = NumTrainingPositions / BatchSizeBackwardPass.
    #   MuonAdamWScope 'fry' (train.py): Muon on every 2-D tensor inside the trunk layers, template mixers included.
    self.Opt_WeightDecayScheme = str(config_opt.get('WeightDecayScheme', 'default') or 'default')
    _wdc = config_opt.get('WeightDecayFromSchedule', None)
    self.Opt_WeightDecayFromSchedule = None if _wdc is None else float(_wdc)

    def _fry_refuse(cond, what):
      if cond:
        raise ValueError(f'Fry blocks: {what}')
    _plain = int(self.NetDef_NBTInnerLayers) < 1
    _bt6 = bool(config_net_def.get('BT6Hybrid', False))
    _lora = int(config_net_def.get('LoRARankDivisor', 0) or 0) > 0 or int(config_opt.get('LoRARankDivisor', 0) or 0) > 0
    _fry_refuse(self.Opt_WeightDecayScheme not in ('default', 'fry'), f"WeightDecayScheme must be 'default' or 'fry' (got {self.Opt_WeightDecayScheme!r})")
    _fry_refuse(self.Opt_WeightDecayScheme == 'fry' and bool(self.Opt_MuonHonorNoDecay),
                "WeightDecayScheme 'fry' defines the no-decay set itself: MuonHonorNoDecay must be off")
    _fry_refuse(self.Opt_WeightDecayFromSchedule is not None and self.Opt_WeightDecayFromSchedule <= 0, 'WeightDecayFromSchedule must be > 0')
    if self.Opt_WeightDecayFromSchedule is not None:
      _fry_refuse('WeightDecay' in config_opt and config_opt['WeightDecay'] is not None,
                  'WeightDecayFromSchedule computes WeightDecay: remove the WeightDecay key (or set it to null)')
      _steps = float(self.Opt_NumTrainingPositions) / float(self.Opt_BatchSizeBackwardPass)
      self.Opt_WeightDecay = 1.0 / (self.Opt_WeightDecayFromSchedule * float(self.Opt_LearningRateBase) * _steps)
      _fry_refuse(self.Opt_WeightDecay >= 0.5, f'WeightDecayFromSchedule gives WeightDecay {self.Opt_WeightDecay:.4g} for {_steps:,.0f} steps '
                  f'(the rule is for full-length runs; set WeightDecay explicitly for a short one)')
      print(f'[config] WeightDecayFromSchedule {self.Opt_WeightDecayFromSchedule}: WeightDecay = 1 / (c * lr {self.Opt_LearningRateBase} '
            f'* {_steps:,.0f} steps) = {self.Opt_WeightDecay:.6g}')
    _fry_refuse(self.Opt_MuonAdamWScope == 'fry' and not _plain, "MuonAdamWScope 'fry' is defined for the plain encoder trunk (NBTInnerLayers 0)")
    _fry_refuse(self.Opt_MuonAdamWScope == 'fry' and _bt6, "MuonAdamWScope 'fry': not with BT6Hybrid (its reader tables must stay out of Muon)")
    _fry_refuse(self.NetDef_NormEps is not None and not (0 < self.NetDef_NormEps < 1e-2), 'NormEps must be in (0, 1e-2)')
    _fry_refuse(self.NetDef_InputSkipLayer0 and not (self.NetDef_NBTInputSkip and _plain),
                'InputSkipLayer0 needs NBTInputSkip on a plain encoder trunk (NBTInnerLayers 0)')
    _fry_refuse(self.NetDef_PolicyHeadFryKingCastling and not self.NetDef_PolicyHeadFry, 'PolicyHeadFryKingCastling set without PolicyHeadFry (silent no-op refused)')
    _fry_refuse(self.NetDef_ValueHeadFryHidden and not self.NetDef_ValueHeadFry, 'ValueHeadFryHidden set without ValueHeadFry (silent no-op refused)')
    _fry_refuse(self.NetDef_ValueHLGaussServeDraw not in ('wdl', 'none'), "ValueHLGaussServeDraw must be 'wdl' or 'none'")
    _fry_refuse(self.NetDef_ValueHLGaussServeDraw == 'none' and not self.NetDef_ValueHLGaussServe,
                "ValueHLGaussServeDraw 'none' set without ValueHLGaussServe (silent no-op refused)")
    _fry_refuse(self.NetDef_FFNNoBias and (not _plain or bool(self.NetDef_TSB_Enabled) or int(self.NetDef_SoftMoE_NumExperts or 0) > 0),
                'FFNNoBias: plain encoder trunk, no TSB / SoftMoE')
    if self.NetDef_MoveTokenGivesCheck and not bool(getattr(self, 'NetDef_UseMoveTokens', False)):
      raise ValueError('MoveTokenGivesCheck needs UseMoveTokens (silent no-op refused)')
    # Post-move relation masks in the decoder attention (2026-11-28, move_relations.py; "BT6 for moves"):
    #   MoveTokenRelations        (bool) six exact masks of the board after each candidate move (attacks from `to`,
    #                             discovered lines through `from`, check lines, their king's flights, capturers /
    #                             defenders of `to`) as zero-init BT6-style terms (C1 + q.Pq per head and channel) on
    #                             the token -> square attention logits; step 0 == the control
    #   MoveTokenRelationsCounts  (bool, default true) + a zero-init [6 x 9, MoveTokenDim] count table into the token input
    #   MoveTokenRelationsSite    'auto' (default: the block's post-move attention when it has one, else its
    #                             cross-attention) | 'cross' | 'post_move'
    #   MoveTokenRelationsBlocks  list of decoder block indices (absent / 'all' = every block)
    self.NetDef_MoveTokenRelations = bool(config_net_def.get('MoveTokenRelations', False))
    self.NetDef_MoveTokenRelationsCounts = bool(config_net_def.get('MoveTokenRelationsCounts', True))
    self.NetDef_MoveTokenRelationsSite = str(config_net_def.get('MoveTokenRelationsSite', 'auto') or 'auto')
    _mrb = config_net_def.get('MoveTokenRelationsBlocks', None)
    _mr_sub = [k for k in ('MoveTokenRelationsCounts', 'MoveTokenRelationsSite', 'MoveTokenRelationsBlocks') if k in config_net_def]
    if not self.NetDef_MoveTokenRelations:
      if _mr_sub:
        raise ValueError(f'{", ".join(_mr_sub)} set without MoveTokenRelations (silent no-op refused)')
      self.NetDef_MoveTokenRelationsBlocks = None
    else:
      def _mr_refuse(cond, what):
        if cond:
          raise ValueError(f'MoveTokenRelations: {what}')
      _mr_refuse(not self.NetDef_UseMoveTokens, 'needs the move-token decoder (UseMoveTokens true) (silent no-op refused)')
      _mr_refuse(bool(config_net_def.get('TrainOn4BoardSequences', False)), 'does not combine with TrainOn4BoardSequences')
      _mr_refuse(bool(config_net_def.get('FryInput', False)), 'does not combine with FryInput (70 tokens)')
      _mr_refuse(self.NetDef_MoveTokenRelationsSite not in ('auto', 'cross', 'post_move'),
                 f"MoveTokenRelationsSite must be 'auto', 'cross' or 'post_move', got {self.NetDef_MoveTokenRelationsSite!r}")
      _nl_mr = int(self.NetDef_MoveTokenLayers)
      if _mrb in (None, 'all', ''):
        self.NetDef_MoveTokenRelationsBlocks = None
        _mr_blocks = list(range(_nl_mr))
      else:
        _mr_refuse(not isinstance(_mrb, (list, tuple)), f"MoveTokenRelationsBlocks must be 'all' or a list of block indices, got {_mrb!r}")
        _mr_blocks = [int(i) for i in _mrb]
        _mr_refuse(not _mr_blocks or len(set(_mr_blocks)) != len(_mr_blocks) or any(i < 0 or i >= _nl_mr for i in _mr_blocks),
                   f'MoveTokenRelationsBlocks must be unique block indices in [0, MoveTokenLayers={_nl_mr}), got {_mrb!r}')
        self.NetDef_MoveTokenRelationsBlocks = sorted(_mr_blocks)
      if self.NetDef_MoveTokenRelationsSite == 'post_move':
        _pm_set = (set(range(_nl_mr)) if self.NetDef_MoveTokenPostMoveBlocks is None else set(self.NetDef_MoveTokenPostMoveBlocks))                   if self.NetDef_MoveTokenPostMove else set()
        _mr_refuse(not set(_mr_blocks) <= _pm_set,
                   f"MoveTokenRelationsSite 'post_move': blocks {sorted(set(_mr_blocks) - _pm_set)} have no post-move attention (MoveTokenPostMove / MoveTokenPostMoveBlocks)")
    if self.NetDef_SquareFeatures or any(getattr(self, 'NetDef_SquareFeatures' + _k) for _k in ('LinePairs', 'CheapestAttackers', 'AttackCounts', 'KingSafety', 'Ray2')):
      _fry_refuse(int(self.NetDef_PriorStateDim or 0) > 0, 'SquareFeatures: PriorStateDim must be 0')
      _fry_refuse(self.NetDef_PieceTokens > 0 or self.NetDef_RegisterTokens > 0, 'SquareFeatures: not wired with PieceTokens / RegisterTokens')
    if self.NetDef_AttnGQA:
      _heads = int(self.NetDef_NumHeads)
      _kvh = self.NetDef_AttnKVHeads or _heads
      _nl = int(self.NetDef_NumLayers) // int(self.NetDef_LoopCount)
      _fry_refuse(not _plain, 'grouped-query / narrow-QK attention is wired for the plain encoder trunk (NBTInnerLayers 0)')
      _fry_refuse(_kvh < 1 or _heads % _kvh != 0, f'AttnKVHeads {_kvh} must divide NumHeads {_heads}')
      _fry_refuse(not self.NetDef_UseQKNorm, 'grouped-query / narrow-QK attention needs UseQKNorm')
      _fry_refuse(isinstance(self.NetDef_AttnQKDims, list) and len(self.NetDef_AttnQKDims) != _nl,
                  f'AttnQKDims as a list needs one entry per (distinct) layer ({_nl})')
      _fry_refuse(any(int(v) < 1 for v in (self.NetDef_AttnQKDims if isinstance(self.NetDef_AttnQKDims, list) else [self.NetDef_AttnQKDims or 1])),
                  'AttnQKDims entries must be >= 1')
      for _key, _on in (('BT6Hybrid without BT6NativeLayers (BT6Layer inner layers have their own attention)',
                         _bt6 and not bool(config_net_def.get('BT6NativeLayers', False))),
                        ('BT6FusedAttention (the Triton kernel assumes the fused q, k)', bool(config_net_def.get('BT6FusedAttention', False))),
                        ('BT6EdgeValues', bool(config_net_def.get('BT6EdgeValues', False))),
                        ('EGTEdgeStream', bool(config_net_def.get('EGTEdgeStream', False))),
                        ('UseRPE', bool(config_net_def.get('UseRPE', False))), ('UseRoPE', bool(config_net_def.get('UseRoPE', False))),
                        ('NonLinearAttention', bool(config_net_def.get('NonLinearAttention', False))),
                        ('UseDiffAttention', bool(config_net_def.get('UseDiffAttention', False))),
                        ('AttentionMultiplier != 1', int(config_net_def.get('AttentionMultiplier', 1) or 1) != 1),
                        ('VisEdgeGates', bool(config_net_def.get('VisEdgeGates', ''))),
                        ('UseGraphRouteHeads', bool(config_net_def.get('UseGraphRouteHeads', False))),
                        ('UseQKV false', not bool(config_net_def.get('UseQKV', True))),
                        ('MuonPerHeadAttention', bool(config_opt.get('MuonPerHeadAttention', False))),
                        ('GatedAttentionOutput', bool(config_opt.get('GatedAttentionOutput', 0))),
                        ('LoRA (LoRARankDivisor)', _lora)):
        _fry_refuse(_on, f'grouped-query / narrow-QK attention does not combine with {_key}')
    elif self.NetDef_AttnQKVBias:
      _fry_refuse(True, 'AttnQKVBias set without AttnKVHeads / AttnQKDims / AttnValueDim (silent no-op refused)')
    if self.NetDef_FryInput:
      _fry_refuse(not _plain or not self.NetDef_PreNorm, 'FryInput needs the plain pre-norm encoder trunk (NBTInnerLayers 0, PreNorm true)')
      _fry_refuse(int(self.NetDef_LoopCount) != 1, 'FryInput: LoopCount 1')
      _smol = int(config_net_def.get('SmolgenDimPerSquare', 0) or 0) > 0 and int(config_net_def.get('SmolgenDim', 0) or 0) > 0
      for _key, _on in (('BT6Hybrid (relations, pair stream, edge sites and its embedding are 64-token)', _bt6),
                        ('EGTEdgeStream (64 x 64 edge state)', bool(config_net_def.get('EGTEdgeStream', False))),
                        ('smolgen (SmolgenDimPerSquare / SmolgenDim; 64-token generator)', _smol),
                        ('SmolBasisK / SmolStaticMode', bool(config_net_def.get('SmolBasisK', 0)) or bool(config_net_def.get('SmolStaticMode', 0))),
                        ('UseRPE', bool(config_net_def.get('UseRPE', False))), ('UseRoPE', bool(config_net_def.get('UseRoPE', False))),
                        ('UseRelBias', bool(config_net_def.get('UseRelBias', False))),
                        ('DenseFormer', bool(config_net_def.get('DenseFormer', False))),
                        ('PieceTokens', self.NetDef_PieceTokens > 0), ('RegisterTokens', self.NetDef_RegisterTokens > 0),
                        ('UsePieceRelationBias', bool(config_net_def.get('UsePieceRelationBias', False))),
                        ('UseRayAttentionBias', bool(config_net_def.get('UseRayAttentionBias', False))),
                        ('UseVisEdgeBias', bool(config_net_def.get('UseVisEdgeBias', False))),
                        ('UseGraphRouteHeads', bool(config_net_def.get('UseGraphRouteHeads', False))),
                        ('UseKingDistChannels', bool(config_net_def.get('UseKingDistChannels', False))),
                        ('UseSpectralPE', bool(config_net_def.get('UseSpectralPE', False))),
                        ('UseDualPlane', bool(config_net_def.get('UseDualPlane', False))),
                        ('UseTacticalCodebook', bool(config_net_def.get('UseTacticalCodebook', False))),
                        ('UsePhaseFiLM', bool(config_net_def.get('UsePhaseFiLM', False))),
                        ('RefinerIters', int(config_net_def.get('RefinerIters', 0) or 0) > 0),
                        ('PriorStateDim', int(self.NetDef_PriorStateDim or 0) > 0),
                        ('MoveTokenEdgeInput (needs an edge stream)', bool(config_net_def.get('MoveTokenEdgeInput', False))),
                        ('TSBConfig.Enabled', bool(self.NetDef_TSB_Enabled)),
                        ('SoftMoE', int(self.NetDef_SoftMoE_NumExperts or 0) > 0),
                        ('FFNUseGlobalEveryNLayers', int(config_net_def.get('FFNUseGlobalEveryNLayers', 0) or 0) > 0),
                        ('LoRA (LoRARankDivisor)', _lora)):
        _fry_refuse(_on, f'FryInput (70 tokens) does not combine with {_key}')
    if self.NetDef_PolicyHeadFry:
      for _key, _on in (('UseMoveTokens (the decoder owns the policy)', self.NetDef_UseMoveTokens),
                        # BT6Hybrid allowed since 2026-11-27: ceres_net then builds no BT6 policy head (Fry's head owns it)
                        ('UseDualPlane', bool(config_net_def.get('UseDualPlane', False))),
                        ('RefinerIters', int(config_net_def.get('RefinerIters', 0) or 0) > 0),
                        ('PolicyDepthAttention', bool(self.NetDef_PolicyDepthAttention)),
                        ('LoRA (LoRARankDivisor)', _lora)):
        _fry_refuse(_on, f'PolicyHeadFry does not combine with {_key}')
    if self.NetDef_ValueHeadFry:
      _fry_refuse(float(self.Opt_HLGaussWeight or 0) <= 0, 'ValueHeadFry is the body of the HL-Gauss head: needs HLGaussWeight > 0')
      _fry_refuse(_lora, 'ValueHeadFry does not combine with LoRA')

    # Top-k routed MoE FFN (ffn_moe.py, 2026-11-28; all off by default):
    #   FFNMoEExperts  E experts per MoE layer (0 = off; then no other FFNMoE* key may be set)
    #   FFNMoETopK     k experts per token (default 2), 1 <= k <= E; expert hidden = round(FFNMultiplier * ModelDim / k)
    #   FFNMoELayers   list of layer indices, or 'alternate' (default) = layers 1, 3, 5, ...
    #   FFNMoEAuxWeight  weight of the Switch load-balancing loss (default 0.01), averaged over the MoE layers
    # Plain (non-NBT) trunk, LoopCount 1 only.
    _moe_keys = ('FFNMoEExperts', 'FFNMoETopK', 'FFNMoELayers', 'FFNMoEAuxWeight')
    self.NetDef_FFNMoEExperts = int(config_net_def.get('FFNMoEExperts', 0) or 0)
    self.NetDef_FFNMoETopK = int(config_net_def.get('FFNMoETopK', 2))
    self.NetDef_FFNMoEAuxWeight = float(config_net_def.get('FFNMoEAuxWeight', 0.01))
    self.NetDef_FFNMoELayers = []
    def _moe_refuse(cond, what):
      if cond:
        raise ValueError(f'FFNMoE: {what}')
    if self.NetDef_FFNMoEExperts == 0:
      _stray_moe = [k for k in _moe_keys[1:] if k in config_net_def]
      _moe_refuse(bool(_stray_moe), f'{", ".join(_stray_moe)} set but FFNMoEExperts is 0 (silent no-op refused)')
    else:
      from ffn_moe import resolve_moe_layers
      _E, _k = self.NetDef_FFNMoEExperts, self.NetDef_FFNMoETopK
      _moe_refuse(_E < 1, f'FFNMoEExperts must be >= 0, got {_E}')
      _moe_refuse(_E < 2, 'FFNMoEExperts 1 is a dense FFN with a router (use >= 2)')
      _moe_refuse(not 1 <= _k <= _E, f'FFNMoETopK must be in [1, FFNMoEExperts={_E}], got {_k}')
      _moe_refuse(int(self.NetDef_LoopCount) != 1, f'needs LoopCount 1 (got {self.NetDef_LoopCount})')
      _moe_refuse(int(self.NetDef_NBTInnerLayers) > 0, f'needs a plain trunk (NBTInnerLayers 0, got {self.NetDef_NBTInnerLayers})')
      _moe_refuse(float(self.NetDef_FFNMultiplier or 0) <= 0, 'needs an FFN (FFNMultiplier > 0)')
      _moe_refuse(int(self.NetDef_SoftMoE_NumExperts or 0) > 0, 'does not combine with SoftMoEConfig')
      _moe_refuse(int(config_net_def.get('FFNUseGlobalEveryNLayers', 0) or 0) > 0, 'does not combine with FFNUseGlobalEveryNLayers')
      _moe_refuse(not self.NetDef_FFNMoEAuxWeight >= 0, f'FFNMoEAuxWeight must be >= 0, got {self.NetDef_FFNMoEAuxWeight}')
      _moe_hidden = int(round(float(self.NetDef_FFNMultiplier) * int(self.NetDef_ModelDim) / _k))
      _moe_refuse(_moe_hidden < 1, f'expert hidden width round(FFNMultiplier * ModelDim / TopK) = {_moe_hidden} < 1')
      try:
        self.NetDef_FFNMoELayers = resolve_moe_layers(config_net_def.get('FFNMoELayers', 'alternate'), int(self.NetDef_NumLayers))
      except ValueError as e:
        raise ValueError(f'FFNMoE: {e}') from None

    # Side registers (side_registers.py, 2026-11-28; all off by default): R global register vectors OUTSIDE the 64 x 64
    # square attention. After each selected layer: registers read the squares (R x 64 cross-attention + register FFN),
    # squares read the registers (64 x R cross-attention, zero-init output projection: identity at init).
    #   SideRegisters        R (0 = off; then no other SideRegister* key may be set)
    #   SideRegisterLayers   'all' (default) or a list of layer indices
    #   SideRegisterDim      register width (0 = ModelDim); divisible by 4 (the cross-attention heads)
    #   SideRegisterToValue  (default true) the final registers, normed and flattened, into the value family's hidden
    #                        pre-activation through zero-init projections (value, value2, the HL-Gauss head)
    # Flat trunks only: LoopCount 1, NBTInnerLayers 0, BT6Hybrid only with BT6NativeLayers.
    _sr_keys = ('SideRegisters', 'SideRegisterLayers', 'SideRegisterDim', 'SideRegisterToValue')
    self.NetDef_SideRegisters = int(config_net_def.get('SideRegisters', 0) or 0)
    self.NetDef_SideRegisterLayers = []
    self.NetDef_SideRegisterDim = 0
    self.NetDef_SideRegisterToValue = False
    def _sr_refuse(cond, what):
      if cond:
        raise ValueError(f'SideRegisters: {what}')
    if self.NetDef_SideRegisters == 0:
      _stray_sr = [k for k in _sr_keys[1:] if k in config_net_def]
      _sr_refuse(bool(_stray_sr), f'{", ".join(_stray_sr)} set but SideRegisters is 0 (silent no-op refused)')
    else:
      _nl_sr = int(self.NetDef_NumLayers)
      _sr_refuse(not 1 <= self.NetDef_SideRegisters <= 64, f'SideRegisters must be in [0, 64], got {self.NetDef_SideRegisters}')
      _srl = config_net_def.get('SideRegisterLayers', 'all')
      if isinstance(_srl, str):
        _sr_refuse(_srl != 'all', f"SideRegisterLayers must be 'all' or a list of layer indices, got {_srl!r}")
        self.NetDef_SideRegisterLayers = list(range(_nl_sr))
      else:
        _sr_refuse(not isinstance(_srl, (list, tuple)) or not _srl, f"SideRegisterLayers must be 'all' or a non-empty list, got {_srl!r}")
        _sr_refuse(any(isinstance(t, bool) or not isinstance(t, int) for t in _srl), f'SideRegisterLayers: integer indices, got {_srl!r}')
        _sr_refuse(len(set(_srl)) != len(_srl) or any(not 0 <= t < _nl_sr for t in _srl),
                   f'SideRegisterLayers {_srl}: distinct layer indices in 0..NumLayers-1 ({_nl_sr - 1})')
        self.NetDef_SideRegisterLayers = sorted(int(t) for t in _srl)
      _srd = config_net_def.get('SideRegisterDim', 0)
      _sr_refuse(isinstance(_srd, bool) or not isinstance(_srd, int) or _srd < 0, f'SideRegisterDim must be an int >= 0, got {_srd!r}')
      self.NetDef_SideRegisterDim = int(_srd) or int(self.NetDef_ModelDim)
      _sr_refuse(self.NetDef_SideRegisterDim % 4 != 0, f'SideRegisterDim {self.NetDef_SideRegisterDim} must be divisible by 4 (heads)')
      _srv = config_net_def.get('SideRegisterToValue', True)
      _sr_refuse(not isinstance(_srv, bool), f'SideRegisterToValue must be true or false, got {_srv!r}')
      self.NetDef_SideRegisterToValue = bool(_srv)
      _bt6_sr = bool(config_net_def.get('BT6Hybrid', False))
      for _cond, _what in (
          (int(self.NetDef_LoopCount) != 1, f'needs LoopCount 1 (got {self.NetDef_LoopCount})'),
          (int(self.NetDef_NBTInnerLayers) > 0, f'needs a flat trunk (NBTInnerLayers 0, got {self.NetDef_NBTInnerLayers})'),
          (_bt6_sr and not bool(config_net_def.get('BT6NativeLayers', False)), 'BT6Hybrid needs BT6NativeLayers (flat BT6 trunk)'),
          (int(self.NetDef_PieceTokens) > 0, 'does not combine with PieceTokens'),
          (int(self.NetDef_RegisterTokens) > 0, 'does not combine with RegisterTokens (in-sequence registers)'),
          (bool(config_net_def.get('FryInput', False)), 'does not combine with FryInput (70 tokens)'),
          (bool(config_net_def.get('DenseFormer', False)), 'does not combine with DenseFormer'),
          (int(self.NetDef_NBTHyperConn) > 0, 'does not combine with NBTHyperConn'),
          (bool(config_net_def.get('TrainOn4BoardSequences', False)), 'does not combine with TrainOn4BoardSequences'),
          (self.NetDef_SideRegisterToValue and bool(self.NetDef_ValueHeadFry),
           'SideRegisterToValue is not wired into ValueHeadFry (set SideRegisterToValue false)')):
        _sr_refuse(_cond, _what)

    # One-move lookahead in the graph (lookahead.py, 2026-11-28; all off by default): the move-token decoder's top-K
    # moves, their afterstates built from the final square states, a light shared-weight trunk over the K afterstates,
    # zero-init feedback into the policy (per candidate logit) and the value family's hidden pre-activation.
    #   Lookahead          true / false (false: no other Lookahead* key may be set)
    #   LookaheadK         candidates (default 4), 1..min(32, MoveTokenMax)
    #   LookaheadLayers    light trunk depth (default 4), 1..12
    #   LookaheadDim       light trunk width D' (0 = ModelDim); a multiple of the trunk's head width ModelDim / NumHeads
    #   LookaheadToValue   (default true) the child summary into the value family through zero-init projections
    # Needs the move-token decoder; flat trunks only (NBTInnerLayers 0, BT6Hybrid only with BT6NativeLayers), LoopCount 1.
    _la_keys = ('Lookahead', 'LookaheadK', 'LookaheadLayers', 'LookaheadDim', 'LookaheadToValue')
    def _la_refuse(cond, what):
      if cond:
        raise ValueError(f'Lookahead: {what}')
    _la_on = config_net_def.get('Lookahead', False)
    _la_refuse(not isinstance(_la_on, bool), f'Lookahead must be true or false, got {_la_on!r}')
    self.NetDef_Lookahead = bool(_la_on)
    self.NetDef_LookaheadK = 0
    self.NetDef_LookaheadLayers = 0
    self.NetDef_LookaheadDim = 0
    self.NetDef_LookaheadToValue = False
    if not self.NetDef_Lookahead:
      _stray_la = [k for k in _la_keys[1:] if k in config_net_def]
      _la_refuse(bool(_stray_la), f'{", ".join(_stray_la)} set but Lookahead is false (silent no-op refused)')
    else:
      def _la_int(key, default):
        v = config_net_def.get(key, default)
        _la_refuse(isinstance(v, bool) or not isinstance(v, int), f'{key} must be an integer, got {v!r}')
        return int(v)
      _K = _la_int('LookaheadK', 4)
      _L = _la_int('LookaheadLayers', 4)
      _Dl = _la_int('LookaheadDim', 0)
      _la_refuse(not 1 <= _K <= 32, f'LookaheadK must be in [1, 32], got {_K}')
      _la_refuse(not 1 <= _L <= 12, f'LookaheadLayers must be in [1, 12], got {_L}')
      _la_refuse(_Dl < 0, f'LookaheadDim must be >= 0, got {_Dl}')
      _Dl = _Dl or int(self.NetDef_ModelDim)
      _hw = int(self.NetDef_ModelDim) // int(self.NetDef_NumHeads)
      _la_refuse(_Dl % _hw != 0, f'LookaheadDim {_Dl} must be a multiple of the head width ModelDim / NumHeads = {_hw}')
      _ltv = config_net_def.get('LookaheadToValue', True)
      _la_refuse(not isinstance(_ltv, bool), f'LookaheadToValue must be true or false, got {_ltv!r}')
      self.NetDef_LookaheadK, self.NetDef_LookaheadLayers, self.NetDef_LookaheadDim = _K, _L, _Dl
      self.NetDef_LookaheadToValue = bool(_ltv)
      for _cond, _what in (
          (not self.NetDef_UseMoveTokens, 'needs the move-token decoder (UseMoveTokens true): the candidates are its top-K moves'),
          (self.NetDef_UseMoveTokens and _K > int(self.NetDef_MoveTokenMax), f'LookaheadK {_K} > MoveTokenMax {self.NetDef_MoveTokenMax}'),
          (int(self.NetDef_LoopCount) != 1, f'needs LoopCount 1 (got {self.NetDef_LoopCount})'),
          (int(self.NetDef_NBTInnerLayers) > 0, f'needs a flat trunk (NBTInnerLayers 0, got {self.NetDef_NBTInnerLayers})'),
          (bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)),
           'BT6Hybrid needs BT6NativeLayers (flat BT6 trunk)'),
          (self.NetDef_PolicyHeadFry, 'does not combine with PolicyHeadFry (the decoder must own the policy)'),
          (_lora, 'does not combine with LoRA (LoRARankDivisor)'),
          (bool(config_net_def.get('TrainOn4BoardSequences', False)), 'does not combine with TrainOn4BoardSequences'),
          (bool(config_net_def.get('FryInput', False)), 'does not combine with FryInput (70 tokens)'),
          (self.NetDef_LookaheadToValue and self.NetDef_ValueHeadFry,
           'LookaheadToValue is not wired into ValueHeadFry (set LookaheadToValue false)')):
        _la_refuse(_cond, _what)

    # Reply stream (reply_stream.py, 2026-11-28; all off by default): our K moves played exactly in the graph, the
    # opponent's legal replies generated exactly, R reply tokens per move refined over the trunk squares, a soft minimum
    # over the replies per move fed back into the policy logits and the value family (zero-init couplings).
    #   ReplyStream         true / false (false: no other Reply* key may be set)
    #   ReplyK              our moves expanded (default 6), 1..16; ceil(K/2) by policy, the rest forcing moves
    #   ReplyR              replies per move (default 8), 1..32; floor(R/2) forcing replies, the rest by the scorer
    #   ReplyLayers         reply blocks (default 3), 1..8
    #   ReplyDim            reply token width (default 128), a multiple of 32 (head width 32)
    #   ReplySoftMinTemp    initial soft-min temperature (default 0.1, learned), in (0.01, 10]
    #   ReplyToValue        (default true) the resolved values into the value family through zero-init projections
    #   ReplyMateCheck      (default true) per reply: an exact mate-in-one test of our checking moves afterwards
    #   ReplyAuxWeight      (default 0) v of the teacher's top move -> the root value target's W - L
    #   ReplyScorerWeight   (default 0.1) the learned reply scorer's distillation loss; 0 = no learned scorer (the
    #                       non-forcing reply slots are then taken in move-generation order)
    # Needs the move-token decoder as the policy owner; flat trunks only, LoopCount 1; not with Lookahead.
    _rs_keys = ('ReplyStream', 'ReplyK', 'ReplyR', 'ReplyLayers', 'ReplyDim', 'ReplySoftMinTemp', 'ReplyToValue',
                'ReplyMateCheck', 'ReplyAuxWeight', 'ReplyScorerWeight')
    def _rs_refuse(cond, what):
      if cond:
        raise ValueError(f'ReplyStream: {what}')
    _rs_on = config_net_def.get('ReplyStream', False)
    _rs_refuse(not isinstance(_rs_on, bool), f'ReplyStream must be true or false, got {_rs_on!r}')
    self.NetDef_ReplyStream = bool(_rs_on)
    # Optimistic readout of the move-token decoder (review 2026-12-26): the lookahead and the reply stream add their
    # own policy term AFTER the decoder and pick their candidates from its logits, so the readout would be trained
    # without a term it is served with, and a serve blend would move the value outputs. The BT6 exporters
    # (bt6_terms_export.py, the decoder step of bt6_trt_plugin_export.py) read pol.weight / mt_pol_bias directly and
    # do not know the blend yet.
    if self.Opt_LossMoveTokenOptimisticPolicyMultiplier > 0 and (self.NetDef_Lookahead or self.NetDef_ReplyStream):
      raise ValueError('LossMoveTokenOptimisticPolicyMultiplier does not combine with Lookahead / ReplyStream')
    if self.Opt_MoveTokenOptimisticServeBlend > 0 and config_net_def.get('BT6Hybrid', False):
      raise ValueError('MoveTokenOptimisticServeBlend > 0 on a BT6 net: the BT6 exporters do not apply the blend yet '
                       '(train with the readout at blend 0; the blended export is not built)')
    self.NetDef_ReplyK = self.NetDef_ReplyR = self.NetDef_ReplyLayers = self.NetDef_ReplyDim = 0
    self.NetDef_ReplySoftMinTemp = 0.0
    self.NetDef_ReplyToValue = self.NetDef_ReplyMateCheck = False
    self.NetDef_ReplyAuxWeight = self.NetDef_ReplyScorerWeight = 0.0
    if not self.NetDef_ReplyStream:
      _stray_rs = [k for k in _rs_keys[1:] if k in config_net_def]
      _rs_refuse(bool(_stray_rs), f'{", ".join(_stray_rs)} set but ReplyStream is false (silent no-op refused)')
    else:
      def _rs_int(key, default, lo, hi):
        v = config_net_def.get(key, default)
        _rs_refuse(isinstance(v, bool) or not isinstance(v, int), f'{key} must be an integer, got {v!r}')
        _rs_refuse(not lo <= v <= hi, f'{key} must be in [{lo}, {hi}], got {v}')
        return int(v)
      def _rs_float(key, default):
        v = config_net_def.get(key, default)
        _rs_refuse(isinstance(v, bool) or not isinstance(v, (int, float)), f'{key} must be a number, got {v!r}')
        return float(v)
      def _rs_bool(key, default):
        v = config_net_def.get(key, default)
        _rs_refuse(not isinstance(v, bool), f'{key} must be true or false, got {v!r}')
        return bool(v)
      self.NetDef_ReplyK = _rs_int('ReplyK', 6, 1, 16)
      self.NetDef_ReplyR = _rs_int('ReplyR', 8, 1, 32)
      self.NetDef_ReplyLayers = _rs_int('ReplyLayers', 3, 1, 8)
      self.NetDef_ReplyDim = _rs_int('ReplyDim', 128, 32, 1024)
      _rs_refuse(self.NetDef_ReplyDim % 32 != 0, f'ReplyDim must be a multiple of 32 (the head width), got {self.NetDef_ReplyDim}')
      self.NetDef_ReplySoftMinTemp = _rs_float('ReplySoftMinTemp', 0.1)
      _rs_refuse(not 0.01 < self.NetDef_ReplySoftMinTemp <= 10.0,
                 f'ReplySoftMinTemp must be in (0.01, 10], got {self.NetDef_ReplySoftMinTemp}')
      self.NetDef_ReplyToValue = _rs_bool('ReplyToValue', True)
      self.NetDef_ReplyMateCheck = _rs_bool('ReplyMateCheck', True)
      self.NetDef_ReplyAuxWeight = _rs_float('ReplyAuxWeight', 0.0)
      self.NetDef_ReplyScorerWeight = _rs_float('ReplyScorerWeight', 0.1)
      _rs_refuse(self.NetDef_ReplyAuxWeight < 0, f'ReplyAuxWeight must be >= 0, got {self.NetDef_ReplyAuxWeight}')
      _rs_refuse(self.NetDef_ReplyScorerWeight < 0, f'ReplyScorerWeight must be >= 0, got {self.NetDef_ReplyScorerWeight}')
      for _cond, _what in (
          (not self.NetDef_UseMoveTokens, 'needs the move-token decoder (UseMoveTokens true): our moves are its top moves'),
          (self.NetDef_Lookahead, 'does not combine with Lookahead (two readers of the decoder tokens; pick one)'),
          (int(self.NetDef_LoopCount) != 1, f'needs LoopCount 1 (got {self.NetDef_LoopCount})'),
          (int(self.NetDef_NBTInnerLayers) > 0, f'needs a flat trunk (NBTInnerLayers 0, got {self.NetDef_NBTInnerLayers})'),
          (bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)),
           'BT6Hybrid needs BT6NativeLayers (flat BT6 trunk)'),
          (self.NetDef_PolicyHeadFry, 'does not combine with PolicyHeadFry (the decoder must own the policy)'),
          (_lora, 'does not combine with LoRA (LoRARankDivisor)'),
          (bool(config_net_def.get('TrainOn4BoardSequences', False)), 'does not combine with TrainOn4BoardSequences'),
          (bool(config_net_def.get('FryInput', False)), 'does not combine with FryInput (70 tokens)'),
          (self.NetDef_ReplyToValue and self.NetDef_ValueHeadFry,
           'ReplyToValue is not wired into ValueHeadFry (set ReplyToValue false)')):
        _rs_refuse(_cond, _what)

    # Move stream in the trunk (move_stream.py, 2026-11-28; all off by default): one token per candidate move (the
    # decoder's candidate set) born before trunk layer MoveStreamStart and refined after every later trunk layer in
    # parallel with the squares (cross-attention to the squares, self-attention among moves, FFN, zero-init write-back
    # into the squares); the decoder's token input gets a zero-init handover of the final stream state.
    #   MoveStream            true / false (false: no other MoveStream* key may be set)
    #   MoveStreamStart       first trunk layer the stream runs after (born from the state entering it); default
    #                         NumLayers // 3; 0..NumLayers-1
    #   MoveStreamDim         stream width (0 = MoveTokenDim); divisible by MoveStreamHeads
    #   MoveStreamHeads       attention heads (0 / absent = MoveTokenHeads)
    #   MoveStreamRelations   (default true) the six after-move masks (move_relations.py) as per-head terms on the
    #                         move -> square and square -> move scores + a zero-init count table into the token input
    #   MoveStreamWriteBack   (default true) the per-layer squares <- moves cross-attention (zero-init output)
    # Needs the move-token decoder as the policy owner; flat trunks only (NBTInnerLayers 0, BT6Hybrid only with
    # BT6NativeLayers), LoopCount 1.
    _ms_keys = ('MoveStream', 'MoveStreamStart', 'MoveStreamDim', 'MoveStreamHeads', 'MoveStreamRelations',
                'MoveStreamWriteBack')
    def _ms_refuse(cond, what):
      if cond:
        raise ValueError(f'MoveStream: {what}')
    _ms_on = config_net_def.get('MoveStream', False)
    _ms_refuse(not isinstance(_ms_on, bool), f'MoveStream must be true or false, got {_ms_on!r}')
    self.NetDef_MoveStream = bool(_ms_on)
    self.NetDef_MoveStreamStart = 0
    self.NetDef_MoveStreamDim = 0
    self.NetDef_MoveStreamHeads = 0
    self.NetDef_MoveStreamRelations = False
    self.NetDef_MoveStreamWriteBack = False
    if not self.NetDef_MoveStream:
      _stray_ms = [k for k in _ms_keys[1:] if k in config_net_def]
      _ms_refuse(bool(_stray_ms), f'{", ".join(_stray_ms)} set but MoveStream is false (silent no-op refused)')
    else:
      def _ms_int(key, default):
        v = config_net_def.get(key, default)
        _ms_refuse(isinstance(v, bool) or not isinstance(v, int), f'{key} must be an integer, got {v!r}')
        return int(v)
      def _ms_bool(key, default):
        v = config_net_def.get(key, default)
        _ms_refuse(not isinstance(v, bool), f'{key} must be true or false, got {v!r}')
        return bool(v)
      _nl_ms = int(self.NetDef_NumLayers)
      _mss = _ms_int('MoveStreamStart', _nl_ms // 3)
      _ms_refuse(not 0 <= _mss < _nl_ms, f'MoveStreamStart must be in [0, NumLayers - 1] = [0, {_nl_ms - 1}], got {_mss}')
      _msd = _ms_int('MoveStreamDim', 0)
      _ms_refuse(_msd < 0, f'MoveStreamDim must be >= 0, got {_msd}')
      _msd = _msd or int(self.NetDef_MoveTokenDim)
      _msh = _ms_int('MoveStreamHeads', 0)
      _ms_refuse(_msh < 0, f'MoveStreamHeads must be >= 0, got {_msh}')
      _msh = _msh or int(self.NetDef_MoveTokenHeads)
      _ms_refuse(_msd % _msh != 0, f'MoveStreamDim {_msd} must be divisible by MoveStreamHeads {_msh}')
      self.NetDef_MoveStreamStart, self.NetDef_MoveStreamDim, self.NetDef_MoveStreamHeads = _mss, _msd, _msh
      self.NetDef_MoveStreamRelations = _ms_bool('MoveStreamRelations', True)
      self.NetDef_MoveStreamWriteBack = _ms_bool('MoveStreamWriteBack', True)
      for _cond, _what in (
          (not self.NetDef_UseMoveTokens, 'needs the move-token decoder (UseMoveTokens true): the stream hands over to its tokens'),
          (int(self.NetDef_LoopCount) != 1, f'needs LoopCount 1 (got {self.NetDef_LoopCount})'),
          (int(self.NetDef_NBTInnerLayers) > 0, f'needs a flat trunk (NBTInnerLayers 0, got {self.NetDef_NBTInnerLayers})'),
          (bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)),
           'BT6Hybrid needs BT6NativeLayers (flat BT6 trunk)'),
          (int(self.NetDef_PieceTokens) > 0, 'does not combine with PieceTokens (the stream reads 64 squares)'),
          (int(self.NetDef_RegisterTokens) > 0, 'does not combine with RegisterTokens (in-sequence registers)'),
          (int(self.NetDef_NBTHyperConn) > 0, 'does not combine with NBTHyperConn'),
          (bool(config_net_def.get('DenseFormer', False)), 'does not combine with DenseFormer'),
          (self.NetDef_PolicyHeadFry, 'does not combine with PolicyHeadFry (the decoder must own the policy)'),
          (_lora, 'does not combine with LoRA (LoRARankDivisor)'),
          (bool(config_net_def.get('TrainOn4BoardSequences', False)), 'does not combine with TrainOn4BoardSequences'),
          (bool(config_net_def.get('FryInput', False)), 'does not combine with FryInput (70 tokens)')):
        _ms_refuse(_cond, _what)

    # Head depth mix (head_depth_mix.py, 2026-12-04; off by default, nets without the keys are unchanged): the heads
    # read the square states after the last K trunk layers instead of only the trunk output. One reader (own mix
    # parameters) for the move-token decoder's square input and one for the shared head front end (value, value2,
    # HL-Gauss, uncertainty, moves-left, q-deviation heads); without the decoder the policy head sits behind the front
    # end and there is one reader. Step 0 equals the net without the option exactly (zero-init residual forms).
    #   HeadDepthMix        'none' (default) | 'static' (learned coefficients over depth, per reader) |
    #                       'attn' (per square: the last-layer state attends over its own K depth states)
    #   HeadDepthMixLayers  K, the number of trunk layers read (default 4; 2..NumLayers); only with HeadDepthMix on
    def _hdm_refuse(cond, what):
      if cond:
        raise ValueError(f'HeadDepthMix: {what}')
    _hdm = config_net_def.get('HeadDepthMix', 'none')
    _hdm = 'none' if _hdm is None else _hdm
    _hdm_refuse(_hdm not in ('none', 'static', 'attn'), f"must be 'none', 'static' or 'attn', got {_hdm!r}")
    self.NetDef_HeadDepthMix = _hdm
    self.NetDef_HeadDepthMixLayers = 0
    if _hdm == 'none':
      _hdm_refuse('HeadDepthMixLayers' in config_net_def, 'HeadDepthMixLayers set but HeadDepthMix is off (silent no-op refused)')
    else:
      _hdm_k = config_net_def.get('HeadDepthMixLayers', 4)
      _hdm_refuse(isinstance(_hdm_k, bool) or not isinstance(_hdm_k, int), f'HeadDepthMixLayers must be an integer, got {_hdm_k!r}')
      _hdm_refuse(not 2 <= _hdm_k <= int(self.NetDef_NumLayers),
                  f'HeadDepthMixLayers must be in [2, NumLayers] = [2, {int(self.NetDef_NumLayers)}], got {_hdm_k} '
                  f'(the states after the last K trunk layers; 1 would be the plain net)')
      self.NetDef_HeadDepthMixLayers = int(_hdm_k)
      for _cond, _what in (
          (int(self.NetDef_PieceTokens) > 0, 'does not combine with PieceTokens (64 square states per depth)'),
          (bool(config_net_def.get('FryInput', False)), 'does not combine with FryInput (70 tokens)'),
          (self.NetDef_PolicyHeadFry, 'does not combine with PolicyHeadFry (the policy must come from the decoder or the MLP head)'),
          (bool(config_net_def.get('BT6Hybrid', False)) and not self.NetDef_UseMoveTokens,
           'BT6Hybrid needs the move-token decoder as policy owner (the BT6 attention policy head reads the trunk-end squares itself)'),
          (bool(config_net_def.get('UseDualPlane', False)), 'does not combine with UseDualPlane'),
          (bool(self.NetDef_PolicyDepthAttention), 'does not combine with PolicyDepthAttention (two depth readers on one tensor)'),
          (_lora, 'does not combine with LoRA (LoRARankDivisor)')):
        _hdm_refuse(_cond, _what)

    # Round-2 puzzle-ladder arms (2026-11-28; all off by default, nets without the keys are unchanged).
    #   MoveTokenKingState       (bool) every move token (own and opponent) += both kings' final square states through
    #                            two zero-init [ModelDim, MoveTokenDim] tables (move_tokens.py; step 0 == the control)
    #   MoveTokenKingOffsetBias  (bool) every token's slot logits += a zero-init [6 mover types, 15 x 15] table indexed
    #                            by the to-square's offset from the enemy king
    #   ParallelBlocks           (bool) PaLM parallel layer x + Attn(ln1 x) + FFN(ln1 x), one pre-norm per layer
    #                            (no ln2). ARCH key: a different function from step 0, not an identity at init
    #   ResidualOutScale         true = 1 / sqrt(2 NumLayers) (GPT-2 depth-scaled init), or a number in (0, 1]: the
    #                            init of every trunk layer's attention W_h and FFN linear2 WEIGHTS is multiplied by it
    #                            (after their ordinary init; biases untouched; no RNG drawn)
    #   LayerNormScaling         (bool) the pre-norm outputs of trunk layer l (0-based) are scaled by 1 / sqrt(l + 1)
    #                            ("The Curse of Depth", 2025). ARCH key (changes the function from step 0)
    # The trunk keys need a flat pre-norm trunk (NBTInnerLayers 0, LoopCount 1; BT6Hybrid only with BT6NativeLayers).
    def _r2_refuse(key, cond, what):
      if cond:
        raise ValueError(f'{key}: {what}')
    def _r2_bool(key):
      v = config_net_def.get(key, False)
      _r2_refuse(key, not isinstance(v, bool), f'must be true or false, got {v!r}')
      return v
    self.NetDef_MoveTokenKingState = _r2_bool('MoveTokenKingState')
    self.NetDef_MoveTokenKingOffsetBias = _r2_bool('MoveTokenKingOffsetBias')
    self.NetDef_ParallelBlocks = _r2_bool('ParallelBlocks')
    self.NetDef_LayerNormScaling = _r2_bool('LayerNormScaling')
    _ros = config_net_def.get('ResidualOutScale', False)
    if isinstance(_ros, bool):
      self.NetDef_ResidualOutScale = (1.0 / math.sqrt(2.0 * int(self.NetDef_NumLayers))) if _ros else 0.0
    else:
      _r2_refuse('ResidualOutScale', not isinstance(_ros, (int, float)) or not 0.0 < float(_ros) <= 1.0,
                 f'true / false or a multiplier in (0, 1], got {_ros!r}')
      self.NetDef_ResidualOutScale = float(_ros)
    for _k in ('MoveTokenKingState', 'MoveTokenKingOffsetBias'):
      if getattr(self, 'NetDef_' + _k):
        _r2_refuse(_k, not self.NetDef_UseMoveTokens, 'needs the move-token decoder (UseMoveTokens true) (silent no-op refused)')
        _r2_refuse(_k, bool(config_net_def.get('TrainOn4BoardSequences', False)), 'does not combine with TrainOn4BoardSequences')
    _r2_trunk = [k for k in ('ParallelBlocks', 'LayerNormScaling') if getattr(self, 'NetDef_' + k)]
    if self.NetDef_ResidualOutScale > 0:
      _r2_trunk.append('ResidualOutScale')
    for _k in _r2_trunk:
      for _cond, _what in (
          (int(self.NetDef_NBTInnerLayers) > 0, f'needs a flat trunk (NBTInnerLayers 0, got {self.NetDef_NBTInnerLayers})'),
          (int(self.NetDef_LoopCount) != 1, f'needs LoopCount 1 (got {self.NetDef_LoopCount})'),
          (bool(config_net_def.get('BT6Hybrid', False)) and not bool(config_net_def.get('BT6NativeLayers', False)),
           'BT6Hybrid needs BT6NativeLayers (flat BT6 trunk)'),
          (not bool(self.NetDef_PreNorm) and _k != 'ResidualOutScale', 'needs PreNorm true'),
          (bool(self.NetDef_DeepNorm), 'does not combine with DeepNorm (its own residual / init scaling)'),
          (_lora, 'does not combine with LoRA (LoRARankDivisor)'),
          (_k != 'LayerNormScaling' and self.NetDef_FFNMoEExperts > 0, 'does not combine with FFNMoEExperts'),
          (_k == 'ParallelBlocks' and float(self.NetDef_FFNMultiplier) <= 0, 'needs an FFN (FFNMultiplier > 0)'),
          (_k == 'ParallelBlocks' and str(self.NetDef_SoftMoE_MoEMode) != 'None', 'does not combine with SoftMoE'),
          (_k == 'ParallelBlocks' and bool(self.NetDef_TSB_Enabled), 'does not combine with TSBConfig'),
          (_k == 'ParallelBlocks' and int(self.NetDef_FFNUseGlobalEveryNLayers or 0) > 0,
           'does not combine with FFNUseGlobalEveryNLayers'),
          (bool(config_net_def.get('TrainOn4BoardSequences', False)), 'does not combine with TrainOn4BoardSequences')):
        _r2_refuse(_k, _cond, _what)
    # AttentionNorm softpick (2026-11-28 audit): the BT6NativeLayers term layers now apply it (bt6_net.attention_core);
    # BT6's own inner layers (BT6Hybrid without BT6NativeLayers) and the Triton kernel do not -> refused, not ignored.
    if self.NetDef_AttentionNorm == 'softpick' and bool(config_net_def.get('BT6Hybrid', False)):
      _r2_refuse('AttentionNorm softpick', not bool(config_net_def.get('BT6NativeLayers', False)),
                 'BT6Hybrid without BT6NativeLayers: BT6Layer attention is softmax only')
      _r2_refuse('AttentionNorm softpick', bool(config_net_def.get('BT6FusedAttention', False)),
                 'BT6FusedAttention: the Triton kernel is softmax only')


  def pretty_print(self):
    print("")
    print("CONFIGURATION OF TRAINING RUN:", self.id)
    attributes = vars(self)
    sorted_attributes = sorted(attributes.items(), key=lambda x: x[0])

    # Pretty print the sorted attributes
    for attr_name, attr_value in sorted_attributes:
      print(f"{attr_name}: {attr_value}")


def Test():
  dir = '.'
  config = Configuration(dir, 'test')

  config.pretty_print()
