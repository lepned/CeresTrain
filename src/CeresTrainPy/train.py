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
import time
import re
import sys
import socket
import datetime
import math
import contextlib
import gc
import json as _bootstrap_json

# ---- Config -> env bootstrap (BEFORE the heavy imports) -------------------
# The data-format and survival-sidecar settings are consumed at IMPORT time by
# module-level reads (config.py, tpg_dataset.py, losses.py), so plain
# Configuration fields would arrive too late. The bridge lives in
# config_bootstrap so the standalone checkpoint tools (recover_export.py,
# reconvert_onnx.py) apply the IDENTICAL mapping — they rebuild nets from
# checkpoints these same settings shape, and a tool that disagrees with the
# training run re-exports a differently-shaped net (the 2026-08-07 incident).
from config_bootstrap import bootstrap_env_from_config
if len(sys.argv) > 2:
  bootstrap_env_from_config(sys.argv[2], sys.argv[1])
# ---------------------------------------------------------------------------

import numpy as np
from typing import Dict, Any

import torch
import torch.nn.functional as F
from torchinfo import summary
from torch import nn, optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from rms_norm import RMSNorm
from derf_norm import DerfNorm
from dyt_norm import DyTNorm
from losses import LossCalculator
from tpg_dataset import TPGDataset, TPGMixedDataset, TPG_TARGET_SIDECAR_MODE
from config import Configuration, split_roots
import lora
from config import NUM_TOKENS_INPUT, NUM_TOKENS_NET, NUM_INPUT_BYTES_PER_SQUARE, TOTAL_INPUT_FEATURES_PER_SQUARE
from utils import calc_flops

from ceres_net import CeresNet
from soft_moe_batched_dual import SoftMoEBatchedDual
from multi_expert import MultiExpertLayer
from save_model import save_model, save_checkpoint
import save_model as _sm
import serving_export

from AdEMAMix import AdEMAMix
from soap import SOAP
from muon import Muon


def _grad_norm(model, norm_type: float = 2.0) -> Dict[str, float]:
    """Per-parameter and total gradient norms. Plain-PyTorch replacement for
    lightning.pytorch.utilities.grad_norm. Returns a dict shaped like
    {'grad_<n>_norm/<param-name>': float, 'grad_<n>_norm_total': float}.
    Match Lightning's float-formatted keys (e.g. 'grad_2.0_norm_total')."""
    nt = float(norm_type)
    norms: Dict[str, float] = {}
    total = 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        n = p.grad.detach().data.norm(nt).item()
        norms[f'grad_{nt}_norm/{name}'] = n
        total += n ** nt
    norms[f'grad_{nt}_norm_total'] = total ** (1.0 / nt) if total > 0 else 0.0
    return norms


def _move_batch_to_device(batch, device):
    """Recursively move any tensor leaves in a batch (dict / list / tuple) to
    device using non_blocking transfers (requires pin_memory=True). Replaces
    Lightning's setup_dataloaders auto-move."""
    if isinstance(batch, dict):
        return {k: _move_batch_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_move_batch_to_device(v, device) for v in batch)
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    return batch


# ---------------------------------------------------------------------------------
# DATA-STREAM RESUME bookkeeping (2026-09-09). Every batch carries the shard it came
# from and the record span inside it (tpg_dataset tags). Per corpus root we track, per
# (rank, worker), the shard currently being read and how far, and the set of shards a
# worker has moved on from (= fully consumed). At checkpoint time every rank gathers
# its view, rank 0 merges and writes <ckpt>.datastream.json; a resume reads that file
# and hands each corpus its consumed set + in-progress offsets (see tpg_dataset).
# ---------------------------------------------------------------------------------
_DS_PROGRESS = {}   # root -> {'current': {(rank, worker): (file, pos_end)}, 'done': set()}
# Corpus state from the checkpoint we resumed from, for roots this run segment does NOT read (2026-10-02): written
# back unchanged so a corpus parked during a data switch (e.g. T80 during a cv4 stretch) resumes where it stopped
# when it returns, instead of restarting at shard 0. Set by the resume code below; rank 0 merges it at write time.
_DS_CARRY = {}
_DS_TAG_KEYS = ('tpg_root', 'tpg_file', 'tpg_file_pos', 'tpg_file_pos_end', 'tpg_worker')

def _pop_stream_tags(batch):
    """Remove the data-stream tags from every board dict of a batch (dict or list/tuple of
    dicts) and return the first one as (root, file, pos, pos_end, worker), or None."""
    dicts = [batch] if isinstance(batch, dict) else [b for b in batch if isinstance(b, dict)]
    tag = None
    for d in dicts:
        if 'tpg_file' in d:
            t = tuple(d.get(k) for k in _DS_TAG_KEYS)
            if tag is None:
                tag = t
            for k in _DS_TAG_KEYS:
                d.pop(k, None)
    return tag

def _ds_track(tag, rank):
    root, fname, pos, pos_end, worker = tag
    st = _DS_PROGRESS.setdefault(root, {'current': {}, 'done': set()})
    key = (int(rank), int(worker))
    prev = st['current'].get(key)
    if prev is not None and prev[0] != fname:
        st['done'].add(prev[0])          # this worker moved on: previous shard fully consumed
    st['current'][key] = (fname, int(pos_end))

def _ds_local_state():
    out = {}
    for root, st in _DS_PROGRESS.items():
        out[root] = {'done': sorted(st['done']),
                     'in_progress': {f: int(pe) for (f, pe) in st['current'].values()}}
    return out

def _ds_write_state(ckpt_path, world_size, is_master):
    """ALL ranks must call this (collective). Rank 0 writes <ckpt_path>.datastream.json."""
    local = _ds_local_state()
    if world_size > 1:
        import torch.distributed as _d
        gathered = [None] * world_size
        _d.all_gather_object(gathered, local)
    else:
        gathered = [local]
    if not is_master:
        return
    merged = {}
    for part in gathered:
        for root, st in (part or {}).items():
            m = merged.setdefault(root, {'done': set(), 'in_progress': {}})
            m['done'].update(st['done'])
            for f, pe in st['in_progress'].items():
                m['in_progress'][f] = max(int(pe), m['in_progress'].get(f, 0))
    # Carry the RESUMED checkpoint's state forward (review 2026-10-02): shards consumed before the resume are excluded
    # by the loaders and never re-tagged, so without this a resume-of-a-resume would re-read them; a corpus this segment
    # does not read at all (parked during a data switch) keeps its whole state. An in-progress shard this segment has not
    # touched keeps its old offset; V6 epoch keys of a corpus read here are regenerated by the tags and not carried.
    def _v6_worker(f):        # '__v6__:W..x..N..:r{r}w{w}:e{e}' -> 'r{r}w{w}'
        return str(f).rsplit(':e', 1)[0].rsplit(':', 1)[-1]
    for root, st in _DS_CARRY.items():
        m = merged.setdefault(root, {'done': set(), 'in_progress': {}})
        m['done'].update(st.get('done', []))
        fresh_v6 = {_v6_worker(f) for f in m['in_progress'] if str(f).startswith('__v6__:')}
        for f, pe in st.get('in_progress', {}).items():
            if str(f).startswith('__v6__:') and _v6_worker(f) in fresh_v6:
                continue                 # this (rank, worker) tagged in this segment: its fresh key supersedes the old one
            if f not in m['in_progress']:
                m['in_progress'][f] = int(pe)
    for root, m in merged.items():
        for f in list(m['in_progress']):
            if f in m['done']:
                del m['in_progress'][f]      # finished on one rank's view already
        m['done'] = sorted(m['done'])
    from tpg_dataset import _RUN_SHUFFLE_SEED
    import json
    state = {'shuffle_seed': int(_RUN_SHUFFLE_SEED), 'world_size': int(world_size), 'corpora': merged}
    with open(ckpt_path + '.datastream.json', 'w', encoding='utf-8') as fh:
        json.dump(state, fh, indent=1)
    _n_done = sum(len(m['done']) for m in merged.values()); _n_ip = sum(len(m['in_progress']) for m in merged.values())
    print(f'INFO: DATASTREAM_STATE {ckpt_path}.datastream.json ({_n_done} consumed shard(s), {_n_ip} in progress across {len(merged)} corpus/corpora)', flush=True)

def _ds_load_state(ckpt_path):
    import json
    fn = (ckpt_path or '') + '.datastream.json'
    if not ckpt_path or not os.path.exists(fn):
        return None
    with open(fn, 'r', encoding='utf-8') as fh:
        return json.load(fh)

print(torch.__version__)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True) # efficient seems faster than flash for short sequences


TRAINING_ID = sys.argv[1]
OUTPUTS_DIR = sys.argv[2]

# make sure any required subdirectories exist
os.makedirs(os.path.join(OUTPUTS_DIR, "nets"), exist_ok=True)
os.makedirs(os.path.join(OUTPUTS_DIR, "logs"), exist_ok=True)
os.makedirs(os.path.join(OUTPUTS_DIR, "tblogs"), exist_ok=True)

config = Configuration('.', os.path.join(OUTPUTS_DIR, "configs", TRAINING_ID))
TPG_TRAIN_DIR = config.Data_TrainingFilesDirectory 


#TODO: would be better to use asserts but they are not captured by the remote process executor
if TPG_TRAIN_DIR is None:
  print('ERROR: TrainingFilesDirectory is null')
  exit(1)
else:
  # ONLY DirectFromV6 accepts MULTIPLE ';'-separated roots (v6_dataset.py);
  # a multi-part value under any other SourceType would pass per-part
  # validation here and then die deep in dataset init on the raw joined
  # string (review 2026-08-21 finding 8). Empty/separator-only values are
  # rejected too (they used to skip the loop and fail late).
  _dir_parts = split_roots(TPG_TRAIN_DIR)
  if not _dir_parts:
    print(f"ERROR: TrainingFilesDirectory ('{TPG_TRAIN_DIR}') names no directories.")
    exit(1)
  if len(_dir_parts) > 1 and str(getattr(config, 'Data_SourceType', '') or '') != 'DirectFromV6':
    print(f"ERROR: multiple ';'-separated TrainingFilesDirectory roots are only "
          f"supported with SourceType DirectFromV6 (got {config.Data_SourceType!r}).")
    exit(1)
  for _dir_part in _dir_parts:
    if not os.path.isdir(_dir_part):
      print('ERROR: TrainingFilesDirectory does not exist:', _dir_part)
      exit(1)
    if next(os.scandir(_dir_part), None) is None:
      print(f"ERROR: The directory TrainingFilesDirectory ('{_dir_part}') is empty.")
      exit(1)


def print_model_trainable_details(model):
  num_params = 0
  num_layers = 0
  print("Model details (trainable parameters only):\n")
  for name, param in model.named_parameters():
    if param.requires_grad:
      print(f"Layer: {name} | Size: {param.size()} | Total parameters: {param.numel()}")
      num_params+= param.numel()
      num_layers = num_layers + 1
  print()
  print("INFO: NUM_PARAMETERS", str(num_params))


NAME = socket.gethostname() + "_" + os.path.basename(TRAINING_ID)

accelerator = config.Exec_DeviceType.lower()
devices = config.Exec_DeviceIDs if not config.Exec_ExportOnly else config.Exec_DeviceIDs[0]

# ---------------------------------------------------------------------------
# Distributed (multi-GPU) setup — OPT-IN via torchrun. When NOT launched under
# torchrun, WORLD_SIZE is unset/1 and everything below runs EXACTLY as before:
# one process, rank 0, world_size 1 (the long-standing single-GPU path).
#
#   Real multi-GPU :  torchrun --nproc_per_node=4 train.py <ID> <OUT>
#   Single-GPU sim :  CERES_DDP_BACKEND=gloo torchrun --nproc_per_node=2 train.py <ID> <OUT>
#                     (NCCL wants one GPU per rank and hangs if ranks share a
#                      device, so the simulation uses the gloo CPU backend and
#                      maps every rank onto cuda:0. Validates all DDP control
#                      flow — grad all-reduce, no_sync accumulation, rank-0 save
#                      gating, data sharding, global position counting — but
#                      gives no speedup and needs N model copies to fit in VRAM.)
#
# Optimizer note: the Muon variant in muon.py updates each param from its local
# .grad; DDP all-reduces (averages) grads across ranks BEFORE optimizer.step(),
# so Muon sees the global-mean gradient — no double reduction (its
# `import torch.distributed` is unused). AdEMAMixShampoo DOES call all_reduce
# itself — review separately before running Shampoo under DDP.
# ---------------------------------------------------------------------------
def _setup_distributed():
  ws = int(os.environ.get('WORLD_SIZE', '1') or 1)
  if ws <= 1 or config.Exec_ExportOnly:
    return False, 0, 0, 1
  rank = int(os.environ.get('RANK', '0') or 0)
  local_rank = int(os.environ.get('LOCAL_RANK', '0') or 0)
  backend = os.environ.get('CERES_DDP_BACKEND', 'nccl')
  # Collective timeout. The NCCL default is 10 min, which the DATA-STREAM RESUME can
  # legitimately exceed: each worker fast-forwards its in-progress shards by decompressing
  # them, and a single T91 shard can hold ~56-94M positions. On the 2026-09-12 2.0B resume
  # rank 0 was still inside its loader when ranks 2/3 hit the 600 s watchdog on a BROADCAST,
  # and the watchdog took the whole job down (SIGABRT) after one training step. The cost of
  # a longer timeout is only how late a genuine hang is reported; the cost of too short a
  # one is a dead 4-GPU run. Override with CERES_DDP_TIMEOUT_MIN.
  _ddp_timeout_min = float(os.environ.get('CERES_DDP_TIMEOUT_MIN', '60') or 60)
  dist.init_process_group(backend=backend, init_method='env://',
                          timeout=datetime.timedelta(minutes=_ddp_timeout_min))
  if int(os.environ.get('RANK', '0') or 0) == 0:
    print(f'[ddp] collective timeout {_ddp_timeout_min:g} min (CERES_DDP_TIMEOUT_MIN); '
          f'covers long data-stream fast-forwards on resume', flush=True)
  if torch.cuda.is_available():
    gpu = local_rank if local_rank < torch.cuda.device_count() else 0
    torch.cuda.set_device(gpu)
  return True, rank, local_rank, ws

IS_DISTRIBUTED, RANK, LOCAL_RANK, WORLD_SIZE = _setup_distributed()
IS_MASTER = (RANK == 0)
# GPU ordinal this rank trains on. Normally one GPU per rank (cuda:local_rank);
# in the single-GPU simulation (more ranks than GPUs) every rank shares cuda:0.
DDP_LOCAL_GPU = (LOCAL_RANK if (IS_DISTRIBUTED and torch.cuda.is_available()
                                and LOCAL_RANK < torch.cuda.device_count()) else 0)
if IS_DISTRIBUTED:
  print(f"[ddp] rank={RANK}/{WORLD_SIZE} local_rank={LOCAL_RANK} gpu=cuda:{DDP_LOCAL_GPU} "
        f"backend={os.environ.get('CERES_DDP_BACKEND','nccl')} master={IS_MASTER}", flush=True)


class _NoOpWriter:
  """Stand-in for SummaryWriter on non-master ranks: silently drops all logging
  so only rank 0 writes tensorboard + console output. Prevents 4× duplicate
  TRAIN lines that the C# CeresTrainProgressLoggingLine parser would choke on."""
  def add_scalar(self, *a, **k): pass
  def add_histogram(self, *a, **k): pass
  def add_text(self, *a, **k): pass
  def flush(self): pass
  def close(self): pass

BATCH_SIZE = config.Opt_BatchSizeBackwardPass

# PreNorm now supported (encoder_layer.py forward branches on pre_norm flag,
# ceres_net.py adds a trunk-end norm after the stack). Both flag values legal.
assert config.Exec_DataType == 'BFloat16' or config.Exec_DataType == 'BFloat16Pure', 'Only BFloat16 or BFloat16Pure training supported'
assert config.Opt_LoRARankDivisor == 0 or config.Opt_CheckpointResumeFromFileName is not None, 'LoRA requires Opt_CheckpointResumeFromFileName resume'

MAX_POSITIONS = config.Opt_NumTrainingPositions

if config.NetDef_TrainOn4BoardSequences:
  BOARDS_PER_BATCH = 4
  # Runde-3-vern (2026-08-29, data-agent funn 2+3): draw-filteret dropper
  # enkeltrader og speilingen speiler dem uavhengig — begge bryter 4-board-
  # kjedens 'index % 4'-antagelse og gir STILLE feil supervisjon (barn som
  # ikke hoerer til forelderen / speilvendt action-slot).
  assert float(os.environ.get('CERES_KEEP_DRAW_PROB', '1') or 1) >= 1.0,       '4-board-modus er inkompatibel med CERES_KEEP_DRAW_PROB < 1 (record-kjeden forskyves)'
  for _mev in ('CERES_FILE_MIRROR_AUG', 'CERES_FILE_MIRROR_AUG_PRIMARY', 'CERES_FILE_MIRROR_AUG_SECONDARY'):
    assert float(os.environ.get(_mev, '0') or 0) == 0.0,         f'4-board-modus er inkompatibel med {_mev} (per-record-speiling bryter kjedekoherensen)'
else:
  BOARDS_PER_BATCH = 1  

LR = config.Opt_LearningRateBase
WEIGHT_DECAY = config.Opt_WeightDecay

num_pos = 0

time_last_status_update = datetime.datetime.now()
time_last_save = datetime.datetime.now()
time_start = datetime.datetime.now()
time_last_save_permanent = datetime.datetime.now()
time_last_save_transient = datetime.datetime.now()

def get_most_extreme_weight_value(model):
  extreme_value = 0.0
  for param in model.parameters():
    if param.requires_grad:
      param_max = abs(param.max().item())
      param_min = abs(param.min().item())
      if param_max > extreme_value:
        extreme_value = param_max
      if param_min > extreme_value:
        extreme_value = param_min
  return extreme_value

# Snapshot of the parameters for calc_weight_update_ratio, in CPU memory (2026-11-04: on the GPU
# this full parameter copy held ~1 GB on rank 0 for the whole run; each tensor is moved back per use).
# The model-sized GPU<->CPU round trip stalls every rank (~1 % throughput at every 100K positions), so
# (2026-11-05) the snapshot is taken only every WEIGHT_RATIO_EVERY_N_POSITIONS, compared at the next
# regular log (so the ratio still spans one log interval) and then dropped.
WEIGHT_RATIO_EVERY_N_POSITIONS = 1_000_000
previous_params = {}
last_weight_ratio_snapshot_pos = 0

def snapshot_params_for_weight_ratio(model):
  with torch.no_grad():
    for name, param in model.named_parameters():
      if param.requires_grad:
        previous_params[name] = param.detach().to('cpu', copy=True)

def calc_weight_update_ratio(model, logger):
  total_update_norm = 0
  total_weight_norm = 0

  with torch.no_grad():
    for name, param in model.named_parameters():
      if param.requires_grad and name in previous_params:
        delta = param - previous_params[name].to(param.device)
        update_norm = torch.norm(delta).item()
        weight_norm = torch.norm(param).item()

        total_update_norm += update_norm
        total_weight_norm += weight_norm
  previous_params.clear()

  if total_weight_norm > 0:
    return total_update_norm / total_weight_norm
  else:
    return 0


last_logged_pos_num = 0

def on_before_optimizer_step(writer, model, optimizer, pos_num):
    global last_logged_pos_num, last_weight_ratio_snapshot_pos

    # Only rank 0 logs grad/weight diagnostics. (The weight-ratio snapshot is a full extra copy
    # of the params in CPU memory — no reason to pay that on 3 ranks.)
    if not IS_MASTER:
      return

    step = pos_num // BATCH_SIZE

    # Log only periodically.
    LOG_EVERY_N_POSITIONS = 100000
    positions_since_logged = pos_num - last_logged_pos_num
    if positions_since_logged < LOG_EVERY_N_POSITIONS:
      return
    else:
      last_logged_pos_num = pos_num

    # log ratio of average absolute weight update to average absolute weight (over one log interval,
    # sampled every WEIGHT_RATIO_EVERY_N_POSITIONS; the snapshot is an extra parameter copy in CPU memory)
    if previous_params:
      weight_ratio = calc_weight_update_ratio(model, writer)
      writer.add_scalar("update_weight_ratio", weight_ratio, pos_num)
    elif pos_num - last_weight_ratio_snapshot_pos >= WEIGHT_RATIO_EVERY_N_POSITIONS:
      last_weight_ratio_snapshot_pos = pos_num
      snapshot_params_for_weight_ratio(model)

    norms = _grad_norm(model, norm_type=2)

    # update_magnitude is an approximate measure of effective magnitude of weight updates which
    # depends multiplicatively upon the size of the gradients and the current learning rate
    update_magnitude = norms['grad_2.0_norm_total'] * optimizer.param_groups[0]['lr']
    writer.add_scalar("update_magnitude", update_magnitude, pos_num)

    for k, v in norms.items():
      writer.add_scalar(k, v, pos_num)
    writer.add_scalar("max_abs_weight", get_most_extreme_weight_value(model), pos_num)

    LOG_GRAD_HISTOGRAMS = False
    if LOG_GRAD_HISTOGRAMS:
      for k, v in model.named_parameters():
        if v.grad is not None:
          writer.add_histogram(tag=k, values=v.grad, global_step=pos_num)


def Train():
  global num_pos

  print("**** STARTING ", NAME)

  # Optional run seed (config Opt 'TorchSeed'; env CERES_TORCH_SEED as fallback).
  # Unset = previous behaviour: no seeding at all, so weight init, dropout
  # masks, hard-replay/mirror row sampling and the file-mirror coin flips all
  # differ between runs — the ±2-3 Elo "seed noise" measured on same-config
  # arms. Setting it makes two arms start from IDENTICAL weights and take the
  # same stochastic decisions, so a gate delta is attributable to the change
  # under test rather than to init luck. Pair with ShuffleSeed (data order) for
  # a fully controlled A/B.
  #
  # Scope note: this is reproducibility BETWEEN RUNS, not bit-exact
  # determinism — that additionally needs torch.use_deterministic_algorithms
  # and disabling cuDNN autotuning, which costs throughput and is deliberately
  # not done here.
  #
  # DDP: every rank seeds IDENTICALLY. Weight init must match across ranks
  # (DDP broadcasts parameters at construction anyway, so this only makes the
  # pre-broadcast state agree), and data divergence is already handled by the
  # rank-partitioned file slices, not by RNG.
  _torch_seed = getattr(config, 'Opt_TorchSeed', None)
  if _torch_seed in (None, ''):
    _torch_seed = os.environ.get('CERES_TORCH_SEED')
  if _torch_seed not in (None, ''):
    _torch_seed = int(_torch_seed)
    import random as _py_random
    torch.manual_seed(_torch_seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(_torch_seed)
    np.random.seed(_torch_seed & 0xFFFFFFFF)
    _py_random.seed(_torch_seed)
    print(f'[train] TORCH SEED set to {_torch_seed} (weight init + dropout + sampling; '
          f'identical on every rank). Data order is governed separately by ShuffleSeed.',
          flush=True)

  if config.Exec_UseFP8:
    raise NotImplementedError(
        "Exec_UseFP8 was previously supported via Lightning Fabric's TransformerEnginePrecision; "
        "the plain-PyTorch path does not wire transformer-engine directly. "
        "Use Exec_DataType='BFloat16' instead.")

  # Plain-PyTorch device + tensorboard setup. Replaces Lightning Fabric.
  if IS_DISTRIBUTED:
    # DeviceType 'cpu' under torchrun (CERES_DDP_BACKEND=gloo): CPU ranks, for tests of the DDP paths without a GPU
    device = torch.device(f"cuda:{DDP_LOCAL_GPU}" if accelerator != 'cpu' else 'cpu')
  else:
    # ExportOnly collapses `devices` to a bare int (line ~131, Fabric-era convention).
    _dev0 = devices[0] if isinstance(devices, (list, tuple)) else devices
    device = torch.device(f"{accelerator}:{_dev0}" if accelerator != 'cpu' else 'cpu')
  # Only rank 0 writes tensorboard/console; other ranks get a silent no-op writer.
  writer = SummaryWriter(os.path.join(OUTPUTS_DIR, 'tblogs', NAME)) if IS_MASTER else _NoOpWriter()
  # bf16-mixed: model weights are fp32, forward runs under autocast
  # bf16-pure : model weights are bf16, no autocast needed
  USE_AUTOCAST = (config.Exec_DataType == 'BFloat16')


  # NOTE: these very small values for MLH and UNC are best because
  #       they enhance training stability and don't negatively affect policy/value
  #       but produce MLH/UNC outputs which are not significantly less accurate
  #       than if were at higher loss weight.
  model = CeresNet(writer, config, policy_loss_weight=config.Opt_LossPolicyMultiplier,
                   value_loss_weight= config.Opt_LossValueMultiplier, 
                   moves_left_loss_weight= config.Opt_LossMLHMultiplier, 
                   unc_loss_weight= config.Opt_LossUNCMultiplier,
                   value2_loss_weight= config.Opt_LossValue2Multiplier,
                   q_deviation_loss_weight= config.Opt_LossQDeviationMultiplier,
                   value_diff_loss_weight = config.Opt_LossValueDMultiplier,
                   value2_diff_loss_weight = config.Opt_LossValue2DMultiplier,
                   action_loss_weight = config.Opt_LossActionMultiplier,
                   uncertainty_policy_weight = config.Opt_LossUncertaintyPolicyMultiplier,
                   action_uncertainty_loss_weight = config.Opt_LossActionUncertaintyMultiplier,
                   q_ratio=config.Data_FractionQ)


  # LoRA can be active via several env-var paths even when head
  # Opt_LoRARankDivisor is 0:
  #   - body: CERES_LORA_ATTN_RANK_DIV / CERES_LORA_FFN_RANK_DIV / CERES_LORA_TRANSFORMER_RANK_DIV
  #   - head front-end (headPremap + headSharedLinear): CERES_LORA_HEADFRONT_RANK_DIV
  #   - smolgen (sm1/sm2/sm3 + smolgenPrepLayer): CERES_LORA_SMOLGEN_RANK_DIV
  # In any of these cases we must freeze all non-LoRA params, otherwise the
  # entire orig net (~255M params) becomes trainable and a stage-1 run
  # effectively does full fine-tune + LoRA (caused a system blackout once).
  _body_attn_div_init  = int(os.environ.get('CERES_LORA_ATTN_RANK_DIV', '0') or 0)
  _body_ffn_div_init   = int(os.environ.get('CERES_LORA_FFN_RANK_DIV', '0') or 0)
  _body_legacy_init    = int(os.environ.get('CERES_LORA_TRANSFORMER_RANK_DIV', '0') or 0)
  _headfront_div_init  = int(os.environ.get('CERES_LORA_HEADFRONT_RANK_DIV', '0') or 0)
  _smolgen_div_init    = int(os.environ.get('CERES_LORA_SMOLGEN_RANK_DIV', '0') or 0)
  _gtab_active_init    = int(os.environ.get('CERES_GTAB', '0') or 0) > 0
  _tsb_active_init     = bool(getattr(config, 'NetDef_TSB_Enabled', False))
  _body_lora_active_init = (_body_attn_div_init > 0 or _body_ffn_div_init > 0 or _body_legacy_init > 0
                            or _headfront_div_init > 0 or _smolgen_div_init > 0
                            or _gtab_active_init or _tsb_active_init)

  if config.Opt_LoRARankDivisor > 0 or _body_lora_active_init:
    # Freeze all parameters except:
    #   - LoRA (head LoRA via Opt_LoRARankDivisor and/or env-var LoRA)
    #   - GTAB tactical adapter and gate (when CERES_GTAB=1)
    #   - TSB tactical FFN and gate (when NetDef_TSB_Enabled=true)
    #   - private value front-end in 'inject' mode (value_premap + the zero-init
    #     injectors). These are NEW modules with no base weights to protect, and
    #     they contribute exactly zero at step 0, so they train at full rank
    #     rather than through an adapter — rank-limiting them would throttle the
    #     very pathway the run is testing. See config ValueHeadChannelsMode.
    for name, param in model.named_parameters():
      keep_trainable = ("lora_A" in name or "lora_B" in name or "lora_alpha" in name
                        or "tactical_adapter" in name or "tactical_gate" in name
                        or "tactical_ffn" in name or ".tsb." in name
                        or "value_premap" in name or "_priv_inject" in name
                        # Vis edge-bias modules (NetDef UseVisEdgeBias/VisEdgeGates):
                        # NEW zero-init modules with no base weights to protect —
                        # same full-rank rationale as the 'inject' front-end above.
                        # Without this they freeze at zero and the feature is a
                        # silent no-op in every LoRA/GTAB/TSB run.
                        or "vis_edge_proj" in name or "attack_gate_" in name
                        # Graph-route heads + tactic refiner (2026-08 tactical
                        # program): same NEW-zero-init-module rationale.
                        or "graph_route" in name or "tactical_refiner" in name
                        # Value min/max pool injectors (NetDef ValueHeadMinMaxPool):
                        # same NEW-zero-init-module rationale.
                        or "_pool_inject" in name
                        # Dual-plane P-plane + decode/aux/attention couplings and
                        # the 2026-08-20/21 input/pattern modules (kdist/spectral
                        # PE/codebook): same NEW-module rationale — review finding
                        # 2026-08-20 #5 (they froze at zero under LoRA/GTAB/TSB).
                        or "dual_plane" in name or "dp_value" in name
                        or "dp_pol_" in name or "dpva_" in name or "dp_surv" in name
                        or "dpv_" in name or "dpe_w" in name or "dpd_" in name
                        or "dpcv_" in name or "dpc_" in name or "dpch_" in name or "dpgi_" in name
                        or "kdist_proj" in name or "spe_proj" in name or "cbk_" in name
                        # Move-token action head: a NEW module when warm-started from a head-less
                        # checkpoint — without this it froze at its init and exported a dead head.
                        or "move_tokens.act." in name
                        # Register tokens + their value injects (NetDef RegisterTokens): NEW modules (random /
                        # zero init) -- frozen they would stay at init, a silent dead feature.
                        or "register_" in name
                        # NBT hyper-connections / head mixing / value residual (2026-11-08): NEW identity-init params.
                        or "hyper_conn" in name or "head_mix" in name or "vr_lambda" in name
                        # NBT carry (2026-11-08): zero-init gate + norm, NEW params
                        or ".carry_gate" in name or ".carry_norm" in name
                        # Mid-depth decoder policy gains (2026-11-09): NEW ones-init params
                        or "mid_dec_gain" in name
                        # NBT re-read (2026-11-09): NEW second down projection + zero-init gate
                        or ".down2." in name or ".reread_gate" in name)
      if not keep_trainable:
        param.requires_grad = False

  if config.Opt_TrainOnlyActionHead:
    # Post-hoc action head: freeze everything else, so policy/value stay bit-identical to
    # the base checkpoint. SUBSTRING match: names carry '_orig_mod.'/'module.' prefixes later.
    _act_kept = []
    for name, param in model.named_parameters():
      if "move_tokens.act." in name:
        _act_kept.append(name)
      else:
        param.requires_grad = False
    if not _act_kept:
      raise RuntimeError('TrainOnlyActionHead: no move_tokens.act parameters found (head not built?)')
    print(f'[train] TRAIN-ONLY ACTION HEAD: {len(_act_kept)} tensors trainable {_act_kept}, '
          f'{sum(p.numel() for p in model.parameters() if p.requires_grad)} params; everything else frozen', flush=True)

  # Trunk block freeze (config TrunkFreezeBlocks / TrunkFreezeUntilPositions): only the listed NBT blocks'
  # up projections train until the cut-off. Implemented by dropping the other grads right before
  # optimizer.step() (Muon and its AdamW part skip grad None: no update, no weight decay), so requires_grad,
  # the DDP reducer (static_graph) and the compiled graph are untouched.
  _trunk_frozen_params = []
  if config.Opt_TrunkFreezeBlocks:
    import re as _re_tf
    _tf_set = set(config.Opt_TrunkFreezeBlocks)
    for name, param in model.named_parameters():
      _mt = _re_tf.search(r'(?:^|\.)transformer_layer\.(\d+)\.', name)
      if _mt and int(_mt.group(1)) in _tf_set and '.up.' not in name:
        _trunk_frozen_params.append(param)
    if not _trunk_frozen_params:
      raise RuntimeError(f'TrunkFreezeBlocks {config.Opt_TrunkFreezeBlocks}: no parameters matched')
    print(f'[train] TRUNK FREEZE: blocks {sorted(_tf_set)} train only their up projection until '
          f'{config.Opt_TrunkFreezeUntilPositions:,} positions ({len(_trunk_frozen_params)} tensors held)', flush=True)
  _trunk_freeze_announced_end = False

  # Per-head QK-clip (config 'QKClipTau', see config.py): arm the per-module
  # max-logit monitors BEFORE torch.compile so the training-only stash branch
  # specializes into the compiled graph. Module refs kept for the post-step clip.
  QK_CLIP_TAU = float(getattr(config, 'Opt_QKClipTau', 0) or 0)
  _ms_scale_max = float(getattr(config, 'Opt_MoveStreamNormScaleMax', 0) or 0)
  _ms_scale_mods = []; _ms_scale_last_report = [-10**18]
  if _ms_scale_max > 0:
    from move_stream import MoveStreamBlock as _MSB
    _ms_scale_mods = [_mod for _mod in model.modules() if isinstance(_mod, _MSB)]
    if not _ms_scale_mods:
      raise ValueError('MoveStreamNormScaleMax set but the net has no move stream')
    print(f'[train] MoveStreamNormScaleMax {_ms_scale_max:g}: norm gains of {len(_ms_scale_mods)} move-stream blocks capped '
          f'after every optimizer step', flush=True)
  # PyTorchCompileMode 'reduce-overhead' (CUDA graphs, 2026-12-26): a tensor a compiled run returns lives in the graph's
  # memory pool and is overwritten by the next run. The QK-clip monitor keeps a running maximum on the modules
  # (_last_max_logit; the move stream's _mx0.._mx2) that the NEXT forward reads -- so after every forward these are
  # replaced by copies the trainer owns. Values and semantics unchanged; off in every other compile mode.
  _CUDA_GRAPHS = (config.Opt_PyTorchCompileMode == 'reduce-overhead') and torch.cuda.is_available()
  _CG_STASH = ('_last_max_logit', '_mx0', '_mx1', '_mx2')
  def _cg_own_monitor_stashes():
    for _m in _qk_clip_mods:
      for _a in _CG_STASH:
        _v = _m.__dict__.get(_a, None)
        if torch.is_tensor(_v):
          _m.__dict__[_a] = _v.clone()
  def _cg_prime_monitor_stashes():
    # The running maximum must be a tensor in EVERY forward: "None on the first micro-batch after an optimizer step,
    # a tensor on the others" compiles two variants of the forward, and alternating between two CUDA-graph roots
    # fails ("overwritten by a subsequent run"). -1e30 is the identity of the maximum; a module that never ran keeps
    # it and apply_qk_clip then clips nothing (gamma clamps to 1).
    for _m in _qk_clip_mods:
      _dev = next(_m.parameters()).device
      if hasattr(_m, '_mx0'):                            # MoveStreamBlock: three attentions, heads each
        _names, _n = ('_mx0', '_mx1', '_mx2'), _m.h
      else:
        _names, _n = ('_last_max_logit',), (_m.num_heads if hasattr(_m, 'num_heads') else _m.cfg.heads)
      for _a in _names:
        if _m.__dict__.get(_a, None) is None:
          _m.__dict__[_a] = torch.full((_n,), -1e30, device=_dev)
  _qk_clip_mods = []
  _qk_clip_last_report = [-10**18]  # mutable so the train loop can throttle QKCLIP prints
  _qk_clip_sync = None              # cross-rank stash reduction (DDP only); None = single-GPU
  if QK_CLIP_TAU > 0:
    from dot_product_attention import DotProductAttention
    from bt6_net import BT6Layer   # the inner layers of the NBT-BT6 hybrid (same monitor / apply_qk_clip interface)
    from move_stream import MoveStreamBlock   # 2026-12-01: the move stream's cross / self / write attentions (3 x heads)
    for _mod in model.modules():
      if isinstance(_mod, (DotProductAttention, BT6Layer, MoveStreamBlock)):
        _mod.qk_clip_monitor = True
        _qk_clip_mods.append(_mod)
    if not _qk_clip_mods:
      raise ValueError('QKClipTau set but no DotProductAttention / BT6Layer modules found')
    if IS_DISTRIBUTED:
      # Each rank observes the per-head max logit over ITS OWN microbatch. Clipping on
      # those independently would rescale different heads by different factors on each
      # rank and silently diverge the replicas — which is why this combination used to
      # be refused outright. Reducing the stashes with MAX before the clip removes the
      # problem and is also the semantically correct statistic: the max over the global
      # batch is exactly what a single-GPU run of the same batch would have seen.
      #
      # Deadlock-safety: the buffer is sized from the module list (identical on every
      # rank, fixed for the whole run), so all ranks always enter the collective with
      # the same shape regardless of which stashes happen to be populated. Missing
      # stashes contribute 0, which yields gamma=1 => no clip. The reduced values are
      # written back UNCONDITIONALLY, so every rank clips from byte-identical input
      # even in the edge case where a stash exists on some ranks but not others.
      _qk_clip_sizes = [int(_m.num_heads) for _m in _qk_clip_mods]
      _qk_clip_dev = torch.device('cpu') if dist.get_backend() == 'gloo' else device
      _qk_clip_buf = torch.zeros(sum(_qk_clip_sizes), dtype=torch.float32, device=_qk_clip_dev)

      def _qk_clip_sync():
        _qk_clip_buf.zero_()
        _off = 0
        for _m, _n in zip(_qk_clip_mods, _qk_clip_sizes):
          _v = getattr(_m, '_last_max_logit', None)
          if _v is not None:
            _qk_clip_buf[_off:_off + _n] = _v.detach().float().to(_qk_clip_dev)
          _off += _n
        dist.all_reduce(_qk_clip_buf, op=dist.ReduceOp.MAX)
        _off = 0
        for _m, _n in zip(_qk_clip_mods, _qk_clip_sizes):
          _m._last_max_logit = _qk_clip_buf[_off:_off + _n].to(next(_m.parameters()).device)
          _off += _n
    _ms_qk_mods = [(_n, _m) for _n, _m in model.named_modules() if type(_m).__name__ == 'MoveStreamBlock']
    _ms_qk_last_log = [-10**18]
    if _ms_qk_mods:
      print(f'[train] QK-CLIP covers {len(_ms_qk_mods)} move-stream blocks (cross / self / write attentions); '
            f'their max q.k logits are logged (TB ms_qk_max_*, MSQK lines)', flush=True)
    print(f'[train] QK-CLIP armed: tau={QK_CLIP_TAU}, {len(_qk_clip_mods)} attention modules '
          f'(per-head weight rescale after optimizer step)'
          + (f'; DDP: stashes MAX-reduced across {WORLD_SIZE} ranks so every replica clips identically'
             if IS_DISTRIBUTED else ''), flush=True)

  # Possibly compile model (as recommended by Lightning docs, comile should appear before fabric.setup).
  # N.B. when debugging, may be helpful to disable this line (otherwise breakpoints relating to graph evaluation will not be hit).
  model_nocompile = model
  if config.Opt_PyTorchCompileMode is not None and not config.Exec_ExportOnly:
    # mode choices: default, reduce-overhead, max-autotune, max-autotune-no-cudagraphs    
    model = torch.compile(model, mode=config.Opt_PyTorchCompileMode, dynamic=False)
  
  # carefully set weight decay to apply only to appropriate subset of parameters
  # based on code from: https://github.com/karpathy/minGPT. The loop lives in
  # wd_partition.py (2026-09-02) so tests can run it: the edge-aux raw
  # nn.Parameters (ea4fe1a) died HERE on the bench before step 0 while the
  # smoke test, which never built the optimizer, passed.
  from wd_partition import partition_weight_decay, norm_owned_param_names
  decay, no_decay = partition_weight_decay(model)
  param_dict = {pn: p for pn, p in model.named_parameters()}
  _wd_scheme_fry = str(getattr(config, 'Opt_WeightDecayScheme', 'default') or 'default') == 'fry'
  if _wd_scheme_fry:
    # WeightDecayScheme 'fry' (2026-11-26, after W. Gong's "Fry"): decay EVERYTHING -- norm gains, biases, embeddings,
    # template and square-feature tables included -- except the QK-norm gains and the input-skip scalars. Substring
    # matching (compiled / DDP name prefixes). Applies to the AdamW-family groups below and, through wd scales, to Muon.
    no_decay = {pn for pn in param_dict if '.qLN.' in pn or '.kLN.' in pn or pn.endswith('input_skip_a') or pn.endswith('input_skip_b')}
    decay = set(param_dict) - no_decay
    print(f"[train] WeightDecayScheme 'fry': decay on {len(decay)} params incl. norm gains / biases / embeddings / tables; "
          f"no decay on {len(no_decay)} (QK-norm gains, input-skip scalars)", flush=True)
  _norm_gains = sorted(norm_owned_param_names(model))
  print(f"[train] wd partition: decay {len(decay)} / no_decay {len(no_decay)} params; "
        f"{len(_norm_gains)} norm gains ({sum(param_dict[n].numel() for n in _norm_gains):,} elements) in no_decay "
        f"(incl. trunk norms since 2026-09-11; effective for AdamW-family groups, and for Muon only with MuonHonorNoDecay)", flush=True)

  optim_groups = [
      {"params": [param_dict[pn] for pn in sorted(list(decay))  if "rpe_factor" not in pn], "weight_decay": WEIGHT_DECAY},
      {"params": [param_dict[pn] for pn in sorted(list(no_decay)) if "rpe_factor" not in pn], "weight_decay": 0.0},
  ]

  # WeightDecayHeads (config.py, 2026-12-04): the output heads' 2-D weight matrices take their own decoupled weight
  # decay instead of WEIGHT_DECAY. AdamW-family optimizers: a third param group (only when the key is set, so the
  # group structure of every other run is unchanged). Muon: per-tensor wd scales, in the Muon branch below.
  WEIGHT_DECAY_HEADS = getattr(config, 'Opt_WeightDecayHeads', None)
  _wdh_names = []
  if WEIGHT_DECAY_HEADS is not None:
    from wd_partition import head_weight_matrix_names
    WEIGHT_DECAY_HEADS = float(WEIGHT_DECAY_HEADS)
    _wdh_names = head_weight_matrix_names(model, decay)
    if not _wdh_names:
      raise ValueError('WeightDecayHeads set but no head weight matrix matched (a name-matching bug would otherwise '
                       'train as if the key were absent)')
    if config.Opt_LoRARankDivisor > 0:
      raise ValueError('WeightDecayHeads is not supported with LoRARankDivisor > 0 (no weight-decay groups there)')
    _wdh_set = set(_wdh_names)
    optim_groups = [
        {"params": [param_dict[pn] for pn in sorted(list(decay)) if "rpe_factor" not in pn and pn not in _wdh_set], "weight_decay": WEIGHT_DECAY},
        optim_groups[1],
        {"params": [param_dict[pn] for pn in _wdh_names], "weight_decay": WEIGHT_DECAY_HEADS},
    ]
    print(f"[train] WeightDecayHeads {WEIGHT_DECAY_HEADS:g}: {len(_wdh_names)} head weight matrices "
          f"({sum(param_dict[pn].numel() for pn in _wdh_names):,} elements) at decoupled wd {WEIGHT_DECAY_HEADS:g} "
          f"instead of {WEIGHT_DECAY:g}: {', '.join(_wdh_names)}", flush=True)

  if config.Opt_LoRARankDivisor > 0:
    # LoRA parameters are not in the saved model, so the above optim_groups is incomplete (won't work)
    # Therefore disable use of optim_groups (apply weight decay to all parameters).
    # TODO: Consider if this needs to be improved (though it's probaby harmless).
    optim_groups = model.parameters()


  def num_warmup_positions():
    # Warmup is 5% of positions (but not more than 100mm) — lr_schedule.warmup_positions,
    # shared with the config-load knot validation so the two can never disagree.
    # Note that some sources (e.g. the SOAP paper) suggest long warmups (up to 25% of training data) are beneficial.
    from lr_schedule import warmup_positions
    return warmup_positions(config.Opt_NumTrainingPositions)


  STEPS_AdEMAMix_WARMUP = (num_warmup_positions() // 2) // config.Opt_BatchSizeBackwardPass

  # Loss and optimizer
  if config.Opt_Optimizer == 'NAdamW':
    optimizer = optim.NAdam(optim_groups, lr=LR, weight_decay=WEIGHT_DECAY, betas=(config.Opt_Beta1, config.Opt_Beta2), decoupled_weight_decay=True)
  elif config.Opt_Optimizer == 'AdamW':
    optimizer = optim.AdamW(optim_groups, lr=LR, weight_decay=WEIGHT_DECAY, betas=(config.Opt_Beta1, config.Opt_Beta2), fused=True)
  elif config.Opt_Optimizer == 'SOAP':
    PRECONDITION_FREQUENCY = 30 # typically small batch sizes used suggest less frequent updating is required
    optimizer = SOAP(optim_groups, lr=LR, weight_decay=WEIGHT_DECAY, betas=(config.Opt_Beta1, config.Opt_Beta2, config.Opt_Beta3), \
                     max_precond_size=999999, precondition_frequency=PRECONDITION_FREQUENCY)
  elif config.Opt_Optimizer == 'Muon':
    _muon_scope = getattr(config, 'Opt_MuonAdamWScope', 'all-non-trunk')
    # ONE predicate table (review 2026-08-24 finding 8): the third-LR "moved set"
    # below is defined against the 'all-non-trunk' REFERENCE partition, so the
    # predicates must have a single definition — a retyped copy silently drifts
    # when a scope is amended. 'lora' is excluded in ALL scopes (finding 4):
    # 'final-only' always carried the exclusion ("orthogonalized updates
    # unsuitable" for low-rank adapters); 'all-non-trunk'/'ffn-only' lacked it,
    # so env-gated transformer-layer LoRA adapters ran under Muon Newton-Schulz.
    # For non-LoRA runs the exclusion changes nothing (no matching names).
    # The zero-init up projection of a nested bottleneck block (nbt_layer.py,
    # transformer_layer.N.up.weight) stays in Muon on purpose, unlike the zero-init
    # couplings excluded below. Measured 2026-09-28 on paired 256x10 smokes (same data
    # order): with it in AdamW the blocks stay near identity for millions of positions and
    # the net trains like a shallower one (4-6M: value 0.196 vs 0.170, policy 0.758 vs 0.710).
    # Note for resumes: an NBT checkpoint saved with `up` in AdamW has a different Muon
    # partition, so resuming it here takes the 'partition differs' path and restarts the
    # optimizer moments (only the 09-28 v8nbt2f smoke was saved that way).
    # NBT-BT6 hybrid (2026-11-13, bt6_hybrid.py): excluded from Muon in EVERY scope --
    #   * the relation / pair / edge reader tables of a BT6 inner layer (C1, C2, We, Wm, Wg are 2-D and sit inside
    #     transformer_layer; mostly zero-init lookup-like tables, the class the "egt." rule below keeps out),
    #   * the zero-init attention output-gate projection `g` (must start neutral: 2*sigmoid(0) = 1; Kovax trains
    #     it with NAdam),
    #   * everything in the container bt6h.* (prologue tables, edge-site maps, policy heads, record embedding):
    #     Kovax's partition has Muon ONLY on the encoder FFN kernels.
    from bt6_hybrid import bt6_muon_excluded as _bt6_no_muon, bt6_is_ffn_kernel as _bt6_ffn
    def _use_muon_final_only(n, p):
      if p.ndim != 2: return False              # Muon handles exactly-2-D matrices (its ctor asserts); norms/biases and any >=3-D exotic go AdamW
      if _bt6_no_muon(n): return False          # BT6 hybrid reader tables / output gate / bt6h.* container: AdamW
      if '.tmix.' in n: return False            # AttnTemplates mixers: coupling partner of the zero-init tables (gradient ~0 while the tables are ~0), AdamW
      if 'attn_opacity.' in n or '.opac.' in n: return False   # opacity projections (opacity.py): zero-init logit scorers like mod_router, AdamW
      if 'globalPreprocess' in n: return False  # whole-board input projection (GlobalPreprocessDim): the class of the embedding, AdamW
      if 'embedding' in n: return False         # lookup-table-like: AdamW
      if 'square_features.' in n: return False  # SquareFeatures table [1735, D]: zero-init lookup table, AdamW
      if 'fry_policy.' in n: return False       # PolicyHeadFry: from / to / promotion projections ARE the final policy layer, AdamW
      if 'hlg_head.out.' in n: return False     # ValueHeadFry: the bucket layer is the head's final layer, AdamW
      if 'cbk_keys' in n or 'cbk_vals' in n: return False  # codebook motif tables: embedding-like rows, AdamW
      if 'smol_basis_bank' in n or 'smol_static_bank' in n: return False  # raa logit-tabeller, ikke vektmatriser (review-funn 3)
      if 'fcFinal' in n: return False           # each Head's final output layer: AdamW
      if 'placement_value_head' in n or 'survival_head' in n or 'stvalue_head' in n or 'dp_surv_head' in n: return False  # single-Linear aux heads ARE final layers
      if 'dpe_w' in n or 'dpd_' in n or 'dpch_w' in n or 'dpc_score' in n: return False  # 1-row zero-init decode couplings: Newton-Schulz fixed-spectral-norm on rank-1 zero-init is the wrong class (review 2026-08-25b finding 9)
      if 'dp_eaux_' in n: return False           # edge-aux readout [T, C] (boelge 13): a training-only final layer, AdamW
      if 'move_tokens.pol' in n: return False    # move-token policy readout [4, dm]: the final policy layer, AdamW
      if 'move_tokens.vord' in n: return False   # value-order scalar [1, dm]: a training-only readout, AdamW
      if 'move_tokens.spol' in n: return False   # soft-policy readout [4, dm]: a training-only final layer like pol, AdamW
      if 'move_tokens.mm_v' in n or 'move_tokens.mm_r' in n: return False  # minimax readouts [1, dm]: same class as vord -- training-only 1-row final layers, AdamW
      if 'move_tokens.act.' in n: return False   # action WDL readout [3, dm]: a final layer like pol, AdamW
      if ('cq_abs_head.' in n or 'cq_gap_head.' in n) and (n.endswith('w_bins') or n.endswith('pos_w')): return False  # zero-init child-q readout tables (review 2026-10-07), AdamW
      if n.replace('_orig_mod.', '').startswith('egt.'): return False      # EGT edge stream (torch.compile adds _orig_mod.): zero-init readers + lookup tables (review 2026-10-07), AdamW
      if 'move_tokens.rq_head.' in n: return False   # reply-q readout [1, dk]: training-only 1-row final layer, AdamW
      if 'move_tokens.kanc_' in n: return False  # king-state tables / king-offset logit table (2026-11-28): zero-init couplings, AdamW
      if 'move_tokens.' in n and '.mrel.' in n: return False   # MoveTokenRelations reader tables / count table (move_relations.py): AdamW
      if 'mod_router' in n: return False         # NBT MoD router [1, D]: 1-row scorer, same class as vord, AdamW
      if 'moe_router' in n: return False         # FFN MoE router [E, D] (ffn_moe.py): a few-row logit scorer like mod_router, AdamW
      if 'register_tokens' in n: return False    # learned register tokens [R, D]: embedding-like rows, AdamW
      if 'register_value' in n: return False     # zero-init register -> value injects: coupling class (see the decoder rule), AdamW
      if 'side_registers.init_regs' in n: return False  # SideRegisters initial registers [R, d_r]: embedding-like rows, AdamW
      if 'sreg_' in n: return False              # SideRegisterToValue zero-init value / value2 / HL-Gauss injects: coupling class, AdamW
      if 'lookahead.' in n and 'lookahead.layers.' not in n: return False   # Lookahead (lookahead.py): afterstate maps, score head, zero-init feedback: AdamW
      if _rs_no_muon(n): return False            # ReplyStream (reply_stream.py): input maps, relation tables, score head, scorer, zero-init feedback: AdamW
      if _ms_no_muon(n): return False            # MoveStream relation tables / count table / edge coupling / zero-init handover: AdamW
      if 'head_mix' in n or 'hyper_conn' in n: return False   # NBT head-mix [G,c,c] / mHC mixing params (outer and inner): AdamW
      if 'head_depth_mix.' in n: return False    # HeadDepthMix query / key projections (head_depth_mix.py): coupling partners of the zero-init gate, AdamW (as in every other scope)
      if 'lora' in n.lower(): return False      # low-rank adapters: orthogonalized updates unsuitable
      return True
    def _rs_no_muon(n):
      # ReplyStream (reply_stream.py, 2026-11-28): only the reply blocks' 2-D Linears are trunk class (Muon); the
      # relation reader tables (C1 [H, 6] is 2-D), the token input maps, the score head, the learned reply scorer and the
      # zero-init feedback (policy_w, value injects) go AdamW -- the Lookahead split.
      return 'reply_stream.' in n and ('reply_stream.blocks.' not in n or '.rel.' in n)
    def _ms_no_muon(n):
      # MoveStream (move_stream.py, 2026-11-28): the relation reader tables (C1 [H, 6] is 2-D), the zero-init count table,
      # the zero-init edge coupling and the zero-init handover into the decoder tokens (a coupling like v_inject): AdamW
      return 'move_stream.' in n and ('.rel_x.' in n or '.rel_w.' in n or '.mrel.' in n or n.endswith('move_stream.w_edge')
                                      or 'move_stream.ho.' in n)
    def _use_muon_all_non_trunk(n, p):
      # Legacy partition: Muon only for 2-D trunk params; everything else AdamW.
      # ndim == 2 (not >= 2): Muon's ctor asserts exactly-2-D, so any >=3-D
      # trunk param (e.g. the [H, C, d_k] vis edge-bias gate tensors) must go
      # to the internal AdamW group — same rule the 'final-only' scope applies.
      # The piece-token decompression (pt_decompress) is the trunk's way out to the 64 squares: trunk class, like
      # the NBT down/up projections (its zero-init out included, as NBT up). The MoD router [1, D] is a 1-row scorer: AdamW.
      # BoardConv / RayScan blocks between trunk layers (board_mixers.py, 2026-11-28): trunk class, their 2-D Linears
      # (zero-init out included, as NBT up) under Muon; the 3-D conv kernel goes AdamW by ndim.
      # SideRegisters blocks (side_registers.py, 2026-11-28): trunk class, their 2-D Linears (zero-init write_o included,
      # as NBT up) under Muon; the initial registers (side_registers.init_regs) and the sreg_* value injects go AdamW.
      # Lookahead light trunk (lookahead.py, 2026-11-28): plain encoder layers, trunk class (2-D Linears under Muon); the
      # afterstate maps, score head and zero-init feedback (policy_w, value injects) go AdamW.
      # ReplyStream (reply_stream.py, 2026-11-28): the reply blocks' 2-D Linears are trunk class (Muon), the rest AdamW.
      # MoveStream (move_stream.py, 2026-11-28): a parallel trunk stream, trunk class: its token input w_in and the blocks'
      # 2-D Linears (zero-init write-back wo included, as side_registers write_o / NBT up) under Muon; the relation
      # tables, count table, edge coupling and the zero-init handover go AdamW (_ms_no_muon).
      return (p.ndim == 2 and 'embedding' not in n and ('transformer_layer' in n or 'pt_decompress.' in n
                                                        or 'board_conv.' in n or 'ray_scan.' in n
                                                        or 'side_registers.blocks.' in n
                                                        or 'lookahead.layers.' in n
                                                        or ('reply_stream.blocks.' in n and not _rs_no_muon(n))
                                                        or (('move_stream.blocks.' in n or n.endswith('move_stream.w_in.weight'))
                                                            and not _ms_no_muon(n)))
              and 'mod_router' not in n and 'head_mix' not in n and 'hyper_conn' not in n and 'lora' not in n.lower()
              and 'moe_router' not in n  # FFN MoE router [E, D] (ffn_moe.py): logit scorer like mod_router, AdamW
              and '.tmix.' not in n      # AttnTemplates mixers (attn_templates.py): AdamW, see _use_muon_final_only
              and 'attn_opacity.' not in n and '.opac.' not in n   # opacity projections (opacity.py): AdamW
              and not _bt6_no_muon(n))
    def _use_muon_ffn_only(n, p):
      # Kovax-partisjon (2026-08-20, "Nadam for Attention and muon for FFN",
      # AdamW substituted for NAdam by design — the load-bearing choice is
      # taking ATTENTION matrices out of Muon's orthogonalization, which
      # suits square FFN GEMMs but may fight the spectral sensitivity of
      # QK^T products): Muon = 2-D FFN linears only; attention qkv/proj and
      # smolgen go to the internal AdamW group at base lr.
      # BT6 inner layers (NBT-BT6 hybrid): the GLU kernels are ffn.gate / ffn.up / ffn.down
      return (_use_muon_all_non_trunk(n, p)
              and ('mlp.linear' in n or 'mlp.experts.' in n or 'tactical_ffn' in n or _bt6_ffn(n)))   # mlp.experts.*: FFN MoE experts
    def _use_muon_all_non_trunk_decoder(n, p):
      # 2026-09-04 ideation T1-1: the move-token decoder BODY joins Muon. Excluded on purpose:
      # move_tokens.pol (final policy layer), v_inject/v2_inject and wb.wo (zero-init couplings:
      # Newton-Schulz on a zero/rank-deficient matrix is the wrong class), vord (1-row), 1-D params.
      if _use_muon_all_non_trunk(n, p):
        return True
      if '.pm_proj' in n or '.pm_dk' in n or '.pm_dv' in n:
        return False   # post-move: zero-init proj + raw [7,dm] tables (review 2026-09-04 finding 5)
      if '.mrel.' in n:
        return False   # MoveTokenRelations reader tables C1 [H, 6] / Pq and the count table (move_relations.py): AdamW
      return (p.ndim == 2 and ('move_tokens.blocks.' in n or n.endswith('move_tokens.w_in.weight')
                               or 'move_tokens.wb.wq' in n or 'move_tokens.wb.wkv' in n))
    def _use_muon_fry(n, p):
      # Fry's partition (2026-11-26; plain encoder trunk, config.py refuses it elsewhere): Muon on EVERY 2-D tensor
      # inside the trunk layers -- Q / K / V (or the fused qkv), the attention output projection, the FFN matrices AND
      # the template mixers (which every other scope keeps in AdamW); AdamW on everything else (embeddings, tables,
      # norm gains, biases, heads, decoder).
      return p.ndim == 2 and 'transformer_layer' in n and 'lora' not in n.lower() and 'moe_router' not in n
    _SCOPE_PREDS = {'final-only': _use_muon_final_only,
                    'all-non-trunk': _use_muon_all_non_trunk,
                    'ffn-only': _use_muon_ffn_only,
                    'all-non-trunk+decoder': _use_muon_all_non_trunk_decoder,
                    'fry': _use_muon_fry}
    if _muon_scope not in _SCOPE_PREDS:
      raise ValueError(f"Unsupported MuonAdamWScope: {_muon_scope!r} (use 'all-non-trunk', 'final-only', 'ffn-only', 'all-non-trunk+decoder' or 'fry')")
    if _muon_scope == 'all-non-trunk+decoder' and getattr(model, 'move_tokens', None) is None:
      raise ValueError("MuonAdamWScope 'all-non-trunk+decoder' but the model has no move-token decoder (silent no-op refused)")
    _use_muon = _SCOPE_PREDS[_muon_scope]
    muon_params  = [p for n, p in model.named_parameters() if p.requires_grad and _use_muon(n, p)]
    adamw_params = [p for n, p in model.named_parameters() if p.requires_grad and not _use_muon(n, p)]
    print(f"[train] Muon partition scope={_muon_scope}: {len(muon_params)} muon / {len(adamw_params)} adamw params", flush=True)
    # Split-LR: separate rate for the internal-AdamW group (heads/embeddings/norms/biases)
    # while the Muon trunk keeps LearningRateBase. One knob was silently shared by two
    # optimizers with different natural scales; the fast trunk rate is needed by the trunk
    # (all-cold 20M arm collapsed) while AdamW@2e-4 is the prod-validated value rate.
    # Ratio-preserved through the LR schedule. CONFIG-ONLY by design ('LearningRateBaseHeads'
    # in the opt json; absent/null = legacy single-rate) — no env override, so the config
    # artifact always tells the truth about what trained.
    if os.environ.get('CERES_MUON_HEADS_LR'):
      raise ValueError('CERES_MUON_HEADS_LR was removed by design - set LearningRateBaseHeads '
                       'in the _ceres_opt.json config instead (config-only, self-documenting).')
    _heads_lr = getattr(config, 'Opt_LearningRateBaseHeads', None)
    if _heads_lr is not None:
      _heads_lr = float(_heads_lr)
    if _heads_lr is not None:
      print(f'[train] Muon SPLIT-LR: trunk (Muon 2-D) lr={LR}, heads/embeddings/norms (internal AdamW) lr={_heads_lr} '
            f'(ratio {_heads_lr / LR:.4g}, schedule-proportional); {len(muon_params)} muon / {len(adamw_params)} adamw params')
    # Per-head Muon (Kimi K3-style, config 'MuonPerHeadAttention'): orthogonalize each
    # attention head's projection block independently instead of the full fused matrix,
    # so gradient correlations across heads can't couple through one global NS step.
    # Block layout is taken from how each weight is RESHAPED at use in
    # DotProductAttention.forward, not guessed from shape:
    #   qkv  linear path:    out rows are [H, qkv_mult*d_k*m] head-major -> per-head
    #                        AND per-projection blocks (nb = qkv_mult*H, axis 0)
    #   qkv  nonlinear path: out rows are [qkv_mult, d_model*m] — no head structure
    #                        yet -> per-projection only (nb = qkv_mult, axis 0)
    #   q2/k2/v2/q2b:        out rows head-major -> per-head (nb = H, axis 0)
    #   W_h:                 input cols are concatenated head outputs -> per-head
    #                        along columns (nb = H, axis 1)
    # LoRA-wrapped layers are skipped (their base weights are frozen/adapted, and
    # LoRA params never run under Muon anyway).
    _phm_specs = {}
    if getattr(config, 'Opt_MuonPerHeadAttention', False):
      from dot_product_attention import DotProductAttention
      _muon_ids = set(id(p) for p in muon_params)
      def _plain_weight(sub):
        return sub.weight if isinstance(sub, torch.nn.Linear) else None
      for _mod in model.modules():
        if not isinstance(_mod, DotProductAttention):
          continue
        _H = _mod.num_heads
        _w = _plain_weight(_mod.qkv)
        if _w is not None and id(_w) in _muon_ids:
          _nb = _mod.qkv_multiplier * (1 if _mod.use_nonlinear_attention else _H)
          if _nb > 1 and _w.shape[0] % _nb == 0:
            _phm_specs[_w] = (0, _nb)
        for _sname in ('q2', 'k2', 'v2', 'q2b'):
          _s = getattr(_mod, _sname, None)
          _w = _plain_weight(_s) if _s is not None else None
          if _w is not None and id(_w) in _muon_ids and _w.shape[0] % _H == 0:
            _phm_specs[_w] = (0, _H)
        _w = _plain_weight(_mod.W_h)
        if _w is not None and id(_w) in _muon_ids and _w.shape[1] % _H == 0:
          _phm_specs[_w] = (1, _H)
      if not _phm_specs:
        raise ValueError('MuonPerHeadAttention=true but no eligible attention matrices found '
                         '(LoRA-wrapped model, or attention params not under Muon scope?)')
      print(f'[train] Muon PER-HEAD attention: {len(_phm_specs)} attention matrices head-split', flush=True)
    # FAMILY LR RATIOS (split-LR program 2026-08-20, Kovax-style): per-param
    # multiplicative ratios applied on top of the group lr in BOTH Muon and
    # AdamW branches. Unlike LearningRateBaseHeads (whole-internal-AdamW-group
    # knob, also hits embeddings/norms/taus), these target NAME FAMILIES
    # regardless of partition membership:
    #   LearningRateHeadsRatio     — output-head family (Kovax runs 1/3)
    #   LearningRateCouplingsRatio — dual-plane zero-init couplings (plan H2)
    _HEAD_FAMILY = ('policy_head.', 'value_head.', 'value2_head.', 'unc_head.',
                    'mlh_head.', 'qdev_upper.', 'qdev_lower.', 'headPremap.',
                    'headSharedLinear.', 'unc_policy.', 'grill_head.',
                    # 2026-09-09 (policy-training review): on a move-token net the POLICY readout is
                    # the decoder's 4-slot linear + per-move bias, not `policy_head` (bypassed, unused),
                    # and value reads the decoder through the injects. Without these the ratio would
                    # slow every head EXCEPT the real policy readout. Decoder BODY stays out (that is
                    # LearningRateDecoderRatio, which starved the value inject at 25M when applied whole).
                    'move_tokens.pol.', 'move_tokens.mt_pol_bias', 'move_tokens.v_inject.',
                    'move_tokens.v2_inject.', 'move_tokens.vord.', 'move_tokens.ev_head.', 'mt_ev_dir',
                    # 2026-11-12: the training-only soft-policy readout is a final layer of the same class as pol.
                    'move_tokens.spol.', 'move_tokens.mt_spol_bias',
                    # 2026-12-26: the optimistic readout, same class
                    'move_tokens.pol_opt.', 'move_tokens.mt_pol_opt_bias',
                    # 2026-09-11 review: the trunk-layer-mix gains are zero-init couplings of the same class as
                    # the injects (readers, not decoder body) -> same family, so a heads ratio treats them alike.
                    'move_tokens.mix_gain.',
                    # 2026-12-04 HeadDepthMix (head_depth_mix.py): the depth readers in front of the decoder squares and
                    # the head front end (coefficients / gate, query / key projections, depth norms): readers of the
                    # same class as mix_gain and headPremap -> same family
                    'head_depth_mix.',
                    # 2026-09-17 review: the minimax readouts (mm_v, mm_r and their zero-init alphas)
                    # are ADDED to the `pol` logits, so they are part of the policy readout. Without
                    # this they would train at the base/decoder rate while the readout they feed
                    # trains at half that -- an unintended 2x on one side of the same sum.
                    'move_tokens.mm_',
                    # 2026-09-17: the action WDL readout is a final layer of the same class as pol/vord.
                    'move_tokens.act.', 'move_tokens.rq_head.',
                    # 2026-11-13 NBT-BT6 hybrid: the policy is BT6's attention head (embedding, Q, K, promotion, pair
                    # read) and its training-only soft-policy twin; the flat policy_head is not built there.
                    'bt6h.policy.', 'bt6h.soft_policy.',
                    # 2026-11-26 PolicyHeadFry: the from / to / promotion projections are the policy readout
                    'fry_policy.')
    if bool(getattr(config, 'NetDef_ValueHLGaussServe', False)):
      # 2026-11-23 (review): with ValueHLGaussServe the HL-Gauss head IS the served Q -> same family as value_head and
      # v_inject (an aux HL-Gauss head keeps the base rate, as before)
      _HEAD_FAMILY = _HEAD_FAMILY + ('hlg_head.',)
    _COUPLING_FAMILY = ('dual_plane.', 'dp_value_inject.', 'dp_value2_inject.',
                        'dp_pol_q.', 'dp_pol_p.', 'dpva_', 'dpcv_', 'dpc_', 'dpch_', 'dpgi_', 'dp_surv_head.',
                        # runde-3: listedrift — disse var med i freeze/aux-listene men ikke her
                        'dpv_a.', 'dpv_b.', 'dpe_w.', 'dpd_in.', 'dpd_out.')
    _heads_ratio = getattr(config, 'Opt_LearningRateHeadsRatio', None)
    _coup_ratio = getattr(config, 'Opt_LearningRateCouplingsRatio', None)
    _dec_ratio = getattr(config, 'Opt_LearningRateDecoderRatio', None)   # 2026-09-04 T1-1: every move_tokens.* param
    assert not (_heads_ratio is not None and _heads_lr is not None), \
        'LearningRateHeadsRatio and LearningRateBaseHeads are mutually exclusive (different group semantics)'
    _lr_ratios = {}
    if _heads_ratio is not None or _coup_ratio is not None or _dec_ratio is not None:
      _n_h = _n_c = _n_d = 0
      for _pn, _pp in model.named_parameters():
        if not _pp.requires_grad:
          continue  # frozen (e.g. LoRA base weights): a ratio on a frozen param is inert and inflates the match count (review finding 7)
        if _heads_ratio is not None and any(f in _pn for f in _HEAD_FAMILY):
          _lr_ratios[_pp] = float(_heads_ratio); _n_h += 1
        elif _coup_ratio is not None and any(f in _pn for f in _COUPLING_FAMILY):
          _lr_ratios[_pp] = float(_coup_ratio); _n_c += 1
        elif _dec_ratio is not None and 'move_tokens.' in _pn:
          _lr_ratios[_pp] = float(_dec_ratio); _n_d += 1
      # Membership dump (phase-0 smoke contract): grep-able, one line per family.
      if _heads_ratio is not None and getattr(model, 'move_tokens', None) is not None:
        _mt_h = [n for n, p in model.named_parameters() if p.requires_grad and p in _lr_ratios and ('move_tokens.' in n or n.endswith('mt_ev_dir'))]   # names may carry a compile/DDP prefix
        print(f'[train] FAMILY-LR: move-token readouts under the heads ratio: {len(_mt_h)} '
              f'({", ".join(n.split("move_tokens.", 1)[-1] for n in _mt_h)})', flush=True)
      print(f'[train] FAMILY-LR: heads ratio={_heads_ratio} ({_n_h} params), '
            f'couplings ratio={_coup_ratio} ({_n_c} params), '
            f'decoder ratio={_dec_ratio} ({_n_d} params); '
            f'ratios ride the schedule multiplicatively', flush=True)
      if _heads_ratio is not None and _n_h == 0:
        raise ValueError('LearningRateHeadsRatio set but no head-family params matched')
      if _coup_ratio is not None and _n_c == 0:
        raise ValueError('LearningRateCouplingsRatio set but no coupling-family params matched (UseDualPlane off?)')
      if _dec_ratio is not None and _n_d == 0:
        raise ValueError('LearningRateDecoderRatio set but no move_tokens.* params matched')
    # THIRD LR GROUP (2026-08-24, dev-box finding): tensors the ACTIVE scope moved
    # OUT of Muon relative to the reference partition ('all-non-trunk') — under
    # 'ffn-only' the attention qkv/proj and smolgen matrices. Left alone they run
    # in the internal-AdamW group at the MUON base rate (the srv_576_16 A/B
    # confound: partition and LR not separable), and LearningRateBaseHeads cannot
    # fix it without also dragging heads/embeddings/norms. Implemented through the
    # per-param lr_ratios path so the rate is schedule-proportional like the rest.
    # NB the ratio is computed against the internal-AdamW group lr exactly as
    # muon.py composes it (adamw_lr_ratio = adamw_lr/lr if adamw_lr else 1.0,
    # muon.py:117) — if that composition ever changes, change this line with it.
    _moved_lr = getattr(config, 'Opt_LearningRateBaseMovedAdamW', None)
    if _moved_lr is not None:
      _moved_lr = float(_moved_lr)
      _adamw_group_lr = _heads_lr if _heads_lr is not None else LR
      if not (_moved_lr > 0):
        raise ValueError(f'LearningRateBaseMovedAdamW must be > 0 (got {_moved_lr}); to freeze the '
                         f'moved tensors, freeze them explicitly rather than zeroing their LR')
      if not (_adamw_group_lr > 0):
        raise ValueError(f'LearningRateBaseMovedAdamW requires a positive internal-AdamW group lr '
                         f'(LearningRateBaseHeads or LearningRateBase), got {_adamw_group_lr}')
      _use_muon_ref = _SCOPE_PREDS['all-non-trunk']   # reference partition, single definition
      _n_m = 0
      for _pn, _pp in model.named_parameters():
        if not _pp.requires_grad:
          continue
        if _use_muon_ref(_pn, _pp) and not _use_muon(_pn, _pp):
          if _pp in _lr_ratios:
            raise ValueError(f'LearningRateBaseMovedAdamW: {_pn} already carries a family LR ratio '
                             '(overlapping LR directives are refused rather than silently composed)')
          _lr_ratios[_pp] = _moved_lr / _adamw_group_lr
          _n_m += 1
      if _n_m == 0:
        raise ValueError(f"LearningRateBaseMovedAdamW set but no tensors are moved out of Muon under "
                         f"scope {_muon_scope!r} (reference partition 'all-non-trunk') — the key is only "
                         f"meaningful with a narrower scope, e.g. 'ffn-only'")
      print(f'[train] Muon THIRD-LR: {_n_m} scope-moved tensors (reference-Muon -> AdamW under '
            f'{_muon_scope!r}) at lr={_moved_lr} (ratio {_moved_lr / _adamw_group_lr:.4g} vs their '
            f'AdamW group lr {_adamw_group_lr}; schedule-proportional)', flush=True)
    # MuonMomentum decouples the Muon SGD-momentum from the internal-AdamW
    # beta1 (see config.py) — reference combo is momentum 0.95 / adam beta1 0.9.
    _muon_mom = config.Opt_MuonMomentum if getattr(config, 'Opt_MuonMomentum', None) is not None else config.Opt_Beta1
    _muon_aeps = config.Opt_MuonAdamWEps if getattr(config, 'Opt_MuonAdamWEps', None) is not None else 1e-8
    # MuonHonorNoDecay: the no_decay set from wd_partition.py gets wd scale 0 in
    # both Muon branches (it was INERT under Muon: the group wd hit every param).
    _wd_scales = None
    if _wd_scheme_fry:
      # WeightDecayScheme 'fry': the group wd on everything except the scheme's own no-decay set (see above)
      _wd_scales = {param_dict[pn]: 0.0 for pn in sorted(no_decay) if param_dict[pn].requires_grad}
      if not _wd_scales and any('.qLN.' in pn or 'input_skip' in pn for pn in param_dict):
        raise ValueError("WeightDecayScheme 'fry': the no-decay set matched no trainable parameter (name-matching bug?)")
    if getattr(config, 'Opt_MuonHonorNoDecay', False):
      _hnd_scope = getattr(config, 'Opt_MuonHonorNoDecayScope', 'all')
      # 'trunk' = honour no_decay everywhere EXCEPT the move-token decoder, so the
      # trunk keeps the freeing while the decoder's 1-D params (its norm gains,
      # biases and mt_pol_bias) go back under the group wd.
      #
      # The classic head family is NOT excluded (2026-09-12, second pass). On a
      # move-token net the decoder IS the primary policy head and the 1858-way MLP
      # head is bypassed (ceres_net.py), so headPremap/headSharedLinear feed only
      # the value/unc/mlh family and policy_head is unused: decaying them cannot
      # help policy and only costs value. The first version excluded them purely as
      # a side effect of defining the scope as "not trunk"; measured 1.9B -> 2.0B,
      # they shrank 3-7 % while value gave back 10 puzzle points.
      #
      # SUBSTRING matching, like every other family matcher in this function:
      # under torch.compile (and DDP) `model`'s parameter names carry an
      # `_orig_mod.` / `module.` prefix, so a startswith() test on bare
      # 'transformer_layer.' matches NOTHING and the flag degrades silently to
      # "nothing freed" (review 2026-09-12; the CPU check missed it because it
      # built the net uncompiled). The zero-match guards below are the backstop.
      def _hnd_policy_path(pn):
        return 'move_tokens.' in pn
      _in_scope = (lambda pn: True) if _hnd_scope == 'all' else (lambda pn: not _hnd_policy_path(pn))
      _honored = sorted(pn for pn in no_decay if pn in param_dict and param_dict[pn].requires_grad and _in_scope(pn))
      _kept = sorted(pn for pn in no_decay if pn in param_dict and param_dict[pn].requires_grad and not _in_scope(pn))
      _wd_scales = {param_dict[pn]: 0.0 for pn in _honored}
      _n_all = sum(1 for _p in model.parameters() if _p.requires_grad)
      print(f"[train] Muon honors no_decay (scope {_hnd_scope!r}): {len(_honored)} of {_n_all} params at wd 0 "
            f"({sum(param_dict[pn].numel() for pn in _honored):,} elements); "
            f"{len(_kept)} no_decay params KEPT at wd {WEIGHT_DECAY} ({sum(param_dict[pn].numel() for pn in _kept):,} elements"
            f"{'; e.g. ' + ', '.join(_kept[:4]) if _kept else ''}); decay set at wd {WEIGHT_DECAY}", flush=True)
      # Refuse silent no-ops, as every other directive in this block does.
      if not _honored:
        raise ValueError(f"MuonHonorNoDecay is on but scope {_hnd_scope!r} matched NO no_decay params "
                         f"(of {len(no_decay)}) — a name-matching bug would otherwise train as if the flag were off")
      if _hnd_scope != 'all' and not _kept:
        raise ValueError(f"MuonHonorNoDecayScope {_hnd_scope!r} kept NO params under the group wd "
                         f"— it is indistinguishable from 'all'; check the policy-path matcher")
    # Learnable 2D RoPE frequencies (rope.LearnableRope2D, 2026-09-30): ALWAYS wd scale 0,
    # independent of MuonHonorNoDecay. They are rotation rates, not weights; KataGo trains
    # them with ~zero decay, and the group wd would otherwise pull every head toward
    # "no position" (0.01 x summed LR ~ 4 % over a 25M smoke -- small, but a bias that the
    # A/B against fixed RoPE should not carry). Substring match: compiled/DDP prefixes.
    _rope_pns = sorted(pn for pn in param_dict if pn.endswith('.rope.freqs') and param_dict[pn].requires_grad)
    if _rope_pns:
      _wd_scales = dict(_wd_scales or {})
      _wd_scales.update({param_dict[pn]: 0.0 for pn in _rope_pns})
      print(f"[train] learnable RoPE: {len(_rope_pns)} freqs tables at Muon-AdamW wd 0 "
            f"({sum(param_dict[pn].numel() for pn in _rope_pns):,} elements)", flush=True)
    # WeightDecayHeads (2026-12-04): muon.py decays every tensor it owns, Muon and internal-AdamW branch alike, by
    # lr_p * group wd * wd scale per step, so the head matrices' own decay is the scale WEIGHT_DECAY_HEADS /
    # WEIGHT_DECAY (set after the no-decay scales above; the head matrices are in the decay set, never in those).
    if _wdh_names:
      if not (WEIGHT_DECAY > 0):
        raise ValueError('WeightDecayHeads under Muon is a scale on the group decay: it needs WeightDecay > 0')
      _wdh_clash = [pn for pn in _wdh_names if param_dict[pn] in (_wd_scales or {})]
      if _wdh_clash:
        raise ValueError(f'WeightDecayHeads: {_wdh_clash} already carry a weight-decay scale '
                         '(overlapping decay directives are refused rather than silently composed)')
      _wd_scales = dict(_wd_scales or {})
      _wd_scales.update({param_dict[pn]: WEIGHT_DECAY_HEADS / WEIGHT_DECAY for pn in _wdh_names})
      _wdh_muon = {id(p) for p in muon_params}
      _wdh_n_muon = sum(1 for pn in _wdh_names if id(param_dict[pn]) in _wdh_muon)
      print(f"[train] WeightDecayHeads under Muon: wd scale {WEIGHT_DECAY_HEADS / WEIGHT_DECAY:g} on {len(_wdh_names)} tensors "
            f"({_wdh_n_muon} in the Muon branch, {len(_wdh_names) - _wdh_n_muon} in the internal AdamW); "
            f"decay per step = the tensor's lr x {WEIGHT_DECAY_HEADS:g}", flush=True)
    # MuonHyperball: the Muon matrices minus the no_decay (embedding-like) set.
    _hb_params = None; _hb_ratio = 1.0
    if getattr(config, 'Opt_MuonHyperball', False):
      _nd_ids = {id(param_dict[pn]) for pn in no_decay if pn in param_dict}
      _hb_params = [p for p in muon_params if id(p) not in _nd_ids]
      _hb_ratio = float(config.Opt_HyperballRelativeLR) / LR
      print(f"[train] Muon HYPERBALL: {len(_hb_params)} of {len(muon_params)} Muon matrices on fixed-norm spheres, "
            f"relative step {config.Opt_HyperballRelativeLR} at peak (ratio {_hb_ratio:.4g} to LearningRateBase {LR}); "
            f"no weight decay on them (R = norm at first Hyperball step, kept in optimizer state)", flush=True)
    if _wdh_names and _hb_params:
      _hb_ids = {id(p) for p in _hb_params}
      if any(id(param_dict[pn]) in _hb_ids for pn in _wdh_names):
        raise ValueError('WeightDecayHeads: a head matrix is a Hyperball parameter (no weight decay there); '
                         'the two do not combine under this MuonAdamWScope')
    optimizer = Muon(lr=LR, wd=WEIGHT_DECAY, momentum=_muon_mom, adamw_betas=(config.Opt_Beta1, config.Opt_Beta2), adamw_eps=_muon_aeps, muon_params=muon_params, adamw_params=adamw_params, adamw_lr=_heads_lr, head_split_specs=_phm_specs or None, lr_ratios=_lr_ratios or None, wd_scales=_wd_scales, hyperball_params=_hb_params, hyperball_lr_ratio=_hb_ratio)
    if IS_DISTRIBUTED and bool(getattr(config, 'Opt_MuonDistributed', False)):
      # Newton-Schulz on one owner rank per matrix, updates broadcast (muon.py enable_distributed); bit-identical result
      optimizer.enable_distributed(RANK, WORLD_SIZE)
      print(f'[muon] DISTRIBUTED Newton-Schulz across {WORLD_SIZE} ranks (owner-balanced, bf16 updates broadcast)', flush=True)
    if getattr(config, 'Opt_MuonMomentum', None) is not None or getattr(config, 'Opt_MuonAdamWEps', None) is not None:
      print(f'[train] Muon decoupled: momentum={_muon_mom} (adamw beta1={config.Opt_Beta1}), adamw_eps={_muon_aeps}')
  elif config.Opt_Optimizer == 'AdEMAMix':
    optimizer = AdEMAMix(optim_groups, lr=LR, weight_decay=WEIGHT_DECAY, betas=(config.Opt_Beta1, config.Opt_Beta2, config.Opt_Beta3), alpha=config.Opt_Alpha, T_alpha_beta3= STEPS_AdEMAMix_WARMUP)
  elif config.Opt_Optimizer == 'AdamW8bit':
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(optim_groups, lr=LR, weight_decay=WEIGHT_DECAY, betas=(config.Opt_Beta1, config.Opt_Beta2))    
  else:
    raise ValueError("Unsupported optimizer: ", config.Opt_Optimizer)



 
  """
  Lambda which determines current learning rate (as a fraction of the maximum).
  """
  # Shape lives in lr_schedule.py (pure function of position, unit-tested):
  # inverse-sqrt warmup -> hold at 1.0 -> optional piecewise-linear LRKnots ->
  # final linear/cosine decay to LRMinFactor from LRBeginDecayAtFractionComplete.
  # All knot invariants (incl. warmup/floor) are enforced at config load (config.py).
  from lr_schedule import lr_factor as _lr_factor, describe as _lr_describe
  MIN_LR = config.Opt_LRMinFactor      # validated + cast in config.py (0 = full anneal to zero)
  _LR_SHAPE = config.Opt_LRDecayShape
  _LR_KNOTS = config.Opt_LRKnots
  print(_lr_describe(LR, config.Opt_NumTrainingPositions, num_warmup_positions(), config.Opt_LRBeginDecayAtFractionComplete,
                     MIN_LR, _LR_SHAPE, _LR_KNOTS), flush=True)
  from lr_schedule import rewarm_factor as _rewarm_factor
  _RW = (config.Opt_LRRewarmStartPos, config.Opt_LRRewarmPositions, config.Opt_LRRewarmMinFactor)
  if _RW[1] > 0:
    print(f'[lr-schedule] REWARM: x{_RW[2]:g} -> x1 linear over [{_RW[0]/1e6:.1f}M, {(_RW[0] + _RW[1])/1e6:.1f}M)', flush=True)

  def lr_lambda(epoch : int):
    global num_pos
    return (_lr_factor(num_pos, config.Opt_NumTrainingPositions, num_warmup_positions(),
                       config.Opt_LRBeginDecayAtFractionComplete, MIN_LR, _LR_SHAPE, _LR_KNOTS)
            * _rewarm_factor(num_pos, *_RW))

  scheduler = LambdaLR(optimizer, lr_lambda)

  state = {"model": model, "optimizer": optimizer, "num_pos" : num_pos}


  # Sample code if needed to load from a torchscript model
  if False:
    torchscript_model = torch.jit.load("/mnt/deve/cout/nets/ckpt_DGX_C_256_12_8_6_4bn_B1_2024_vl01_sf_final.ts")
    with torch.no_grad():
      for pytorch_param, torchscript_param in zip(model_nocompile.parameters(), torchscript_model.parameters()):
         pytorch_param.data.copy_(torchscript_param.data)
      # save_model(NAME, OUTPUTS_DIR, config, fabric, model_nocompile, state, "postconvert", True)
    del torchscript_model

       
  # Move model to device, then (multi-GPU only) wrap in DistributedDataParallel.
  # The optimizer above was built from these same parameter tensors; DDP does NOT
  # replace them (it only registers gradient-sync hooks), so the optimizer stays
  # valid and optimizer.step() updates the same tensors DDP fills .grad on.
  model = model.to(device)
  if config.Exec_DataType == 'BFloat16Pure':
    model = model.to(torch.bfloat16)
  DDP_STATIC_GRAPH = False   # set below when DDP is active; read by the train loop
  MANUAL_GRAD_SYNC = bool(IS_DISTRIBUTED and getattr(config, 'Opt_DDPManualGradSync', False))
  _sync_params = None
  if MANUAL_GRAD_SYNC:
    # No DDP wrapper (grad_sync.py): start every rank from rank 0's weights, then average gradients once per
    # optimizer step in the train loop. The used-parameter set may vary per step (handled by the presence mask).
    from grad_sync import broadcast_model as _gs_broadcast, all_reduce_grads as _gs_all_reduce
    _gs_broadcast(model)
    _sync_params = [p for p in model.parameters() if p.requires_grad]
    print(f'[ddp] MANUAL gradient sync: no DDP wrapper, one all-reduce per optimizer step over {len(_sync_params)} '
          f'params ({"bf16" if bool(getattr(config, "Opt_DDPBF16Compress", False)) else "fp32"} on the wire); '
          f'CERES_DDP_STATIC_GRAPH / CERES_DDP_FIND_UNUSED / DDPBucketCapMB do not apply', flush=True)
  elif IS_DISTRIBUTED:
    # Two DDP modes, chosen by the data layout:
    #
    #  * BOARDS_PER_BATCH==1 (single forward per backward): default mode with
    #    find_unused_parameters=True. CeresNet has conditionally-used heads, and an
    #    output that never reaches the loss would otherwise trip DDP's
    #    "parameter ... did not receive grad" error. Set CERES_DDP_FIND_UNUSED=0 once
    #    a config is verified to use every parameter (drops a per-step graph walk).
    #
    #  * BOARDS_PER_BATCH==4 (model() called 3-4× before ONE backward): the default
    #    reducer mishandles multiple forwards per backward ("marked ready twice").
    #    static_graph=True is the supported path for that — it also natively handles
    #    unused params and is faster, at the cost of assuming the used-parameter set
    #    is identical every iteration (true here). Auto-enabled for 4-board; force
    #    on/off with CERES_DDP_STATIC_GRAPH=1/0. static_graph and
    #    find_unused_parameters are mutually exclusive, so static_graph wins.
    _static_graph = int(os.environ.get('CERES_DDP_STATIC_GRAPH',
                                       '1' if BOARDS_PER_BATCH > 1 else '0') or 0) > 0
    DDP_STATIC_GRAPH = _static_graph
    _find_unused = (int(os.environ.get('CERES_DDP_FIND_UNUSED', '1') or 1) > 0
                    and not _static_graph)
    # Gradient bucket size. DDP coalesces gradients into buckets and fires one
    # all-reduce per bucket as it fills; PyTorch's 25 MB default is tuned for
    # fast homogeneous interconnects. On a box whose ranks are NOT all on one
    # NVLink island (e.g. two NVLink pairs bridged by PCIe), cross-island
    # traffic is latency-dominated and fewer/larger transfers win. Raise it
    # there; there is no benefit on a single fast fabric, so the default is
    # unchanged.
    _bucket_mb = float(getattr(config, 'Opt_DDPBucketCapMB', 0) or 0)
    _ddp_kwargs = {'bucket_cap_mb': _bucket_mb} if _bucket_mb > 0 else {}
    model = DDP(model, device_ids=[DDP_LOCAL_GPU], output_device=DDP_LOCAL_GPU,
                find_unused_parameters=_find_unused, gradient_as_bucket_view=True,
                static_graph=_static_graph, **_ddp_kwargs)
    # bf16 gradient compression (config Opt_DDPBF16Compress). Halves the bytes
    # on the wire by casting each bucket to bf16 for the all-reduce and back to
    # fp32 afterwards — close to a 2x win when the run is communication-bound,
    # and near-free in quality here because the gradients were produced under
    # bf16 autocast in the first place (the fp32 .grad buffers hold values that
    # already passed through bf16 matmuls). Off by default: on a fast fabric it
    # buys nothing and the cast is pure overhead.
    if bool(getattr(config, 'Opt_DDPBF16Compress', False)):
      from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as _ddp_hooks
      model.register_comm_hook(state=None, hook=_ddp_hooks.bf16_compress_hook)
      print('[ddp] bf16 gradient compression ENABLED (all-reduce payload halved)', flush=True)
    print(f"[ddp] model wrapped in DistributedDataParallel "
          f"(static_graph={_static_graph}, find_unused_parameters={_find_unused}, "
          f"bucket_cap_mb={_bucket_mb if _bucket_mb > 0 else 'default'})", flush=True)
  # Custom CeresNet methods/attributes (compute_loss, use_gtab, _last_gate_value,
  # _last_tsb_gates) are NOT exposed through the DDP wrapper — DDP only forwards
  # forward(). Route those calls through the raw module (model_nocompile shares the
  # same parameter tensors); the DDP-wrapped `model` is used only for forward() so
  # its gradient-sync hooks fire. In single-GPU mode `core is model_nocompile` too.
  core = model_nocompile

  # Possibly dump summary of model layers.
  DUMP_SUMMARY = False # *** WARNING *** Inexplicably enabling this causes much worse loses (already seen at 5mm pos).
                       # Therefore this should only be enabled to capture the summary, not to include training.
  if DUMP_SUMMARY:
    SUMMARY_DTYPE = torch.float16 # summarize as if float16 because this is the likely target inference type
    SUMMARY_COL_NAMES_TO_SHOW = ("input_size", "output_size", "num_params", "params_percent", "mult_adds", "trainable",)
    model_for_summary = model_nocompile.to(SUMMARY_DTYPE)
    model_stats = summary(model_for_summary,
                          input_data=[torch.rand((256, NUM_TOKENS_INPUT, TOTAL_INPUT_FEATURES_PER_SQUARE), dtype=SUMMARY_DTYPE, device=model_for_summary.device),
                                      torch.rand((256, NUM_TOKENS_INPUT, 4), dtype=SUMMARY_DTYPE, device=model_for_summary.device)],
                          dtypes=(SUMMARY_DTYPE, SUMMARY_DTYPE),
                          verbose=2, col_names = SUMMARY_COL_NAMES_TO_SHOW)
    print(model_stats)
    exit(0) # See warning comment above.

  batch_size_forward = config.Opt_BatchSizeForwardPass

  def worker_init_fn(worker_id):
    dataset.set_worker_id(worker_id)
    # numpy reseedes IKKE av PyTorch ved fork (kun torch og random) — uten dette
    # deler alle workers paa en rank identisk np.random-state (bugfunn 2026-08-28).
    np.random.seed((torch.initial_seed() + worker_id) % (2**31))

  # Use two concurrent dataset workers (if more than one training data file is available).
  # Override via CERES_NUM_DATASET_WORKERS env var — useful when DataLoader CPU work
  # (zstd decompression + TPG parsing) is the bottleneck. Note: V3 aux features are baked
  # into the TPG record and read directly, so CERES_AUX_FEATURES_PER_SQUARE adds no recompute.
  # (The old count_zst_files here was a write-only dead variable that fully
  # listed every root at startup — deleted, review 2026-08-21 finding 13.)
  _DEFAULT_NUM_DATASET_WORKERS = 0 if sys.platform.startswith("win") else 1
  NUM_DATASET_WORKERS = int(os.environ.get('CERES_NUM_DATASET_WORKERS', _DEFAULT_NUM_DATASET_WORKERS))
  if NUM_DATASET_WORKERS != _DEFAULT_NUM_DATASET_WORKERS:
    print(f'[train] NUM_DATASET_WORKERS override: {_DEFAULT_NUM_DATASET_WORKERS} -> {NUM_DATASET_WORKERS} (via CERES_NUM_DATASET_WORKERS)')
  PREFETCH_FACTOR = None if NUM_DATASET_WORKERS == 0 else int(os.environ.get('CERES_PREFETCH_FACTOR', '4') or 4)  # to keep GPU busy
 
  # world_size/rank come from torchrun (single-GPU: 1 and 0). Each rank reads a
  # disjoint file-shard (tpg_dataset slices files by rank/world_size) and a
  # 1/world_size slice of the GLOBAL forward batch, so the effective optimization
  # batch — and therefore the LR schedule — is identical to a single-GPU run.
  # Requires batch_size_forward divisible by world_size and >= world_size files.
  world_size = WORLD_SIZE
  rank = RANK
  assert batch_size_forward % world_size == 0,       (f'BatchSizeForwardPass ({batch_size_forward}) must be divisible by world_size '
       f'({world_size}) — floor-division would silently shrink the effective batch '
       f'below what the config claims (documented requirement above; bugfunn 2026-08-28)')
  # Per-stream file-mirror override (default: both streams inherit the global
  # CERES_FILE_MIRROR_AUG). E.g. mirror only the puzzle secondary in a mixed run:
  #   CERES_FILE_MIRROR_AUG_PRIMARY=0 CERES_FILE_MIRROR_AUG_SECONDARY=0.5
  def _opt_env_float0(name):
    v = os.environ.get(name)
    return float(v) if v not in (None, '') else None
  _MIRROR_PRIMARY = _opt_env_float0('CERES_FILE_MIRROR_AUG_PRIMARY')
  _MIRROR_SECONDARY = _opt_env_float0('CERES_FILE_MIRROR_AUG_SECONDARY')

  # DATA-STREAM RESUME (see helpers above): exact continuation of every corpus.
  _ds_resume = None
  _resume_ckpt = getattr(config, 'Opt_CheckpointResumeFromFileName', None)
  if _resume_ckpt and not bool(getattr(config, 'Data_ResumeDataStream', True)):
    # Deliberate stream restart: the loaders start at 0, but the checkpoint's state is still carried forward so corpora
    # this segment does not read (parked) keep their position (review 2026-10-02).
    _ds_parked = _ds_load_state(_resume_ckpt)
    if _ds_parked is not None:
      _DS_CARRY.update(_ds_parked.get('corpora', {}))
      if IS_MASTER:
        print(f'[datastream] ResumeDataStream false: loaders restart at 0; state of {len(_DS_CARRY)} corpus/corpora carried '
              f'forward for parked roots', flush=True)
  if _resume_ckpt and bool(getattr(config, 'Data_ResumeDataStream', True)):
    _ds_resume = _ds_load_state(_resume_ckpt)
    if _ds_resume is None:
      print(f'[datastream] WARNING: no {_resume_ckpt}.datastream.json next to the checkpoint (written by trainers from '
            f'2026-09-09 on) -> the shard streams RESTART at index 0 (legacy behaviour; set NumTPGFilesToSkipAfterShuffle '
            f'manually, single-rank only)', flush=True)
    else:
      from tpg_dataset import _RUN_SHUFFLE_SEED as _seed_now
      if int(_ds_resume.get('shuffle_seed', -1)) != int(_seed_now):
        raise ValueError(f'ResumeDataStream: the checkpoint was written under ShuffleSeed {_ds_resume.get("shuffle_seed")} but this run '
                         f'uses {_seed_now}; the consumed-shard set only means something under the same seed. Set the same '
                         f'ShuffleSeed, or ResumeDataStream: false to restart the stream deliberately.')
      if int(getattr(config, 'Data_NumTPGFilesToSkipAfterShuffle', 0) or 0) > 0:
        raise ValueError('ResumeDataStream (automatic, from the checkpoint) and NumTPGFilesToSkipAfterShuffle (manual) are mutually exclusive')
      if IS_MASTER:
        for _r, _m in _ds_resume['corpora'].items():
          print(f'[datastream] resume {_r}: {len(_m["done"])} shard(s) consumed, {len(_m["in_progress"])} in progress -> '
                f'excluded / fast-forwarded', flush=True)
      _DS_CARRY.update(_ds_resume.get('corpora', {}))   # roots this segment does not read are written back unchanged
  def _ds_args(root):
    if not _ds_resume:
      return {}
    _m = _ds_resume['corpora'].get(root)
    if _m is None:
      # Root-string drift (review 2026-10-02): the same corpus spelled differently (trailing slash, other separator
      # order) would silently restart at shard 0 while the old entry rides along as 'parked'. Refuse it.
      def _norm(r):
        return sorted(os.path.normpath(x.strip()) for x in str(r).split(';') if x.strip())
      _twins = [r for r in _ds_resume['corpora'] if _norm(r) == _norm(root) or set(_norm(r)) & set(_norm(root))]
      if _twins:
        raise ValueError(f'ResumeDataStream: corpus {root!r} has no state under that exact string, but the checkpoint has '
                         f'state for {_twins} (same directory spelled differently, or overlapping roots). Use the exact '
                         f'string from the checkpoint, or ResumeDataStream: false to restart deliberately.')
      if IS_MASTER:
        print(f'[datastream] WARNING: corpus {root} has no state in the checkpoint (new corpus?) -> starts at shard 0', flush=True)
      return {}
    return {'exclude_files': set(_m['done']), 'start_offsets': dict(_m['in_progress'])}
  # Primary source: TPG shards (default) or direct LC0 v6 .gz chunks
  # (Data config "SourceType": "DirectFromV6" — zero-storage path for
  # training straight from pre-rescored LC0 data; see v6_dataset.py).
  _IS_V6_SOURCE = str(getattr(config, 'Data_SourceType', '') or '') == 'DirectFromV6'
  if _IS_V6_SOURCE:
    # q-deviation targets are not stored in v6 records; the loader derives them per game
    # (forward min/max of best_q, as the TPG generator does). Without V6QDeviationTargets
    # the old behaviour holds: a nonzero loss weight would train toward targets the run
    # did not opt into, so the loss is scaled to 0.
    # LossQDeviationMultiplier also decides whether the heads EXIST, so a resume
    # from a checkpoint that has them must keep it > 0: the heads stay built and in
    # the forward (state dict and optimizer state match), but their loss is scaled
    # to 0 — they receive zero gradient on this source.
    if float(getattr(config, 'Opt_LossQDeviationMultiplier', 0) or 0) > 0 and getattr(config, 'Data_V6QDeviationTargets', False):
      print('[train] DirectFromV6: q-deviation targets computed per game by the loader (V6QDeviationTargets) — '
            'q-deviation loss ACTIVE', flush=True)
    elif float(getattr(config, 'Opt_LossQDeviationMultiplier', 0) or 0) > 0:
      core.q_deviation_loss_scale = 0.0
      print('[train] DirectFromV6: q-deviation heads kept (checkpoint compatibility) '
            'but their loss is scaled to 0 (data config V6QDeviationTargets is off)', flush=True)
    elif getattr(config, 'Data_V6QDeviationTargets', False):
      print('[train] WARNING: V6QDeviationTargets is on but LossQDeviationMultiplier is 0 — the net has no '
            'q-deviation heads, the targets are unused', flush=True)
    from v6_dataset import V6ChunkDataset
    if getattr(config, 'Data_NumTPGFilesToSkipAfterShuffle', 0):
      raise ValueError('NumTPGFilesToSkipAfterShuffle is only implemented for the TPG loader (silent no-op refused on V6)')
    primary_dataset = V6ChunkDataset(TPG_TRAIN_DIR, batch_size_forward // world_size,
                                     config.Data_WDLLabelSmoothing,
                                     rank, world_size, NUM_DATASET_WORKERS,
                                     BOARDS_PER_BATCH, config.Data_NumTPGFilesToSkip,
                                     config.Exec_TestFlag,
                                     file_mirror_prob=_MIRROR_PRIMARY,
                                     skip_count=getattr(config, 'Data_V6SkipCount', None),
                                     sample_slots=getattr(config, 'Data_V6SampleSlots', None),
                                     shuffle_pool=getattr(config, 'Data_V6ShufflePool', None),
                                     stream_pool=getattr(config, 'Data_V6StreamPool', None),
                                     max_resultq_delta=getattr(config, 'Data_V6MaxResultQDelta', None),
                                     **_ds_args(TPG_TRAIN_DIR))   # chunk-level datastream resume (v6_dataset, 2026-10-02)
  else:
    primary_dataset = TPGDataset(TPG_TRAIN_DIR, batch_size_forward // world_size, config.Data_WDLLabelSmoothing,
                                 rank, world_size, NUM_DATASET_WORKERS,
                                 BOARDS_PER_BATCH, config.Data_NumTPGFilesToSkip, config.Exec_TestFlag,
                                 file_mirror_prob=_MIRROR_PRIMARY,
                                 num_files_to_skip_after_shuffle=getattr(config, 'Data_NumTPGFilesToSkipAfterShuffle', 0),
                                 square_bytes_unsigned=getattr(config, 'Data_SquareBytesUnsigned', False),
                                 **_ds_args(TPG_TRAIN_DIR))

  # Optional secondary corpus (e.g. puzzle TPG mixed with T80 self-play).
  # Triggered when both Data_TrainingFilesDirectory2 is set AND Data_RatioSet1ToSet2 > 0.
  secondary_dataset = None
  if (getattr(config, 'Data_TrainingFilesDirectory2', None)
      and int(getattr(config, 'Data_RatioSet1ToSet2', 0) or 0) > 0):
    # Secondary corpus may use a different shard record format than the primary
    # (e.g. V3 1.6B-position primary + V2 survival-labeled secondary):
    # CERES_TPG_SQUARE_BYTES2 overrides for the secondary only (default = primary's).
    _sec_square_bytes = os.environ.get('CERES_TPG_SQUARE_BYTES2')
    _sec_square_bytes = int(_sec_square_bytes) if _sec_square_bytes not in (None, '') else None
    if _sec_square_bytes is not None:
      print(f'[mixed-dataset] secondary shard format override: {_sec_square_bytes} bytes/square')
    # Strict sidecar mode ('required'/=1) is an assertion about the PRIMARY corpus;
    # a sidecar-less secondary (e.g. puzzle TPG) is intended, so demote it to 'auto'
    # there instead of dying on its first batch. Secondaries WITH sidecars still
    # supply survival targets under 'auto'.
    _sec_sidecar_mode = 'auto' if TPG_TARGET_SIDECAR_MODE == 'required' else None
    secondary_dataset = TPGDataset(config.Data_TrainingFilesDirectory2,
                                   batch_size_forward // world_size,
                                   config.Data_WDLLabelSmoothing,
                                   rank, world_size, NUM_DATASET_WORKERS,
                                   BOARDS_PER_BATCH, 0, config.Exec_TestFlag,
                                   square_bytes=_sec_square_bytes,
                                   sidecar_mode=_sec_sidecar_mode,
                                   # Runde-3: samme demotering for v7x som for survival —
                                   # 'required' er en paastand om PRIMAEREN; en sidecar-loes
                                   # puzzle-sekundaer skal ikke drepe kjoeringen.
                                   v7x_mode='auto' if os.environ.get('CERES_TPG_V7X_SIDECAR', '0') in ('1', 'required') else None,
                                   file_mirror_prob=_MIRROR_SECONDARY,
                                   square_bytes_unsigned=getattr(config, 'Data_SquareBytesUnsigned', False),
                                   **_ds_args(config.Data_TrainingFilesDirectory2))
    print(f'[mixed-dataset] primary={TPG_TRAIN_DIR}')
    print(f'[mixed-dataset] secondary={config.Data_TrainingFilesDirectory2}')
    print(f'[mixed-dataset] ratio = {config.Data_RatioSet1ToSet2}:1 (primary:secondary batches)')

  # Per-stream loss routing: optional loss-weight OVERRIDES applied only to batches
  # from the SECONDARY corpus (tagged by TPGMixedDataset). Unset = secondary batches
  # use the same weights as primary (legacy behavior). Example: a puzzle secondary
  # whose degenerate value labels must not reach the value heads:
  #   CERES_SECONDARY_LOSS_VALUE_MULT=0 CERES_SECONDARY_LOSS_VALUE2_MULT=0 CERES_SECONDARY_LOSS_AUX_MULT=0
  def _opt_env_float(name):
    v = os.environ.get(name)
    return float(v) if v not in (None, '') else None
  SECONDARY_POLICY_MULT    = _opt_env_float('CERES_SECONDARY_LOSS_POLICY_MULT')
  SECONDARY_VALUE_MULT     = _opt_env_float('CERES_SECONDARY_LOSS_VALUE_MULT')
  SECONDARY_VALUE2_MULT    = _opt_env_float('CERES_SECONDARY_LOSS_VALUE2_MULT')
  SECONDARY_AUX_MULT       = _opt_env_float('CERES_SECONDARY_LOSS_AUX_MULT')       # unc + qdev + unc_policy + mlh together
  SECONDARY_PLACEMENT_MULT = _opt_env_float('CERES_SECONDARY_LOSS_PLACEMENT_MULT')
  SECONDARY_SURVIVAL_MULT  = _opt_env_float('CERES_SECONDARY_LOSS_SURVIVAL_MULT')
  SECONDARY_STVALUE_MULT   = _opt_env_float('CERES_SECONDARY_LOSS_STVALUE_MULT')

  # Single source of truth: attr name on `core` -> override value. Save/apply/restore
  # all iterate this dict, so adding a weight cannot desynchronize the three steps.
  SECONDARY_WEIGHT_OVERRIDES = {}
  if SECONDARY_POLICY_MULT    is not None: SECONDARY_WEIGHT_OVERRIDES['policy_loss_weight']  = SECONDARY_POLICY_MULT
  if SECONDARY_VALUE_MULT     is not None: SECONDARY_WEIGHT_OVERRIDES['value_loss_weight']   = SECONDARY_VALUE_MULT
  # HL-Gauss trains on the same value labels, so it must follow the value
  # override (scaled by its own base weight — the MULT is a multiplier here):
  # otherwise a "value-off" secondary stream still leaks its degenerate value
  # labels into the trunk through the hlg head.
  if SECONDARY_VALUE_MULT is not None and float(getattr(config, 'Opt_HLGaussWeight', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['hlg_weight'] = SECONDARY_VALUE_MULT * float(config.Opt_HLGaussWeight)
  # Optimistic-policy is policy-family: follow the policy override, same scaled-
  # multiplier convention as hlg above.
  if SECONDARY_POLICY_MULT is not None and float(getattr(config, 'Opt_OptimisticPolicyWeight', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['opt_policy_weight'] = SECONDARY_POLICY_MULT * float(config.Opt_OptimisticPolicyWeight)
  # Soft-policy is policy-family too (same gap existed for it since the s5 era;
  # closed here for consistency with the hlg/opt review fixes). Base weight may
  # come from env fallback, so read the resolved value off the core module.
  if SECONDARY_POLICY_MULT is not None and float(getattr(core, 'soft_policy_weight', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['soft_policy_weight'] = SECONDARY_POLICY_MULT * float(core.soft_policy_weight)
  # The move-token soft-policy readout is policy-family as well (same scaled-multiplier convention).
  if SECONDARY_POLICY_MULT is not None and float(getattr(core, 'mt_spol_w', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['mt_spol_w'] = SECONDARY_POLICY_MULT * float(core.mt_spol_w)
  if SECONDARY_POLICY_MULT is not None and float(getattr(core, 'mt_opol_w', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['mt_opol_w'] = SECONDARY_POLICY_MULT * float(core.mt_opol_w)
  if SECONDARY_VALUE2_MULT    is not None: SECONDARY_WEIGHT_OVERRIDES['value2_loss_weight']  = SECONDARY_VALUE2_MULT
  # Runde-3 (2026-08-29): value_rank er value-familie, policy_margin/refiner-
  # deep-sup er policy-familie, dp_surv foelger survival-multen — alle lakk
  # forbi rutingen (samme klasse som hlg/opt/sp-tettingene over).
  if SECONDARY_VALUE_MULT is not None and float(getattr(core, 'value_rank_weight', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['value_rank_weight'] = SECONDARY_VALUE_MULT * float(core.value_rank_weight)
  if SECONDARY_POLICY_MULT is not None and float(getattr(core, 'policy_margin_weight', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['policy_margin_weight'] = SECONDARY_POLICY_MULT * float(core.policy_margin_weight)
  if SECONDARY_POLICY_MULT is not None and float(getattr(core, 'refiner_deep_sup_weight', 0) or 0) > 0:
    SECONDARY_WEIGHT_OVERRIDES['refiner_deep_sup_weight'] = SECONDARY_POLICY_MULT * float(core.refiner_deep_sup_weight)
  if SECONDARY_AUX_MULT is not None:
    for _aux_attr in ('unc_loss_weight', 'q_deviation_loss_weight', 'uncertainty_policy_weight', 'moves_left_loss_weight'):
      SECONDARY_WEIGHT_OVERRIDES[_aux_attr] = SECONDARY_AUX_MULT
  if SECONDARY_PLACEMENT_MULT is not None: SECONDARY_WEIGHT_OVERRIDES['placement_value_weight'] = SECONDARY_PLACEMENT_MULT
  if SECONDARY_SURVIVAL_MULT  is not None:
    SECONDARY_WEIGHT_OVERRIDES['survival_target_weight'] = SECONDARY_SURVIVAL_MULT
    if float(getattr(core, 'dp_surv_weight', 0) or 0) > 0:
      SECONDARY_WEIGHT_OVERRIDES['dp_surv_weight'] = SECONDARY_SURVIVAL_MULT * float(core.dp_surv_weight)
  if SECONDARY_STVALUE_MULT   is not None: SECONDARY_WEIGHT_OVERRIDES['stvalue_weight'] = SECONDARY_STVALUE_MULT

  if SECONDARY_WEIGHT_OVERRIDES:
    # Fail loudly on configurations where routing would be a silent no-op.
    if secondary_dataset is None:
      raise ValueError('CERES_SECONDARY_LOSS_*_MULT set but no secondary corpus is configured '
                       '(needs TrainingFilesDirectory2 and RatioSet1ToSet2 > 0)')
    if BOARDS_PER_BATCH != 1:
      raise NotImplementedError('per-stream loss routing (CERES_SECONDARY_LOSS_*_MULT) is only implemented for '
                                'BOARDS_PER_BATCH==1; the 4-board action path would silently ignore it')
    if SECONDARY_WEIGHT_OVERRIDES.get('placement_value_weight', 0) > 0 and core.placement_value_weight == 0:
      raise ValueError('CERES_SECONDARY_LOSS_PLACEMENT_MULT > 0 requires the placement head to be enabled '
                       '(CERES_PLACEMENT_VALUE_WEIGHT > 0), otherwise the head does not exist and the '
                       'override is a silent no-op')
    print(f'[mixed-dataset] SECONDARY loss overrides: {SECONDARY_WEIGHT_OVERRIDES} (heads not listed inherit primary weights)')

  # Mirror-consistency value regularizer (CERES_VALUE_MIRROR_CONS_WEIGHT, default
  # 0 = off): label-free variance reduction on value1. A fixed-size subset of each
  # batch (castling-rights-free records only — the file-mirror-aug eligibility
  # rule) is mirrored a<->h and forwarded again; a symmetric KL between the two
  # value distributions penalizes self-disagreement on positions that are exactly
  # value-symmetric. Subset size is FIXED (frac * batch, resampled with
  # replacement if few eligible) so torch.compile sees one extra static shape.
  # BOARDS_PER_BATCH==1 path only. Adds no parameters; export graph unchanged.
  # Config-first, env-fallback (see config.py note).
  # Runde-4: eksplisitt config-0 SKAL vinne over en eksportert env-var
  # (kontrollarm-fellen); kun fravaerende/None config faller til env.
  _mcw_cfg = getattr(config, 'Opt_MirrorConsWeight', None)
  MIRROR_CONS_WEIGHT = (float(_mcw_cfg) if _mcw_cfg is not None
                        else float(os.environ.get('CERES_VALUE_MIRROR_CONS_WEIGHT', '0') or 0))
  MIRROR_CONS_FRAC = (float(getattr(config, 'Opt_MirrorConsFraction', 0) or 0)
                      or float(os.environ.get('CERES_VALUE_MIRROR_CONS_FRAC', '0.25') or 0.25))
  _cfg_focal = float(getattr(config, 'Opt_ValueFocalGamma', 0) or 0)
  if _cfg_focal > 0:
    import losses as _losses_module
    # Re-assert the focal/provenance mutual exclusion here: the import-time
    # assert in losses.py only sees the env var, and this config path would
    # otherwise silently drop value1 provenance weighting.
    assert _losses_module.VALUE_PROV_WEIGHTS is None or _losses_module.VALUE_PROV_SCOPE == 'value2', \
      'ValueFocalGamma (config) and value1-scope provenance weighting are mutually exclusive'
    _losses_module.VALUE_FOCAL_GAMMA = _cfg_focal
    print(f'[train] value1 FOCAL gamma set from config: {_cfg_focal}')
  _mirror_perm64_t = None
  # Hysteresis controller state (see config.py): mode starts ACTIVE; smoothed
  # level tracks the term with momentum 0.98 (~50-batch horizon).
  MIRROR_PROBE_STEPS = int(getattr(config, 'Opt_MirrorConsProbeSteps', 0) or 0)
  MIRROR_AUTO_LOW = float(getattr(config, 'Opt_MirrorConsAutoLow', 0.0015))   # runde-4: fallback = config-default
  MIRROR_AUTO_HIGH = float(getattr(config, 'Opt_MirrorConsAutoHigh', 0.003))
  _mirror_active = True
  _mirror_level = None
  _mirror_step = 0
  if MIRROR_CONS_WEIGHT > 0:
    # HOTFIX 2026-08-30: latch-vakten fra runde 4 var (a) UGATET — den drepte
    # ogsaa kjoeringer med mekanismen helt AV, og (b) brukte streng ulikhet som
    # config-defaultene selv (0.0015 = 0.003/2) ligger noeyaktig PAA. Analysen:
    # reaktivering blender nivaaet til ~raw/2 der raw > HIGH strengt, saa
    # LOW == HIGH/2 overlever marginalt — <= er riktig grense. Vakten hoerer
    # naturligvis KUN hjemme naar termostaten faktisk er armert.
    assert MIRROR_AUTO_LOW <= MIRROR_AUTO_HIGH / 2,         f'MirrorConsAutoLow ({MIRROR_AUTO_LOW}) maa vaere <= AutoHigh/2 ({MIRROR_AUTO_HIGH/2}) — hysterese-latch-fellen'
    if BOARDS_PER_BATCH != 1:
      raise NotImplementedError('CERES_VALUE_MIRROR_CONS_WEIGHT is only implemented for BOARDS_PER_BATCH==1')
    if WORLD_SIZE > 1:
      # Three separate blockers, all measured/analysed 2026-08-17 — a future
      # multi-GPU port has to clear every one, not just the first:
      #  1. The second forward through the DDP-wrapped model needs
      #     static_graph=True (the default reducer dies with "marked ready
      #     twice" on two forwards per backward).
      #  2. Whether the term runs at all is DATA-dependent per rank
      #     (_elig.numel() > 0 below), so ranks can disagree and desync into a
      #     hang; the decision would need an all-reduce (MIN) first.
      #  3. static_graph also requires a constant per-iteration graph, which
      #     the probe/hysteresis mode (MirrorConsProbeSteps, running the term
      #     only every Nth step) violates — under DDP the term must run every
      #     step or never, i.e. the thermostat that makes it cheap has to go.
      raise NotImplementedError(
        'CERES_VALUE_MIRROR_CONS_WEIGHT is single-GPU only: the second forward through the '
        'DDP-wrapped model needs static_graph, the run/skip decision is rank-divergent, and '
        'probe mode breaks static_graph\'s constant-graph requirement (see comment above)')
    import tpg_dataset as _tpgds
    _tpgds._ensure_mirror_tables()
    _mirror_perm64_t = torch.tensor(_tpgds._MIRROR_PERM64, dtype=torch.long)
    print(f'[train] VALUE MIRROR-CONSISTENCY enabled: w={MIRROR_CONS_WEIGHT}, frac={MIRROR_CONS_FRAC} '
          f'(castling-rights records exempt; value1 sym-KL)')

  # Hard-position replay buffer (config: HardReplayBufferSize/Fraction/MaxReuse/
  # MinKL/ReuseTarget/StartFraction —
  # see config.py). Flow per primary batch: (1) BEFORE forward, replace a fixed
  # number of rows with sampled buffer entries; (2) after the loss, measure
  # per-sample value1-KL on the NON-replayed rows and push the hardest ones
  # (top inject-count) into the buffer; (3) evict entries after MaxReuse
  # replays (plus FIFO when full). Secondary-stream batches are untouched.
  HARD_REPLAY_SIZE = int(getattr(config, 'Opt_HardReplayBufferSize', 0) or 0)
  HARD_REPLAY_FRAC = float(getattr(config, 'Opt_HardReplayFraction', 0.125))
  HARD_REPLAY_MAX_REUSE = int(getattr(config, 'Opt_HardReplayMaxReuse', 8))
  # Consecutive signature-mismatched draws before an entry is dropped. Named
  # rather than inline so it is not read as tied to MaxReuse (whose default
  # is also 8). Without it, entries whose signature never matches are
  # unreachable by BOTH eviction paths and accumulate until injection decays.
  HARD_REPLAY_MISS_LIMIT = 8
  # Absolute admission floor / reuse CAP / start delay (all see config.py).
  # All default to 0 = legacy relative top-k with fixed injection from step 0.
  HARD_REPLAY_MIN_KL = float(getattr(config, 'Opt_HardReplayMinKL', 0.0) or 0.0)
  HARD_REPLAY_REUSE_TARGET = float(getattr(config, 'Opt_HardReplayReuseTarget', 0.0) or 0.0)
  HARD_REPLAY_START_FRAC = float(getattr(config, 'Opt_HardReplayStartFraction', 0.0) or 0.0)
  # NO `or default` on any of these: it maps an EXPLICIT 0 (and '' / false on
  # the selector) back to the default before the validators can reject it —
  # the silent-arm-switch the validators exist to prevent. config.py already
  # guarantees the attributes exist with None-checked defaults.
  HARD_REPLAY_SELECTOR = str(getattr(config, 'Opt_HardReplaySelector', 'valuekl'))
  HARD_REPLAY_TOPN = int(getattr(config, 'Opt_HardReplayTopN', 3))
  HARD_REPLAY_TN_PBEST = float(getattr(config, 'Opt_HardReplayTopNPBest', 0.5))
  HARD_REPLAY_TN_MINABSQ = float(getattr(config, 'Opt_HardReplayTopNMinAbsQ', 0.4))
  HARD_REPLAY_TN_EXIT = float(getattr(config, 'Opt_HardReplayTopNExitMargin', 0.5))
  HARD_REPLAY_TN_KEYS = bool(getattr(config, 'Opt_HardReplayTopNKeysPresent', False))
  # EMAs of rows actually ADMITTED / INJECTED per micro-step. Injection is sized
  # from the intake EMA so reuse tends to the target; both are also the only
  # honest basis for the realised-reuse metric (a smoothed numerator over a raw
  # per-step denominator reads 64x high on a low-admission step). Per-rank and
  # local: no collectives, exactly like the buffer itself.
  _hr_intake_ema = None
  _hr_inject_ema = 0.0
  _hr_displaced_total = 0   # cumulative injected rows this rank (reporting only)
  _hard_replay_buf = []   # {'rows':…, 'uses': int, 'kl': float, 'miss': int, 'sig':…}
  if HARD_REPLAY_SIZE == 0 and (HARD_REPLAY_MIN_KL > 0 or HARD_REPLAY_REUSE_TARGET > 0
                                or HARD_REPLAY_START_FRAC > 0
                                or HARD_REPLAY_SELECTOR != 'valuekl'
                                or HARD_REPLAY_TN_KEYS):
    # Every validator and the banner live inside the SIZE>0 block, so without
    # this a control-shaped config carrying treatment knobs would run silently
    # as a plain control while presenting as a treatment arm.
    raise ValueError('HardReplayMinKL/ReuseTarget/StartFraction are set but '
                     'HardReplayBufferSize is 0 — replay is OFF. Remove the knobs '
                     'or set a buffer size.')
  if HARD_REPLAY_SIZE > 0:
    if BOARDS_PER_BATCH != 1:
      raise NotImplementedError('HardReplayBufferSize > 0 is only implemented for BOARDS_PER_BATCH==1')
    # Mean reuse is EXACTLY injected/admitted by flow conservation (every
    # injection increments one entry's 'uses'); MaxReuse does not reduce it and
    # buffer size cancels. ReuseTarget is therefore a CAP that binds only while
    # admissions are scarce — early on, when many rows clear the floor, realised
    # reuse is lower and variety is higher, which is the behaviour we want.
    if not (0.0 < HARD_REPLAY_FRAC <= 1.0):
      raise ValueError(f'HardReplayFraction must be in (0,1]; got {HARD_REPLAY_FRAC}. '
                       f'0 fills the buffer and never injects; >1 raises a shape error at the '
                       f'first injection.')
    if HARD_REPLAY_MIN_KL < 0 or not (0.0 <= HARD_REPLAY_START_FRAC < 1.0):
      raise ValueError(f'HardReplayMinKL must be >=0 (got {HARD_REPLAY_MIN_KL}) and '
                       f'HardReplayStartFraction in [0,1) (got {HARD_REPLAY_START_FRAC}).')
    if HARD_REPLAY_SELECTOR not in ('valuekl', 'topn'):
      raise ValueError(f'HardReplaySelector must be "valuekl" or "topn", got '
                       f'{HARD_REPLAY_SELECTOR!r} (typo/empty value would silently change the arm).')
    if HARD_REPLAY_SELECTOR == 'topn':
      if not (1 <= HARD_REPLAY_TOPN <= 10 and 0.0 < HARD_REPLAY_TN_PBEST < 1.0
              and 0.0 <= HARD_REPLAY_TN_MINABSQ < 1.0 and HARD_REPLAY_TN_EXIT >= 0.0):
        raise ValueError(f'topn selector knobs out of range: N={HARD_REPLAY_TOPN}, '
                         f'PBest={HARD_REPLAY_TN_PBEST}, MinAbsQ={HARD_REPLAY_TN_MINABSQ}, '
                         f'ExitMargin={HARD_REPLAY_TN_EXIT}')
      if HARD_REPLAY_MIN_KL > 0:
        raise ValueError('HardReplayMinKL is INERT under the topn selector (admission floor is '
                         'the margin at 0, exit at -ExitMargin). Remove it so the run log '
                         'cannot mislabel the arm.')
    if HARD_REPLAY_SELECTOR == 'valuekl' and HARD_REPLAY_TN_KEYS:
      raise ValueError('HardReplayTopN* knobs are set but HardReplaySelector is "valuekl" — '
                       'they would be silently inert and the A/B result would be attributed '
                       'to a topn treatment that never ran. Set the selector or remove them.')
    if (HARD_REPLAY_REUSE_TARGET > 0 and HARD_REPLAY_MIN_KL <= 0
        and HARD_REPLAY_SELECTOR == 'valuekl'):
      raise ValueError(
        'HardReplayReuseTarget > 0 requires HardReplayMinKL > 0 under the valuekl selector: '
        'with the legacy relative top-k intake, admissions always equal the injection quota, '
        'so realised reuse is pinned at ~1 and the configured target is a silent no-op. '
        '(The topn selector has an intrinsic absolute criterion and is exempt.)')
    if HARD_REPLAY_REUSE_TARGET > 0 and HARD_REPLAY_MAX_REUSE <= HARD_REPLAY_REUSE_TARGET:
      raise ValueError(
        f'HardReplayMaxReuse ({HARD_REPLAY_MAX_REUSE}) must be STRICTLY GREATER than '
        f'HardReplayReuseTarget ({HARD_REPLAY_REUSE_TARGET}): at equality buffer occupancy is '
        f'a neutral random walk; below it the buffer starves and injection silently falls '
        f'under HardReplayFraction. Use e.g. MaxReuse = 3x the target.')
    print(f'[train] HARD-REPLAY enabled: size={HARD_REPLAY_SIZE}, '
          f'selector={HARD_REPLAY_SELECTOR}'
          + (f' (N={HARD_REPLAY_TOPN}, pbest>{HARD_REPLAY_TN_PBEST}, '
             f'|W-L|>{HARD_REPLAY_TN_MINABSQ}, exit_margin={HARD_REPLAY_TN_EXIT})'
             if HARD_REPLAY_SELECTOR == 'topn' else
             f', min_kl={HARD_REPLAY_MIN_KL or "off (relative top-k)"}') +
          f', inject_cap={HARD_REPLAY_FRAC}, max_reuse={HARD_REPLAY_MAX_REUSE}, '
          f'reuse_target={HARD_REPLAY_REUSE_TARGET or "off (fixed injection)"}, '
          f'start_fraction={HARD_REPLAY_START_FRAC}')
    if WORLD_SIZE > 1:
      # DDP: the buffer is deliberately PER RANK, and that is the correct
      # semantics rather than a compromise — each rank owns a disjoint slice of
      # the corpus (see tpg_dataset partitioning), so its hard positions are its
      # own. Nothing here is collective: harvesting reads that rank's own loss
      # tensors, injection replaces rows in the batch BEFORE the forward, and
      # the batch shape the reducer sees is unchanged. Ranks may inject
      # different row counts without desyncing, because no rank enters a
      # collective the others skip.
      #
      # Two consequences for a config ported from a single-GPU recipe:
      #   * size is per rank, so N ranks hold N x HardReplayBufferSize in total
      #   * the fraction applies to the per-rank batch, so each rank churns its
      #     buffer faster while seeing fewer positions
      print(f'[train] HARD-REPLAY under DDP: buffer is per-rank ({WORLD_SIZE} x '
            f'{HARD_REPLAY_SIZE} total), fed from each rank own shard slice; ' 
            f'no collectives involved. Divide the size by {WORLD_SIZE} to match a '
            f'single-GPU recipe.', flush=True)

  # Policy/value gradient-conflict probe (config: GradConflictProbeSteps — see config.py).
  # Differentiates the two loss families separately every N optimizer steps and reports
  # the angle between their gradients on the parameters they SHARE. Head-private params
  # are excluded by construction: the value head receives no policy gradient and vice
  # versa, so a cosine over them would be undefined noise. The three groups that ARE
  # shared are reported separately because they answer different questions —
  # headfront is the shared bottleneck the private-value-head work is about, trunk is
  # the one no head-side change can fix.
  GC_PROBE_STEPS = int(getattr(config, 'Opt_GradConflictProbeSteps', 0) or 0)
  _gc_groups = {}
  _gc_opt_steps = 0
  if GC_PROBE_STEPS > 0:
    if WORLD_SIZE > 1:
      raise NotImplementedError('GradConflictProbeSteps > 0 is single-GPU only: the extra '
                                'per-family backward passes desync DDP\'s gradient reducer')
    if config.Opt_PyTorchCompileMode is not None:
      raise ValueError('GradConflictProbeSteps > 0 requires PyTorchCompileMode null: compiled '
                       'autograd rejects the retained graph the probe needs. To measure a '
                       'compiled production run, resume its checkpoint uncompiled for a few '
                       'million positions with the probe on.')
    for _n, _p in model_nocompile.named_parameters():
      if not _p.requires_grad:
        continue
      if 'transformer_layer' in _n:
        _gc_groups.setdefault('trunk', []).append((_n, _p))
      elif 'headPremap' in _n or 'headSharedLinear' in _n:
        _gc_groups.setdefault('headfront', []).append((_n, _p))
      elif 'embedding' in _n:
        _gc_groups.setdefault('emb', []).append((_n, _p))
    _gc_order = [g for g in ('trunk', 'headfront', 'emb') if g in _gc_groups]
    _gc_params = [p for g in _gc_order for (_, p) in _gc_groups[g]]
    _gc_slices = []
    _gc_at = 0
    for g in _gc_order:
      _gc_slices.append((g, _gc_at, _gc_at + len(_gc_groups[g])))
      _gc_at += len(_gc_groups[g])
    print(f'[train] GRAD-CONFLICT probe enabled: every {GC_PROBE_STEPS} optimizer steps, '
          f'groups ' + ', '.join(f'{g}={len(_gc_groups[g])}' for g in _gc_order)
          + ' (2 extra backwards per probe step; diagnostic only, training unaffected)', flush=True)

  # EMA / SWA shadow weights (config: EMAPeriodSteps/EMAMaxN — see config.py).
  # Shadow copies of all floating-point state tensors live in CPU memory (2026-11-04:
  # on the GPU they cost rank 0 a full fp32 model copy and the 12x3 run OOM'd on GPU0;
  # one model-sized GPU->CPU read per update is negligible at EMAPeriodSteps ~2000);
  # updated every EMAPeriodSteps optimizer steps with the lc0 capped running average.
  # Deliberately NOT persisted across resume: re-initialized from the live weights at
  # boot (n=0) and re-warmed within ~EMAMaxN periods.
  EMA_PERIOD = int(getattr(config, 'Opt_EMAPeriodSteps', 0) or 0)
  _ema_maxn_cfg = getattr(config, 'Opt_EMAMaxN', None)
  EMA_MAX_N = 10 if _ema_maxn_cfg is None else int(_ema_maxn_cfg)  # runde-3: 'or 10' slukte eksplisitt 0
  if EMA_MAX_N <= 0 and EMA_PERIOD != 0:
    # Runde-4: MaxN 0 ga en skygge som oppdaterte men ALDRI eksporterte
    # (_ema_n forble 0) — tolk som eksplisitt AV, hoylytt.
    print('[train] EMA disabled: EMAMaxN <= 0 (shadow would never export)', flush=True)
    EMA_PERIOD = 0
  if EMA_PERIOD < 0:
    # AUTO-modus (2026-08-28, user-doktrine): EMA-vinduet = CHECKPOINT-CADENCEN.
    # Et absolutt steg-tall skalerer ikke med horisonten (100/10 = 4,5M pos =
    # 0,1 % av et 4B-run), mens ckpt-intervallet allerede ER det horisont-
    # bevisste tallet i configen. Vindu ~ (MaxN+1)*period*bwd_batch settes lik
    # CheckpointFrequencyNumPositions => ema-eksporten ved ckpt N er snittet av
    # aeraen siden N-1, og lengre vinduer kan rekonstrueres offline ved aa
    # snitte ema-eksporter. Aktiveres med "EMAPeriodSteps": -1.
    _ckpt_freq = int(getattr(config, 'Opt_CheckpointFrequencyNumPositions', 200_000_000) or 0)
    assert _ckpt_freq > 0, ('EMAPeriodSteps: -1 (auto = ckpt-cadence) krever '
                            'CheckpointFrequencyNumPositions > 0 (runde-3-vern)')
    EMA_PERIOD = max(1, round(_ckpt_freq / ((EMA_MAX_N + 1) * config.Opt_BatchSizeBackwardPass)))
    if IS_MASTER:
      print(f'[train] EMA AUTO: window = checkpoint cadence ({_ckpt_freq:,} pos) '
            f'=> EMAPeriodSteps {EMA_PERIOD} (MaxN {EMA_MAX_N}, '
            f'bwd {config.Opt_BatchSizeBackwardPass})', flush=True)
  _ema_sd = None
  _ema_n = 0
  _ema_opt_steps = 0
  # DDP: the shadow lives on RANK 0 ONLY. Every rank holds bit-identical weights
  # (DDP broadcasts params at construction, then all-reduces grads so each rank
  # applies the same update to the same starting point — the same invariant the
  # rank-0-only checkpoint save already relies on), so a per-rank shadow would be
  # WORLD_SIZE identical copies of which only rank 0's is ever exported. Skipping
  # it elsewhere is safe because the update below and the export swap perform NO
  # collective operations: rank-divergent code only breaks DDP when it makes one
  # rank enter a collective the others don't. Non-master ranks leave _ema_sd None,
  # which no-ops every downstream EMA block.
  if EMA_PERIOD > 0 and IS_MASTER:
    # Shadow kept in fp32 regardless of model precision: under BFloat16Pure a
    # bf16 shadow's ~8-bit mantissa would swallow the w/(n+1) increments late
    # in training, exactly when averaging matters most. copy_ casts on export.
    _ema_sd = {k: v.detach().to('cpu', torch.float32, copy=True) for k, v in model_nocompile.state_dict().items()
               if torch.is_floating_point(v)}
    print(f'[train] EMA weight averaging enabled: period={EMA_PERIOD} opt-steps, '
          f'max_n={EMA_MAX_N} ({len(_ema_sd)} tensors; dual export <ckpt>ema.onnx)')
    if WORLD_SIZE > 1:
      # KORRIGERT 2026-08-28 (runde-2-review): den gamle teksten her paastod at
      # hvert steg konsumerer WORLD_SIZE ganger flere posisjoner og ba operatoren
      # dele EMAPeriodSteps paa GPU-antallet — det er FEIL. BatchSizeForwardPass
      # er GLOBAL og deles paa ranks (se kommentaren ved world_size-oppsettet),
      # saa ett optimizer-steg konsumerer noeyaktig BatchSizeBackwardPass
      # posisjoner uansett world size. En 1-GPU-validert EMA-oppskrift skal
      # brukes UENDRET under DDP.
      print(f'[train] EMA under DDP: shadow on rank 0 only; one optimizer step '
            f'consumes the same global positions as single-GPU — use the '
            f'single-GPU-validated EMAPeriodSteps UNCHANGED', flush=True)

  # Aux heads (placement/survival/stvalue/depth-probes) under DDP.
  #
  # Their losses are built from tensors STASHED on the module, not from the
  # forward() return value. DDP's default reducer discovers used parameters by
  # walking the autograd graph backwards from the returned outputs, so those
  # heads' params look "unused" — the reducer marks them ready immediately, then
  # the real backward produces gradients for them and it dies with
  # "Expected to mark a variable ready only once".
  #
  # static_graph=True is the supported path: it derives the used-parameter set
  # from the FIRST backward instead of from an output traversal, so stash-only
  # params are included and reduced correctly. Its precondition is that the set
  # is IDENTICAL every iteration — which is why compute_loss now emits
  # zero-weighted participation terms for the aux heads on batches whose targets
  # are absent (mixed-corpus sidecar 'auto' mode, e.g. a puzzle secondary stream
  # alongside a survival-labelled primary). Without those terms the set would
  # shrink on target-less batches and static_graph would fire
  # "Your training graph has changed in this iteration".
  # (oppp_head and opt_head are stash-only too — omitting them here made the
  # exact recipe-prescribed 4xA100 run die at step 1 with the raw reducer
  # error instead of this guard's message, review 2026-08-21 finding 1. The
  # action head's OUTPUT is returned from forward so its params are visible
  # to the reducer, but its loss still needs the participation term.)
  if (getattr(core, 'dp_surv_weight', 0) > 0
      or getattr(core, 'placement_value_weight', 0) > 0 or getattr(core, 'survival_target_weight', 0) > 0
      or getattr(core, 'stvalue_weight', 0) > 0 or getattr(core, 'depth_probes_enabled', False)
      or getattr(core, 'opp_policy_weight', 0) > 0
      or getattr(core, 'opt_policy_weight', 0) > 0
      # Remaining stash-only heads (2026-08-21 action review finding 2 — the
      # guard must cover EVERY head whose loss is built from a module stash,
      # not just the currently-planned recipe's):
      or getattr(core, 'soft_policy_weight', 0) > 0
      or getattr(core, 'hlg_weight', 0) > 0
      or getattr(core, 'value_contrast_weight', 0) > 0
      or getattr(core, 'use_value_depth_attention', False)
      or getattr(core, 'refiner_deep_sup_weight', 0) > 0
      # move-token stash-only losses (review 2026-09-04 finding 2): value-order head, aux MLP CE
      or getattr(core, 'mt_vord_w', 0) > 0
      or getattr(core, 'mt_aux_mlp_w', 0) > 0
      or getattr(core, 'mt_spol_w', 0) > 0
      or getattr(core, 'mt_opol_w', 0) > 0
      # child-q distribution heads + Grill aux head (2026-10-07)
      or getattr(core, 'cq_abs_weight', 0) > 0 or getattr(core, 'cq_gap_weight', 0) > 0
      or getattr(core, 'grill_aux_weight', 0) > 0) and WORLD_SIZE > 1 and not MANUAL_GRAD_SYNC:
    if not _static_graph:
      raise NotImplementedError(
        'placement/survival/stvalue/depth-probe/opp-policy/optimistic-policy/move-token-value-order/child-q-dist/grill-aux '
        'aux heads under DDP require static_graph: the stashed aux output is invisible to DDP\'s '
        'default reducer. Re-launch with CERES_DDP_STATIC_GRAPH=1.')
    print(f'[ddp] stash-only aux heads enabled under DDP via '
          f'static_graph; compute_loss emits zero-weighted participation terms so the '
          f'used-parameter set stays constant on target-less batches', flush=True)

  # Survival head requires sidecar targets in (at least some of) the batches.
  if getattr(core, 'survival_target_weight', 0) > 0:
    _sidecar_mode = (os.environ.get('CERES_TPG_TARGET_SIDECAR', '0') or '0').strip().lower()
    if _IS_V6_SOURCE:
      # v6/v7 chunks carry no survival labels at all (review finding 12: the
      # sidecar file-listing below would either die on tar dirs or, worse,
      # let the head train with zero supervision under '=1').
      raise ValueError('CERES_SURVIVAL_TARGET_WEIGHT > 0 is unsupported with '
                       'SourceType DirectFromV6 (no survival labels in v6/v7 records)')
    if _sidecar_mode in ('0', ''):
      raise ValueError('CERES_SURVIVAL_TARGET_WEIGHT > 0 requires CERES_TPG_TARGET_SIDECAR=1 or auto '
                       '(and a corpus generated with gen-tpg --survival-horizon)')
    if _sidecar_mode == 'auto':
      # Fail loudly if NO dataset dir contains any sidecar at all — the head would
      # silently receive zero supervision for the whole run.
      _dirs = [TPG_TRAIN_DIR]
      if getattr(config, 'Data_TrainingFilesDirectory2', None):
        _dirs.append(config.Data_TrainingFilesDirectory2)
      _any_sidecar = any(f.endswith('.tgt.zst') for d in _dirs for f in os.listdir(d))
      if not _any_sidecar:
        raise ValueError(f'CERES_TPG_TARGET_SIDECAR=auto but no .tgt.zst sidecars found in any dataset dir: {_dirs}')

  # Provenance-weighted value loss (CERES_VALUE_PROV_WEIGHTS) needs the v7x sidecars
  # actually loaded, else the weighting is a silent whole-run no-op.
  if (os.environ.get('CERES_VALUE_PROV_WEIGHTS', '') or '').strip() and _IS_V6_SOURCE:
    # DirectFromV6 supplies v7x IN-BAND from v7 records (no sidecar files);
    # verify via the corpus diagnosis instead of listing .v7x.zst files.
    if not getattr(primary_dataset, '_diag_has_v7_tail', False):
      raise ValueError('CERES_VALUE_PROV_WEIGHTS set but the DirectFromV6 corpus lacks the '
                       'ExtraV7 tail (no z_provenance in v6 records; v7 and v8 have it)')
  elif (os.environ.get('CERES_VALUE_PROV_WEIGHTS', '') or '').strip():
    _v7x_mode_pw = (os.environ.get('CERES_TPG_V7X_SIDECAR', '0') or '0').strip().lower()
    if _v7x_mode_pw in ('0', ''):
      raise ValueError('CERES_VALUE_PROV_WEIGHTS set but CERES_TPG_V7X_SIDECAR is off — '
                       'z_provenance would never reach the loss (set CERES_TPG_V7X_SIDECAR=1 or auto)')
    if _v7x_mode_pw == 'auto':
      _dirs_pw = [TPG_TRAIN_DIR]
      if getattr(config, 'Data_TrainingFilesDirectory2', None):
        _dirs_pw.append(config.Data_TrainingFilesDirectory2)
      if not any(f.endswith('.v7x.zst') for d in _dirs_pw for f in os.listdir(d)):
        raise ValueError('CERES_VALUE_PROV_WEIGHTS set with CERES_TPG_V7X_SIDECAR=auto but no '
                         f'.v7x.zst sidecars found in any dataset dir: {_dirs_pw}')

  # Child-table (v8) losses: the per-batch check cannot tell a puzzle secondary from a wrong corpus, so refuse here.
  _needs_child = [k for k, v in (('MoveTokenValueOrderUseChildQ', getattr(config, 'Opt_MoveTokenValueOrderUseChildQ', False)),
                                 ('LossMoveTokenMinimaxMultiplier', getattr(config, 'Opt_LossMoveTokenMinimaxMultiplier', 0)),
                                 ('LossMoveTokenQRegressionMultiplier', getattr(config, 'Opt_LossMoveTokenQRegressionMultiplier', 0)),
                                 ('LossMoveTokenActionMultiplier', getattr(config, 'Opt_LossMoveTokenActionMultiplier', 0)),
                                 ('PolicyLossQGapLambda', getattr(config, 'Opt_PolicyLossQGapLambda', 0)),
                                 ('PolicyLossSurpriseRefKL', getattr(config, 'Opt_PolicyLossSurpriseRefKL', 0)),
                                 ('PolicyTargetQBeta', getattr(config, 'Opt_PolicyTargetQBeta', 0)),
                                 ('PolicyTargetGrillC', getattr(config, 'Opt_PolicyTargetGrillC', 0)),
                                 ('LossMoveTokenReplyMultiplier', getattr(config, 'Opt_LossMoveTokenReplyMultiplier', 0)),
                                 ('LossMoveTokenReplyQMultiplier', getattr(config, 'Opt_LossMoveTokenReplyQMultiplier', 0)),
                                 ('ChildQDistAbsWeight', getattr(config, 'Opt_ChildQDistAbsWeight', 0)),
                                 ('ChildQDistGapWeight', getattr(config, 'Opt_ChildQDistGapWeight', 0)),
                                 ('GrillAuxHeadWeight', getattr(config, 'Opt_GrillAuxHeadWeight', 0))) if v]
  if _needs_child and not _IS_V6_SOURCE:
    raise ValueError(f'{_needs_child} need the v8 child table: SourceType must be DirectFromV6 (got {config.Data_SourceType!r})')
  if _needs_child and set(getattr(primary_dataset, '_diag_versions', set())) != {8}:
    raise ValueError(f'{_needs_child} need the v8 child table but the DirectFromV6 primary corpus reports versions '
                     f'{sorted(getattr(primary_dataset, "_diag_versions", set()))} (the primary must be PURELY version 8: '
                     f'v6/v7 chunks would silently train the arm on the control target through the child-less fallbacks)')

  # Short-term value head requires V7-extras sidecar targets (censored q_st/d_st).
  if getattr(core, 'stvalue_weight', 0) > 0 and _IS_V6_SOURCE:
    if not getattr(primary_dataset, '_diag_has_v7_tail', False):
      raise ValueError('LossSTValueMultiplier > 0 but the DirectFromV6 corpus lacks the '
                       'ExtraV7 tail (no censored q_st/d_st in v6 records; v7 and v8 have it)')
  elif getattr(core, 'stvalue_weight', 0) > 0:
    _v7x_mode = (os.environ.get('CERES_TPG_V7X_SIDECAR', '0') or '0').strip().lower()
    if _v7x_mode in ('0', ''):
      raise ValueError('LossSTValueMultiplier > 0 requires CERES_TPG_V7X_SIDECAR=1 or auto '
                       '(and a corpus generated with gen-tpg --v7-extras)')
    if _v7x_mode == 'auto':
      _dirs = [TPG_TRAIN_DIR]
      if getattr(config, 'Data_TrainingFilesDirectory2', None):
        _dirs.append(config.Data_TrainingFilesDirectory2)
      _any_v7x = any(f.endswith('.v7x.zst') for d in _dirs for f in os.listdir(d))
      if not _any_v7x:
        raise ValueError(f'CERES_TPG_V7X_SIDECAR=auto but no .v7x.zst sidecars found in any dataset dir: {_dirs}')

  # Opp-policy / action-played aux heads require v7 targets that only the
  # DirectFromV6 path supplies in-band (TPG .v7x sidecars carry only the
  # cens_q/cens_d/prov triple). Without this preflight a misconfigured run
  # would pay the full head forward every step with zero supervision and no
  # log line, review 2026-08-21 finding 4. A TPG SECONDARY in a mixed run is
  # fine (participation terms cover its batches); the PRIMARY must supply
  # the targets.
  for _aux_w, _aux_name, _pop_attr in (
      (getattr(core, 'opp_policy_weight', 0), 'LossOppPolicyMultiplier', '_diag_opp_populated'),
      (getattr(core, 'action_played_weight', 0), 'LossActionPlayedMultiplier', '_diag_action_populated')):
    if _aux_w > 0:
      if not _IS_V6_SOURCE:
        raise ValueError(f'{_aux_name} > 0 requires SourceType DirectFromV6 with a v7/v8 corpus '
                         f'(TPG records/sidecars carry no opp/action targets)')
      if not getattr(primary_dataset, '_diag_has_v7_tail', False):
        raise ValueError(f'{_aux_name} > 0 but the DirectFromV6 corpus lacks the ExtraV7 tail '
                         f'(no OppPlayedIndex/QAfterPlayedMove in v6 records; v7 and v8 have it)')
      if BOARDS_PER_BATCH != 1:
        # 4-board mode calls compute_loss four times against the SAME batch
        # dict, so board N's aux output would be scored against board 1's
        # targets (action review finding 9). Unreachable today (DirectFromV6
        # forces 1-board) — this keeps it loud if that ever changes.
        raise ValueError(f'{_aux_name} > 0 is not supported with BOARDS_PER_BATCH={BOARDS_PER_BATCH}')
      # NaN q_after targets are masked per-record in the loader, so partial
      # population is SAFE (just proportionally less signal) — the gate's job
      # is only to catch a corpus whose ExtraV7 tail was never written.
      # Healthy corpora measure ~99% (per-game last records are the gap).
      _pop = getattr(primary_dataset, _pop_attr, None)
      if _pop is not None and _pop < 0.05:
        raise ValueError(f'{_aux_name} > 0 but only {_pop:.1%} of sampled v7 records carry a '
                         f'populated target — this corpus\'s ExtraV7 tail looks zero-filled; '
                         f'training would push the head toward garbage (finding 7)')
      if _pop is not None and _pop < 0.90:
        print(f'[train] WARNING: {_aux_name} target only {_pop:.1%} populated in the sampled '
              f'corpus (healthy v7 measures ~99%) — masked records train nothing, so the '
              f'effective aux data volume is reduced accordingly', flush=True)

  # Curriculum prologue (CERES_MIX_PROLOGUE_POSITIONS): serve ONLY secondary
  # (e.g. puzzle) batches for the first N positions, then switch to the normal
  # ratio cycle — single-run curriculum, no restart. Combined with
  # CERES_SECONDARY_LOSS_VALUE_MULT=0 etc., the prologue (and all later replay
  # batches) are automatically policy-only. On RESUME the already-trained
  # position count is parsed from the checkpoint filename's trailing number and
  # subtracted; if parsing fails the prologue is SKIPPED entirely (safe default:
  # resumes virtually always happen after the prologue, and replaying puzzle-only
  # batches mid-main-phase would be far worse than skipping).
  _PROLOGUE_POS = int(float(os.environ.get('CERES_MIX_PROLOGUE_POSITIONS', '0') or 0))
  _prologue_per_worker = 0
  if _PROLOGUE_POS > 0 and secondary_dataset is not None:
    _resume_pos = 0
    _resume_fn = getattr(config, 'Opt_CheckpointResumeFromFileName', None)
    if _resume_fn:
      _m = re.search(r'_(\d+)$', os.path.basename(_resume_fn))
      if _m:
        _resume_pos = int(_m.group(1))
      else:
        print(f'[mixed-dataset] WARNING: cannot parse position count from resume checkpoint '
              f'{_resume_fn!r} — SKIPPING prologue on this (re)start.')
        _resume_pos = _PROLOGUE_POS
    _remaining = max(0, _PROLOGUE_POS - _resume_pos)
    _workers_eff = max(1, NUM_DATASET_WORKERS)
    _prologue_per_worker = _remaining // (batch_size_forward * _workers_eff)
    print(f'[mixed-dataset] curriculum prologue: {_remaining} positions secondary-only '
          f'({_prologue_per_worker} batches/worker x {_workers_eff} workers x {world_size} ranks)')

  dataset = TPGMixedDataset(primary_dataset, secondary_dataset,
                            int(getattr(config, 'Data_RatioSet1ToSet2', 0) or 0),
                            prologue_batches_per_worker=_prologue_per_worker)

  dataloader = DataLoader(dataset, batch_size=None, pin_memory=True, num_workers=NUM_DATASET_WORKERS, worker_init_fn=worker_init_fn, prefetch_factor=PREFETCH_FACTOR)
  # NOTE: previously wrapped with fabric.setup_dataloaders to auto-move batches to
  # device. We now move batches explicitly inside the training loop with
  # _move_batch_to_device() — avoids Lightning's recursive _apply_to_collection_slow
  # walk which intermittently wedged at CUDA-sync points.

  if IS_MASTER:
    config.pretty_print()
    print_model_trainable_details(model)


  COMPUTE_FLOPS = False # WARNING: This is disabled because it causes dramatically higher VRAM usage on GPU 0, use only to generate stats.
  FLOPS_CALCULATED = False
  
  if config.Opt_CheckpointResumeFromFileName is not None:
    loaded = torch.load(config.Opt_CheckpointResumeFromFileName, map_location=device)

    # AUX-WIDTH GUARD: the checkpoint's embedding layer encodes how many input
    # features (hence aux channels) it was trained with. If that disagrees with the
    # model we just built, the strict=False resume paths below would SILENTLY skip
    # the embedding and leave it randomly initialized (a garbage net, no error).
    # Fail loudly here instead, naming the exact env var to set. (Relevant now that
    # CERES_AUX_FEATURES_PER_SQUARE defaults to 4: resuming a legacy 137-channel net
    # requires CERES_AUX_FEATURES_PER_SQUARE=0.)
    _ckpt_emb_w = loaded["model"].get("embedding_layer.weight", None)
    if _ckpt_emb_w is not None:
      _ckpt_in = _ckpt_emb_w.shape[1]
      _model_in = model_nocompile.embedding_layer.weight.shape[1]
      if _ckpt_in != _model_in:
        _prior = config.NetDef_PriorStateDim
        _ckpt_aux = _ckpt_in - NUM_INPUT_BYTES_PER_SQUARE - _prior
        _model_aux = _model_in - NUM_INPUT_BYTES_PER_SQUARE - _prior
        raise ValueError(
          f"Aux-feature width mismatch on resume: checkpoint embedding expects "
          f"{_ckpt_in} input features/square ({_ckpt_aux} aux), but this run built a model "
          f"with {_model_in} ({_model_aux} aux). Set CERES_AUX_FEATURES_PER_SQUARE={_ckpt_aux} "
          f"to match the checkpoint, then re-run. "
          f"(checkpoint: {config.Opt_CheckpointResumeFromFileName})")

    # QAT checkpoints carry fake-quant buffers (`<module>._fq_act_range`) that the
    # freshly-built (pre-convert) model does not have yet — convert_to_fake_quant()
    # re-creates and re-calibrates them after this load. Strip them so the
    # strict=True resume path below doesn't reject them as unexpected keys. No-op
    # for non-QAT checkpoints (which have no such keys).
    _fq_keys = [k for k in loaded["model"] if "._fq_" in k]
    if _fq_keys:
      for k in _fq_keys:
        del loaded["model"][k]
      print(f"INFO: QAT_RESUME stripped {len(_fq_keys)} fake-quant buffer keys "
            f"from checkpoint (ranges will be re-calibrated)", flush=True)

    # NBT TRUNK GROW (config TrunkGrowInsertAfter, 2026-09-29): renumber the checkpoint's trunk blocks
    # into the deeper model and leave the inserted blocks fresh. A fresh NBT block has a zero-init up
    # projection, so it is an exact identity and the grown net is function-identical at the switch.
    _grown_trunk_prefixes = ()
    if config.Opt_TrunkGrowInsertAfter:
      from nbt_grow import grow_trunk_state_dict, TRUNK_PREFIX
      _n_new = len(model_nocompile.transformer_layer)
      _n_old = _n_new - len(config.Opt_TrunkGrowInsertAfter)
      loaded["model"], _old_to_new, _fresh_idx = grow_trunk_state_dict(loaded["model"], _n_new, config.Opt_TrunkGrowInsertAfter)
      _grown_trunk_prefixes = tuple(f'{TRUNK_PREFIX}{i}.' for i in _fresh_idx)
      for _i in _fresh_idx:
        if float(model_nocompile.transformer_layer[_i].up.weight.detach().abs().max()) != 0.0:
          raise RuntimeError(f'TrunkGrow: fresh block {_i} up projection is not zero -> the grown net would not be an identity')
      if IS_MASTER:
        print(f"INFO: NBT TRUNK GROWN on resume: {_n_old} -> {_n_new} blocks; checkpoint block -> new index "
              f"{_old_to_new}; fresh identity blocks at {_fresh_idx}", flush=True)

    # name adjustment sometimes needed for reload
    # loaded["model"] = {f'_orig_mod.{key}': value for key, value in loaded["model"].items()}

    # LoRA / GTAB wrapping introduces extra params not present in orig ckpt.
    # If ANY env-var LoRA or GTAB path is active, use strict=False remap path
    # even when head LoRA (Opt_LoRARankDivisor) is 0.
    _body_attn_div  = int(os.environ.get('CERES_LORA_ATTN_RANK_DIV', '0') or 0)
    _body_ffn_div   = int(os.environ.get('CERES_LORA_FFN_RANK_DIV', '0') or 0)
    _body_legacy    = int(os.environ.get('CERES_LORA_TRANSFORMER_RANK_DIV', '0') or 0)
    _headfront_div  = int(os.environ.get('CERES_LORA_HEADFRONT_RANK_DIV', '0') or 0)
    _smolgen_div    = int(os.environ.get('CERES_LORA_SMOLGEN_RANK_DIV', '0') or 0)
    _gtab_active    = int(os.environ.get('CERES_GTAB', '0') or 0) > 0
    _tsb_active     = bool(getattr(config, 'NetDef_TSB_Enabled', False))
    _body_lora_active = (_body_attn_div > 0 or _body_ffn_div > 0 or _body_legacy > 0
                         or _headfront_div > 0 or _smolgen_div > 0 or _gtab_active
                         or _tsb_active)

    # Load into model_nocompile (the un-wrapped nn.Module). When torch.compile
    # is enabled, `model` is the OptimizedModule wrapper whose state_dict keys
    # are prefixed with `_orig_mod.`, but the saved checkpoint comes from
    # model_nocompile.state_dict() which has un-prefixed keys. Loading into
    # model_nocompile sidesteps the prefix mismatch and updates the underlying
    # parameters that `model` shares.
    # Aux-head prefix registry — SINGLE SOURCE OF TRUTH for "params that can
    # legitimately exist on exactly one side of a resume" (2026-08-21 action
    # review finding 6: the LoRA remap kept a second, divergent hardcoded
    # list). Consumed by BOTH the non-LoRA reconciliation below and the LoRA
    # base-checkpoint remap.
    #
    # Config/env-gated heads, auxiliary/training-only — dropping or
    # fresh-initializing them never corrupts the served heads. (action_head is
    # exported but zero-impact on the other heads; fresh-init is exactly the
    # from-scratch state.)
    _AUX_HEAD_PREFIXES = ('placement_value_', 'survival_head.', 'stvalue_', 'vda_', 'phase_film', 'ray_bias_', 'depth_probe_', 'depth_ctl_', 'rc_', 'vc_head.', 'sp_head.', 'hlg_head.', 'opt_head.', 'oppp_head.', 'action_head.',
                          # 2026-10-07: child-q distribution heads + Grill aux head (training-only; cq bins zero-init)
                          'cq_abs_head.', 'cq_gap_head.', 'grill_head.',
                          # EGT edge stream: zero-init readers => fresh-init on warm start reproduces the base net
                          'egt.')
    if bool(getattr(config, 'NetDef_ValueHLGaussServe', False)):
      # 2026-11-23 (review): the served Q head is not an aux head. A checkpoint without hlg_head.* is a hard resume
      # mismatch (missing key), never a silent fresh init of the served value; there is no opt-in.
      _AUX_HEAD_PREFIXES = tuple(x for x in _AUX_HEAD_PREFIXES if x != 'hlg_head.')
    # Private value front-end, 'inject' mode ONLY: new modules that can legitimately
    # exist on one side of a resume — they are zero-init, so the net is bit-identical
    # to the base at step 0 and fresh-initializing them is exactly right.
    #
    # Deliberately NOT extended to 'replace'. That mode rewires the value family's
    # INPUT, so a fresh-initialized value_premap would feed the trained value head a
    # random private vector. It is tempting to rely on 'replace' also resizing
    # value_head/value2/unc/hlg (load_state_dict rejects a size mismatch even with
    # strict=False), but the widths COINCIDE whenever 64*ValueHeadChannels ==
    # HEAD_IN_SIZE — and since HEAD_IN_SIZE = 64 * (HEAD_PREMAP_PER_SQUARE // 4),
    # at EMBEDDING_DIM 256 that collapses to simply ValueHeadChannels ==
    # HeadWidthMultiplier (at 384/mult 2 it is ValueHeadChannels == 3). Exactly the
    # small channel counts a C-ablation would sweep. With every shape matching, the
    # load would succeed and the corruption would be announced by nothing louder than
    # an INFO line. Leaving the prefixes out here routes that case into the strict
    # load / _missing_other check instead, which raises.
    if getattr(model_nocompile, 'value_priv_inject_mode', False):
      _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('value_premap.', 'value_priv_inject.', 'value2_priv_inject.')
    # Vis edge-bias params (CERES_VIS_EDGE_BIAS/_GATES): the form-A projections
    # are top-level ('vis_edge_proj.') but the B/C gate params live NESTED in
    # each layer's attention (transformer_layer.N.attention.attack_gate_*), so
    # prefix matching can't express them — use a predicate. All are zero-init,
    # so fresh-initializing on resume reproduces the base net exactly (same
    # rationale as the 'inject' private-value front-end above).
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('vis_edge_proj.',)
    # Dual-plane family + 2026-08-20/21 modules (review finding #5): all are
    # exact step-0 no-ops (zero-init couplings), so fresh-init on warm start
    # reproduces the base net — same contract as the inject front-end.
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + (
        'dual_plane.', 'dp_value_inject.', 'dp_value2_inject.', 'dp_pol_q.',
        'dp_pol_p.', 'dpva_', 'dpcv_', 'dpc_', 'dpch_', 'dpgi_', 'dp_surv_head.', 'dpv_a.', 'dpv_b.', 'dpe_w.',
        'dpd_in.', 'dpd_out.', 'kdist_proj.', 'spe_proj.', 'cbk_',
        # Edge-aux readout (boelge 13): training-only head, never in the served
        # graph, so fresh-init on warm start changes nothing the base net does.
        'dp_eaux_',
        # Move-token decoder (design B): a new policy owner — warm-starting it
        # from a base ckpt is a fresh init by construction.
        'move_tokens.')
    # Graph-route heads + tactic refiner (2026-08 tactical program): the
    # refiner is top-level ('tactical_refiner.'), the route params live
    # nested per attention layer (transformer_layer.N.attention.graph_route_*).
    # Both are exact step-0 no-ops (zero-init proj_out / tanh-zero gate), so
    # fresh-initializing on warm-start reproduces the base net exactly.
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('tactical_refiner.',)
    # Value min/max pool injectors (NetDef ValueHeadMinMaxPool): top-level,
    # zero-init — fresh-initializing on warm start reproduces the base net.
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('value_pool_inject.', 'value2_pool_inject.')
    # Piece-token decompression (NetDef PieceTokens) switched on at resume: zero-init output, fresh q/kv. NOT function-
    # identical (the trunk then sees 32 squares) -- the conversion fine-tune of a 64-square net (2026-11-07).
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('pt_decompress.',)
    # Register -> value injectors (NetDef RegisterTokensToValue): top-level, zero-init.
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('register_value_inject.', 'register_value2_inject.')
    # NBT hyper-connections (NetDef NBTHyperConn): identity at init, so fresh params on a warm start reproduce the base net.
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('hyper_conn.', 'hyper_conn_out.')
    # Mid-depth decoder policy gains (opt MidDecoderPolicyWeight, 2026-11-09): ones-init, training-only path.
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('mid_dec_gain.',)
    # MoveStream (move_stream.py, 2026-11-28): zero-init write-back and handover, so a fresh stream on a warm start
    # reproduces the base net exactly.
    _AUX_HEAD_PREFIXES = _AUX_HEAD_PREFIXES + ('move_stream.',)
    # CheckpointResumeAllowNewParameters (2026-11-13, resume_new_params.py): parameters that a newly enabled NBT-BT6
    # hybrid switch adds (inner-layer readers, shared smolgen) count as known-new on resume; identity at insertion.
    import resume_new_params as _rnp
    _allow_new_params = bool(getattr(config, 'Opt_CheckpointResumeAllowNewParameters', False))
    _resume_new_names = []     # state_dict keys that are new on this resume (kept optimizer state for all others)
    _ckpt_has_move_stream = [any(k.startswith('move_stream.') for k in loaded['model'])]   # (a list: read inside _is_aux_key)
    def _is_aux_key(k):
      # '.attn_out_gate.' (2026-09-14): gated attention output enabled on warm start — nested in every layer's
      # attention; NOT a zero-effect init (gate = sigmoid(bias) != 1), so the fold below makes it exact.
      # '.head_mix' / '.vr_lambda' (2026-11-08): NBT head mixing / value residual, identity init (nested in every inner attention)
      # MoveStreamOpacity (opacity.py): NOT an identity on a stream that is already trained (the bias starts at
      # -scale * 0.13 per square between), so its keys are not known-new: switching it on at a resume is refused.
      # With OpacityZeroStart (per-head gain 0) it is an identity, accepted through CheckpointResumeAllowNewParameters.
      if k.startswith('move_stream.') and '.opac.' in k and _ckpt_has_move_stream[0]:
        return _allow_new_params and _rnp.is_switch_parameter(k, config)
      return (k.startswith(_AUX_HEAD_PREFIXES) or '.attack_gate_' in k or '.graph_route_' in k or '.attn_out_gate.' in k
              or k.endswith('.head_mix') or k.endswith('.vr_lambda') or '.hyper_conn_inner' in k
              or k.endswith('.carry_gate') or '.carry_norm.' in k
              or k.endswith('.reread_gate') or '.down2.' in k
              or (_allow_new_params and _rnp.is_switch_parameter(k, config))
              or (bool(_grown_trunk_prefixes) and k.startswith(_grown_trunk_prefixes)))

    # ReinitParamsOnResume (2026-10-05): keep the construction-time init of the listed params so it
    # can be put back after the checkpoint load below (and their optimizer state cleared further down).
    _reinit_prefixes = tuple(getattr(config, 'Opt_ReinitParamsOnResume', []) or [])
    _reinit_fresh = {}
    if _reinit_prefixes and os.path.basename(str(config.Opt_CheckpointResumeFromFileName)) != str(config.Opt_ReinitParamsOnResumeCheckpoint):
      if IS_MASTER:
        print(f"INFO: ReinitParamsOnResume NOT applied: resuming {os.path.basename(str(config.Opt_CheckpointResumeFromFileName))}, "
              f"one-shot target is {config.Opt_ReinitParamsOnResumeCheckpoint}", flush=True)
      _reinit_prefixes = ()
    if _reinit_prefixes and getattr(config, 'Exec_ExportOnly', False):
      raise ValueError('ReinitParamsOnResume with ExportOnly would export re-initialized heads')
    if _reinit_prefixes:
      _reinit_fresh = {n: p.detach().clone() for n, p in model_nocompile.named_parameters() if n.startswith(_reinit_prefixes)}
      _unmatched = [x for x in _reinit_prefixes if not any(n.startswith(x) for n in _reinit_fresh)]
      if _unmatched:
        raise ValueError(f'ReinitParamsOnResume: prefixes match no parameter: {_unmatched}')

    if config.Opt_LoRARankDivisor == 0 and not _body_lora_active:
      # Placement value head etc. are config/env-gated, so their params can
      # exist on exactly one side of a resume. Handle both directions LOUDLY
      # here instead of dying in the strict load.
      _ckpt_model_sd = loaded["model"]
      if _allow_new_params:
        # every difference other than "the checkpoint lacks parameters of a newly enabled switch" is refused here,
        # with the full lists (keys only in the checkpoint, changed shapes, unexplained missing keys)
        _resume_new_names = _rnp.check_state_dict(model_nocompile.state_dict(), _ckpt_model_sd, _is_aux_key)
      _model_has_placement = any(_is_aux_key(k) for k in model_nocompile.state_dict())
      _ckpt_placement_keys = [k for k in _ckpt_model_sd if _is_aux_key(k)]
      _model_aux_keys = {k for k in model_nocompile.state_dict() if _is_aux_key(k)}
      _dropped = [k for k in _ckpt_placement_keys if k not in _model_aux_keys]
      if _dropped:
        print(f"INFO: AUX_HEAD checkpoint keys dropped (env var not set this run): {_dropped}")
        # 2026-09-11 review: a config-gated zero-init module (e.g. MoveTokenTrunkMix) that was TRAINED in the
        # checkpoint and is now switched off changes the served net silently. Say so loudly.
        _dropped_live = [k for k in _dropped if torch.is_tensor(_ckpt_model_sd[k]) and _ckpt_model_sd[k].is_floating_point()
                         and float(_ckpt_model_sd[k].detach().abs().max()) > 0]
        if _dropped_live:
          print(f"WARNING: {len(_dropped_live)} dropped checkpoint tensors are NON-ZERO (trained): disabling their module "
                f"changes the net's function on resume: {_dropped_live}", flush=True)
        _ckpt_model_sd = {k: v for k, v in _ckpt_model_sd.items() if k not in _dropped}
      _fresh = [k for k in _model_aux_keys if k not in _ckpt_model_sd]
      _dropped_live = locals().get('_dropped_live', [])
      _ident = ('function-identical to the checkpoint at the switch' if not _dropped_live
                else 'NOT function-identical: trained tensors were dropped in this resume (see WARNING above)')
      if _fresh:
        print(f"INFO: AUX_HEAD newly enabled on resume; params start fresh-initialized: {sorted(_fresh)}")
        _pl_res = model_nocompile.load_state_dict(_ckpt_model_sd, strict=False)
        _missing_other = [k for k in _pl_res.missing_keys if not _is_aux_key(k)]
        if _missing_other or _pl_res.unexpected_keys:
          raise RuntimeError(f"Resume mismatch beyond aux heads: missing={_missing_other} unexpected={_pl_res.unexpected_keys}")
        if _allow_new_params:
          _rnp_counts = _rnp.check_identity(model_nocompile, _fresh)
          if IS_MASTER:
            print(f"INFO: CheckpointResumeAllowNewParameters: {len(_fresh)} tensors are new on this resume ({_rnp_counts}); "
                  f"they hold their identity init => {_ident}; optimizer state of the existing parameters is kept", flush=True)
        # vda mode-3 -> mode-4 warm start: the aux value head sees exactly the
        # augmented input the checkpoint's value_head was trained on, so inherit
        # those weights instead of fresh-initializing (the SERVED value_head also
        # keeps them and re-adapts to the plain input).
        if getattr(model_nocompile, 'vda_mode', 0) == 4 and any(k.startswith('vda_aux_head.') for k in _fresh):
          _vh_sd = model_nocompile.value_head.state_dict()
          model_nocompile.vda_aux_head.load_state_dict(_vh_sd)
          print("INFO: VDA mode-4 warm start — vda_aux_head inherited value_head weights", flush=True)
        # Gated attention output switched on at resume (2026-09-14): fold 1/sigmoid(bias) into every
        # layer's loaded W_h so the switched net is function-identical to the checkpoint (gate_fold.py).
        if any('.attn_out_gate.' in k for k in _fresh):
          from gate_fold import fold_gate_on_warm_start
          _n_fold, _g0 = fold_gate_on_warm_start(model_nocompile)
          if IS_MASTER:
            print(f"INFO: GATED ATTENTION OUTPUT enabled on resume: W_h scaled by 1/sigmoid(bias) = 1/{_g0:.4f} in {_n_fold} layers "
                  f"=> {_ident} (optimizer state restarts: group sizes changed)", flush=True)
        # Decoder GROWN at resume (2026-09-16, e.g. MoveTokenLayers 4 -> 6): every block whose parameters are all
        # fresh gets its three output projections zeroed so it is an exact identity at the switch (decoder_grow.py).
        if any(k.startswith('move_tokens.blocks.') for k in _fresh) and getattr(model_nocompile, 'move_tokens', None) is not None:
          from decoder_grow import zero_init_fresh_decoder_blocks
          _grown = zero_init_fresh_decoder_blocks(model_nocompile, _fresh)
          if _grown and IS_MASTER:
            print(f"INFO: MOVE-TOKEN DECODER GROWN on resume: blocks {_grown} are new -> proj/xproj/ffn_out zeroed "
                  f"=> {_ident} (optimizer state restarts: group sizes changed)", flush=True)
      else:
        # load checkpoint parameters, expect all to match (strict = True)
        model_nocompile.load_state_dict(_ckpt_model_sd, strict = True)
    else:
      # Rebuild new state dictionary.
      # Mostly copy over parameters from the checkpoint with same name,
      # except if the current model has original_layer
      # (indicating now subsumed within original_layer within LoRA layer)
      # then map to the original name as saved in the pre-LoRA checkpoint.
      new_state_dict = {}

      for name, param in model_nocompile.state_dict().items():
        if "lora_" in name:
          pass # not expected to be found in checkpoint, can start out empty
        elif "tactical_adapter" in name or "tactical_gate" in name:
          pass # GTAB modules are new — not in orig ckpt; keep their init values
        elif "tactical_ffn" in name or ".tsb." in name:
          pass # TSB modules are new — not in orig ckpt; keep their init values
        elif "value_premap" in name or "_priv_inject" in name:
          pass # private value front-end ('inject' mode) is new — not in orig ckpt.
               # Injectors are zero-init, so keeping their init values is exactly
               # what reproduces the base net at step 0.
        elif "vis_edge_proj" in name or "attack_gate_" in name:
          pass # vis edge-bias modules (CERES_VIS_EDGE_BIAS/_GATES) are new — not
               # in orig ckpt; zero-init, so keeping init values reproduces the
               # base net at step 0.
        elif "graph_route" in name or "tactical_refiner" in name:
          pass # graph-route heads + tactic refiner (2026-08 tactical program)
               # are new — not in orig ckpt; exact step-0 no-ops (zero-init
               # proj_out / tanh-zero gate), so keeping init values reproduces
               # the base net at step 0.
        elif "_pool_inject" in name:
          pass # value min/max pool injectors (NetDef ValueHeadMinMaxPool) are
               # new — not in orig ckpt; zero-init, so keeping init values
               # reproduces the base net at step 0.
        else:
          # Map to the original name (before it was subsumed within original_layer)
          name_in_checkpoint = name.replace("original_layer.", "") if "original_layer" in name else name
          if name_in_checkpoint in loaded["model"]:
            new_state_dict[name] = loaded["model"][name_in_checkpoint]
          elif _is_aux_key(name):
            # Aux head newer than the base checkpoint (review 2026-08-21
            # finding 9; action review finding 6: reuse the SAME registry as
            # the non-LoRA path, not a second hand-maintained list) — keep
            # init values, the head trains from scratch during the fine-tune.
            pass
          else:
            raise KeyError(f'LoRA base checkpoint is missing required weight {name_in_checkpoint!r} '
                           f'(model layer {name!r}) and it is not a known-new aux head')

      # Load updated state dict
      model_nocompile.load_state_dict(new_state_dict, strict=False)

    # PiSSA re-initialization (if enabled). MUST run after base weights are loaded.
    # Vanilla LoRA init (lora_B=0) is already done inside LoRALinear.__init__; PiSSA
    # overwrites it now using the SVD of the just-loaded base weight, and subtracts
    # the rank-r approximation from the base so the model output at init is unchanged.
    if config.Opt_LoRARankDivisor != 0 and lora.LORA_USE_PISSA:
      lora.apply_pissa_to_model(model)


    if _reinit_fresh:
      with torch.no_grad():
        _named = dict(model_nocompile.named_parameters())
        for _n, _v in _reinit_fresh.items():
          _named[_n].copy_(_v)
      if IS_MASTER:
        print(f"INFO: ReinitParamsOnResume: {len(_reinit_fresh)} params put back to their fresh init "
              f"({sorted(_reinit_fresh)}); optimizer state for them is cleared after the optimizer load", flush=True)

    # Check all layers for zero parameters
    if config.Opt_CheckpointResumeFromFileName is not None and IS_MASTER:
      for name, param in model.named_parameters():
        if param.requires_grad:  # Check only trainable parameters
          if torch.all(param == 0):  # Check if all elements in the tensor are zero
            print(f"Note: layer {name} has all zero values. Expected for LoRA layers and for zero-init warm-start modules "
                  f"(grown decoder blocks, injects, gates); otherwise investigate.")

    # Unified optimizer-resume path:
    #   - If the loaded optimizer dict's param_groups match the current optimizer, a
    #     normal load_state_dict works.
    #   - If not (e.g. resuming from a reconstructed checkpoint whose optimizer state
    #     was built on a different model, or LoRA), substitute current param_groups
    #     and load only the 'state' portion (fresh if empty).
    loaded_optimizer_state = loaded["optimizer"]
    current_param_groups = optimizer.param_groups
    if _allow_new_params and _resume_new_names:
      # Keep the state of every existing parameter, none for the new ones: the checkpoint's positional state is
      # re-keyed by name onto this run's (larger) parameter list; refused if its layout cannot be reproduced.
      loaded_optimizer_state, _n_kept, _n_fresh = _rnp.remap_optimizer_state(optimizer, loaded_optimizer_state,
                                                                             model_nocompile, _resume_new_names)
      if IS_MASTER:
        print(f"[checkpoint-resume] new parameters on resume: optimizer state KEPT for {_n_kept} existing parameters "
              f"(re-keyed by name), {_n_fresh} new parameters start without state (momentum / moments / step created "
              f"on their first step)", flush=True)
    loaded_param_groups = loaded_optimizer_state.get("param_groups", [])

    groups_match = (len(current_param_groups) == len(loaded_param_groups)
                    and all(len(cg["params"]) == len(lg["params"])
                            for cg, lg in zip(current_param_groups, loaded_param_groups)))
    if groups_match:
      # Runde-4-vern: load_state_dict mapper per-param-state POSISJONELT.
      # Antall alene fanger ikke en count-bevarende omorganisering — sjekk at
      # formene stemmer posisjon for posisjon; mismatch = hard feil i stedet
      # for stille re-noekling av momentene til feil params. (Reorder blant
      # like-formede params forblir udetekterbar — dokumentert restrisiko.)
      _cur_params = [p for g in current_param_groups for p in g['params']]
      _st = loaded_optimizer_state.get('state', {})
      # Review 2026-09-04 finding 4: a Muon partition change (new MuonAdamWScope) reorders the
      # positional state and would trip the shape check below with a misleading message; detect
      # it FIRST via the per-position use_muon flags and start the optimizer state fresh instead.
      _muon_partition_changed = False
      if config.Opt_Optimizer == 'Muon':
        _cur_flags0 = [bool(optimizer.state[p]["use_muon"]) for p in _cur_params]
        _muon_partition_changed = any(
          (_st.get(i, {}).get("use_muon") is not None) and (bool(_st[i]["use_muon"]) != cur)
          for i, cur in enumerate(_cur_flags0))
        if _muon_partition_changed:
          print("[checkpoint-resume] Muon partition differs from checkpoint (MuonAdamWScope change?) "
                "— starting optimizer state fresh (positional state cannot be re-keyed)", flush=True)
          loaded_optimizer_state["state"] = {}
          _st = {}
      for _idx, _pp in enumerate(_cur_params):
        _ps = _st.get(_idx)
        if _ps is None: continue
        for _k, _v in _ps.items():
          if torch.is_tensor(_v) and _v.dim() > 0 and tuple(_v.shape) != tuple(_pp.shape):
            raise ValueError(
                f'Optimizer-resume: state[{_idx}][{_k}] shape {tuple(_v.shape)} != param shape '
                f'{tuple(_pp.shape)} — count-preserving reorder detected; refusing silent moment re-keying')
    if not groups_match:
      _cur_sizes = [len(g["params"]) for g in current_param_groups]
      _ld_sizes = [len(g.get("params", [])) for g in loaded_param_groups]
      print(f"[checkpoint-resume] optimizer param_groups mismatch "
            f"(current {len(current_param_groups)} groups, sizes {_cur_sizes}; loaded {len(loaded_param_groups)} groups, "
            f"sizes {_ld_sizes}) — substituting current groups, starting optimizer state FRESH (moments/preconditioners "
            f"discarded). Same group count with different sizes = the decay/no_decay partition changed, e.g. a "
            f"checkpoint from before the 2026-09-11 wd_partition fix (trunk norm gains moved to no_decay), or a "
            f"config-gated zero-init module newly enabled/disabled this run (e.g. MoveTokenTrunkMix / MoveTokenRelBias add 1-D no_decay params).", flush=True)
      loaded_optimizer_state["param_groups"] = current_param_groups
      loaded_optimizer_state["state"] = {}
    if config.Opt_Optimizer == 'Muon' and groups_match:
      # Positional-state guard: optimizer state_dicts key per-param state by POSITION
      # within the group, and the Muon group's order is muon_params + adamw_params.
      # If the partition changed vs the checkpoint (e.g. new MuonAdamWScope), that
      # order changes too, so a warm load would re-key moment buffers onto the WRONG
      # params — silent corruption wherever shapes coincide. Detect via per-position
      # use_muon flags; on mismatch start optimizer state fresh (model weights are
      # unaffected; Muon momentum and Adam moments rebuild within a few hundred steps).
      _ld_st = loaded_optimizer_state.get("state", {})
      _cur_flags = [bool(optimizer.state[p]["use_muon"])
                    for grp in optimizer.param_groups for p in grp["params"]]
      _partition_changed = any(
        (_ld_st.get(i, {}).get("use_muon") is not None)
        and (bool(_ld_st[i]["use_muon"]) != cur)
        for i, cur in enumerate(_cur_flags))
      if _partition_changed:
        print("[checkpoint-resume] Muon partition differs from checkpoint "
              "(MuonAdamWScope change?) — starting optimizer state fresh to avoid "
              "positional state misalignment", flush=True)
        loaded_optimizer_state["state"] = {}
    # Config vinner ved resume for ALLE optimizere (bugfunn 2026-08-28: kun
    # Muon-grenen re-asserterte; AdamW/NAdam/SOAP fikk checkpointets gamle
    # weight_decay/betas/eps stille tilbake). Gruppevis capture/restore saa
    # decay/no_decay-splitten bevares.
    _pre_load_hparams = [{k: g[k] for k in g if k != 'params'} for g in optimizer.param_groups]
    optimizer.load_state_dict(loaded_optimizer_state)
    for _g, _pre in zip(optimizer.param_groups, _pre_load_hparams):
      for _k, _v in _pre.items():
        _g[_k] = _v
    if _reinit_fresh:
      # Moments/momentum of the re-initialized params belong to the drifted weights: drop them so they
      # restart lazily (Muon/AdamW create them on first use); keep Muon's per-param routing flags.
      _named = dict(model_nocompile.named_parameters())
      _n_cleared = 0
      for _n in _reinit_fresh:
        _st_p = optimizer.state.get(_named[_n])
        if _st_p:
          for _k in [k for k in _st_p if k not in ('use_muon', 'head_split')]:
            del _st_p[_k]
          _n_cleared += 1
      if IS_MASTER:
        print(f"INFO: ReinitParamsOnResume: optimizer state cleared for {_n_cleared}/{len(_reinit_fresh)} params"
              + (" (the rest had no state: optimizer state already fresh)" if _n_cleared < len(_reinit_fresh) else ""), flush=True)

    # Re-assert construction-time Muon settings that load_state_dict clobbers
    # (or drops entirely on the fresh-state paths above):
    #   1) per-param use_muon flags — step() requires them; loaded positional flags
    #      are stale across partition changes, and the fresh-state paths drop them
    #      entirely (previously step() would have crashed with KeyError).
    #   2) adamw_lr_ratio — a NEW LearningRateBaseHeads must take effect on resume
    #      (the scheduler re-asserts 'lr' from base_lrs every step, but nothing
    #      else re-reads the ratio).
    #   4) momentum / adamw_betas / adamw_eps / wd — same class of problem: these
    #      live in the Muon param_groups, so load_state_dict replaces them with
    #      whatever the checkpoint carried whenever the groups match positionally
    #      (the mismatch path above already substitutes current_param_groups).
    #      Without this, changing MuonMomentum/MuonAdamWEps/Beta*/WeightDecay and
    #      resuming silently keeps the OLD values, while the construction-time
    #      print ~600 lines up claims the new ones. Config wins on resume.
    if config.Opt_Optimizer == 'Muon':
      for _p in muon_params:
        _st = optimizer.state[_p]
        if _st.get("use_muon") is False:  # moved AdamW->Muon: purge stale Adam moments
          for _k in ("step", "moment1", "moment2"):
            _st.pop(_k, None)
        _st["use_muon"] = True
        # 3) head_split specs — construction-time truth (MuonPerHeadAttention) wins
        #    over whatever the checkpoint carried, in both directions. Momentum
        #    buffers are full-matrix under both modes, so they stay warm.
        _spec = optimizer.head_split_specs.get(_p)
        if _spec is not None:
          _st["head_split"] = _spec
        else:
          _st.pop("head_split", None)
      for _p in adamw_params:
        _st = optimizer.state[_p]
        if _st.get("use_muon") is True:   # moved Muon->AdamW: purge stale momentum
          _st.pop("momentum_buffer", None)
        _st["use_muon"] = False
      _hl = getattr(config, 'Opt_LearningRateBaseHeads', None)
      _new_ratio = (float(_hl) / LR) if _hl is not None else 1.0
      _muon_hparams = {
        'adamw_lr_ratio': _new_ratio,
        'hyperball_lr_ratio': _hb_ratio,
        'momentum': _muon_mom,
        'adamw_betas': (config.Opt_Beta1, config.Opt_Beta2),
        'adamw_eps': _muon_aeps,
        'wd': WEIGHT_DECAY,
      }
      for g in optimizer.param_groups:
        for _k, _v in _muon_hparams.items():
          if g.get(_k) != _v:
            print(f"[checkpoint-resume] re-asserting Muon {_k} "
                  f"{g.get(_k)} -> {_v}", flush=True)
            g[_k] = _v

    num_pos = int(loaded["num_pos"]) # N.B. be sure to use a multiple of the batch size
    if os.environ.get('CERES_RESUME_DUMP') and IS_MASTER:
      # test hook (test_bt6_hybrid_resume.py): the model and optimizer state exactly as resumed, before the first step
      _id2n = {id(_p): _n for _n, _p in model_nocompile.named_parameters()}
      torch.save({'model': {k: v.detach().cpu().clone() for k, v in model_nocompile.state_dict().items()},
                  'optimizer': optimizer.state_dict(), 'num_pos': num_pos,
                  'optimizer_names': [_id2n[id(_p)] for _g in optimizer.param_groups for _p in _g['params']]},
                 os.environ['CERES_RESUME_DUMP'])
    print("INFO: LOAD_CHECKPOINT", config.Opt_CheckpointResumeFromFileName, num_pos)
    if config.Opt_LRRewarmPositions > 0:
      _rw_end = config.Opt_LRRewarmStartPos + config.Opt_LRRewarmPositions
      if num_pos < config.Opt_LRRewarmStartPos:
        raise ValueError(f'LRRewarmStartPos {config.Opt_LRRewarmStartPos} lies AFTER the resume position {num_pos}: '
                         f'the rewarm would hit mid-segment (set it to the resume checkpoint position)')
      print(f'INFO: LR rewarm window [{config.Opt_LRRewarmStartPos}, {_rw_end}) '
            f'{"ACTIVE from x%.3f" % _rewarm_factor(num_pos, *_RW) if num_pos < _rw_end else "already passed (no effect)"}', flush=True)

    # NB (runde-4-dok): en resume starter shard-sekvensen fra fil 0 igjen —
    # tidligste data re-trenes. Det gamle NUM_POS_TO_SKIP-maskineriet var doedt
    # (aldri lest) og er fjernet; A/B mellom resumed og kontinuerlig kjoering
    # maa ta hoyde for replay av tidlige shards.
    # Drop every alias of the checkpoint tensors too (2026-11-04): _ckpt_model_sd (new_state_dict on LoRA) kept the model state dict
    # on the GPU after `del loaded` (~1 GB per rank), and the resumed 12x3 OOM'd on GPU0 at its first ckpt export.
    _ckpt_model_sd = _ckpt_emb_w = new_state_dict = loaded_optimizer_state = None
    del loaded
    gc.collect()
    torch.cuda.empty_cache()

  # ----------------------------------------------------------------------
  # KL-anchor reference model (optional, RLHF-style fine-tuning regularizer).
  # When config.Opt_KLAnchorRefCheckpoint is set and at least one beta > 0,
  # we load a frozen vanilla CeresNet from the reference checkpoint. Its forward
  # outputs are used as soft targets for KL regularization terms added to the
  # per-batch loss. Reference is NOT compiled, NOT wrapped by fabric.setup,
  # NOT under DDP — pure eval-mode bf16 per rank with no autograd graph.
  # ----------------------------------------------------------------------
  ref_model = None
  kl_active = (config.Opt_KLAnchorRefCheckpoint is not None
               and config.Opt_KLAnchorRefCheckpoint != ""
               and (float(config.Opt_KLAnchorPolicyWeight) > 0.0
                    or float(config.Opt_KLAnchorValueWeight) > 0.0))
  if kl_active:
    print(f"INFO: KL_ANCHOR_REF {config.Opt_KLAnchorRefCheckpoint} "
          f"beta_pol={config.Opt_KLAnchorPolicyWeight} beta_val={config.Opt_KLAnchorValueWeight}")
    # Build a vanilla CeresNet for the reference. Temporarily clear LoRA/GTAB
    # env vars so the reference is constructed without adapters even if the
    # trainable model uses them. Reference must match the saved ckpt's arch.
    _saved_env_keys = ('CERES_LORA_ATTN_RANK_DIV', 'CERES_LORA_FFN_RANK_DIV',
                       'CERES_LORA_TRANSFORMER_RANK_DIV', 'CERES_LORA_HEADFRONT_RANK_DIV',
                       'CERES_LORA_SMOLGEN_RANK_DIV', 'CERES_GTAB',
                       'CERES_LORA_LAYER_MIN', 'CERES_LORA_LAYER_MAX')
    _saved_env = {k: os.environ.get(k, None) for k in _saved_env_keys}
    _saved_lora_div = config.Opt_LoRARankDivisor
    try:
      for k in _saved_env_keys:
        os.environ.pop(k, None)
      config.Opt_LoRARankDivisor = 0
      # Pass the same loss weights as the trainable model so architecture matches
      # the saved checkpoint exactly (heads are conditionally constructed based on
      # whether their loss weight is > 0). Reference is never used for loss compute,
      # but its forward must produce the same shapes as the trainable's forward.
      ref_model = CeresNet(None, config,  # writer=None: ref model never logs
                           policy_loss_weight=config.Opt_LossPolicyMultiplier,
                           value_loss_weight=config.Opt_LossValueMultiplier,
                           moves_left_loss_weight=config.Opt_LossMLHMultiplier,
                           unc_loss_weight=config.Opt_LossUNCMultiplier,
                           value2_loss_weight=config.Opt_LossValue2Multiplier,
                           q_deviation_loss_weight=config.Opt_LossQDeviationMultiplier,
                           value_diff_loss_weight=config.Opt_LossValueDMultiplier,
                           value2_diff_loss_weight=config.Opt_LossValue2DMultiplier,
                           action_loss_weight=config.Opt_LossActionMultiplier,
                           uncertainty_policy_weight=config.Opt_LossUncertaintyPolicyMultiplier,
                           action_uncertainty_loss_weight=config.Opt_LossActionUncertaintyMultiplier,
                           q_ratio=config.Data_FractionQ)
    finally:
      config.Opt_LoRARankDivisor = _saved_lora_div
      for k, v in _saved_env.items():
        if v is not None:
          os.environ[k] = v
    ref_loaded = torch.load(config.Opt_KLAnchorRefCheckpoint, map_location=device)
    # strict=False: the saved checkpoint may contain extra heads (e.g. value2_head)
    # that the current config doesn't enable — those keys are unused by the reference
    # forward (only policy_out and value_out matter for KL) and can be discarded.
    # Missing keys would still indicate a real mismatch — log them for visibility.
    ref_load_result = ref_model.load_state_dict(ref_loaded["model"], strict=False)
    # Runde-4 (to agenter konvergerte): MISSING keys betyr at referansen har
    # TILFELDIG initialiserte lag — ankeret ville regularisere mot delvis
    # stoey hele kjoeringen. Hard feil; unexpected er fortsatt ok aa droppe.
    if ref_load_result.missing_keys:
      raise ValueError(f'KL-anchor reference mismatch: {len(ref_load_result.missing_keys)} missing keys '
                       f'(first: {ref_load_result.missing_keys[:5]}) — reference would be partially RANDOM. '
                       f'Align the ref config/checkpoint.')
    if ref_load_result.unexpected_keys:
      print(f"INFO: KL_ANCHOR_REF_LOAD unexpected={len(ref_load_result.unexpected_keys)} (discarded)")
    del ref_loaded
    ref_model = ref_model.to(device).to(torch.bfloat16)
    ref_model.eval()
    for p in ref_model.parameters():
      p.requires_grad_(False)
    print("INFO: KL_ANCHOR_REF_LOADED")

  # compute batch sizes
  batch_size_opt = config.Opt_BatchSizeBackwardPass
  assert batch_size_opt >= batch_size_forward and batch_size_opt % batch_size_forward == 0, 'data batch size must be be multiple of optimization batch size'
  num_batches_gradient_accumulate = batch_size_opt // batch_size_forward
  batch_accumulation_counter = 0
  last_save_model_pos = 0

  # Pass the raw module (LossCalculator just stores the ref for metadata; the
  # DDP wrapper would not expose CeresNet's custom attributes).
  loss_calc = LossCalculator(core)

  # INT8 Quantization-Aware Training (QAT). Env-gated (CERES_QAT_INT8) so no
  # config-schema / C# change. Swaps every nn.Linear -> FakeQuantLinear in place
  # (preserves Parameter identity, so the already-built optimizer is unaffected;
  # frozen-range mode adds no new params). Fake-quant is gated on training mode,
  # so save_model()'s eval() export stays clean FP16; the real INT8 QDQ is then
  # applied by scripts/qdq_export.py at deploy. Intended use: short KL-anchor
  # distillation fine-tune (Opt_KLAnchorRefCheckpoint = the FP teacher) of the
  # from_onnx flagship checkpoint, so the weights become INT8-robust. The
  # reference/teacher model is NOT converted (only model_nocompile).
  QAT_ENABLED = int(os.environ.get('CERES_QAT_INT8', '0') or 0) > 0
  QAT_CALIB_POS = int(os.environ.get('CERES_QAT_CALIB_POS', '200000') or 200000)
  # Calibrate for CERES_QAT_CALIB_POS positions measured FROM THE CURRENT num_pos
  # (0 on a fresh run, the checkpoint step on a resume). Without the resume offset
  # a resumed QAT run would freeze on step 0 (num_pos already >> calib_pos) with
  # uncalibrated (range=1.0) activation buffers.
  QAT_FREEZE_AT = num_pos + QAT_CALIB_POS
  if QAT_ENABLED:
    import fake_quant
    _qat_pct = float(os.environ.get('CERES_QAT_PERCENTILE', '99.999') or 99.999)
    _qat_excl = [s for s in os.environ.get('CERES_QAT_EXCLUDE', '').split(',') if s]
    _qat_wonly = int(os.environ.get('CERES_QAT_WEIGHTS_ONLY', '0') or 0) > 0
    _qat_wfrozen = int(os.environ.get('CERES_QAT_FROZEN_WSCALE', '0') or 0) > 0
    _nq, _ne = fake_quant.convert_to_fake_quant(
        model_nocompile, percentile=_qat_pct, exclude=_qat_excl,
        quant_weights=True, quant_acts=(not _qat_wonly),
        freeze_weight_scales=_qat_wfrozen)
    print(f"INFO: QAT_INT8 enabled — converted {_nq} nn.Linear "
          f"(excluded {_ne}); percentile={_qat_pct} weights_only={_qat_wonly} "
          f"frozen_wscale={_qat_wfrozen} "
          f"calib_pos={QAT_CALIB_POS} freeze_at_pos={QAT_FREEZE_AT}", flush=True)

  model.train()

  wdl_reverse = torch.tensor([2, 1, 0]) # for reversing perspective on WDL
  

  _last_show_losses_pos = 0
  _moe_log_sum, _moe_log_top1, _moe_log_n = 0.0, 0.0, 0   # FFN MoE: interval accumulators for the MOE: status line
  # One-off profiler window (config Exec ProfileSteps / ProfileStartBatch), rank 0 only. Measures where the
  # step time goes: CPU-side op dispatch vs GPU kernel time vs waiting for the dataloader.
  _prof_n = int(getattr(config, 'Exec_ProfileSteps', 0) or 0) if IS_MASTER else 0
  _prof_start = int(getattr(config, 'Exec_ProfileStartBatch', 300) or 300)
  _prof = None
  _prof_wait = [0.0]
  def _timed_batches(it):
    # accumulates the time spent inside the dataloader's next() while a profile window is open
    it = iter(it)
    while True:
      _t = time.time()
      try:
        b = next(it)
      except StopIteration:
        return
      if _prof is not None:
        _prof_wait[0] += time.time() - _t
      yield b
  # HistoryMaskFraction (data config; history_mask.py): the mask draws from its OWN generator on the device, seeded
  # from the run's TorchSeed and the rank -- every DDP rank masks differently (the ranks otherwise seed identically)
  # and no other random draw of the run moves when the option is switched on.
  HISTORY_MASK_FRACTION = float(getattr(config, 'Data_HistoryMaskFraction', 0) or 0)
  _hm_masked = _hm_seen = 0
  # Cross-rank interval averages ('avg/...' in TensorBoard, AVG line in the log). The TRAIN line and the per-batch
  # scalars come from rank 0 alone, i.e. from the few shards its own dataset workers read. The collective below runs
  # on the show_losses cadence, which every rank reaches in the same iteration as long as num_pos advances the same
  # on all of them; hard replay breaks that (replayed rows are not counted), so there the average stays local.
  _avg_prev = None
  _avg_collective = IS_DISTRIBUTED and HARD_REPLAY_SIZE == 0
  _avg_dev = torch.device('cpu') if (IS_DISTRIBUTED and dist.get_backend() == 'gloo') else device
  _hm_generator = None
  if HISTORY_MASK_FRACTION > 0 and not config.Exec_ExportOnly:
    from history_mask import apply_history_mask, make_history_mask_generator
    _hm_generator = make_history_mask_generator(device, _torch_seed if _torch_seed not in (None, '') else None, RANK)
    print(f'[train] HISTORY MASK: each training position has its history hidden with probability '
          f'{HISTORY_MASK_FRACTION:g} (history boards 1..7 := current board, repetition flags := 0; '
          f'own random stream per rank)', flush=True)
  elif config.Exec_ExportOnly:
    HISTORY_MASK_FRACTION = 0.0

  # Train Network
  for batch_idx, (batch) in enumerate(_timed_batches(dataloader) if _prof_n > 0 else dataloader):
    if (num_pos >= MAX_POSITIONS and not config.Exec_ExportOnly):
        break
    if _prof_n > 0:
      if batch_idx == _prof_start:
        torch.cuda.synchronize()
        _prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA])
        _prof.__enter__()
        _prof_t0 = time.time()
      elif _prof is not None and batch_idx == _prof_start + _prof_n:
        torch.cuda.synchronize()
        _prof_wall = time.time() - _prof_t0
        _prof.__exit__(None, None, None)
        _ka = _prof.key_averages()
        _cpu_self = sum(e.self_cpu_time_total for e in _ka) / 1e6
        _gpu_self = sum(getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0)) for e in _ka) / 1e6
        _launch = sum(e.count for e in _ka if e.key in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC',
                                                        'cudaGraphLaunch', 'cudaMemcpyAsync'))
        _summary = (f'[profile] {_prof_n} micro-batches (from #{_prof_start}): wall {_prof_wall:.2f}s | '
                    f'dataloader wait {_prof_wait[0]:.2f}s | CPU self-time (all ops) {_cpu_self:.2f}s | '
                    f'GPU kernel time {_gpu_self:.2f}s ({100 * _gpu_self / max(_prof_wall, 1e-9):.0f}% of wall) | '
                    f'kernel launches + memcpys {_launch:,} ({_launch / _prof_n:,.0f} per micro-batch)')
        _sort_dev = 'self_device_time_total' if hasattr(_ka[0], 'self_device_time_total') else 'self_cuda_time_total'
        _path = os.path.join(OUTPUTS_DIR, 'logs', f'{config.Exec_ID}_profile.txt')
        with open(_path, 'w') as _f:
          _f.write(_summary + '\n\n== by self CPU time ==\n')
          _f.write(_ka.table(sort_by='self_cpu_time_total', row_limit=40))
          _f.write('\n\n== by self GPU time ==\n')
          _f.write(_ka.table(sort_by=_sort_dev, row_limit=40))
        print(_summary + f' -> {_path}', flush=True)
        _prof, _prof_n = None, 0

    # Move the freshly-fetched batch to GPU. Replaces Lightning's recursive
    # auto-move; with pin_memory=True these are true async DMA transfers.
    batch = _move_batch_to_device(batch, device)
    _stream_tag = _pop_stream_tags(batch)
    if _stream_tag is not None:
      _ds_track(_stream_tag, RANK)

    # HistoryMaskFraction (data config, 2026-12-04; history_mask.py): hide the history of a random share of this
    # training batch's positions, in place on the device, before anything reads the squares (hard-replay intake
    # therefore stores a position as the net saw it). One place for TPGDataset and DirectFromV6 batches.
    if HISTORY_MASK_FRACTION > 0:
      for _hm_sub in ([batch] if isinstance(batch, dict) else batch):
        _hm_masked += apply_history_mask(_hm_sub['squares'], HISTORY_MASK_FRACTION, _hm_generator)
        _hm_seen += _hm_sub['squares'].shape[0]

    model.train()

    # QAT: observe activation ranges for the first CERES_QAT_CALIB_POS positions,
    # then freeze them (cheap no-op after the one-time freeze).
    if QAT_ENABLED:
      fake_quant.freeze_if_ready(model_nocompile, num_pos, QAT_FREEZE_AT)

    # Periodically log statistics. Interval-passed, NOT modulo: since replayed
    # rows no longer count toward num_pos, the counter advances in uneven steps
    # once injection starts, and `num_pos % 65536 == 0` then simply never fires
    # again — every TB stat silently stopped for the rest of the run (observed
    # in smoke_rep5: zero hard_replay metrics after the 50% switch-on).
    show_losses = (num_pos - _last_show_losses_pos) >= (1024 * 64)
    if show_losses:
      _last_show_losses_pos = num_pos
      if HISTORY_MASK_FRACTION > 0 and _hm_seen > 0:
        core._log("history_mask_share", float(_hm_masked) / _hm_seen, step=num_pos)   # realised share since the last log
        _hm_masked = _hm_seen = 0
      _avg_now = loss_calc.totals()
      _avg_d = torch.tensor([_a - _b for _a, _b in zip(_avg_now, _avg_prev or [0.0] * len(_avg_now))], dtype=torch.float32)
      _avg_prev = _avg_now
      if _avg_collective:
        _avg_d = _avg_d.to(_avg_dev)
        dist.all_reduce(_avg_d, op=dist.ReduceOp.SUM)   # every rank, same iteration
      _avg = dict(zip(loss_calc.AVG_FIELDS, _avg_d.tolist()))
      if IS_MASTER and _avg['COUNT'] > 0:
        _avg_n = _avg['COUNT']
        _avg_out = {_f.lower(): _avg[_f] / _avg_n for _f in loss_calc.AVG_FIELDS if not _f.endswith('COUNT') and _f != 'VALUE_DIFF_LOSS'}
        if _avg['VALUE_DIFF_COUNT'] > 0:
          _avg_out['value_diff_loss'] = _avg['VALUE_DIFF_LOSS'] / _avg['VALUE_DIFF_COUNT']
        for _k, _v in _avg_out.items():
          writer.add_scalar('avg/' + _k, _v, num_pos)
        writer.add_scalar('avg/batches', _avg_n, num_pos)
        # value loss, policy loss, value accuracy, policy accuracy, batches averaged over (all ranks)
        print('AVG:', num_pos, ',', _avg_out['value_loss'], ',', _avg_out['policy_loss'], ',', _avg_out['value_acc'], ',',
              _avg_out['policy_acc'], ',', int(_avg_n), flush=True)

    is_accumulating = ((batch_accumulation_counter + 1) % num_batches_gradient_accumulate) != 0

    # Arm the gradient-conflict probe for this micro-batch (see setup block). Measured
    # on the FIRST micro-batch of an accumulation group: one micro-batch is a fair
    # sample of the angle, and probing the last one would mean differentiating a graph
    # that the accumulated backward is about to consume. Must be set before the forward,
    # since compute_loss builds the per-family subtotals only when armed.
    if GC_PROBE_STEPS > 0:
      core._gc_probe_now = (batch_accumulation_counter % num_batches_gradient_accumulate == 0) \
                           and (_gc_opt_steps % GC_PROBE_STEPS == 0)
      core._gc_policy_loss = None
      core._gc_value_loss = None
    # DDP gradient-accumulation: suppress the cross-rank all-reduce on every micro-
    # step EXCEPT the last one of an accumulation window (this is exactly what
    # model.no_sync() toggles; setting the flag avoids re-indenting the forward
    # block). On the final, non-accumulating micro-step the flag is True, so the
    # backward all-reduces the summed gradients once. No-op in single-GPU mode.
    #
    # ⚠ NOT under static_graph: the no_sync path is explicitly unsupported there
    # (PyTorch docs), and the combination dies inside the reducer with
    # "expect_autograd_hooks_ INTERNAL ASSERT FAILED" on the first accumulating
    # backward — which every production config hits, since they accumulate
    # (512 forward / 4096 backward = 8 micro-steps). Leaving sync ON every
    # micro-step is mathematically IDENTICAL: each micro-step all-reduces (i.e.
    # averages across ranks) its own gradients and accumulates them into .grad,
    # and sum-over-microsteps of mean-over-ranks == mean-over-ranks of
    # sum-over-microsteps. The only cost is one all-reduce per micro-step
    # instead of one per optimizer step — bandwidth, not correctness.
    if IS_DISTRIBUTED and not DDP_STATIC_GRAPH and not MANUAL_GRAD_SYNC:
      model.require_backward_grad_sync = (not is_accumulating)
    # Autocast handles bf16-mixed precision (Fabric did this implicitly via
    # precision='bf16-mixed').
    _amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if USE_AUTOCAST else contextlib.nullcontext()
    with _amp_ctx:
      this_lr = scheduler.get_last_lr()[0]

      if config.Exec_ExportOnly:
        assert config.Opt_CheckpointResumeFromFileName is not None, "ExportOnly specified but no checkpoint file specified"
        print("Exporting to files with postexport suffix....")
        # Export OUTSIDE autocast: tracing under autocast(bf16) bakes BF16-typed
        # ops into the ONNX graph (TRT's Mish importer rejects BF16); the regular
        # interval saves run outside the autocast region and are clean.
        with torch.amp.autocast('cuda', enabled=False):
          save_model(NAME, OUTPUTS_DIR, config, model_nocompile, state, "postexport", True)
        print("INFO: EXIT_STATUS", "SUCCESS")
        exit(3)

      if COMPUTE_FLOPS and not FLOPS_CALCULATED and torch.cuda.is_available():
        calc_flops(model_nocompile.to(torch.float), batch[0], loss_calc, optimizer, num_pos, config.Opt_BatchSizeForwardPass, calc_backward=False)
        calc_flops(model_nocompile.to(torch.float), batch[0], loss_calc, optimizer, num_pos, config.Opt_BatchSizeForwardPass, calc_backward=True)
        optimizer.zero_grad()
        FLOPS_CALCULATED = True

        
      # Reset per ITERATION at loop level, not inside the BOARDS_PER_BATCH==1
      # branch: Python does not scope by block, so a branch-local init would
      # leave the PREVIOUS step's value visible to the position count below,
      # and would be undefined entirely on the BOARDS_PER_BATCH>1 path where
      # hard replay is not implemented at all.
      _replay_entries = []
      if BOARDS_PER_BATCH == 1:
        batch = batch[0]
        is_secondary_batch = bool(batch.pop('is_secondary', False))
        num_processing_now = batch['squares'].shape[0]

        # Hard-replay INJECTION (see setup block): swap buffered hard rows into
        # this primary batch before the forward pass. Batched per KEY (one stack
        # + one H2D transfer per tensor key) instead of per row x key — the naive
        # loop cost ~1000 small dispatches/step.
        _replay_slots = None
        # Start delay: the hard set turns over early, so focusing before the net
        # has matured spends the budget on rows ordinary training resolves anyway
        # (see config.py for the measured turnover).
        _hr_on = (HARD_REPLAY_SIZE > 0 and num_pos / MAX_POSITIONS >= HARD_REPLAY_START_FRAC)
        # Inject-EMA oppdateres FØR buffer-guarden: ellers fryser den på sin
        # siste verdi når bufferet tømmes, og de to diagnosene som skal avsløre
        # sult rapporterer helse nøyaktig ved sult.
        if _hr_on and not is_secondary_batch:
          _hr_inject_ema = 0.99 * _hr_inject_ema  # decays; re-added below on injection
        if _hr_on and not is_secondary_batch and _hard_replay_buf:
          _rb = batch['squares'].shape[0]
          _rcap = int(_rb * HARD_REPLAY_FRAC)
          if HARD_REPLAY_REUSE_TARGET > 0 and _hr_intake_ema is not None:
            # Target x realised admissions, CAPPED by HardReplayFraction. The cap
            # binds while admissions are plentiful (early: lower reuse, more
            # variety); the target binds once the floor makes them scarce.
            _rk = min(int(round(HARD_REPLAY_REUSE_TARGET * _hr_intake_ema)), _rcap)
          else:
            _rk = _rcap
          # Floor at 1 whenever the buffer is non-empty: at 0 the eviction paths
          # below never run and the buffer would freeze full of stale entries
          # while `hard_replay_buffer_fill` still looked healthy.
          _rk = min(max(_rk, 1), len(_hard_replay_buf))
          # Min-population gate: right after switch-on the buffer holds a
          # handful of entries, and _rk clamped to len(buf) would inject EVERY
          # entry into EVERY micro-batch of the accumulation window — one row
          # contributing 8x to a single optimizer step at full LR, while its
          # 'uses' burns toward MaxReuse in one window. Wait until the buffer
          # can cover a full injection quota (fills in a few steps).
          if len(_hard_replay_buf) < _rcap:
            _rk = 0
          # Key-signature matching: under sidecar 'auto' modes, batches from
          # different shards can carry different target-key sets — an entry may
          # only be injected into a batch with the SAME tensor keys (otherwise the
          # victim row's survival/censored/provenance targets would silently
          # label the replayed position).
          _bsig = frozenset(_k for _k, _v in batch.items() if torch.is_tensor(_v))
          # randperm, NOT randint: with-replacement sampling injects one entry
          # into several slots of the SAME micro-batch. randperm fixes only that
          # granularity — the same entry can still recur across the micro-batches
          # of one accumulation window (~5-6% of injected rows at steady state),
          # which the min-population gate above keeps bounded; a per-window draw
          # would remove it entirely if it ever proves to matter.
          _picks0 = torch.randperm(len(_hard_replay_buf))[:_rk].tolist()
          _sel = [(_bi, _hard_replay_buf[_bi]) for _bi in _picks0
                  if _hard_replay_buf[_bi]['sig'] == _bsig]
          if _sel:
            _picks = [_bi for _bi, _ in _sel]
            _entries = [_e for _, _e in _sel]
            _replay_slots = torch.randperm(_rb)[:len(_entries)]
            _replay_entries = _entries
            _slots_dev = _replay_slots.to(batch['squares'].device)
            for _k in _entries[0]['rows']:
              _stk = torch.stack([_e['rows'][_k] for _e in _entries])
              batch[_k][_slots_dev] = _stk.to(batch[_k].device, non_blocking=True)
            for _e in _entries:
              _e['uses'] += 1
              _e['miss'] = 0
            _hr_inject_ema += 0.01 * len(_entries)
            _hr_displaced_total += len(_entries)
          else:
            _picks = []
          # ONE combined descending eviction pass over every index touched this
          # step. Two separate passes would leave the second dereferencing indices
          # the first had already swap-removed (IndexError, and under DDP a hang
          # rather than a clean crash, since the other ranks stay in all-reduce).
          _missed = set(_picks0) - set(_picks)
          for _bi in _missed:
            _hard_replay_buf[_bi]['miss'] += 1
          _dead = {_bi for _bi in _picks0
                   if _hard_replay_buf[_bi]['uses'] >= HARD_REPLAY_MAX_REUSE
                   or _hard_replay_buf[_bi]['miss'] >= HARD_REPLAY_MISS_LIMIT}
          for _bi in _dead:
            _hard_replay_buf[_bi]['gone'] = True
          for _bi in sorted(_dead, reverse=True):
            _hard_replay_buf[_bi] = _hard_replay_buf[-1]
            _hard_replay_buf.pop()

        if _CUDA_GRAPHS:
          _cg_prime_monitor_stashes()
          # A new CUDA-graph step only at the START of an accumulation window: the gradients accumulated by the
          # window's earlier micro-batches are outputs of their backward graphs and must stay valid until the
          # optimizer step (marking every forward overwrites them: "overwritten by a subsequent run" in backward).
          if batch_accumulation_counter % num_batches_gradient_accumulate == 0:
            torch.compiler.cudagraph_mark_step_begin()
        policy_out, value_out, moves_left_out, unc_out, value2_out, q_deviation_lower, q_deviation_upper, uncertainty_policy_out, _, _, _ = model(batch['squares'], None)
        if _CUDA_GRAPHS:
          _cg_own_monitor_stashes()

        # Per-stream loss routing: for secondary-corpus batches, temporarily swap the
        # loss weights on `core` (compute_loss reads self.*_loss_weight at call time;
        # the forward above already ran, so head construction/routing is unaffected).
        _use_overrides = is_secondary_batch and bool(SECONDARY_WEIGHT_OVERRIDES)
        if _use_overrides:
          _saved_w = {attr: getattr(core, attr) for attr in SECONDARY_WEIGHT_OVERRIDES}
          for attr, value in SECONDARY_WEIGHT_OVERRIDES.items():
            setattr(core, attr, value)
        try:
          loss = core.compute_loss(loss_calc, batch, policy_out, value_out, moves_left_out, unc_out,
                                    value2_out, q_deviation_lower, q_deviation_upper, uncertainty_policy_out,
                                    None, None,
                                    None, None,
                                    None,
                                    0, num_pos, this_lr, show_losses)
        finally:
          if _use_overrides:
            for attr, value in _saved_w.items():
              setattr(core, attr, value)

        # Mirror-consistency value regularizer (see setup block above).
        # PRIMARY batches only: secondary (puzzle) batches must neither receive
        # value-side mirror gradients (policy-only phases!) nor feed the
        # thermostat's level with a different distribution. Hysteresis: in
        # dormant mode the term runs (and enforces) only on the final
        # micro-batch of every MIRROR_PROBE_STEPS-th OPTIMIZER step (counter
        # deliberately matches the config doc's units under grad accumulation).
        _mirror_run_now = MIRROR_CONS_WEIGHT > 0 and not is_secondary_batch
        if MIRROR_PROBE_STEPS > 0:
          if not is_accumulating:
            _mirror_step += 1
          if _mirror_run_now and not _mirror_active:
            _mirror_run_now = (not is_accumulating) and (_mirror_step % MIRROR_PROBE_STEPS == 0)
        if _mirror_run_now:
          _sq = batch['squares']
          _elig = (_sq[:, 0, 112:116].sum(dim=-1) == 0).nonzero(as_tuple=True)[0]
          if _elig.numel() > 0:
            _k = max(1, int(_sq.shape[0] * MIRROR_CONS_FRAC))
            _pick = _elig[torch.randint(_elig.numel(), (_k,), device=_elig.device)]
            if _mirror_perm64_t.device != _sq.device:
              _mirror_perm64_t = _mirror_perm64_t.to(_sq.device)
            _msq = _sq[_pick][:, _mirror_perm64_t, :]
            _msq[:, :, 129:137] = torch.flip(_msq[:, :, 129:137], dims=[-1])
            # The second forward re-stashes gate/TSB diagnostics with the
            # mirror-subset shapes; the gate-sparsity regularizers consume them
            # AFTER this block, so preserve the main-batch stashes across it.
            _sav_gate = getattr(core, '_last_gate_value', None)
            _sav_tsb = getattr(core, '_last_tsb_gates', None)
            _sav_moe = (getattr(core, '_last_moe_aux', None), getattr(core, '_last_moe_top1', None))
            _, _mv_out, _, _, _, _, _, _, _, _, _ = model(_msq, None)
            core._last_gate_value = _sav_gate
            core._last_tsb_gates = _sav_tsb
            core._last_moe_aux, core._last_moe_top1 = _sav_moe
            _lp_o = torch.log_softmax(value_out[_pick].float(), dim=-1)
            _lp_m = torch.log_softmax(_mv_out.float(), dim=-1)
            _p_o, _p_m = _lp_o.exp(), _lp_m.exp()
            _mc_loss = 0.5 * ((_p_o * (_lp_o - _lp_m)).sum(-1) + (_p_m * (_lp_m - _lp_o)).sum(-1)).mean()
            loss = loss + MIRROR_CONS_WEIGHT * _mc_loss
            if MIRROR_PROBE_STEPS > 0:
              _mcv = float(_mc_loss.detach())
              # Active mode: slow smoothing over per-step measurements.
              # Dormant mode: probes are sparse — blend fast AND let a single
              # raw probe above High reactivate immediately (a 0.98-smoothed
              # level would need ~85 probes to cross the threshold).
              _mom = 0.98 if _mirror_active else 0.5
              _mirror_level = _mcv if _mirror_level is None else _mom * _mirror_level + (1 - _mom) * _mcv
              if _mirror_active and _mirror_level < MIRROR_AUTO_LOW:
                _mirror_active = False
                print(f'[train] mirror-consistency DORMANT (level {_mirror_level:.5f} < {MIRROR_AUTO_LOW}); probing every {MIRROR_PROBE_STEPS} steps')
              elif not _mirror_active and _mcv > MIRROR_AUTO_HIGH:
                _mirror_active = True
                print(f'[train] mirror-consistency REACTIVATED (probe {_mcv:.5f} > {MIRROR_AUTO_HIGH})')
            if show_losses:
              core._log("value_mirror_cons_loss", _mc_loss, step=num_pos)
              if MIRROR_PROBE_STEPS > 0 and _mirror_level is not None:
                core._log("value_mirror_cons_level", _mirror_level, step=num_pos)
                core._log("value_mirror_cons_active", 1.0 if _mirror_active else 0.0, step=num_pos)

        # Hard-replay INTAKE: score the fresh (non-replayed) rows with the
        # configured selector (valuekl: per-sample value1-KL; topn: top-N margin
        # with eligibility gates) and buffer the ones above the mode's floor.
        # CPU copies, ~40KB/row.
        # Gate INTAKE on the start delay too, not just injection: filling the
        # buffer from step 0 would stock it with rows an immature net found
        # hard, and 54.3% of those fall below the floor on their own by the
        # end (measured). Replay would then switch on against a stale set —
        # exactly what the delay exists to avoid. Fill costs ~40 steps.
        if _hr_on and not is_secondary_batch:
          with torch.no_grad():
            _vt = (batch['wdl_q'].float() * core.q_ratio
                   + batch['wdl_deblundered'].float() * (1.0 - core.q_ratio))
            _hce = torch.nn.functional.cross_entropy(value_out.float(), _vt, reduction='none')
            _htt = torch.clamp(_vt + 1e-6, min=1e-6)
            _hkl = _hce + (_htt * torch.log(_htt)).sum(dim=-1)
            if HARD_REPLAY_SELECTOR == 'topn':
              # Score = top-3 MARGIN in logit space: logit(3rd best legal move)
              # minus logit(target's best move). >0 = the clear best move is NOT
              # in the net's top-3 (admit); more negative = contained by a wider
              # margin (exit on re-score below -ExitMargin). Rows failing the
              # eligibility gates (no clear solution, or drawish so the target
              # argmax is search noise) are forced to -1e9: never admitted, and
              # replayed rows always pass the gates since their (buffered)
              # targets were eligible at admission. NOTE: _hkl above is still
              # computed first because the fresh/replay VALUE diagnostics below
              # remain KL-based in both modes; only selection switches scale.
              _tn_tgt = batch['policies'].float()
              # "Ranked moves" = search-VISITED moves (target > 0), a legality
              # proxy — same convention as losses.py and the offline calibration
              # (top3_crit.py); strictly conservative vs true legality. Changing
              # this to a real legal mask would silently invalidate the measured
              # pbest/absq calibration.
              _tn_pol = policy_out.float()
              _tn_pol.masked_fill_(_tn_tgt <= 0, -1e9)
              _tn_pmax, _tn_best = _tn_tgt.max(dim=-1)
              _tn_nth = _tn_pol.topk(HARD_REPLAY_TOPN, dim=-1).values[:, HARD_REPLAY_TOPN - 1]
              _tn_bestlogit = _tn_pol.gather(1, _tn_best.unsqueeze(1)).squeeze(1)
              # Clamp: an +inf margin (saturated logits on exactly the rows this
              # selector admits) would pass admission, pass the NaN guard, and
              # fail every floor comparison forever — an immortal entry pinning
              # the score metric at inf. Logit margins beyond +-100 carry no
              # information anyway.
              _tn_margin = torch.clamp(torch.nan_to_num(_tn_nth - _tn_bestlogit,
                                                        nan=-1e9, posinf=100.0, neginf=-1e9),
                                       min=-1e9, max=100.0)
              _wq = batch['wdl_q'].float()
              _tn_elig = ((_tn_pmax > HARD_REPLAY_TN_PBEST)
                          & ((_wq[:, 0] - _wq[:, 2]).abs() > HARD_REPLAY_TN_MINABSQ))
              _hsel = torch.where(_tn_elig, _tn_margin,
                                  torch.full_like(_tn_margin, -1e9))
            else:
              _hsel = _hkl

            # Separate fresh-vs-replayed diagnostics: batch metrics are
            # composition-shifted by the injected hard rows, so log each subset
            # on its own. The fresh numbers are the ones comparable to other
            # runs; the replay-vs-fresh gap shows what the revisits teach.
            if show_losses:
              _vmatch = (value_out.argmax(dim=-1) == _vt.argmax(dim=-1)).float() * 100.0
              if _replay_slots is not None:
                _repm = torch.zeros(_hkl.shape[0], dtype=torch.bool, device=_hkl.device)
                _repm[_replay_slots.to(_hkl.device)] = True
                core._log("value_kl_fresh", _hkl[~_repm].mean(), step=num_pos)
                core._log("value_kl_replay", _hkl[_repm].mean(), step=num_pos)
                core._log("value_acc_fresh", _vmatch[~_repm].mean(), step=num_pos)
                core._log("value_acc_replay", _vmatch[_repm].mean(), step=num_pos)
              else:
                core._log("value_kl_fresh", _hkl.mean(), step=num_pos)
                core._log("value_acc_fresh", _vmatch.mean(), step=num_pos)

            if _replay_slots is not None:
              # RE-SCORE the injected rows: 'kl' is otherwise an admission-time
              # snapshot, so at a reuse target of N most of the budget would go to
              # rows the net has since learned. Their current KL is already here.
              _rsl = _replay_slots.to(_hsel.device)
              _cur = _hsel[_rsl].detach().float().cpu().tolist()
              for _n, _e in enumerate(_replay_entries):
                # NaN fails every comparison, so a NaN kl would make the entry
                # immortal (never floor-dropped) and poison buffer_kl_mean for
                # the rest of the run. Force NaN to below the drop floor.
                _e['kl'] = _cur[_n] if _cur[_n] == _cur[_n] else -1e9
              if HARD_REPLAY_MIN_KL > 0 or HARD_REPLAY_SELECTOR == 'topn':
                # HYSTERESIS: drop well BELOW the admission floor, not at it.
                # Dropping at the same threshold churns entries out after ~1 use
                # (simulated realised reuse 5.2/3.1/2.0 against a target of 8 at
                # 30/50/80% re-score-below-floor rates) and starves the buffer.
                _dfloor = (-HARD_REPLAY_TN_EXIT if HARD_REPLAY_SELECTOR == 'topn'
                           else 0.5 * HARD_REPLAY_MIN_KL)
                # Only re-scored entries can have moved below the drop floor
                # (everything else was admitted at >= MinKL > 0.5*MinKL and its
                # stored kl has not changed since), so gate the O(buffer) scan
                # behind an O(_rk) test — it fires rarely, not every step.
                # 'gone' skips entries MaxReuse-evicted at injection this step:
                # their (collapsed) re-score would otherwise trip this gate and
                # walk the O(buffer) scan on steps where nothing can drop.
                if any(_e['kl'] <= _dfloor and not _e.get('gone')
                       for _e in _replay_entries):
                  _drop = sorted((_bi for _bi, _e in enumerate(_hard_replay_buf)
                                  if _e['kl'] <= _dfloor and _e['uses'] > 0), reverse=True)
                  for _bi in _drop:
                    _hard_replay_buf[_bi] = _hard_replay_buf[-1]
                    _hard_replay_buf.pop()
              _hsel[_rsl] = -1e9                            # replayed rows never re-enter
            # Intake quota stays at HardReplayFraction so the ABSOLUTE FLOOR does
            # the selecting. Sizing it as FRAC/ReuseTarget instead would cap
            # admissions at 1.56% while only ~1-3% of rows clear the floor, so the
            # rank quota would bind first and the floor would never remove a single
            # row — the arm would silently run legacy top-k at a smaller quota.
            _hnk = max(1, int(_hsel.shape[0] * HARD_REPLAY_FRAC))
            _hv, _hi = torch.topk(_hsel, min(_hnk, _hsel.shape[0]))
            _hfloor = (0.0 if HARD_REPLAY_SELECTOR == 'topn'
                       else (HARD_REPLAY_MIN_KL if HARD_REPLAY_MIN_KL > 0 else 0.0))
            _hkeep = _hv > _hfloor
            _hvk = _hv[_hkeep].cpu()
            _hi = _hi[_hkeep]
            # Updated on EVERY intake including empty ones, so the estimate decays
            # when the net stops failing instead of freezing at its last value.
            _adm = int(_hi.numel())
            # One-shot saturation warning (finding: if admissions fill the rank
            # quota persistently, ReuseTarget degenerates toward reuse ~1 — the
            # regime the quota-vs-floor design assumes is transient).
            global _hr_quota_warned
            if (_adm >= _hnk and HARD_REPLAY_REUSE_TARGET > 0
                and not globals().get('_hr_quota_warned')):
              _hr_quota_warned = True
              print(f'[train] HARD-REPLAY NOTE: admissions saturate the intake quota '
                    f'({_adm}/{_hnk}); while this persists, realised reuse sits near '
                    f'inject/admit rather than the ReuseTarget. Expected transiently '
                    f'after switch-on; investigate if hard_replay_reuse_realised stays low.')
            _hr_intake_ema = float(_adm) if _hr_intake_ema is None                              else 0.99 * _hr_intake_ema + 0.01 * _adm
            if _hi.numel() > 0:
              # One indexed gather + one D2H transfer per key; per-row entries
              # hold zero-copy CPU views into the shared intake tensors.
              # .clone() below: _v[_j] is a storage-sharing VIEW into this block,
              # so one surviving entry pins the entire block's host memory
              # (measured 128x amplification). The selective floor-drop is the
              # worst case for that, since it retires an arbitrary subset.
              _rows_cpu = {_k: _t[_hi].detach().to('cpu', copy=True)
                           for _k, _t in batch.items() if torch.is_tensor(_t)}
              _rsig = frozenset(_rows_cpu)
              for _j in range(_hi.numel()):
                _entry = {'uses': 0, 'kl': float(_hvk[_j]), 'sig': _rsig, 'miss': 0,
                          'rows': {_k: _v[_j].clone() for _k, _v in _rows_cpu.items()}}
                if len(_hard_replay_buf) >= HARD_REPLAY_SIZE:
                  # random replacement at cap (buffer churns; strict FIFO not needed)
                  _hard_replay_buf[int(torch.randint(len(_hard_replay_buf), (1,)))] = _entry
                else:
                  _hard_replay_buf.append(_entry)
            if show_losses:
              core._log("hard_replay_buffer_fill", float(len(_hard_replay_buf)), step=num_pos)
              # Realised volumes. Without these the design is blind: a floor that
              # admits nothing and a starved buffer look identical to a healthy run.
              # Reuse is EMA/EMA — a smoothed numerator over a raw per-step
              # denominator reads 8x/64x high on low-admission steps, which become
              # common exactly as the treatment self-limits.
              core._log("hard_replay_intake_rows", float(_adm), step=num_pos)
              core._log("hard_replay_intake_ema", float(_hr_intake_ema or 0.0), step=num_pos)
              core._log("hard_replay_inject_ema", float(_hr_inject_ema), step=num_pos)
              core._log("hard_replay_inject_frac_realised",
                        float(_hr_inject_ema) / max(_hkl.shape[0], 1), step=num_pos)
              # Unique-data displacement, reported instead of being subtracted
              # from num_pos (see the num_pos comment for why subtracting is
              # rank-divergent under DDP). x WORLD_SIZE approximates the global
              # figure since ranks draw comparable volumes.
              core._log("hard_replay_displaced_pos",
                        float(_hr_displaced_total * WORLD_SIZE), step=num_pos)
              core._log("hard_replay_reuse_realised",
                        float(_hr_inject_ema) / max(float(_hr_intake_ema or 0.0), 1e-6), step=num_pos)
              if _hard_replay_buf:
                # Buffer population stats (logging cadence only): how hard the
                # current population is, and typical reuse progress.
                core._log("hard_replay_buffer_score_mean" if HARD_REPLAY_SELECTOR == 'topn'
                          else "hard_replay_buffer_kl_mean",
                          sum(_e['kl'] for _e in _hard_replay_buf) / len(_hard_replay_buf), step=num_pos)
                core._log("hard_replay_buffer_uses_mean",
                          sum(_e['uses'] for _e in _hard_replay_buf) / len(_hard_replay_buf), step=num_pos)

      else:
        assert BOARDS_PER_BATCH == 4

        # Weights for the action loss terms.
        # The training data has 2 positions which are always optimal (or nearly optimal) moves
        # for every 1 which more evenly distributed over possible moves (of all quality).
        # To compensate for this non-representative training data distribution,
        # we give less weight to the over-sampled best continuation moves.
        # Note the logic below references Value and not Value2 as the target for the action head
        # It was found that Value2 is too noisy to make a good target, using it yields approx -50Elo       
        LOSS_WEIGHT_ACTION_BEST_CONTINUATION = 0.15
        LOSS_WEIGHT_ACTION_RANDOM_CONTINUATION = 1.0
        
        num_processing_now = batch[0]['squares'].shape[0] * BOARDS_PER_BATCH
        
        #Board 1
        sub_batch = batch[0]
        policy_out1, value_out1, moves_left_out1, unc_out1, value2_out1,  q_deviation_lower1, q_deviation_upper1, uncertainty_policy_out1, action_out1, state_out1, action_uncertainty_out1 = model(sub_batch['squares'], None)
        loss1 = core.compute_loss(loss_calc, sub_batch, policy_out1, value_out1, moves_left_out1, unc_out1,
                                   value2_out1, q_deviation_lower1, q_deviation_upper1, uncertainty_policy_out1, 

                                   None, None, 
                                   None, None, 
                                   action_uncertainty_out1,
                                   
                                   0, num_pos, this_lr, show_losses)
        
        # Board 2
        sub_batch = batch[1]
        policy_out2, value_out2, moves_left_out2, unc_out2, value2_out2, q_deviation_lower2, q_deviation_upper2, uncertainty_policy_out2, action_out2, state_out2, action_uncertainty_out2 = model(sub_batch['squares'], state_out1)

        if config.Opt_LossActionMultiplier > 0:
          action2_played_move_indices = sub_batch['policy_index_in_parent'].to(dtype=torch.int)
          # Runde-3: -1 = 'ingen forelder' (TPGRecord.cs) — Python-wrap til slot
          # 1857 ga stille vilkaarlig supervisjon; clamp + null-maske raden.
          # NB (runde-4-dok): gradienten er korrekt drept, men CE(uniform, target)
          # for de maskerte radene inflaterer fortsatt LOGGET action-snitt
          # proporsjonalt med -1-andelen; eksakt fiks krever per-rad-vekt i
          # action_loss (legacy-modus — akseptert avvik).
          _a2_valid = (action2_played_move_indices.squeeze(-1) >= 0).to(action_out1.dtype)
          action2_played_move_indices = action2_played_move_indices.clamp_min(0)
          extracted_action1_out = action_out1[torch.arange(0, action_out1.size(0)), action2_played_move_indices.squeeze(-1)] * _a2_valid.unsqueeze(-1)
          extracted_action1_out = extracted_action1_out[:, wdl_reverse]
        else:
          extracted_action1_out = None
          
        loss2 = core.compute_loss(loss_calc, sub_batch, policy_out2, value_out2, moves_left_out2, unc_out2,
                                   value2_out2, q_deviation_lower2, q_deviation_upper2, uncertainty_policy_out2, 

                                   value_out1[:, wdl_reverse], value2_out1[:, wdl_reverse], # prior value outputs for value differencing
                                   value_out2.detach(), extracted_action1_out,  # action target/output from previous board
                                   action_uncertainty_out2,
                                   
                                   LOSS_WEIGHT_ACTION_BEST_CONTINUATION, num_pos, this_lr, show_losses)
        
        # Board 3
        sub_batch = batch[2]
        policy_out3, value_out3, moves_left_out3, unc_out3, value2_out3, q_deviation_lower3, q_deviation_upper3, uncertainty_policy_out3, action_out3, _, action_uncertainty_out3 = model(sub_batch['squares'], state_out2)

        if config.Opt_LossActionMultiplier > 0:
          action3_played_move_indices = sub_batch['policy_index_in_parent'].to(dtype=torch.int)
          _a3_valid = (action3_played_move_indices.squeeze(-1) >= 0).to(action_out2.dtype)
          action3_played_move_indices = action3_played_move_indices.clamp_min(0)
          extracted_action2_out = action_out2[torch.arange(0, action_out2.size(0)), action3_played_move_indices.squeeze(-1)] * _a3_valid.unsqueeze(-1)
          extracted_action2_out = extracted_action2_out[:, wdl_reverse]
        else:
          extracted_action2_out = None

        loss3 = core.compute_loss(loss_calc, sub_batch, policy_out3, value_out3, moves_left_out3, unc_out3,
                                   value2_out3, q_deviation_lower3, q_deviation_upper3, uncertainty_policy_out3,

                                   value_out2[:, wdl_reverse], value2_out2[:, wdl_reverse], # prior value outputs for value differencing
                                   value_out3.detach(), extracted_action2_out, # action target/output from previous board
                                   action_uncertainty_out3,

                                   LOSS_WEIGHT_ACTION_BEST_CONTINUATION, num_pos, this_lr, show_losses)

        # Board 4 (only used if action loss is enabled)
        if config.Opt_LossActionMultiplier > 0:
          sub_batch = batch[3]
          policy_out4, value_out4, moves_left_out4, unc_out4, value2_out4, q_deviation_lower4, q_deviation_upper4, uncertainty_policy_out4, action_out4, _, action_uncertainty_out4 = model(sub_batch['squares'], state_out1)


          action4_played_move_indices = sub_batch['policy_index_in_parent'].to(dtype=torch.int)
          _a4_valid = (action4_played_move_indices.squeeze(-1) >= 0).to(action_out1.dtype)
          action4_played_move_indices = action4_played_move_indices.clamp_min(0)
          extracted_action1_other_out = action_out1[torch.arange(0, action_out1.size(0)), action4_played_move_indices.squeeze(-1)] * _a4_valid.unsqueeze(-1)
          extracted_action1_other_out = extracted_action1_other_out[:, wdl_reverse]
          
          loss4 = core.compute_loss(loss_calc, sub_batch, None, None, None, None,
                                     None, None, None, None,

                                     None, None,
                                     value_out4.detach(), extracted_action1_other_out, # action target/output from previous board
                                     action_uncertainty_out4,
                                     
                                     LOSS_WEIGHT_ACTION_RANDOM_CONTINUATION, num_pos, this_lr, show_losses)

        if config.Opt_LossActionMultiplier > 0:
          loss = (loss1 + loss2 + loss3 + loss4) / 3 # although there are 4 loss terms, the last one is typically very small so we only divide by 3
        else:
          loss = (loss1 + loss2 + loss3) / 3 # only 3 boards used

      # GTAB gate-sparsity regularizer: penalize unnecessary gate firing.
      # The gate's last value was cached in the forward pass. Adding mean(g)
      # to the loss encourages the gate to stay near 0 unless the puzzle loss
      # gain from firing exceeds the sparsity cost. Default lambda 0.01.
      if getattr(core, 'use_gtab', False) and getattr(core, '_last_gate_value', None) is not None:
        _gtab_lambda = float(os.environ.get('CERES_GTAB_GATE_LAMBDA', '0.01') or 0.01)
        loss = loss + _gtab_lambda * core._last_gate_value.mean()

      # TSB gate-sparsity regularizer: penalize unnecessary tactical-branch firing.
      # Each transformer block has a per-block scalar gate; the net stacks them
      # into _last_tsb_gates of shape [num_layers, B, 1, 1]. Mean across layers and
      # batch encourages each block's gate to stay near 0 unless the puzzle loss
      # gain from firing exceeds the sparsity cost. Default lambda 0.01.
      if getattr(core, 'use_tsb', False) and getattr(core, '_last_tsb_gates', None) is not None:
        _tsb_lambda = float(os.environ.get('CERES_TSB_GATE_LAMBDA', '0.01') or 0.01)
        loss = loss + _tsb_lambda * core._last_tsb_gates.mean()

      # FFN MoE (ffn_moe.py): Switch load-balancing loss, mean over the MoE layers, times FFNMoEAuxWeight. The net
      # stashes the per-layer aux of the LAST training forward (with several boards per batch: the last board's).
      if getattr(core, 'ffn_moe_layers', None) and getattr(core, '_last_moe_aux', None) is not None:
        _moe_aux_mean = core._last_moe_aux.mean()
        if core.ffn_moe_aux_weight > 0:
          loss = loss + core.ffn_moe_aux_weight * _moe_aux_mean
        _moe_log_sum = _moe_log_sum + _moe_aux_mean.detach()
        _moe_log_top1 = _moe_log_top1 + core._last_moe_top1.detach()
        _moe_log_n += 1
        if show_losses and IS_MASTER:
          from ffn_moe import moe_stats as _moe_stats
          _moe_mx, _moe_ent = _moe_stats(core._last_moe_top1.detach())
          writer.add_scalar('moe/aux_loss', float(_moe_aux_mean), num_pos)
          for _moe_j, _moe_l in enumerate(core.ffn_moe_layers):
            writer.add_scalar(f'moe/max_share_L{_moe_l}', float(_moe_mx[_moe_j]), num_pos)
            writer.add_scalar(f'moe/entropy_L{_moe_l}', float(_moe_ent[_moe_j]), num_pos)

      # KL-divergence anchor: pull student outputs toward frozen reference outputs.
      # For BOARDS_PER_BATCH==4 we anchor only on board 1 (canonical learned target;
      # 4x cheaper, and boards 2-4 are sequence-conditioned so a single anchor suffices).
      # Policy KL is computed on legal moves only (illegal-move logits are arbitrary
      # and would dominate the divergence). Both terms upcast to float32 for numerical
      # stability — bf16 KL is too noisy.
      if kl_active:
        if BOARDS_PER_BATCH == 1:
          _anchor_squares = batch['squares']
          _anchor_policies = batch['policies']
          _student_pol = policy_out
          _student_val = value_out
        else:
          _anchor_squares = batch[0]['squares']
          _anchor_policies = batch[0]['policies']
          _student_pol = policy_out1
          _student_val = value_out1

        with torch.no_grad():
          # Reference is bf16 but the dataloader-side input is float32
          # (the trainable model is auto-cast by fabric; the reference is not).
          _ref_input = _anchor_squares.to(torch.bfloat16)
          _ref_pol, _ref_val, *_ = ref_model(_ref_input, None)

        _beta_pol = float(config.Opt_KLAnchorPolicyWeight)
        _beta_val = float(config.Opt_KLAnchorValueWeight)
        _kl_pol_val = None
        _kl_val_val = None

        if _beta_pol > 0.0:
          _legal_mask = (_anchor_policies > 0)
          _NEG = -1e4
          _sp_masked = torch.where(_legal_mask, _student_pol, torch.full_like(_student_pol, _NEG))
          _rp_masked = torch.where(_legal_mask, _ref_pol, torch.full_like(_ref_pol, _NEG))
          _log_sp = F.log_softmax(_sp_masked.float(), dim=-1)
          _log_rp = F.log_softmax(_rp_masked.float(), dim=-1)
          _kl_pol = (_log_sp.exp() * (_log_sp - _log_rp)).sum(-1).mean()
          loss = loss + _beta_pol * _kl_pol
          _kl_pol_val = _kl_pol.detach().item()

        if _beta_val > 0.0:
          _log_sv = F.log_softmax(_student_val.float(), dim=-1)
          _log_rv = F.log_softmax(_ref_val.float(), dim=-1)
          _kl_val = (_log_sv.exp() * (_log_sv - _log_rv)).sum(-1).mean()
          loss = loss + _beta_val * _kl_val
          _kl_val_val = _kl_val.detach().item()

        if show_losses:
          print(f"KL_ANCHOR pol={_kl_pol_val if _kl_pol_val is not None else 'off'} "
                f"val={_kl_val_val if _kl_val_val is not None else 'off'}")

    # GRADIENT-CONFLICT PROBE (see setup block). Runs BEFORE the real backward and uses
    # torch.autograd.grad, which returns gradients instead of accumulating into .grad —
    # so the optimizer sees exactly what it would have seen with the probe off. Both
    # calls retain the graph; loss.backward() below then consumes it as usual.
    # allow_unused because a family may not reach every shared parameter (missing ->
    # contributes zero to both the dot product and the norms, which is correct).
    if GC_PROBE_STEPS > 0 and getattr(core, '_gc_probe_now', False):
      core._gc_probe_now = False
      _gc_pl, _gc_vl = core._gc_policy_loss, core._gc_value_loss
      if torch.is_tensor(_gc_pl) and torch.is_tensor(_gc_vl) and _gc_pl.requires_grad and _gc_vl.requires_grad:
        _gp = torch.autograd.grad(_gc_pl, _gc_params, retain_graph=True, allow_unused=True)
        _gv = torch.autograd.grad(_gc_vl, _gc_params, retain_graph=True, allow_unused=True)
        _gc_msg = []
        for _gname, _lo, _hi in _gc_slices:
          _dot = _np = _nv = 0.0
          for _a, _b in zip(_gp[_lo:_hi], _gv[_lo:_hi]):
            if _a is None or _b is None:
              continue
            _af, _bf = _a.float(), _b.float()
            _dot += float((_af * _bf).sum())
            _np += float((_af * _af).sum())
            _nv += float((_bf * _bf).sum())
          _np, _nv = _np ** 0.5, _nv ** 0.5
          _cos = _dot / (_np * _nv) if _np > 0 and _nv > 0 else float('nan')
          _ratio = _nv / _np if _np > 0 else float('nan')
          _gc_msg.append(f'{_gname} cos {_cos:+.4f} |gv|/|gp| {_ratio:.4f}')
          if writer is not None:
            writer.add_scalar(f'gradconflict/cos_{_gname}', _cos, num_pos)
            writer.add_scalar(f'gradconflict/ratio_{_gname}', _ratio, num_pos)
        print(f'GRADCONFLICT: {num_pos} , ' + ' , '.join(_gc_msg), flush=True)
        del _gp, _gv
      core._gc_policy_loss = None
      core._gc_value_loss = None

    # Backward outside the autocast context (standard practice; bf16-mixed needs no
    # gradient scaling unlike fp16, so plain loss.backward() is correct).
    loss.backward()

    if not is_accumulating:
      if MANUAL_GRAD_SYNC:
        _gs_all_reduce(_sync_params, WORLD_SIZE, bf16=bool(getattr(config, 'Opt_DDPBF16Compress', False)))
      if config.Opt_GradientClipLevel > 0:
        # NOTE: we deliberately do NOT pass error_if_nonfinite=True here. Lightning
        # Fabric's clip_gradients defaulted that to True, which forced a CUDA-sync
        # NaN/Inf check on every step and intermittently wedged on slow CUDA syncs.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.Opt_GradientClipLevel)
      scheduler.step()

#      GRAD_NORM_LOG_FREQUENCY = 200
#      if (num_pos // BATCH_SIZE) % GRAD_NORM_LOG_FREQUENCY == GRAD_NORM_LOG_FREQUENCY - 1:
      on_before_optimizer_step(writer, model, optimizer, num_pos)

      if _trunk_frozen_params:
        if num_pos < config.Opt_TrunkFreezeUntilPositions:
          for _p in _trunk_frozen_params:
            _p.grad = None
        elif not _trunk_freeze_announced_end:
          _trunk_freeze_announced_end = True
          print(f'[train] TRUNK FREEZE ended at {num_pos:,}: blocks {config.Opt_TrunkFreezeBlocks} train fully', flush=True)

      optimizer.step()
      optimizer.zero_grad()

      if GC_PROBE_STEPS > 0:
        _gc_opt_steps += 1   # counts optimizer steps, so the probe cadence is in the config's units

      # Per-head QK-clip: rescale Q/K rows of any head whose max logit exceeded
      # tau this step (weight-level; no-op once training is stable). Throttled
      # QKCLIP log line + TB scalar so clip activity is visible/greppable.
      if QK_CLIP_TAU > 0:
        if _qk_clip_sync is not None:
          # DDP: fold every rank's per-head maxima into one MAX before clipping, so
          # all replicas apply the identical rescale (see the setup block). Runs on
          # every rank — it is a collective.
          _qk_clip_sync()
        if _ms_qk_mods and num_pos - _ms_qk_last_log[0] >= 100_000:
          _ms_qk_last_log[0] = num_pos
          _mx = {'cross': [], 'self': [], 'write': []}
          for _n, _m in _ms_qk_mods:
            _v = _m._last_max_logit
            if _v is None:
              continue
            _v = _v.detach().float().reshape(3, -1).amax(dim=1).tolist()
            for _k, _x in zip(('cross', 'self', 'write'), _v):
              _mx[_k].append((_x, _n.split('.')[-1]))
          if all(_mx.values()):
            _top = {_k: max(_v) for _k, _v in _mx.items()}
            if writer is not None:
              for _k, (_x, _b) in _top.items():
                writer.add_scalar(f'ms_qk_max_{_k}', _x, num_pos)
              for _x, _b in _mx['write']:
                writer.add_scalar(f'ms_qk_write/b{_b}', _x, num_pos)
            print(f'MSQK: {num_pos} , ' + ' , '.join(f'{_k} {_x:.2f} (b{_b})' for _k, (_x, _b) in _top.items()), flush=True)
        _clip_total = 0
        for _m in _qk_clip_mods:
          _clip_total += _m.apply_qk_clip(QK_CLIP_TAU)
        if _clip_total > 0:
          if num_pos - _qk_clip_last_report[0] > 1_000_000:
            _qk_clip_last_report[0] = num_pos
            print(f'QKCLIP: {num_pos} , {_clip_total} heads clipped (tau {QK_CLIP_TAU})', flush=True)
          if writer is not None:
            writer.add_scalar('qk_clip_heads', _clip_total, num_pos)

      # MoveStreamNormScaleMax: cap on the move-stream norm gains (deterministic, so every DDP rank applies the same).
      if _ms_scale_max > 0:
        _n_clamped = sum(_m.clamp_norm_scales(_ms_scale_max) for _m in _ms_scale_mods)
        if _n_clamped > 0 and num_pos - _ms_scale_last_report[0] > 1_000_000:
          _ms_scale_last_report[0] = num_pos
          print(f'MSSCALE: {num_pos} , {_n_clamped} norm gains clamped (max {_ms_scale_max:g})', flush=True)

      # EMA shadow update (see setup block): lc0 capped running average.
      # Runs AFTER the QK-clip rescale so the shadow never integrates weight
      # states the live net was explicitly corrected away from.
      if _ema_sd is not None:
        _ema_opt_steps += 1
        if _ema_opt_steps % EMA_PERIOD == 0:
          with torch.no_grad():
            _msd = model_nocompile.state_dict()
            _a = _ema_n / (_ema_n + 1.0)
            _b = 1.0 / (_ema_n + 1.0)
            for _k, _ev in _ema_sd.items():
              _ev.mul_(_a).add_(_msd[_k].detach().to('cpu', torch.float32), alpha=_b)
          _ema_n = min(_ema_n + 1, EMA_MAX_N)

    batch_accumulation_counter = batch_accumulation_counter + 1

    # Update GLOBAL positions processed. num_processing_now is this rank's share
    # (forward batch was split batch_size_forward // world_size), so multiply by
    # WORLD_SIZE to count positions across all ranks. WORLD_SIZE==1 single-GPU, so
    # this is unchanged there. Counting globally keeps MAX_POSITIONS, checkpoint
    # cadence and the LR schedule (lr_schedule.lr_factor(num_pos, ...)) on the same footing as
    # a single-GPU run rather than running world_size× too long.
    # num_pos counts GROSS positions, replayed rows included — deliberately.
    # Subtracting injected rows was tried (2026-08-19) and reverted the same
    # day: the subtraction is rank-LOCAL (each rank's buffer draws differ), so
    # under DDP the counters diverge, every rank derives a DIFFERENT LR from
    # its own num_pos, and ranks cross MAX_POSITIONS on different iterations —
    # an NCCL hang with no final checkpoint. It also does not buy a clean A/B:
    # matching on unique positions un-matches on optimizer steps, compute and
    # the EMA window. The unique-data displacement is intrinsic to replay and
    # is REPORTED instead (hard_replay_displaced_pos) rather than hidden in
    # the schedule counter.
    num_pos = num_pos + num_processing_now * WORLD_SIZE
    num_batches = num_pos // BATCH_SIZE

    # Emit checkpoint when specified interval has passed since last save.
    # Previously also gated by `num_batches % (CheckpointFreq // BATCH_SIZE) == 0`,
    # which silently doubled the effective interval when CheckpointFreq wasn't
    # divisible by BATCH_SIZE (e.g. 100M / 2048 → modulo only matches at exact
    # multiples of 48828 batches, which combined with the diff-threshold made the
    # first checkpoint fire at ~200M instead of ~100M). The modulo check was
    # only ever needed for cross-rank synchronization in multi-GPU runs; this is
    # single-GPU, so the diff-threshold alone is correct and safer.
    if config.Opt_CheckpointFrequencyNumPositions > 0 and (num_pos - last_save_model_pos >= config.Opt_CheckpointFrequencyNumPositions)         and batch_accumulation_counter % num_batches_gradient_accumulate == 0:
      # Runde-4 (siste betingelse): lagre kun paa AKKUMULERINGSVINDU-grenser —
      # foer kunne navnet/num_pos telle inntil accum-1 mikro-batcher hvis
      # gradienter aldri anvendes ved resume (og bryte load-stiens
      # multiplum-antagelse). Forsinkelsen er < ett optimizer-steg.
      # Only rank 0 writes checkpoint/ONNX/TS — all ranks hold identical (DDP-synced)
      # weights, so rank 0's copy is authoritative; letting every rank write the same
      # paths would corrupt the files. last_save_model_pos is still advanced on every
      # rank so the cadence stays in lockstep.
      _ds_write_state(os.path.join(OUTPUTS_DIR, 'nets', 'ckpt_' + NAME + '_' + str(num_pos)), WORLD_SIZE, IS_MASTER)   # all ranks
      if IS_MASTER:
        save_checkpoint(NAME, OUTPUTS_DIR, config, model_nocompile, state, str(num_pos))
        _sm.LAST_ONNX_PATH = None
        save_model(NAME, OUTPUTS_DIR, config, model_nocompile, state, str(num_pos), True)
        serving_export.launch(config, _sm.LAST_ONNX_PATH, os.path.join(OUTPUTS_DIR, 'nets', 'ckpt_' + NAME + '_' + str(num_pos)), OUTPUTS_DIR)
        # EMA dual export: temporarily swap the shadow weights into the live
        # module (state_dict tensors are shared with the compiled model, so
        # in-place copy + restore keeps training untouched), export with an
        # 'ema' label suffix, restore the raw weights.
        if _ema_sd is not None and _ema_n > 0:
          with torch.no_grad():
            _msd = model_nocompile.state_dict()
            _raw_backup = {_k: _msd[_k].detach().to('cpu', copy=True) for _k in _ema_sd}
            for _k, _ev in _ema_sd.items():
              _msd[_k].copy_(_ev)
          try:
            save_model(NAME, OUTPUTS_DIR, config, model_nocompile, state, str(num_pos) + 'ema', True)
          finally:
            with torch.no_grad():
              for _k, _bv in _raw_backup.items():
                _msd[_k].copy_(_bv)
            # The backup used to sit on the GPU and outlive the restore until the next checkpoint.
            del _raw_backup
        torch.cuda.empty_cache()
      last_save_model_pos = num_pos

    current_time = datetime.datetime.now()

    global time_start
    global time_last_status_update
    global time_last_save_transient

    time_since_start = (current_time - time_start).seconds
    time_since_status_update = (current_time - time_last_status_update).seconds
    time_since_save_transient = (current_time - time_last_save_transient).seconds

    STATUS_UPDATE_INTERVAL = 10 # log output to console every 10 seconds
    # Only rank 0 prints the (parsed) TRAIN status lines — multiple ranks emitting
    # them would feed duplicate/interleaved lines to the C# log parser.
    should_show_status = ((time_since_status_update > STATUS_UPDATE_INTERVAL) or (num_pos >= MAX_POSITIONS)) and IS_MASTER

    # save output artifacts (except checkpoint file) every 120 (or 30 if LoRA) minutes (with label "last")
    SAVE_LAST_INTERVAL = 120 * 60 if config.Opt_LoRARankDivisor == 0 else 30 * 60
    should_save_transient = (time_since_save_transient > SAVE_LAST_INTERVAL) and IS_MASTER
    if should_save_transient:
      save_model(NAME, OUTPUTS_DIR, config, model_nocompile, state, "last", True)
      time_last_save_transient  = datetime.datetime.now()

    if should_show_status:
      # Note that this code executes only for primary worker (if multi-GPU),
      # and the statistics are collected over the recent training history only for that worker.
      # Although incomplete, the resulting statistics should nevertheless be reasonably accurate.
      total_loss =  (config.Opt_LossPolicyMultiplier * loss_calc.LAST_POLICY_LOSS
                    + config.Opt_LossValueMultiplier * loss_calc.LAST_VALUE_LOSS
                    + config.Opt_LossValue2Multiplier * loss_calc.LAST_VALUE2_LOSS
                    + config.Opt_LossMLHMultiplier * loss_calc.LAST_MLH_LOSS
                    + config.Opt_LossUNCMultiplier * loss_calc.LAST_UNC_LOSS
                    + config.Opt_LossQDeviationMultiplier * loss_calc.LAST_Q_DEVIATION_LOWER_LOSS       
                    + config.Opt_LossQDeviationMultiplier * loss_calc.LAST_Q_DEVIATION_UPPER_LOSS       
                    + config.Opt_LossUncertaintyPolicyMultiplier * loss_calc.LAST_UNCERTAINTY_POLICY_LOSS
                     
                    + config.Opt_LossValueDMultiplier * loss_calc.LAST_VALUE_DIFF_LOSS
                    + config.Opt_LossValue2DMultiplier * loss_calc.LAST_VALUE2_DIFF_LOSS
                     
                    + config.Opt_LossActionMultiplier * loss_calc.LAST_ACTION_LOSS
                    # Runde-3 (2026-08-29): manglende ledd med eksisterende LAST_*-
                    # akkumulatorer — konsoll-totalen underrapporterte aux-tunge runs.
                    # (compute_loss-nivaa-aux uten LAST_* — vc/hlg/opt/sp/oppp/margin
                    # m.fl. — er fortsatt utenfor; linjen er dokumentert approksimativ.)
                    + config.Opt_LossActionUncertaintyMultiplier * getattr(loss_calc, 'LAST_ACTION_UNCERTAINTY_LOSS', 0)
                    + float(getattr(core, 'placement_value_weight', 0) or 0) * getattr(loss_calc, 'LAST_PLACEMENT_VALUE_LOSS', 0)
                    + float(getattr(core, 'survival_target_weight', 0) or 0) * getattr(loss_calc, 'LAST_SURVIVAL_LOSS', 0)
                    + float(getattr(core, 'stvalue_weight', 0) or 0) * getattr(loss_calc, 'LAST_STVALUE_LOSS', 0))

        
      # Note that this output line is parsed by the C# class CeresTrainProgressLoggingLine
      print("TRAIN:", num_pos, ",", 
            total_loss, ",", 
            loss_calc.LAST_VALUE_LOSS if config.Opt_LossValueMultiplier > 0 else 0, ",", 
            loss_calc.LAST_POLICY_LOSS if config.Opt_LossPolicyMultiplier > 0 else 0, ",", 
            loss_calc.LAST_VALUE_ACC if config.Opt_LossValueMultiplier > 0 else 0, ",", 
            loss_calc.LAST_POLICY_ACC if config.Opt_LossPolicyMultiplier > 0 else 0, ",", 
            loss_calc.LAST_MLH_LOSS if config.Opt_LossMLHMultiplier > 0 else 0, ",",  
            loss_calc.LAST_UNC_LOSS if config.Opt_LossUNCMultiplier > 0 else 0, ",", 
            loss_calc.LAST_VALUE2_LOSS if config.Opt_LossValue2Multiplier > 0 else 0, ",", 
            loss_calc.LAST_Q_DEVIATION_LOWER_LOSS if config.Opt_LossQDeviationMultiplier > 0 else 0, ",", 
            loss_calc.LAST_Q_DEVIATION_UPPER_LOSS if config.Opt_LossQDeviationMultiplier > 0 else 0, ",", 
            loss_calc.LAST_UNCERTAINTY_POLICY_LOSS if config.Opt_LossUncertaintyPolicyMultiplier > 0 else 0, ",", 

            loss_calc.LAST_VALUE_DIFF_LOSS if config.Opt_LossValueDMultiplier > 0 else 0, ",", 
            loss_calc.LAST_VALUE2_DIFF_LOSS if config.Opt_LossValue2DMultiplier > 0 else 0, ",", 

            loss_calc.LAST_ACTION_LOSS if config.Opt_LossActionMultiplier > 0 else 0, ",",
            loss_calc.LAST_ACTION_UNCERTAINTY_LOSS if config.Opt_LossActionUncertaintyMultiplier > 0 else 0, ",",
              
            scheduler.get_last_lr()[0], flush=True)
      # Placement value head (aux) loss on its own line — the TRAIN line format is
      # parsed by C# (CeresTrainProgressLoggingLine.cs) and must not change shape.
      # Interval average via LossCalculator, same semantics as the TRAIN-line losses.
      if getattr(core, 'placement_value_weight', 0) > 0 and loss_calc.PENDING_COUNT > 0:
        print("PLACEV:", num_pos, ",", loss_calc.LAST_PLACEMENT_VALUE_LOSS, flush=True)
      if getattr(core, 'survival_target_weight', 0) > 0 and loss_calc.PENDING_COUNT > 0:
        print("SURV:", num_pos, ",", loss_calc.LAST_SURVIVAL_LOSS, ",", loss_calc.LAST_SURVIVAL_ACC, flush=True)
      if getattr(core, 'stvalue_weight', 0) > 0 and loss_calc.PENDING_COUNT > 0:
        print("STVAL:", num_pos, ",", loss_calc.LAST_STVALUE_LOSS, flush=True)
      if getattr(core, 'ffn_moe_layers', None) and _moe_log_n > 0:
        # FFN MoE: interval mean of the Switch aux (1.0 = uniform) and, per MoE layer, the top-1 max share
        # (1/E = uniform) and the usage entropy in nats (log E = uniform)
        from ffn_moe import moe_stats as _moe_stats
        _moe_mx, _moe_ent = _moe_stats(_moe_log_top1 / _moe_log_n)
        print("MOE:", num_pos, ", aux", f"{float(_moe_log_sum) / _moe_log_n:.4f}", ", max_share",
              " ".join(f"L{l}:{float(v):.3f}" for l, v in zip(core.ffn_moe_layers, _moe_mx)), ", entropy",
              " ".join(f"L{l}:{float(v):.3f}" for l, v in zip(core.ffn_moe_layers, _moe_ent)), flush=True)
        _moe_log_sum, _moe_log_top1, _moe_log_n = 0.0, 0.0, 0
      loss_calc.reset_counters()
      time_last_status_update = datetime.datetime.now()

  # final save and convert to Torchscript (rank 0 only; weights are DDP-synced).
  # Skipped when the interval save already wrote this exact position count
  # (checkpoint frequency == run length) — the redundant re-save is wasted work
  # and, pre-2026-07-22, overwrote the .lora bin with an empty one post-merge.
  _ds_write_state(os.path.join(OUTPUTS_DIR, 'nets', 'ckpt_' + NAME + '_' + str(num_pos)), WORLD_SIZE, IS_MASTER)   # all ranks
  if IS_MASTER:
    if config.Opt_CheckpointFrequencyNumPositions > 0 and last_save_model_pos == num_pos:
      print(f"INFO: final save skipped (checkpoint already written at {num_pos})")
    else:
      save_checkpoint(NAME, OUTPUTS_DIR, config, model_nocompile, state, str(num_pos))
      _sm.LAST_ONNX_PATH = None
      save_model(NAME, OUTPUTS_DIR, config, model_nocompile, state, str(num_pos), True)
      serving_export.launch(config, _sm.LAST_ONNX_PATH, os.path.join(OUTPUTS_DIR, 'nets', 'ckpt_' + NAME + '_' + str(num_pos)), OUTPUTS_DIR)
      # Final EMA export — without this, an off-cadence run end (or a run with
      # interval checkpointing disabled) would silently discard the freshest —
      # i.e. most valuable — averaged weights.
      if _ema_sd is not None and _ema_n > 0:
        with torch.no_grad():
          _msd = model_nocompile.state_dict()
          _raw_backup = {_k: _msd[_k].detach().to('cpu', copy=True) for _k in _ema_sd}
          for _k, _ev in _ema_sd.items():
            _msd[_k].copy_(_ev)
        try:
          save_model(NAME, OUTPUTS_DIR, config, model_nocompile, state, str(num_pos) + 'ema', True)
        finally:
          with torch.no_grad():
            for _k, _bv in _raw_backup.items():
              _msd[_k].copy_(_bv)

  writer.flush()
  writer.close()

  # Hold all ranks until rank 0 has finished writing the final artifacts, then
  # tear down the process group cleanly (avoids NCCL teardown warnings / a rank
  # exiting mid-collective).
  if IS_DISTRIBUTED:
    dist.barrier()
    dist.destroy_process_group()

  if IS_MASTER:
    print("INFO: EXIT_STATUS", "SUCCESS")

# Runde-4: unntak ga tidligere INGEN EXIT_STATUS-linje (C#-siden ser bare
# stillhet) og under DDP hang oevrige ranks i collective til NCCL-timeout.
# Fang, meld hoylytt i det parsbare formatet, og re-raise for full traceback.
try:
  Train()
except SystemExit:
  raise
except BaseException as _train_exc:
  print("INFO: EXIT_STATUS", "FAILURE", type(_train_exc).__name__, str(_train_exc)[:300], flush=True)
  raise

