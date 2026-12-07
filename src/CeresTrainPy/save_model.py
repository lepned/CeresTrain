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
from typing import Dict, Any

import torch

from config import Configuration, TOTAL_INPUT_FEATURES_PER_SQUARE
from lora import collect_and_save_lora_parameters, merge_lora_to_model

# Runde-4: eksplisitt op_block_list ERSTATTER konverterens interne default —
# importeres paa MODUL-nivaa saa et miljoe uten onnxconverter-common feiler
# hoyt ved oppstart i stedet for at fp16-konverteringen stille mister alle 28
# standard-beskyttelsene (eller etterlater en fp32-fil i fp16-slotten).
from onnxconverter_common.float16 import DEFAULT_OP_BLOCK_LIST as _FP16_DEFAULT_OP_BLOCK_LIST


def _deepcopy_model_for_export(live_model):
  """Deepcopy som taaler live treningsmodeller: SummaryWriter (ikke picklebar)
  og graf-tilkoblede _last_*-stasher (ogsaa TUPLER av tensorer, og i UNDERMODULER
  — runde-4-funn: begge klassene fikk deepcopy til aa krasje stille bak
  blanket-excepten) detaches foer kopien og gjenopprettes etterpaa."""
  import copy as _copy
  _writer = getattr(live_model, 'writer', None)
  live_model.writer = None
  _saved = []
  def _has_tensor(v):
    if torch.is_tensor(v): return True
    if isinstance(v, (tuple, list)): return any(torch.is_tensor(x) for x in v)
    return False
  for _mod in live_model.modules():
    for _an, _av in list(vars(_mod).items()):
      if _an.startswith('_last_') and _av is not None and _has_tensor(_av):
        _saved.append((_mod, _an, _av))
        setattr(_mod, _an, None)
  try:
    return _copy.deepcopy(live_model)
  finally:
    live_model.writer = _writer
    for _mod, _an, _av in _saved:
      setattr(_mod, _an, _av)


def save_checkpoint(NAME : str,
               OUTPUTS_DIR : str,
               config : Configuration,
               model_nocompile,
               state : Dict[str, Any],
               num_pos : str):

  # In head-LoRA-only mode we don't save full checkpoints
  # (save_model emits the head LoRA bin instead). But when ANY env-var LoRA
  # is active (body / head-front / smolgen), those lora_A/B/alpha params live
  # in the model state_dict and would be lost without a full ckpt save — so
  # we still emit the ckpt in that case.
  _body_attn = int(os.environ.get('CERES_LORA_ATTN_RANK_DIV', '0') or 0)
  _body_ffn  = int(os.environ.get('CERES_LORA_FFN_RANK_DIV',  '0') or 0)
  _body_legacy = int(os.environ.get('CERES_LORA_TRANSFORMER_RANK_DIV', '0') or 0)
  _headfront = int(os.environ.get('CERES_LORA_HEADFRONT_RANK_DIV', '0') or 0)
  _smolgen   = int(os.environ.get('CERES_LORA_SMOLGEN_RANK_DIV', '0') or 0)
  _gtab      = int(os.environ.get('CERES_GTAB', '0') or 0) > 0
  _body_lora_active = (_body_attn > 0 or _body_ffn > 0 or _body_legacy > 0
                       or _headfront > 0 or _smolgen > 0 or _gtab)
  if config.Opt_LoRARankDivisor > 0 and not _body_lora_active:
    return

  # Save PyTorch checkpoint. We persist *state dicts* rather than live objects:
  # Lightning's fabric.save() did this transparently, but plain torch.save() of
  # the model would try to pickle every attribute including non-picklable ones
  # (e.g. SummaryWriter's background thread lock). state_dict() captures only
  # the parameter tensors, which is the right thing to checkpoint anyway.
  # The load path in train.py already expects loaded["model"] / loaded["optimizer"]
  # to be state dicts (uses load_state_dict on both).
  SAVE_FULL_NAME = os.path.join(OUTPUTS_DIR, 'nets', "ckpt_" + NAME + "_" + num_pos)
  _opt = state.get('optimizer', None)
  state_no_compile = {
    "model": model_nocompile.state_dict(),
    "optimizer": _opt.state_dict() if hasattr(_opt, 'state_dict') else _opt,
    "num_pos": num_pos,
  }
  torch.save(state_no_compile, SAVE_FULL_NAME)
  print ('INFO: CHECKPOINT_FILENAME', SAVE_FULL_NAME)


LAST_ONNX_PATH = None   # path of the last ONNX this module wrote successfully (None until then)


def save_model(NAME : str,
               OUTPUTS_DIR : str,
               config : Configuration,
               model_nocompile,
               state : Dict[str, Any],
               num_pos : str,
               save_all_formats : str):

  # Resolve dtype/device from the model's parameters. (LightningModule used to
  # provide model.dtype / model.device; plain nn.Module does not.)
  _model_in = model_nocompile   # the live training model: export-only mutations must go to a copy
  _first_param = next(model_nocompile.parameters())
  _model_dtype = _first_param.dtype
  _model_device = _first_param.device

  with torch.no_grad():

    # If running in LoRA fine-tuning mode, first save the LoRA weights binary
    # (for potential use merging into a different base), then explicitly fold the
    # adapters into the base weights before the ONNX export below.
    # NOTE: torch.onnx.export does NOT distribute the two parallel matmuls
    # (base + adapter) into a single one — constant-folding only collapses A@B
    # into one constant, it does not turn x@W.T + x@(A@B).T into x@(W+ΔW).T. So
    # without an explicit merge the exported graph keeps an extra low-rank matmul
    # per adapted layer (~2x slower at inference, +adapter bytes on disk).
    # merge_lora_to_model() performs the fold so the export is a clean single
    # matmul per layer.
    _body_attn = int(os.environ.get('CERES_LORA_ATTN_RANK_DIV', '0') or 0)
    _body_ffn  = int(os.environ.get('CERES_LORA_FFN_RANK_DIV',  '0') or 0)
    _body_legacy = int(os.environ.get('CERES_LORA_TRANSFORMER_RANK_DIV', '0') or 0)
    _headfront = int(os.environ.get('CERES_LORA_HEADFRONT_RANK_DIV', '0') or 0)
    _smolgen   = int(os.environ.get('CERES_LORA_SMOLGEN_RANK_DIV', '0') or 0)
    _env_lora_active = (_body_attn > 0 or _body_ffn > 0 or _body_legacy > 0
                        or _headfront > 0 or _smolgen > 0)
    if config.Opt_LoRARankDivisor > 0 or _env_lora_active:
      SAVE_FULL_NAME_LORA_BIN = os.path.join(OUTPUTS_DIR, 'nets', NAME + ".lora_" + num_pos + '.bin')
      collect_and_save_lora_parameters(model_nocompile, SAVE_FULL_NAME_LORA_BIN)
      # Bin is saved from the live (unmerged) adapter params above; now fold the
      # adapters into the base weights so the .onnx exported below is merged and
      # runs at full (base-net) speed.
      # CRITICAL: merge on a DEEP COPY, not the live model. merge_lora_to_model
      # mutates the base weights and disables the adapters, so merging the live
      # model kills continued adapter training after any mid-run (interval or
      # transient "last") save, and makes a second save at the same step
      # serialize an empty .lora bin (observed 2026-07-22, k2hstd probe).
      # The SummaryWriter is detached during the copy (not deep-copyable);
      # the export copy never logs.
      model_nocompile = _deepcopy_model_for_export(model_nocompile)
      merge_lora_to_model(model_nocompile)

    convert_type = _model_dtype
    model_nocompile.eval()

    # Optional serving-speed strip (action review finding 10): the action head
    # costs ~9-12% TRT EPS when its [B,1858,3] output is in the graph, but the
    # training benefit lives in the trunk weights — CERES_EXPORT_STRIP_ACTION=1
    # makes eval-mode forward emit the cheap unc alias in the 'action' slot
    # (same as when the head is disabled), so the exported graph omits the
    # head entirely while training/backprop is unaffected.
    if (os.environ.get('CERES_EXPORT_STRIP_ACTION', '0') or '0').strip() not in ('0', ''):
      _strip_target = getattr(model_nocompile, 'core', model_nocompile)
      _strip_target.export_strip_action = True
      print('INFO: EXPORT_STRIP_ACTION enabled — action head omitted from exported graphs')

    # Export-time MOVE-TOKEN cap (2026-09-02, X-program serving lever): the decoder is
    # permutation-equivariant with masking and no buffer depends on M, so a net trained
    # at MoveTokenMax=128 can be exported at a smaller static M (observed max candidate
    # count 68 over 100M positions). CERES_MT_EXPORT_MAX=96 -> TopK/attention over 96
    # tokens in the graph. Applied to a DEEPCOPY so the live training model keeps its M.
    _mt_cap = int((os.environ.get('CERES_MT_EXPORT_MAX', '0') or '0').strip() or 0)
    if _mt_cap > 0:
      _cap_target = getattr(model_nocompile, 'core', model_nocompile)
      if getattr(_cap_target, 'move_tokens', None) is None:
        raise ValueError('CERES_MT_EXPORT_MAX is set but the model has no move-token decoder (silent no-op refused)')
      model_nocompile = _deepcopy_model_for_export(model_nocompile).eval()
      getattr(model_nocompile, 'core', model_nocompile).move_tokens.set_export_max(_mt_cap)
      print(f'INFO: MT_EXPORT_MAX={_mt_cap} — exported graphs use {_mt_cap} move tokens (training model untouched)')
    # Export-time graph folds (export_folds.py): FFN gate|up fusion, decoder attention
    # scale + pre-norm scale folds. NetDef "ExportFolds": none|mt|ffn|all (config-driven).
    _fold_s = str(getattr(config, 'NetDef_ExportFolds', 'none') or 'none')   # config-driven (NetDef "ExportFolds")
    _fold = _fold_s != 'none'
    if _fold:
      # 'all' = every fold; 'ffn' = FFN gate|up fusion only; 'mt' = decoder scale+norm folds only.
      from export_folds import apply_export_folds
      model_nocompile = _deepcopy_model_for_export(model_nocompile).eval()
      _fc = apply_export_folds(getattr(model_nocompile, 'core', model_nocompile),
                               ffn=_fold_s in ('all', 'ffn'), mt_scale=_fold_s in ('all', 'mt'), mt_norms=_fold_s in ('all', 'mt'))
      if not any(_fc.values()):
        raise ValueError(f'ExportFolds={_fold_s!r} but nothing was foldable in this model (silent no-op refused)')
      print(f'INFO: EXPORT_FOLD applied: {_fc} (training model untouched)')
    # NBTProjActivationShift (nbt_layer.py): always folded into the down/up Linears for export.
    # Unfolded, the ReduceMean/Sub pairs cost EB -6 % FP16 / -8 % INT8 on 2048 15x2 (11-02).
    _shift_core = getattr(model_nocompile, 'core', model_nocompile)
    if any(getattr(m, 'proj_activation_shift', False) for m in _shift_core.modules()):
      if not (_mt_cap > 0 or _fold):
        model_nocompile = _deepcopy_model_for_export(model_nocompile).eval()
        _shift_core = getattr(model_nocompile, 'core', model_nocompile)
      _n_shift = sum(m.fold_activation_shift_() for m in _shift_core.modules() if hasattr(m, 'fold_activation_shift_'))
      print(f'INFO: NBT activation shift folded into {_n_shift} blocks (training model untouched)')
    # NBTReRead (nbt_layer.py): fold the scalar re-read gate into down2's rows on the export copy (no Mul per block).
    _rr_core = getattr(model_nocompile, 'core', model_nocompile)
    if any(getattr(m, 'reread', 0) and not getattr(m, 'reread_gate_folded', False) for m in _rr_core.modules()):
      if model_nocompile is _model_in:
        model_nocompile = _deepcopy_model_for_export(model_nocompile).eval()
        _rr_core = getattr(model_nocompile, 'core', model_nocompile)
      _n_rr = sum(m.fold_reread_gate_() for m in _rr_core.modules() if hasattr(m, 'fold_reread_gate_'))
      print(f'INFO: NBT re-read gate folded into down2 in {_n_rr} blocks (training model untouched)')
    # NBT hyper-connections (hyper_conn.py): bake the Sinkhorn H_res into constant buffers on the export copy, so the
    # graph never carries the ~85-op Sinkhorn subgraph per block (the TorchScript exporter does not fold it; review 11-08).
    _hc_core = getattr(model_nocompile, 'core', model_nocompile)
    if any(hasattr(m, 'bake_res_matrix_') for m in _hc_core.modules()):
      if model_nocompile is _model_in:
        model_nocompile = _deepcopy_model_for_export(model_nocompile).eval()
        _hc_core = getattr(model_nocompile, 'core', model_nocompile)
      _n_hc = sum(m.bake_res_matrix_() for m in _hc_core.modules() if hasattr(m, 'bake_res_matrix_'))
      from hyper_conn import export_matmul_form
      for m in _hc_core.modules():   # readout too: torch.matmul stream mixes in the exported graph (faster under TRT)
        if hasattr(m, 'matmul_form'):
          m.matmul_form = export_matmul_form(m.n)
      print(f'INFO: NBT hyper-connection H_res baked as constants in {_n_hc} blocks, matmul-form mixes for n >= 3 (training model untouched)')
    # Distinct file tag so a capped re-export never overwrites the full-M net.
    # NB folds deliberately do NOT tag the filename: ExportFolds is a property of the RUN's
    # config, so every export of that run is folded and there is nothing to disambiguate —
    # while a tag would break every consumer that globs `<prefix>_<id>_<pos>.onnx`
    # (scripts/server/eval_wave.sh, the monitor chain, EB defs). For an A/B re-export of the
    # SAME weights with and without folds, set CERES_EXPORT_TAG=fldmt on the folded run.
    _num_pos_tag = num_pos + (f'm{_mt_cap}' if _mt_cap > 0 else '')
    # CERES_EXPORT_TAG=<txt>: extra filename tag for A/B exports of the same weights
    # (e.g. graph-level variants); never overwrites the plain export.
    _num_pos_tag += (os.environ.get('CERES_EXPORT_TAG', '') or '').strip()


    # AOT export. Works (generates .so file), but seemingly slower than ONNX export options.
    if False and CONVERT_ONLY:
      try:
        #m = m.cuda().to(convert_type) # this might be necessary for AOT convert, but may cause subsequent failures if running net

        # get a device capabilities string (such as cuda_sm90)
        if torch.cuda.is_available():
          device = torch.cuda.get_device_properties(0)
          compute_capability = device.major, device.minor
          hardware_postfix = f"_cuda_sm{compute_capability[0]}{compute_capability[1]}" 
        else:
          hardware_postfix = "_cpu"

        #prepare output file name and directory
        aot_output_dir = "./" + TRAINING_ID
        aot_output_path = os.path.join(aot_output_dir, TRAINING_ID + hardware_postfix + ".so")
        if not os.path.exists(aot_output_dir):
          os.mkdir(aot_output_dir)
          
        batch_dim = torch.export.Dim("batch", min=1, max=1024)
        aot_example_inputs = (torch.rand(256, 64, TOTAL_INPUT_FEATURES_PER_SQUARE).to(convert_type).to(_model_device),
                              torch.rand(256, 64, 4).to(convert_type).to(_model_device))
        with torch.no_grad():
          so_path = torch._export.aot_compile(model_nocompile,
                                            aot_example_inputs,
                                            dynamic_shapes={"squares": {0: batch_dim}, "prior_state": {0: batch_dim}},
                                            options={"aot_inductor.output_path": aot_output_path,
                                                    "max_autotune" : True,
#                                                    "max_autotune_gemm" : True,
#                                                    "max_autotune_pointwise" : True,
#                                                    "shape_padding" : True,
#                                                    "permute_fusion":True
                                                    })
        print('INFO: AOT_BINARY', so_path)
        exit(3)
      except Exception as e:
        print(f"Warning: torch._export.aot_compile save failed, skipping. Exception details: {e}")
  


    # below simpler method fails, probably due to use of .compile
    sample_inputs = [torch.rand(256, 64, TOTAL_INPUT_FEATURES_PER_SQUARE).to(convert_type).to(_model_device),
                     torch.rand(256, 64, config.NetDef_PriorStateDim).to(convert_type).to(_model_device)]
    # 2026-11-28: every block that indexes a table by PIECE CODE needs the valid record too (a random record gives codes
    # far outside 0..12; on CPU the trace error is swallowed below, on GPU it is a device-side assert that poisons the
    # CUDA context so the ONNX export after it fails as well: pzc256x8d2_tplpq).
    _tpl_bank = getattr(model_nocompile, 'attn_templates', None)
    _needs_codes = (getattr(model_nocompile, 'square_features', None) is not None
                    or getattr(model_nocompile, 'fry_input', None) is not None
                    or getattr(model_nocompile, 'fry_policy', None) is not None
                    or getattr(model_nocompile, 'position_outcome', None) is not None
                    or (_tpl_bank is not None and bool(getattr(_tpl_bank, 'has_piece', False)))
                    or getattr(model_nocompile, 'reply_stream', None) is not None)
    if _needs_codes:
      # SquareFeatures / FryInput read the piece one-hot as codes: a random record gives codes outside the tables
      # ("index out of range" in the trace). Trace with a valid record instead: every square empty, nothing else set.
      _valid = torch.zeros_like(sample_inputs[0])
      _valid[..., 0] = 1
      # 2026-11-29: the reply stream's exact rules need both kings on the board (code 6 = our king, 12 = theirs)
      if getattr(model_nocompile, 'reply_stream', None) is not None:
        _valid[:, 4, 0] = 0; _valid[:, 4, 6] = 1
        _valid[:, 60, 0] = 0; _valid[:, 60, 12] = 1
      sample_inputs[0] = _valid

    if False:
      try:
        SAVE_FULL_NAME = os.path.join(OUTPUTS_DIR, 'nets', NAME + "_" + num_pos + "_jit.ts")
        m_save = torch.jit.trace(model_nocompile, sample_inputs)        
        #m_save = torch.jit.script(m) # NOTE: fails for some common Pytorch operations such as einops
        m_save.save(SAVE_FULL_NAME)
        print('INFO: TS_JIT_FILENAME', SAVE_FULL_NAME)
      except Exception as e:
        print(f"Warning: torchscript save failed, skipping. Exception details: {e}")
    
    SAVE_TS = True
    SAVE_FULL_NAME = os.path.join(OUTPUTS_DIR, 'nets', NAME + ".ts_" + num_pos)
    if SAVE_TS:
      try:
        SAVE_FULL_NAME = os.path.join(OUTPUTS_DIR, 'nets', NAME + "_" + num_pos + ".ts")
        # to_torchscript was a LightningModule helper; equivalent on plain nn.Module:
        ts_module = torch.jit.trace(model_nocompile, sample_inputs)
        ts_module.save(SAVE_FULL_NAME)
        print('INFO: TS_FILENAME', SAVE_FULL_NAME )
        #model.to_onnx(SAVE_PATH + ".onnx", test_inputs_pytorch) #, export_params=True)
      except Exception as e:
        print(f"Warning: torchscript save failed, skipping. Exception details: {e}")

    if save_all_formats:
      # Still in beta testing as of PyTorch 2.3, not yet functional: torch.onnx.dynamo_export
      # TorchDynamo based export. Encountered warning/error on export.
      if False:
        try:
          SAVE_FULL_NAME = os.path.join(OUTPUTS_DIR, 'nets', NAME + "_" + _num_pos_tag + "_dynamo.onnx")
          export_options = torch.onnx.ExportOptions(dynamic_shapes=True)
          onnx_model = torch.onnx.dynamo_export(model_nocompile, sample_inputs[0], sample_inputs[1], export_options=export_options)
          onnx_model.save(SAVE_FULL_NAME)
          print('INFO: ONNX_DYNAMO_FILENAME', SAVE_FULL_NAME)
        except Exception as e:
          print(f"Warning: torch.onnx.dynamo_export save failed, skipping. Exception details: {e}")

      # Legacy ONNX export.
      if True:
        try:
          SAVE_FULL_NAME = os.path.join(OUTPUTS_DIR, 'nets', NAME + "_" + _num_pos_tag + ".onnx")
          # Output tensor previously named 'prior_state', same as the input — which is
          # an invalid ONNX graph (tensor can't be both named input and named output).
          # Rename the output tensor to 'prior_state_out' so the model is loadable.
          head_output_names = ['policy', 'value', 'mlh', 'unc', 'value2',
                               'q_deviation_lower', 'q_deviation_upper',
                               'uncertainty_policy', 'action', 'prior_state_out',
                               'action_uncertainty']
          output_axes = {'squares' : {0 : 'batch_size'},
                          'policy' : {0 : 'batch_size'},
                          'value' : {0 : 'batch_size'},
                          'mlh' : {0 : 'batch_size'},
                          'unc' : {0 : 'batch_size'},
                          'value2' : {0 : 'batch_size'},
                          'q_deviation_lower' : {0 : 'batch_size'},
                          'q_deviation_upper' : {0 : 'batch_size'},
                          'uncertainty_policy': {0 : 'batch_size'},
                          'action': {0 : 'batch_size'},
                          'prior_state_out': {0 : 'batch_size'},
                          'prior_state': {0 : 'batch_size'},
                          'action_uncertainty': {0 : 'batch_size'},
                          }
          # Export an FP32 ONNX first, then convert the entire graph (weights + IO)
          # to FP16 via onnxconverter-common below. Keeping the initial export FP32
          # avoids mixed-type MatMul errors that occur when inputs are declared FP16
          # while internal weights are still FP32.
          sample_inputs = (torch.rand(256, 64, TOTAL_INPUT_FEATURES_PER_SQUARE).to(torch.float32).to(_model_device),
                            torch.rand(256, 64, config.NetDef_PriorStateDim).to(torch.float32).to(_model_device))
          # Bugfunn 2026-08-28 (runde 2): under BFloat16Pure er modellen bf16 —
          # fp32-inputs x bf16-vekter feiler i trace, unntaket ble slukt av
          # blanket-except'en og runs fikk ALDRI .onnx. Kast en kopi til fp32
          # saa "Export an FP32 ONNX first" faktisk gjelder begge sider.
          if next(model_nocompile.parameters()).dtype != torch.float32:
            # Runde-3/4: bruk felles-hjelperen (writer + alle _last_*-stasher
            # i ALLE moduler, ogsaa tupler — runde-4 fant hullene i den forste
            # versjonen av denne fiksen).
            model_nocompile = _deepcopy_model_for_export(model_nocompile).float().eval()
          # Learnable 2D RoPE (rope.LearnableRope2D): freeze the cos/sin tables as fp32
          # constants on an EXPORT COPY. The dynamo exporter only constant-folds tensors up to
          # 8192 elements, so above ModelDim 256 the graph would keep Cos/Sin on FP16 angles
          # (up to ~14 rad => ~24x the rotation error after the FP16 conversion; review 09-30).
          from rope import LearnableRope2D as _LR2D, bake_learnable_rope as _bake_rope
          if any(isinstance(_m, _LR2D) for _m in model_nocompile.modules()):
            model_nocompile = _deepcopy_model_for_export(model_nocompile).eval()
            print(f'INFO: learnable RoPE tables baked for export ({_bake_rope(model_nocompile)} modules)')
          # Ceres's TRT inference backend (TensorRTWrapper.cpp:2209, TRT_InferAsync)
          # only calls setTensorAddress on inputNames[0] — additional inputs are
          # never bound, causing enqueueV3 to fail with "Address is not set for
          # input tensor <name>". To stay compatible with that single-input
          # assumption, when PriorStateDim==0 we wrap the model so only `squares`
          # is an ONNX input; the zero prior_state is constructed internally.
          if config.NetDef_PriorStateDim == 0:
            import torch.nn as _nn
            class _SquaresOnlyWrapper(_nn.Module):
              def __init__(self, inner, prior_state_dim):
                super().__init__(); self.inner = inner; self.prior_state_dim = prior_state_dim
              def forward(self, squares):
                ps = torch.zeros(squares.shape[0], 64, self.prior_state_dim,
                                 dtype=squares.dtype, device=squares.device)
                return self.inner(squares, ps)
            _export_model = _SquaresOnlyWrapper(model_nocompile, config.NetDef_PriorStateDim).eval()
            _export_inputs = (sample_inputs[0],)
            _input_names = ['squares']
            _output_axes_single = {k: v for k, v in output_axes.items() if k != 'prior_state'}
          else:
            _export_model = model_nocompile
            _export_inputs = (sample_inputs[0], sample_inputs[1])
            _input_names = ['squares', 'prior_state']
            _output_axes_single = output_axes

          # Opset 18 matches what current PyTorch (>=2.4) actually emits — older
          # `opset_version=17` triggers an internal 18→17 downgrade pass which
          # can raise `axes_input_to_attribute.h:68 adapt: Assertion node->hasAttribute(kaxes)`
          # in onnx's C version_converter and abort the export, losing the .onnx
          # pointer file (the .onnx.data sidecar may still be written). Ceres
          # consumes opset-18 ONNX fine, so we DEFAULT to 18: it keeps RMSNorm
          # DECOMPOSED (Pow/ReduceMean/rsqrt/Mul), which Ceres TensorRT-Native
          # handles safely. Opset 23 emits a single FUSED RMSNormalization op that
          # TRT-Native runs in pure FP16 and overflows the unnormalized residual
          # stream -> garbage value head (and a corrupted trunk). Override with
          # CERES_ONNX_OPSET=23 ONLY when the backend FP32 fused-norm marker .dll
          # is deployed (that path keeps fused-norm NPS).
          torch.onnx.export(_export_model,
                            _export_inputs,
                            SAVE_FULL_NAME,
                            do_constant_folding=True,
                            export_params=True,
                            opset_version=int(os.environ.get('CERES_ONNX_OPSET', '18')),
                            input_names = _input_names,
                            output_names = head_output_names,
                            dynamic_axes=_output_axes_single)
          print('INFO: ONNX_FILENAME', SAVE_FULL_NAME)

          if True:
            # Convert the whole graph (weights + IO tensors) to FP16 and overwrite
            # the primary ONNX file. Ceres expects FP16 nets when running on GPU.
            # Module location moved between library versions — prefer onnxconverter-common
            # (the actively maintained one), fall back to the older onnxmltools path.
            try:
              from onnxconverter_common.float16 import convert_float_to_float16
            except ImportError:
              from onnxmltools.utils.float16_converter import convert_float_to_float16
            import onnx as _onnx
            onnx_model = _onnx.load(SAVE_FULL_NAME)
            # Lower min_positive_val from the default 1e-7: that default floors all
            # smaller-magnitude weights up to 1e-7, which catastrophically corrupts
            # well-trained models whose fine-tuned weights are often below 1e-7.
            # 1e-10 preserves the full FP16 representable range (subnormals ~6e-8,
            # below which hardware returns 0, which is the correct behavior).
            # Bugfunn 2026-08-28 (runde 2): max_finite_val=1e4 klemte stille
            # enhver vekt/konstant i (1e4, 65504] et helt tiaar under fp16-taket;
            # 65504 bevarer hele det representerbare omraadet (grafens egne
            # +-1e4-maskekonstanter er uansett godt innenfor). ReduceLogSumExp
            # blokkeres fra fp16: dual_planes soft-min bruker logsumexp(-x) der
            # exp overfloder fp16 for |x| > ~11 — treningen kjoerer disse oeyene
            # i fp32 (.float()), og Cast-reconcile-passet under demoterte dem;
            # blokklisten gjenoppretter paritet (konverteren setter selv inn
            # fp32-caster rundt blokkerte noder).
            _DBL = _FP16_DEFAULT_OP_BLOCK_LIST  # modul-nivaa-import (runde-4)
            onnx_model_16 = convert_float_to_float16(
                onnx_model, keep_io_types=False,
                min_positive_val=1e-10, max_finite_val=65504.0,
                op_block_list=list(_DBL) + ['ReduceLogSumExp'])
            # RECONCILE Cast attributes with the converted graph. The converter
            # rewrites tensor types wholesale but leaves pre-existing Cast nodes'
            # `to` attribute untouched, so a graph-internal Cast(to=FLOAT) whose
            # output value_info it just converted to FLOAT16 now contradicts
            # itself — onnxruntime refuses to LOAD the file ("Type Error: Type
            # (tensor(float16)) of output arg ... does not match expected type
            # (tensor(float))"). First hit: dual_plane's internal .float()
            # upcasts (dynamo emits chained _to_copy Casts). Fix is systemic
            # here rather than per-module: any future .float()/.half() inside a
            # submodule would trip the same converter gap. FLOAT<->FLOAT16 only;
            # Casts to other dtypes (bool/int) are left alone.
            _F32, _F16 = 1, 10   # onnx.TensorProto.FLOAT / FLOAT16
            _vtypes = {vi.name: vi.type.tensor_type.elem_type
                       for vi in list(onnx_model_16.graph.value_info)
                       + list(onnx_model_16.graph.output)}
            _fixed = 0
            for _n in onnx_model_16.graph.node:
              if _n.op_type != 'Cast' or not _n.output:
                continue
              _declared = _vtypes.get(_n.output[0])
              for _a in _n.attribute:
                if _a.name == 'to' and _a.i in (_F32, _F16)                    and _declared in (_F32, _F16) and _a.i != _declared:
                  _a.i = _declared
                  _fixed += 1
            if _fixed:
              print(f'INFO: ONNX_FP16_CAST_RECONCILED {_fixed} Cast node(s)')
            # FP32 ISLANDS (2026-10-01, branch trt11-strongly-typed): precision control inside the graph.
            # TensorRT 11 drops weak typing, so the per-layer FP32 the Ceres wrapper used to pin (RMSNorm
            # chains; softmax) must be Cast pairs in the ONNX. Default 'norms' (config ExportFP32Islands);
            # env CERES_EXPORT_FP32_ISLANDS overrides ('none' | 'norms' | 'norms,softmax').
            from fp32_islands import apply_fp32_islands, inspect_precision, ISLAND_KINDS
            _isl_env = os.environ.get('CERES_EXPORT_FP32_ISLANDS')
            _isl = (tuple(x for x in _isl_env.replace(' ', '').lower().split(',') if x and x != 'none') if _isl_env is not None
                    else tuple(getattr(config, 'NetDef_ExportFP32Islands', ('norms',))))
            if getattr(getattr(model_nocompile, 'core', model_nocompile), 'hlg_serve', False) and 'value_tail' not in _isl:
              # ValueHLGaussServe (2026-11-23 review): the served-WDL assembly always in fp32, whatever the island set
              _isl = tuple(_isl) + ('value_tail',)
            _bad = [x for x in _isl if x not in ISLAND_KINDS]
            if _bad:
              raise ValueError(f'CERES_EXPORT_FP32_ISLANDS: unknown island kind(s) {_bad}; use {ISLAND_KINDS} or none')
            if _isl:
              # Any failure here must NOT fall through to the outer except (that would leave torch's fp32
              # ONNX on disk under the fp16 name): fall back to the plain fp16 graph, loudly.
              import copy as _copy
              _m_try = _copy.deepcopy(onnx_model_16)
              try:
                _st = apply_fp32_islands(_m_try, _isl)
                _onnx.checker.check_model(_m_try)
                _onnx.shape_inference.infer_shapes(_m_try, strict_mode=True)
                _rep = inspect_precision(_m_try)
                print(f'INFO: ONNX_FP32_ISLANDS {",".join(_isl)}: {_st["nodes"]} nodes, casts in/out {_st["casts_in"]}/{_st["casts_out"]}, '
                      f'norm chains fp32 {_rep["norm_chains_fp32"]}/{_rep["norm_chains"]} (incomplete {_rep["norm_chains_incomplete"]}), '
                      f'softmax fp32 {_rep["softmax_fp32"]}/{_rep["softmax"]}, value tail {_st.get("value_tail", 0)} nodes, '
                      f'attention patterns with fusion blockers {_rep["attention_patterns_with_blockers"]}/{_rep["attention_patterns"]}')
                onnx_model_16 = _m_try   # adopt only after every check and the report succeeded (the except below says "WITHOUT islands")
              except Exception as _e:
                if 'value_tail' in _isl and getattr(getattr(model_nocompile, 'core', model_nocompile), 'hlg_serve', False):
                  raise RuntimeError(f'ONNX_FP32_ISLANDS failed on a ValueHLGaussServe net (its served-WDL tail must be fp32): {_e}') from _e
                print(f'ERROR: ONNX_FP32_ISLANDS FAILED ({type(_e).__name__}: {_e}) -- saving the plain fp16 graph WITHOUT '
                      f'fp32 islands; a strongly-typed build of this file runs the norms in fp16', flush=True)
            else:
              print('INFO: ONNX_FP32_ISLANDS none (every layer fp16 in a strongly-typed build)')
            # TRT-11 GATE FIX (2026-11-18, trt_gate_fix.py): TensorRT 11.3 fuses Softmax -> Mul(gate) -> MatMul(V)
            # of the gated BT6 term-read attentions into one kernel and computes it wrong; rewritten to the same
            # math as s * (softmax(H + log g) @ V). Only graphs with that pattern change. Env
            # CERES_EXPORT_TRT_GATE_FIX=0 switches it off (e.g. for an A/B export).
            if os.environ.get('CERES_EXPORT_TRT_GATE_FIX', '1') != '0':
              from trt_gate_fix import apply_gate_fix
              import copy as _copy
              _m_try = _copy.deepcopy(onnx_model_16)
              try:
                _ngf = apply_gate_fix(_m_try)
                if _ngf:
                  _onnx.checker.check_model(_m_try)
                  onnx_model_16 = _m_try   # adopt only after the checker passed
                  print(f'INFO: ONNX_TRT_GATE_FIX {_ngf} gated attention(s) rewritten')
                elif any(getattr(_mod, 'bt6t', None) is not None for _mod in model_nocompile.modules()):
                  # BT6EdgeValues: the gated product has a second consumer (the edge message), the pattern does not
                  # match; gate the TensorRT reading against PyTorch before trusting it
                  print('WARNING: ONNX_TRT_GATE_FIX 0 gated attentions rewritten in a net with BT6 term layers '
                        '(BT6EdgeValues?): check TensorRT against PyTorch before serving', flush=True)
              except Exception as _e:
                print(f'ERROR: ONNX_TRT_GATE_FIX FAILED ({type(_e).__name__}: {_e}) -- saving the graph WITHOUT the gate fix; '
                      f'TensorRT 11 will compute its gated attentions wrong (rewrite the file with trt_gate_fix.py)', flush=True)
            # Embed weights inline in the .onnx file (same as production Ceres nets
            # like C3-768-30-pre3-I8.onnx). Our nets are well under the 2 GB protobuf
            # limit so no external data file is needed.
            _onnx.save(onnx_model_16, SAVE_FULL_NAME)
            global LAST_ONNX_PATH
            LAST_ONNX_PATH = SAVE_FULL_NAME   # the post-export hook (serving_export.py) reads this
            # Clean up any leftover external-data sidecar from a previous export.
            _data_path = SAVE_FULL_NAME + ".data"
            if os.path.exists(_data_path):
              os.remove(_data_path)
            print('INFO: ONNX_FP16_CONVERSION_APPLIED', SAVE_FULL_NAME)

        except Exception as e:
          print(f"Warning: torch.onnx.export save failed, skipping. Exception details: {e}")       
