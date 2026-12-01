"""Top-k routed Mixture-of-Experts FFN (ffn_moe.py; config FFNMoEExperts / FFNMoETopK / FFNMoELayers / FFNMoEAuxWeight).
CPU only, FP32.

  (a) the vdeep flat-BT6 config (256 x 24) without MoE keys builds with the parameter count and the outputs of the code
      before MoE existed (reference numbers recorded from that code), and a build with FFNMoEExperts 0 equals it;
      a MoE build keeps every non-MoE parameter of the dense build (same RNG stream)
  (b) a MoE layer == an explicit per-token loop over its top-k experts
  (c) gradients reach the router and every expert; the Switch aux loss is finite and == 1 at uniform routing;
      the net-level aux stash, the optimizer partitions
  (d) ONNX export of a small MoE net (onnxruntime == torch, FP32), also with CERES_MT_EXPORT_MAX=80
  (e) config refusals

  python test_ffn_moe.py
"""
import io
import json
import os
import shutil
import sys
import tempfile

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VDEEP_NET = {'TrainOn4BoardSequences': False,
 'ModelDim': 256,
 'NumLayers': 24,
 'NumHeads': 8,
 'LoRARankDivisor': 0,
 'UseQKV': True,
 'DualAttentionMode': 'None',
 'PreNorm': True,
 'NormType': 'RMSNorm',
 'AttentionMultiplier': 1,
 'FFNMultiplier': 2,
 'FFNActivationType': 'SwiGLU',
 'FFNUseGlobalEveryNLayers': 0,
 'HeadsActivationType': 'Mish',
 'PriorStateDim': 0,
 'NonLinearAttention': False,
 'SoftCapCutoff': 0,
 'UseQKNorm': True,
 'DeepNorm': False,
 'DenseFormer': False,
 'SmolgenDimPerSquare': 0,
 'SmolgenDim': 0,
 'SmolgenToHeadDivisor': 4,
 'SmolgenActivationType': 'Swish',
 'UseRPE': False,
 'UseRPE_V': False,
 'UseRoPE': False,
 'UseRelBias': False,
 'HeadWidthMultiplier': 4,
 'SoftMoEConfig': {'MoEMode': 'None',
                   'OnlyForAlternatingLayers': False,
                   'NumExperts': 0,
                   'NumSlotsPerExpert': 0,
                   'UseNormalization': False,
                   'UseBias': False},
 'TSBConfig': {'Enabled': False, 'FFNMultiplier': 1, 'GateBiasInit': -4, 'GateMLPHiddenDivisor': 8},
 'TestValue': 0,
 'UseVisEdgeBias': False,
 'VisEdgeFamilies': 'vis,xray,pinray,check,flight',
 'VisEdgeGates': '',
 'VisEdgeSharedProjection': False,
 'UseGraphRouteHeads': False,
 'RefinerIters': 0,
 'UseDiffAttention': False,
 'UseDualPlane': False,
 'UseMoveTokens': True,
 'MoveTokenDim': 256,
 'MoveTokenLayers': 2,
 'MoveTokenHeads': 8,
 'MoveTokenFFNMult': 2,
 'MoveTokenMax': 96,
 'MoveTokenPostMove': True,
 'MoveTokenActionHead': False,
 'EGTEdgeStream': False,
 'MoveTokenEdgeInput': True,
 'AttnTemplates': 8,
 'AttnTemplateScope': 'layer',
 'NBTInnerLayers': 0,
 'BT6Hybrid': True,
 'BT6NativeLayers': True,
 'BT6TermsLayers': list(range(24)),
 'BT6EdgeSites': [5, 11, 17],
 'BT6Embedding': 'linear',
 'BT6SiteDtype': 'autocast',
 'BT6Triplet': False,
 'ValueHLGaussServe': True}
VDEEP_OPT = {'LoRARankDivisor': 0,
 'NumTrainingPositions': 5000000,
 'BatchSizeForwardPass': 512,
 'BatchSizeBackwardPass': 2048,
 'Optimizer': 'Muon',
 'CheckpointFrequencyNumPositions': 5000000,
 'CheckpointResumeFromFileName': None,
 'PyTorchCompileMode': 'default',
 'WeightDecay': 0.01,
 'MuonHonorNoDecay': True,
 'MuonHonorNoDecayScope': 'trunk',
 'LearningRateBase': 0.002,
 'LRBeginDecayAtFractionComplete': 0.6,
 'LRWarmupPhaseMultiplier': 0.1,
 'LRDecayShape': 'linear',
 'LRMinFactor': 0.05,
 'Beta1': 0.9,
 'MuonMomentum': 0.9,
 'Beta2': 0.95,
 'Beta3': 0.9999,
 'Alpha': 5,
 'GradientClipLevel': 1.0,
 'QKClipTau': 60.0,
 'GatedAttentionOutput': 0,
 'GatedAttentionOutputBiasInit': 2.0,
 'EMAPeriodSteps': -1,
 'EMAMaxN': 10,
 'LossValueMultiplier': 0.1,
 'LossValue2Multiplier': 0,
 'LossPolicyMultiplier': 1,
 'LossMLHMultiplier': 0,
 'LossUNCMultiplier': 0.005,
 'LossQDeviationMultiplier': 0.01,
 'LossUncertaintyPolicyMultiplier': 0.02,
 'LossValueDMultiplier': 0.1,
 'LossValue2DMultiplier': 0,
 'LossActionMultiplier': 0,
 'LossActionUncertaintyMultiplier': 0,
 'KLAnchorRefCheckpoint': None,
 'KLAnchorPolicyWeight': 0,
 'KLAnchorValueWeight': 0,
 'LearningRateBaseHeads': None,
 'HLGaussWeight': 0.5,
 'SoftPolicyWeight': 0,
 'OptimisticPolicyWeight': 0,
 'HardReplayBufferSize': 0,
 'HardReplayFraction': 0.125,
 'HardReplayMaxReuse': 8,
 'MirrorConsistencyWeight': 0,
 'ValueHeadChannels': 0,
 'UncSelfError': 0,
 'ValueFocalGamma': 0,
 'TPGV3': 0,
 'AuxFeaturesPerSquare': 0,
 'TargetSidecar': 0,
 'SurvivalHorizon': 4,
 'SurvivalTargetWeight': 0,
 'SurvivalLossBuckets': '2,4',
 'SurvivalCaptureWeight': 4,
 'TestValue': 0,
 'TorchSeed': 777,
 'ShuffleSeed': 20261127,
 'LossDualPlaneEdgePiMultiplier': 0,
 'LossDualPlaneEdgeRelMultiplier': 0,
 'PolicyPLWeight': 0.05,
 'PolicyPLTopK': 5,
 'LossMoveTokenValueOrderMultiplier': 0.15,
 'MoveTokenValueOrderTopK': 5,
 'MuonAdamWScope': 'all-non-trunk+decoder',
 'SquareBytes': 137,
 'SquareBytes2': 141,
 'LearningRateHeadsRatio': 0.5,
 'LRKnots': None,
 'PolicyTargetGrillC': 0,
 'DDPBF16Compress': False,
 'DDPManualGradSync': False,
 'MuonDistributed': False,
 'DepthProbeValueWeight': 0.25,
 'DepthProbePolicyWeight': 0.0,
 'HLGaussBuckets': 128}
VDEEP_DATA = {'SourceType': 'DirectFromTPG',
 'TPGFixedSet1': None,
 'TPGFixedSet2': None,
 'NumTPGFixedSet1BatchesReturnedForSet2': 0,
 'TrainingFilesDirectory': '/none',
 'TrainingFilesDirectory2': None,
 'RatioSet1ToSet2': 0,
 'NumTPGFilesToSkip': 0,
 'TARPositionSkipCount': 0,
 'FractionQ': 1.0,
 'WDLLabelSmoothing': 0}

EXEC_CPU = {'ID': 'moe_test', 'DeviceType': 'cpu', 'DeviceIDs': [0], 'DataType': 'Float32',
            'UseHistory': True, 'DropoutRate': 0, 'EngineType': 'CSharpViaTorchscript'}
MOE_ARM = {'FFNMoEExperts': 8, 'FFNMoETopK': 2, 'FFNMoELayers': 'alternate', 'FFNMoEAuxWeight': 0.01}


def make_config(net_over=None, opt_over=None, tag='moe_test'):
  from config import Configuration
  d = tempfile.mkdtemp(prefix='ffnmoe_')
  try:
    for suf, obj in (('net', {**VDEEP_NET, **(net_over or {})}), ('opt', {**VDEEP_OPT, **(opt_over or {})}),
                     ('data', VDEEP_DATA), ('exec', {**EXEC_CPU, 'ID': tag}), ('monitoring', {})):
      with open(os.path.join(d, f'{tag}_ceres_{suf}.json'), 'w') as f:
        json.dump(obj, f)
    sink, stdout = io.StringIO(), sys.stdout
    sys.stdout = sink
    try:
      return Configuration(d, tag)
    finally:
      sys.stdout = stdout
  finally:
    shutil.rmtree(d, ignore_errors=True)


def build(net_over=None, opt_over=None, seed=777):
  from ceres_net import CeresNet
  cfg = make_config(net_over, opt_over)
  torch.manual_seed(seed)
  sink, stdout = io.StringIO(), sys.stdout
  sys.stdout = sink
  try:
    net = CeresNet(None, cfg,
                   policy_loss_weight=cfg.Opt_LossPolicyMultiplier, value_loss_weight=cfg.Opt_LossValueMultiplier,
                   moves_left_loss_weight=cfg.Opt_LossMLHMultiplier, unc_loss_weight=cfg.Opt_LossUNCMultiplier,
                   value2_loss_weight=cfg.Opt_LossValue2Multiplier, q_deviation_loss_weight=cfg.Opt_LossQDeviationMultiplier,
                   value_diff_loss_weight=cfg.Opt_LossValueDMultiplier, value2_diff_loss_weight=cfg.Opt_LossValue2DMultiplier,
                   action_loss_weight=cfg.Opt_LossActionMultiplier, uncertainty_policy_weight=cfg.Opt_LossUncertaintyPolicyMultiplier,
                   action_uncertainty_loss_weight=cfg.Opt_LossActionUncertaintyMultiplier, q_ratio=cfg.Data_FractionQ)
  finally:
    sys.stdout = stdout
  return net, cfg


def n_params(net):
  return sum(p.numel() for p in net.parameters())


def records(count):
  from test_bt6_hybrid import records as _rec
  return _rec(count)


def output_digest(net, count=8):
  """Per output: (sum, sum of |x|) of the eval-mode forward on `count` real positions."""
  net.eval()
  with torch.no_grad():
    ret = net(records(count), None)
  return [(float(t.double().sum()), float(t.double().abs().sum())) if torch.is_tensor(t) else None for t in ret]


def make_live(net, seed=7):
  """Every zero-initialised tensor non-trivial (so the outputs depend on every part of the trunk)."""
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, p in net.named_parameters():
      if float(p.abs().max()) == 0.0:
        p.copy_(torch.randn(p.shape, generator=g) * 0.05)


def param_digest(net):
  """Order-sensitive digest of every parameter's initial value."""
  return float(sum((i + 1) * float(p.detach().double().abs().sum()) for i, (_, p) in enumerate(net.named_parameters())))


def quiet(fn, *a, **kw):
  sink, stdout = io.StringIO(), sys.stdout
  sys.stdout = sink
  try:
    return fn(*a, **kw), sink.getvalue()
  finally:
    sys.stdout = stdout


# --------------------------------------------------------------------------- (a) dense nets unchanged
# Recorded 2026-11-28 from the code BEFORE ffn_moe existed (same builder, torch seed 777, CPU FP32, 8 fallback FENs):
REF_PARAMS = 20_846_275
REF_PARAM_DIGEST = 220789626.04606596
REF_LIVE_DIGEST = [  # output_digest after make_live(seed 7): (sum, sum |x|) per output of the forward tuple
  (-435558.3830104291, 435570.03147148644), (-27.133519887924194, 27.133519887924194),
  (-0.8056958056986332, 0.8056958056986332), (-0.8056958056986332, 0.8056958056986332),
  (-27.133519887924194, 27.133519887924194), (-0.0942307859659195, 0.26092464476823807),
  (-0.1277237944304943, 0.23536933586001396), (0.24960722029209137, 0.24960722029209137),
  (-0.8056958056986332, 0.8056958056986332), (-0.8056958056986332, 0.8056958056986332),
  (-0.8056958056986332, 0.8056958056986332)]
# The arm: 12 MoE layers (1, 3, .., 23), each dense FFN 256 -> 512 -> 256 (393,984 params) replaced by a router
# (8 x 256) + 8 experts 256 -> 256 -> 256 (197,120 each): + 12 * (2,048 + 1,576,960 - 393,984) = + 14,220,288
ARM_PARAMS = REF_PARAMS + 12 * (8 * 256 + 8 * (256 * 256 * 3 + 256 + 256) - (256 * 512 * 3 + 512 + 256))


def _close(a, b, rel):
  return abs(a - b) <= rel * max(1.0, abs(b))


def test_dense_unchanged():
  net, _ = build()
  assert n_params(net) == REF_PARAMS, n_params(net)
  assert _close(param_digest(net), REF_PARAM_DIGEST, 1e-9), param_digest(net)   # summation order differs per machine
  make_live(net)
  got = output_digest(net)
  for i, (g, r) in enumerate(zip(got, REF_LIVE_DIGEST)):
    assert _close(g[0], r[0], 1e-6) and _close(g[1], r[1], 1e-6), (i, g, r)
  net0, _ = build({'FFNMoEExperts': 0})
  assert n_params(net0) == REF_PARAMS and param_digest(net0) == param_digest(build()[0])
  print(f'(a) vdeep without MoE: {REF_PARAMS:,} params, parameter digest and live output digest == pre-MoE code; '
        f'FFNMoEExperts 0 identical')


def test_arm_keeps_dense_stream():
  from ffn_moe import FFNMoE
  dense, _ = build()
  arm, cfg = build(MOE_ARM)
  assert cfg.NetDef_FFNMoELayers == list(range(1, 24, 2))
  assert n_params(arm) == ARM_PARAMS, (n_params(arm), ARM_PARAMS)
  kinds = [type(l.mlp).__name__ for l in arm.transformer_layer]
  assert kinds == ['MLP2Layer', 'FFNMoE'] * 12, kinds
  m = arm.transformer_layer[1].mlp
  assert isinstance(m, FFNMoE) and m.num_experts == 8 and m.top_k == 2 and m.expert_hidden == 256
  dsd, asd = dense.state_dict(), arm.state_dict()
  moe_prefix = tuple(f'transformer_layer.{i}.mlp.' for i in range(1, 24, 2))
  n_same = 0
  for k, v in asd.items():
    if k.startswith(moe_prefix):
      continue
    assert k in dsd and torch.equal(v, dsd[k]), k
    n_same += 1
  assert not [k for k in dsd if k not in asd and not k.startswith(moe_prefix)]
  # experts differ from each other and from the other MoE layers' experts
  w = [e.linear1.weight for e in m.experts] + [arm.transformer_layer[3].mlp.experts[0].linear1.weight]
  assert all(not torch.equal(w[0], x) for x in w[1:])
  # a different torch seed gives different MoE inits (the per-layer seeds follow the run seed)
  arm2, _ = build(MOE_ARM, seed=778)
  assert not torch.equal(arm2.transformer_layer[1].mlp.moe_router.weight, m.moe_router.weight)
  print(f'(a) arm pzc256x8d2_vdeepmoe: {n_params(arm):,} params (expected {ARM_PARAMS:,}); MoE on layers 1,3,..,23; '
        f'all {n_same} non-MoE tensors == the dense build (RNG stream unchanged)')


# --------------------------------------------------------------------------- (b) MoE layer == per-token reference
def _reference(m, x):
  """Explicit loop: per token, softmax router, top-k, renormalise, sum of weight * expert(token)."""
  flat = x.reshape(-1, x.shape[-1])
  out = torch.zeros_like(flat)
  for t in range(flat.shape[0]):
    tok = flat[t:t + 1]
    p = torch.softmax(m.moe_router(tok)[0].double(), dim=-1)
    order = sorted(range(m.num_experts), key=lambda e: -float(p[e]))[:m.top_k]
    z = sum(float(p[e]) for e in order)
    for e in order:
      out[t] += (float(p[e]) / z) * m.experts[e](tok)[1][0]
  return out.reshape(x.shape)


def test_layer_reference():
  from ffn_moe import FFNMoE
  g = torch.Generator().manual_seed(3)
  for E, k, bias in ((4, 2, None), (8, 2, False), (6, 1, None), (3, 3, None)):
    m = FFNMoE(64, 40, E, k, 'SwiGLU', 'RMSNorm', layer_num=1, ffn_bias=bias, init_seed=11 + E).eval()
    x = torch.randn(3, 17, 64, generator=g)
    with torch.no_grad():
      _, y = m(x)
      ref = _reference(m, x)
    d = float((y - ref).abs().max())
    assert d < 1e-5, (E, k, d)
    print(f'(b) E {E} top-{k}{" no-bias" if bias is False else ""}: layer == per-token loop, max |diff| {d:.1e}')
  arm, _ = build(MOE_ARM)
  m = arm.transformer_layer[1].mlp.eval()
  x = torch.randn(2, 64, 256, generator=g)
  with torch.no_grad():
    d = float((m(x)[1] - _reference(m, x)).abs().max())
  assert d < 1e-5, d
  print(f'(b) arm layer 1 (E 8, top-2, hidden 256): == per-token loop, max |diff| {d:.1e}')


# --------------------------------------------------------------------------- (c) gradients, aux loss
def test_gradients_and_aux():
  from ffn_moe import FFNMoE, moe_stats
  g = torch.Generator().manual_seed(5)
  m = FFNMoE(64, 32, 8, 2, 'SwiGLU', 'RMSNorm', init_seed=21).train()
  x = torch.randn(4, 128, 64, generator=g)
  _, y = m(x)
  aux = m._last_aux
  assert torch.isfinite(aux) and 1.0 <= float(aux) < 2.0, float(aux)
  (y.square().mean() + 0.01 * aux).backward()
  assert float(m.moe_router.weight.grad.abs().sum()) > 0
  for e, ex in enumerate(m.experts):
    for name, p in ex.named_parameters():
      assert p.grad is not None and float(p.grad.abs().sum()) > 0, (e, name)
  # the router is also reached by the aux loss alone (through P_e)
  m.zero_grad()
  m(x)
  m._last_aux.backward()
  assert float(m.moe_router.weight.grad.abs().sum()) > 0
  # uniform routing (zero router): P_e = 1/E => aux == 1 exactly, whatever the top-1 tie-break
  with torch.no_grad():
    m.moe_router.weight.zero_()
  m(x)
  assert abs(float(m._last_aux) - 1.0) < 1e-6, float(m._last_aux)
  # an eval forward writes no stash
  m._last_aux = None
  m.eval()
  with torch.no_grad():
    m(x)
  assert m._last_aux is None
  print(f'(c) gradients reach the router and every tensor of all 8 experts; aux {float(aux):.4f} at random init, '
        f'1.000000 at uniform routing (x weight 0.01 = 0.01); no stash in eval')

  # net level: the arm in training mode stashes one aux per MoE layer; weight * mean reaches every router
  arm, cfg = build(MOE_ARM)
  arm.train()
  ret = arm(records(8), None)
  a = arm._last_moe_aux
  assert a.shape == (12,) and bool(torch.isfinite(a).all()), a
  assert arm._last_moe_top1.shape == (12, 8)
  mx, ent = moe_stats(arm._last_moe_top1)
  (cfg.NetDef_FFNMoEAuxWeight * a.mean() + ret[1].float().square().mean()).backward()
  for i in cfg.NetDef_FFNMoELayers:
    mm = arm.transformer_layer[i].mlp
    assert float(mm.moe_router.weight.grad.abs().sum()) > 0, i
    assert all(e.linear1.weight.grad is not None for e in mm.experts), i
  n_live = sum(1 for i in cfg.NetDef_FFNMoELayers for e in arm.transformer_layer[i].mlp.experts
               if float(e.linear2.weight.grad.abs().sum()) > 0)
  print(f'(c) arm train forward: aux per layer {a.min():.3f}..{a.max():.3f} (mean {a.mean():.3f}), top-1 max share '
        f'{mx.min():.3f}..{mx.max():.3f}, entropy {ent.min():.3f}..{ent.max():.3f} (log 8 = 2.079); all 12 routers get '
        f'gradient, {n_live}/96 experts selected by some token of the 8 positions get gradient')

  # weight-decay partition: complete; router and expert matrices with the FFN matrices (decay), biases no-decay
  from wd_partition import partition_weight_decay
  decay, no_decay = partition_weight_decay(arm)
  assert 'transformer_layer.1.mlp.moe_router.weight' in decay
  assert 'transformer_layer.1.mlp.experts.0.linear1.weight' in decay
  assert 'transformer_layer.1.mlp.experts.0.linear1.bias' in no_decay
  print('(c) weight-decay partition complete: router + expert weights in decay, expert biases in no_decay')


# --------------------------------------------------------------------------- (d) ONNX export
SMALL_MOE = {'NumLayers': 4, 'BT6TermsLayers': [0, 1, 2, 3], 'BT6EdgeSites': [1], **MOE_ARM}
OUT_NAMES = ['policy', 'value', 'mlh', 'unc', 'value2', 'q_deviation_lower', 'q_deviation_upper', 'uncertainty_policy',
             'action', 'prior_state_out', 'action_uncertainty']


class _SquaresOnly(torch.nn.Module):
  """save_model's single-input wrapper (PriorStateDim 0)."""
  def __init__(self, inner):
    super().__init__()
    self.inner = inner

  def forward(self, squares):
    return self.inner(squares, torch.zeros(squares.shape[0], 64, 0, dtype=squares.dtype, device=squares.device))


def _export_and_compare(net, tag, sq, ref_out=None):
  import onnx
  import onnxruntime as ort
  d = tempfile.mkdtemp(prefix='ffnmoe_onnx_')
  try:
    path = os.path.join(d, 'm.onnx')
    quiet(torch.onnx.export, _SquaresOnly(net).eval(), (torch.rand(16, 64, sq.shape[-1]),), path,
          do_constant_folding=True, export_params=True, opset_version=18, input_names=['squares'],
          output_names=OUT_NAMES, dynamic_axes={'squares': {0: 'batch_size'}, **{n: {0: 'batch_size'} for n in OUT_NAMES}})
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    outs = sess.run(None, {'squares': sq.numpy()})
    onames = [o.name for o in sess.get_outputs()]
    with torch.no_grad():
      ret = net(sq, None)
    worst, n_cmp = 0.0, 0
    for name, o in zip(onames, outs):
      t = ret[OUT_NAMES.index(name)]
      if not torch.is_tensor(t):
        continue
      o, t = torch.from_numpy(o).float(), t.float()
      assert o.shape == t.shape, (name, o.shape, t.shape)
      dd = float((o - t).abs().max()) / max(1.0, float(t.abs().max()))
      worst = max(worst, dd)
      n_cmp += 1
      assert dd < 1e-4, (tag, name, dd)
      if ref_out is not None and name in ref_out:
        assert float((t - ref_out[name]).abs().max()) < 1e-5, (tag, name)
    ops = [n.op_type for n in onnx.load(path).graph.node]
    return worst, n_cmp, {n: ret[OUT_NAMES.index(n)].float() for n in ('policy', 'value')}, ops
  finally:
    shutil.rmtree(d, ignore_errors=True)


def test_onnx_export():
  import copy
  net, _ = build(SMALL_MOE)
  make_live(net)
  net.eval()
  sq = records(8)
  w, n_cmp, ref, ops = _export_and_compare(net, 'M96', sq)
  # the MoE layers add TopK / Equal / Softmax only, no Scatter / NonZero (the decoder has its own Scatter)
  dense, _ = build({k: v for k, v in SMALL_MOE.items() if not k.startswith('FFNMoE')})
  dense.eval()
  _, _, _, ops_d = _export_and_compare(dense, 'dense', sq)
  for op in ('ScatterElements', 'ScatterND', 'NonZero', 'Where'):
    assert ops.count(op) == ops_d.count(op), (op, ops.count(op), ops_d.count(op))
  assert ops.count('TopK') == ops_d.count('TopK') + 2, (ops.count('TopK'), ops_d.count('TopK'))
  print(f'(d) 256 x 4 MoE net (MoE layers 1, 3): ONNX FP32 == torch on {n_cmp} outputs, worst rel diff {w:.1e}; '
        f'+2 TopK vs the dense net, no added Scatter / NonZero / Where')
  capped = copy.deepcopy(net)
  quiet(capped.move_tokens.set_export_max, 80)
  w80, n_cmp, _, _ = _export_and_compare(capped.eval(), 'M80', sq, ref_out=ref)
  print(f'(d) same net, move tokens capped at 80 (the CERES_MT_EXPORT_MAX path): ONNX == torch on {n_cmp} outputs, worst '
        f'rel diff {w80:.1e}; policy / value == the uncapped net')


def test_save_model_m80():
  """The real save_model path with CERES_MT_EXPORT_MAX=80 (FP16 ONNX). Its broad except would hide a failure, so the
  test requires the file and runs it."""
  import numpy as np
  import onnxruntime as ort
  from save_model import save_model
  net, cfg = build(SMALL_MOE)
  make_live(net)
  d = tempfile.mkdtemp(prefix='ffnmoe_save_')
  old = os.environ.get('CERES_MT_EXPORT_MAX')
  os.environ['CERES_MT_EXPORT_MAX'] = '80'
  try:
    os.makedirs(os.path.join(d, 'nets'))
    _, log = quiet(save_model, 'moe_m80', d, cfg, net, {}, '0', True)
    onnx_files = [f for f in os.listdir(os.path.join(d, 'nets')) if f.endswith('.onnx')]
    assert onnx_files, 'save_model wrote no .onnx:\n' + '\n'.join(l for l in log.splitlines() if 'arn' in l or 'rror' in l)
    assert 'MT_EXPORT_MAX=80' in log
    sess = ort.InferenceSession(os.path.join(d, 'nets', onnx_files[0]), providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    sq = records(8).numpy().astype(np.float16 if 'float16' in inp.type else np.float32)
    outs = sess.run(None, {inp.name: sq})
    assert all(np.isfinite(o.astype(np.float32)).all() for o in outs if o.dtype.kind == 'f')
    net.eval()
    with torch.no_grad():
      v = net(records(8), None)[1].float().numpy()
    vi = [o.name for o in sess.get_outputs()].index('value')
    dv = float(np.abs(outs[vi].astype(np.float32) - v).max())
    assert dv < 0.1, dv
    print(f'(d) save_model with CERES_MT_EXPORT_MAX=80: {onnx_files[0]} written ({inp.type}), runs in onnxruntime, '
          f'value vs torch FP32 max |diff| {dv:.1e}')
  finally:
    if old is None:
      os.environ.pop('CERES_MT_EXPORT_MAX', None)
    else:
      os.environ['CERES_MT_EXPORT_MAX'] = old
    shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- (e) refusals
def _plain_net(over):
  """vdeep without BT6 (plain encoder trunk, no edge input), 4 layers: a base on which LoopCount / NBT are legal."""
  base = {k: v for k, v in VDEEP_NET.items() if not k.startswith('BT6') and k != 'MoveTokenEdgeInput'}
  return {**base, 'NumLayers': 4, **over}


def _config(net_full):
  from config import Configuration
  d = tempfile.mkdtemp(prefix='ffnmoe_cfg_')
  try:
    for suf, obj in (('net', net_full), ('opt', VDEEP_OPT), ('data', VDEEP_DATA), ('exec', EXEC_CPU), ('monitoring', {})):
      with open(os.path.join(d, f'moe_test_ceres_{suf}.json'), 'w') as f:
        json.dump(obj, f)
    return quiet(Configuration, d, 'moe_test')[0]
  finally:
    shutil.rmtree(d, ignore_errors=True)


def test_refusals():
  v = lambda over: {**VDEEP_NET, **over}
  nbt = {'NBTInnerLayers': 2, 'NBTWidthDivisor': 2, 'NBTInnerHeads': 8, 'NBTInnerPreNorm': True}
  cases = [
    (v({'FFNMoEExperts': 8, 'FFNMoETopK': 0}), 'FFNMoETopK'),
    (v({'FFNMoEExperts': 8, 'FFNMoETopK': 9}), 'FFNMoETopK'),
    (v({'FFNMoEExperts': 1}), 'FFNMoEExperts 1'),
    (v({'FFNMoEExperts': -2}), 'FFNMoEExperts'),
    (v({'FFNMoEExperts': 8, 'FFNMoELayers': [24]}), 'out of range'),
    (v({'FFNMoEExperts': 8, 'FFNMoELayers': [-1, 3]}), 'out of range'),
    (v({'FFNMoEExperts': 8, 'FFNMoELayers': [1, 1]}), 'duplicate'),
    (v({'FFNMoEExperts': 8, 'FFNMoELayers': []}), 'empty'),
    (v({'FFNMoEExperts': 8, 'FFNMoELayers': 'odd'}), "'alternate'"),
    (v({'FFNMoEExperts': 8, 'FFNMoELayers': [1.0]}), 'integer'),
    (v({'FFNMoEExperts': 8, 'FFNMoEAuxWeight': -0.1}), 'FFNMoEAuxWeight'),
    (v({'FFNMoETopK': 2}), 'FFNMoETopK set but FFNMoEExperts is 0'),
    (v({'FFNMoELayers': 'alternate'}), 'FFNMoELayers set but FFNMoEExperts is 0'),
    (v({'FFNMoEExperts': 0, 'FFNMoEAuxWeight': 0.01}), 'FFNMoEAuxWeight set but FFNMoEExperts is 0'),
    (_plain_net({'LoopCount': 2, **MOE_ARM}), 'LoopCount 1'),
    (_plain_net({**nbt, **MOE_ARM}), 'NBTInnerLayers 0'),
  ]
  for net_full, needle in cases:
    try:
      _config(net_full)
    except ValueError as e:
      assert str(e).startswith('FFNMoE') and needle in str(e), (needle, str(e))
    else:
      raise AssertionError(f'not refused: {needle}')
  # the plain bases are accepted without MoE keys (so the refusals above are the MoE checks, nothing else)
  _config(_plain_net({'LoopCount': 2}))
  _config(_plain_net(nbt))
  print(f'(e) {len(cases)} refusals raise ValueError("FFNMoE: ..."): top-k range, expert count, layer indices / form, '
        f'aux weight, stray keys with FFNMoEExperts 0, LoopCount != 1, NBT inner layers')


if __name__ == '__main__':
  test_dense_unchanged()
  test_arm_keeps_dense_stream()
  test_layer_reference()
  test_gradients_and_aux()
  test_onnx_export()
  test_save_model_m80()
  test_refusals()
  print('ALL OK')
