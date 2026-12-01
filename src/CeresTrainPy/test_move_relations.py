"""MoveTokenRelations (move_relations.py, 2026-11-28): post-move relation masks in the move-token decoder (CPU).

  python test_move_relations.py --cfg <dir with pz2_ctl / pz2_vdeep jsons> [--baseline <CeresTrainPy dir without the
         change>] [--puzzles N] [--skip-export]

(a) nets without the key are bit-identical (parameters, eval and train outputs with every tensor live) to the code
    before the change: digests computed in a subprocess on --baseline vs on this directory (pz2_ctl, pz2_vdeep, and
    pz2_ctl with post-move off, where the terms would sit on the cross-attention);
(b) zero-init: the arm's shared parameters equal the control's bitwise at the same seed (no RNG draw); with the
    control's tensors loaded (all live) the outputs equal the control exactly, eval (fused and unfused decoder) and
    train mode; the new tensors get gradient already at zero;
(c) mask correctness vs python-chess (test_move_relations_masks.reference) on random playout, puzzle-corpus and
    mate-puzzle positions x all legal moves: agreement per channel;
(d) live new tensors change the outputs; gradients reach every new tensor; fused == unfused eval path; the cross site
    gives the same output after export_folds (xq carries the 1/sqrt(dk) scale there);
(e) ONNX: the real save_model with CERES_MT_EXPORT_MAX=80 on the 256 x 8 arm (live): its FP32 graph (captured before
    the FP16 conversion) in onnxruntime == torch FP32 (M capped at 80), the FP16 file runs; op counts vs the control;
(f) refusals of unwired / stray combinations.
"""
import argparse
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

EXEC_CPU = {'DeviceType': 'cpu', 'DeviceIDs': [0], 'DataType': 'Float32', 'UseHistory': True, 'DropoutRate': 0,
            'EngineType': 'CSharpViaTorchscript'}
MATES = tuple(p for p in os.environ.get('CERES_TEST_MATES_NPZ', '').split(';') if p)   # optional mate-position sets (.npz)
NEW = ('.mrel.', 'mrel.')


def quiet(fn, *a, **kw):
  sink, so = io.StringIO(), sys.stdout
  sys.stdout = sink
  try:
    return fn(*a, **kw), sink.getvalue()
  finally:
    sys.stdout = so


def load_json(d, idd, part):
  with open(os.path.join(d, f'{idd}_ceres_{part}.json'), encoding='utf-8') as fh:
    return json.load(fh)


VARIANTS = {   # tag: (source config, net overrides, keys removed)
  'ctl': ('pz2_ctl', {}, ()),
  'mrel': ('pz2_ctl', {'MoveTokenRelations': True}, ()),
  'ctlx': ('pz2_ctl', {'MoveTokenPostMove': False}, ()),
  'mrelx': ('pz2_ctl', {'MoveTokenPostMove': False, 'MoveTokenRelations': True}, ()),
  'mrel1': ('pz2_ctl', {'MoveTokenRelations': True, 'MoveTokenRelationsBlocks': [1], 'MoveTokenRelationsCounts': False}, ()),
  'mrelc': ('pz2_ctl', {'MoveTokenRelations': True, 'MoveTokenRelationsSite': 'cross'}, ()),
  'vdeep': ('pz2_vdeep', {}, ()),
  'vdeepmrel': ('pz2_vdeep', {'MoveTokenRelations': True}, ()),
}


def write_configs(src_dir, out_dir, tags, extra=None):
  for tag in tags:
    src, over, drop = VARIANTS[tag] if extra is None else extra
    for part in ('data', 'exec', 'monitoring', 'net', 'opt'):
      js = load_json(src_dir, src, part)
      if part == 'net':
        js = {k: v for k, v in js.items() if k not in drop}
        js.update(over)
      if part == 'exec':
        js.update(EXEC_CPU)
        js['ID'] = tag
      with open(os.path.join(out_dir, f'{tag}_ceres_{part}.json'), 'w', encoding='utf-8') as fh:
        json.dump(js, fh)


def build(cfg_dir, tag, seed=777):
  from config import Configuration
  from ceres_net import CeresNet
  cfg, _ = quiet(Configuration, cfg_dir, tag)
  torch.manual_seed(seed)
  net, log = quiet(CeresNet, None, cfg, policy_loss_weight=cfg.Opt_LossPolicyMultiplier,
                   value_loss_weight=cfg.Opt_LossValueMultiplier, moves_left_loss_weight=cfg.Opt_LossMLHMultiplier,
                   unc_loss_weight=cfg.Opt_LossUNCMultiplier, value2_loss_weight=cfg.Opt_LossValue2Multiplier,
                   q_deviation_loss_weight=cfg.Opt_LossQDeviationMultiplier, value_diff_loss_weight=cfg.Opt_LossValueDMultiplier,
                   value2_diff_loss_weight=cfg.Opt_LossValue2DMultiplier, action_loss_weight=cfg.Opt_LossActionMultiplier,
                   uncertainty_policy_weight=cfg.Opt_LossUncertaintyPolicyMultiplier,
                   action_uncertainty_loss_weight=cfg.Opt_LossActionUncertaintyMultiplier, q_ratio=cfg.Data_FractionQ)
  return net, cfg, log


def mate_records(n):
  """Records of mate-puzzle positions (checks, few flights) when the mates file is there, else real test positions."""
  import test_bt6_hybrid as H
  for p in MATES:
    if os.path.exists(p):
      fens = [str(f) for f in np.load(p)['fens'][::37][:n]]
      boards = [H.frame_board(f)[0] for f in fens]
      return torch.from_numpy(np.stack([H.record_from_fen(f, boards[(i + 1) % len(fens)]) for i, f in enumerate(fens)]))
  return H.records(n)


def make_live(net, seed=7, only=None, scale=0.05):
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for n, p in net.named_parameters():
      if (only is None and float(p.abs().max()) == 0.0) or (only is not None and only(n)):
        p.copy_(torch.randn(p.shape, generator=g) * scale)


def is_new(n):
  return '.mrel.' in n or n.startswith('move_tokens.mrel.')


def outputs(net, sq, train=False):
  net.train(train)
  torch.manual_seed(0)
  with torch.no_grad():
    return [o for o in net(sq, None) if torch.is_tensor(o)]


# --------------------------------------------------------------------------------------------- (a)
DIGEST = r'''
import hashlib, io, json, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')
sys.path.insert(0, os.getcwd())
import torch
from config import Configuration
from ceres_net import CeresNet
import test_bt6_hybrid as H
cfg_dir, tag = sys.argv[1], sys.argv[2]
so = sys.stdout; sys.stdout = io.StringIO()
cfg = Configuration(cfg_dir, tag)
torch.manual_seed(777)
net = CeresNet(None, cfg, policy_loss_weight=cfg.Opt_LossPolicyMultiplier, value_loss_weight=cfg.Opt_LossValueMultiplier,
               moves_left_loss_weight=cfg.Opt_LossMLHMultiplier, unc_loss_weight=cfg.Opt_LossUNCMultiplier,
               value2_loss_weight=cfg.Opt_LossValue2Multiplier, q_deviation_loss_weight=cfg.Opt_LossQDeviationMultiplier,
               value_diff_loss_weight=cfg.Opt_LossValueDMultiplier, value2_diff_loss_weight=cfg.Opt_LossValue2DMultiplier,
               action_loss_weight=cfg.Opt_LossActionMultiplier, uncertainty_policy_weight=cfg.Opt_LossUncertaintyPolicyMultiplier,
               action_uncertainty_loss_weight=cfg.Opt_LossActionUncertaintyMultiplier, q_ratio=cfg.Data_FractionQ)
sys.stdout = so
h = hashlib.sha256()
for n, p in net.named_parameters():
  h.update(n.encode()); h.update(p.detach().contiguous().numpy().tobytes())
pd = h.hexdigest()
g = torch.Generator().manual_seed(7)
with torch.no_grad():
  for n, p in net.named_parameters():
    if float(p.abs().max()) == 0.0:
      p.copy_(torch.randn(p.shape, generator=g) * 0.05)
sq = H.records(8)
res = {'params': sum(p.numel() for p in net.parameters()), 'param_digest': pd}
for mode in ('eval', 'train'):
  net.train(mode == 'train')
  torch.manual_seed(0)
  with torch.no_grad():
    out = [o for o in net(sq, None) if torch.is_tensor(o)]
  h = hashlib.sha256()
  for o in out:
    h.update(o.detach().contiguous().numpy().tobytes())
  res[mode] = h.hexdigest()
print('DIGEST ' + json.dumps(res))
'''


def digest_in(code_dir, cfg_dir, tag):
  r = subprocess.run([sys.executable, '-c', DIGEST, cfg_dir, tag], cwd=code_dir, capture_output=True, text=True,
                     env={**os.environ, 'PYTHONPATH': ''})
  line = [l for l in r.stdout.splitlines() if l.startswith('DIGEST ')]
  assert r.returncode == 0 and line, (code_dir, tag, r.stderr[-3000:])
  return json.loads(line[0][7:])


def test_unchanged(cfg_dir, baseline):
  if not baseline:
    print('(a) SKIPPED (no --baseline)')
    return
  for tag in ('ctl', 'ctlx', 'vdeep'):
    a = digest_in(baseline, cfg_dir, tag)
    b = digest_in(HERE, cfg_dir, tag)
    assert a == b, (tag, a, b)
    print(f'(a) {tag}: {b["params"]:,} params; parameters, eval and train outputs (all tensors live) bit-identical to '
          f'the code without the change')


# --------------------------------------------------------------------------------------------- (b), (d)
def loss_of(net, sq):
  import test_bt6_hybrid as H
  net.train(True)
  torch.manual_seed(0)
  out = H.run_loss(net, H.batch_for(sq.shape[0]), sq)
  return out[0] if isinstance(out, (tuple, list)) else out


def test_zero_init_and_live(cfg_dir):
  sq = mate_records(16)
  for ctl_tag, arm_tag in (('ctl', 'mrel'), ('ctlx', 'mrelx'), ('ctl', 'mrel1'), ('ctl', 'mrelc')):
    ctl, _, _ = build(cfg_dir, ctl_tag)
    arm, _, log = build(cfg_dir, arm_tag)
    P = dict(arm.named_parameters())
    newn = sorted(n for n in P if is_new(n))
    assert newn and all(float(P[n].detach().abs().max()) == 0.0 for n in newn)
    for n, p in ctl.named_parameters():
      assert torch.equal(p, P[n]), f'{arm_tag}: {n} differs from the control at the same seed (RNG stream moved?)'
    make_live(ctl, seed=9)
    missing, unexpected = arm.load_state_dict(ctl.state_dict(), strict=False)
    assert sorted(missing) == newn and not unexpected, (missing, unexpected)
    for train in (False, True):
      a, b = outputs(ctl, sq, train), outputs(arm, sq, train)
      assert all(torch.equal(x, y) for x, y in zip(a, b)), f'{arm_tag} train={train}: differs from control at zero init'
    arm.move_tokens.export_fused = ctl.move_tokens.export_fused = False
    au, bu = outputs(ctl, sq), outputs(arm, sq)
    assert all(torch.equal(x, y) for x, y in zip(au, bu)), f'{arm_tag}: unfused path differs at zero init'
    arm.move_tokens.export_fused = ctl.move_tokens.export_fused = True
    a = outputs(ctl, sq)
    # gradient at zero init
    arm.zero_grad(set_to_none=True)
    loss_of(arm, sq).backward()
    g0 = {n: (0.0 if P[n].grad is None else float(P[n].grad.abs().max())) for n in newn}
    assert all(v > 0 for v in g0.values()), f'{arm_tag}: no gradient at zero init: {g0}'
    sites = [(i, b.mrel_site) for i, b in enumerate(arm.move_tokens.blocks) if getattr(b, 'mrel', None) is not None]
    n_new = sum(P[n].numel() for n in newn)
    print(f'(b) {arm_tag}: sites {sites}, {len(newn)} new tensors ({n_new:,} params, all zero, no RNG draw: shared '
          f'params == control bitwise); outputs == control exactly (eval fused / unfused, train); gradient reaches all '
          f'{len(newn)} at zero init')
    # (d) live
    make_live(arm, seed=11, only=is_new, scale=0.5)
    c = outputs(arm, sq)
    d_pol = float((c[0] - a[0]).abs().max())
    d_val = float((c[1] - a[1]).abs().max())
    assert d_pol > 1e-3, f'{arm_tag}: live terms do not change the policy'
    arm.move_tokens.export_fused = False
    u = outputs(arm, sq)
    arm.move_tokens.export_fused = True
    dfu = max(float((x - y).abs().max()) / max(1.0, float(y.abs().max())) for x, y in zip(c, u))
    assert dfu < 1e-5, (arm_tag, dfu)
    arm.zero_grad(set_to_none=True)
    loss_of(arm, sq).backward()
    gl = {n: (0.0 if P[n].grad is None else float(P[n].grad.abs().max())) for n in newn}
    assert all(v > 0 for v in gl.values()), f'{arm_tag}: live: missing gradient {gl}'
    extra = ''
    if any(s == 'cross' for _, s in sites):
      from export_folds import apply_export_folds
      fold = copy.deepcopy(arm).eval()
      quiet(apply_export_folds, fold)
      assert any(getattr(b, '_attn_scale_folded', False) for b in fold.move_tokens.blocks)
      f_out = outputs(fold, sq)
      dfo = max(float((x - y).abs().max()) / max(1.0, float(y.abs().max())) for x, y in zip(f_out, c))
      assert dfo < 1e-4, (arm_tag, dfo)
      extra = f'; export_folds (xq carries 1/sqrt(dk)) == unfolded, rel {dfo:.1e}'
    print(f'(d) {arm_tag}: live terms move policy by {d_pol:.3f} / value by {d_val:.4f} (max |diff|); fused == unfused '
          f'(rel {dfu:.1e}); gradients reach all {len(newn)} new tensors{extra}')


# --------------------------------------------------------------------------------------------- (c)
def test_masks(n_puz):
  import chess
  from fry_testlib import frame, piece_codes
  from move_relations import MoveRelations, CHANNELS
  import test_move_relations_masks as T
  boards, n_fixed, n_play, n_puz_got = T.positions(n_puz)
  n_mate = 0
  for p in MATES:
    if os.path.exists(p):
      fens = [str(f) for f in np.load(p)['fens'][::11][:400]]
      boards += [chess.Board(f) for f in fens]
      n_mate = len(fens)
      break
  frames = [frame(b) for b in boards]
  frames = [fb for fb in frames if not fb.was_into_check() and fb.king(chess.BLACK) is not None and fb.king(chess.WHITE) is not None]
  print(f'(c) {len(boards)} positions ({n_fixed} fixed, {n_play} playout, {n_puz_got} puzzle-corpus, {n_mate} mate-puzzle); '
        f'{len(frames)} legal frames')
  mod = MoveRelations(16, counts=False)
  tot = 0
  bad = np.zeros(6, dtype=np.int64); bad_sq = np.zeros(6, dtype=np.int64); ones = np.zeros(6, dtype=np.int64)
  n_ep = n_castle = n_under = n_chk = fl_sem = 0
  ep_bad = np.zeros(6, dtype=np.int64)
  zero_fl_chk = 0
  for s0 in range(0, len(frames), 64):
    fbs = frames[s0:s0 + 64]
    toks = []
    for fb in fbs:
      lst = []
      for mv in fb.legal_moves:
        if mv.promotion not in (None, chess.QUEEN):
          n_under += 1
          continue
        if fb.is_castling(mv):
          rook = chess.H1 if chess.square_file(mv.to_square) > chess.square_file(mv.from_square) else chess.A1
          lst.append(('castle', mv.from_square, rook, mv))
        else:
          lst.append(('ep' if fb.is_en_passant(mv) else 'n', mv.from_square, mv.to_square, mv))
      toks.append(lst)
    M = max(1, max(len(l) for l in toks))
    B = len(fbs)
    fr = torch.zeros(B, M, dtype=torch.long); to = torch.zeros(B, M, dtype=torch.long); valid = torch.zeros(B, M, dtype=torch.bool)
    for i, lst in enumerate(toks):
      for k, (_, a, b, _) in enumerate(lst):
        fr[i, k], to[i, k], valid[i, k] = a, b, True
    sq = T.squares13(np.stack([piece_codes(fb) for fb in fbs]))
    R = mod.masks(sq, fr, to, valid).numpy() > 0.5
    assert not R[~valid.numpy()].any()
    for i, (fb, lst) in enumerate(zip(fbs, toks)):
      for k, (kind, a, b, mv) in enumerate(lst):
        got = R[i, k]
        if kind == 'castle':
          n_castle += 1
          assert not got.any()
          continue
        ref, legal_k = T.reference(fb, mv)
        if kind == 'ep':
          n_ep += 1
          ep_bad += (got != ref).any(axis=1)
          continue
        tot += 1
        n_chk += int(ref[2].any())
        zero_fl_chk += int(ref[2].any() and not ref[3].any())
        diff = got != ref
        bad += diff.any(axis=1)
        bad_sq += diff.sum(axis=1)
        ones += ref.sum(axis=1)
        fl_sem += int((ref[3] != legal_k).any())
  print(f'    {tot:,} move tokens ({n_chk:,} checking moves, {zero_fl_chk:,} of them leave 0 flights); left out: '
        f'{n_castle} castling tokens (all-zero masks verified), {n_ep} en passant, {n_under} under-promotions')
  for c in range(6):
    print(f'    {CHANNELS[c]:11s}: exact on {tot - bad[c]:,}/{tot:,} tokens ({100.0 * (tot - bad[c]) / max(1, tot):.3f} %), '
          f'{bad_sq[c]} square disagreements of {tot * 64:,}; mean marked squares {ones[c] / max(1, tot):.2f}')
  print(f'    flights reference == their legal non-castling king moves after the move: differ on {fl_sem}/{tot}')
  if n_ep:
    print(f'    en passant (approximation, not asserted): tokens with a differing channel '
          f'{dict(zip(CHANNELS, ep_bad.tolist()))} of {n_ep}')
  assert bad.sum() == 0 and fl_sem == 0


# --------------------------------------------------------------------------------------------- (e)
OUT_NAMES = ['policy', 'value', 'mlh', 'unc', 'value2', 'q_deviation_lower', 'q_deviation_upper', 'uncertainty_policy',
             'action', 'prior_state_out', 'action_uncertainty']


def save_and_capture(net, cfg, tag):
  """The real save_model with CERES_MT_EXPORT_MAX=80; returns (FP32 onnx path captured before the FP16 conversion,
  FP16 onnx path, temp dir, log)."""
  import onnxconverter_common.float16 as f16
  from save_model import save_model
  d = tempfile.mkdtemp(prefix='mrel_save_')
  os.makedirs(os.path.join(d, 'nets'))
  fp32 = os.path.join(d, 'fp32.onnx')
  orig = f16.convert_float_to_float16

  def spy(model, *a, **kw):
    import onnx
    onnx.save(model, fp32)
    return orig(model, *a, **kw)
  old = os.environ.get('CERES_MT_EXPORT_MAX')
  os.environ['CERES_MT_EXPORT_MAX'] = '80'
  f16.convert_float_to_float16 = spy
  try:
    _, log = quiet(save_model, tag, d, cfg, net, {}, '0', True)
  finally:
    f16.convert_float_to_float16 = orig
    if old is None:
      os.environ.pop('CERES_MT_EXPORT_MAX', None)
    else:
      os.environ['CERES_MT_EXPORT_MAX'] = old
  files = [f for f in os.listdir(os.path.join(d, 'nets')) if f.endswith('.onnx')]
  assert files and os.path.exists(fp32), 'save_model wrote no .onnx:\n' + '\n'.join(l for l in log.splitlines() if 'arn' in l or 'rror' in l)
  assert 'MT_EXPORT_MAX=80' in log
  return fp32, os.path.join(d, 'nets', files[0]), d, log


def test_export(cfg_dir):
  import onnx
  import onnxruntime as ort
  sq = mate_records(32)
  ops = {}
  for tag in ('ctl', 'mrel'):
    net, cfg, _ = build(cfg_dir, tag)
    make_live(net, seed=13)
    if tag == 'mrel':
      make_live(net, seed=14, only=is_new, scale=0.5)
    fp32, fp16, d, log = save_and_capture(net, cfg, tag)
    try:
      ops[tag] = [n.op_type for n in onnx.load(fp32).graph.node]
      sess = ort.InferenceSession(fp32, providers=['CPUExecutionProvider'])
      inp = sess.get_inputs()[0]
      outs = sess.run(None, {inp.name: sq.numpy().astype(np.float32)})
      names = [o.name for o in sess.get_outputs()]
      ref = copy.deepcopy(net).eval()
      quiet(ref.move_tokens.set_export_max, 80)
      with torch.no_grad():
        ret = ref(sq, None)
      worst, n_cmp = 0.0, 0
      for name, o in zip(names, outs):
        if name not in OUT_NAMES or not torch.is_tensor(ret[OUT_NAMES.index(name)]):
          continue
        t = ret[OUT_NAMES.index(name)].float()
        o = torch.from_numpy(o).float()
        assert o.shape == t.shape, (name, o.shape, t.shape)
        dd = float((o - t).abs().max()) / max(1.0, float(t.abs().max()))
        worst = max(worst, dd); n_cmp += 1
      assert worst < 1e-4, (tag, worst)
      s16 = ort.InferenceSession(fp16, providers=['CPUExecutionProvider'])
      i16 = s16.get_inputs()[0]
      o16 = s16.run(None, {i16.name: sq.numpy().astype(np.float16 if 'float16' in i16.type else np.float32)})
      vi = [o.name for o in s16.get_outputs()].index('value')
      dv = float(np.abs(o16[vi].astype(np.float32) - ret[1].float().numpy()).max())
      pi = [o.name for o in s16.get_outputs()].index('policy')
      top_ok = float((torch.from_numpy(o16[pi].astype(np.float32)).argmax(1) == ret[0].argmax(1)).float().mean())
      assert all(np.isfinite(o.astype(np.float32)).all() for o in o16 if o.dtype.kind == 'f')
      print(f'(e) {tag}: save_model (CERES_MT_EXPORT_MAX=80) FP32 graph in onnxruntime == torch FP32 (M 80) on {n_cmp} '
            f'outputs, worst rel diff {worst:.1e}; FP16 file ({i16.type}) runs: value max |diff| {dv:.1e}, policy top-1 '
            f'agreement {100 * top_ok:.0f} %; {len(ops[tag])} nodes')
    finally:
      shutil.rmtree(d, ignore_errors=True)
  from collections import Counter
  ca, cb = Counter(ops['ctl']), Counter(ops['mrel'])
  delta = {k: cb[k] - ca[k] for k in sorted(set(ca) | set(cb)) if cb[k] != ca[k]}
  print(f'(e) op delta mrel - ctl ({len(ops["mrel"]) - len(ops["ctl"])} nodes before TensorRT fusion): {delta}')
  for op in ('NonZero', 'Loop', 'If', 'ScatterND'):
    assert cb[op] == ca[op], (op, cb[op], ca[op])


# --------------------------------------------------------------------------------------------- (f)
def test_refusals(cfg_dir_src):
  from config import Configuration
  cases = [
    ({'UseMoveTokens': False, 'MoveTokenRelations': True, 'MoveTokenEdgeInput': False}, 'UseMoveTokens'),
    ({'MoveTokenRelationsCounts': False}, 'set without MoveTokenRelations'),
    ({'MoveTokenRelationsSite': 'cross'}, 'set without MoveTokenRelations'),
    ({'MoveTokenRelationsBlocks': [0]}, 'set without MoveTokenRelations'),
    ({'MoveTokenRelations': True, 'MoveTokenRelationsSite': 'keys'}, "must be 'auto', 'cross' or 'post_move'"),
    ({'MoveTokenRelations': True, 'MoveTokenRelationsBlocks': [2]}, 'unique block indices'),
    ({'MoveTokenRelations': True, 'MoveTokenRelationsBlocks': [0, 0]}, 'unique block indices'),
    ({'MoveTokenRelations': True, 'MoveTokenRelationsBlocks': 1}, "must be 'all' or a list"),
    ({'MoveTokenRelations': True, 'MoveTokenRelationsSite': 'post_move', 'MoveTokenPostMove': False}, 'have no post-move attention'),
    ({'MoveTokenRelations': True, 'MoveTokenRelationsSite': 'post_move', 'MoveTokenPostMoveBlocks': [1]}, 'have no post-move attention'),
    ({'MoveTokenRelations': True, 'TrainOn4BoardSequences': True, 'ValueHLGaussServe': False}, 'TrainOn4BoardSequences'),
    ({'MoveTokenRelations': True, 'FryInput': True}, 'FryInput'),
  ]
  # combinations other checks may refuse first (then the refusal is theirs; it must still be a refusal)
  any_refusal = ('TrainOn4BoardSequences', 'FryInput')
  d = tempfile.mkdtemp(prefix='mrel_ref_')
  try:
    for i, (over, needle) in enumerate(cases):
      tag = f'ref{i}'
      write_configs(cfg_dir_src, d, [tag], extra=('pz2_ctl', over, ()))
      try:
        quiet(Configuration, d, tag)
      except ValueError as e:
        assert (needle in any_refusal) or ('MoveTokenRelations' in str(e) and needle in str(e)), (needle, str(e))
        if needle in any_refusal and 'MoveTokenRelations' not in str(e):
          print(f'    {needle}: refused by an earlier check: {str(e)[:120]}')
      else:
        raise AssertionError(f'not refused: {over}')
    ok = [({'MoveTokenRelations': True, 'MoveTokenRelationsSite': 'post_move', 'MoveTokenPostMoveBlocks': [1],
            'MoveTokenRelationsBlocks': [1]}), ({'MoveTokenRelations': True, 'MoveTokenRelationsBlocks': 'all'})]
    for j, over in enumerate(ok):
      tag = f'ok{j}'
      write_configs(cfg_dir_src, d, [tag], extra=('pz2_ctl', over, ()))
      quiet(Configuration, d, tag)
  finally:
    shutil.rmtree(d, ignore_errors=True)
  print(f'(f) {len(cases)} refusals raise ValueError("MoveTokenRelations..."): no decoder, stray sub-keys, bad site / '
        f'block list, post_move site on blocks without post-move attention, 4-board sequences, FryInput; '
        f'{len(ok)} legal combinations accepted')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--cfg', default=os.environ.get('CERES_PZ_LADDER_CFG'), required=os.environ.get('CERES_PZ_LADDER_CFG') is None,
                  help='config directory of the puzzle ladder (or set CERES_PZ_LADDER_CFG)')
  ap.add_argument('--baseline', default=None)
  ap.add_argument('--puzzles', type=int, default=80)
  ap.add_argument('--skip-export', action='store_true')
  ap.add_argument('--only', default='abcdef')
  args = ap.parse_args()
  d = tempfile.mkdtemp(prefix='mrel_cfg_')
  try:
    write_configs(args.cfg, d, list(VARIANTS))
    if 'c' in args.only:
      test_masks(args.puzzles)
    if 'a' in args.only:
      test_unchanged(d, args.baseline)
    if 'b' in args.only or 'd' in args.only:
      test_zero_init_and_live(d)
    if 'p' in args.only or 'a' in args.only:
      for tag in ('ctl', 'mrel', 'mrel1', 'vdeep', 'vdeepmrel'):
        net, _, _ = build(d, tag)
        print(f'    params {tag}: {sum(p.numel() for p in net.parameters()):,}')
    if 'e' in args.only and not args.skip_export:
      test_export(d)
    if 'f' in args.only:
      test_refusals(args.cfg)
  finally:
    shutil.rmtree(d, ignore_errors=True)
  print('MOVE RELATIONS OK')


if __name__ == '__main__':
  main()
