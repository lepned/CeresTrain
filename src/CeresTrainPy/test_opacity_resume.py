"""OpacityZeroStart through the real train.py path: resume a checkpoint of a flat BT6 net with a move stream into the
same net with AttnOpacity (+ query gate + one-blocker channel) and MoveStreamOpacity switched on.

    python test_opacity_resume.py <work dir> [training files dir] [cpu]

  base     train.py from scratch (256 x 4 flat BT6, move stream from layer 1), checkpoint at the end
  op       resume with the opacity keys + OpacityZeroStart + CheckpointResumeAllowNewParameters: every existing tensor
           == the checkpoint, outputs before the first step == the checkpointed net (float32 eval, bf16 training
           mode), optimizer state of every existing parameter == the checkpoint's, the new parameters start without
           moments, the run trains on, all finite, the gains move
  refuse   the same resume without OpacityZeroStart, and with it but without the allow key: refused, no checkpoint

Uses the harness of test_bt6_hybrid_resume.py (its config writer, train.py runner and resume comparison); the runs
use the GPU unless 'cpu' is given.
"""
import glob
import os
import subprocess
import sys

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CPU = 'cpu' in sys.argv[2:]
sys.argv = [a for a in sys.argv if a != 'cpu'][:3]          # the harness reads <work dir> [data dir] at import

import torch

import test_bt6_hybrid_resume as R
from test_ffn_moe import VDEEP_NET, VDEEP_OPT

R.NET = {**VDEEP_NET, 'NumLayers': 4, 'BT6TermsLayers': [0, 1, 2, 3], 'BT6EdgeSites': [1],
         'MoveStream': True, 'MoveStreamStart': 1}
# the flat net's own optimizer settings (its heads need them), with the harness's run length / seeds / data format
R.OPT = {**VDEEP_OPT, **{k: R.OPT[k] for k in ('CheckpointResumeFromFileName', 'PyTorchCompileMode', 'NumTrainingPositions',
                                              'BatchSizeForwardPass', 'BatchSizeBackwardPass', 'CheckpointFrequencyNumPositions',
                                              'TorchSeed', 'ShuffleSeed', 'TPGV3', 'AuxFeaturesPerSquare', 'SquareBytes',
                                              'EMAPeriodSteps')}}
EXEC = {} if CPU else {'DeviceType': 'CUDA'}
OP = {'AttnOpacity': True, 'AttnOpacityQueryGate': True, 'AttnOpacityOneBlocker': True, 'MoveStreamOpacity': True}
ALLOW = {'CheckpointResumeAllowNewParameters': True}


def run_train(tag, dump=None, ranks=1, expect_fail=False):
  """R.run_train with the GPU visible (the harness hides it)."""
  os.makedirs(os.path.join(R.WORK, 'logs_test'), exist_ok=True)
  env = {**os.environ, 'CERES_NUM_DATASET_WORKERS': '1', 'OMP_NUM_THREADS': '4'}
  if CPU:
    env['CUDA_VISIBLE_DEVICES'] = ''
  env.pop('CERES_RESUME_DUMP', None)
  if dump:
    env['CERES_RESUME_DUMP'] = dump
  log = os.path.join(R.WORK, 'logs_test', f'{tag}.log')
  with open(log, 'w') as handle:
    code = subprocess.call([sys.executable, 'train.py', tag, R.WORK], cwd=HERE, env=env, stdout=handle, stderr=subprocess.STDOUT)
  text = open(log, errors='replace').read()
  ok = code == 0 and 'EXIT_STATUS SUCCESS' in text
  if expect_fail:
    assert not ok, f'{tag}: the run was expected to be refused but succeeded ({log})'
  else:
    assert ok, f'{tag}: train.py failed (exit {code}), see {log}:\n' + text[-3000:]
  return text


R.run_train = run_train
_write = R.write_config
R.write_config = lambda tag, net=None, opt=None, execution=None: _write(tag, net, opt, {**EXEC, **(execution or {})})


def main():
  R.stage_base()
  ckpt_path = R.checkpoint_of('rs_base', R.BASE_POSITIONS)
  names = R.base_names()
  tag = 'rs_opacity'
  R.write_config(tag, net={**OP, 'OpacityZeroStart': True}, opt=R.resume_opt(ALLOW))
  text = run_train(tag, dump=os.path.join(R.WORK, f'dump_{tag}.pt'))
  new_keys, kept, fresh, diffs, dump = R.compare_resume(tag, 'rs_base', ckpt_path, names)
  assert new_keys and all('attn_opacity' in k or '.opac.' in k for k in new_keys), new_keys[:6]
  assert fresh > 0 and kept > 50
  assert diffs['eval bitwise'] and diffs['bf16-train bitwise'], diffs
  assert 'optimizer state KEPT' in text and 'CheckpointResumeAllowNewParameters:' in text and 'function-identical' in text
  final = torch.load(R.checkpoint_of(tag, R.BASE_POSITIONS + R.MORE_POSITIONS), map_location='cpu', weights_only=False)
  fm = {k.replace('_orig_mod.', ''): v.cpu() for k, v in final['model'].items()}
  assert all(torch.isfinite(v).all() for v in fm.values() if v.is_floating_point())
  gains = [k for k in new_keys if k.endswith('.gain')]
  moved = [k for k in gains if not torch.equal(fm[k], dump['model'][k])]
  assert gains and len(moved) == len(gains), (len(moved), len(gains))
  gmax = max(float(fm[k].abs().max()) for k in gains)
  proj_moved = sum(1 for k in new_keys if k.endswith('proj.weight') and not torch.equal(fm[k], dump['model'][k]))
  print(f'op: {len(new_keys)} new tensors; every existing tensor == checkpoint; outputs before the first step == the '
        f'checkpointed net bit for bit (float32 eval and bf16 training mode); optimizer state of {kept} existing parameters '
        f'with moments == checkpoint, {fresh} new parameters without moments; trained on to '
        f'{R.BASE_POSITIONS + R.MORE_POSITIONS}, all finite; {len(moved)} of {len(gains)} gains moved (max |gain| {gmax:.4f}); '
        f'{proj_moved} opacity projections moved')
  for rtag, net_over, opt_extra, label in (
      ('rs_op_nozero', OP, ALLOW, 'opacity WITHOUT OpacityZeroStart'),
      ('rs_op_noallow', {**OP, 'OpacityZeroStart': True}, {}, 'OpacityZeroStart WITHOUT the allow key')):
    R.write_config(rtag, net=net_over, opt=R.resume_opt(opt_extra))
    text = run_train(rtag, expect_fail=True)
    assert not glob.glob(os.path.join(R.WORK, 'nets', f'ckpt_*_{rtag}_*')), f'{rtag}: a refused run wrote a checkpoint'
    last = [l for l in text.strip().splitlines() if 'Error' in l or 'mismatch' in l or 'CheckpointResume' in l][-1:]
    print(f'refuse ({rtag}): {label}: refused, no checkpoint written [{(last or ["?"])[0][:150]}]')
  print('test_opacity_resume: ALL OK')


if __name__ == '__main__':
  main()
