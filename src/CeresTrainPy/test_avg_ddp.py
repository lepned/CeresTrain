"""Cross-rank interval averages (TensorBoard 'avg/...', AVG line) through the real train.py path, tiny hybrid net, CPU.

    python test_avg_ddp.py <work dir> [training files dir]

Runs train.py once with 1 rank and once under torchrun with 2 ranks (gloo). Checks, for each: the run finishes (the
collective does not hang), an AVG line is printed at every 65536-position log step, and the number of batches behind
each average is the count of ALL ranks (2 ranks: twice what rank 0 alone processes in the interval).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], sys.argv[1]] + [a for a in sys.argv[2:3] if not a.isalpha()] + ['base']   # the helper module reads argv
import test_bt6_hybrid_resume as h

BATCH, STEPS = 256, 600                      # 153,600 positions: log steps at 65,536 and 131,072
STEPS_PER_LOG = -(-65536 // BATCH)           # global steps between two log steps


def avg_lines(text):
  rows = []
  for line in text.splitlines():
    if line.startswith('AVG:'):
      f = [x.strip() for x in line[4:].split(',')]
      rows.append((int(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[4]), int(f[5])))
  return rows


def train_policy_mean(text, lo, hi):
  v = [float(l.split(',')[3]) for l in text.splitlines() if l.startswith('TRAIN:') and lo < int(l[6:].split(',')[0]) <= hi]
  return sum(v) / len(v) if v else None


for ranks in (1, 2):
  tag = f'avg{ranks}'
  opt = {"NumTrainingPositions": BATCH * STEPS, "BatchSizeForwardPass": BATCH, "BatchSizeBackwardPass": BATCH}
  if ranks > 1:
    opt.update({'DDPManualGradSync': True, 'DDPBF16Compress': True, 'MuonDistributed': True})   # the production DDP settings
  h.write_config(tag, opt=opt)
  text = h.run_train(tag, ranks=ranks)
  rows = avg_lines(text)
  assert len(rows) == 2, (ranks, rows)
  for i, (pos, v, p, va, pa, n) in enumerate(rows):
    assert pos == STEPS_PER_LOG * BATCH * (i + 1), (ranks, pos)
    assert n == STEPS_PER_LOG * ranks, f'{ranks} rank(s): {n} batches behind the average, expected {STEPS_PER_LOG * ranks}'
    assert 0 < v < 2 and 0 < p < 10 and 0 <= va <= 100 and 0 <= pa <= 100, rows
  local = train_policy_mean(text, 0, rows[0][0])
  print(f'{ranks} rank(s): AVG at {[r[0] for r in rows]}, batches {[r[5] for r in rows]}, policy loss {[round(r[2], 4) for r in rows]}'
        f' (rank-0 TRAIN lines up to the first log step: {None if local is None else round(local, 4)})')
print('test_avg_ddp passed')
