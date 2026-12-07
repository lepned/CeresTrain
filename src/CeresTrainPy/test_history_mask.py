"""Unit tests of history masking (data config HistoryMaskFraction; history_mask.py). CPU.

  (a) fraction 0: the batch is bit-identical and nothing is drawn from the generator
  (b) fraction 1: every position becomes its no-history form -- boards 1..7 == board 0, repetition flags 0 -- and is
      EQUAL to the record the loaders' convention gives for the bare position (fry_testlib.record_from_board);
      castling, rule-50, e.p., rank / file and aux channels are unchanged
  (c) an intermediate fraction masks about that share; each position is masked completely or not at all
  (d) the mask's random stream: reproducible for a (seed, rank), different between ranks, independent of the global
      generator; half precision squares
  (e) train.py applies it once, to the fetched training batch, and config.py validates the key

  python test_history_mask.py
"""
import os
import random
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fry_testlib import frame, piece_codes, record_from_board
from history_mask import apply_history_mask, make_history_mask_generator


def game_records(n, seed=3, channels=137):
  """Records WITH real history (and the boards they belong to): the 8 boards are the last 8 positions of a random
  game in the frame of the side to move at the current position; random repetition flags on every history slot."""
  rng = random.Random(seed)
  recs, boards = [], []
  while len(recs) < n:
    b = chess.Board()
    trail = [b.copy()]
    for _ in range(rng.randint(9, 90)):
      moves = list(b.legal_moves)
      if not moves:
        break
      b.push(rng.choice(moves))
      trail.append(b.copy())
    if len(trail) < 9 or b.is_game_over():
      continue
    rec = np.zeros((64, channels), dtype=np.float32)
    rec[:, :137] = record_from_board(b)
    rec[:, 13:112] = 0
    for h in range(1, 8):
      past = trail[-1 - h]
      past = past if b.turn == chess.WHITE else past.mirror()
      rec[np.arange(64), h * 13 + piece_codes(past)] = 1.0
    for h in range(8):
      rec[:, 104 + h] = float(rng.random() < 0.4)
    if channels > 137:
      rec[:, 137:] = np.random.RandomState(len(recs)).rand(64, channels - 137).astype(np.float32)
    recs.append(rec)
    boards.append(b.copy())
  return torch.from_numpy(np.stack(recs)), boards


def masked_rows(before, after):
  """Per position: True if anything changed."""
  return (before != after).flatten(1).any(dim=1)


def test_fraction_zero():
  sq, _ = game_records(32)
  ref = sq.clone()
  g = torch.Generator().manual_seed(1)
  state = g.get_state().clone()
  n = apply_history_mask(sq, 0.0, g)
  assert n == 0 and torch.equal(sq, ref), 'fraction 0 must leave the batch bit-identical'
  assert torch.equal(g.get_state(), state), 'fraction 0 must not draw'
  print('(a) fraction 0: batch bit-identical, no random draw')


def test_fraction_one():
  for channels in (137, 141):
    sq, boards = game_records(48, channels=channels)
    ref = sq.clone()
    # the test data really has history: later boards differ from board 0, and some repetition flags are set
    assert all(bool((ref[i, :, 13:26] != ref[i, :, 0:13]).any()) for i in range(len(boards)))
    assert float(ref[:, :, 104:112].sum()) > 0
    n = apply_history_mask(sq, 1.0)
    assert int(n) == len(boards)
    for h in range(1, 8):
      assert torch.equal(sq[:, :, h * 13:(h + 1) * 13], sq[:, :, 0:13]), f'board {h} != board 0'
    assert torch.equal(sq[:, :, 0:13], ref[:, :, 0:13]), 'board 0 changed'
    assert float(sq[:, :, 104:112].abs().max()) == 0.0, 'repetition flags not cleared'
    assert torch.equal(sq[:, :, 112:], ref[:, :, 112:]), 'a non-history channel changed'
    # == the record of the bare position under the loaders' convention
    bare = torch.from_numpy(np.stack([record_from_board(b) for b in boards]))
    assert torch.equal(sq[:, :, :137], bare), 'masked position != the no-history record of the same position'
  # at least one position of the set carries castling rights, an e.p. square and a rule-50 count (kept above)
  assert float(ref[:, :, 112:116].sum()) > 0 and float(ref[:, :, 116].sum()) > 0
  print('(b) fraction 1: boards 1..7 == board 0, repetition flags 0, == record_from_board of the bare position; '
        'castling / rule-50 / e.p. / rank / file / aux channels unchanged (137 and 141 channels)')


def test_intermediate():
  sq, _ = game_records(64)
  big = sq.repeat(64, 1, 1)                       # 4,096 positions
  for frac in (0.1, 0.25, 0.5):
    x = big.clone()
    g = make_history_mask_generator('cpu', 1234, 0)
    n = int(apply_history_mask(x, frac, g))
    changed = masked_rows(big, x)
    assert int(changed.sum()) == n, 'reported count != positions changed'
    share = n / x.shape[0]
    sd = (frac * (1 - frac) / x.shape[0]) ** 0.5
    assert abs(share - frac) < 5 * sd, (frac, share)
    # whole positions: a changed position is completely in no-history form, an unchanged one is bit-identical
    full = big.clone()
    apply_history_mask(full, 1.0)
    assert torch.equal(x[changed], full[changed]) and torch.equal(x[~changed], big[~changed])
    print(f'(c) fraction {frac}: {n} of {x.shape[0]} positions masked ({share:.3f}), each completely or not at all')


def test_random_stream():
  sq, _ = game_records(64)
  big = sq.repeat(8, 1, 1)
  def run(seed, rank):
    x = big.clone()
    apply_history_mask(x, 0.3, make_history_mask_generator('cpu', seed, rank))
    return masked_rows(big, x)
  a, b, c = run(777, 0), run(777, 0), run(777, 1)
  assert torch.equal(a, b), 'same seed and rank must give the same mask'
  assert not torch.equal(a, c), 'different ranks must give different masks'
  # the global generator is not consumed by the mask
  torch.manual_seed(5)
  ref = torch.rand(4)
  torch.manual_seed(5)
  g = make_history_mask_generator('cpu', 777, 0)
  apply_history_mask(big.clone(), 0.3, g)
  assert torch.equal(torch.rand(4), ref), 'the mask must not draw from the global generator'
  # an unseeded run takes its seed from the global generator
  assert make_history_mask_generator('cpu', None, 0) is not None
  # half precision squares
  h = big.to(torch.float16)
  n = int(apply_history_mask(h, 1.0))
  assert n == h.shape[0] and h.dtype == torch.float16 and torch.equal(h[:, :, 13:26], h[:, :, 0:13])
  print('(d) random stream: reproducible per (seed, rank), differs between ranks, leaves the global generator alone; '
        'float16 squares')


def test_wiring():
  here = os.path.dirname(os.path.abspath(__file__))
  src = open(os.path.join(here, 'train.py'), encoding='utf-8').read()
  assert src.count('apply_history_mask(') == 1, 'train.py: exactly one application point expected'
  i_move = src.index('batch = _move_batch_to_device(batch, device)')
  i_mask = src.index('apply_history_mask(')
  i_fwd = src.index("model(batch['squares'], None)")
  assert i_move < i_mask < i_fwd, 'the mask must sit between the move to the device and the forward'
  assert "getattr(config, 'Data_HistoryMaskFraction', 0)" in src
  assert 'history_mask' not in open(os.path.join(here, 'save_model.py'), encoding='utf-8').read()
  assert 'history_mask' not in open(os.path.join(here, 'ceres_net.py'), encoding='utf-8').read()
  import test_bt6_hybrid as H
  assert H.make_config().Data_HistoryMaskFraction == 0.0, 'default must be off'
  saved = dict(H.DATA_BASE)
  try:
    H.DATA_BASE['HistoryMaskFraction'] = 0.15
    assert H.make_config().Data_HistoryMaskFraction == 0.15
    H.DATA_BASE['HistoryMaskFraction'] = 1.5
    try:
      H.make_config()
    except ValueError as e:
      assert 'HistoryMaskFraction' in str(e)
    else:
      raise AssertionError('HistoryMaskFraction 1.5 not refused')
  finally:
    H.DATA_BASE.clear(); H.DATA_BASE.update(saved)
  print('(e) wiring: one application point in train.py (after the device move, before the forward); not in the net or '
        'the export; config default 0, range checked')


if __name__ == '__main__':
  test_fraction_zero()
  test_fraction_one()
  test_intermediate()
  test_random_stream()
  test_wiring()
  print('ALL OK')
