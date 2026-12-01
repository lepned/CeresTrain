"""Reference test of move_relations.MoveRelations (NetDef MoveTokenRelations) against python-chess (2026-11-28).

  python test_move_relations_masks.py [num puzzle FENs per jsonl file]

Positions: fry_testlib.TEST_FENS + random playout positions + real puzzle FENs of the puzzle corpus labelling jsonl
(globs in CERES_TEST_PUZZLE_GLOBS, ';'-separated), in the frame of the side to move (python-chess mirror for Black), legal positions
only. Every legal move of every position is one token (from, to); the references are written from the channel
definitions with python-chess calls on the board after the move, NOT from the module code:
  att_to      after.attacks(t)
  discovered  {j : some our piece on a != t, f in between(a, j), j in after.attacks(a)}
  check_line  union over c in after.checkers() of {c} | between(c, their king)
  flights     their king's neighbours not occupied by their pieces and not attacked by us with their king removed;
              also compared with the to-squares of their legal non-castling king moves (a semantic check)
  capturers   after.attackers(them, t)
  defenders   after.attackers(us, t)
Promotions: the queen promotion (under-promotions are scored as a queen). Castling (token king -> own rook) must give
all-zero masks. En-passant captures are reported separately (documented approximation: the captured pawn stays).
"""
import glob
import os
import random
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chess
import numpy as np
import torch

from fry_testlib import TEST_FENS, frame, piece_codes
from move_relations import MoveRelations, CHANNELS

PUZZLE_GLOBS = tuple(p for p in os.environ.get('CERES_TEST_PUZZLE_GLOBS', '').split(';') if p)   # ';'-separated globs of labelled puzzle jsonl files


def positions(n_per_file, seed=1128):
  boards = [chess.Board(f) for f in TEST_FENS]
  n_fixed = len(boards)
  rng = random.Random(seed)
  for g in range(30):
    b = chess.Board()
    for ply in range(rng.randint(10, 120)):
      mv = list(b.legal_moves)
      if not mv:
        break
      b.push(rng.choice(mv))
      if ply % 9 == 4:
        boards.append(b.copy(stack=False))
  n_play = len(boards) - n_fixed
  files = []
  for pat in PUZZLE_GLOBS:
    files = sorted(glob.glob(pat))
    if files:
      break
  n_puz = 0
  for p in files:
    k = 0
    with open(p, encoding='utf-8') as fh:
      for i, line in enumerate(fh):
        if i % 89 == 7:
          boards.append(chess.Board(line.split('"FEN": "')[1].split('"')[0]))
          k += 1
          if k >= n_per_file:
            break
    n_puz += k
  return boards, n_fixed, n_play, n_puz


def squares13(codes):
  return torch.nn.functional.one_hot(torch.as_tensor(codes), 13).float()


def bb_list(ss):
  out = np.zeros(64, dtype=bool)
  for s in ss:
    out[s] = True
  return out


def reference(fb, mv):
  """[6, 64] bool masks for move mv of frame board fb (White to move)."""
  f, t = mv.from_square, mv.to_square
  after = fb.copy(stack=False)
  after.push(mv)
  R = np.zeros((6, 64), dtype=bool)
  R[0] = bb_list(after.attacks(t))
  for a in after.pieces(chess.PAWN, chess.WHITE) | after.pieces(chess.KNIGHT, chess.WHITE) | after.pieces(chess.BISHOP, chess.WHITE) \
           | after.pieces(chess.ROOK, chess.WHITE) | after.pieces(chess.QUEEN, chess.WHITE) | after.pieces(chess.KING, chess.WHITE):
    if a == t:
      continue
    for j in after.attacks(a):
      if chess.BB_SQUARES[f] & chess.between(a, j):
        R[1, j] = True
  K = after.king(chess.BLACK)
  for c in after.checkers():
    R[2, c] = True
    for s in chess.SquareSet(chess.between(c, K)):
      R[2, s] = True
  b2 = after.copy(stack=False)
  b2.remove_piece_at(K)
  for s in chess.SquareSet(chess.BB_KING_ATTACKS[K]):
    if after.color_at(s) != chess.BLACK and not b2.is_attacked_by(chess.WHITE, s):
      R[3, s] = True
  R[4] = bb_list(after.attackers(chess.BLACK, t))
  R[5] = bb_list(after.attackers(chess.WHITE, t))
  legal_k = np.zeros(64, dtype=bool)
  for m in after.legal_moves:
    if m.from_square == K and not after.is_castling(m):
      legal_k[m.to_square] = True
  return R, legal_k


def main():
  n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 80
  boards, n_fixed, n_play, n_puz = positions(n_per)
  frames = [frame(b) for b in boards]
  frames = [fb for fb in frames if not fb.was_into_check() and fb.king(chess.BLACK) is not None and fb.king(chess.WHITE) is not None]
  print(f'{len(boards)} positions ({n_fixed} fixed, {n_play} playout, {n_puz} puzzle FENs); {len(frames)} legal frames used')
  mod = MoveRelations(16, counts=True)
  tot = np.zeros(6, dtype=np.int64); bad = np.zeros(6, dtype=np.int64); ones = np.zeros(6, dtype=np.int64)
  bad_sq = np.zeros(6, dtype=np.int64)
  n_mv = n_ep = n_castle = n_under = 0
  ep_bad = np.zeros(6, dtype=np.int64)
  fl_sem_bad = 0
  check_moves = 0
  chunk = 64
  for s0 in range(0, len(frames), chunk):
    fbs = frames[s0:s0 + chunk]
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
          continue
        lst.append(('ep' if fb.is_en_passant(mv) else 'n', mv.from_square, mv.to_square, mv))
      toks.append(lst)
    M = max(len(l) for l in toks)
    B = len(fbs)
    fr = torch.zeros(B, M, dtype=torch.long); to = torch.zeros(B, M, dtype=torch.long)
    valid = torch.zeros(B, M, dtype=torch.bool)
    for i, lst in enumerate(toks):
      for k, (_, a, b, _) in enumerate(lst):
        fr[i, k], to[i, k], valid[i, k] = a, b, True
    sq = squares13(np.stack([piece_codes(fb) for fb in fbs]))
    R = mod.masks(sq, fr, to, valid).numpy() > 0.5                                       # [B, M, 6, 64]
    assert not R[~valid.numpy()].any()
    for i, (fb, lst) in enumerate(zip(fbs, toks)):
      for k, (kind, a, b, mv) in enumerate(lst):
        got = R[i, k]
        if kind == 'castle':
          n_castle += 1
          assert not got.any(), 'castling token must give zero masks'
          continue
        ref, legal_k = reference(fb, mv)
        if kind == 'ep':
          n_ep += 1
          ep_bad += (got != ref).any(axis=1)
          continue
        n_mv += 1
        check_moves += int(ref[2].any())
        diff = got != ref
        bad += diff.any(axis=1)
        bad_sq += diff.sum(axis=1)
        tot += 1
        ones += ref.sum(axis=1)
        fl_sem_bad += int((ref[3] != legal_k).any())
        if diff.any() and bad.sum() <= 5:
          print('  MISMATCH', fb.fen(), mv.uci(), [CHANNELS[c] for c in range(6) if diff[c].any()])
  print(f'{n_mv} tokens (legal moves, queen promotions; {n_check(check_moves)} checking moves); left out: {n_castle} castling '
        f'tokens (all-zero masks verified), {n_ep} en-passant, {n_under} under-promotions')
  for c in range(6):
    print(f'  {CHANNELS[c]:11s}: exact on {tot[c] - bad[c]}/{tot[c]} tokens ({100.0 * (tot[c] - bad[c]) / max(1, tot[c]):.3f} %), '
          f'square disagreements {bad_sq[c]} of {tot[c] * 64}; mean marked squares {ones[c] / max(1, tot[c]):.2f}')
  print(f'  flights reference == their legal king moves (semantic check of the reference): differ on {fl_sem_bad}/{n_mv}')
  if n_ep:
    print(f'  en passant (approximation): tokens with a differing channel {dict(zip(CHANNELS, ep_bad.tolist()))} of {n_ep}')
  assert bad.sum() == 0 and fl_sem_bad == 0
  print('MOVE RELATION MASKS OK')


def n_check(x):
  return x


if __name__ == '__main__':
  main()
