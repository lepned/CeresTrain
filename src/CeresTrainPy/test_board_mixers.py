"""Tests of board_mixers.py (BoardConv, RayScan) against python-chess geometry, plus the module-level identities.

  python3 test_board_mixers.py [puzzle jsonl for extra positions]
(a) index tables: ray_next_table / ray_squares == the rays of a queen on an empty board (python-chess attacks, sorted
    by distance); conv taps == BB_KING_ATTACKS (+ centre) and BB_KNIGHT_ATTACKS.
(b) scan semantics on real positions: u = one-hot piece code, g = 1 on empty / 0 on occupied squares -> h[s, d] is the
    code of the FIRST piece along the ray (reference: a queen put on s, python-chess attacks_mask, farthest attacked
    square per direction); g = 1 everywhere, u = occupancy -> number of pieces on the ray.
(c) convolution semantics: knight-tap kernel ones -> occupied knight squares of s; king-zone ring ones -> occupied
    king neighbours; centre tap -> the square itself.
(d) zero-init: forward output exactly 0 (FP32 and CPU bf16 autocast); gradient reaches w_out at init and every
    parameter once w_out is non-zero.
"""
import os, sys
import numpy as np
import torch
import chess

from board_mixers import (BoardConv, RayScan, RAY_DIRS, CONV_TAPS, ray_next_table, ray_squares, conv_tap_matrix)
from fry_testlib import TEST_FENS, frame

N_BLACK = 0


def sgn(v):
  return (v > 0) - (v < 0)


def direction_of(s, t):
  df, dr = chess.square_file(t) - chess.square_file(s), chess.square_rank(t) - chess.square_rank(s)
  return (sgn(df), sgn(dr))


def test_tables():
  nxt = ray_next_table()
  empty = chess.Board(None)
  n_sq = 0
  for s in range(64):
    b = empty.copy()
    b.set_piece_at(s, chess.Piece(chess.QUEEN, chess.WHITE))
    att = list(b.attacks(s))
    for d, step in enumerate(RAY_DIRS):
      ref = sorted([t for t in att if direction_of(s, t) == step], key=lambda t: chess.square_distance(s, t))
      got = ray_squares(s, d)
      assert got == ref, (s, d, got, ref)
      # next table walk == ray_squares
      walk, c = [], int(nxt[d, s])
      while c != 64:
        walk.append(c); c = int(nxt[d, c])
      assert walk == ref, (s, d, walk, ref)
      n_sq += len(ref)
  assert int(nxt[:, 64].ne(64).sum()) == 0
  assert n_sq == 1456, n_sq             # sum of queen mobility on an empty board
  m = conv_tap_matrix()
  assert m.shape == (17, 25) and torch.equal(m.sum(1), torch.ones(17)) and int(m.sum(0).max()) == 1
  # taps vs python-chess on a centre square: king zone + knight offsets
  s = chess.D4
  king = set(chess.SquareSet(chess.BB_KING_ATTACKS[s])) | {s}
  knight = set(chess.SquareSet(chess.BB_KNIGHT_ATTACKS[s]))
  tap_sq = [chess.square(chess.square_file(s) + df, chess.square_rank(s) + dr) for df, dr in CONV_TAPS]
  assert set(tap_sq[:9]) == king and set(tap_sq[9:]) == knight and len(set(tap_sq)) == 17
  print(f'(a) tables: rays of all 64 squares x 8 directions == python-chess queen rays ({n_sq} ray squares); '
        f'conv taps == king zone + knight offsets: OK')


def positions(extra_jsonl=None, n_extra=400):
  fens = list(TEST_FENS)
  if extra_jsonl and os.path.exists(extra_jsonl):
    with open(extra_jsonl) as fh:
      for i, line in enumerate(fh):
        if i % 53 == 0:
          fens.append(line.split('"FEN": "')[1].split('"')[0])
        if len(fens) >= len(TEST_FENS) + n_extra:
          break
  rng = np.random.default_rng(3)
  for k in range(100):                    # random playouts
    b = chess.Board()
    for _ in range(int(rng.integers(5, 80))):
      mv = list(b.legal_moves)
      if not mv:
        break
      b.push(mv[int(rng.integers(len(mv)))])
    fens.append(b.fen())
  global N_BLACK
  N_BLACK = sum(chess.Board(f).turn == chess.BLACK for f in fens)
  return [frame(chess.Board(f)) for f in fens]


def codes(fb):
  c = np.zeros(64, np.int64)
  for s, p in fb.piece_map().items():
    c[s] = p.piece_type + (0 if p.color == chess.WHITE else 6)
  return c


def test_scan(boards):
  rs = RayScan(16, channels=13)
  cs = torch.from_numpy(np.stack([codes(b) for b in boards]))            # [N, 64]
  N = cs.shape[0]
  onehot = torch.nn.functional.one_hot(cs, 13).float()                    # [N, 64, 13]
  onehot[:, :, 0] = 0.0                                                   # empty squares carry nothing
  occ = (cs > 0).float()
  u = onehot.unsqueeze(2).expand(N, 64, 8, 13).contiguous()
  g = (1.0 - occ).reshape(N, 64, 1, 1).expand(N, 64, 8, 13).contiguous()
  h = rs.scan(u, g)                                                       # [N, 64, 8, 13]
  u1 = occ.reshape(N, 64, 1, 1).expand(N, 64, 8, 13).contiguous()
  cnt = rs.scan(u1, torch.ones_like(u1))[..., 0]                          # [N, 64, 8]
  bad = 0
  for i, fb in enumerate(boards):
    for s in range(64):
      b2 = fb.copy()
      b2.set_piece_at(s, chess.Piece(chess.QUEEN, chess.WHITE))
      att = list(chess.SquareSet(b2.attacks_mask(s)))
      for d, step in enumerate(RAY_DIRS):
        ray = [t for t in att if direction_of(s, t) == step]
        far = max(ray, key=lambda t: chess.square_distance(s, t)) if ray else None
        first = int(codes(fb)[far]) if (far is not None and fb.piece_at(far) is not None) else 0
        ref = torch.zeros(13)
        if first:
          ref[first] = 1.0
        n_on_ray = sum(1 for t in ray_squares(s, d) if fb.piece_at(t) is not None)
        if not torch.equal(h[i, s, d], ref) or int(cnt[i, s, d]) != n_on_ray:
          bad += 1
  print(f'(b) scan on {N} positions ({N_BLACK} Black to move before framing): '
        f'first piece on the ray and piece count on the ray vs python-chess: {N * 512 - bad} / {N * 512} (square, direction) '
        f'pairs identical')
  assert bad == 0


def test_scan_random():
  """random u and g in (0, 1) vs the explicit sum over each ray (plain loops), FP64."""
  rs = RayScan(16, channels=5)
  g0 = torch.Generator().manual_seed(1)
  u = torch.randn(3, 64, 8, 5, generator=g0, dtype=torch.float64)
  g = torch.rand(3, 64, 8, 5, generator=g0, dtype=torch.float64)
  h = rs.scan(u, g)
  ref = torch.zeros_like(h)
  for s in range(64):
    for d in range(8):
      pre = torch.ones(3, 5, dtype=torch.float64)
      for r in ray_squares(s, d):
        ref[:, s, d] += pre * u[:, r, d]
        pre = pre * g[:, r, d]
  err = float((h - ref).abs().max())
  print(f'(b2) scan with random u, g in (0, 1) vs the explicit per-ray sum: max |diff| {err:.2e} (FP64)')
  assert err < 1e-12


def test_conv(boards):
  bc = BoardConv(16, channels=3)
  k = torch.zeros(3, 1, 17)
  k[0, 0, 9:] = 1.0                       # knight taps
  k[1, 0, :9] = 1.0; k[1, 0, 4] = 0.0     # king ring
  k[2, 0, 4] = 1.0                        # centre
  k5 = torch.matmul(k, bc.taps).reshape(3, 1, 5, 5)
  cs = torch.from_numpy(np.stack([codes(b) for b in boards]))
  occ = (cs > 0).float().unsqueeze(-1).expand(-1, -1, 3).contiguous()
  out = bc.depthwise(occ, k5)
  bad = 0
  for i, fb in enumerate(boards):
    o = fb.occupied
    for s in range(64):
      ref = (bin(chess.BB_KNIGHT_ATTACKS[s] & o).count('1'), bin(chess.BB_KING_ATTACKS[s] & o).count('1'),
             int(fb.piece_at(s) is not None))
      if tuple(int(round(float(v))) for v in out[i, s]) != ref:
        bad += 1
  print(f'(c) conv on {len(boards)} positions: occupied knight squares / king neighbours / self vs python-chess: '
        f'{len(boards) * 64 - bad} / {len(boards) * 64} squares identical')
  assert bad == 0


def test_zero_and_grad():
  torch.manual_seed(0)
  for m in (BoardConv(64, 32), RayScan(64, 8)):
    x = torch.randn(5, 64, 64)
    y = m(x)
    assert torch.equal(y, torch.zeros_like(y)) and torch.equal(x + y, x)
    with torch.autocast('cpu', dtype=torch.bfloat16):
      yb = m(x)
    assert float(yb.detach().abs().max()) == 0.0
    (m(x) * torch.randn(5, 64, 64)).sum().backward()
    g = {n: (p.grad is not None and float(p.grad.abs().sum()) > 0) for n, p in m.named_parameters()}
    assert g['w_out.weight'], g
    m.zero_grad()
    with torch.no_grad():
      m.w_out.weight.normal_(0, 0.1)
    (m(x) * torch.randn(5, 64, 64)).sum().backward()
    g = {n: (p.grad is not None and float(p.grad.abs().sum()) > 0) for n, p in m.named_parameters()}
    assert all(g.values()), g
    print(f'(d) {type(m).__name__}: output 0 at init (FP32, bf16 autocast), x + y == x; gradient at init on w_out; '
          f'with w_out live on all {len(g)} tensors: OK')


if __name__ == '__main__':
  test_tables()
  B = positions(sys.argv[1] if len(sys.argv) > 1 else os.environ.get('CERES_TEST_PUZZLE_JSONL'))
  test_scan(B)
  test_scan_random()
  test_conv(B)
  test_zero_and_grad()
  print('ALL OK')
