"""Reply stream (reply_stream.py; config ReplyStream / ReplyK / ReplyR / ReplyLayers / ReplyDim / ReplySoftMinTemp /
ReplyToValue / ReplyMateCheck / ReplyAuxWeight / ReplyScorerWeight). CPU only, FP32.

  (a) the flat-BT6 configs pz2_ctl (256 x 8) and pz2_vdeep (256 x 24) without the keys build with the parameter count,
      initial-parameter digest and outputs of the code before the reply stream existed (the numbers recorded for
      test_side_registers from that code); ReplyStream false is identical
  (b) zero-init: the arms keep every control tensor (same RNG stream); with the live control's tensors loaded their
      outputs == the control's exactly, eval and train mode
  (c) exactness vs python-chess on >= 500 positions (fixed FENs, playouts, puzzle FENs incl. mate-in-2 themes): the
      root's legal 1858 moves; the selection (policy half / forcing half) vs an independent sort; every selected move's
      afterstate (codes, castling rights, en-passant square); the opponent's legal reply set (from-to pairs); mate /
      stalemate (no legal reply) flags; the reply selection (all when <= R); every grandchild (codes, castling rights,
      en-passant square, our legal move set, mated / stalemated flags); the mate-in-one flag (never a false mate; recall)
  (d) soft-min == min as T -> 0 (toy); live: outputs change, only the K selected logits move; gradients reach every new
      tensor through the real loss (ReplyAuxWeight + ReplyScorerWeight on); weight-decay and Muon partitions
  (e) ONNX export of the 256 x 8 arm: onnxruntime == torch (FP32), also with the move tokens capped at 80, and the real
      save_model path with CERES_MT_EXPORT_MAX=80
  (f) config refusals
  cost: extra MACs per position (FLOP counter) and wall time of the exact part on CPU

  python test_reply_stream.py [--no-onnx]      (e) needs onnx / onnxruntime / onnx_ir (the server env)
"""
import copy
import glob
import os
import random
import sys
import time

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_ffn_moe import (VDEEP_NET, build, n_params, param_digest, make_live, output_digest, records, quiet,
                          _export_and_compare, _config, _plain_net, _close)
from test_side_registers import REF, CTL, sha_outputs, _muon_preds

ARMS = {'ctl': CTL, 'vdeep': {}}
RS = {'ReplyStream': True}
RS_LEAN = {'ReplyStream': True, 'ReplyMateCheck': False, 'ReplyScorerWeight': 0.0, 'ReplyLayers': 1, 'ReplyK': 4, 'ReplyR': 4}
PUZZLE_GLOBS = tuple(p for p in os.environ.get('CERES_TEST_PUZZLE_GLOBS', '').split(';') if p)   # ';'-separated globs of labelled puzzle jsonl files


def _new_keys(sd):
  return [k for k in sd if k.startswith('reply_stream.')]


# --------------------------------------------------------------------------- (a) nets without the keys unchanged
def test_controls_unchanged():
  exact = sys.platform == 'win32'
  for name, over in ARMS.items():
    ref = REF[name]
    net, _ = build(over)
    assert n_params(net) == ref['params'], (name, n_params(net))
    assert _close(param_digest(net), ref['digest'], 1e-9), (name, param_digest(net))
    s0 = sha_outputs(net)
    make_live(net)
    s1 = sha_outputs(net)
    for i, (g, r) in enumerate(zip(output_digest(net), ref['live'])):
      assert _close(g[0], r[0], 1e-6) and _close(g[1], r[1], 1e-6), (name, i, g, r)
    if exact:
      assert (s0, s1) == (ref['sha_init'], ref['sha_live']), (name, s0, s1)
    net0, _ = build({**over, 'ReplyStream': False})
    assert n_params(net0) == ref['params'] and param_digest(net0) == param_digest(build(over)[0])
    assert sha_outputs(net0) == s0
    print(f'(a) {name}: {ref["params"]:,} params, parameter digest, live output digest '
          f'{"and exact output sha (init " + s0 + ", live " + s1 + ")" if exact else "(sha check is Windows-only)"} '
          f'== pre-change code; ReplyStream false identical')


# --------------------------------------------------------------------------- (b) zero-init identity
def test_zero_init_identity():
  counts = {}
  for name, over in ARMS.items():
    for tag, rs in (('rs', RS), ('rs_lean', RS_LEAN)):
      ctl, _ = build(over)
      arm, cfg = build({**over, **rs})
      csd, asd = ctl.state_dict(), arm.state_dict()
      new = _new_keys(asd)
      assert sorted(set(asd) - set(csd)) == sorted(new) and not (set(csd) - set(asd)), name
      for k, v in csd.items():
        assert torch.equal(v, asd[k]), (name, k)
      n_new = n_params(arm) - REF[name]['params']
      assert n_new == sum(p.numel() for p in arm.reply_stream.parameters())
      counts[f'{name}+{tag}'] = (n_params(arm), n_new)
      arm2, _ = build({**over, **rs}, seed=778)
      assert not torch.equal(arm2.reply_stream.w_from.weight, arm.reply_stream.w_from.weight)   # init follows the seed
      make_live(ctl)
      missing, unexpected = arm.load_state_dict(ctl.state_dict(), strict=False)
      assert sorted(missing) == sorted(new) and not unexpected, (missing, unexpected)
      assert sha_outputs(arm) == sha_outputs(ctl), (name, tag)
      sq = records(8)
      n_eq = 0
      for mode in ('eval', 'train'):
        outs = []
        for net in (ctl, arm):
          net.train(mode == 'train')
          torch.manual_seed(5)
          with torch.no_grad():
            outs.append(net(sq, None))
        for i, (a, b) in enumerate(zip(*outs)):
          if torch.is_tensor(a):
            assert torch.equal(a, b), (name, tag, mode, i)
            n_eq += 1
      print(f'(b) {name}+{tag}: {n_params(arm):,} params (= {REF[name]["params"]:,} + {n_new:,}); all {len(csd)} control '
            f'tensors identical at init; with the live control loaded, {n_eq} outputs (eval + train) bit-identical')
  return counts


# --------------------------------------------------------------------------- (c) exactness vs python-chess
def _positions(n_puzzle=600, n_mate=150, n_play=40, seed=1128):
  import chess
  from fry_testlib import TEST_FENS
  out = [(chess.Board(f), None) for f in TEST_FENS]
  crafted = ['4k3/8/8/2KPp2r/8/8/8/8 w - e6 0 1', '8/8/8/K2pP2q/8/8/8/7k w - d6 0 1', 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
             'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1', 'r3k2r/8/8/8/1b6/8/8/R3K2R w KQkq - 0 1', '4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1',
             '4k3/8/8/3pP3/8/8/8/4K2R w K d6 0 1', '8/8/3k4/8/4pP2/8/8/3K1B2 b - f3 0 1', 'r3k2r/p6p/8/8/8/8/P6P/R3K2R w KQkq - 0 1',
             'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3', '6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1',
             'k7/8/1K6/8/8/8/8/1Q6 w - - 0 1', '7k/8/8/8/8/8/1p6/K7 b - - 0 1', '4k3/4P3/4K3/8/8/8/8/8 b - - 0 1',
             'r1b1k2r/ppppnppp/2n2q2/2b5/3NP3/2P1B3/PP3PPP/RN1QKB1R w KQkq - 0 1']
  out += [(chess.Board(f), None) for f in crafted]
  rng = random.Random(seed)
  for g in range(n_play):
    b = chess.Board()
    for ply in range(rng.randint(5, 150)):
      mv = list(b.legal_moves)
      if not mv:
        break
      sharp = [m for m in mv if b.is_capture(m) or b.gives_check(m) or m.promotion or b.is_castling(m)]
      b.push(rng.choice(sharp) if sharp and rng.random() < 0.3 else rng.choice(mv))
      if ply % 9 == 4:
        out.append((b.copy(stack=False), None))
  files = []
  for pat in PUZZLE_GLOBS:
    files = sorted(glob.glob(pat))
    if files:
      break
  n_pz = n_mt = 0
  per = max(1, n_puzzle // max(1, len(files)))
  for p in files:
    k = km = 0
    with open(p, encoding='utf-8') as fh:
      for i, line in enumerate(fh):
        fen = line.split('"FEN": "')[1].split('"')[0]
        sol = line.split('"SolutionUci": "')[1].split('"')[0] if '"SolutionUci": "' in line else None
        is_mate = 'mateIn2' in line.split('"Themes": "')[1].split('"')[0] if '"Themes": "' in line else False
        if is_mate and km < n_mate // max(1, len(files)):
          out.append((chess.Board(fen), sol)); km += 1
        elif i % 53 == 7 and k < per:
          out.append((chess.Board(fen), sol)); k += 1
        if k >= per and km >= n_mate // max(1, len(files)):
          break
    n_pz += k; n_mt += km
  out = [(b, s) for b, s in out if b.is_valid() and not b.is_game_over()]
  return out, n_pz, n_mt


def _pair_of(fb, m):
  import chess
  if fb.is_castling(m):
    return 4 * 64 + (7 if chess.square_file(m.to_square) == 6 else 0)
  return m.from_square * 64 + m.to_square


def _codes(fb):
  from fry_testlib import piece_codes
  return [int(x) for x in piece_codes(fb)]


def _state(fb):
  import chess
  return (_codes(fb), [fb.has_kingside_castling_rights(chess.WHITE), fb.has_queenside_castling_rights(chess.WHITE)],
          fb.ep_square if fb.ep_square is not None else 64)


def _small_module():
  from reply_stream import ReplyStream
  torch.manual_seed(3)
  m = ReplyStream(16, 16, 32, 6, 8, 1, 'RMSNorm', 0.1, True, True, True, 8, False, False)
  m.eval()
  m.keep_debug = True
  return m


def test_exactness(n_puzzle=600, n_mate=150):
  import chess
  from fry_testlib import frame, record_from_board, legal_move_indices
  from lc0_moves_1858 import MOVES_1858
  from reply_stream import MATE_Q
  t0 = time.time()
  pos, n_pz, n_mt = _positions(n_puzzle, n_mate)
  m = _small_module()
  K, R = m.k, m.r
  st = dict(pos=0, root_legal=0, sel=0, forcing_diff=0, moves=0, child=0, reply_sets=0, no_reply=0, mates_root=0,
            stalemates_root=0, rsel=0, tokens=0, grand=0, grand_legal=0, mated=0, stale=0, mate1_true=0, mate1_found=0,
            mate1_false=0, mate1_checked=0)
  g = torch.Generator().manual_seed(9)
  CH = 48
  for c0 in range(0, len(pos), CH):
    chunk = pos[c0:c0 + CH]
    boards = [b for b, _ in chunk]
    fbs = [frame(b) for b in boards]
    sq = torch.from_numpy(np.stack([record_from_board(b) for b in boards]))
    B = len(boards)
    pol = torch.randn(B, 1858, generator=g) * 2.0
    lmi = [legal_move_indices(b) for b in boards]
    for i, (b, sol) in enumerate(chunk):
      if sol is not None:
        mv = chess.Move.from_uci(sol)
        if b.turn == chess.BLACK:
          mv = chess.Move(chess.square_mirror(mv.from_square), chess.square_mirror(mv.to_square), mv.promotion)
        for uci, ours, _ in lmi[i]:
          if uci == mv.uci():
            pol[i, ours] += 6.0                     # the solution is usually selected (mate lines exercised)
    flow = torch.randn(B, 64, 16, generator=g)
    with torch.no_grad():
      m(flow, sq, pol, torch.zeros(B, 4, dtype=torch.long), torch.zeros(B, 4, dtype=torch.bool), torch.zeros(B, 4, 16))
    d = m._dbg
    C, G = d['C'], d['G']
    for i, fb in enumerate(fbs):
      st['pos'] += 1
      legal_idx = {ours for _, ours, _ in lmi[i]}
      got = {j for j in range(1858) if bool(d['legal1858'][i, j])}
      assert got == legal_idx, ('root legal', fb.fen(), sorted(legal_idx ^ got)[:5])
      st['root_legal'] += 1
      # forcing at the pair level (reference: a capture, or a check by the move / its queen promotion, castling aside)
      fref = set()
      for mv in fb.legal_moves:
        if mv.promotion not in (None, chess.QUEEN):
          continue
        if fb.is_capture(mv) or (not fb.is_castling(mv) and fb.gives_check(mv)):
          fref.add(_pair_of(fb, mv))
      fgot = {j for j in legal_idx if bool(d['forcing1858'][i, j])}
      fref_idx = {j for j in legal_idx if (_pair_of_idx(j) in fref)}
      st['forcing_diff'] += len(fgot ^ fref_idx)
      # selection: policy half, then forcing half (by policy) among the rest
      leg = sorted(legal_idx, key=lambda j: -float(pol[i, j]))
      s1 = leg[:m.k1]
      rest = [j for j in legal_idx if j not in s1]
      s2 = sorted(rest, key=lambda j: -(float(pol[i, j]) + 1000.0 * (j in fgot)))[:m.k2]
      want = s1 + s2
      sel = [int(x) for x, v in zip(d['idx'][i], d['m_valid'][i]) if bool(v)]
      assert sel == want, ('selection', fb.fen(), sel, want)
      st['sel'] += 1
      by_idx = {ours: uci for uci, ours, _ in lmi[i]}
      for k in range(K):
        if not bool(d['m_valid'][i, k]):
          continue
        st['moves'] += 1
        row = i * K + k
        mv = chess.Move.from_uci(by_idx[int(d['idx'][i, k])])
        if fb.piece_type_at(mv.from_square) == chess.PAWN and chess.square_rank(mv.to_square) == 7 and mv.promotion is None:
          mv = chess.Move(mv.from_square, mv.to_square, chess.KNIGHT)
        a = fb.copy(stack=False)
        a.push(mv)
        cf = frame(a)
        codes, castle, ep = _state(cf)
        assert d['child'][row].tolist() == codes, ('child codes', fb.fen(), mv)
        st['child'] += 1
        ref_pairs = {_pair_of(cf, x) for x in cf.legal_moves}
        got_pairs = {int(f) * 64 + int(t) for f, t, l in zip(C['fr'][row], C['to'][row], C['legal'][row]) if bool(l)}
        assert ref_pairs == got_pairs, ('reply set', cf.fen(), sorted(ref_pairs ^ got_pairs))
        assert int(C['n_legal'][row]) == len(ref_pairs)
        st['reply_sets'] += 1
        nr = int(C['n_legal'][row]) == 0
        assert nr == (cf.is_checkmate() or cf.is_stalemate()) and (nr and bool(C['in_check'][row])) == cf.is_checkmate()
        st['no_reply'] += 1
        st['mates_root'] += int(cf.is_checkmate()); st['stalemates_root'] += int(cf.is_stalemate())
        # castling rights / ep of the child as the module uses them: recomputed through its helpers
        from reply_stream import child_castle, ep_after
        fr_, to_, mov_ = (torch.tensor([mv.from_square]), torch.tensor([_pair_of(fb, mv) % 64]),
                          torch.tensor([_codes(fb)[mv.from_square]]))
        assert child_castle(d['them'][i:i + 1], to_).tolist()[0] == castle, ('child castle', fb.fen(), mv)
        assert int(ep_after(fr_, to_, mov_)) == ep, ('child ep', fb.fen(), mv)
        # reply selection: all legal replies when <= R, distinct
        tv = d['tv'][row]
        rs = [int(x) for x, v in zip(d['rsel'][row], tv) if bool(v)]
        assert len(rs) == min(R, len(ref_pairs)) and len(set(rs)) == len(rs), ('reply selection', cf.fen())
        st['rsel'] += 1
        for j in range(R):
          if not bool(tv[j]):
            continue
          st['tokens'] += 1
          tok = row * R + j
          slot = int(d['rsel'][row, j])
          pr = int(C['fr'][row, slot]) * 64 + int(C['to'][row, slot])
          rep = [x for x in cf.legal_moves if _pair_of(cf, x) == pr and x.promotion in (None, chess.QUEEN)][0]
          gb = cf.copy(stack=False)
          gb.push(rep)
          gf = frame(gb)
          gcodes, gcastle, gep = _state(gf)
          assert d['gcodes'][tok].tolist() == gcodes, ('grandchild codes', cf.fen(), rep)
          assert child_castle(d['ours_after'][row:row + 1], torch.tensor([int(C['to'][row, slot])])).tolist()[0] == gcastle
          assert int(ep_after(C['fr'][row, slot:slot + 1], C['to'][row, slot:slot + 1], C['mover'][row, slot:slot + 1])) == gep
          st['grand'] += 1
          gref = {_pair_of(gf, x) for x in gf.legal_moves}
          ggot = {int(f) * 64 + int(t) for f, t, l in zip(G['fr'][tok], G['to'][tok], G['legal'][tok]) if bool(l)}
          assert gref == ggot, ('grandchild legal', gf.fen(), sorted(gref ^ ggot))
          st['grand_legal'] += 1
          mated = bool(G['in_check'][tok]) and int(G['n_legal'][tok]) == 0
          stale = (not bool(G['in_check'][tok])) and int(G['n_legal'][tok]) == 0
          assert mated == gf.is_checkmate() and stale == gf.is_stalemate()
          st['mated'] += int(mated); st['stale'] += int(stale)
          # mate in one for us after the reply
          truth = False
          for x in gf.legal_moves:
            if gf.gives_check(x):
              gf.push(x)
              mate = gf.is_checkmate()
              gf.pop()
              if mate:
                truth = True
                break
          found = bool(d['mate1'][tok])
          st['mate1_checked'] += 1
          st['mate1_true'] += int(truth); st['mate1_found'] += int(found and truth); st['mate1_false'] += int(found and not truth)
          assert not (found and not truth), ('false mate', gf.fen())
  rec = st['mate1_found'] / max(1, st['mate1_true'])
  print(f'(c) {st["pos"]} positions ({n_pz} puzzle FENs, {n_mt} mate-in-2 FENs, the rest fixed / crafted / playouts): root '
        f'legal 1858 set exact {st["root_legal"]}/{st["pos"]}; selection == independent sort {st["sel"]}/{st["pos"]} '
        f'(forcing flags vs python-chess differ on {st["forcing_diff"]} moves)')
  print(f'(c) {st["moves"]} selected moves: afterstate codes / castling / e.p. exact {st["child"]}/{st["moves"]}; legal '
        f'reply set exact {st["reply_sets"]}/{st["moves"]}; no-legal-reply flags exact ({st["mates_root"]} mates, '
        f'{st["stalemates_root"]} stalemates); reply selection (all when <= R, distinct) {st["rsel"]}/{st["moves"]}')
  print(f'(c) {st["tokens"]} reply tokens: grandchild codes / castling / e.p. exact {st["grand"]}/{st["tokens"]}; our legal '
        f'move set exact {st["grand_legal"]}/{st["tokens"]}; mated {st["mated"]} / stalemated {st["stale"]} flags exact; '
        f'mate-in-one (MATE_Q {MATE_Q}): {st["mate1_found"]}/{st["mate1_true"]} found (recall {100 * rec:.1f} %), '
        f'{st["mate1_false"]} false; {time.time() - t0:.0f} s')
  return st


def _pair_of_idx(j):
  from lc0_moves_1858 import FROM_1858, TO_1858
  return FROM_1858[j] * 64 + TO_1858[j]


# --------------------------------------------------------------------------- (d) soft-min, live, gradients
def test_soft_min():
  from reply_stream import soft_min
  g = torch.Generator().manual_seed(4)
  s = torch.rand(64, 6, 8, generator=g) * 2 - 1
  valid = torch.rand(64, 6, 8, generator=g) > 0.3
  valid[0, 0] = False
  ref = torch.where(valid, s, torch.full_like(s, 9.0)).amin(dim=-1)
  ref = torch.where(valid.any(-1), ref, torch.zeros_like(ref))
  mean = (s * valid).sum(-1) / valid.sum(-1).clamp(min=1)
  errs = []
  for T in (1.0, 0.1, 0.01, 1e-3, 1e-4):
    v, w = soft_min(s, valid, torch.tensor(T))
    assert bool((v >= ref - 1e-6).all()) and bool((v <= mean + 1e-6).all())
    errs.append(float((v - ref).abs().max()))
  assert errs[-1] < 1e-4 and all(a >= b - 1e-7 for a, b in zip(errs, errs[1:])), errs
  print(f'(d) soft-min vs true min over valid entries (toy 64 x 6 x 8): max |diff| at T = 1, 0.1, 0.01, 1e-3, 1e-4: '
        f'{", ".join(f"{e:.1e}" for e in errs)}; always inside [min, mean]; no valid entry -> 0')


def test_live_and_gradients():
  from wd_partition import partition_weight_decay
  from test_bt6_hybrid import run_loss, batch_for
  arm, cfg = build({**CTL, **RS, 'ReplyAuxWeight': 0.1})
  sq = records(8)
  # a policy target on the stream's own selected moves (the policy loss only reads moves with target mass)
  arm.eval()
  arm.reply_stream.keep_debug = True
  with torch.no_grad():
    arm(sq, None)
  sel_idx, sel_ok = arm.reply_stream._dbg['idx'], arm.reply_stream._dbg['m_valid']
  arm.reply_stream.keep_debug = False
  batch = batch_for(8)
  pt = torch.zeros(8, 1858).scatter(1, sel_idx, sel_ok.float() * torch.linspace(1.0, 0.2, sel_idx.shape[1]))
  batch['policies'] = pt / pt.sum(dim=1, keepdim=True)
  arm.train()
  torch.manual_seed(5)
  loss = run_loss(arm, batch, sq)
  loss.backward()
  rs = arm.reply_stream
  assert float(rs.policy_w.grad.abs().sum()) > 0 and float(rs.value_inject.weight.grad.abs().sum()) > 0
  assert float(rs.sc_sq.weight.grad.abs().sum()) > 0
  at_init = [k for k, p in arm.named_parameters() if k.startswith('reply_stream.') and p.grad is not None and float(p.grad.abs().sum()) > 0]
  arm.zero_grad(set_to_none=True)
  arm.eval()
  with torch.no_grad():
    ref = arm(sq, None)
  ref_pol, ref_val = ref[0].detach().clone(), ref[1].detach().clone()
  gg = torch.Generator().manual_seed(11)
  with torch.no_grad():
    for k, p in arm.named_parameters():
      if k.startswith('reply_stream.') and float(p.abs().max()) == 0.0:
        p.copy_(torch.randn(p.shape, generator=gg) * 0.05)
    rs.policy_w.fill_(2.0)
    ret = arm(sq, None)
  dp, dv = float((ret[0] - ref_pol).abs().max()), float((ret[1] - ref_val).abs().max())
  assert dp > 1e-3 and dv > 1e-4, (dp, dv)
  changed = (ret[0] - ref_pol).abs() > 0
  assert int(changed.sum(dim=1).max()) <= rs.k, int(changed.sum(dim=1).max())
  arm.train()
  torch.manual_seed(5)
  loss = run_loss(arm, batch, sq)
  loss.backward()
  new = [(k, p) for k, p in arm.named_parameters() if k.startswith('reply_stream.')]
  dead = [k for k, p in new if p.grad is None or float(p.grad.abs().sum()) == 0.0]
  assert not dead, dead
  print(f'(d) 256x8+rs live: policy max |diff| {dp:.3f} (at most {rs.k} logits per position move), value {dv:.4f}; through '
        f'the real loss (ReplyAuxWeight 0.1, ReplyScorerWeight 0.1) gradient on all {len(new)} new tensors; at init on '
        f'{len(at_init)} of them (the aux loss reaches the reply body from step 0)')
  decay, no_decay = partition_weight_decay(arm)
  for k in ('reply_stream.policy_w', 'reply_stream.log_temp', 'reply_stream.log_temp_v', 'reply_stream.sc_type',
            'reply_stream.blocks.0.rel.C1', 'reply_stream.blocks.0.rel.Pq', 'reply_stream.in_norm.scale',
            'reply_stream.blocks.0.ln1.scale', 'reply_stream.w_feat.bias'):
    assert k in no_decay, k
  for k in ('reply_stream.w_from.weight', 'reply_stream.w_par.weight', 'reply_stream.w_feat.weight',
            'reply_stream.blocks.0.qkv.weight', 'reply_stream.blocks.2.ffn_out.weight', 'reply_stream.value_inject.weight',
            'reply_stream.score_out.weight', 'reply_stream.sc_sq.weight'):
    assert k in decay, k
  preds = _muon_preds()
  pd = dict(arm.named_parameters())
  blk2d = [k for k in pd if k.startswith('reply_stream.blocks.') and pd[k].ndim == 2 and '.rel.' not in k]
  rest2d = [k for k in pd if k.startswith('reply_stream.') and k not in blk2d and pd[k].ndim == 2]
  for scope in ('all-non-trunk', 'all-non-trunk+decoder', 'final-only'):
    use = preds[scope]
    assert blk2d and all(use(k, pd[k]) for k in blk2d), scope
    assert not any(use(k, pd[k]) for k in rest2d), (scope, [k for k in rest2d if use(k, pd[k])])
  print(f'(d) weight-decay partition complete (raw parameters / relation tables / norms no_decay, Linears decay); Muon '
        f'scopes: the {len(blk2d)} reply-block matrices in Muon, the {len(rest2d)} input / relation / score / scorer / '
        f'inject matrices AdamW')


# --------------------------------------------------------------------------- (e) ONNX
def test_onnx():
  arm, _ = build({**CTL, **RS})
  make_live(arm)
  arm.eval()
  sq = records(8)
  w, n_cmp, ref, ops = _export_and_compare(arm, 'rs96', sq)
  ctl, _ = build(CTL)
  ctl.eval()
  _, _, _, ops_c = _export_and_compare(ctl, 'ctl', sq)
  added = {op: ops.count(op) - ops_c.count(op) for op in sorted(set(ops) | set(ops_c)) if ops.count(op) != ops_c.count(op)}
  for op in ('NonZero', 'Loop', 'If'):
    assert ops.count(op) == ops_c.count(op), (op, ops.count(op), ops_c.count(op))
  print(f'(e) 256x8+rs ONNX FP32 == torch on {n_cmp} outputs, worst rel diff {w:.1e}; {len(ops) - len(ops_c)} nodes added '
        f'({len(ops_c)} -> {len(ops)}); by op: {added}')
  capped = copy.deepcopy(arm)
  quiet(capped.move_tokens.set_export_max, 80)
  w80, n_cmp, _, _ = _export_and_compare(capped.eval(), 'rs80', sq, ref_out=ref)
  print(f'(e) same net, move tokens capped at 80: ONNX == torch on {n_cmp} outputs, worst rel diff {w80:.1e}; policy / '
        f'value == the uncapped net')


def test_save_model_m80():
  import shutil, tempfile
  import onnxruntime as ort
  from save_model import save_model
  net, cfg = build({**CTL, **RS})
  make_live(net)
  d = tempfile.mkdtemp(prefix='rs_save_')
  old = os.environ.get('CERES_MT_EXPORT_MAX')
  os.environ['CERES_MT_EXPORT_MAX'] = '80'
  try:
    os.makedirs(os.path.join(d, 'nets'))
    _, log = quiet(save_model, 'rs_m80', d, cfg, net, {}, '0', True)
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
      r = net(records(8), None)
    names = [o.name for o in sess.get_outputs()]
    dv = float(np.abs(outs[names.index('value')].astype(np.float32) - r[1].float().numpy()).max())
    assert dv < 0.1, dv
    po = outs[names.index('policy')].astype(np.float32)
    same_top = int((po.argmax(1) == r[0].float().numpy().argmax(1)).sum())
    print(f'(e) save_model with CERES_MT_EXPORT_MAX=80: {onnx_files[0]} ({inp.type}) runs in onnxruntime, value vs torch '
          f'FP32 max |diff| {dv:.1e}, top policy move equal on {same_top}/8')
  finally:
    if old is None:
      os.environ.pop('CERES_MT_EXPORT_MAX', None)
    else:
      os.environ['CERES_MT_EXPORT_MAX'] = old
    shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- (f) refusals
def test_refusals():
  v = lambda over: {**VDEEP_NET, **over}
  nbt = {'NBTInnerLayers': 2, 'NBTWidthDivisor': 2, 'NBTInnerHeads': 8, 'NBTInnerPreNorm': True}
  cases = [
    (v({'ReplyK': 4}), 'ReplyK set but ReplyStream is false', None),
    (v({'ReplyStream': False, 'ReplyDim': 128}), 'ReplyDim set but ReplyStream is false', None),
    (v({'ReplyMateCheck': True}), 'ReplyMateCheck set but ReplyStream is false', None),
    (v({'ReplyAuxWeight': 0.1}), 'ReplyAuxWeight set but ReplyStream is false', None),
    (v({'ReplyStream': 1}), 'true or false', None),
    (v({'ReplyStream': True, 'ReplyK': 0}), '[1, 16]', None),
    (v({'ReplyStream': True, 'ReplyK': 17}), '[1, 16]', None),
    (v({'ReplyStream': True, 'ReplyK': 2.0}), 'integer', None),
    (v({'ReplyStream': True, 'ReplyR': 0}), '[1, 32]', None),
    (v({'ReplyStream': True, 'ReplyR': 33}), '[1, 32]', None),
    (v({'ReplyStream': True, 'ReplyLayers': 0}), '[1, 8]', None),
    (v({'ReplyStream': True, 'ReplyLayers': 9}), '[1, 8]', None),
    (v({'ReplyStream': True, 'ReplyDim': 100}), 'multiple of 32', None),
    (v({'ReplyStream': True, 'ReplyDim': 16}), '[32, 1024]', None),
    (v({'ReplyStream': True, 'ReplySoftMinTemp': 0.0}), '(0.01, 10]', None),
    (v({'ReplyStream': True, 'ReplySoftMinTemp': 'x'}), 'number', None),
    (v({'ReplyStream': True, 'ReplyToValue': 1}), 'true or false', None),
    (v({'ReplyStream': True, 'ReplyMateCheck': 'yes'}), 'true or false', None),
    (v({'ReplyStream': True, 'ReplyAuxWeight': -0.1}), '>= 0', None),
    (v({'ReplyStream': True, 'ReplyScorerWeight': -1}), '>= 0', None),
    (v({'ReplyStream': True, 'Lookahead': True}), 'Lookahead', None),
    ({**{k: x for k, x in VDEEP_NET.items() if not k.startswith('MoveToken')}, 'UseMoveTokens': False, 'ReplyStream': True},
     'needs the move-token decoder', 'UseMoveTokens is off'),
    (v({'ReplyStream': True, 'ValueHeadFry': True}), 'ValueHeadFry', None),
    (v({'ReplyStream': True, 'PolicyHeadFry': True}), 'PolicyHeadFry', 'PolicyHeadFry'),
    (v({'ReplyStream': True, 'LoRARankDivisor': 4}), 'LoRA', None),
    (_plain_net({'LoopCount': 2, 'ReplyStream': True}), 'LoopCount 1', None),
    (_plain_net({**nbt, 'ReplyStream': True}), 'NBTInnerLayers 0', None),
    (_plain_net({'FryInput': True, 'ReplyStream': True}), 'FryInput', None),
    (_plain_net({'TrainOn4BoardSequences': True, 'ReplyStream': True}), 'TrainOn4BoardSequences', 'ValueHLGaussServe: TrainOn4BoardSequences'),
    ({**{k: x for k, x in VDEEP_NET.items() if not k.startswith('AttnTemplate')}, 'BT6NativeLayers': False, 'ReplyStream': True},
     'BT6NativeLayers', 'BT6Hybrid: a flat trunk'),
  ]
  n_own = n_early = 0
  for net_full, needle, alt in cases:
    try:
      _config(net_full)
    except ValueError as e:
      if (str(e).startswith('ReplyStream') or needle == 'Lookahead') and needle in str(e):
        n_own += 1
      elif alt is not None and alt in str(e):
        n_early += 1
        print(f'    {needle}: refused by an earlier check: {str(e)[:100]}')
      else:
        raise AssertionError((needle, str(e)))
    else:
      raise AssertionError(f'not refused: {needle}')
  _config(_plain_net({'ReplyStream': True}))       # a plain (non-BT6) encoder trunk with the decoder is accepted
  _config(v({**RS, 'ReplyK': 8, 'ReplyR': 12, 'ReplyDim': 256, 'ReplyMateCheck': False, 'ReplyScorerWeight': 0}))
  print(f'(f) {n_own + n_early} combinations refused ({n_own} by the ReplyStream checks): stray keys with ReplyStream '
        f'false, types / ranges of K, R, layers, dim, temperature, weights, flags; Lookahead; no decoder; ValueHeadFry; '
        f'PolicyHeadFry; LoRA; LoopCount; NBT; FryInput; TrainOn4BoardSequences; BT6 without native layers')


# --------------------------------------------------------------------------- cost (informational)
def cost_table():
  from torch.utils.flop_counter import FlopCounterMode
  from reply_stream import reply_stream_macs
  for name, over in ARMS.items():
    base, cfg = build(over)
    base.eval()
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
      base(records(1), None)
    tot = fc.get_total_flops() / 2
    for tag, rs in (('defaults K6 R8 L3 D128', RS), ('lean K4 R4 L1', RS_LEAN)):
      arm, _ = build({**over, **rs})
      arm.eval()
      fa = FlopCounterMode(display=False)
      with torch.no_grad(), fa:
        arm(records(1), None)
      rs_m = sum(v for k, d in fa.get_flop_counts().items() if k.endswith('reply_stream') and k.count('.') <= 1 for v in d.values()) / 2
      r_ = arm.reply_stream
      est = reply_stream_macs(256, 256, r_.D, r_.k, r_.r, len(r_.blocks))
      sq = records(64)
      with torch.no_grad():
        t0 = time.time(); base(sq, None); tb = time.time() - t0
        t0 = time.time(); arm(sq, None); ta = time.time() - t0
      print(f'cost {name} {tag}: +{rs_m / 1e6:.1f}M MACs/position (formula {est / 1e6:.1f}M) = {100 * rs_m / tot:.1f}% of the '
            f'whole net ({tot / 1e6:.0f}M); +{n_params(arm) - n_params(base):,} params; CPU eval forward of 64 positions '
            f'{tb:.2f} s -> {ta:.2f} s')
  for S, dm in ((512, 256), (1024, 256), (1024, 512)):
    print(f'cost formula trunk {S} / decoder {dm}: defaults +{reply_stream_macs(S, dm, 128, 6, 8, 3) / 1e6:.1f}M MACs/position')


if __name__ == '__main__':
  test_soft_min()
  test_controls_unchanged()
  test_zero_init_identity()
  test_exactness()
  test_live_and_gradients()
  test_refusals()
  if '--no-onnx' not in sys.argv:
    test_onnx()
    test_save_model_m80()
  cost_table()
  print('ALL OK')
