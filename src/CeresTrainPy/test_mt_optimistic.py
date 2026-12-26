"""Optimistic policy readout of the move-token decoder (LossMoveTokenOptimisticPolicyMultiplier /
MoveTokenOptimisticServeBlend, 2026-12-26).

    python test_mt_optimistic.py                         unit part (CPU)
    python test_mt_optimistic.py <work dir> [data] [cpu] + the real train.py path (resume a checkpoint into the net
                                                         with the readout switched on)

  (a) switching the readout on changes no other initial value; in eval mode with blend 0 the outputs are the
      control's bit for bit
  (b) training mode stashes the optimistic logits [B, 1858]; eval with blend 1 serves exactly those logits, blend 0.5
      the mean of the two readouts; the value outputs do not depend on the blend
  (c) ONNX: the blended net exports and matches torch; its graph has the node count of the plain net
  (d) refusals: blend without the loss weight, the weight without move tokens / without the uncertainty head / with
      the lookahead, a blend on a BT6 net
  (e) train.py: resume a checkpoint into the net with the readout (CheckpointResumeAllowNewParameters): outputs before
      the first step == the checkpointed net, the run trains on, the readout moves, all finite
"""
import glob
import os
import sys

os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_ARGS = sys.argv[1:]
CPU = 'cpu' in _ARGS
if not _ARGS:
  sys.argv = [sys.argv[0]]

import torch

from test_ffn_moe import build, make_config, make_live, records, quiet, VDEEP_NET, _export_and_compare

NET = {'NumLayers': 4, 'BT6TermsLayers': [0, 1, 2, 3], 'BT6EdgeSites': [1]}     # the flat BT6 base of the tests, 4 layers
W = {'LossMoveTokenOptimisticPolicyMultiplier': 0.5}


def _eval(net, sq):
  net.eval()
  with torch.no_grad():
    return net(sq, None)


def test_unit():
  ctl = build(NET)[0]
  opt = build(NET, W)[0]
  sd_c, sd_o = ctl.state_dict(), opt.state_dict()
  new = sorted(set(sd_o) - set(sd_c))
  assert new == ['move_tokens.mt_pol_opt_bias', 'move_tokens.pol_opt.weight'], new
  assert not (set(sd_c) - set(sd_o)) and all(torch.equal(sd_c[k], sd_o[k]) for k in sd_c), 'another initial value changed'
  for n in (ctl, opt):
    make_live(n)
  opt.load_state_dict({**opt.state_dict(), **ctl.state_dict()})          # the same live weights in both
  sq = records(8)
  a, b = _eval(ctl, sq), _eval(opt, sq)
  assert all(torch.equal(x, y) for x, y in zip(a, b) if torch.is_tensor(x)), 'blend 0 is not the control'
  print(f'(a) the readout adds {new}; every other initial value unchanged; eval at blend 0 == control bit for bit')

  # (b) the stash of a training-mode forward against the served blends
  mt = opt.move_tokens
  opt.train()
  with torch.no_grad():
    opt(sq, None)
  stash = mt._last_pol_opt
  assert stash is not None and stash.shape == (sq.shape[0], 1858) and torch.isfinite(stash).all()
  pol0 = a[0].float()
  mt.optimistic_blend = 1.0
  pol1 = _eval(opt, sq)[0].float()
  mt.optimistic_blend = 0.5
  r_half = _eval(opt, sq)
  mt.optimistic_blend = 0.0
  d1 = float((pol1 - stash.float()).abs().max())
  dh = float((r_half[0].float() - 0.5 * (pol0 + pol1)).abs().max())
  dv = max(float((x.float() - y.float()).abs().max()) for x, y in zip(r_half[1:], a[1:]) if torch.is_tensor(x))
  moved = float((pol1 - pol0).abs().max())
  assert d1 < 2e-4 and dh < 2e-4 and dv == 0.0 and moved > 1e-2, (d1, dh, dv, moved)
  assert mt._last_pol_opt is None, 'an eval forward left a stale stash'
  print(f'(b) stash [B, 1858] finite; blend 1 serves the stashed logits (max diff {d1:.1e}), blend 0.5 the mean '
        f'({dh:.1e}); readouts differ by up to {moved:.2f}; value outputs independent of the blend')

  # (b2) MoveTokenOptimisticDetach: the stash gives gradient to the readout and its bias only
  for detach, want_others in ((False, True), (True, False)):
    mt.optimistic_detach = detach
    opt.train(); opt.zero_grad(set_to_none=True)
    opt(sq, None)
    mt._last_pol_opt.float().clamp_min(-20).sum().backward()
    mt._last_pol_opt = None
    with_grad = {n for n, p_ in opt.named_parameters() if p_.grad is not None and float(p_.grad.abs().max()) > 0}
    own = {'move_tokens.pol_opt.weight', 'move_tokens.mt_pol_opt_bias'}
    assert own <= with_grad and (len(with_grad - own) > 50) == want_others and (want_others or with_grad == own), (detach, len(with_grad))
  mt.optimistic_detach = False
  opt.zero_grad(set_to_none=True)
  print('(b2) without detach the readout loss reaches the decoder and the trunk; with MoveTokenOptimisticDetach only the readout and its bias get gradient')

  # (c) ONNX of the blended net
  import onnx, tempfile
  counts = {}
  for lam in (0.0, 0.5):
    mt.optimistic_blend = lam
    worst, n_cmp, _, ops = _export_and_compare(opt, f'optimistic blend {lam}', sq)
    counts[lam] = (worst, n_cmp, len(ops))
  mt.optimistic_blend = 0.0
  assert counts[0.0][2] == counts[0.5][2], f'the blended graph has another node count: {counts}'
  print(f'(c) ONNX at blend 0 and 0.5 match torch (max rel diff {counts[0.0][0]:.1e} / {counts[0.5][0]:.1e}, '
        f'{counts[0.5][1]} outputs); both graphs have {counts[0.5][2]} nodes')


def test_refusals():
  n = 0
  for net_over, opt_over, what in (
      (NET, {'MoveTokenOptimisticServeBlend': 0.5}, 'blend without the loss weight'),
      (NET, {**W, 'MoveTokenOptimisticServeBlend': 1.5}, 'blend > 1'),
      (NET, {**W, 'LossUNCMultiplier': 0}, 'no uncertainty head'),
      ({**NET, 'UseMoveTokens': False}, W, 'no move tokens'),
      ({**NET, 'Lookahead': True}, W, 'with the lookahead'),
      (NET, {**W, 'MoveTokenOptimisticServeBlend': 0.5}, 'blend on a BT6 net (config)')):
    try:
      make_config(net_over, opt_over)
    except (ValueError, AssertionError):
      n += 1
      continue
    raise AssertionError(f'not refused: {what}')
  print(f'(d) {n} config refusals')


def test_train():
  sys.argv = [sys.argv[0]] + _ARGS            # test_opacity_resume reads <work dir> [data dir] [cpu] itself
  import test_opacity_resume as T               # its harness set-up (R.OPT on the vdeep recipe, run_train, EXEC)
  R = T.R
  R.stage_base()
  ckpt_path = R.checkpoint_of('rs_base', R.BASE_POSITIONS)
  names = R.base_names()
  tag = 'rs_optimistic'
  R.write_config(tag, opt=R.resume_opt({**W, 'CheckpointResumeAllowNewParameters': True}))
  text = T.run_train(tag, dump=os.path.join(R.WORK, f'dump_{tag}.pt'))
  new_keys, kept, fresh, diffs, dump = R.compare_resume(tag, 'rs_base', ckpt_path, names)
  assert sorted(new_keys) == ['move_tokens.mt_pol_opt_bias', 'move_tokens.pol_opt.weight'], new_keys
  assert diffs['eval bitwise'] and diffs['bf16-train bitwise'], diffs
  final = torch.load(R.checkpoint_of(tag, R.BASE_POSITIONS + R.MORE_POSITIONS), map_location='cpu', weights_only=False)
  fm = {k.replace('_orig_mod.', ''): v.cpu() for k, v in final['model'].items()}
  assert all(torch.isfinite(v).all() for v in fm.values() if v.is_floating_point())
  moved = [k for k in new_keys if not torch.equal(fm[k], dump['model'][k])]
  assert len(moved) == 2, moved
  print(f'(e) train.py resume with the readout switched on: {len(new_keys)} new tensors, every existing tensor == '
        f'checkpoint, outputs before the first step == the checkpointed net (eval and bf16 training mode), optimizer '
        f'state of {kept} parameters kept, {fresh} new without moments; trained on, all finite, both readout tensors moved '
        f'(max |w| {float(fm["move_tokens.pol_opt.weight"].abs().max()):.4f})')


if __name__ == '__main__':
  test_unit()
  test_refusals()
  if [a for a in _ARGS if a != 'cpu']:
    test_train()
  print('test_mt_optimistic: ALL OK')
