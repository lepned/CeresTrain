"""MoveTokenEarlyReadLayer / EdgePolicyLogits (2026-11-28) on the full 256x8 d2 nets (CPU).
  python3 test_mt_early_edgepol.py <smoke config dir>      (configs pzc256x8d2_ctl / _early / _edgepol)
(a) zero-init: the arm's outputs == the control's, eval and train mode (all control tensors loaded into the arm);
(b) with the new tensors live: the export-fused eval decoder path == the unfused (training) path, FP32;
(c) the edge-policy term itself: the arm's token logits minus the same net with w_ep = 0 == rms(edge[from, to]) . w_ep
    on every valid candidate (an explicit per-token reference from the gathered edge state);
(d) the early read changes the output only through its tensors (zeroing them restores the control output exactly).
"""
import io, os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')
import torch
from config import Configuration
from ceres_net import CeresNet
import test_bt6_hybrid as H

CFG = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('CERES_TEST_SMOKE_CFG')
if not CFG:
  sys.exit('usage: test_mt_early_edgepol.py <config directory> (or set CERES_TEST_SMOKE_CFG)')


def build(idd):
  sink, so = io.StringIO(), sys.stdout
  sys.stdout = sink
  try:
    cfg = Configuration(CFG, idd)
    torch.manual_seed(int(cfg.Opt_TorchSeed))
    net = CeresNet(None, cfg, policy_loss_weight=cfg.Opt_LossPolicyMultiplier, value_loss_weight=cfg.Opt_LossValueMultiplier,
                   moves_left_loss_weight=cfg.Opt_LossMLHMultiplier, unc_loss_weight=cfg.Opt_LossUNCMultiplier,
                   value2_loss_weight=cfg.Opt_LossValue2Multiplier, q_deviation_loss_weight=cfg.Opt_LossQDeviationMultiplier,
                   value_diff_loss_weight=cfg.Opt_LossValueDMultiplier, value2_diff_loss_weight=cfg.Opt_LossValue2DMultiplier,
                   action_loss_weight=cfg.Opt_LossActionMultiplier, uncertainty_policy_weight=cfg.Opt_LossUncertaintyPolicyMultiplier,
                   action_uncertainty_loss_weight=cfg.Opt_LossActionUncertaintyMultiplier, q_ratio=cfg.Data_FractionQ)
  finally:
    sys.stdout = so
  return net


def outs(net, sq):
  with torch.no_grad():
    return [o for o in net(sq, None) if torch.is_tensor(o)]


def live(net, names, seed=4):
  g = torch.Generator().manual_seed(seed)
  P = dict(net.named_parameters())
  with torch.no_grad():
    for n in names:
      sc = 0.5 if P[n].ndim == 1 or P[n].shape[-1] == 1 else 1.0 / P[n].shape[-1] ** 0.5
      P[n].copy_(torch.randn(P[n].shape, generator=g) * sc)


def main():
  sq = H.records(8)
  ctl = build('pzc256x8d2_ctl')
  g = torch.Generator().manual_seed(9)
  with torch.no_grad():          # every zero-init control tensor live too (edge sites, readers, w_edge ...)
    for p in ctl.parameters():
      if float(p.abs().max()) == 0.0:
        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
  sd = ctl.state_dict()
  for arm, newn in (('early', ('move_tokens.early_gain', 'move_tokens.early_from.weight', 'move_tokens.early_to.weight')),
                    ('edgepol', ('move_tokens.w_ep',))):
    net = build(f'pzc256x8d2_{arm}')
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert sorted(missing) == sorted(newn) and not unexpected, (missing, unexpected)
    for mode in ('eval', 'train'):
      ctl.train(mode == 'train'); net.train(mode == 'train')
      torch.manual_seed(0); a = outs(ctl, sq)
      torch.manual_seed(0); b = outs(net, sq)
      assert all(torch.equal(x, y) for x, y in zip(a, b)), f'{arm} {mode}: output differs from control at zero init'
    print(f'(a) {arm}: zero-init outputs == control (eval and train mode, live control tensors)')
    live(net, newn)
    net64 = net.eval()
    sq64 = sq
    mt = net64.move_tokens
    assert mt.export_fused
    f = outs(net64, sq64)
    mt.export_fused = False
    u = outs(net64, sq64)
    mt.export_fused = True
    d = max(float((x - y).abs().max()) for x, y in zip(f, u))
    ctl64 = ctl.eval()
    c = outs(ctl64, sq64)
    moved = float((f[0] - c[0]).abs().max())
    print(f'(b) {arm}: live new tensors: fused eval path vs unfused path max |diff| {d:.2e} (FP32); policy moved by {moved:.3g} vs control')
    assert d < 1e-4 and moved > 1e-3
    if arm == 'edgepol':
      # explicit reference: capture the decoder's edge state and token selection, recompute the per-token term
      cap = {}
      orig = mt._edge_rows
      def hook(edge, sel):
        cap['edge'], cap['sel'] = edge, sel
        return orig(edge, sel)
      mt._edge_rows = hook
      with torch.no_grad():
        pol_live = net64(sq64, None)[0]
        w = mt.w_ep.detach().clone()
        mt.w_ep.zero_()
        pol_zero = net64(sq64, None)[0]
        mt.w_ep.copy_(w)
      mt._edge_rows = orig
      edge, sel = cap['edge'], cap['sel']
      B, M = sel.shape
      bad, n_chk = 0, 0
      for bi in range(B):
        for k in range(M):
          pair = int(sel[bi, k]); fr, to = pair // 64, pair % 64
          e = edge[bi, fr, to].float()
          ref = float((e * torch.rsqrt(e.pow(2).mean() + 1e-6)) @ w[:, 0])
          for slot in range(4):
            idx = (mt.mv_pair_slot == pair * 4 + slot).nonzero()
            if idx.numel():
              j = int(idx[0, 0])
              if pol_zero[bi, j] > -25:         # a valid candidate (floor entries are constant)
                n_chk += 1
                if abs(float(pol_live[bi, j] - pol_zero[bi, j]) - ref) > 2e-5:
                  bad += 1
      print(f'(c) edgepol: per-move logit change == rms(edge[from, to]) . w_ep on {n_chk - bad} / {n_chk} candidate moves')
      assert bad == 0 and n_chk > 100
    else:
      with torch.no_grad():
        for n in newn:
          dict(net64.named_parameters())[n].zero_()
      z = outs(net64, sq64)
      assert all(torch.equal(x, y) for x, y in zip(z, c)), 'early: zeroing the new tensors does not restore the control'
      print('(d) early: zeroing the new tensors restores the control output exactly (FP32)')
    ctl.train()
  print('ALL OK')


if __name__ == '__main__':
  main()
