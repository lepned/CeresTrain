"""Unit tests of the head weight decay (opt config WeightDecayHeads; wd_partition.head_weight_matrix_names and the
optimizer construction in train.py). Small nets, CPU.

  (a) the selected tensors on four net forms (classic heads + HL-Gauss head; Fry heads; flat BT6 with the move-token
      decoder as policy owner; NBT-BT6 hybrid with BT6's attention policy head): exactly the 2-D weight matrices of
      the output heads -- no bias, no norm gain, no trunk tensor, not the shared head front end, not the value
      injects; names with torch.compile / DDP prefixes; similarly named modules are not caught
  (b) Muon (as train.py builds it: wd scale = WeightDecayHeads / WeightDecay on those tensors): with zero gradients
      one step multiplies a head matrix by exactly 1 - lr_p * WeightDecayHeads (lr_p includes a heads LR ratio), in the
      internal AdamW branch and in the Muon branch; every other decayed tensor by 1 - lr_p * WeightDecay; the no-decay
      set is untouched
  (c) AdamW-family param groups as train.py forms them: third group at WeightDecayHeads, the two others unchanged in
      membership apart from the moved tensors
  (d) config: default None (off), negative refused; train.py wiring

  python test_wd_heads.py
"""
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('CERES_AUX_FEATURES_PER_SQUARE', '0')
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')   # muon.py compiles its Newton-Schulz step: run it eagerly (no C compiler needed)

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_bt6_hybrid as H
from test_fry_blocks import ALL, BT6_FLAT, OPT, OPT_HLG, PLAIN, build
from wd_partition import HEAD_WEIGHT_DECAY_FAMILY, head_weight_matrix_names, partition_weight_decay

OPT_FULL = {**OPT_HLG, 'LossValue2Multiplier': 0.5, 'LossMLHMultiplier': 0.1}


def heads_of(net):
  decay, no_decay = partition_weight_decay(net)
  return head_weight_matrix_names(net, decay), decay, no_decay


def test_selection():
  expect = {
    'classic heads + HL-Gauss': (lambda: build(PLAIN, OPT_FULL),
      [f'{h}.{l}.weight' for h in ('hlg_head', 'mlh_head', 'policy_head', 'unc_head', 'value2_head', 'value_head')
       for l in ('fc', 'fcFinal')]),
    'Fry heads': (lambda: build(ALL, OPT_HLG),
      ['fry_policy.from_proj.weight', 'fry_policy.promo_proj.weight', 'fry_policy.to_proj.weight', 'hlg_head.fc.weight',
       'hlg_head.out.weight', 'hlg_head.squeeze.weight', 'unc_head.fc.weight', 'unc_head.fcFinal.weight',
       'value_head.fc.weight', 'value_head.fcFinal.weight']),
    'flat BT6 + move-token decoder': (lambda: build(BT6_FLAT, OPT),
      ['move_tokens.pol.weight', 'unc_head.fc.weight', 'unc_head.fcFinal.weight', 'value_head.fc.weight',
       'value_head.fcFinal.weight']),
    'NBT-BT6 hybrid': (lambda: H.build(),
      ['bt6h.policy.embedding.weight', 'bt6h.policy.key.weight', 'bt6h.policy.promotion.weight',
       'bt6h.policy.query.weight', 'mlh_head.fc.weight', 'mlh_head.fcFinal.weight', 'unc_head.fc.weight',
       'unc_head.fcFinal.weight', 'value2_head.fc.weight', 'value2_head.fcFinal.weight', 'value_head.fc.weight',
       'value_head.fcFinal.weight']),
  }
  nets = {}
  for tag, (make, want) in expect.items():
    net = make()
    names, decay, no_decay = heads_of(net)
    assert names == sorted(want), (tag, names)
    named = dict(net.named_parameters())
    for n in names:
      assert named[n].ndim == 2 and n.endswith('.weight') and n in decay and 'transformer_layer' not in n
    rest = set(named) - set(names)
    for must_not in ('headPremap.weight', 'headSharedLinear.weight', 'value_head.fc.bias', 'value_head.fcFinal.bias',
                     'move_tokens.v_inject.weight', 'move_tokens.mt_pol_bias', 'trunk_end_norm.scale',
                     'bt6h.soft_policy.query.weight'):
      assert must_not not in names
    assert all(n in rest for n in named if n.endswith('.bias') or 'transformer_layer' in n)
    nets[tag] = net
    print(f'(a) {tag}: {len(names)} head weight matrices ({sum(named[n].numel() for n in names):,} elements): '
          + ', '.join(names))
  # torch.compile / DDP name prefixes
  net = nets['classic heads + HL-Gauss']
  class Wrap(torch.nn.Module):
    def __init__(self, inner, attr):
      super().__init__()
      setattr(self, attr, inner)
  base = heads_of(net)[0]
  for chain in (('_orig_mod',), ('module',), ('_orig_mod', 'module')):
    w = net
    for attr in chain:
      w = Wrap(w, attr)
    prefix = ''.join(a + '.' for a in reversed(chain))
    decay_w = {n for n, _ in w.named_parameters() if n[len(prefix):] in heads_of(net)[1]}
    assert head_weight_matrix_names(w, decay_w) == sorted(prefix + n for n in base), chain
  # leading-component match: similarly named modules are not heads
  class Lookalike(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.value_head = torch.nn.Linear(4, 3)
      self.placement_value_head = torch.nn.Linear(4, 3)
      self.stvalue_head = torch.nn.Linear(4, 3)
      self.my_policy_head = torch.nn.Linear(4, 3)
  la = Lookalike()
  assert head_weight_matrix_names(la, {n for n, _ in la.named_parameters()}) == ['value_head.weight']
  # frozen tensors are left out
  net.value_head.fc.weight.requires_grad_(False)
  assert 'value_head.fc.weight' not in heads_of(net)[0]
  net.value_head.fc.weight.requires_grad_(True)
  print(f'    prefixes _orig_mod. / module. handled; look-alike names (placement_value_head, stvalue_head) and frozen '
        f'tensors not selected; family: {HEAD_WEIGHT_DECAY_FAMILY}')
  return nets


def test_muon(net):
  """The Muon construction of train.py for WeightDecayHeads: wd scales 0 on the no-decay set (MuonHonorNoDecay) and
  WeightDecayHeads / WeightDecay on the head matrices; a heads LR ratio on top."""
  from muon import Muon
  LR, WD, WDH, RATIO = 9e-4, 0.01, 0.1, 0.5
  names, decay, no_decay = heads_of(net)
  named = dict(net.named_parameters())
  # 'all-non-trunk' split, plus ONE head matrix moved into the Muon branch (as 'final-only' does with the heads' fc)
  muon_names = [n for n, p in named.items() if p.ndim == 2 and 'embedding' not in n and 'transformer_layer' in n]
  muon_names.append('value_head.fc.weight')
  muon = [named[n] for n in muon_names]
  adamw = [p for n, p in named.items() if n not in set(muon_names)]
  wd_scales = {named[n]: 0.0 for n in no_decay}
  assert not any(named[n] in wd_scales for n in names), 'a head matrix already carries a wd scale'
  wd_scales.update({named[n]: WDH / WD for n in names})
  lr_ratios = {p: RATIO for n, p in named.items() if n.startswith(('value_head.', 'policy_head.'))}
  opt = Muon(lr=LR, wd=WD, momentum=0.95, adamw_betas=(0.9, 0.999), muon_params=muon, adamw_params=adamw,
             lr_ratios=lr_ratios, wd_scales=wd_scales)
  before = {n: p.detach().clone() for n, p in named.items()}
  for n, p in named.items():
    p.grad = None if (n in set(muon_names) and n != 'value_head.fc.weight') else torch.zeros_like(p)
  opt.step()
  checked = {'head': 0, 'other': 0, 'no_decay': 0}
  for n, p in named.items():
    if p.grad is None:
      assert torch.equal(p, before[n])
      continue
    lr_p = LR * lr_ratios.get(p, 1.0)
    if n in names:
      factor, kind = 1 - lr_p * WDH, 'head'
    elif n in no_decay:
      factor, kind = 1.0, 'no_decay'
    else:
      factor, kind = 1 - lr_p * WD, 'other'
    assert torch.allclose(p, before[n] * factor, rtol=1e-6, atol=0), (n, kind)
    if kind != 'no_decay' and float(before[n].abs().max()) > 0:
      assert not torch.equal(p, before[n]), n
    checked[kind] += 1
  assert checked['head'] == len(names) and checked['other'] > 0 and checked['no_decay'] > 0
  f_head, f_head_r = 1 - LR * WDH, 1 - LR * RATIO * WDH
  print(f'(b) Muon, zero gradients, one step: {checked["head"]} head matrices x (1 - lr_p * {WDH}) (e.g. {f_head:.8f}; with heads '
        f'LR ratio {RATIO}: {f_head_r:.8f}; value_head.fc.weight in the Muon branch), {checked["other"]} other decayed tensors '
        f'x (1 - lr_p * {WD}), {checked["no_decay"]} no-decay tensors unchanged')


def test_adamw_groups(net):
  LR, WD, WDH = 1e-3, 0.01, 0.1
  names, decay, no_decay = heads_of(net)
  named = dict(net.named_parameters())
  wdh_set = set(names)
  groups = [
    {"params": [named[pn] for pn in sorted(decay) if "rpe_factor" not in pn and pn not in wdh_set], "weight_decay": WD},
    {"params": [named[pn] for pn in sorted(no_decay) if "rpe_factor" not in pn], "weight_decay": 0.0},
    {"params": [named[pn] for pn in names], "weight_decay": WDH},
  ]
  assert sum(len(g['params']) for g in groups) == len(named), 'every parameter in exactly one group'
  assert len({id(p) for g in groups for p in g['params']}) == len(named)
  opt = torch.optim.AdamW(groups, lr=LR, weight_decay=WD, betas=(0.9, 0.999))
  before = {n: p.detach().clone() for n, p in named.items()}
  for p in named.values():
    p.grad = torch.zeros_like(p)
  opt.step()
  for n, p in named.items():
    factor = (1 - LR * WDH) if n in wdh_set else (1.0 if n in no_decay else 1 - LR * WD)
    assert torch.allclose(p, before[n] * factor, rtol=1e-6, atol=0), n
  print(f'(c) AdamW groups: {len(groups[0]["params"])} at wd {WD}, {len(groups[1]["params"])} at 0, '
        f'{len(groups[2]["params"])} head matrices at {WDH}; one zero-gradient step decays each by its own factor')


def test_config_and_wiring():
  assert H.make_config().Opt_WeightDecayHeads is None, 'default must be off'
  assert H.make_config(opt_over={'WeightDecayHeads': 0.1}).Opt_WeightDecayHeads == 0.1
  assert H.make_config(opt_over={'WeightDecayHeads': 0}).Opt_WeightDecayHeads == 0.0
  try:
    H.make_config(opt_over={'WeightDecayHeads': -0.1})
  except ValueError as e:
    assert 'WeightDecayHeads' in str(e)
  else:
    raise AssertionError('negative WeightDecayHeads not refused')
  src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py'), encoding='utf-8').read()
  for must in ("WEIGHT_DECAY_HEADS = getattr(config, 'Opt_WeightDecayHeads', None)",
               "_wdh_names = head_weight_matrix_names(model, decay)",
               '{"params": [param_dict[pn] for pn in _wdh_names], "weight_decay": WEIGHT_DECAY_HEADS}',
               "_wd_scales.update({param_dict[pn]: WEIGHT_DECAY_HEADS / WEIGHT_DECAY for pn in _wdh_names})",
               "wd_scales=_wd_scales,"):
    assert must in src, f'train.py: {must!r} not found'
  # the scale is added after the no-decay scales and before the optimizer is built
  i_hnd = src.index("_wd_scales = {param_dict[pn]: 0.0 for pn in _honored}")
  i_wdh = src.index("_wd_scales.update({param_dict[pn]: WEIGHT_DECAY_HEADS / WEIGHT_DECAY")
  i_opt = src.index("optimizer = Muon(lr=LR, wd=WEIGHT_DECAY")
  assert i_hnd < i_wdh < i_opt
  print('(d) config: default None, 0 allowed (no decay on the head matrices), negative refused; train.py wiring present')


if __name__ == '__main__':
  nets = test_selection()
  test_muon(nets['classic heads + HL-Gauss'])
  test_adamw_groups(nets['classic heads + HL-Gauss'])
  test_config_and_wiring()
  print('ALL OK')
