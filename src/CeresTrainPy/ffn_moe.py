# License Notice

"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.

Ceres is free software distributed under the terms of the GNU General Public License v3.0.
You should have received a copy of the GNU General Public License along with CeresTrain.
If not, see <http://www.gnu.org/licenses/>.
"""

# End of License Notice

"""Top-k routed Mixture-of-Experts FFN (config FFNMoEExperts / FFNMoETopK / FFNMoELayers / FFNMoEAuxWeight, 2026-11-28).

A MoE layer replaces that encoder layer's dense FFN (encoder_layer.EncoderLayer.mlp) with

  router    Linear(D -> E, no bias) on the FFN's (normalised) input x
  probs     softmax over the E experts (FP32)
  top-k     the k largest probs, renormalised to sum 1  ->  gate [.., E] (zeros for the unselected experts)
  output    sum_e gate_e * expert_e(x)

Every expert is an mlp2_layer.MLP2Layer of the dense FFN's own form (activation, biases), hidden width
round(FFNMultiplier * D / k): the k selected experts together cost what the dense FFN costs per token.

All experts are computed densely and combined with the sparse gate matrix. That is the same function as sparse
dispatch (an unselected expert has weight exactly 0), deterministic, free of data-dependent shapes (ONNX / TensorRT:
TopK + Equal + Mul + ReduceSum, no Scatter), and every expert parameter takes part in every backward (DDP sees no
unused parameters). The cost is E/k times the dense FFN FLOPs at training and at inference.

Load balancing (Switch Transformer): aux = E * sum_e f_e * P_e, f_e = share of tokens whose top-1 expert is e,
P_e = mean router probability of e (over batch and tokens). aux == 1 at uniform routing. Stashed per forward in
training mode only (_last_aux, and the detached top-1 shares _last_top1_frac for logging); ceres_net gathers the
layers' stashes, train.py adds FFNMoEAuxWeight * mean over the MoE layers to the loss. Not part of the export.
"""

import torch

from mlp2_layer import MLP2Layer


def moe_gate(probs: torch.Tensor, top_k: int):
  """Sparse gate [.., E] from router probabilities [.., E]: the top-k probs renormalised to sum 1, zeros elsewhere.
  Returns (gate, top_idx [.., k])."""
  top_v, top_i = torch.topk(probs, top_k, dim=-1)
  top_v = top_v / top_v.sum(dim=-1, keepdim=True)
  E = probs.shape[-1]
  # one-hot of the selected indices without Scatter: [.., k, E] == comparison, weighted, summed over k
  onehot = (top_i.unsqueeze(-1) == torch.arange(E, device=probs.device)).to(probs.dtype)
  gate = (onehot * top_v.unsqueeze(-1)).sum(dim=-2)
  return gate, top_i


def switch_aux_loss(probs: torch.Tensor, top1: torch.Tensor):
  """Switch load-balancing loss E * sum_e f_e * P_e over all leading dims. probs [.., E] (FP32), top1 [..] (int).
  Returns (aux scalar, f [E] detached)."""
  E = probs.shape[-1]
  p = probs.reshape(-1, E)
  f = torch.nn.functional.one_hot(top1.reshape(-1), E).to(p.dtype).mean(dim=0)
  P = p.mean(dim=0)
  return E * (f * P).sum(), f.detach()


class FFNMoE(torch.nn.Module):
  def __init__(self, model_dim: int, expert_hidden: int, num_experts: int, top_k: int, activation_type: str,
               norm_type: str, layer_num: int = None, ffn_bias: bool = None, init_seed: int = None):
    """init_seed: when given, every parameter of this module is (re)initialised from a private generator seeded with
    it (the nn.Linear default distributions), so the module's init does not depend on, or advance, the global RNG
    stream. The caller builds the module inside torch.random.fork_rng as well."""
    super().__init__()
    assert num_experts >= 1 and 1 <= top_k <= num_experts and expert_hidden >= 1
    self.num_experts = int(num_experts)
    self.top_k = int(top_k)
    self.expert_hidden = int(expert_hidden)
    self.layer_num = layer_num
    self.moe_router = torch.nn.Linear(model_dim, num_experts, bias=False)
    self.experts = torch.nn.ModuleList(
      [MLP2Layer(model_dim=model_dim, ffn_inner_dim=expert_hidden, out_dim=model_dim, activation_type=activation_type,
                 norm_type=norm_type, use_global=False, use_te=False, layer_num=layer_num,
                 **({} if ffn_bias is None else {'bias': ffn_bias}))
       for _ in range(num_experts)])
    self._last_aux = None
    self._last_top1_frac = None
    if init_seed is not None:
      self._reinit(init_seed)

  @torch.no_grad()
  def _reinit(self, seed: int):
    # nn.Linear's default init (kaiming_uniform_(a=sqrt(5)) for the weight, U(+-1/sqrt(fan_in)) for the bias) is
    # U(+-1/sqrt(fan_in)) for both; drawn here from a private generator.
    g = torch.Generator().manual_seed(int(seed) % (2 ** 63))
    for m in self.modules():
      if isinstance(m, torch.nn.Linear):
        bound = 1.0 / (m.in_features ** 0.5)
        m.weight.copy_(torch.empty(m.weight.shape).uniform_(-bound, bound, generator=g))
        if m.bias is not None:
          m.bias.copy_(torch.empty(m.bias.shape).uniform_(-bound, bound, generator=g))

  def route(self, x: torch.Tensor):
    """(probs FP32 [.., E], gate FP32 [.., E], top_idx [.., k])"""
    probs = torch.softmax(self.moe_router(x).float(), dim=-1)
    gate, top_i = moe_gate(probs, self.top_k)
    return probs, gate, top_i

  def forward(self, x: torch.Tensor):
    """Returns (None, out): the MLP2Layer signature (before_linear2, out); there is no single before_linear2 here
    (config refuses SoftMoE second-layer modes with FFNMoE)."""
    probs, gate, top_i = self.route(x)
    gate = gate.to(x.dtype)
    out = None
    for e, expert in enumerate(self.experts):
      y = expert(x)[1] * gate[..., e:e + 1]
      out = y if out is None else out + y
    if self.training:   # no attribute writes in eval mode (the ONNX exporter traces the eval forward)
      self._last_aux, self._last_top1_frac = switch_aux_loss(probs, top_i[..., 0])
    return None, out


def resolve_moe_layers(spec, num_layers: int):
  """FFNMoELayers -> sorted list of layer indices. 'alternate' = 1, 3, 5, ... (< num_layers)."""
  if isinstance(spec, str):
    if spec != 'alternate':
      raise ValueError(f"FFNMoELayers must be 'alternate' or a list of layer indices, got {spec!r}")
    return list(range(1, num_layers, 2))
  if not isinstance(spec, (list, tuple)) or not all(isinstance(i, int) and not isinstance(i, bool) for i in spec):
    raise ValueError(f"FFNMoELayers must be 'alternate' or a list of integer layer indices, got {spec!r}")
  if len(spec) == 0:
    raise ValueError('FFNMoELayers is empty (FFNMoEExperts > 0 needs at least one MoE layer)')
  if len(set(spec)) != len(spec):
    raise ValueError(f'FFNMoELayers has duplicate layer indices: {spec!r}')
  bad = [i for i in spec if not 0 <= i < num_layers]
  if bad:
    raise ValueError(f'FFNMoELayers indices {bad} out of range [0, NumLayers={num_layers})')
  return sorted(spec)


def moe_stats(top1_frac: torch.Tensor):
  """Per layer from the top-1 shares [n_layers, E]: (max share [n], usage entropy in nats [n]; log(E) = uniform)."""
  f = top1_frac.float()
  ent = -(f * torch.log(f.clamp_min(1e-12))).sum(dim=-1)
  return f.max(dim=-1).values, ent
