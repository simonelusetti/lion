"""Independent linear/MLP readouts, vectorized over a condition axis."""
from copy import deepcopy
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F

from .model import build_tagger


class IndependentReadouts(nn.Module):
    def __init__(self, cfg, dimension, labels, heads):
        super().__init__()
        base = build_tagger(cfg, dimension, labels)
        self.linear = cfg.name == "linear"
        self.dropout = 0.0 if self.linear else cfg.dropout
        first = base.net if self.linear else base.net[0]
        self.weight = nn.Parameter(first.weight.T.detach()[None].repeat(heads, 1, 1))
        self.bias = nn.Parameter(first.bias.detach()[None].repeat(heads, 1))
        if not self.linear:
            self.output_weight = nn.Parameter(base.net[3].weight.T.detach()[None].repeat(heads, 1, 1))
            self.output_bias = nn.Parameter(base.net[3].bias.detach()[None].repeat(heads, 1))

    def forward(self, x, heads=None):
        index = slice(None) if heads is None else heads
        h = torch.einsum("ncd,cdh->nch", x, self.weight[index]) + self.bias[index]
        if self.linear:
            return h
        h = F.relu(h)
        # Common random numbers across independent conditions; each head has standard dropout.
        mask = F.dropout(torch.ones(h.shape[0], 1, h.shape[-1], device=h.device, dtype=h.dtype),
                         p=self.dropout, training=self.training)
        return torch.einsum("nch,chl->ncl", h * mask, self.output_weight[index]) + self.output_bias[index]


def clip_heads(module, maximum):
    parameters = list(module.parameters())
    norms = sum(p.grad.float().flatten(1).square().sum(-1) for p in parameters).sqrt()
    factor = (maximum / (norms + 1e-6)).clamp_max(1)
    for p in parameters:
        p.grad.mul_(factor.reshape(-1, *([1] * (p.ndim - 1))))


def stack_readouts(models):
    """Batch existing readouts, padding missing output classes out of the softmax."""
    stacked = deepcopy(models[0]).eval()
    parameters = [dict(model.named_parameters()) for model in models]
    class_bias = "bias" if stacked.linear else "output_bias"
    for name in parameters[0]:
        values = [params[name].detach() for params in parameters]
        width = max(value.shape[-1] for value in values)
        value = torch.cat([F.pad(tensor, (0, width - tensor.shape[-1]),
                                 value=-torch.inf if name == class_bias else 0) for tensor in values])
        setattr(stacked, name, nn.Parameter(value, requires_grad=False))
    return stacked


def load_readouts(path, cfg):
    """Load a saved IndependentReadouts checkpoint onto the configured device."""
    saved = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=False)
    tagger = OmegaConf.create({"name": "linear"}) if saved.get("linear", False) else cfg.tagger
    heads = saved["heads"] if isinstance(saved["heads"], int) else len(saved["heads"])
    model = IndependentReadouts(tagger, saved.get("dimension", 768), saved["labels"], heads)
    model.load_state_dict(saved["state"])
    return model.to(cfg.runtime.device).eval()
