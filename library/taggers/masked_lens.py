"""Affine masked lenses with BERT's frozen MLM LayerNorm and decoder."""
import torch
from torch import nn
from torch.nn import functional as F


class MaskedLenses(nn.Module):
    def __init__(self, predictions, heads):
        super().__init__()
        d = predictions.decoder.weight.shape[1]
        self.weight = nn.Parameter(torch.eye(d)[None].repeat(heads, 1, 1))
        self.bias = nn.Parameter(torch.zeros(heads, d))
        norm = predictions.transform.LayerNorm
        self.register_buffer('norm_weight', norm.weight.detach().clone())
        self.register_buffer('norm_bias', norm.bias.detach().clone())
        self.eps = norm.eps
        self.register_buffer('decoder', predictions.decoder.weight.detach().clone())
        self.register_buffer('decoder_bias', predictions.decoder.bias.detach().clone())

    def forward(self, x, heads=None):
        index = slice(None) if heads is None else heads
        h = torch.einsum('nld,lod->nlo', x, self.weight[index]) + self.bias[index]
        h = F.layer_norm(h, h.shape[-1:], self.norm_weight, self.norm_bias, self.eps)
        return F.linear(h, self.decoder, self.decoder_bias)
