"""Retained capabilities from lion.guided_refinement.population; provenance and consumers: archive/2026-11-29/capabilities.json."""
import torch
from scipy.stats import beta

def cp(k, n, tail):
    if n == 0:
        return (0.0, 1.0)
    return (float(beta.ppf(tail, k, n - k + 1)) if k else 0.0, float(beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.0)

def ranks(x):
    (_, inverse, counts) = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    return (counts.cumsum(0) - counts + (counts.double() - 1) / 2)[inverse]

def correlation(x, y, rank=False):
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        return (None, 'non-finite values')
    if x.unique().numel() < 2 or y.unique().numel() < 2:
        return (None, 'constant metric')
    if rank:
        (x, y) = (ranks(x), ranks(y))
    return (float(torch.corrcoef(torch.stack((x, y)))[0, 1]), '')
