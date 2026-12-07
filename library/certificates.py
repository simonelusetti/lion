"""Clopper-Pearson bounds, rank correlations, and bounded-simplex worst-case optimization."""
import torch
from scipy.optimize import linprog
from scipy.stats import beta


def cp(k, n, tail):
    if n == 0:
        return 0.0, 1.0
    low = float(beta.ppf(tail, k, n - k + 1)) if k else 0.0
    high = float(beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.0
    return low, high


def ranks(x):
    _, inverse, counts = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    return (counts.cumsum(0) - counts + (counts.double() - 1) / 2)[inverse]


def correlation(x, y, rank=False):
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        return None, "non-finite values"
    if x.unique().numel() < 2 or y.unique().numel() < 2:
        return None, "constant metric"
    if rank:
        x, y = ranks(x), ranks(y)
    return float(torch.corrcoef(torch.stack((x, y)))[0, 1]), ""


def minimize_simplex_bound(lower, upper, correctness):
    """Minimize q @ correctness over the simplex subject to lower <= q <= upper."""
    feasible = bool((lower <= upper).all() and lower.sum() <= 1 + 1e-12 and upper.sum() >= 1 - 1e-12)
    if not feasible:
        return 0.0, None, None
    q = lower.clone()
    remaining = 1.0 - float(q.sum())
    for index in correctness.argsort(stable=True).tolist():
        extra = min(remaining, float(upper[index] - q[index]))
        q[index] += extra
        remaining -= extra
    value = float(q @ correctness)
    independent = linprog(
        correctness.numpy(), A_eq=torch.ones(1, len(q)).numpy(), b_eq=[1.0],
        bounds=list(zip(lower.tolist(), upper.tolist())), method="highs",
    )
    if not independent.success or abs(independent.fun - value) > 1e-9 or abs(float(q.sum()) - 1) > 1e-9:
        raise ArithmeticError("Bounded-simplex solution disagrees with independent linear program")
    if value < float(correctness.min()) - 1e-10 or value > float(correctness.max()) + 1e-10:
        raise ArithmeticError("Optimized bound outside bin-correctness range")
    return value, q, float(independent.fun)
