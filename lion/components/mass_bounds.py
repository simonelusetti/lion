"""Retained capabilities from lion.guided_refinement.binwise; provenance and consumers: archive/2026-11-29/capabilities.json."""
import torch
from scipy.optimize import linprog

def minimize(lower, upper, correctness):
    feasible = bool((lower <= upper).all() and lower.sum() <= 1 + 1e-12 and (upper.sum() >= 1 - 1e-12))
    if not feasible:
        return (0.0, None, None)
    q = lower.clone()
    remaining = 1 - float(q.sum())
    for index in correctness.argsort(stable=True).tolist():
        extra = min(remaining, float(upper[index] - q[index]))
        q[index] += extra
        remaining -= extra
    value = float(q @ correctness)
    independent = linprog(correctness.numpy(), A_eq=torch.ones(1, len(q)).numpy(), b_eq=[1.0], bounds=list(zip(lower.tolist(), upper.tolist())), method='highs')
    if not independent.success or abs(independent.fun - value) > 1e-09 or abs(float(q.sum()) - 1) > 1e-09:
        raise ArithmeticError('Bounded-simplex solution disagrees with independent linear program')
    if value < float(correctness.min()) - 1e-10 or value > float(correctness.max()) + 1e-10:
        raise ArithmeticError('Optimized bound outside bin-correctness range')
    return (value, q, float(independent.fun))
