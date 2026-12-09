"""Reusable marginalised-removal primitives, Fisher geometry, MLM head slicing, and REML mixed models."""
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm as normal_dist
import torch


# ---------------------------------------------------------------------------
# Budget & atomic checkpoint helpers
# ---------------------------------------------------------------------------

class BudgetTracker:
    def __init__(self, total_hours, checkpoint_minutes=15.0):
        self.t0 = time.monotonic()
        self.total_sec = float(total_hours) * 3600.0
        self.ckpt_sec = float(checkpoint_minutes) * 60.0

    def elapsed(self):
        return time.monotonic() - self.t0

    def remaining(self):
        return max(0.0, self.total_sec - self.elapsed())

    def module_allowance(self, soft_hours, reserve_hours=0.5):
        rem = max(0.0, self.remaining() - reserve_hours * 3600.0)
        return min(float(soft_hours) * 3600.0, max(300.0, rem))


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Single-WP candidates, MLM head slicing on support S, and BERT forward passes
# ---------------------------------------------------------------------------

def build_single_wp_candidate_mask(tokenizer, device):
    special = set(tokenizer.all_special_ids)
    V = len(tokenizer)
    toks = tokenizer.convert_ids_to_tokens(list(range(V)))
    mask = [
        (i not in special) and (not t.startswith("##")) and (not t.startswith("[unused"))
        for i, t in enumerate(toks)
    ]
    return torch.tensor(mask, dtype=torch.bool, device=device)


def extract_mlm_support_head(bert_mlm, support_ids):
    dec = bert_mlm.cls.predictions.decoder
    w_s = dec.weight.detach()[support_ids]
    b_s = dec.bias.detach()[support_ids]
    return {
        "E_S_f32": w_s.float().contiguous(),
        "b_S_f32": b_s.float().contiguous(),
        "E_S_f16": w_s.half().contiguous(),
        "b_S_f16": b_s.half().contiguous(),
    }


@torch.no_grad()
def bert_hidden_and_support_logits(bert_mlm, ids, attn, pos_b, pos_t, head_s):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        hidden = bert_mlm.bert(input_ids=ids, attention_mask=attn, return_dict=False)[0]
        h_sel = hidden[pos_b, pos_t]
        t_sel = bert_mlm.cls.predictions.transform(h_sel)
        logits_s = torch.nn.functional.linear(t_sel, head_s["E_S_f16"], head_s["b_S_f16"])
    return h_sel, t_sel, logits_s


@torch.no_grad()
def bert_hidden_only(bert_mlm, ids, attn, pos_b, pos_t):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        hidden = bert_mlm.bert(input_ids=ids, attention_mask=attn, return_dict=False)[0]
        h_sel = hidden[pos_b, pos_t]
    return h_sel


@torch.no_grad()
def bert_full_vocab_logits(bert_mlm, ids, attn, pos_b, pos_t):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        hidden = bert_mlm.bert(input_ids=ids, attention_mask=attn, return_dict=False)[0]
        h_sel = hidden[pos_b, pos_t]
        logits = bert_mlm.cls(h_sel)
    return logits.float()


@torch.no_grad()
def run_batched_support(bert_mlm, ids_2d, pos_b_list, pos_t_list, head_s, batch_size, attn_2d=None):
    """Evaluate ids_2d [N_rows, L] in chunks, returning logits_S [N_pts, M] (pos_b_list non-decreasing)."""
    device = ids_2d.device
    N_rows, L = ids_2d.shape
    M = head_s["E_S_f16"].shape[0]
    pos_b = torch.as_tensor(pos_b_list, dtype=torch.long, device=device)
    pos_t = torch.as_tensor(pos_t_list, dtype=torch.long, device=device)
    out = torch.empty(len(pos_b), M, dtype=torch.float16, device=device)
    for start in range(0, N_rows, batch_size):
        end = min(N_rows, start + batch_size)
        p0 = int(torch.searchsorted(pos_b, start, right=False).item())
        p1 = int(torch.searchsorted(pos_b, end, right=False).item())
        if p0 == p1:
            continue
        attn = attn_2d[start:end] if attn_2d is not None else torch.ones(end - start, L, dtype=torch.bool, device=device)
        _, _, ls = bert_hidden_and_support_logits(
            bert_mlm, ids_2d[start:end], attn, pos_b[p0:p1] - start, pos_t[p0:p1], head_s,
        )
        out[p0:p1] = ls
    return out


# ---------------------------------------------------------------------------
# Vectorized support probabilities, centered log-probs, and Fisher geometry
# ---------------------------------------------------------------------------

def support_probs_and_logp_vec(logits_s, focal_slots):
    """[N, M] logits_s + per-row focal_slots [N] (-1 => no drop) -> (p, ell) in float64."""
    l_s = logits_s.double().clone()
    N, M = l_s.shape
    drop = focal_slots >= 0
    if drop.any():
        d_rows = drop.nonzero(as_tuple=True)[0]
        d_cols = focal_slots[d_rows]
        l_s[d_rows, d_cols] = -torch.inf
        log_p = l_s.log_softmax(-1)
        p = log_p.exp()
        p[d_rows, d_cols] = 0.0
        log_p[d_rows, d_cols] = 0.0
        denom = torch.where(drop, float(M - 1), float(M))[:, None]
        mean_l = log_p.sum(-1, keepdim=True) / denom
        ell = log_p - mean_l
        ell[d_rows, d_cols] = 0.0
        return p, ell
    log_p = l_s.log_softmax(-1)
    p = log_p.exp()
    return p, log_p - log_p.mean(-1, keepdim=True)


def probs_to_centered_logp_vec(p_s, focal_slots):
    N, M = p_s.shape
    lp = p_s.clamp_min(1e-30).log()
    drop = focal_slots >= 0
    if drop.any():
        d_rows = drop.nonzero(as_tuple=True)[0]
        d_cols = focal_slots[d_rows]
        lp[d_rows, d_cols] = 0.0
        denom = torch.where(drop, float(M - 1), float(M))[:, None]
        mean_l = lp.sum(-1, keepdim=True) / denom
        ell = lp - mean_l
        ell[d_rows, d_cols] = 0.0
        return ell
    return lp - lp.mean(-1, keepdim=True)


def fisher_center(x, p):
    return x - (x * p).sum(-1, keepdim=True)


def fisher_dot(x, y, p):
    return (p * fisher_center(x, p) * fisher_center(y, p)).sum(-1)


def fisher_norm2(x, p):
    xc = fisher_center(x, p)
    return (p * xc * xc).sum(-1)


def fisher_cos(x, y, p):
    nx = fisher_norm2(x, p).clamp_min(1e-30).sqrt()
    ny = fisher_norm2(y, p).clamp_min(1e-30).sqrt()
    return fisher_dot(x, y, p) / (nx * ny)


def euclid_cos(x, y):
    xc = x - x.mean(-1, keepdim=True)
    yc = y - y.mean(-1, keepdim=True)
    nx = xc.square().sum(-1).clamp_min(1e-30).sqrt()
    ny = yc.square().sum(-1).clamp_min(1e-30).sqrt()
    return (xc * yc).sum(-1) / (nx * ny)


# ---------------------------------------------------------------------------
# Exact 1-random-intercept REML linear mixed model: y ~ X beta + u_g + eps
# ---------------------------------------------------------------------------

def fit_reml_random_intercept(y, X, groups, col_names):
    """Exact REML fit for y = X beta + u_g + eps (u_g ~ N(0, sigma_u^2), eps ~ N(0, sigma_e^2))."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    groups = np.asarray(groups)
    N, p = X.shape
    if N <= p + 2:
        return {"ok": False, "reason": f"insufficient rows N={N}, p={p}"}

    uniq_g, g_inv = np.unique(groups, return_inverse=True)
    n_g = len(uniq_g)
    # Vectorized group aggregation via bincount / sorting (fast even for N=24,000!)
    order = np.argsort(g_inv, kind="stable")
    g_sorted = g_inv[order]
    X_s = X[order]
    y_s = y[order]
    counts = np.bincount(g_sorted, minlength=n_g).astype(np.float64)
    starts = np.concatenate(([0], np.cumsum(counts.astype(np.int64))[:-1]))
    Xg_sum = np.add.reduceat(X_s, starts, axis=0)  # [n_g, p]
    yg_sum = np.add.reduceat(y_s, starts)          # [n_g]
    XtX = X_s.T @ X_s
    Xty = X_s.T @ y_s
    yty = float(y_s @ y_s)

    def _eval(tau):
        c = tau / (1.0 + counts * tau)  # [n_g]
        logdet_V = float(np.log1p(counts * tau).sum())
        XtViX = XtX - (Xg_sum.T * c) @ Xg_sum
        XtViy = Xty - Xg_sum.T @ (c * yg_sum)
        sign, logdet_XtViX = np.linalg.slogdet(XtViX)
        if sign <= 0:
            return 1e30, None, None, None
        beta = np.linalg.solve(XtViX, XtViy)
        # r^T V^{-1} r = y^T V^{-1} y - beta^T X^T V^{-1} y (exact at GLS beta!)
        yViy = yty - float((c * yg_sum * yg_sum).sum())
        rtr = max(1e-12, yViy - float(beta @ XtViy))
        sigma2_e = rtr / (N - p)
        nll = 0.5 * (logdet_V + logdet_XtViX + (N - p) * math.log(sigma2_e))
        return nll, beta, sigma2_e, XtViX

    res = minimize_scalar(lambda lt: _eval(math.exp(lt))[0], bounds=(-16.0, 8.0), method="bounded")
    tau_opt = math.exp(res.x)
    nll_opt, beta, s2_e, XtViX = _eval(tau_opt)
    nll_0, beta0, s2_e0, XtViX0 = _eval(0.0)
    if nll_0 <= nll_opt:
        tau_opt, nll_opt, beta, s2_e, XtViX = 0.0, nll_0, beta0, s2_e0, XtViX0

    cov_beta = s2_e * np.linalg.inv(XtViX)
    se = np.sqrt(np.maximum(1e-18, np.diag(cov_beta)))
    z_vals = beta / se
    p_vals = 2.0 * (1.0 - normal_dist.cdf(np.abs(z_vals)))

    effects = {}
    for i, name in enumerate(col_names):
        effects[name] = {
            "coef": float(beta[i]),
            "se": float(se[i]),
            "ci_low": float(beta[i] - 1.95996398454 * se[i]),
            "ci_high": float(beta[i] + 1.95996398454 * se[i]),
            "z": float(z_vals[i]),
            "p_value": float(p_vals[i]),
        }
    return {
        "ok": True, "n_obs": int(N), "n_groups": int(n_g),
        "sigma2_u": float(tau_opt * s2_e), "sigma2_e": float(s2_e),
        "icc": float(tau_opt / (1.0 + tau_opt)),
        "effects": effects, "cov_beta": cov_beta.tolist(), "col_names": list(col_names),
    }
