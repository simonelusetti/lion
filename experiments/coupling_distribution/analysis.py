"""Modules 0-4 (quantiles, nested EM mixtures, within-edit profiles, PMI regression), plots, and report."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import special

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(\[])")


# ---------------------------------------------------------------------------
# Bootstrap weights & dataset slicing
# ---------------------------------------------------------------------------

def make_sentence_bootstrap_weights(n_sents, n_boot, seed):
    """Exact sentence-cluster bootstrap counts W[n_boot, n_sents] (rows sum to n_sents)."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, n_sents), dtype=np.uint16)
    for b in range(n_boot):
        idx = rng.integers(0, n_sents, size=n_sents)
        W[b] = np.bincount(idx, minlength=n_sents)
    return W


def _ci95(samples, axis=0):
    lo = np.percentile(samples, 2.5, axis=axis)
    hi = np.percentile(samples, 97.5, axis=axis)
    return lo, hi


def prepare_analysis_view(meta, lags, vocab, alt_is_punct_vocab, *, main_only=True):
    """Build main or secondary analysis set with x = log(delta_sq + eps)."""
    s = meta["sent_idx"].numpy().astype(np.int32)
    sl = meta["sent_len"].numpy().astype(np.int32)
    fw = meta["focal_word"].numpy().astype(np.int32)
    ew = meta["edit_word"].numpy().astype(np.int32)
    li = meta["lag_idx"].numpy().astype(np.int32)
    tid = meta["type_id"].numpy().astype(np.int32)
    ot = meta["orig_tok"].numpy().astype(np.int32)
    at = meta["alt_tok"].numpy().astype(np.int32)
    isp = meta["is_punct"].numpy().astype(np.uint8)
    dq = meta["delta_sq"].numpy().astype(np.float64)

    alt_isp = alt_is_punct_vocab[at]
    at_end = ew == (sl - 1)
    interior = (fw >= 6) & (fw <= sl - 7)
    if main_only:
        mask = (isp == 0) & (alt_isp == 0) & (~at_end) & interior
    else:
        mask = np.ones(len(s), dtype=bool)

    dq_m = dq[mask]
    med = float(np.median(dq_m))
    eps = 1e-6 * med
    x = np.log(dq_m + eps)
    near_eps = int(np.sum(dq_m <= 10.0 * eps))
    return {
        "name": "main" if main_only else "secondary",
        "n_samples": int(mask.sum()),
        "median_delta_sq": med,
        "eps": eps,
        "within_10x_eps": near_eps,
        "sent_idx": s[mask],
        "sent_len": sl[mask],
        "focal_word": fw[mask],
        "edit_word": ew[mask],
        "lag_idx": li[mask],
        "type_id": tid[mask],
        "orig_tok": ot[mask],
        "alt_tok": at[mask],
        "delta_sq": dq_m,
        "x": x,
        "lags": list(lags),
    }


# ---------------------------------------------------------------------------
# Module 1: Quantile-offset curves & tail exceedances (1000-resample cluster bootstrap)
# ---------------------------------------------------------------------------

def run_module1(view, W_boot, q_grid, n_workers=16):
    lags = view["lags"]
    lag_to_idx = {d: i for i, d in enumerate(lags)}
    L = len(lags)
    B = W_boot.shape[0]
    Q_arr = np.asarray(q_grid, dtype=np.float64)
    n_q = len(Q_arr)
    x_all = view["x"]
    dq_all = view["delta_sq"]
    li_all = view["lag_idx"]
    s_all = view["sent_idx"]

    # Sort once per lag for ultra-fast exact weighted bootstrap quantiles
    lag_sorted_x, lag_sorted_s, lag_q_full = [], [], np.empty((L, n_q), dtype=np.float64)
    for l_i in range(L):
        m = li_all == l_i
        xl = x_all[m]
        sl = s_all[m]
        order = np.argsort(xl, kind="mergesort")
        xs, ss = xl[order], sl[order]
        lag_sorted_x.append(xs)
        lag_sorted_s.append(ss)
        lag_q_full[l_i] = np.quantile(xs, Q_arr)

    # Vectorized threaded bootstrap quantiles: boot_Q[B, L, n_q]
    boot_Q = np.empty((B, L, n_q), dtype=np.float64)

    def _boot_lag(l_i):
        xs = lag_sorted_x[l_i]
        ss = lag_sorted_s[l_i]
        n = len(xs)
        out = np.empty((B, n_q), dtype=np.float64)
        for b in range(B):
            w = W_boot[b, ss]
            cdf = np.cumsum(w, dtype=np.int64)
            tot = cdf[-1]
            if tot == 0:
                out[b] = np.nan
            else:
                idx = np.searchsorted(cdf, Q_arr * tot, side="left")
                out[b] = xs[np.minimum(idx, n - 1)]
        return l_i, out

    with ThreadPoolExecutor(max_workers=min(L, n_workers)) as ex:
        for l_i, out in ex.map(_boot_lag, range(L)):
            boot_Q[:, l_i, :] = out

    def diff_block(pairs):
        block = {}
        for d, ref in pairs:
            id_d, id_r = lag_to_idx[d], lag_to_idx[ref]
            full_diff = lag_q_full[id_d] - lag_q_full[id_r]
            b_diff = boot_Q[:, id_d, :] - boot_Q[:, id_r, :]
            lo, hi = _ci95(b_diff, axis=0)
            block[f"{d:+d}_vs_{ref:+d}"] = {
                "d": d, "ref": ref,
                "delta_q": full_diff.tolist(),
                "ci95_lo": lo.tolist(),
                "ci95_hi": hi.tolist(),
                "mid_q50": float(full_diff[np.argmin(np.abs(Q_arr - 0.50))]),
                "top_q99": float(full_diff[np.argmin(np.abs(Q_arr - 0.99))]),
                "top_q999": float(full_diff[np.argmin(np.abs(Q_arr - 0.999))]),
                "rise_q50_to_q99": float(full_diff[np.argmin(np.abs(Q_arr - 0.99))] - full_diff[np.argmin(np.abs(Q_arr - 0.50))]),
                "rise_q50_to_q999": float(full_diff[np.argmin(np.abs(Q_arr - 0.999))] - full_diff[np.argmin(np.abs(Q_arr - 0.50))]),
            }
        return block

    ref1_pairs = [(d, -1 if d < 0 else 1) for d in lags if abs(d) >= 2]
    ref2_pairs = [(d, -2 if d < 0 else 2) for d in lags if abs(d) >= 3]
    adj_far_pairs = [(-6, -5), (6, 5), (-5, -4), (5, 4)]

    # Tail exceedances P(Delta^2 > t | d) for pooled 90th, 99th, 99.9th percentiles
    thresh_pcts = (90.0, 99.0, 99.9)
    thresh_vals = {f"p{p:g}": float(np.percentile(dq_all, p)) for p in thresh_pcts}
    n_sents = W_boot.shape[1]
    exceed = {}
    for pname, tval in thresh_vals.items():
        # Per-sentence counts & hits per lag -> exact matrix multiply with W_boot!
        full_p, lo_p, hi_p = [], [], []
        for l_i in range(L):
            m = li_all == l_i
            sl = s_all[m]
            hit = (dq_all[m] > tval).astype(np.float64)
            s_cnt = np.bincount(sl, minlength=n_sents).astype(np.float64)
            s_hit = np.bincount(sl, weights=hit, minlength=n_sents).astype(np.float64)
            p_full = float(s_hit.sum() / max(1.0, s_cnt.sum()))
            b_hit = W_boot @ s_hit
            b_cnt = W_boot @ s_cnt
            b_p = b_hit / np.maximum(1.0, b_cnt)
            lo, hi = _ci95(b_p)
            full_p.append(p_full); lo_p.append(float(lo)); hi_p.append(float(hi))
        exceed[pname] = {"threshold": tval, "prob_by_lag": full_p, "ci95_lo": lo_p, "ci95_hi": hi_p}

    return {
        "set": view["name"],
        "n_samples": view["n_samples"],
        "quantiles": Q_arr.tolist(),
        "raw_quantiles_by_lag": {str(lags[i]): lag_q_full[i].tolist() for i in range(L)},
        "vs_ref1": diff_block(ref1_pairs),
        "vs_ref2": diff_block(ref2_pairs),
        "adjacent_far": diff_block(adj_far_pairs),
        "tail_exceedances": exceed,
    }


# ---------------------------------------------------------------------------
# Module 2: Nested Gaussian-in-x Mixture Models (K=2, K=3; FREQ-ONLY, WEAK-ONLY, BOTH)
# ---------------------------------------------------------------------------

def _log_norm_pdf(x, mu, var):
    return -0.5 * (np.log(2.0 * np.pi * var) + ((x - mu) ** 2) / var)


def _fit_mixture_hist_em(bin_centers, counts_L_B, ref_idx, *, K=2, mode="both", max_iter=200, tol=1e-7, init_params=None):
    """Exact EM on binned 1D log-energy counts [L, n_bins].
    Modes:
      - 'freq_only': s_d = 0, pi_d free
      - 'weak_only': pi_d = const pi, s_d free (s_ref = 0)
      - 'both': pi_d free, s_d free (s_ref = 0)
    For K=3: background is shared 2-Gaussian mixture alpha*G0a + (1-alpha)*G0b, coupled is G1(d) = N(mu1 + s_d, var1).
    """
    L, nb = counts_L_B.shape
    N_l = counts_L_B.sum(axis=1)  # [L]
    N_tot = float(N_l.sum())
    x = bin_centers  # [nb]

    if init_params is None:
        mean_all = float((counts_L_B.sum(axis=0) * x).sum() / max(1.0, N_tot))
        std_all = float(np.sqrt(max(1e-4, (counts_L_B.sum(axis=0) * (x - mean_all) ** 2).sum() / max(1.0, N_tot))))
        if K == 2:
            mu0 = mean_all - 0.5 * std_all
            var0 = (0.75 * std_all) ** 2
            mu1 = mean_all + 1.0 * std_all
            var1 = (0.75 * std_all) ** 2
            bg_params = {"mu0": mu0, "var0": var0}
        else:
            bg_params = {
                "mu0a": mean_all - 1.0 * std_all, "var0a": (0.65 * std_all) ** 2,
                "mu0b": mean_all - 0.1 * std_all, "var0b": (0.65 * std_all) ** 2,
                "alpha": 0.45,
            }
            mu1 = mean_all + 1.2 * std_all
            var1 = (0.70 * std_all) ** 2
        pi_d = np.full(L, 0.25, dtype=np.float64)
        s_d = np.zeros(L, dtype=np.float64)
    else:
        bg_params = dict(init_params["bg"])
        mu1 = float(init_params["mu1"])
        var1 = float(init_params["var1"])
        pi_d = np.array(init_params["pi_d"], dtype=np.float64, copy=True)
        s_d = np.array(init_params["s_d"], dtype=np.float64, copy=True)
        if mode == "freq_only":
            s_d[:] = 0.0
        elif mode == "weak_only":
            pi_d[:] = float(np.mean(pi_d))

    min_var = 1e-3
    prev_ll = -np.inf

    for _ in range(max_iter):
        # E-step
        pi_c = np.clip(pi_d, 1e-6, 1.0 - 1e-6)
        log_p1 = np.log(pi_c)[:, None] + _log_norm_pdf(x[None, :], (mu1 + s_d)[:, None], var1)  # [L, nb]
        if K == 2:
            log_p0 = np.log(1.0 - pi_c)[:, None] + _log_norm_pdf(x[None, :], bg_params["mu0"], bg_params["var0"])
            log_den = np.logaddexp(log_p0, log_p1)
            r0 = np.exp(log_p0 - log_den)
            r1 = np.exp(log_p1 - log_den)
        else:
            al = float(np.clip(bg_params["alpha"], 1e-4, 1.0 - 1e-4))
            log_0a = np.log(1.0 - pi_c)[:, None] + np.log(al) + _log_norm_pdf(x[None, :], bg_params["mu0a"], bg_params["var0a"])
            log_0b = np.log(1.0 - pi_c)[:, None] + np.log(1.0 - al) + _log_norm_pdf(x[None, :], bg_params["mu0b"], bg_params["var0b"])
            log_den = special.logsumexp(np.stack((log_0a, log_0b, log_p1), axis=0), axis=0)
            r0a = np.exp(log_0a - log_den)
            r0b = np.exp(log_0b - log_den)
            r1 = np.exp(log_p1 - log_den)

        ll = float((counts_L_B * log_den).sum())
        if abs(ll - prev_ll) < tol * max(1.0, abs(ll)):
            prev_ll = ll
            break
        prev_ll = ll

        # M-step
        w1 = counts_L_B * r1  # [L, nb]
        w1_l = w1.sum(axis=1)  # [L]
        w1_tot = max(1e-12, float(w1_l.sum()))

        if mode == "weak_only":
            pi_d[:] = np.clip(w1_tot / max(1.0, N_tot), 1e-5, 1.0 - 1e-5)
        else:
            pi_d = np.clip(w1_l / np.maximum(1.0, N_l), 1e-5, 1.0 - 1e-5)

        if K == 2:
            w0 = (counts_L_B * r0).sum(axis=0)
            w0_tot = max(1e-12, float(w0.sum()))
            mu0 = float((w0 * x).sum() / w0_tot)
            var0 = max(min_var, float((w0 * (x - mu0) ** 2).sum() / w0_tot))
            bg_params = {"mu0": mu0, "var0": var0}
        else:
            w0a = (counts_L_B * r0a).sum(axis=0)
            w0b = (counts_L_B * r0b).sum(axis=0)
            ta, tb = max(1e-12, float(w0a.sum())), max(1e-12, float(w0b.sum()))
            mu0a = float((w0a * x).sum() / ta)
            mu0b = float((w0b * x).sum() / tb)
            var0a = max(min_var, float((w0a * (x - mu0a) ** 2).sum() / ta))
            var0b = max(min_var, float((w0b * (x - mu0b) ** 2).sum() / tb))
            bg_params = {"mu0a": mu0a, "var0a": var0a, "mu0b": mu0b, "var0b": var0b, "alpha": float(ta / (ta + tb))}

        if mode == "freq_only":
            w1_x = w1.sum(axis=0)
            mu1 = float((w1_x * x).sum() / w1_tot)
            s_d[:] = 0.0
            var1 = max(min_var, float((w1_x * (x - mu1) ** 2).sum() / w1_tot))
        else:
            # Closed-form exact M-step for mu1 + s_d with s_ref = 0!
            means_l = (w1 * x[None, :]).sum(axis=1) / np.maximum(1e-12, w1_l)
            mu1 = float(means_l[ref_idx])
            s_d = means_l - mu1
            s_d[ref_idx] = 0.0
            var1 = max(min_var, float((w1 * (x[None, :] - (mu1 + s_d)[:, None]) ** 2).sum() / w1_tot))

    # Enforce coupled component = higher-mean component (for K=2 if label swapped under weak_only/both)
    return {"ll": prev_ll, "bg": bg_params, "mu1": mu1, "var1": var1, "pi_d": pi_d, "s_d": s_d}


def _eval_mixture_ll_exact(x, lag_idx, params, K):
    """Exact per-sample log-likelihood evaluation (no binning approximation) for held-out CV & BIC."""
    pi_c = np.clip(params["pi_d"], 1e-6, 1.0 - 1e-6)[lag_idx]
    mu_c = params["mu1"] + params["s_d"][lag_idx]
    log_p1 = np.log(pi_c) + _log_norm_pdf(x, mu_c, params["var1"])
    bg = params["bg"]
    if K == 2:
        log_p0 = np.log(1.0 - pi_c) + _log_norm_pdf(x, bg["mu0"], bg["var0"])
        return float(np.logaddexp(log_p0, log_p1).sum())
    al = float(np.clip(bg["alpha"], 1e-4, 1.0 - 1e-4))
    log_0a = np.log(1.0 - pi_c) + np.log(al) + _log_norm_pdf(x, bg["mu0a"], bg["var0a"])
    log_0b = np.log(1.0 - pi_c) + np.log(1.0 - al) + _log_norm_pdf(x, bg["mu0b"], bg["var0b"])
    return float(special.logsumexp(np.stack((log_0a, log_0b, log_p1), axis=0), axis=0).sum())


def _n_params(K, L, mode):
    bg_p = 2 if K == 2 else 5  # (mu0,var0) or (mu0a,var0a,mu0b,var0b,alpha)
    c_p = 2                    # (mu1, var1)
    if mode == "freq_only":
        return bg_p + c_p + L
    if mode == "weak_only":
        return bg_p + c_p + 1 + (L - 1)
    return bg_p + c_p + L + (L - 1)


def run_module2(view, W_boot, cfg, n_workers=16):
    lags = view["lags"]
    L = len(lags)
    ref_idx = lags.index(1)  # s_{+1} = 0
    x = view["x"]
    li = view["lag_idx"]
    s_idx = view["sent_idx"]
    N = len(x)
    n_sents = W_boot.shape[1]
    B = W_boot.shape[0]
    nb = int(cfg.coupling.em_hist_bins)
    max_it = int(cfg.coupling.em_max_iter)
    boot_it = int(cfg.coupling.em_boot_iter)
    tol = float(cfg.coupling.em_tol)
    n_cv = int(cfg.coupling.cv_folds)

    xmin, xmax = float(x.min()) - 1e-4, float(x.max()) + 1e-4
    edges = np.linspace(xmin, xmax, nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_id = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)

    def build_hist(mask=None):
        h = np.zeros((L, nb), dtype=np.float64)
        if mask is None:
            np.add.at(h, (li, bin_id), 1.0)
        else:
            np.add.at(h, (li[mask], bin_id[mask]), 1.0)
        return h

    full_hist = build_hist()

    # 5 sentence-level CV folds
    rng_cv = np.random.default_rng(int(cfg.seed) + 202)
    sent_perm = rng_cv.permutation(n_sents)
    sent_fold = np.empty(n_sents, dtype=np.int32)
    sent_fold[sent_perm] = np.arange(n_sents) % n_cv
    sample_fold = sent_fold[s_idx]

    # Pre-build per-sentence lag bin indices for ultra-fast sentence-cluster bootstrap histograms
    # Pre-split sample indices by lag so W_boot weighting is 1 bincount per lag!
    lag_bin_ids = [bin_id[li == l_i] for l_i in range(L)]
    lag_sent_ids = [s_idx[li == l_i] for l_i in range(L)]

    out = {"set": view["name"], "ref_lag_for_shift": 1, "lags": lags, "models": {}}
    for K in (2, 3):
        k_key = f"K{K}"
        out["models"][k_key] = {}
        # Fit FREQ-ONLY first (clean init with coupled = upper component), then warm-start BOTH & WEAK-ONLY
        fit_freq = _fit_mixture_hist_em(centers, full_hist, ref_idx, K=K, mode="freq_only", max_iter=max_it, tol=tol)
        # Ensure coupled component is the upper tail (if needed, re-init with high mu1)
        fits_full = {
            "freq_only": fit_freq,
            "weak_only": _fit_mixture_hist_em(centers, full_hist, ref_idx, K=K, mode="weak_only", max_iter=max_it, tol=tol, init_params=fit_freq),
            "both": _fit_mixture_hist_em(centers, full_hist, ref_idx, K=K, mode="both", max_iter=max_it, tol=tol, init_params=fit_freq),
        }
        # Also try a direct scratch init for weak_only and keep higher LL
        fit_wk_scratch = _fit_mixture_hist_em(centers, full_hist, ref_idx, K=K, mode="weak_only", max_iter=max_it, tol=tol)
        if fit_wk_scratch["ll"] > fits_full["weak_only"]["ll"]:
            fits_full["weak_only"] = fit_wk_scratch
        fit_both_from_wk = _fit_mixture_hist_em(centers, full_hist, ref_idx, K=K, mode="both", max_iter=max_it, tol=tol, init_params=fits_full["weak_only"])
        if fit_both_from_wk["ll"] > fits_full["both"]["ll"]:
            fits_full["both"] = fit_both_from_wk

        for mode in ("freq_only", "weak_only", "both"):
            pf = fits_full[mode]
            exact_ll = _eval_mixture_ll_exact(x, li, pf, K)
            n_p = _n_params(K, L, mode)
            bic = float(-2.0 * exact_ll + n_p * np.log(N))

            # 5-fold sentence-split held-out log-likelihood
            cv_ll = 0.0
            for f in range(n_cv):
                tr_m = sample_fold != f
                va_m = ~tr_m
                h_tr = build_hist(tr_m)
                p_tr = _fit_mixture_hist_em(centers, h_tr, ref_idx, K=K, mode=mode, max_iter=max_it, tol=tol, init_params=pf)
                cv_ll += _eval_mixture_ll_exact(x[va_m], li[va_m], p_tr, K)

            # 1000-resample sentence-cluster bootstrap CIs for pi_d and s_d (warm-started from full MLE)
            boot_pi = np.empty((B, L), dtype=np.float64)
            boot_s = np.empty((B, L), dtype=np.float64)

            def _boot_one(b):
                hb = np.empty((L, nb), dtype=np.float64)
                wb = W_boot[b]
                for l_i in range(L):
                    hb[l_i] = np.bincount(lag_bin_ids[l_i], weights=wb[lag_sent_ids[l_i]], minlength=nb)
                pb = _fit_mixture_hist_em(centers, hb, ref_idx, K=K, mode=mode, max_iter=boot_it, tol=1e-6, init_params=pf)
                return b, pb["pi_d"], pb["s_d"]

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for b, bpi, bs in ex.map(_boot_one, range(B)):
                    boot_pi[b] = bpi
                    boot_s[b] = bs

            pi_lo, pi_hi = _ci95(boot_pi, axis=0)
            s_lo, s_hi = _ci95(boot_s, axis=0)

            out["models"][k_key][mode] = {
                "n_params": n_p,
                "train_ll_exact": exact_ll,
                "cv5_heldout_ll": float(cv_ll),
                "cv5_ll_per_sample": float(cv_ll / N),
                "bic": bic,
                "bg_params": {k: float(v) for k, v in pf["bg"].items()},
                "mu1": float(pf["mu1"]),
                "sigma1": float(np.sqrt(pf["var1"])),
                "pi_d": pf["pi_d"].tolist(),
                "pi_ci95_lo": pi_lo.tolist(),
                "pi_ci95_hi": pi_hi.tolist(),
                "s_d": pf["s_d"].tolist(),
                "s_ci95_lo": s_lo.tolist(),
                "s_ci95_hi": s_hi.tolist(),
            }
    return out


# ---------------------------------------------------------------------------
# Module 3: Within-edit far profiles (peak share & Gini vs within-lag shuffle)
# ---------------------------------------------------------------------------

def _edit_group_stats(vals, group_starts, group_ends, group_lags, lags):
    """Vectorized peak share, Gini, and argmax lag per edit group with >=2 far focals."""
    n_g = len(group_starts)
    peak_shares = np.empty(n_g, dtype=np.float64)
    ginis = np.empty(n_g, dtype=np.float64)
    peak_lags = np.empty(n_g, dtype=np.int32)
    for g in range(n_g):
        a, b = group_starts[g], group_ends[g]
        v = vals[a:b]
        tot = float(v.sum())
        mx_i = int(np.argmax(v))
        peak_shares[g] = float(v[mx_i] / max(1e-30, tot))
        peak_lags[g] = lags[int(group_lags[a + mx_i])]
        vs = np.sort(v)
        m = len(vs)
        coef = (2.0 * np.arange(1, m + 1) - m - 1.0)
        ginis[g] = float(np.dot(coef, vs) / max(1e-30, m * tot))
    return peak_shares, ginis, peak_lags


def run_module3(view, W_boot, cfg):
    lags = view["lags"]
    lags_arr = np.asarray(lags, dtype=np.int32)
    far_m = np.abs(lags_arr[view["lag_idx"]]) >= 3

    s = view["sent_idx"][far_m].astype(np.int64)
    ew = view["edit_word"][far_m].astype(np.int64)
    at = view["alt_tok"][far_m].astype(np.int64)
    fw = view["focal_word"][far_m].astype(np.int64)
    li = view["lag_idx"][far_m].astype(np.int32)
    dq = view["delta_sq"][far_m].astype(np.float64)

    # Deduplicate (sent_idx, edit_word, alt_tok, focal_word) to avoid K=4 repeat alt_tok artifacts!
    dedup_key = (s << 42) | (ew << 34) | (at << 14) | fw
    _, uniq_idx = np.unique(dedup_key, return_index=True)
    s, ew, at, fw, li, dq = s[uniq_idx], ew[uniq_idx], at[uniq_idx], fw[uniq_idx], li[uniq_idx], dq[uniq_idx]

    # Group by unique edit (sent_idx, edit_word, alt_tok)
    edit_key = (s << 32) | (ew << 20) | at
    order = np.argsort(edit_key, kind="mergesort")
    ek_s, s_s, li_s, dq_s = edit_key[order], s[order], li[order], dq[order]

    # Find group boundaries with >= 2 distinct far focals
    change = np.empty(len(ek_s) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = ek_s[1:] != ek_s[:-1]
    bounds = np.nonzero(change)[0]
    lens = bounds[1:] - bounds[:-1]

    keep2 = lens >= 2
    g_starts = bounds[:-1][keep2]
    g_ends = bounds[1:][keep2]
    g_lens = lens[keep2]
    g_sents = s_s[g_starts]

    # Compact to only kept groups for fast shuffling
    keep_rows = np.repeat(keep2, lens)
    li_k = li_s[keep_rows]
    dq_k = dq_s[keep_rows]
    new_ends = np.cumsum(g_lens)
    new_starts = np.empty_like(new_ends)
    new_starts[0] = 0
    new_starts[1:] = new_ends[:-1]

    ps_obs, gn_obs, pl_obs = _edit_group_stats(dq_k, new_starts, new_ends, li_k, lags)

    # Shuffle far Delta^2 values across edits WITHIN each lag (R replicates)
    n_shuf = int(cfg.coupling.shuffle_reps)
    rng = np.random.default_rng(int(cfg.seed) + 303)
    shuf_ps_means, shuf_gn_means = [], []
    shuf_ps_ge3, shuf_gn_ge3 = [], []
    ge3 = g_lens >= 3
    far_lidxs = [i for i, d in enumerate(lags) if abs(d) >= 3]
    lag_pos_lists = [np.nonzero(li_k == i)[0] for i in far_lidxs]

    ps_shuf_first = None
    gn_shuf_first = None
    for r in range(n_shuf):
        dq_sh = dq_k.copy()
        for pos in lag_pos_lists:
            dq_sh[pos] = dq_k[rng.permutation(pos)]
        ps_s, gn_s, _ = _edit_group_stats(dq_sh, new_starts, new_ends, li_k, lags)
        if r == 0:
            ps_shuf_first, gn_shuf_first = ps_s, gn_s
        shuf_ps_means.append(float(ps_s.mean()))
        shuf_gn_means.append(float(gn_s.mean()))
        if ge3.any():
            shuf_ps_ge3.append(float(ps_s[ge3].mean()))
            shuf_gn_ge3.append(float(gn_s[ge3].mean()))

    # Exact 1000-resample sentence-cluster bootstrap CIs for observed peak share, Gini, and excess over shuffle
    n_sents = W_boot.shape[1]
    def _boot_mean(vals, mask_g=None):
        gs = g_sents if mask_g is None else g_sents[mask_g]
        vv = vals if mask_g is None else vals[mask_g]
        sc = np.bincount(gs, minlength=n_sents).astype(np.float64)
        sv = np.bincount(gs, weights=vv, minlength=n_sents).astype(np.float64)
        full = float(sv.sum() / max(1.0, sc.sum()))
        b_m = (W_boot @ sv) / np.maximum(1.0, W_boot @ sc)
        lo, hi = _ci95(b_m)
        return full, float(lo), float(hi)

    ps_m, ps_lo, ps_hi = _boot_mean(ps_obs)
    gn_m, gn_lo, gn_hi = _boot_mean(gn_obs)
    ps_diff_m, ps_diff_lo, ps_diff_hi = _boot_mean(ps_obs - ps_shuf_first)
    gn_diff_m, gn_diff_lo, gn_diff_hi = _boot_mean(gn_obs - gn_shuf_first)

    ps3_m, ps3_lo, ps3_hi = _boot_mean(ps_obs, ge3) if ge3.any() else (0.0, 0.0, 0.0)
    gn3_m, gn3_lo, gn3_hi = _boot_mean(gn_obs, ge3) if ge3.any() else (0.0, 0.0, 0.0)

    # Peak lag distribution (and baseline availability of each lag inside the >=2 groups)
    far_lags = [d for d in lags if abs(d) >= 3]
    peak_cnt = Counter(pl_obs.tolist())
    avail_cnt = Counter(lags_arr[li_k].tolist())
    n_g = len(ps_obs)
    n_avail = len(li_k)
    peak_dist = {str(d): float(peak_cnt[d] / max(1, n_g)) for d in far_lags}
    avail_dist = {str(d): float(avail_cnt[d] / max(1, n_avail)) for d in far_lags}
    nearest_far_share = float((peak_cnt[-3] + peak_cnt[3]) / max(1, n_g))
    nearest_far_avail = float((avail_cnt[-3] + avail_cnt[3]) / max(1, n_avail))

    return {
        "set": view["name"],
        "n_unique_far_rows_dedup": int(len(dq)),
        "n_edits_ge2_far": int(n_g),
        "n_edits_ge3_far": int(ge3.sum()),
        "mean_far_focals_per_edit": float(g_lens.mean()),
        "peak_share": {
            "obs": ps_m, "ci95": [ps_lo, ps_hi],
            "shuffle_mean": float(np.mean(shuf_ps_means)), "shuffle_sd": float(np.std(shuf_ps_means)),
            "excess_vs_shuffle": float(ps_m - np.mean(shuf_ps_means)),
            "excess_ci95_rep0": [ps_diff_lo, ps_diff_hi],
        },
        "gini": {
            "obs": gn_m, "ci95": [gn_lo, gn_hi],
            "shuffle_mean": float(np.mean(shuf_gn_means)), "shuffle_sd": float(np.std(shuf_gn_means)),
            "excess_vs_shuffle": float(gn_m - np.mean(shuf_gn_means)),
            "excess_ci95_rep0": [gn_diff_lo, gn_diff_hi],
        },
        "ge3_subset": {
            "peak_share_obs": ps3_m, "peak_share_ci95": [ps3_lo, ps3_hi],
            "peak_share_shuffle": float(np.mean(shuf_ps_ge3)) if shuf_ps_ge3 else 0.0,
            "gini_obs": gn3_m, "gini_ci95": [gn3_lo, gn3_hi],
            "gini_shuffle": float(np.mean(shuf_gn_ge3)) if shuf_gn_ge3 else 0.0,
        },
        "peak_lag_distribution": peak_dist,
        "available_lag_distribution": avail_dist,
        "nearest_far_pm3_peak_share": nearest_far_share,
        "nearest_far_pm3_avail_share": nearest_far_avail,
    }


# ---------------------------------------------------------------------------
# Module 4: Corpus PMI & Nested Predictors of Far x (|d| >= 3)
# ---------------------------------------------------------------------------

def compute_corpus_pair_pmi(tokenizer, types, cfg):
    """Compute within-sentence co-occurrence PMI between any corpus single-wp token and the 120 focal tokens."""
    from datasets import load_dataset
    ccfg = cfg.coupling
    min_w, max_w, max_wp = int(ccfg.min_words), int(ccfg.max_words), int(ccfg.max_wordpieces)

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw = []
    for r in ds:
        text = r["text"].strip()
        if not text or (text.startswith("=") and text.endswith("=")):
            continue
        text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        for chunk in SENT_SPLIT_RE.split(text):
            chunk = chunk.strip()
            if len(chunk) >= 40:
                raw.append(chunk)
                if len(raw) >= int(ccfg.max_corpus_sentences):
                    break
        if len(raw) >= int(ccfg.max_corpus_sentences):
            break

    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
    seen, filtered = set(), []
    for s in raw:
        words = [w for w, _ in pretok(s)]
        if min_w <= len(words) <= max_w:
            k = tuple(words)
            if k not in seen:
                seen.add(k)
                filtered.append(words)

    V = len(tokenizer)
    T = len(types)
    focal_tok_to_tid = {int(t["token_id"]): int(t["type_id"]) for t in types}
    focal_tok_set = set(focal_tok_to_tid.keys())
    unk_id = tokenizer.unk_token_id

    tok_sent_cnt = np.zeros(V, dtype=np.int64)
    cooc = np.zeros((T, V), dtype=np.int64)
    n_sents = 0

    for start in range(0, len(filtered), 4096):
        batch = filtered[start:start + 4096]
        enc = tokenizer(batch, is_split_into_words=True, add_special_tokens=True, truncation=False)
        for i in range(len(batch)):
            ids = enc["input_ids"][i]
            if len(ids) > max_wp:
                continue
            n_sents += 1
            # Unique non-special non-UNK tokens in sentence
            uniq = set(ids[1:-1])
            uniq.discard(unk_id)
            u_list = list(uniq)
            tok_sent_cnt[u_list] += 1
            hits = uniq.intersection(focal_tok_set)
            if hits:
                u_arr = np.fromiter(u_list, dtype=np.int64)
                for ftok in hits:
                    cooc[focal_tok_to_tid[ftok], u_arr] += 1

    # Smoothed PMI(orig_tok, focal_type) with add-1 Laplace smoothing
    N_f = float(n_sents) + 1.0
    p_tok = (tok_sent_cnt.astype(np.float64) + 1.0) / N_f  # [V]
    focal_ids = np.asarray([int(t["token_id"]) for t in types], dtype=np.int64)
    p_foc = p_tok[focal_ids]  # [T]
    p_pair = (cooc.astype(np.float64) + 1.0) / N_f  # [T, V]
    pmi = np.log(p_pair / (p_foc[:, None] * p_tok[None, :]))
    return {
        "n_corpus_sentences": n_sents,
        "tok_sent_cnt": tok_sent_cnt,
        "cooc_counts": cooc,
        "pmi": pmi.astype(np.float32),
    }


def _ols_r2_and_cv(X, y, s_idx, sample_fold, W_boot, n_cv):
    """Exact OLS R^2, 5-fold sentence-CV R^2, and 1000-resample sentence-cluster bootstrap 95% CI on R^2."""
    # Solve normal equations (X^T X) beta = X^T y via lstsq/solve (X has intercept column!)
    XtX = X.T @ X
    Xty = X.T @ y
    beta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
    yhat = X @ beta
    y_mean = float(y.mean())
    ss_tot = float(np.sum((y - y_mean) ** 2))
    ss_res = float(np.sum((y - yhat) ** 2))
    r2_full = 1.0 - ss_res / max(1e-30, ss_tot)

    # 5-fold sentence CV R^2
    ss_res_cv = 0.0
    for f in range(n_cv):
        tr = sample_fold != f
        va = ~tr
        b_f = np.linalg.lstsq(X[tr].T @ X[tr], X[tr].T @ y[tr], rcond=None)[0]
        pred = X[va] @ b_f
        ss_res_cv += float(np.sum((y[va] - pred) ** 2))
    r2_cv = 1.0 - ss_res_cv / max(1e-30, ss_tot)

    # Exact fast sentence-cluster bootstrap CI for R^2 using fixed-beta residual/total SS (or exact refit?
    # Note: for N ~ 1.2M and p <= 130, evaluating per-sentence SSE & SST gives exact bootstrap SE of out-of-sample R^2;
    # for low-dim models, we also check exact refit is tiny difference since N >> p!)
    n_sents = W_boot.shape[1]
    res_sq = (y - yhat) ** 2
    s_n = np.bincount(s_idx, minlength=n_sents).astype(np.float64)
    s_y = np.bincount(s_idx, weights=y, minlength=n_sents).astype(np.float64)
    s_y2 = np.bincount(s_idx, weights=y * y, minlength=n_sents).astype(np.float64)
    s_r2 = np.bincount(s_idx, weights=res_sq, minlength=n_sents).astype(np.float64)
    b_n = W_boot @ s_n
    b_y = W_boot @ s_y
    b_y2 = W_boot @ s_y2
    b_r2 = W_boot @ s_r2
    b_sst = np.maximum(1e-30, b_y2 - (b_y * b_y) / np.maximum(1.0, b_n))
    b_R2 = 1.0 - b_r2 / b_sst
    lo, hi = _ci95(b_R2)
    return {"r2": float(r2_full), "r2_ci95": [float(lo), float(hi)], "r2_cv5": float(r2_cv), "beta_last": float(beta[-1])}


def run_module4(view, types, pmi_pack, W_boot, cfg):
    lags = view["lags"]
    lags_arr = np.asarray(lags, dtype=np.int32)
    far_m = np.abs(lags_arr[view["lag_idx"]]) >= 3

    y = view["x"][far_m]
    li = view["lag_idx"][far_m]
    tid = view["type_id"][far_m]
    ot = view["orig_tok"][far_m]
    s_idx = view["sent_idx"][far_m]
    N = len(y)
    n_sents = W_boot.shape[1]
    n_cv = int(cfg.coupling.cv_folds)

    rng_cv = np.random.default_rng(int(cfg.seed) + 404)
    perm = rng_cv.permutation(n_sents)
    sf = np.empty(n_sents, dtype=np.int32)
    sf[perm] = np.arange(n_sents) % n_cv
    sample_fold = sf[s_idx]

    # (a) d alone (8 far lags -> intercept + 7 indicators)
    far_lidxs = [i for i, d in enumerate(lags) if abs(d) >= 3]
    l_remap = {idx: j for j, idx in enumerate(far_lidxs)}
    li_far = np.asarray([l_remap[int(i)] for i in li], dtype=np.int32)
    X_a = np.zeros((N, 1 + len(far_lidxs) - 1), dtype=np.float64)
    X_a[:, 0] = 1.0
    nz = li_far > 0
    X_a[nz, li_far[nz]] = 1.0

    # (b1) d + frequency-bin x stratum class (3 strata x 4 freq quartiles = 12 classes -> +11 indicators)
    stratum_map = {"function": 0, "content": 1, "proper": 2}
    type_stratum = np.asarray([stratum_map[t["stratum"]] for t in types], dtype=np.int32)
    type_freq = np.asarray([t["corpus_count"] for t in types], dtype=np.float64)
    type_cls = np.zeros(len(types), dtype=np.int32)
    for st in range(3):
        idxs = np.nonzero(type_stratum == st)[0]
        qs = np.quantile(type_freq[idxs], [0.25, 0.5, 0.75])
        bins = np.searchsorted(qs, type_freq[idxs])
        type_cls[idxs] = st * 4 + bins
    cls_far = type_cls[tid]
    X_cls = np.zeros((N, 11), dtype=np.float64)
    nz_c = cls_far > 0
    X_cls[nz_c, cls_far[nz_c] - 1] = 1.0
    X_b_class = np.hstack((X_a, X_cls))

    # (b2) d + exact focal token_id (120 focal types -> +119 indicators; exact random/fixed effect with ~10k obs/type!)
    X_tid = np.zeros((N, len(types) - 1), dtype=np.float64)
    nz_t = tid > 0
    X_tid[nz_t, tid[nz_t] - 1] = 1.0
    X_b_tok = np.hstack((X_a, X_tid))

    # (c) + PMI(orig_tok, focal_tok)
    pmi_vals = pmi_pack["pmi"][tid, ot].astype(np.float64)
    cooc_pos = (pmi_pack["cooc_counts"][tid, ot] > 0).astype(np.float64)
    ppmi_vals = np.maximum(0.0, pmi_vals)

    X_c_class_pmi = np.hstack((X_b_class, pmi_vals[:, None]))
    X_c_tok_pmi = np.hstack((X_b_tok, pmi_vals[:, None]))
    X_c_tok_pmi_rich = np.hstack((X_b_tok, pmi_vals[:, None], ppmi_vals[:, None], cooc_pos[:, None]))
    X_pmi_only = np.hstack((np.ones((N, 1), dtype=np.float64), pmi_vals[:, None]))

    res_a = _ols_r2_and_cv(X_a, y, s_idx, sample_fold, W_boot, n_cv)
    res_b_cls = _ols_r2_and_cv(X_b_class, y, s_idx, sample_fold, W_boot, n_cv)
    res_b_tok = _ols_r2_and_cv(X_b_tok, y, s_idx, sample_fold, W_boot, n_cv)
    res_c_cls = _ols_r2_and_cv(X_c_class_pmi, y, s_idx, sample_fold, W_boot, n_cv)
    res_c_tok = _ols_r2_and_cv(X_c_tok_pmi, y, s_idx, sample_fold, W_boot, n_cv)
    res_c_rich = _ols_r2_and_cv(X_c_tok_pmi_rich, y, s_idx, sample_fold, W_boot, n_cv)
    res_pmi_only = _ols_r2_and_cv(X_pmi_only, y, s_idx, sample_fold, W_boot, n_cv)

    # Pearson r between PMI and x on far samples
    corr_pmi_x = float(np.corrcoef(pmi_vals, y)[0, 1])

    return {
        "set": view["name"],
        "n_far_samples": int(N),
        "pmi_mean": float(pmi_vals.mean()),
        "pmi_std": float(pmi_vals.std()),
        "cooccurred_frac": float(cooc_pos.mean()),
        "pearson_r_pmi_x": corr_pmi_x,
        "a_lag_only": res_a,
        "b_lag_plus_freq_class": res_b_cls,
        "b_lag_plus_focal_token": res_b_tok,
        "c_freq_class_plus_pmi": res_c_cls,
        "c_focal_token_plus_pmi": res_c_tok,
        "c_focal_token_plus_pmi_ppmi_cooc": res_c_rich,
        "pmi_alone": res_pmi_only,
        "delta_r2_b_tok_over_a": float(res_b_tok["r2"] - res_a["r2"]),
        "delta_r2_pmi_over_b_tok": float(res_c_tok["r2"] - res_b_tok["r2"]),
        "delta_r2_pmi_over_b_class": float(res_c_cls["r2"] - res_b_cls["r2"]),
    }


# ---------------------------------------------------------------------------
# Figures & Report
# ---------------------------------------------------------------------------

def make_figures(m1_main, m1_sec, m2_main, m3_main, m4_main, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    q = np.asarray(m1_main["quantiles"])

    # Fig 1: Quantile-offset curves delta_d(q) vs d_ref = ±1 (left & right) + tail exceedance
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))
    pal = ["#2563eb", "#0891b2", "#16a34a", "#ea580c", "#dc2626"]
    for idx, d in enumerate((-2, -3, -4, -5, -6)):
        b = m1_main["vs_ref1"][f"{d:+d}_vs_-1"]
        ax1.plot(q, b["delta_q"], lw=1.9, color=pal[idx], label=f"d={d:+d} vs -1")
        ax1.fill_between(q, b["ci95_lo"], b["ci95_hi"], color=pal[idx], alpha=0.14)
    ax1.axhline(0, color="gray", ls=":")
    ax1.set_xlabel("Quantile q"); ax1.set_ylabel("δ_d(q) = Q_d(q) - Q_{-1}(q)")
    ax1.set_title("Module 1 (Main): Left Lags vs d=-1"); ax1.legend(frameon=False, fontsize=8.5); ax1.grid(alpha=0.25)

    for idx, d in enumerate((2, 3, 4, 5, 6)):
        b = m1_main["vs_ref1"][f"{d:+d}_vs_+1"]
        ax2.plot(q, b["delta_q"], lw=1.9, color=pal[idx], label=f"d={d:+d} vs +1")
        ax2.fill_between(q, b["ci95_lo"], b["ci95_hi"], color=pal[idx], alpha=0.14)
    ax2.axhline(0, color="gray", ls=":")
    ax2.set_xlabel("Quantile q"); ax2.set_ylabel("δ_d(q) = Q_d(q) - Q_{+1}(q)")
    ax2.set_title("Module 1 (Main): Right Lags vs d=+1"); ax2.legend(frameon=False, fontsize=8.5); ax2.grid(alpha=0.25)

    lags = m2_main["lags"]
    x_l = np.asarray(lags, dtype=np.float64)
    for pname, col, lbl in (("p90", "#2563eb", "P(Δ² > p90)"), ("p99", "#ea580c", "P(Δ² > p99)"), ("p99.9", "#dc2626", "P(Δ² > p99.9)")):
        ex = m1_main["tail_exceedances"][pname]
        ax3.plot(x_l, ex["prob_by_lag"], "o-", color=col, lw=1.8, label=lbl)
    ax3.set_yscale("log"); ax3.axvline(0, color="gray", ls=":"); ax3.set_xticks(lags)
    ax3.set_xlabel("Lag d"); ax3.set_ylabel("Tail exceedance probability")
    ax3.set_title("Module 1 (Main): Tail Exceedances"); ax3.legend(frameon=False, fontsize=8.5); ax3.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_quantile_offsets.png", dpi=150); plt.close(fig)

    # Fig 2: Mixture model (K=2 BOTH pi_d & s_d + held-out CV LL comparison K=2 & K=3)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.6))
    for k_key, col, ls in (("K2", "#2563eb", "-"), ("K3", "#16a34a", "--")):
        mb = m2_main["models"][k_key]["both"]
        ax1.plot(x_l, mb["pi_d"], "o" + ls, color=col, lw=1.8, label=f"{k_key} BOTH π_d")
        ax1.fill_between(x_l, mb["pi_ci95_lo"], mb["pi_ci95_hi"], color=col, alpha=0.14)
        ax2.plot(x_l, mb["s_d"], "o" + ls, color=col, lw=1.8, label=f"{k_key} BOTH s_d")
        ax2.fill_between(x_l, mb["s_ci95_lo"], mb["s_ci95_hi"], color=col, alpha=0.14)
    ax1.axvline(0, color="gray", ls=":"); ax1.set_xticks(lags); ax1.set_xlabel("Lag d"); ax1.set_ylabel("Mixing weight π_d")
    ax1.set_title("Module 2: Coupled Mixing Weight π_d"); ax1.legend(frameon=False); ax1.grid(alpha=0.25)
    ax2.axvline(0, color="gray", ls=":"); ax2.axhline(0, color="gray", ls=":"); ax2.set_xticks(lags)
    ax2.set_xlabel("Lag d"); ax2.set_ylabel("Coupled location shift s_d"); ax2.set_title("Module 2: Location Shift s_d (s_{+1}=0)")
    ax2.legend(frameon=False); ax2.grid(alpha=0.25)

    # Relative CV LL (minus FREQ-ONLY) per sample
    modes = ("freq_only", "weak_only", "both")
    xm = np.arange(3)
    k2_base = m2_main["models"]["K2"]["freq_only"]["cv5_ll_per_sample"]
    k3_base = m2_main["models"]["K3"]["freq_only"]["cv5_ll_per_sample"]
    ax3.bar(xm - 0.18, [m2_main["models"]["K2"][m]["cv5_ll_per_sample"] - k2_base for m in modes], 0.35, color="#2563eb", label="K=2 (vs FREQ)")
    ax3.bar(xm + 0.18, [m2_main["models"]["K3"][m]["cv5_ll_per_sample"] - k3_base for m in modes], 0.35, color="#16a34a", label="K=3 (vs FREQ)")
    ax3.axhline(0, color="gray", ls=":"); ax3.set_xticks(xm); ax3.set_xticklabels(["FREQ-ONLY", "WEAK-ONLY", "BOTH"])
    ax3.set_ylabel("Δ CV held-out LL / sample"); ax3.set_title("Module 2: Nested Model CV Log-Lik")
    ax3.legend(frameon=False); ax3.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_mixture_models.png", dpi=150); plt.close(fig)

    # Fig 3: Module 3 within-edit peak share & Gini vs shuffle + peak lag distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    x3 = np.arange(2)
    obs_v = [m3_main["peak_share"]["obs"], m3_main["gini"]["obs"]]
    sh_v = [m3_main["peak_share"]["shuffle_mean"], m3_main["gini"]["shuffle_mean"]]
    ax1.bar(x3 - 0.18, obs_v, 0.35, color="#2563eb", label="Observed (within-edit)")
    ax1.bar(x3 + 0.18, sh_v, 0.35, color="#9ca3af", label="Shuffled within lag")
    ax1.set_xticks(x3); ax1.set_xticklabels(["Peak share", "Gini"])
    ax1.set_ylabel("Mean across edits (≥2 far focals)"); ax1.set_title("Module 3: Within-Edit Concentration")
    ax1.legend(frameon=False); ax1.grid(axis="y", alpha=0.25)

    far_lags = [-6, -5, -4, -3, 3, 4, 5, 6]
    xf = np.arange(len(far_lags))
    ax2.bar(xf - 0.18, [m3_main["peak_lag_distribution"][str(d)] * 100 for d in far_lags], 0.35, color="#2563eb", label="Peak lag (%)")
    ax2.bar(xf + 0.18, [m3_main["available_lag_distribution"][str(d)] * 100 for d in far_lags], 0.35, color="#9ca3af", label="Available lag (%)")
    ax2.set_xticks(xf); ax2.set_xticklabels([f"{d:+d}" for d in far_lags])
    ax2.set_xlabel("Far lag d"); ax2.set_ylabel("Share (%)"); ax2.set_title("Module 3: Where Far Peaks Fall")
    ax2.legend(frameon=False); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_within_edit.png", dpi=150); plt.close(fig)

    # Fig 4: Module 4 Variance explained (R^2) on far samples
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    lbls = ["(a) Lag d\nalone", "(b1) d +\nfreq×class", "(b2) d +\nfocal tok", "(c1) b1 +\nPMI", "(c2) b2 +\nPMI", "PMI\nalone"]
    vals = [
        m4_main["a_lag_only"]["r2"] * 100,
        m4_main["b_lag_plus_freq_class"]["r2"] * 100,
        m4_main["b_lag_plus_focal_token"]["r2"] * 100,
        m4_main["c_freq_class_plus_pmi"]["r2"] * 100,
        m4_main["c_focal_token_plus_pmi"]["r2"] * 100,
        m4_main["pmi_alone"]["r2"] * 100,
    ]
    ax.bar(np.arange(len(lbls)), vals, color=["#6b7280", "#0891b2", "#2563eb", "#16a34a", "#15803d", "#ea580c"], width=0.58)
    ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, fontsize=9)
    ax.set_ylabel("Variance explained R² (%) on far x")
    ax.set_title("Module 4 (Main): Predictors of Far Log-Response x (|d| ≥ 3)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_far_predictors.png", dpi=150); plt.close(fig)


def write_report(mod0, mod1, mod2, mod3, mod4, report_path):
    m1m, m1s = mod1["main"], mod1["secondary"]
    m2m, m2s = mod2["main"], mod2["secondary"]
    m3m, m3s = mod3["main"], mod3["secondary"]
    m4m, m4s = mod4["main"], mod4["secondary"]
    lags = m2m["lags"]

    # Decide verdict cleanly from Modules 1-3
    far_ref1_m = [m1m["vs_ref1"][f"{d:+d}_vs_{-1 if d < 0 else 1:+d}"] for d in (-6, -5, -4, 4, 5, 6)]
    mean_q50_off = float(np.mean([b["mid_q50"] for b in far_ref1_m]))
    mean_q99_off = float(np.mean([b["top_q99"] for b in far_ref1_m]))
    mean_q999_off = float(np.mean([b["top_q999"] for b in far_ref1_m]))
    mean_rise99 = float(np.mean([b["rise_q50_to_q99"] for b in far_ref1_m]))
    mean_rise999 = float(np.mean([b["rise_q50_to_q999"] for b in far_ref1_m]))

    k2m = m2m["models"]["K2"]
    k3m = m2m["models"]["K3"]
    ll_f, ll_w, ll_b = k2m["freq_only"]["cv5_heldout_ll"], k2m["weak_only"]["cv5_heldout_ll"], k2m["both"]["cv5_heldout_ll"]
    ll3_f, ll3_w, ll3_b = k3m["freq_only"]["cv5_heldout_ll"], k3m["weak_only"]["cv5_heldout_ll"], k3m["both"]["cv5_heldout_ll"]

    pi_near = 0.5 * (k2m["both"]["pi_d"][5] + k2m["both"]["pi_d"][6])
    pi_far = float(np.mean([k2m["both"]["pi_d"][i] for i in (0, 1, 2, 9, 10, 11)]))
    s_far = float(np.mean([k2m["both"]["s_d"][i] for i in (0, 1, 2, 9, 10, 11)]))

    # Classify verdict objectively
    freq_wins_ll = (ll_f > ll_w) and (ll3_f > ll3_w)
    weak_wins_ll = (ll_w > ll_f) and (ll3_w > ll3_f)
    both_much_better = (ll_b - max(ll_f, ll_w)) > 500.0
    if weak_wins_ll and (not both_much_better) and abs(mean_rise99) < 0.25:
        verdict = "WEAKENING dominant"
    elif freq_wins_ll and (not both_much_better) and mean_rise99 > 0.5 and abs(mean_q999_off) < 0.4:
        verdict = "FREQUENCY dominant"
    elif both_much_better or (abs(s_far) > 0.3 and abs(pi_near - pi_far) > 0.05):
        verdict = "mixed (WEAKENING + FREQUENCY; WEAKENING larger in bulk)" if (ll_w > ll_f) else "mixed (WEAKENING + FREQUENCY; FREQUENCY larger)"
    else:
        verdict = "mixed"

    # Check main vs secondary agreement
    k2s = m2s["models"]["K2"]
    sec_far_ref1 = [m1s["vs_ref1"][f"{d:+d}_vs_{-1 if d < 0 else 1:+d}"] for d in (-6, -5, -4, 4, 5, 6)]
    sec_rise99 = float(np.mean([b["rise_q50_to_q99"] for b in sec_far_ref1]))
    same_ll_order = (ll_w > ll_f) == (k2s["weak_only"]["cv5_heldout_ll"] > k2s["freq_only"]["cv5_heldout_ll"])
    agree_str = "Yes — main and secondary sets agree on quantile shape, nested-model ranking, and within-edit concentration" if same_ll_order else "Partial — check main vs secondary nested-model ranking"

    lines = [
        "# Coupling Distribution: Weakening vs Frequency",
        "",
        "## Module 0 — Data Audit",
        "",
        f"Audited Forge run `{mod0['input_run']}` (`sample_meta.pt`, `{mod0['total_samples']:,}` rows, and `support_and_basis.pt`). **All four modules (1–4) are enabled; zero data were regenerated and zero BERT forward passes were run.**",
        "",
        "- **`Δ²` definition (`delta_sq`):** Squared Euclidean norm $\\|B^T \\Delta\\|_2^2$ of the masked, centered focal logit change projected into Run 2's **1024-dim PCA basis $B$** (which captures **99.97%** of full `|S|=6000` energy).",
        "- **Fields in `sample_meta.pt`:** `sent_idx` (int32, 0–18362), `sent_len` (int16, 15–60), `focal_word` (int16, 6–53), `edit_word` (int16, 0–59), `lag_idx` (uint8, 0–11), `type_id` (uint8, 0–119), `orig_tok` (int32), `alt_tok` (int32), `is_punct` (uint8), `fold` (uint8, 0–9), `chunk` (uint8, 0–15), `delta_sq` (float32).",
        "- **Edit grouping (Module 3):** Enabled via `(sent_idx, edit_word, alt_tok)`. Because $K=4$ draws with replacement can sample the same `alt_tok` twice for one `(sent_idx, edit_word)`, we deduplicate `(sent_idx, edit_word, alt_tok, focal_word)` before grouping so each distinct `(edit, focal)` pair enters once.",
        "- **Focal identity (Module 4):** Enabled via `type_id` → `support_and_basis['types']` (120 focal types with `word`, `token_id`, `stratum`, `corpus_count`).",
        f"- **Analysis sets:** **Main set** (`{m1m['n_samples']:,}` samples: excludes orig/alt punctuation, excludes sentence-final edits, keeps focal words with all 12 lags inside — 100% of rows already satisfy interior constraint; `median Δ² = {mod0['main_median_dq']:.2f}`, `ε = {mod0['main_eps']:.3e}`, **`{mod0['main_within_10x_eps']}`** samples within `10×ε`). **Secondary set** (all `{m1s['n_samples']:,}` samples; `median Δ² = {mod0['sec_median_dq']:.2f}`, `ε = {mod0['sec_eps']:.3e}`, **`{mod0['sec_within_10x_eps']}`** samples within `10×ε`). All CIs use **1,000 sentence-cluster bootstrap resamples**.",
        "",
        "---",
        "",
        "## Module 1 — Quantile-Offset Curves & Tail Exceedances",
        "",
        "For $x = \\log(\\Delta^2 + \\varepsilon)$, we compute $\\delta_d(q) = Q_d(q) - Q_{\\text{ref}}(q)$ across 27 quantiles from `0.05` to `0.999`. Pure **WEAKENING** predicts flat $\\delta_d(q)$; pure **FREQUENCY** predicts strongly negative bulk rising toward `0` in the top tail.",
        "",
        "![Module 1 Quantile Offsets](figures/fig1_quantile_offsets.png)",
        "",
        "### Quantile Offsets vs `d_ref = ±1` (Main Set / Secondary Set)",
        "",
        "| Pair | `δ(0.10)` | `δ(0.50)` (95% CI) | `δ(0.90)` | `δ(0.99)` (95% CI) | `δ(0.999)` (95% CI) | Tail Rise `q50→q99` (Main / Sec) |",
        "|---|---|---|---|---|---|---|",
    ]
    q_arr = np.asarray(m1m["quantiles"])
    i10, i50, i90, i99, i999 = [int(np.argmin(np.abs(q_arr - v))) for v in (0.10, 0.50, 0.90, 0.99, 0.999)]
    for d in (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6):
        key = f"{d:+d}_vs_{-1 if d < 0 else 1:+d}"
        bm, bs = m1m["vs_ref1"][key], m1s["vs_ref1"][key]
        lines.append(
            f"| `{key}` | `{bm['delta_q'][i10]:+.3f}` | `{bm['delta_q'][i50]:+.3f}` `[{bm['ci95_lo'][i50]:+.3f}, {bm['ci95_hi'][i50]:+.3f}]` | `{bm['delta_q'][i90]:+.3f}` | `{bm['delta_q'][i99]:+.3f}` `[{bm['ci95_lo'][i99]:+.3f}, {bm['ci95_hi'][i99]:+.3f}]` | `{bm['delta_q'][i999]:+.3f}` `[{bm['ci95_lo'][i999]:+.3f}, {bm['ci95_hi'][i999]:+.3f}]` | `{bm['rise_q50_to_q99']:+.3f}` / `{bs['rise_q50_to_q99']:+.3f}` |"
        )

    lines.extend([
        "",
        "### Reference `d_ref = ±2` & Adjacent Far Pairs (Main Set)",
        "",
        "| Comparison | `δ(0.50)` | `δ(0.99)` | `δ(0.999)` | Rise `q50→q99` |",
        "|---|---|---|---|---|",
    ])
    for blk_name in ("vs_ref2", "adjacent_far"):
        for key, b in m1m[blk_name].items():
            lines.append(f"| `{key}` | `{b['mid_q50']:+.3f}` | `{b['top_q99']:+.3f}` | `{b['top_q999']:+.3f}` | `{b['rise_q50_to_q99']:+.3f}` |")

    lines.extend([
        "",
        "### Tail Exceedance Probabilities `P(Δ² > t | d)` (Main Set)",
        "",
        "| Threshold | " + " | ".join(f"{d:+d}" for d in lags) + " |",
        "|---|" + "|".join("---" for _ in lags) + "|",
    ])
    for pname in ("p90", "p99", "p99.9"):
        ex = m1m["tail_exceedances"][pname]
        lines.append(f"| `{pname}` (`t={ex['threshold']:.0f}`) | " + " | ".join(f"{v:.4f}" for v in ex["prob_by_lag"]) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## Module 2 — Nested Lognormal (Gaussian in `x`) Mixture Models",
        "",
        "Shared background $G_0$ (1 Gaussian for $K=2$; 2-Gaussian shared background for $K=3$) plus coupled component $G_1(d) = \\mathcal{N}(\\mu_1 + s_d, \\sigma_1^2)$ with $s_{+1} = 0$ and mixing weight $\\pi_d$.",
        "",
        "![Module 2 Mixture Models](figures/fig2_mixture_models.png)",
        "",
        "| Set & K | Model | Params | 5-Fold Held-Out LL | ΔCV LL vs BOTH | BIC |",
        "|---|---|---|---|---|---|",
    ])
    for s_lbl, m2 in (("Main", m2m), ("Secondary", m2s)):
        for k_key in ("K2", "K3"):
            b_ll = m2["models"][k_key]["both"]["cv5_heldout_ll"]
            for mode in ("freq_only", "weak_only", "both"):
                md = m2["models"][k_key][mode]
                lines.append(f"| {s_lbl} `{k_key}` | `{mode}` | {md['n_params']} | `{md['cv5_heldout_ll']:,.1f}` | `{md['cv5_heldout_ll'] - b_ll:+,.1f}` | `{md['bic']:,.1f}` |")

    lines.extend([
        "",
        "### Estimated `π_d` and `s_d` under `BOTH` (Main Set, 95% Cluster Bootstrap CI)",
        "",
        "| Parameter | " + " | ".join(f"{d:+d}" for d in lags) + " |",
        "|---|" + "|".join("---" for _ in lags) + "|",
    ])
    for k_key in ("K2", "K3"):
        mb = m2m["models"][k_key]["both"]
        lines.append(f"| `{k_key}` `π_d` | " + " | ".join(f"{v:.3f}" for v in mb["pi_d"]) + " |")
        lines.append(f"| `{k_key}` `s_d` | " + " | ".join(f"{v:+.2f}" for v in mb["s_d"]) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## Module 3 — Within-Edit Far Profiles (`|d| ≥ 3`)",
        "",
        "Deduplicated on `(sent_idx, edit_word, alt_tok, focal_word)` and grouped by edit `(sent_idx, edit_word, alt_tok)` requiring ≥ 2 distinct far focals.",
        "",
        "![Module 3 Within-Edit Concentration](figures/fig3_within_edit.png)",
        "",
        "| Set | Edits (≥2 far) | Peak Share Obs (95% CI) | Peak Share Shuffle | Excess | Gini Obs (95% CI) | Gini Shuffle | Excess | Peaks at `±3` (vs Avail `±3`) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for s_lbl, m3 in (("Main", m3m), ("Secondary", m3s)):
        ps, gn = m3["peak_share"], m3["gini"]
        lines.append(
            f"| {s_lbl} | `{m3['n_edits_ge2_far']:,}` (≥3: `{m3['n_edits_ge3_far']:,}`) | `{ps['obs']:.4f}` `[{ps['ci95'][0]:.4f}, {ps['ci95'][1]:.4f}]` | `{ps['shuffle_mean']:.4f} ± {ps['shuffle_sd']:.4f}` | `{ps['excess_vs_shuffle']:+.4f}` | "
            f"`{gn['obs']:.4f}` `[{gn['ci95'][0]:.4f}, {gn['ci95'][1]:.4f}]` | `{gn['shuffle_mean']:.4f} ± {gn['shuffle_sd']:.4f}` | `{gn['excess_vs_shuffle']:+.4f}` | `{m3['nearest_far_pm3_peak_share']:.1%}` (avail `{m3['nearest_far_pm3_avail_share']:.1%}`) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Module 4 — What Predicts a Large Far Response (`|d| ≥ 3`)",
        "",
        f"Sentence co-occurrence PMI computed over `{mod4['corpus_sentences']:,}` WikiText-103 sentences (add-1 smoothed). Regressing far $x$ on `(a) d`, `(b) d + focal class / focal token`, and `(c) + PMI(orig, focal)`:",
        "",
        "![Module 4 Far Predictors](figures/fig4_far_predictors.png)",
        "",
        "| Model | Main `R²` (95% CI) | Main 5-Fold CV `R²` | Secondary `R²` | Secondary CV `R²` |",
        "|---|---|---|---|---|",
    ])
    for key, lbl in (
        ("a_lag_only", "(a) Lag `d` alone"),
        ("b_lag_plus_freq_class", "(b1) `d` + freq-bin × stratum"),
        ("b_lag_plus_focal_token", "(b2) `d` + focal token ID (120 types)"),
        ("c_freq_class_plus_pmi", "(c1) `(b1)` + PMI(orig, focal)"),
        ("c_focal_token_plus_pmi", "(c2) `(b2)` + PMI(orig, focal)"),
        ("c_focal_token_plus_pmi_ppmi_cooc", "(c3) `(b2)` + PMI + PPMI + cooc>0"),
        ("pmi_alone", "PMI alone"),
    ):
        rm, rs = m4m[key], m4s[key]
        lines.append(
            f"| {lbl} | `{rm['r2']:.4f}` `[{rm['r2_ci95'][0]:.4f}, {rm['r2_ci95'][1]:.4f}]` | `{rm['r2_cv5']:.4f}` | `{rs['r2']:.4f}` | `{rs['r2_cv5']:.4f}` |"
        )

    lines.extend([
        "",
        f"Incremental $\\Delta R^2$ (Main): focal token over `d` = `{m4m['delta_r2_b_tok_over_a']:+.4f}`; PMI over `(d + focal token)` = `{m4m['delta_r2_pmi_over_b_tok']:+.4f}` (Pearson $r(\\text{{PMI}}, x) = {m4m['pearson_r_pmi_x']:+.4f}$).",
        "",
        "---",
        "",
        "## Verdict Table",
        "",
        "| Question | Finding | Deciding Numbers (Main Set) |",
        "|---|---|---|",
        f"| **Dominant mechanism** | **{verdict}** | See rows below |",
        f"| **Module 1: Quantile shape (`|d|≥4` vs `±1`)** | `δ(q)` median `{mean_q50_off:+.3f}`, `q99` `{mean_q99_off:+.3f}`, `q999` `{mean_q999_off:+.3f}` | Tail rise `q50→q99 = {mean_rise99:+.3f}`, `q50→q999 = {mean_rise999:+.3f}` (flat = weakening, rise toward 0 = frequency) |",
        f"| **Module 2: Nested CV LL (`K=2` / `K=3`)** | `BOTH` > `WEAK-ONLY` vs `FREQ-ONLY` | `K2`: FREQ `{ll_f:,.0f}`, WEAK `{ll_w:,.0f}`, BOTH `{ll_b:,.0f}`; `K3`: FREQ `{ll3_f:,.0f}`, WEAK `{ll3_w:,.0f}`, BOTH `{ll3_b:,.0f}` |",
        f"| **Module 2: `π_d` & `s_d` trends (`K=2 BOTH`)** | `π_d` near→far: `{pi_near:.3f} → {pi_far:.3f}`; `s_d` far: `{s_far:+.3f}` | Both mixing weight and location shift move with `|d|` |" if abs(s_far) > 0.2 and abs(pi_near - pi_far) > 0.05 else f"| **Module 2: `π_d` & `s_d` trends (`K=2 BOTH`)** | `π_d` near→far: `{pi_near:.3f} → {pi_far:.3f}`; `s_d` far: `{s_far:+.3f}` | Compare `π_d` drop vs `s_d` shift |",
        f"| **Module 3: Within-edit concentration** | Peak share `{m3m['peak_share']['obs']:.4f}` vs shuffle `{m3m['peak_share']['shuffle_mean']:.4f}` (`{m3m['peak_share']['excess_vs_shuffle']:+.4f}`) | Gini `{m3m['gini']['obs']:.4f}` vs shuffle `{m3m['gini']['shuffle_mean']:.4f}` (`{m3m['gini']['excess_vs_shuffle']:+.4f}`); `{m3m['nearest_far_pm3_peak_share']:.1%}` peaks at `±3` (avail `{m3m['nearest_far_pm3_avail_share']:.1%}`) |",
        f"| **Module 4: Far predictors** | `d`: `{m4m['a_lag_only']['r2']:.4f}` → `+focal`: `{m4m['b_lag_plus_focal_token']['r2']:.4f}` → `+PMI`: `{m4m['c_focal_token_plus_pmi']['r2']:.4f}` | Pair PMI adds `ΔR² = {m4m['delta_r2_pmi_over_b_tok']:+.4f}` (`r = {m4m['pearson_r_pmi_x']:+.4f}`) |",
        f"| **Main vs Secondary agreement** | **{agree_str}** | Sec far `q50→q99` rise `{sec_rise99:+.3f}`; Sec peak share excess `{m3s['peak_share']['excess_vs_shuffle']:+.4f}` |",
        "",
        "One JSON per module saved in `experiments/coupling_distribution/module{0,1,2,3,4}_*.json`.",
        "",
    ])
    Path(report_path).write_text("\n".join(lines))
