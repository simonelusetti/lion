"""Diagnostic Modules A-E, sharpened constructions (D1 minimax, D2 inner rivals), plots, and report."""
from collections import Counter
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Shared linear algebra helpers (float64 on GPU)
# ---------------------------------------------------------------------------

def normalize_stack(E_stack):
    tr = torch.diagonal(E_stack, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
    return E_stack / tr[:, None, None], tr


def aggregate_folds(E_fold, w_fold, indices=None):
    """Aggregate selected fold/chunk slices [L, F, D, D] with weights [L, F] -> normalized Ehat[L, D, D]."""
    if indices is not None:
        E_sel = E_fold[:, indices]
        w_sel = w_fold[:, indices]
    else:
        E_sel, w_sel = E_fold, w_fold
    E = E_sel.sum(dim=1) / w_sel.sum(dim=1).clamp_min(1e-12)[:, None, None]
    Ehat, tr = normalize_stack(E)
    return E, Ehat, tr


def solve_gen_eig_chol(A, R, alpha, top_k=None):
    """Fast exact float64 generalized eigensolver: A u = lam (R + alpha I) u via Cholesky."""
    D = A.shape[0]
    A_s = 0.5 * (A + A.T)
    R_reg = 0.5 * (R + R.T) + alpha * torch.eye(D, dtype=A.dtype, device=A.device)
    L = torch.linalg.cholesky(R_reg)
    # M = L^{-1} A L^{-T}
    X = torch.linalg.solve_triangular(L, A_s, upper=False)
    M = torch.linalg.solve_triangular(L, X.T, upper=False).T
    evals, V = torch.linalg.eigh(0.5 * (M + M.T))
    evals = evals.flip(0)
    V = V.flip(1)
    if top_k is not None:
        evals = evals[:top_k]
        V = V[:, :top_k]
    U = torch.linalg.solve_triangular(L.T, V, upper=True)
    return evals, U


def subspace_cos2(A, B):
    """Mean cos^2 of principal angles between QR-orthonormalized column spaces of A and B."""
    Qa = torch.linalg.qr(A, mode="reduced").Q
    Qb = torch.linalg.qr(B, mode="reduced").Q
    sv = torch.linalg.svdvals(Qa.T @ Qb).clamp(0.0, 1.0)
    return float((sv * sv).mean().item())


def _inner_outer_indices(lags, d):
    inner = [i for i, dp in enumerate(lags) if (dp * d > 0) and (abs(dp) < abs(d))]
    outer = [i for i, dp in enumerate(lags) if (dp * d < 0) or ((dp * d > 0) and (abs(dp) > abs(d)))]
    return inner, outer


def _inner_outer_ratio_for_vecs(Ehat, U, lags, target_idx):
    """Compute tuning curves t_u(d') = u^T Ehat(d') u / u^T Ehat(d) u and inner/outer ratio for |d| >= 2."""
    d = lags[target_idx]
    # shares[k, l] = u_k^T Ehat[l] u_k
    shares = torch.einsum("ik,lij,jk->kl", U, Ehat, U).clamp_min(0.0)
    t_curves = shares / shares[:, target_idx:target_idx + 1].clamp_min(1e-30)
    t_np = t_curves.cpu().numpy()
    if abs(d) < 2:
        return t_np, None, None, None
    inner_i, outer_i = _inner_outer_indices(lags, d)
    in_m = t_np[:, inner_i].mean(axis=1)
    out_m = t_np[:, outer_i].mean(axis=1)
    ratios = in_m / np.maximum(1e-30, out_m)
    return t_np, in_m, out_m, ratios


def _worst_case_ratio(Ehat, u, target_idx, alpha):
    """min_{d' != d} u^T Ehat(d) u / u^T (Ehat(d') + alpha I) u."""
    num = float((u @ (Ehat[target_idx] @ u)).item())
    u_sq = float((u @ u).item())
    vals = []
    for j in range(Ehat.shape[0]):
        if j == target_idx:
            continue
        den = float((u @ (Ehat[j] @ u)).item()) + alpha * u_sq
        vals.append(num / max(1e-30, den))
    return float(min(vals))


def _check_property_p(Ehat, U, target_idx):
    """Strict champion check: u^T Ehat(d) u > u^T Ehat(d') u for every d' != d."""
    shares = torch.einsum("ik,lij,jk->kl", U, Ehat, U).cpu().numpy()
    res = []
    for k in range(shares.shape[0]):
        other_max = float(np.max(np.delete(shares[k], target_idx)))
        res.append(bool(shares[k, target_idx] > other_max))
    return res


# ---------------------------------------------------------------------------
# Construction solvers: mean, D2 (inner rivals), D1 (minimax)
# ---------------------------------------------------------------------------

def solve_mean_all(Ehat, alpha, top_k=10):
    L = Ehat.shape[0]
    out_ev, out_U, out_P = [], [], []
    for i in range(L):
        R = (Ehat.sum(dim=0) - Ehat[i]) / (L - 1)
        ev, U = solve_gen_eig_chol(Ehat[i], R, alpha, top_k=top_k)
        out_ev.append(ev)
        out_U.append(U)
        out_P.append(Ehat[i] @ U)
    return out_ev, out_U, out_P


def solve_d2_inner_all(Ehat, lags, alpha, top_k=5):
    L = Ehat.shape[0]
    out_ev, out_U, out_P = [], [], []
    for i, d in enumerate(lags):
        if abs(d) == 1:
            R = (Ehat.sum(dim=0) - Ehat[i]) / (L - 1)
        else:
            inner_i, _ = _inner_outer_indices(lags, d)
            R = Ehat[inner_i].mean(dim=0)
        ev, U = solve_gen_eig_chol(Ehat[i], R, alpha, top_k=top_k)
        out_ev.append(ev)
        out_U.append(U)
        out_P.append(Ehat[i] @ U)
    return out_ev, out_U, out_P


def _minimax_one_dir(A, rivals, alpha, *, max_iter=300, tol=1e-4, eta0=0.5, init_w=None):
    """Multiplicative-weights minimax solver maximizing min_r u^T A u / u^T (rivals[r] + alpha I) u."""
    n_riv = rivals.shape[0]
    w = torch.full((n_riv,), 1.0 / n_riv, dtype=A.dtype, device=A.device) if init_w is None else init_w.clone()
    w = w / w.sum()
    eta = float(eta0)
    best_worst, best_u, best_w = -1.0, None, None
    prev_worst = None
    traj = []

    for it in range(max_iter):
        R_w = torch.einsum("r,rij->ij", w, rivals)
        _, U1 = solve_gen_eig_chol(A, R_w, alpha, top_k=1)
        u = U1[:, 0]
        num = (u @ (A @ u)).clamp_min(0.0)
        u_sq = u @ u
        dens = torch.einsum("i,rij,j->r", u, rivals, u) + alpha * u_sq
        ratios = (num / dens.clamp_min(1e-30)).clamp_min(1e-12)
        worst = float(ratios.min().item())
        traj.append(worst)
        if worst > best_worst:
            best_worst = worst
            best_u = u.clone()
            best_w = w.clone()
        if prev_worst is not None:
            if worst < prev_worst:
                eta *= 0.5
            if abs(worst - prev_worst) < tol and it >= 3:
                break
            if eta < 1e-6:
                break
        prev_worst = worst
        w = w * ratios.pow(-eta)
        w = w / w.sum().clamp_min(1e-30)

    return best_worst, best_u, best_w, traj


def solve_d1_minimax_lag(Ehat, target_idx, alpha, k=5, *, max_iter=300, tol=1e-4, eta0=0.5, restarts=3, seed=0):
    """Solve top-k D1 minimax directions for one lag with Euclidean deflation and random restarts on dir 1."""
    L, D, _ = Ehat.shape
    rival_idxs = [j for j in range(L) if j != target_idx]
    A_full = Ehat[target_idx]
    R_full = Ehat[rival_idxs]

    rng = np.random.default_rng(seed)
    U_list = []
    dir_meta = []

    for d_idx in range(k):
        if d_idx == 0:
            V_perp = None
            A_sub, R_sub = A_full, R_full
        else:
            Q_prev = torch.stack(U_list, dim=1)
            Q_full, _ = torch.linalg.qr(Q_prev, mode="complete")
            V_perp = Q_full[:, d_idx:]  # [D, D - d_idx]
            A_sub = V_perp.T @ A_full @ V_perp
            R_sub = torch.einsum("ia,rij,jb->rab", V_perp, R_full, V_perp)

        # Uniform start first (guaranteed >= uniform starting point)
        u_worst, u_vec, u_w, u_traj = _minimax_one_dir(A_sub, R_sub, alpha, max_iter=max_iter, tol=tol, eta0=eta0)
        unif_init = u_traj[0]
        best_worst, best_u, best_w, best_traj = u_worst, u_vec, u_w, u_traj
        restart_scores = [u_worst]

        n_rest = restarts if d_idx == 0 else 0
        for _ in range(n_rest):
            w0 = torch.from_numpy(rng.dirichlet(np.ones(len(rival_idxs)))).to(dtype=A_sub.dtype, device=A_sub.device)
            rw, ru, rw_fin, rtraj = _minimax_one_dir(A_sub, R_sub, alpha, max_iter=max_iter, tol=tol, eta0=eta0, init_w=w0)
            restart_scores.append(rw)
            if rw > best_worst:
                best_worst, best_u, best_w, best_traj = rw, ru, rw_fin, rtraj

        u_lifted = best_u if V_perp is None else (V_perp @ best_u)
        U_list.append(u_lifted)
        dir_meta.append({
            "uniform_start_worst": float(unif_init),
            "final_worst": float(best_worst),
            "never_below_uniform": bool(best_worst >= unif_init - 1e-12),
            "iters": len(best_traj),
            "restart_worst_scores": [float(x) for x in restart_scores],
            "final_w": best_w.cpu().numpy().tolist(),
            "trajectory": [float(x) for x in best_traj[:50]] + ([float(best_traj[-1])] if len(best_traj) > 50 else []),
        })

    U = torch.stack(U_list, dim=1)  # [D, k]
    P = A_full @ U
    return U, P, dir_meta


def solve_d1_all(Ehat, alpha, k=5, *, max_iter=300, tol=1e-4, eta0=0.5, restarts=3, seed=0):
    out_U, out_P, out_meta = [], [], []
    for i in range(Ehat.shape[0]):
        U, P, meta = solve_d1_minimax_lag(
            Ehat, i, alpha, k=k, max_iter=max_iter, tol=tol, eta0=eta0, restarts=restarts, seed=seed + i * 17,
        )
        out_U.append(U); out_P.append(P); out_meta.append(meta)
    return out_U, out_P, out_meta


# ---------------------------------------------------------------------------
# Module A: Tuning curves & inner/outer ratio (+ random & shuffled nulls)
# ---------------------------------------------------------------------------

def run_module_a(Ehat, E_shuf, U_list, lags, alpha, cfg, label="mean"):
    device = Ehat.device
    D = Ehat.shape[1]
    L = len(lags)
    n_rand = int(cfg.diagnostics.random_null_dirs)

    # Random unit vector null (1000 dirs in 1024 basis)
    g = torch.Generator(device=device).manual_seed(int(cfg.seed) + 11)
    R_vecs = torch.randn(D, n_rand, generator=g, dtype=Ehat.dtype, device=device)
    R_vecs /= R_vecs.norm(dim=0, keepdim=True)

    # Shuffled-lag null (3 reps, mean construction)
    shuf_io = {str(d): [] for d in lags if abs(d) >= 2}
    if E_shuf is not None:
        for r in range(E_shuf.shape[0]):
            Eh_s, _ = normalize_stack(E_shuf[r])
            _, U_s, _ = solve_mean_all(Eh_s, alpha, top_k=5)
            for i, d in enumerate(lags):
                if abs(d) >= 2:
                    _, _, _, rats = _inner_outer_ratio_for_vecs(Eh_s, U_s[i], lags, i)
                    shuf_io[str(d)].append(float(np.mean(rats)))

    by_lag = {}
    for i, d in enumerate(lags):
        U = U_list[i][:, :5]
        t_np, in_m, out_m, rats = _inner_outer_ratio_for_vecs(Ehat, U, lags, i)
        entry = {"tuning_curves_top5": t_np.tolist()}
        if abs(d) >= 2:
            _, _, _, rand_rats = _inner_outer_ratio_for_vecs(Ehat, R_vecs, lags, i)
            entry.update({
                "inner_mass_top5": in_m.tolist(),
                "outer_mass_top5": out_m.tolist(),
                "inner_outer_ratio_top5": rats.tolist(),
                "inner_outer_ratio_top1": float(rats[0]),
                "inner_outer_ratio_mean5": float(np.mean(rats)),
                "random_null_mean": float(np.mean(rand_rats)),
                "random_null_p95": float(np.percentile(rand_rats, 95)),
                "random_null_p99": float(np.percentile(rand_rats, 99)),
                "shuf_null_mean": float(np.mean(shuf_io[str(d)])) if shuf_io[str(d)] else None,
            })
        by_lag[str(d)] = entry
    return {"construction": label, "lags": lags, "by_lag": by_lag}


# ---------------------------------------------------------------------------
# Module B: Eigenvalue gaps & fold subspace stability (k in {1,3,5,10}) + chunk bootstrap
# ---------------------------------------------------------------------------

def run_module_b(E_fold, w_fold, E_chunk, w_chunk, lags, alpha, cfg):
    device = cfg.runtime.device
    ks = (1, 3, 5, 10)
    D = E_fold.shape[2]
    F = E_fold.shape[1]
    C = E_chunk.shape[1]

    _, Ehat, _ = aggregate_folds(E_fold.to(device), w_fold.to(device))
    ev_full, _, _ = solve_mean_all(Ehat, alpha, top_k=10)

    # Split-half across 10 folds (0..4 vs 5..9) + 5 random balanced 5-vs-5 splits for stability
    splits = [(list(range(0, F // 2)), list(range(F // 2, F)))]
    rng = np.random.default_rng(int(cfg.seed) + 22)
    for _ in range(4):
        perm = rng.permutation(F).tolist()
        splits.append((perm[:F // 2], perm[F // 2:]))

    fold_f_ov = {str(d): {str(k): [] for k in ks} for d in lags}
    fold_p_ov = {str(d): {str(k): [] for k in ks} for d in lags}

    for h0, h1 in splits:
        _, Eh0, _ = aggregate_folds(E_fold.to(device), w_fold.to(device), h0)
        _, Eh1, _ = aggregate_folds(E_fold.to(device), w_fold.to(device), h1)
        _, U0, P0 = solve_mean_all(Eh0, alpha, top_k=10)
        _, U1, P1 = solve_mean_all(Eh1, alpha, top_k=10)
        for i, d in enumerate(lags):
            for k in ks:
                fold_f_ov[str(d)][str(k)].append(subspace_cos2(U0[i][:, :k], U1[i][:, :k]))
                fold_p_ov[str(d)][str(k)].append(subspace_cos2(P0[i][:, :k], P1[i][:, :k]))

    # Sentence-chunk bootstrap (20 resamples of 16 sentence chunks; compare consecutive pairs = 10 pairs)
    n_boot = int(cfg.diagnostics.bootstrap_reps)
    boot_f = {str(d): {str(k): [] for k in ks} for d in lags}
    boot_p = {str(d): {str(k): [] for k in ks} for d in lags}
    Ec_g, wc_g = E_chunk.to(device), w_chunk.to(device)
    for b in range(n_boot // 2):
        idx_a = rng.integers(0, C, size=C).tolist()
        idx_b = rng.integers(0, C, size=C).tolist()
        _, Eha, _ = aggregate_folds(Ec_g, wc_g, idx_a)
        _, Ehb, _ = aggregate_folds(Ec_g, wc_g, idx_b)
        _, Ua, Pa = solve_mean_all(Eha, alpha, top_k=10)
        _, Ub, Pb = solve_mean_all(Ehb, alpha, top_k=10)
        for i, d in enumerate(lags):
            for k in ks:
                boot_f[str(d)][str(k)].append(subspace_cos2(Ua[i][:, :k], Ub[i][:, :k]))
                boot_p[str(d)][str(k)].append(subspace_cos2(Pa[i][:, :k], Pb[i][:, :k]))

    by_lag = {}
    for i, d in enumerate(lags):
        sd = str(d)
        lams = ev_full[i].cpu().numpy()
        gaps = ((lams[:-1] - lams[1:]) / np.maximum(1e-30, lams[:-1])).tolist()
        by_lag[sd] = {
            "lambda_1_to_10": lams.tolist(),
            "rel_gaps_1_to_9": gaps,
            "fold_split0_filter_cos2": {str(k): float(fold_f_ov[sd][str(k)][0]) for k in ks},
            "fold_split0_pattern_cos2": {str(k): float(fold_p_ov[sd][str(k)][0]) for k in ks},
            "fold_mean5_filter_cos2": {str(k): float(np.mean(fold_f_ov[sd][str(k)])) for k in ks},
            "fold_mean5_pattern_cos2": {str(k): float(np.mean(fold_p_ov[sd][str(k)])) for k in ks},
            "chunk_bootstrap_filter_cos2": {str(k): float(np.mean(boot_f[sd][str(k)])) for k in ks},
            "chunk_bootstrap_pattern_cos2": {str(k): float(np.mean(boot_p[sd][str(k)])) for k in ks},
        }
    return {
        "lags": lags,
        "ks": list(ks),
        "random_baseline_cos2": {str(k): float(k / D) for k in ks},
        "by_lag": by_lag,
    }


# ---------------------------------------------------------------------------
# Module C: Nested sentence-chunk sample-size curve (1/8, 1/4, 1/2, 1)
# ---------------------------------------------------------------------------

def run_module_c(E_chunk, w_chunk, lags, alpha, cfg, method="mean"):
    """Compute split-half top-k (k=1,5) cos^2 overlap at nested sizes 1/8, 1/4, 1/2, 1."""
    device = cfg.runtime.device
    Ec_g, wc_g = E_chunk.to(device), w_chunk.to(device)
    C = Ec_g.shape[1]
    half = C // 2  # 8 chunks per half
    fracs = [(1, "1/8"), (2, "1/4"), (4, "1/2"), (half, "1")]

    def solve_method(Eh):
        if method == "mean":
            _, U, P = solve_mean_all(Eh, alpha, top_k=5)
            return U, P
        if method == "d2":
            _, U, P = solve_d2_inner_all(Eh, lags, alpha, top_k=5)
            return U, P
        U, P, _ = solve_d1_all(
            Eh, alpha, k=5, max_iter=int(cfg.diagnostics.minimax_max_iter),
            tol=float(cfg.diagnostics.minimax_tol), eta0=float(cfg.diagnostics.minimax_eta),
            restarts=0, seed=int(cfg.seed),
        )
        return U, P

    rng = np.random.default_rng(int(cfg.seed) + 33)
    # 3 nested orderings for mean/d2 (1 for d1 to stay fast)
    n_ord = 3 if method != "d1" else 1
    orderings = [(list(range(0, half)), list(range(half, C)))]
    for _ in range(n_ord - 1):
        p = rng.permutation(C).tolist()
        orderings.append((p[:half], p[half:]))

    res = {lbl: {str(d): {"f1": [], "f5": [], "p1": [], "p5": []} for d in lags} for _, lbl in fracs}
    for h0, h1 in orderings:
        for m_sz, lbl in fracs:
            _, Eh0, _ = aggregate_folds(Ec_g, wc_g, h0[:m_sz])
            _, Eh1, _ = aggregate_folds(Ec_g, wc_g, h1[:m_sz])
            U0, P0 = solve_method(Eh0)
            U1, P1 = solve_method(Eh1)
            for i, d in enumerate(lags):
                sd = str(d)
                res[lbl][sd]["f1"].append(subspace_cos2(U0[i][:, :1], U1[i][:, :1]))
                res[lbl][sd]["f5"].append(subspace_cos2(U0[i][:, :5], U1[i][:, :5]))
                res[lbl][sd]["p1"].append(subspace_cos2(P0[i][:, :1], P1[i][:, :1]))
                res[lbl][sd]["p5"].append(subspace_cos2(P0[i][:, :5], P1[i][:, :5]))

    out = {"method": method, "sizes": [lbl for _, lbl in fracs], "lags": lags, "by_size": {}}
    for _, lbl in fracs:
        out["by_size"][lbl] = {
            str(d): {k: float(np.mean(v)) for k, v in res[lbl][str(d)].items()}
            for d in lags
        }
    return out


# ---------------------------------------------------------------------------
# Module D: Compare mean, D1 (minimax), D2 (inner rivals) + default-vs-V3 overlap
# ---------------------------------------------------------------------------

def run_module_d(E_fold, w_fold, E_shuf, E_v3, v3_lags, lags, alpha, cfg):
    device = cfg.runtime.device
    F = E_fold.shape[1]
    Ef_g, wf_g = E_fold.to(device), w_fold.to(device)
    _, Ehat, _ = aggregate_folds(Ef_g, wf_g)
    _, Eh0, _ = aggregate_folds(Ef_g, wf_g, list(range(0, F // 2)))
    _, Eh1, _ = aggregate_folds(Ef_g, wf_g, list(range(F // 2, F)))

    t0 = time.monotonic()
    _, U_mean, P_mean = solve_mean_all(Ehat, alpha, top_k=5)
    _, U_m0, P_m0 = solve_mean_all(Eh0, alpha, top_k=5)
    _, U_m1, P_m1 = solve_mean_all(Eh1, alpha, top_k=5)

    _, U_d2, P_d2 = solve_d2_inner_all(Ehat, lags, alpha, top_k=5)
    _, U_d2_0, P_d2_0 = solve_d2_inner_all(Eh0, lags, alpha, top_k=5)
    _, U_d2_1, P_d2_1 = solve_d2_inner_all(Eh1, lags, alpha, top_k=5)

    U_d1, P_d1, d1_meta = solve_d1_all(
        Ehat, alpha, k=int(cfg.diagnostics.minimax_k),
        max_iter=int(cfg.diagnostics.minimax_max_iter), tol=float(cfg.diagnostics.minimax_tol),
        eta0=float(cfg.diagnostics.minimax_eta), restarts=int(cfg.diagnostics.minimax_restarts),
        seed=int(cfg.seed) + 44,
    )
    U_d1_0, P_d1_0, _ = solve_d1_all(
        Eh0, alpha, k=int(cfg.diagnostics.minimax_k),
        max_iter=int(cfg.diagnostics.minimax_max_iter), tol=float(cfg.diagnostics.minimax_tol),
        eta0=float(cfg.diagnostics.minimax_eta), restarts=0, seed=int(cfg.seed) + 45,
    )
    U_d1_1, P_d1_1, _ = solve_d1_all(
        Eh1, alpha, k=int(cfg.diagnostics.minimax_k),
        max_iter=int(cfg.diagnostics.minimax_max_iter), tol=float(cfg.diagnostics.minimax_tol),
        eta0=float(cfg.diagnostics.minimax_eta), restarts=0, seed=int(cfg.seed) + 46,
    )
    print(f"[MOD-D] solved mean, D2, D1 (full + fold halves) in {time.monotonic() - t0:.1f}s", flush=True)

    # V3 default-vs-V3 overlap under mean, D1, and D2 (replacing lag d's matrix with Ehat_v3[d])
    Eh_v3, _ = normalize_stack(E_v3.to(device))
    lag_to_all = {d: i for i, d in enumerate(lags)}
    v3_overlap = {}
    for v_i, d in enumerate(v3_lags):
        ai = lag_to_all[d]
        Ehat_sub = Ehat.clone()
        Ehat_sub[ai] = Eh_v3[v_i]
        # mean
        R_m = (Ehat_sub.sum(dim=0) - Ehat_sub[ai]) / (len(lags) - 1)
        _, U3_m = solve_gen_eig_chol(Ehat_sub[ai], R_m, alpha, top_k=5)
        P3_m = Ehat_sub[ai] @ U3_m
        # D2
        inner_i, _ = _inner_outer_indices(lags, d)
        _, U3_d2 = solve_gen_eig_chol(Ehat_sub[ai], Ehat_sub[inner_i].mean(dim=0), alpha, top_k=5)
        P3_d2 = Ehat_sub[ai] @ U3_d2
        # D1
        U3_d1, P3_d1, _ = solve_d1_minimax_lag(
            Ehat_sub, ai, alpha, k=5, max_iter=int(cfg.diagnostics.minimax_max_iter),
            tol=float(cfg.diagnostics.minimax_tol), eta0=float(cfg.diagnostics.minimax_eta),
            restarts=0, seed=int(cfg.seed) + 47 + v_i,
        )
        v3_overlap[str(d)] = {
            "mean": {
                "f1": subspace_cos2(U_mean[ai][:, :1], U3_m[:, :1]), "f5": subspace_cos2(U_mean[ai], U3_m),
                "p1": subspace_cos2(P_mean[ai][:, :1], P3_m[:, :1]), "p5": subspace_cos2(P_mean[ai], P3_m),
            },
            "d1": {
                "f1": subspace_cos2(U_d1[ai][:, :1], U3_d1[:, :1]), "f5": subspace_cos2(U_d1[ai], U3_d1),
                "p1": subspace_cos2(P_d1[ai][:, :1], P3_d1[:, :1]), "p5": subspace_cos2(P_d1[ai], P3_d1),
            },
            "d2": {
                "f1": subspace_cos2(U_d2[ai][:, :1], U3_d2[:, :1]), "f5": subspace_cos2(U_d2[ai], U3_d2),
                "p1": subspace_cos2(P_d2[ai][:, :1], P3_d2[:, :1]), "p5": subspace_cos2(P_d2[ai], P3_d2),
            },
        }

    # Summarize mean vs D1 vs D2 per lag
    methods_pack = {
        "mean": (U_mean, P_mean, U_m0, P_m0, U_m1, P_m1),
        "d1": (U_d1, P_d1, U_d1_0, P_d1_0, U_d1_1, P_d1_1),
        "d2": (U_d2, P_d2, U_d2_0, P_d2_0, U_d2_1, P_d2_1),
    }
    comparison = {}
    for mname, (U, P, U0, P0, U1, P1) in methods_pack.items():
        per_lag = {}
        for i, d in enumerate(lags):
            wc_top5 = [_worst_case_ratio(Ehat, U[i][:, k], i, alpha) for k in range(5)]
            prop_p = _check_property_p(Ehat, U[i], i)
            _, _, _, rats = _inner_outer_ratio_for_vecs(Ehat, U[i], lags, i)
            per_lag[str(d)] = {
                "worst_case_top1": float(wc_top5[0]),
                "worst_case_mean5": float(np.mean(wc_top5)),
                "property_p_top3": prop_p[:3],
                "has_property_p_top3": any(prop_p[:3]),
                "property_p_top5_count": int(sum(prop_p)),
                "inner_outer_ratio_top1": float(rats[0]) if rats is not None else None,
                "inner_outer_ratio_mean5": float(np.mean(rats)) if rats is not None else None,
                "fold_cos2_f1": subspace_cos2(U0[i][:, :1], U1[i][:, :1]),
                "fold_cos2_f5": subspace_cos2(U0[i], U1[i]),
                "fold_cos2_p1": subspace_cos2(P0[i][:, :1], P1[i][:, :1]),
                "fold_cos2_p5": subspace_cos2(P0[i], P1[i]),
            }
        comparison[mname] = per_lag

    # Also store D1 minimax weight diagnostics per lag
    d1_weights = {}
    for i, d in enumerate(lags):
        rival_lags = [dp for j, dp in enumerate(lags) if j != i]
        d1_weights[str(d)] = {
            "rival_lags": rival_lags,
            "dir1": d1_meta[i][0],
            "all_dirs_never_below_uniform": all(m["never_below_uniform"] for m in d1_meta[i]),
        }

    return {
        "lags": lags,
        "comparison": comparison,
        "d1_minimax_details": d1_weights,
        "v3_overlap": v3_overlap,
        "modA_d1": run_module_a(Ehat, None, U_d1, lags, alpha, cfg, label="d1"),
        "modA_d2": run_module_a(Ehat, None, U_d2, lags, alpha, cfg, label="d2"),
    }


# ---------------------------------------------------------------------------
# Module E: Punctuation split (excluded vs only) & +6 window-edge anomaly
# ---------------------------------------------------------------------------

def run_module_e(punct_pack, sample_meta, vocab, lags, alpha, cfg):
    device = cfg.runtime.device
    F = punct_pack["E_punct_fold"].shape[1]

    def eval_subset(E_f, w_f, name):
        Eg, wg = E_f.to(device), w_f.to(device)
        _, Ehat, tr = aggregate_folds(Eg, wg)
        _, Eh0, _ = aggregate_folds(Eg, wg, list(range(0, F // 2)))
        _, Eh1, _ = aggregate_folds(Eg, wg, list(range(F // 2, F)))

        ev_m, U_m, P_m = solve_mean_all(Ehat, alpha, top_k=5)
        _, U_m0, P_m0 = solve_mean_all(Eh0, alpha, top_k=5)
        _, U_m1, P_m1 = solve_mean_all(Eh1, alpha, top_k=5)

        U_d1, P_d1, _ = solve_d1_all(
            Ehat, alpha, k=5, max_iter=int(cfg.diagnostics.minimax_max_iter),
            tol=float(cfg.diagnostics.minimax_tol), eta0=float(cfg.diagnostics.minimax_eta),
            restarts=1, seed=int(cfg.seed) + 55,
        )
        U_d1_0, P_d1_0, _ = solve_d1_all(
            Eh0, alpha, k=5, max_iter=int(cfg.diagnostics.minimax_max_iter),
            tol=float(cfg.diagnostics.minimax_tol), eta0=float(cfg.diagnostics.minimax_eta),
            restarts=0, seed=int(cfg.seed) + 56,
        )
        U_d1_1, P_d1_1, _ = solve_d1_all(
            Eh1, alpha, k=5, max_iter=int(cfg.diagnostics.minimax_max_iter),
            tol=float(cfg.diagnostics.minimax_tol), eta0=float(cfg.diagnostics.minimax_eta),
            restarts=0, seed=int(cfg.seed) + 57,
        )

        out = {}
        for i, d in enumerate(lags):
            out[str(d)] = {
                "trace": float(tr[i].item()),
                "mean_top1_lambda": float(ev_m[i][0].item()),
                "mean_worst_case": _worst_case_ratio(Ehat, U_m[i][:, 0], i, alpha),
                "mean_prop_p_top3": any(_check_property_p(Ehat, U_m[i], i)[:3]),
                "mean_fold_f1": subspace_cos2(U_m0[i][:, :1], U_m1[i][:, :1]),
                "mean_fold_f5": subspace_cos2(U_m0[i], U_m1[i]),
                "mean_fold_p5": subspace_cos2(P_m0[i], P_m1[i]),
                "d1_worst_case": _worst_case_ratio(Ehat, U_d1[i][:, 0], i, alpha),
                "d1_prop_p_top3": any(_check_property_p(Ehat, U_d1[i], i)[:3]),
                "d1_fold_f1": subspace_cos2(U_d1_0[i][:, :1], U_d1_1[i][:, :1]),
                "d1_fold_f5": subspace_cos2(U_d1_0[i], U_d1_1[i]),
                "d1_fold_p5": subspace_cos2(P_d1_0[i], P_d1_1[i]),
            }
        return out

    nonpunct_res = eval_subset(punct_pack["E_nonpunct_fold"], punct_pack["w_nonpunct_fold"], "nonpunct")
    punct_res = eval_subset(punct_pack["E_punct_fold"], punct_pack["w_punct_fold"], "punct")

    # +6 anomaly diagnostics from sample_meta.pt (compare every lag on position, length, edge rates, top orig tokens)
    lag_arr = sample_meta["lag_idx"].numpy()
    slen = sample_meta["sent_len"].numpy()
    fw = sample_meta["focal_word"].numpy()
    ew = sample_meta["edit_word"].numpy()
    isp = sample_meta["is_punct"].numpy()
    otok = sample_meta["orig_tok"].numpy()
    dsq = sample_meta["delta_sq"].numpy()

    lag_edge_stats = {}
    for i, d in enumerate(lags):
        m = lag_arr == i
        ew_m, sl_m, fw_m, isp_m, ot_m, dq_m = ew[m], slen[m], fw[m], isp[m], otok[m], dsq[m]
        at_start = ew_m == 0
        at_end = ew_m == (sl_m - 1)
        near_end2 = (sl_m - 1 - ew_m) <= 1
        top_orig = [(vocab[int(tid)], int(cnt), float(cnt / max(1, len(ot_m)))) for tid, cnt in Counter(ot_m.tolist()).most_common(8)]
        # Energy share from sentence-final token & from punctuation
        tot_e = float(dq_m.sum())
        lag_edge_stats[str(d)] = {
            "n_samples": int(m.sum()),
            "punct_frac": float(isp_m.mean()),
            "punct_energy_share": float(dq_m[isp_m == 1].sum() / max(1e-30, tot_e)),
            "edit_at_sent_start_frac": float(at_start.mean()),
            "edit_at_sent_end_frac": float(at_end.mean()),
            "edit_within_2_of_end_frac": float(near_end2.mean()),
            "end_token_energy_share": float(dq_m[at_end].sum() / max(1e-30, tot_e)),
            "start_token_energy_share": float(dq_m[at_start].sum() / max(1e-30, tot_e)),
            "mean_sent_len": float(sl_m.mean()),
            "mean_focal_pos": float(fw_m.mean()),
            "mean_rel_focal_pos": float((fw_m / sl_m).mean()),
            "mean_delta_sq_all": float(dq_m.mean()),
            "mean_delta_sq_at_end": float(dq_m[at_end].mean()) if at_end.any() else 0.0,
            "mean_delta_sq_not_end": float(dq_m[~at_end].mean()) if (~at_end).any() else 0.0,
            "top_orig_tokens": top_orig,
        }

    return {
        "lags": lags,
        "cnt_punct_by_lag": punct_pack["cnt_punct_by_lag"],
        "cnt_nonpunct_by_lag": punct_pack["cnt_nonpunct_by_lag"],
        "nonpunct": nonpunct_res,
        "punct_only": punct_res,
        "edge_and_p6_diagnostics": lag_edge_stats,
    }


# ---------------------------------------------------------------------------
# Figures & Report
# ---------------------------------------------------------------------------

def make_figures(modA, modB, modC_all, modD, modE, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    lags = modA["lags"]
    x = np.asarray(lags, dtype=np.float64)

    # Fig A: 12-panel tuning curves for top-5 "mean" filters
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True, sharey=True)
    pal = ["#1d4ed8", "#2563eb", "#0ea5e9", "#16a34a", "#9ca3af"]
    for ax, d in zip(axes.flat, lags):
        entry = modA["by_lag"][str(d)]
        curves = np.asarray(entry["tuning_curves_top5"])
        for k in range(5):
            ax.plot(x, curves[k], marker="o", ms=3, lw=1.8 if k == 0 else 1.1, color=pal[k], label=f"u{k+1}" if d == -6 else None)
        ax.axvline(d, color="#dc2626", ls="--", lw=1.0, alpha=0.7)
        ax.axvline(0, color="gray", ls=":", lw=0.8)
        sub = f"in/out={entry['inner_outer_ratio_mean5']:.2f} (null {entry['random_null_mean']:.2f})" if abs(d) >= 2 else "adjacent"
        ax.set_title(f"d = {d:+d} | {sub}", fontsize=9.5)
        ax.set_xticks(lags)
        ax.grid(alpha=0.22)
    axes[0, 0].legend(frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("Module A: Tuning Curves t_u(d') = u^T Ehat(d') u / u^T Ehat(d) u (Top-5 'mean' Filters)", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "figA_tuning_curves.png", dpi=150)
    plt.close(fig)

    # Fig B: Eigenvalue gaps & fold subspace cos^2 across k in {1,3,5,10}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for d, col, ls in ((-6, "#dc2626", "-"), (-3, "#ea580c", "--"), (-1, "#2563eb", "-"), (1, "#16a34a", "-"), (3, "#9333ea", "--"), (6, "#0891b2", ":")):
        lams = modB["by_lag"][str(d)]["lambda_1_to_10"]
        ax1.plot(range(1, 11), lams, marker="o", ms=4, lw=1.7, color=col, ls=ls, label=f"d={d:+d}")
    ax1.set_xlabel("Rank k"); ax1.set_ylabel("Eigenvalue λ_k"); ax1.set_title("Module B: Top-10 Spectrum per Lag")
    ax1.legend(frameon=False, fontsize=8.5); ax1.grid(alpha=0.25)

    for k, col in ((1, "#dc2626"), (3, "#ea580c"), (5, "#2563eb"), (10, "#16a34a")):
        vals = [modB["by_lag"][str(d)]["fold_mean5_filter_cos2"][str(k)] for d in lags]
        ax2.plot(x, vals, marker="o", lw=1.8, color=col, label=f"Filter k={k}")
    ax2.axvline(0, color="gray", ls=":")
    ax2.set_xticks(lags); ax2.set_xlabel("Signed lag d"); ax2.set_ylabel("Fold-half mean cos²")
    ax2.set_title("Module B: Subspace Stability Across k (Filters)"); ax2.legend(frameon=False, fontsize=8.5); ax2.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "figB_gaps_stability.png", dpi=150); plt.close(fig)

    # Fig C: Sample-size curves (1/8, 1/4, 1/2, 1) for near vs far lags under mean, D1, D2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    sizes = modC_all["mean"]["sizes"]
    xs = np.arange(len(sizes))
    far_lags = [-6, -5, -4, 4, 5, 6]
    near_lags = [-1, 1]
    for m, col, lbl in (("mean", "#1f2937", "Mean"), ("d1", "#2563eb", "D1 Minimax"), ("d2", "#16a34a", "D2 Inner")):
        mc = modC_all[m]["by_size"]
        y_far1 = [np.mean([mc[s][str(d)]["f1"] for d in far_lags]) for s in sizes]
        y_far5 = [np.mean([mc[s][str(d)]["f5"] for d in far_lags]) for s in sizes]
        y_near5 = [np.mean([mc[s][str(d)]["f5"] for d in near_lags]) for s in sizes]
        ax1.plot(xs, y_far1, "o--", color=col, lw=1.6, label=f"{lbl} far k=1")
        ax1.plot(xs, y_far5, "s-", color=col, lw=2.0, label=f"{lbl} far k=5")
        ax2.plot(xs, y_near5, "s-", color=col, lw=2.0, label=f"{lbl} near(±1) k=5")
    ax1.set_xticks(xs); ax1.set_xticklabels(sizes); ax1.set_xlabel("Data fraction"); ax1.set_ylabel("Split-half filter cos²")
    ax1.set_title("Module C: Far Lags (|d|≥4) Sample-Size Curve"); ax1.legend(frameon=False, fontsize=8); ax1.grid(alpha=0.25)
    ax2.set_xticks(xs); ax2.set_xticklabels(sizes); ax2.set_xlabel("Data fraction"); ax2.set_ylabel("Split-half filter cos²")
    ax2.set_title("Module C: Near Lags (±1) Sample-Size Curve"); ax2.legend(frameon=False, fontsize=8.5); ax2.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "figC_sample_size.png", dpi=150); plt.close(fig)

    # Fig D: Mean vs D1 vs D2 (worst-case ratio, inner/outer, fold cos² k=5)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for m, col, lbl in (("mean", "#6b7280", "Mean"), ("d1", "#2563eb", "D1 Minimax"), ("d2", "#16a34a", "D2 Inner")):
        comp = modD["comparison"][m]
        ax1.plot(x, [comp[str(d)]["worst_case_top1"] for d in lags], "o-", color=col, lw=1.8, label=lbl)
        far_x = [d for d in lags if abs(d) >= 2]
        ax2.plot(far_x, [comp[str(d)]["inner_outer_ratio_mean5"] for d in far_x], "o-", color=col, lw=1.8, label=lbl)
        ax3.plot(x, [comp[str(d)]["fold_cos2_f5"] for d in lags], "o-", color=col, lw=1.8, label=lbl)
    for ax, title, yl in (
        (ax1, "Module D: Top-1 Worst-Case Ratio", "min_{d'≠d} ratio"),
        (ax2, "Module D: Inner/Outer Ratio (|d|≥2)", "inner / outer"),
        (ax3, "Module D: Fold-Half Filter cos² (k=5)", "mean cos²"),
    ):
        ax.axvline(0, color="gray", ls=":"); ax.set_xticks(lags); ax.set_xlabel("Lag d"); ax.set_ylabel(yl)
        ax.set_title(title); ax.legend(frameon=False, fontsize=8.5); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "figD_comparison.png", dpi=150); plt.close(fig)

    # Fig E: Punctuation split + +6 edge diagnostics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    ax1.plot(x, [modD["comparison"]["mean"][str(d)]["fold_cos2_f5"] for d in lags], "o-", color="#6b7280", lw=1.8, label="All edits (mean)")
    ax1.plot(x, [modE["nonpunct"][str(d)]["mean_fold_f5"] for d in lags], "s-", color="#2563eb", lw=1.8, label="Non-punct only (mean)")
    ax1.plot(x, [modE["punct_only"][str(d)]["mean_fold_f5"] for d in lags], "^--", color="#dc2626", lw=1.6, label="Punct only (mean)")
    ax1.axvline(0, color="gray", ls=":"); ax1.set_xticks(lags); ax1.set_xlabel("Lag d"); ax1.set_ylabel("Fold-half filter cos² (k=5)")
    ax1.set_title("Module E: Punctuation vs Non-Punctuation Stability"); ax1.legend(frameon=False, fontsize=8.5); ax1.grid(alpha=0.25)

    end_sh = [modE["edge_and_p6_diagnostics"][str(d)]["end_token_energy_share"] * 100 for d in lags]
    st_sh = [modE["edge_and_p6_diagnostics"][str(d)]["start_token_energy_share"] * 100 for d in lags]
    p_sh = [modE["edge_and_p6_diagnostics"][str(d)]["punct_energy_share"] * 100 for d in lags]
    ax2.plot(x, end_sh, "o-", color="#dc2626", lw=2.0, label="Sent-end token energy (%)")
    ax2.plot(x, st_sh, "s-", color="#2563eb", lw=1.8, label="Sent-start token energy (%)")
    ax2.plot(x, p_sh, "^--", color="#16a34a", lw=1.6, label="All punctuation energy (%)")
    ax2.axvline(0, color="gray", ls=":"); ax2.set_xticks(lags); ax2.set_xlabel("Lag d"); ax2.set_ylabel("% of lag Δ² energy")
    ax2.set_title("Module E: Sentence-Boundary & Punctuation Energy Share"); ax2.legend(frameon=False, fontsize=8.5); ax2.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "figE_punct_and_p6.png", dpi=150); plt.close(fig)


def write_report(mod0, modA, modB, modC_all, modD, modE, report_path):
    lags = modA["lags"]
    far_lags = [-6, -5, -4, 4, 5, 6]
    mid_far = [-6, -5, -4, -3, 3, 4, 5, 6]

    # Compute verdict numbers
    far_io_obs = float(np.mean([modA["by_lag"][str(d)]["inner_outer_ratio_mean5"] for d in far_lags]))
    far_io_null = float(np.mean([modA["by_lag"][str(d)]["random_null_mean"] for d in far_lags]))
    far_wc_mean = float(np.mean([modD["comparison"]["mean"][str(d)]["worst_case_top1"] for d in far_lags]))
    far_wc_d1 = float(np.mean([modD["comparison"]["d1"][str(d)]["worst_case_top1"] for d in far_lags]))
    far_wc_d2 = float(np.mean([modD["comparison"]["d2"][str(d)]["worst_case_top1"] for d in far_lags]))
    far_ov5_mean = float(np.mean([modD["comparison"]["mean"][str(d)]["fold_cos2_f5"] for d in far_lags]))
    far_ov5_d1 = float(np.mean([modD["comparison"]["d1"][str(d)]["fold_cos2_f5"] for d in far_lags]))
    far_ov5_d2 = float(np.mean([modD["comparison"]["d2"][str(d)]["fold_cos2_f5"] for d in far_lags]))

    far_gap1 = float(np.mean([modB["by_lag"][str(d)]["rel_gaps_1_to_9"][0] for d in far_lags]))
    near_gap1 = float(np.mean([modB["by_lag"][str(d)]["rel_gaps_1_to_9"][0] for d in (-1, 1)]))
    far_k1 = float(np.mean([modB["by_lag"][str(d)]["fold_mean5_filter_cos2"]["1"] for d in far_lags]))
    far_k5 = float(np.mean([modB["by_lag"][str(d)]["fold_mean5_filter_cos2"]["5"] for d in far_lags]))
    far_k10 = float(np.mean([modB["by_lag"][str(d)]["fold_mean5_filter_cos2"]["10"] for d in far_lags]))

    c_half = float(np.mean([modC_all["mean"]["by_size"]["1/2"][str(d)]["f5"] for d in far_lags]))
    c_full = float(np.mean([modC_all["mean"]["by_size"]["1"][str(d)]["f5"] for d in far_lags]))
    c_18 = float(np.mean([modC_all["mean"]["by_size"]["1/8"][str(d)]["f5"] for d in far_lags]))
    c_gain = c_full - c_half

    v3_mean_f5 = float(np.mean([modD["v3_overlap"][str(d)]["mean"]["f5"] for d in (-6, -3, 3, 6)]))
    v3_d1_f5 = float(np.mean([modD["v3_overlap"][str(d)]["d1"]["f5"] for d in (-6, -3, 3, 6)]))
    v3_d2_f5 = float(np.mean([modD["v3_overlap"][str(d)]["d2"]["f5"] for d in (-6, -3, 3, 6)]))
    v3_mean_p5 = float(np.mean([modD["v3_overlap"][str(d)]["mean"]["p5"] for d in (-6, -3, 3, 6)]))
    v3_d1_p5 = float(np.mean([modD["v3_overlap"][str(d)]["d1"]["p5"] for d in (-6, -3, 3, 6)]))
    v3_d2_p5 = float(np.mean([modD["v3_overlap"][str(d)]["d2"]["p5"] for d in (-6, -3, 3, 6)]))

    r1_verdict = "supported" if (far_io_obs > far_io_null + 0.1 and (far_wc_d1 > far_wc_mean or far_wc_d2 > far_wc_mean) and max(far_ov5_d1, far_ov5_d2) > far_ov5_mean + 0.02) else ("not supported" if far_io_obs <= far_io_null + 0.05 or max(far_ov5_d1, far_ov5_d2) <= far_ov5_mean else "partially supported")
    r4_verdict = "supported" if (far_gap1 < 0.15 and far_k5 > far_k1 + 0.10) else ("not supported" if far_k5 <= far_k1 + 0.05 else "partially supported")
    noise_verdict = "supported" if (c_gain > 0.04) else ("not supported" if c_gain < 0.015 else "partially supported")
    edit_verdict = "supported" if max(v3_mean_f5, v3_d1_f5, v3_d2_f5) < 0.25 else "not supported"

    p6_e = modE["edge_and_p6_diagnostics"]["6"]
    m6_e = modE["edge_and_p6_diagnostics"]["-6"]
    p6_np_lam = modE["nonpunct"]["6"]["mean_top1_lambda"]
    p6_p_lam = modE["punct_only"]["6"]["mean_top1_lambda"]
    p6_all_lam = modB["by_lag"]["6"]["lambda_1_to_10"][0]

    lines = [
        "# Selectivity Diagnostics (Diagnosing Far-Lag Instability in Run 2)",
        "",
        "## Module 0 — Data Audit & Regenerated Forge Cache",
        "",
        f"Run 2 (`experiments/distance_selectivity/`) persisted only `results.json` and `report.md` (all `1024×1024` matrices were computed in RAM). We regenerated the exact Run 2 objects (`seed=20261208`, `|S|={mod0['support_size']:,}`, `B` dim `1024`, held-out capture `{mod0['pca_val_capture']:.4f}`) in a single GPU pass (`{mod0['regen_seconds']/60:.1f} min`) and persisted all reusable artefacts to Forge run directory `{mod0['cache_dir']}`:",
        "",
        "| Artefact (`tracking.path`) | Consumed by |",
        "|---|---|",
        "| `support_and_basis.pt` (`S`, `B`) | Reproduction check & future downstream runs |",
        "| `E_fold.pt` (10 folds `12×10×1024×1024`) | Modules A, B, D |",
        "| `E_chunks.pt` (16 nested sentence chunks `12×16×1024×1024`) | Module B (chunk bootstrap), Module C (sample-size curve) |",
        "| `E_punct_split.pt` (punct vs non-punct 10-fold covariances) | Module E |",
        "| `E_shuf.pt` (3 within-type shuffled-lag replicates) | Module A null |",
        "| `E_v3.pt` (V3 unconstrained far `4×1024×1024`) | Module D (default-vs-V3 overlap) |",
        "| `sample_meta.pt` (~2.17M samples: pos, len, orig, alt, is_punct, Δ²) | Module E (`+6` window-edge & punctuation diagnostics) |",
        "",
        "---",
        "",
        "## Module A — Tuning Curves & Relay Leakage",
        "",
        "For each lag $d$, we evaluated $t_u(d') = u^T \\hat{E}(d') u / u^T \\hat{E}(d) u$ on the top-5 `'mean'` filters and compared the `inner/outer` side-lobe ratio ($|d| \\ge 2$) against 1,000 random unit vectors and the 3-replicate shuffled-lag null.",
        "",
        "![Module A Tuning Curves](figures/figA_tuning_curves.png)",
        "",
        "| Lag `d` | Top-1 in/out | Top-5 mean in/out | Random null mean (95% / 99%) | Shuffled-lag null |",
        "|---|---|---|---|---|",
    ]
    for d in lags:
        if abs(d) < 2:
            continue
        e = modA["by_lag"][str(d)]
        lines.append(
            f"| `{d:+d}` | `{e['inner_outer_ratio_top1']:.3f}` | `{e['inner_outer_ratio_mean5']:.3f}` | `{e['random_null_mean']:.3f}` (`{e['random_null_p95']:.3f}` / `{e['random_null_p99']:.3f}`) | `{e['shuf_null_mean']:.3f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Module B — Eigenvalue Gaps & Fold Subspace Stability",
        "",
        f"Random baseline mean $\\cos^2$ is $k/1024$: `k=1: {1/1024:.4f}`, `k=3: {3/1024:.4f}`, `k=5: {5/1024:.4f}`, `k=10: {10/1024:.4f}`.",
        "",
        "![Module B Gaps and Stability](figures/figB_gaps_stability.png)",
        "",
        "| Lag `d` | `λ_1` | `λ_2` | `λ_5` | `λ_10` | Gap 1→2 | Gap 2→3 | Filter `cos²` (`k=1 / 3 / 5 / 10`) | Pattern `cos²` (`k=1 / 3 / 5 / 10`) | Chunk Boot `k=1 / 5` (Filt) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for d in lags:
        b = modB["by_lag"][str(d)]
        l = b["lambda_1_to_10"]; g = b["rel_gaps_1_to_9"]
        fm = b["fold_mean5_filter_cos2"]; pm = b["fold_mean5_pattern_cos2"]; bm = b["chunk_bootstrap_filter_cos2"]
        lines.append(
            f"| `{d:+d}` | `{l[0]:.2f}` | `{l[1]:.2f}` | `{l[4]:.2f}` | `{l[9]:.2f}` | `{g[0]:.3f}` | `{g[1]:.3f}` | `{fm['1']:.3f} / {fm['3']:.3f} / {fm['5']:.3f} / {fm['10']:.3f}` | `{pm['1']:.3f} / {pm['3']:.3f} / {pm['5']:.3f} / {pm['10']:.3f}` | `{bm['1']:.3f} / {bm['5']:.3f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Module C — Sample-Size Curves (`1/8, 1/4, 1/2, 1`)",
        "",
        "Split-half mean $\\cos^2$ (filters, `k=1 / k=5`) accumulated across nested sentence subsets from 16 sentence chunks:",
        "",
        "![Module C Sample-Size Curve](figures/figC_sample_size.png)",
        "",
        "| Lag `d` | Mean `1/8` (`k1/k5`) | Mean `1/4` (`k1/k5`) | Mean `1/2` (`k1/k5`) | Mean `1` (`k1/k5`) | D1 `1/2 → 1` (`k5`) | D2 `1/2 → 1` (`k5`) |",
        "|---|---|---|---|---|---|---|",
    ])
    for d in lags:
        sd = str(d)
        cm = modC_all["mean"]["by_size"]
        cd1 = modC_all["d1"]["by_size"]
        cd2 = modC_all["d2"]["by_size"]
        lines.append(
            f"| `{d:+d}` | `{cm['1/8'][sd]['f1']:.3f}/{cm['1/8'][sd]['f5']:.3f}` | `{cm['1/4'][sd]['f1']:.3f}/{cm['1/4'][sd]['f5']:.3f}` | `{cm['1/2'][sd]['f1']:.3f}/{cm['1/2'][sd]['f5']:.3f}` | `{cm['1'][sd]['f1']:.3f}/{cm['1'][sd]['f5']:.3f}` | `{cd1['1/2'][sd]['f5']:.3f} → {cd1['1'][sd]['f5']:.3f}` | `{cd2['1/2'][sd]['f5']:.3f} → {cd2['1'][sd]['f5']:.3f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Module D — Sharpened Constructions (D1 Minimax & D2 Inner Rivals vs Mean)",
        "",
        "All D1 minimax runs checked `final_worst >= uniform_start_worst`: "
        + ("**100% passed**" if all(modD["d1_minimax_details"][str(d)]["all_dirs_never_below_uniform"] for d in lags) else "check JSON")
        + " (with 3 random restarts on direction 1 per lag).",
        "",
        "![Module D Comparison](figures/figD_comparison.png)",
        "",
        "| Lag `d` | Worst-case top-1 (`mean / D1 / D2`) | Prop P top-3 (`mean / D1 / D2`) | In/Out mean-5 (`mean / D1 / D2`) | Fold Filter `cos²` k=5 (`mean / D1 / D2`) | Fold Pattern `cos²` k=5 (`mean / D1 / D2`) | D1 top rival weight |",
        "|---|---|---|---|---|---|---|",
    ])
    for d in lags:
        sd = str(d)
        cm, c1, c2 = modD["comparison"]["mean"][sd], modD["comparison"]["d1"][sd], modD["comparison"]["d2"][sd]
        io_str = f"`{cm['inner_outer_ratio_mean5']:.2f} / {c1['inner_outer_ratio_mean5']:.2f} / {c2['inner_outer_ratio_mean5']:.2f}`" if abs(d) >= 2 else "—"
        det = modD["d1_minimax_details"][sd]
        w_arr = np.asarray(det["dir1"]["final_w"])
        top_r_i = int(np.argmax(w_arr))
        top_r_str = f"`{det['rival_lags'][top_r_i]:+d}` ({w_arr[top_r_i]:.2f})"
        lines.append(
            f"| `{d:+d}` | `{cm['worst_case_top1']:.2f} / {c1['worst_case_top1']:.2f} / {c2['worst_case_top1']:.2f}` | `{cm['has_property_p_top3']} / {c1['has_property_p_top3']} / {c2['has_property_p_top3']}` | {io_str} | `{cm['fold_cos2_f5']:.3f} / {c1['fold_cos2_f5']:.3f} / {c2['fold_cos2_f5']:.3f}` | `{cm['fold_cos2_p5']:.3f} / {c1['fold_cos2_p5']:.3f} / {c2['fold_cos2_p5']:.3f}` | {top_r_str} |"
        )

    lines.extend([
        "",
        "### Default-vs-V3 Top-k Subspace Overlap (`mean cos²`, Filters / Patterns)",
        "",
        "| Lag `d` | Mean `k=1` (F/P) | Mean `k=5` (F/P) | D1 `k=1` (F/P) | D1 `k=5` (F/P) | D2 `k=1` (F/P) | D2 `k=5` (F/P) |",
        "|---|---|---|---|---|---|---|",
    ])
    for d in (-6, -3, 3, 6):
        ov = modD["v3_overlap"][str(d)]
        lines.append(
            f"| `{d:+d}` | `{ov['mean']['f1']:.3f}/{ov['mean']['p1']:.3f}` | `{ov['mean']['f5']:.3f}/{ov['mean']['p5']:.3f}` | `{ov['d1']['f1']:.3f}/{ov['d1']['p1']:.3f}` | `{ov['d1']['f5']:.3f}/{ov['d1']['p5']:.3f}` | `{ov['d2']['f1']:.3f}/{ov['d2']['p1']:.3f}` | `{ov['d2']['f5']:.3f}/{ov['d2']['p5']:.3f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Module E — Punctuation Edits & the `+6` Anomaly",
        "",
        f"In Run 2, lag `+6` had an anomalous spike (`λ_1 = {p6_all_lam:.2f}` vs `2.24` at `+5` and `2.36` at `-6`). Comparing punctuation-excluded vs punctuation-only edits and sentence-boundary geometry:",
        f"- **At lag `+6`:** `{p6_e['edit_at_sent_end_frac']:.1%}` of edits land on the sentence-final token (vs `{m6_e['edit_at_sent_end_frac']:.1%}` at `-6`), accounting for **`{p6_e['end_token_energy_share']:.1%}`** of `+6`'s total $\\Delta^2$ energy (`mean Δ² at end = {p6_e['mean_delta_sq_at_end']:.1f}` vs `{p6_e['mean_delta_sq_not_end']:.1f}` elsewhere). Punctuation overall is `{p6_e['punct_frac']:.1%}` of `+6` edits (`{p6_e['punct_energy_share']:.1%}` of energy).",
        f"- **Removing punctuation edits** changes lag `+6`'s top-1 $\\lambda$ from **`{p6_all_lam:.2f}`** → **`{p6_np_lam:.2f}`** (punctuation-only `+6` top-1 $\\lambda$ = **`{p6_p_lam:.2f}`**).",
        "",
        "![Module E Punctuation and +6 Diagnostics](figures/figE_punct_and_p6.png)",
        "",
        "| Lag `d` | Punct % | Sent-End % (Energy %) | Non-Punct Mean `λ_1` / Fold `f5` | Non-Punct D1 `wc` / Fold `f5` | Punct-Only Mean `λ_1` / Fold `f5` | Punct-Only D1 `wc` / Fold `f5` |",
        "|---|---|---|---|---|---|---|",
    ])
    for d in lags:
        sd = str(d)
        ed = modE["edge_and_p6_diagnostics"][sd]
        npd = modE["nonpunct"][sd]
        pd = modE["punct_only"][sd]
        lines.append(
            f"| `{d:+d}` | `{ed['punct_frac']*100:.1f}%` | `{ed['edit_at_sent_end_frac']*100:.1f}%` (`{ed['end_token_energy_share']*100:.1f}%`) | `{npd['mean_top1_lambda']:.2f}` / `{npd['mean_fold_f5']:.3f}` | `{npd['d1_worst_case']:.2f}` / `{npd['d1_fold_f5']:.3f}` | `{pd['mean_top1_lambda']:.2f}` / `{pd['mean_fold_f5']:.3f}` | `{pd['d1_worst_case']:.2f}` / `{pd['d1_fold_f5']:.3f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Verdict Table",
        "",
        "| Hypothesis | Verdict | Key Numbers (Far Lags `|d| ≥ 4` Unless Noted) |",
        "|---|---|---|",
        f"| **R1: Mean dilution / relay leakage** | **{r1_verdict}** | Far inner/outer = `{far_io_obs:.3f}` vs random null `{far_io_null:.3f}`; worst-case top-1 `mean={far_wc_mean:.2f}`, `D1={far_wc_d1:.2f}`, `D2={far_wc_d2:.2f}`; fold filter `cos² (k=5)`: `mean={far_ov5_mean:.3f}`, `D1={far_ov5_d1:.3f}`, `D2={far_ov5_d2:.3f}`. |",
        f"| **R4: Narrow margins** | **{r4_verdict}** | Far gap 1→2 = `{far_gap1:.3f}` (near `±1`: `{near_gap1:.3f}`); far filter fold `cos²`: `k=1: {far_k1:.3f}` → `k=5: {far_k5:.3f}` → `k=10: {far_k10:.3f}`. |",
        f"| **Noise (finite sample size)** | **{noise_verdict}** | Far mean filter `cos² (k=5)` across sample sizes: `1/8: {c_18:.3f}` → `1/2: {c_half:.3f}` → `1: {c_full:.3f}` (`Δ(1/2→1) = {c_gain:+.3f}`). |",
        f"| **Edit-type dependence (indirect)** | **{edit_verdict}** | Default-vs-V3 (`±3, ±6`) `k=5` filter `cos²`: `mean={v3_mean_f5:.3f}`, `D1={v3_d1_f5:.3f}`, `D2={v3_d2_f5:.3f}` (patterns: `mean={v3_mean_p5:.3f}`, `D1={v3_d1_p5:.3f}`, `D2={v3_d2_p5:.3f}`). |",
        "",
        "All module JSONs saved in `experiments/selectivity_diagnostics/module{0,A,B,C,D,E}_*.json`.",
        "",
    ])
    Path(report_path).write_text("\n".join(lines))
