"""Part A — Mixed models, 2000-permutation band test H, descriptive R_lex(d), references, and balance checks."""
from pathlib import Path
import time

import numpy as np
import torch

from library.marginal import fit_reml_random_intercept
from experiments.semcor_factorial.partA_semcor import CELL_NAMES, MODE_NAMES

# Cell indicators for (SL, PS, SYN, CL): F = same lemma, S = same synset
CELL_F = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
CELL_S = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
CELL_FS = CELL_F * CELL_S


def _rlex_from_means(m_sl, m_ps, m_syn, m_cl):
    denom = m_sl - m_cl
    return float((m_ps - m_syn) / denom) if abs(denom) > 1e-8 else float("nan")


def _fit_offset_or_ref_model(sim_mat, dlen, dpos, sgen):
    """Fit Sim_ab = mu + alpha*F + beta*S + gamma*(F*S) + c1*|dlen| + c2*|dpos| + c3*same_genre + u_anchor."""
    N_q = sim_mat.shape[0]
    y = sim_mat.reshape(-1)
    ok = np.isfinite(y)
    F = np.tile(CELL_F, N_q)[ok]
    S = np.tile(CELL_S, N_q)[ok]
    FS = np.tile(CELL_FS, N_q)[ok]
    dl = dlen.reshape(-1)[ok].astype(np.float64)
    dp = dpos.reshape(-1)[ok].astype(np.float64)
    sg = sgen.reshape(-1)[ok].astype(np.float64)
    g = np.repeat(np.arange(N_q), 4)[ok]
    X = np.column_stack((np.ones_like(F), F, S, FS, dl, dp, sg))
    cols = ["intercept", "alpha_F", "beta_S", "gamma_FS", "cov_dlen", "cov_dpos", "cov_same_genre"]
    return fit_reml_random_intercept(y[ok], X, g, cols)


def _fit_band_model_and_perm(sim_band, dlen, dpos, sgen, n_perm=2000, seed=0):
    """Fit Sim ~ (F + S + F:S) x band_near + covariates + (1|anchor) & test H: (a_near-a_far)-(b_near-b_far) > 0.
    Exact 2,000-permutation p-value permuting the 4 cell labels independently within each anchor."""
    # sim_band: [N_q, 4, 2] where [:, :, 0]=near, [:, :, 1]=far
    N_q = sim_band.shape[0]
    y_n = sim_band[:, :, 0]
    y_f = sim_band[:, :, 1]

    # Stack 8 rows per anchor: 4 near (band_near=1) + 4 far (band_near=0)
    y_all = np.concatenate((y_n, y_f), axis=1).reshape(-1)
    ok = np.isfinite(y_all)
    F_8 = np.concatenate((CELL_F, CELL_F))
    S_8 = np.concatenate((CELL_S, CELL_S))
    FS_8 = np.concatenate((CELL_FS, CELL_FS))
    B_8 = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64)

    F = np.tile(F_8, N_q)[ok]
    S = np.tile(S_8, N_q)[ok]
    FS = np.tile(FS_8, N_q)[ok]
    B = np.tile(B_8, N_q)[ok]
    dl = np.concatenate((dlen, dlen), axis=1).reshape(-1)[ok].astype(np.float64)
    dp = np.concatenate((dpos, dpos), axis=1).reshape(-1)[ok].astype(np.float64)
    sg = np.concatenate((sgen, sgen), axis=1).reshape(-1)[ok].astype(np.float64)
    g = np.repeat(np.arange(N_q), 8)[ok]

    X = np.column_stack((np.ones_like(F), F, S, FS, B, F * B, S * B, FS * B, dl, dp, sg))
    cols = [
        "intercept", "alpha_far", "beta_far", "gamma_far", "band_near",
        "alpha_near_minus_far", "beta_near_minus_far", "gamma_near_minus_far",
        "cov_dlen", "cov_dpos", "cov_same_genre",
    ]
    mm = fit_reml_random_intercept(y_all[ok], X, g, cols)

    # Extract exact H contrast = coef(F:B) - coef(S:B) and its Wald SE from cov_beta
    h_est, h_se, h_wald_p = float("nan"), float("nan"), float("nan")
    if mm.get("ok"):
        i_a, i_b = 5, 6
        cov = np.asarray(mm["cov_beta"], dtype=np.float64)
        b_a = mm["effects"]["alpha_near_minus_far"]["coef"]
        b_b = mm["effects"]["beta_near_minus_far"]["coef"]
        h_est = float(b_a - b_b)
        h_var = max(1e-18, float(cov[i_a, i_a] + cov[i_b, i_b] - 2.0 * cov[i_a, i_b]))
        h_se = float(np.sqrt(h_var))
        from scipy.stats import norm as normal_dist
        h_wald_p = float(1.0 - normal_dist.cdf(h_est / h_se))  # one-sided H > 0

    # Fast exact within-anchor cell-label permutation test (2,000 permutations) on complete anchors!
    # Notice: for complete anchors (all 4 cells finite in both near and far), the within-anchor difference D = y_near - y_far
    # eliminates u_anchor AND all pair-level covariates (since covariates are identical for near & far of the same pair)!
    # Under (SL, PS, SYN, CL) = (0, 1, 2, 3):
    #   alpha_near - alpha_far = mean(D_PS - D_CL)
    #   beta_near  - beta_far  = mean(D_SYN - D_CL)
    #   => H = (alpha_near - alpha_far) - (beta_near - beta_far) = mean(D_PS - D_SYN)!!
    # Check algebra: (D_PS - D_CL) - (D_SYN - D_CL) == D_PS - D_SYN! Exact, parameter-free, and covariate-free!
    complete = np.all(np.isfinite(y_n) & np.isfinite(y_f), axis=1)
    D = (y_n[complete] - y_f[complete]).astype(np.float64)  # [N_c, 4]
    n_c = len(D)
    obs_H_complete = float((D[:, 1] - D[:, 2]).mean()) if n_c > 0 else float("nan")

    # Also compute full marginal H = (mean(D_SL+D_PS)/2 - mean(D_SYN+D_CL)/2) - (mean(D_SL+D_SYN)/2 - mean(D_PS+D_CL)/2)
    # Wait: that marginal contrast ALSO simplifies identically to mean(D_PS - D_SYN)!!
    # Proof: 0.5*(SL+PS-SYN-CL) - 0.5*(SL+SYN-PS-CL) = 0.5*(2*PS - 2*SYN) = PS - SYN!!
    rng = np.random.default_rng(seed)
    perm_H = np.empty(n_perm, dtype=np.float64)
    # All 24 permutations of (0, 1, 2, 3) -> index (ps_col, syn_col) for each of 24 permutations
    import itertools
    perms24 = np.array(list(itertools.permutations(range(4))), dtype=np.int64)  # [24, 4]
    ps_cols = perms24[:, 1]
    syn_cols = perms24[:, 2]
    if n_c > 0:
        row_idx = np.arange(n_c)
        for p_i in range(n_perm):
            draw = rng.integers(0, 24, size=n_c)
            perm_H[p_i] = float((D[row_idx, ps_cols[draw]] - D[row_idx, syn_cols[draw]]).mean())
        perm_p_one_sided = float((1 + np.sum(perm_H >= obs_H_complete)) / (n_perm + 1))
        perm_p_two_sided = float((1 + np.sum(np.abs(perm_H) >= abs(obs_H_complete))) / (n_perm + 1))
    else:
        perm_p_one_sided = perm_p_two_sided = float("nan")

    # Also fit separate near and far simple models for clear reporting of alpha_near, beta_near, alpha_far, beta_far
    mm_near = _fit_offset_or_ref_model(y_n, dlen, dpos, sgen)
    mm_far = _fit_offset_or_ref_model(y_f, dlen, dpos, sgen)

    return {
        "mixed_model": mm,
        "near_model": mm_near,
        "far_model": mm_far,
        "H_reml_estimate": h_est,
        "H_reml_se": h_se,
        "H_reml_ci95": [float(h_est - 1.95996398454 * h_se), float(h_est + 1.95996398454 * h_se)],
        "H_reml_wald_p_one_sided": h_wald_p,
        "H_complete_anchors_n": int(n_c),
        "H_complete_anchors_obs": obs_H_complete,
        "perm_n": int(n_perm),
        "perm_p_one_sided": perm_p_one_sided,
        "perm_p_two_sided": perm_p_two_sided,
    }


def run_partA_analysis(sims_path, cfg):
    """Run all Part A statistical analyses (per-offset, bands + 2000 perms, descriptive R_lex, references, balance)."""
    t0 = time.monotonic()
    data = torch.load(sims_path, map_location="cpu", weights_only=False)
    lags = list(data["lags"])
    n_perm = int(cfg.partA.n_permutations)
    n_boot = int(cfg.partA.bootstrap_resamples)
    seed = int(cfg.seed) + 300

    dlen = data["cov_dlen"]
    dpos = data["cov_dpos"]
    sgen = data["cov_same_genre"]
    ssurf = data["cov_same_surf"]
    jacc = data["bal_jaccard"]
    ocos = data["bal_other_cos"]
    occ_meta = data["occ_meta"]
    quads = data["quads"]
    N_q = len(quads)

    # 5. Balance check across the 4 cells
    avail_l = np.array([[occ_meta[q[c]]["n_avail_left"] for c in CELL_NAMES] for q in quads], dtype=np.float64)
    avail_r = np.array([[occ_meta[q[c]]["n_avail_right"] for c in CELL_NAMES] for q in quads], dtype=np.float64)
    balance = {}
    for ci, cname in enumerate(CELL_NAMES):
        balance[cname] = {
            "dlen_mean": float(dlen[:, ci].mean()),
            "dpos_mean": float(dpos[:, ci].mean()),
            "same_genre_frac": float(sgen[:, ci].mean()),
            "same_surface_frac": float(ssurf[:, ci].mean()),
            "n_avail_left_mean": float(avail_l[:, ci].mean()),
            "n_avail_right_mean": float(avail_r[:, ci].mean()),
            "target_free_lemma_jaccard_mean": float(jacc[:, ci].mean()),
            "target_free_nontarget_vis_cos_mean": float(ocos[:, ci].mean()),
        }

    # Helper to analyze one metric (primary p-bar Fisher cosine OR secondary Euclidean cosine)
    def _analyze_metric(sim_lag, sim_band, sim_ref, metric_tag):
        res = {"modes": {}, "references": {}}

        # 4. Reference representations at target slot (visible): 0=ell_all, 1=near_removed, 2=far_removed
        ref_names = ("ell_all", "near_removed", "far_removed")
        for r_i, rname in enumerate(ref_names):
            sm = sim_ref[:, :, r_i]
            mm = _fit_offset_or_ref_model(sm, dlen, dpos, sgen)
            means = {c: float(np.nanmean(sm[:, ci])) for ci, c in enumerate(CELL_NAMES)}
            res["references"][rname] = {
                "cell_means": means,
                "R_lex": _rlex_from_means(means["SL"], means["PS"], means["SYN"], means["CL"]),
                "mixed_model": mm,
            }

        # Paired anchor bootstrap comparing drop in form effect vs sense effect when removing near
        # Under complete anchors: alpha = PS - CL, beta = SYN - CL; change_alpha - change_beta = (alpha_rem - alpha_all) - (beta_rem - beta_all)
        rng_b = np.random.default_rng(seed + (1 if metric_tag == "fisher" else 2))
        s_all, s_nrem, s_frem = sim_ref[:, :, 0], sim_ref[:, :, 1], sim_ref[:, :, 2]
        ok_r = np.all(np.isfinite(s_all) & np.isfinite(s_nrem) & np.isfinite(s_frem), axis=1)
        a_all_v = (s_all[ok_r, 1] - s_all[ok_r, 3])
        b_all_v = (s_all[ok_r, 2] - s_all[ok_r, 3])
        a_nr_v = (s_nrem[ok_r, 1] - s_nrem[ok_r, 3])
        b_nr_v = (s_nrem[ok_r, 2] - s_nrem[ok_r, 3])
        da_nr = a_nr_v - a_all_v
        db_nr = b_nr_v - b_all_v
        n_ok = int(ok_r.sum())
        bidx = rng_b.integers(0, n_ok, size=(n_boot, n_ok))
        b_da = da_nr[bidx].mean(axis=1)
        b_db = db_nr[bidx].mean(axis=1)
        b_diff = (b_da - b_db)  # negative => near removal reduces alpha MORE than beta!
        res["references"]["near_removal_effect_change"] = {
            "delta_alpha_mean": float(da_nr.mean()),
            "delta_alpha_ci95": [float(np.percentile(b_da, 2.5)), float(np.percentile(b_da, 97.5))],
            "delta_beta_mean": float(db_nr.mean()),
            "delta_beta_ci95": [float(np.percentile(b_db, 2.5)), float(np.percentile(b_db, 97.5))],
            "delta_alpha_minus_delta_beta_mean": float((da_nr - db_nr).mean()),
            "delta_alpha_minus_delta_beta_ci95": [float(np.percentile(b_diff, 2.5)), float(np.percentile(b_diff, 97.5))],
        }

        # 1-3. Per mode: per-offset models + descriptive cell means & R_lex(d) + band model & 2000 perms
        for m_i, mname in enumerate(MODE_NAMES):
            by_lag = {}
            for l_i, d in enumerate(lags):
                sm = sim_lag[:, :, m_i, l_i]
                mm = _fit_offset_or_ref_model(sm, dlen, dpos, sgen)
                means = {c: float(np.nanmean(sm[:, ci])) for ci, c in enumerate(CELL_NAMES)}
                by_lag[str(d)] = {
                    "n_pairs_per_cell": {c: int(np.isfinite(sm[:, ci]).sum()) for ci, c in enumerate(CELL_NAMES)},
                    "cell_means": means,
                    "R_lex": _rlex_from_means(means["SL"], means["PS"], means["SYN"], means["CL"]),
                    "mixed_model": mm,
                }
            band_res = _fit_band_model_and_perm(sim_band[:, :, m_i, :], dlen, dpos, sgen, n_perm=n_perm, seed=seed + 10 * m_i)
            band_means = {
                "near": {c: float(np.nanmean(sim_band[:, ci, m_i, 0])) for ci, c in enumerate(CELL_NAMES)},
                "far": {c: float(np.nanmean(sim_band[:, ci, m_i, 1])) for ci, c in enumerate(CELL_NAMES)},
            }
            band_means["near"]["R_lex"] = _rlex_from_means(*(band_means["near"][c] for c in CELL_NAMES))
            band_means["far"]["R_lex"] = _rlex_from_means(*(band_means["far"][c] for c in CELL_NAMES))
            res["modes"][mname] = {
                "by_lag": by_lag,
                "band_cell_means": band_means,
                "band_test_H": band_res,
            }
        return res

    out = {
        "n_quadruplets": N_q,
        "lags": lags,
        "extract_summary": data["extract_summary"],
        "balance_check": balance,
        "primary_pbar_fisher": _analyze_metric(data["sim_F_lag"], data["sim_F_band"], data["sim_F_ref"], "fisher"),
        "secondary_euclidean": _analyze_metric(data["sim_E_lag"], data["sim_E_band"], data["sim_E_ref"], "euclid"),
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    return out
