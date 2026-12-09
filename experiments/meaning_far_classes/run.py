"""Experiment 1 (meaning_far_classes): Partition ARI (Part 1a) & meaning share vs cutoff (Part 1b)."""
from collections import Counter
from pathlib import Path
import random
import time

from forge import run, start_run
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from sklearn.metrics import adjusted_rand_score
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import (
    bootstrap_ci,
    cluster_average_linkage,
    cluster_single_linkage_threshold,
    eligible_slot_mask,
    eval_masked_slots_for_candidates,
    far_slot_indices,
    get_candidates,
    js_divergence_matrix,
    kl_div_single,
    near_slot_indices,
    null_ari_same_sizes,
    verify_partition_refines,
)
from library.io import absolute
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
    run_batched_support,
    support_probs_and_logp_vec,
)
from library.runtime import configure

FUNC_POS_PREFIXES = ("DT", "IN", "CC", "TO", "PRP", "MD", "WDT", "WP", "WRB", "EX", "RP", "PDT")
CONTENT_POS_PREFIXES = ("NN", "VB", "JJ", "RB")


def sample_semcor_targets(tokenizer, cand_mask, nltk_dir, cfg):
    """Sample SemCor sentences (20-45 words), ~75% content / ~25% function targets with >=2 far slots per side."""
    import nltk
    from nltk.corpus import semcor

    npath = str(nltk_dir)
    if npath not in nltk.data.path:
        nltk.data.path.insert(0, npath)
    semcor.ensure_loaded()

    ec = cfg.exp1
    min_w, max_w = int(ec.min_words), int(ec.max_words)
    max_len = int(cfg.encoder.max_length)
    cand_cpu = cand_mask.detach().cpu().numpy()
    rng = random.Random(int(cfg.seed) + 11)

    excl_totals = Counter()
    total_tokens_scanned = 0
    content_pool, func_pool = [], []
    seen_sent = set()

    for fid in semcor.fileids():
        pos_sents = semcor.tagged_sents(fid, tag="pos")
        for s_idx, sent in enumerate(pos_sents):
            words, pos_tags = [], []
            for part in sent:
                leaves = part.leaves() if isinstance(part, nltk.Tree) else list(part)
                ptag = str(part.label()) if isinstance(part, nltk.Tree) else "UNK"
                for lv in leaves:
                    words.append(lv)
                    pos_tags.append(ptag)
            W = len(words)
            if W < min_w or W > max_w:
                continue
            key = tuple(words)
            if key in seen_sent:
                continue
            seen_sent.add(key)

            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"]
            if len(ids) > max_len:
                continue
            wids = enc.word_ids()
            wps = [[] for _ in range(W)]
            for p, wi in enumerate(wids):
                if wi is not None:
                    wps[wi].append(p)

            elig, ex = eligible_slot_mask(words, wps, ids, cand_cpu)
            total_tokens_scanned += W
            for k, v in ex.items():
                excl_totals[k] += v

            # Check every eligible position for >=2 far slots on EACH side under ALL 3 parametrisations
            sent_c, sent_f = [], []
            for wi in range(W):
                if not elig[wi]:
                    continue
                ok_all = True
                for param in ("absolute", "relative", "farthest"):
                    fs = far_slot_indices(elig, wi, param, c=int(ec.default_c), rho=float(ec.default_rho), f=int(ec.default_f))
                    n_l = sum(1 for k in fs if k < wi)
                    n_r = sum(1 for k in fs if k > wi)
                    if n_l < 2 or n_r < 2:
                        ok_all = False
                        break
                if not ok_all:
                    continue
                ptag = pos_tags[wi]
                if ptag.startswith(CONTENT_POS_PREFIXES):
                    grp = "content"
                elif ptag.startswith(FUNC_POS_PREFIXES):
                    grp = "function"
                else:
                    continue
                rec = {
                    "target_id": f"{Path(fid).stem}:{s_idx}:{wi}",
                    "file_id": Path(fid).stem,
                    "words": words, "ids": ids, "word_pieces": wps, "elig": elig.tolist(),
                    "sent_len": W, "target_wi": wi, "target_wp": wps[wi][0],
                    "orig_tid": int(ids[wps[wi][0]]), "word": words[wi],
                    "pos_tag": ptag, "pos_group": grp,
                }
                (sent_c if grp == "content" else sent_f).append(rec)
            # At most 1 candidate per sentence (preserve sentence independence)
            if sent_c:
                content_pool.append(rng.choice(sent_c))
            if sent_f:
                func_pool.append(rng.choice(sent_f))

    rng.shuffle(content_pool)
    rng.shuffle(func_pool)
    # Build interleaved ~75% content / ~25% function target stream without reusing sentences
    used_keys = set()
    targets = []
    ic = ifu = 0
    max_n = int(ec.max_targets)
    while len(targets) < max_n:
        want_func = (len(targets) % 4 == 3)
        picked = None
        if want_func:
            while ifu < len(func_pool):
                r = func_pool[ifu]; ifu += 1
                k = tuple(r["words"])
                if k not in used_keys:
                    used_keys.add(k); picked = r; break
        if picked is None:
            while ic < len(content_pool):
                r = content_pool[ic]; ic += 1
                k = tuple(r["words"])
                if k not in used_keys:
                    used_keys.add(k); picked = r; break
        if picked is None:
            break
        targets.append(picked)

    pool_info = {
        "total_tokens_scanned": total_tokens_scanned,
        "exclusion_counts": dict(excl_totals),
        "exclusion_rates": {k: float(v / max(1, total_tokens_scanned)) for k, v in excl_totals.items()},
        "content_pool_avail": len(content_pool),
        "function_pool_avail": len(func_pool),
    }
    return targets, pool_info


@torch.no_grad()
def process_target_1a_1b(rec, bert_mlm, head_s, cand_mask, mask_id, cfg, rng_np, do_identity_check=False):
    """Run Part 1a (ARI partitions across 3 cutoffs & m grid) and Part 1b (meaning share vs c=3..8) for one target."""
    device = cfg.runtime.device
    ec = cfg.exp1
    bsz = int(cfg.runtime.batch_size)
    K = int(ec.k_candidates)
    min_q = float(ec.min_q)
    k_j = int(ec.k_j_fillers)
    m_grid = [int(x) for x in ec.m_grid]
    c_grid = [int(x) for x in ec.c_grid]
    tau_mults = [float(x) for x in ec.tau_mults]

    base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = rec["target_wi"]
    fwp = rec["target_wp"]
    orig_tid = rec["orig_tid"]
    wps = rec["word_pieces"]
    elig = np.array(rec["elig"], dtype=bool)
    W = rec["sent_len"]

    # ---------------- Part 1a: no readout ----------------
    cands_1a, q_1a, n_before_1a, qmass_1a = get_candidates(
        bert_mlm, base, fwp, orig_tid, cand_mask, mask_id, K, min_q=min_q,
    )
    C1a = len(cands_1a)
    all_elig_k = [k for k in range(W) if elig[k] and k != twi]
    all_k_wps = [wps[k][0] for k in all_elig_k]
    probs_1a = eval_masked_slots_for_candidates(bert_mlm, base, fwp, cands_1a, all_k_wps, head_s, mask_id, bsz)  # [C, R, M]

    # Per-slot pairwise JS matrix [C, C]
    js_by_k = {}
    for idx_k, k in enumerate(all_elig_k):
        js_by_k[k] = js_divergence_matrix(probs_1a[:, idx_k, :]).cpu().numpy()

    def _sum_js(slot_list):
        D = np.zeros((C1a, C1a), dtype=np.float64)
        for k in slot_list:
            D += js_by_k[k]
        return D

    nearL_slots = [k for k in all_elig_k if 1 <= (twi - k) <= 3]
    nearR_slots = [k for k in all_elig_k if 1 <= (k - twi) <= 3]
    D_nearL = _sum_js(nearL_slots) if nearL_slots else None
    D_nearR = _sum_js(nearR_slots) if nearR_slots else None

    res_1a = {"n_cands": C1a, "n_before_drop": n_before_1a, "qmass_topK": qmass_1a, "by_param": {}, "nearL_vs_nearR": {}}
    if D_nearL is not None and D_nearR is not None and C1a >= 3:
        for m in m_grid:
            lnL = cluster_average_linkage(D_nearL, m)
            lnR = cluster_average_linkage(D_nearR, m)
            nnull = null_ari_same_sizes(lnL, lnR, n_null=int(ec.n_null_ari), rng=rng_np)
            res_1a["nearL_vs_nearR"][str(m)] = {
                "ari": float(adjusted_rand_score(lnL, lnR)),
                "null_mean": float(nnull.mean()), "null_p95": float(np.percentile(nnull, 95)),
            }

    for param in ("absolute", "relative", "farthest"):
        fslots = far_slot_indices(elig, twi, param, c=int(ec.default_c), rho=float(ec.default_rho), f=int(ec.default_f))
        farL = [k for k in fslots if k < twi]
        farR = [k for k in fslots if k > twi]
        farOdd = [k for k in fslots if abs(k - twi) % 2 == 1]
        farEven = [k for k in fslots if abs(k - twi) % 2 == 0]
        D_fL = _sum_js(farL); D_fR = _sum_js(farR)
        D_fO = _sum_js(farOdd) if farOdd else None
        D_fE = _sum_js(farEven) if farEven else None
        p_out = {}
        for m in m_grid:
            if C1a < 3:
                continue
            lfL = cluster_average_linkage(D_fL, m)
            lfR = cluster_average_linkage(D_fR, m)
            null_lr = null_ari_same_sizes(lfL, lfR, n_null=int(ec.n_null_ari), rng=rng_np)
            entry = {
                "farL_vs_farR": float(adjusted_rand_score(lfL, lfR)),
                "null_farLR_mean": float(null_lr.mean()),
                "null_farLR_p95": float(np.percentile(null_lr, 95)),
            }
            if D_fO is not None and D_fE is not None:
                lfO = cluster_average_linkage(D_fO, m)
                lfE = cluster_average_linkage(D_fE, m)
                null_oe = null_ari_same_sizes(lfO, lfE, n_null=int(ec.n_null_ari), rng=rng_np)
                entry["farOdd_vs_farEven"] = float(adjusted_rand_score(lfO, lfE))
                entry["null_farOE_mean"] = float(null_oe.mean())
                entry["null_farOE_p95"] = float(np.percentile(null_oe, 95))
            if D_nearR is not None:
                lnR = cluster_average_linkage(D_nearR, m)
                entry["farL_vs_nearR"] = float(adjusted_rand_score(lfL, lnR))
            if D_nearL is not None:
                lnL = cluster_average_linkage(D_nearL, m)
                entry["farR_vs_nearL"] = float(adjusted_rand_score(lfR, lnL))
            p_out[str(m)] = entry
        res_1a["by_param"][param] = p_out

    # ---------------- Part 1b: meaning share vs cutoff with j marginalised ----------------
    readout_js = [twi + off for off in (-2, -1, 1, 2) if 0 <= twi + off < W and elig[twi + off]]
    res_1b_entries = []
    nesting_violations = 0
    monotone_violations = 0
    max_identity_err = 0.0

    for j in readout_js:
        j_wp = wps[j][0]
        orig_j = int(base[j_wp].item())
        # Candidate set for i with BOTH i and j masked (strict hard rule for averaging distribution q)
        cands_i, q_i, n_bef_b, _ = get_candidates(
            bert_mlm, base, fwp, orig_tid, cand_mask, mask_id, K, min_q=min_q, mask_extra_wps=(j_wp,),
        )
        Ci = len(cands_i)
        if Ci < 2:
            continue

        # Readout p(Y_j | X_i = x', rest) with j masked
        p_j_given_i = eval_masked_slots_for_candidates(bert_mlm, base, fwp, cands_i, [j_wp], head_s, mask_id, bsz)[:, 0, :]  # [Ci, M]
        p_0 = (q_i[:, None] * p_j_given_i).sum(dim=0)  # [M]
        I_full = float((q_i * kl_div_single(p_j_given_i, p_0[None, :])).sum().item())
        if I_full <= 1e-12:
            continue

        # Eligible far slots k with |k - i| >= 3 and k != j
        far_c3 = [k for k in all_elig_k if abs(k - twi) >= 3 and k != j]
        if not far_c3:
            continue

        # For each far slot k, compute fillers of j from q(X_j | j and k masked), top-8 + orig
        # Batch all (k) proposal passes at once!
        n_fk = len(far_c3)
        prop_jk = base[None].expand(n_fk, L).clone()
        k_wps_t = torch.tensor([wps[k][0] for k in far_c3], dtype=torch.long, device=device)
        prop_jk[:, j_wp] = mask_id
        prop_jk[torch.arange(n_fk, device=device), k_wps_t] = mask_id
        # Full-vocab logits at j_wp for all far slots k
        from library.marginal import bert_full_vocab_logits
        lj_k = bert_full_vocab_logits(
            bert_mlm, prop_jk, torch.ones(n_fk, L, dtype=torch.bool, device=device),
            torch.arange(n_fk, device=device), torch.full((n_fk,), j_wp, dtype=torch.long, device=device),
        )
        qj_k = lj_k.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)  # [n_fk, V]

        # Build ONE combined filled batch across all (k, x'_i, x'_j) with k masked!
        rows_list, pt_list, meta_k = [], [], []
        cur_row = 0
        for ki, k in enumerate(far_c3):
            k_wp = wps[k][0]
            fj = qj_k[ki].topk(k_j).indices.tolist()
            if orig_j not in fj:
                fj.append(orig_j)
            fj_t = torch.tensor(fj, dtype=torch.long, device=device)
            wj_t = qj_k[ki, fj_t] / qj_k[ki, fj_t].sum().clamp_min(1e-30)  # [Fj]
            Fj = len(fj)
            # Ci * Fj rows
            blk = base[None].expand(Ci * Fj, L).clone()
            blk[:, k_wp] = mask_id
            blk[:, fwp] = cands_i.repeat_interleave(Fj)
            blk[:, j_wp] = fj_t.repeat(Ci)
            rows_list.append(blk)
            pt_list.extend([k_wp] * (Ci * Fj))
            meta_k.append((k, cur_row, Ci, Fj, wj_t))
            cur_row += Ci * Fj

        all_rows = torch.cat(rows_list, dim=0)
        ls_all = run_batched_support(bert_mlm, all_rows, list(range(cur_row)), pt_list, head_s, bsz)
        p_all_k, _ = support_probs_and_logp_vec(ls_all, torch.full((cur_row,), -1, dtype=torch.long, device=device))

        js_k_marg = {}
        for k, r0, ci_n, fj_n, wj_t in meta_k:
            pk_blk = p_all_k[r0:r0 + ci_n * fj_n].view(ci_n, fj_n, -1)
            pk_marg = (wj_t[None, :, None] * pk_blk).sum(dim=1)  # [Ci, M]
            js_k_marg[k] = js_divergence_matrix(pk_marg).cpu().numpy()

        # Median off-diagonal D_{c=3} defines tau grid
        D_c3 = np.zeros((Ci, Ci), dtype=np.float64)
        for k in far_c3:
            D_c3 += js_k_marg[k]
        triu = D_c3[np.triu_indices(Ci, k=1)]
        med_c3 = float(np.median(triu)) if len(triu) > 0 else 1e-6
        med_c3 = max(med_c3, 1e-12)

        def _share_for_partition(labels, check_id=False):
            nonlocal max_identity_err
            I_T = 0.0
            log_p0 = p_0.clamp_min(1e-30).log()
            for cid in np.unique(labels):
                mem = torch.tensor(np.where(labels == cid)[0], dtype=torch.long, device=device)
                qc = q_i[mem]
                q_C = float(qc.sum().item())
                w_C = qc / qc.sum().clamp_min(1e-30)
                p_C = (w_C[:, None] * p_j_given_i[mem]).sum(dim=0)
                I_T += q_C * float(kl_div_single(p_C, p_0).item())
                if check_id:
                    log_pC = p_C.clamp_min(1e-30).log()
                    for idx_m in mem.tolist():
                        log_px = p_j_given_i[idx_m].clamp_min(1e-30).log()
                        lhs = log_px - log_p0
                        rhs = (log_pC - log_p0) + (log_px - log_pC)
                        err = float((lhs - rhs).abs().max().item())
                        if err > max_identity_err:
                            max_identity_err = err
            return float(I_T / I_full)

        shares_by_tau = {}
        for tm in tau_mults:
            tau = tm * med_c3
            prev_labs, prev_sh = None, None
            c_shares = {}
            for c_val in c_grid:
                f_c = [k for k in far_c3 if abs(k - twi) >= c_val]
                Dc = np.zeros((Ci, Ci), dtype=np.float64)
                for k in f_c:
                    Dc += js_k_marg[k]
                labs = cluster_single_linkage_threshold(Dc, tau)
                if prev_labs is not None and not verify_partition_refines(prev_labs, labs):
                    nesting_violations += 1
                sh = _share_for_partition(labs, check_id=(do_identity_check and tm == 1.0 and c_val == 4))
                if prev_sh is not None and sh > prev_sh + 1e-12:
                    monotone_violations += 1
                c_shares[str(c_val)] = sh
                prev_labs, prev_sh = labs, sh

            # Relative & farthest parametrisations at same tau
            rel_k = [k for k in far_c3 if k in set(far_slot_indices(elig, twi, "relative", rho=float(ec.default_rho), exclude=(j,)))]
            far_k = [k for k in far_c3 if k in set(far_slot_indices(elig, twi, "farthest", f=int(ec.default_f), exclude=(j,)))]
            D_rel = np.zeros((Ci, Ci), dtype=np.float64)
            for k in rel_k: D_rel += js_k_marg[k]
            D_far = np.zeros((Ci, Ci), dtype=np.float64)
            for k in far_k: D_far += js_k_marg[k]
            shares_by_tau[str(tm)] = {
                "by_c": c_shares,
                "relative": _share_for_partition(cluster_single_linkage_threshold(D_rel, tau)),
                "farthest": _share_for_partition(cluster_single_linkage_threshold(D_far, tau)),
            }

        res_1b_entries.append({
            "offset": int(j - twi), "I_full": I_full, "n_cands": Ci, "n_before_drop": n_bef_b,
            "shares_by_tau": shares_by_tau,
        })

    return {
        "target_id": rec["target_id"], "pos_group": rec["pos_group"], "pos_tag": rec["pos_tag"],
        "sent_len": W, "part1a": res_1a, "part1b": res_1b_entries,
        "nesting_violations": nesting_violations, "monotone_violations": monotone_violations,
        "max_identity_err": max_identity_err,
    }


def summarize_and_report(records, pool_info, pilot_info, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    m_grid = ["2", "3", "4", "6"]
    c_grid = ["3", "4", "5", "6", "7", "8"]
    tau_mults = ["0.5", "1.0", "2.0"]
    n_boot = meta["n_bootstrap"]

    def _slice(recs):
        # Part 1a aggregation
        a_out = {"n_targets": len(recs), "nearL_vs_nearR": {}, "by_param": {}}
        for m in m_grid:
            vals = [r["part1a"]["nearL_vs_nearR"][m]["ari"] for r in recs if m in r["part1a"]["nearL_vs_nearR"]]
            nm = [r["part1a"]["nearL_vs_nearR"][m]["null_mean"] for r in recs if m in r["part1a"]["nearL_vs_nearR"]]
            np95 = [r["part1a"]["nearL_vs_nearR"][m]["null_p95"] for r in recs if m in r["part1a"]["nearL_vs_nearR"]]
            a_out["nearL_vs_nearR"][m] = {
                "ari": bootstrap_ci(vals, n_boot, seed=10 + int(m)),
                "null_mean": float(np.mean(nm)) if nm else float("nan"),
                "null_p95": float(np.mean(np95)) if np95 else float("nan"),
            }
        for param in ("absolute", "relative", "farthest"):
            p_res = {}
            for m in m_grid:
                e = {}
                for key in ("farL_vs_farR", "farOdd_vs_farEven", "farL_vs_nearR", "farR_vs_nearL"):
                    vs = [r["part1a"]["by_param"][param][m][key] for r in recs if m in r["part1a"]["by_param"][param] and key in r["part1a"]["by_param"][param][m]]
                    e[key] = bootstrap_ci(vs, n_boot, seed=100 + int(m))
                for nk in ("null_farLR_mean", "null_farLR_p95", "null_farOE_mean", "null_farOE_p95"):
                    vs = [r["part1a"]["by_param"][param][m][nk] for r in recs if m in r["part1a"]["by_param"][param] and nk in r["part1a"]["by_param"][param][m]]
                    e[nk] = float(np.mean(vs)) if vs else float("nan")
                p_res[m] = e
            a_out["by_param"][param] = p_res

        # Part 1b aggregation (average over readouts j within each target first, then target bootstrap!)
        b_out = {}
        for tm in tau_mults:
            t_res = {"by_c": {}, "relative": None, "farthest": None}
            for cv in c_grid:
                per_t = [np.mean([x["shares_by_tau"][tm]["by_c"][cv] for x in r["part1b"]]) for r in recs if r["part1b"]]
                t_res["by_c"][cv] = bootstrap_ci(per_t, n_boot, seed=200 + int(cv))
            for pk in ("relative", "farthest"):
                per_t = [np.mean([x["shares_by_tau"][tm][pk] for x in r["part1b"]]) for r in recs if r["part1b"]]
                t_res[pk] = bootstrap_ci(per_t, n_boot, seed=300)
            # Plateau check: change < 0.05 across 3 consecutive values of c
            pts = [t_res["by_c"][cv]["point"] for cv in c_grid]
            plateaus = []
            for i in range(len(c_grid) - 2):
                span = max(pts[i:i + 3]) - min(pts[i:i + 3])
                if span < 0.05:
                    plateaus.append({"window": c_grid[i:i + 3], "change": float(span)})
            t_res["plateau_found"] = len(plateaus) > 0
            t_res["plateau_windows"] = plateaus
            b_out[tm] = t_res
        return {"part1a": a_out, "part1b": b_out}

    summary = {
        "meta": meta, "pool_info": pool_info, "pilot_info": pilot_info,
        "cands_remaining_1a": {
            "mean": float(np.mean([r["part1a"]["n_cands"] for r in records])),
            "median": float(np.median([r["part1a"]["n_cands"] for r in records])),
            "p25": float(np.percentile([r["part1a"]["n_cands"] for r in records], 25)),
            "p75": float(np.percentile([r["part1a"]["n_cands"] for r in records], 75)),
        },
        "nesting_violations_total": int(sum(r["nesting_violations"] for r in records)),
        "monotone_violations_total": int(sum(r["monotone_violations"] for r in records)),
        "identity_check_max_err": float(max(r["max_identity_err"] for r in records)),
        "overall": _slice(records),
        "content": _slice([r for r in records if r["pos_group"] == "content"]),
        "function": _slice([r for r in records if r["pos_group"] == "function"]),
    }

    # Figures
    # Fig 1: ARI vs m across parametrisations (content vs function)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    ms = [2, 3, 4, 6]
    for ax, param in zip(axes, ("absolute", "relative", "farthest")):
        for grp, col, ls in (("content", "#1f77b4", "-"), ("function", "#d62728", "--")):
            lr = [summary[grp]["part1a"]["by_param"][param][str(m)]["farL_vs_farR"]["point"] for m in ms]
            oe = [summary[grp]["part1a"]["by_param"][param][str(m)]["farOdd_vs_farEven"]["point"] for m in ms]
            ax.plot(ms, lr, "o" + ls, color=col, label=f"{grp} farL-farR")
            ax.plot(ms, oe, "s" + ls, color=col, alpha=0.55, label=f"{grp} odd-even")
        nl = [summary["overall"]["part1a"]["by_param"][param][str(m)]["null_farLR_mean"] for m in ms]
        ax.plot(ms, nl, "k:", lw=1.2, label="null mean")
        ax.set_title(f"1a ARI ({param})"); ax.set_xlabel("m clusters"); ax.set_ylabel("ARI")
        ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_part1a_ari.png", dpi=150); plt.close(fig)

    # Fig 2: Part 1b meaning share vs cutoff c = 3..8 by tau and POS group
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    cs = [3, 4, 5, 6, 7, 8]
    for ax, tm in zip(axes, tau_mults):
        for grp, col, lbl in (("overall", "#222", "Overall"), ("content", "#1f77b4", "Content"), ("function", "#d62728", "Function")):
            ys = [summary[grp]["part1b"][tm]["by_c"][str(c)]["point"] for c in cs]
            lo = [summary[grp]["part1b"][tm]["by_c"][str(c)]["ci_low"] for c in cs]
            hi = [summary[grp]["part1b"][tm]["by_c"][str(c)]["ci_high"] for c in cs]
            ax.plot(cs, ys, "o-", color=col, label=lbl)
            ax.fill_between(cs, lo, hi, color=col, alpha=0.14)
        ax.set_title(f"1b Meaning Share (tau = {tm}x med_c3)")
        ax.set_xlabel("Absolute cutoff c"); ax.set_ylabel("Meaning share I_T / I")
        ax.set_ylim(0.0, 1.02); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_part1b_share_vs_c.png", dpi=150); plt.close(fig)

    # Report
    ex = pool_info["exclusion_counts"]
    cr = summary["cands_remaining_1a"]
    lines = [
        "# Experiment 1: `meaning_far_classes`",
        "",
        "## Setup & Common Conventions",
        f"- **Model & precision:** `bert-base-cased`, `fp16` forward passes, `float64` algebra.",
        f"- **Support `S` (identical to `semcor_factorial`):** 6,000 token IDs from `{meta['source_run']}/support_and_basis.pt`; MLM decoder `(E_S, b_S)` sliced to `S`, softmax over all 6,000 tokens at the masked readout position.",
        f"- **Slot exclusions (across {pool_info['total_tokens_scanned']} scanned SemCor tokens):** multi-WP={ex.get('multi_wp', 0)} ({pool_info['exclusion_rates'].get('multi_wp', 0)*100:.1f}%), punctuation={ex.get('punctuation', 0)} ({pool_info['exclusion_rates'].get('punctuation', 0)*100:.1f}%), last-before-SEP={ex.get('last_before_sep', 0)} ({pool_info['exclusion_rates'].get('last_before_sep', 0)*100:.1f}%).",
        f"- **Sample & runtime:** `N = {len(records)}` targets ({summary['content']['part1a']['n_targets']} content, {summary['function']['part1a']['n_targets']} function), `K = 32` (remaining after `q < 0.005` drop: mean={cr['mean']:.2f}, median={cr['median']:.1f}, IQR={cr['p25']:.1f}–{cr['p75']:.1f}). Pilot: {pilot_info['n_pilot']} targets in {pilot_info['pilot_sec']:.1f}s ({pilot_info['sec_per_target']:.2f}s/target); actual runtime = {meta['elapsed_seconds']/60:.1f} min.",
        f"- **Verification checks:** single-linkage nesting violations = **{summary['nesting_violations_total']}**; share monotonicity violations = **{summary['monotone_violations_total']}**; 20-target additive identity max error = **`{summary['identity_check_max_err']:.3e}`** (threshold `< 1e-9`).",
        "",
        "## Verdict (Numerical)",
        "### Part 1a: `farL vs farR` and `farOdd vs farEven` ARI vs Size-Matched Null (Overall / Content / Function)",
        "",
        "| Parametrisation | `m` | Overall `farL-farR` [95% CI] (null mean / p95) | Overall `odd-even` [95% CI] | Content `farL-farR` | Function `farL-farR` |",
        "|---|---|---|---|---|---|",
    ]
    for param in ("absolute", "relative", "farthest"):
        for m in m_grid:
            ov = summary["overall"]["part1a"]["by_param"][param][m]
            ct = summary["content"]["part1a"]["by_param"][param][m]
            fn = summary["function"]["part1a"]["by_param"][param][m]
            lr, oe = ov["farL_vs_farR"], ov["farOdd_vs_farEven"]
            lines.append(
                f"| `{param}` | {m} | {lr['point']:.4f} [{lr['ci_low']:.4f}, {lr['ci_high']:.4f}] ({ov['null_farLR_mean']:.4f} / {ov['null_farLR_p95']:.4f}) "
                f"| {oe['point']:.4f} [{oe['ci_low']:.4f}, {oe['ci_high']:.4f}] "
                f"| {ct['farL_vs_farR']['point']:.4f} [{ct['farL_vs_farR']['ci_low']:.4f}, {ct['farL_vs_farR']['ci_high']:.4f}] "
                f"| {fn['farL_vs_farR']['point']:.4f} [{fn['farL_vs_farR']['ci_low']:.4f}, {fn['farL_vs_farR']['ci_high']:.4f}] |"
            )

    lines += [
        "",
        "Reference `nearL vs nearR` and cross `far vs near` ARIs (Overall, `absolute` cutoff):",
        "",
        "| `m` | `nearL-nearR` [95% CI] (null) | `farL-nearR` [95% CI] | `farR-nearL` [95% CI] |",
        "|---|---|---|---|",
    ]
    for m in m_grid:
        nr = summary["overall"]["part1a"]["nearL_vs_nearR"][m]
        ab = summary["overall"]["part1a"]["by_param"]["absolute"][m]
        lines.append(
            f"| {m} | {nr['ari']['point']:.4f} [{nr['ari']['ci_low']:.4f}, {nr['ari']['ci_high']:.4f}] ({nr['null_mean']:.4f}) "
            f"| {ab['farL_vs_nearR']['point']:.4f} [{ab['farL_vs_nearR']['ci_low']:.4f}, {ab['farL_vs_nearR']['ci_high']:.4f}] "
            f"| {ab['farR_vs_nearL']['point']:.4f} [{ab['farR_vs_nearL']['ci_low']:.4f}, {ab['farR_vs_nearL']['ci_high']:.4f}] |"
        )

    lines += [
        "",
        "![Part 1a ARI](figures/fig1_part1a_ari.png)",
        "",
        "### Part 1b: Meaning Share `I_T / I` vs Cutoff `c = 3..8` & Plateau Check (`Δ < 0.05` over 3 consecutive `c`)",
        "![Part 1b Share](figures/fig2_part1b_share_vs_c.png)",
        "",
        "| Group | `τ` mult | `c=3` | `c=4` | `c=5` | `c=6` | `c=7` | `c=8` | Relative (`ρ=0.2`) | Farthest (`f=4`) | Plateau (`<0.05` / 3 consec.) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for grp in ("overall", "content", "function"):
        for tm in tau_mults:
            b = summary[grp]["part1b"][tm]
            vals = [f"{b['by_c'][c]['point']:.3f}" for c in c_grid]
            pl = f"YES ({b['plateau_windows'][0]['window'][0]}–{b['plateau_windows'][0]['window'][-1]}, Δ={b['plateau_windows'][0]['change']:.4f})" if b["plateau_found"] else "NO"
            lines.append(
                f"| {grp} | {tm}× | " + " | ".join(vals)
                + f" | {b['relative']['point']:.3f} | {b['farthest']['point']:.3f} | {pl} |"
            )

    lines += [
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/exp1_targets_and_records.pt`",
        f"- Summary JSON: `experiments/meaning_far_classes/results.json`",
        f"- Figures: `experiments/meaning_far_classes/figures/fig1_part1a_ari.png`, `fig2_part1b_share_vs_c.png`",
    ]
    atomic_json_save(summary, report_dir / "results.json")
    (report_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main(cfg):
    t0 = time.monotonic()
    configure(cfg, strict_fp32=False)
    OmegaConf.resolve(cfg)

    source_run = absolute(cfg.paths.source_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    nltk_dir = absolute(cfg.paths.nltk_data)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)
    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)

    targets, pool_info = sample_semcor_targets(tokenizer, cand_mask, nltk_dir, cfg)
    print(f"[EXP1] Sampled {len(targets)} SemCor targets (content={sum(t['pos_group']=='content' for t in targets)}, func={sum(t['pos_group']=='function' for t in targets)})", flush=True)

    # 30-target pilot
    ec = cfg.exp1
    n_pilot = min(int(ec.pilot_targets), len(targets))
    rng_np = np.random.default_rng(int(cfg.seed) + 101)
    records = []
    tp = time.monotonic()
    for i in range(n_pilot):
        records.append(process_target_1a_1b(
            targets[i], bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, cfg, rng_np,
            do_identity_check=(i < int(ec.identity_check_targets)),
        ))
    dt_p = time.monotonic() - tp
    sec_per = dt_p / max(1, n_pilot)
    allow_sec = float(ec.budget_hours) * 3600.0
    n_target = min(len(targets), int(ec.max_targets), max(n_pilot, int(allow_sec / max(1e-6, sec_per))))
    pilot_info = {
        "n_pilot": n_pilot, "pilot_sec": float(dt_p), "sec_per_target": float(sec_per),
        "projected_max_min": float(sec_per * len(targets) / 60.0), "chosen_N": n_target,
    }
    print(f"[EXP1 PILOT] {n_pilot} targets in {dt_p:.1f}s ({sec_per:.2f}s/t) -> chosen N={n_target} (ETA ~{sec_per*(n_target-n_pilot)/60:.1f}m)", flush=True)

    t_loop = time.monotonic()
    for i in range(n_pilot, n_target):
        records.append(process_target_1a_1b(
            targets[i], bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, cfg, rng_np,
            do_identity_check=(i < int(ec.identity_check_targets)),
        ))
        if (i + 1) % 40 == 0:
            el = time.monotonic() - t_loop
            eta = (n_target - i - 1) / max(1e-6, (i + 1 - n_pilot) / max(1e-6, el)) / 60.0
            print(f"[EXP1] {i+1}/{n_target} ({el/60:.1f}m, ETA {eta:.1f}m)", flush=True)

    elapsed = float(time.monotonic() - t0)
    # Persist targets + records in Forge (Experiment 3 reuses these exact SemCor targets!)
    art_path = tracking.path / "exp1_targets_and_records.pt"
    atomic_torch_save({"targets": targets[:n_target], "records": records, "pool_info": pool_info}, art_path)
    # Also write pointer for Experiment 3
    atomic_json_save({"forge_dir": str(tracking.path), "artefact": str(art_path)}, results_dir / "latest.json")

    meta = {
        "source_run": str(source_run), "forge_dir": str(tracking.path),
        "elapsed_seconds": elapsed, "n_bootstrap": int(ec.n_bootstrap),
    }
    summary = summarize_and_report(records, pool_info, pilot_info, meta, report_dir)
    print(f"[EXP1 DONE] Report written to {report_dir / 'report.md'} in {elapsed/60:.1f}m.", flush=True)
    tracking.finish({
        "N": n_target, "elapsed_sec": elapsed,
        "ari_abs_m3_farLR": summary["overall"]["part1a"]["by_param"]["absolute"]["3"]["farL_vs_farR"]["point"],
        "identity_max_err": summary["identity_check_max_err"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.meaning_far_classes",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
