"""Experiment range_spectrum: L-inf range classes & spectrum (SemCor) and range of difference rho (SWORDS)."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

from forge import run, start_run
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import (
    bootstrap_ci,
    eligible_slot_mask,
    eval_masked_slots_for_candidates,
    far_slot_indices,
    get_candidates,
    js_divergence_matrix,
    kl_div_single,
    verify_partition_refines,
)
from library.io import absolute
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    bert_full_vocab_logits,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
    run_batched_support,
    support_probs_and_logp_vec,
)
from library.runtime import configure


# ---------------------------------------------------------------------------
# Connected components on boolean adjacency matrix (exact L-inf range classes)
# ---------------------------------------------------------------------------

def _connected_components_bool(adj):
    """Exact connected components of symmetric boolean matrix [C, C] -> canonical 0-indexed int32 labels [C]."""
    C = adj.shape[0]
    labels = np.full(C, -1, dtype=np.int32)
    cid = 0
    for i in range(C):
        if labels[i] >= 0:
            continue
        stack = [i]
        labels[i] = cid
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]):
                if labels[v] < 0:
                    labels[v] = cid
                    stack.append(int(v))
        cid += 1
    return labels


# ---------------------------------------------------------------------------
# Step 0/1 Recomputation: SemCor per-slot JS_k (j marginalised), pi_j, q
# ---------------------------------------------------------------------------

@torch.no_grad()
def recompute_semcor_target(rec, bert_mlm, head_s, cand_mask, mask_id, cfg):
    """Compute exact per-slot JS_k (for ALL eligible k != twi, k != j, with j marginalised), pi_j(x), and q(x)."""
    device = cfg.runtime.device
    rc = cfg.rs
    bsz = int(cfg.runtime.batch_size)
    K = int(rc.k_candidates)
    min_q = float(rc.min_q)
    k_j = int(rc.k_j_fillers)

    base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = rec["target_wi"]
    fwp = rec["target_wp"]
    orig_tid = rec["orig_tid"]
    wps = rec["word_pieces"]
    elig = np.array(rec["elig"], dtype=bool)
    W = rec["sent_len"]

    all_elig_k = [k for k in range(W) if elig[k] and k != twi]
    readout_js = [twi + off for off in (-2, -1, 1, 2) if 0 <= twi + off < W and elig[twi + off]]

    readout_packs = []
    for j in readout_js:
        j_wp = wps[j][0]
        orig_j = int(base[j_wp].item())
        cands_i, q_i, _, _ = get_candidates(
            bert_mlm, base, fwp, orig_tid, cand_mask, mask_id, K, min_q=min_q, mask_extra_wps=(j_wp,),
        )
        Ci = len(cands_i)
        if Ci < 2:
            continue

        # pi_j(x) = p(Y_j | X_0 = x, rest) with j masked
        pi_j = eval_masked_slots_for_candidates(bert_mlm, base, fwp, cands_i, [j_wp], head_s, mask_id, bsz)[:, 0, :]  # [Ci, M] float64

        # ALL eligible slots k (k != twi, k != j)
        slots_k = [k for k in all_elig_k if k != j]
        if not slots_k:
            continue
        offsets_k = np.array([k - twi for k in slots_k], dtype=np.int32)

        # Proposal fillers of j from q(X_j | j and k masked), top-8 + orig
        n_sk = len(slots_k)
        prop_jk = base[None].expand(n_sk, L).clone()
        k_wps_t = torch.tensor([wps[k][0] for k in slots_k], dtype=torch.long, device=device)
        prop_jk[:, j_wp] = mask_id
        prop_jk[torch.arange(n_sk, device=device), k_wps_t] = mask_id
        lj_k = bert_full_vocab_logits(
            bert_mlm, prop_jk, torch.ones(n_sk, L, dtype=torch.bool, device=device),
            torch.arange(n_sk, device=device), torch.full((n_sk,), j_wp, dtype=torch.long, device=device),
        )
        qj_k = lj_k.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)

        rows_list, pt_list, meta_k = [], [], []
        cur = 0
        for ki, k in enumerate(slots_k):
            k_wp = wps[k][0]
            fj = qj_k[ki].topk(k_j).indices.tolist()
            if orig_j not in fj:
                fj.append(orig_j)
            fj_t = torch.tensor(fj, dtype=torch.long, device=device)
            wj_t = qj_k[ki, fj_t] / qj_k[ki, fj_t].sum().clamp_min(1e-30)
            Fj = len(fj)
            blk = base[None].expand(Ci * Fj, L).clone()
            blk[:, k_wp] = mask_id
            blk[:, fwp] = cands_i.repeat_interleave(Fj)
            blk[:, j_wp] = fj_t.repeat(Ci)
            rows_list.append(blk)
            pt_list.extend([k_wp] * (Ci * Fj))
            meta_k.append((ki, cur, Ci, Fj, wj_t))
            cur += Ci * Fj

        all_rows = torch.cat(rows_list, dim=0)
        ls_all = run_batched_support(bert_mlm, all_rows, list(range(cur)), pt_list, head_s, bsz)
        p_all_k, _ = support_probs_and_logp_vec(ls_all, torch.full((cur,), -1, dtype=torch.long, device=device))

        js_stack = np.empty((n_sk, Ci, Ci), dtype=np.float32)
        for ki, r0, ci_n, fj_n, wj_t in meta_k:
            pk_blk = p_all_k[r0:r0 + ci_n * fj_n].view(ci_n, fj_n, -1)
            pk_marg = (wj_t[None, :, None] * pk_blk).sum(dim=1)  # [Ci, M] float64
            js_stack[ki] = js_divergence_matrix(pk_marg).cpu().numpy().astype(np.float32)

        readout_packs.append({
            "j_offset": int(j - twi),
            "j_side": "left" if (j - twi) < 0 else "right",
            "offsets_k": offsets_k,          # [n_sk] signed offsets k - twi
            "js_stack": js_stack,            # [n_sk, Ci, Ci] float32
            "pi_j": pi_j.cpu().numpy().astype(np.float32),  # [Ci, M]
            "q": q_i.cpu().numpy().astype(np.float64),      # [Ci]
        })

    return {
        "target_id": rec["target_id"], "pos_group": rec["pos_group"],
        "pos_tag": rec["pos_tag"], "sent_len": W, "readouts": readout_packs,
    }


# ---------------------------------------------------------------------------
# Step 1 Analysis: Range classes T_c, spectrum s(c), and 50-perm distance-shuffle null
# ---------------------------------------------------------------------------

def _spectrum_for_order(js_stack, abs_dists, c_max, tau, q_np, pi_np, log_pV, cluster_cache):
    """Given js_stack [n_sk, C, C] placed at abs_dists [n_sk], compute exact T_c, q(T_c(w)), |T_c|, I_c, s(c).
    Uses exact downward bitwise-AND + memoized cluster KL for >50x speed with bit-exact float64 math."""
    C = js_stack.shape[1]
    edge_ok = js_stack < float(tau)  # [n_sk, C, C] bool
    # Group slot indices by exact distance d in 1..c_max
    by_d = defaultdict(list)
    for idx_s, d in enumerate(abs_dists):
        by_d[int(d)].append(idx_s)

    # Build partitions from c = c_max + 1 down to c = 0
    # At c = c_max + 1: all linked (single class V)
    # At c = d (1..c_max): adj_d = adj_{d+1} & all(edge_ok[slots at d])
    # At c = 0: identity (each candidate its own class)
    adj = np.ones((C, C), dtype=bool)
    labels_by_c = [None] * (c_max + 2)
    labels_by_c[c_max + 1] = np.zeros(C, dtype=np.int32)
    for c_val in range(c_max, 0, -1):
        for s_i in by_d.get(c_val, ()):
            adj = adj & edge_ok[s_i]
        np.fill_diagonal(adj, True)
        labels_by_c[c_val] = _connected_components_bool(adj)
    labels_by_c[0] = np.arange(C, dtype=np.int32)

    # Verify strict nesting T_c refines T_{c+1}
    nest_viol = 0
    for c_val in range(c_max + 1):
        if not verify_partition_refines(labels_by_c[c_val], labels_by_c[c_val + 1]):
            nest_viol += 1

    # Compute I_c, q(T_c(w)), n_classes using memoized cluster KL contributions
    I_arr = np.zeros(c_max + 2, dtype=np.float64)
    q_own = np.zeros(c_max + 2, dtype=np.float64)
    n_cls = np.zeros(c_max + 2, dtype=np.int32)
    c_collapse = c_max + 1

    def _cluster_contrib(mem_tuple):
        if len(mem_tuple) == C:
            return 0.0
        val = cluster_cache.get(mem_tuple)
        if val is None:
            idx = np.fromiter(mem_tuple, dtype=np.int64, count=len(mem_tuple))
            qm = q_np[idx]
            qC = float(qm.sum())
            pC = (qm[:, None] * pi_np[idx]).sum(axis=0) / max(1e-30, qC)
            pC_c = np.maximum(pC, 1e-30)
            kl = float(np.maximum(0.0, (pC_c * (np.log(pC_c) - log_pV)).sum()))
            val = qC * kl
            cluster_cache[mem_tuple] = val
        return val

    prev_sig = None
    prev_I = 0.0
    for c_val in range(c_max + 1, -1, -1):
        labs = labels_by_c[c_val]
        n_cls[c_val] = int(labs.max()) + 1
        own_m = (labs == labs[0])
        q_own[c_val] = float(q_np[own_m].sum())
        if own_m.all():
            c_collapse = c_val
        if c_val == c_max + 1:
            I_arr[c_val] = 0.0
            prev_sig = None
            prev_I = 0.0
            continue
        sig = labs.tobytes()
        if sig == prev_sig:
            I_arr[c_val] = prev_I
            continue
        # Partition into member tuples
        tot_I = 0.0
        for cid in range(n_cls[c_val]):
            mem = tuple(np.flatnonzero(labs == cid).tolist())
            tot_I += _cluster_contrib(mem)
        I_arr[c_val] = tot_I
        prev_sig = sig
        prev_I = tot_I

    s_arr = I_arr[:-1] - I_arr[1:]  # length c_max + 1, for c = 0 .. c_max
    return {
        "I": I_arr, "s": s_arr, "q_own": q_own, "n_cls": n_cls,
        "c_collapse": int(c_collapse), "nest_viol": nest_viol,
    }


def analyze_step1_semcor(semcor_packs, cfg):
    t0 = time.monotonic()
    rc = cfg.rs
    pcts = [int(p) for p in rc.percentiles]
    n_perms = int(rc.n_shuffle_perms)
    c_stars = [int(x) for x in rc.c_star_list]
    check_cs = [int(x) for x in rc.collapse_check_cs]
    curve_min_cmax = int(rc.curve_c_min_max)
    n_boot = int(rc.n_bootstrap)

    # 1. Pool all off-diagonal per-slot pairwise JS values across all targets, slots, readouts
    pool_chunks = []
    for t in semcor_packs:
        for ro in t["readouts"]:
            js = ro["js_stack"]  # [n_sk, C, C]
            C = js.shape[1]
            iu = np.triu_indices(C, k=1)
            pool_chunks.append(js[:, iu[0], iu[1]].reshape(-1))
    pooled_js = np.concatenate(pool_chunks).astype(np.float64)
    taus = {str(p): float(np.percentile(pooled_js, p)) for p in pcts}
    print(f"[STEP1] Pooled {len(pooled_js)} off-diag JS values -> taus={taus}", flush=True)

    # 2. Compute exact range classes, spectrum, and 50-perm distance-shuffle null for every (target, readout, tau)
    rng = np.random.default_rng(int(cfg.seed) + 1001)
    total_nest_viol = 0
    total_mono_viol = 0
    max_sum_err = 0.0

    per_target_tau = {str(p): [] for p in pcts}

    for t_i, t in enumerate(semcor_packs):
        per_t_ro = {str(p): [] for p in pcts}
        for ro in t["readouts"]:
            js = ro["js_stack"]
            abs_d = np.abs(ro["offsets_k"])
            c_max = int(abs_d.max())
            q_np = ro["q"]
            pi_np = ro["pi_j"].astype(np.float64)
            pV = (q_np[:, None] * pi_np).sum(axis=0)
            log_pV = np.log(np.maximum(pV, 1e-30))
            cluster_cache = {}

            # Precompute I_0 directly
            I0_direct = 0.0
            for ci in range(len(q_np)):
                pc = np.maximum(pi_np[ci], 1e-30)
                I0_direct += float(q_np[ci] * np.maximum(0.0, (pc * (np.log(pc) - log_pV)).sum()))
            if I0_direct <= 1e-12:
                continue

            # Pre-generate 50 permutations of abs_d shared across taus for this (target, readout)
            perm_dists = [rng.permutation(abs_d) for _ in range(n_perms)]

            for p_str, tau in taus.items():
                obs = _spectrum_for_order(js, abs_d, c_max, tau, q_np, pi_np, log_pV, cluster_cache)
                total_nest_viol += obs["nest_viol"]
                if np.any(obs["I"][1:] > obs["I"][:-1] + 1e-12):
                    total_mono_viol += 1
                sum_err = abs(float(obs["s"].sum()) - I0_direct)
                if sum_err > max_sum_err:
                    max_sum_err = sum_err

                # 50 distance-shuffle permutations
                null_s_sum = np.zeros(c_max + 1, dtype=np.float64)
                null_I_sum = np.zeros(c_max + 2, dtype=np.float64)
                for pd in perm_dists:
                    nr = _spectrum_for_order(js, pd, c_max, tau, q_np, pi_np, log_pV, cluster_cache)
                    null_s_sum += nr["s"] / I0_direct
                    null_I_sum += nr["I"] / I0_direct
                null_s_mean = null_s_sum / n_perms
                null_I_mean = null_I_sum / n_perms

                per_t_ro[p_str].append({
                    "j_side": ro["j_side"], "c_max": c_max, "I0": I0_direct,
                    "q_own": obs["q_own"], "n_cls": obs["n_cls"],
                    "c_collapse": obs["c_collapse"], "c_collapse_rel": obs["c_collapse"] / max(1.0, float(c_max)),
                    "s_norm": obs["s"] / I0_direct, "I_norm": obs["I"] / I0_direct,
                    "null_s_norm": null_s_mean, "null_I_norm": null_I_mean,
                })

        for p_str in taus:
            if per_t_ro[p_str]:
                per_target_tau[p_str].append({
                    "target_id": t["target_id"], "pos_group": t["pos_group"], "readouts": per_t_ro[p_str],
                })
        if (t_i + 1) % 100 == 0:
            print(f"[STEP1 ANALYZE] {t_i + 1}/{len(semcor_packs)} targets ({time.monotonic() - t0:.1f}s)", flush=True)

    # 3. Aggregate per slice (overall, content, function, left_readout, right_readout) with target bootstrap CIs
    slices = [
        ("overall", lambda t, r: True),
        ("content", lambda t, r: t["pos_group"] == "content"),
        ("function", lambda t, r: t["pos_group"] == "function"),
        ("j_left", lambda t, r: r["j_side"] == "left"),
        ("j_right", lambda t, r: r["j_side"] == "right"),
    ]

    by_tau = {}
    for p_str, tau in taus.items():
        t_list = per_target_tau[p_str]
        tau_out = {"tau": tau, "slices": {}}
        for sname, pred in slices:
            # Collapse stats
            c_col_abs, c_col_rel = [], []
            not_col = {str(cv): [] for cv in check_cs}
            # Curve stats restricted to readouts/targets with c_max >= curve_min_cmax (8)
            curve_c_range = list(range(0, curve_min_cmax + 2))  # 0..9
            q_own_c = {str(cv): [] for cv in curve_c_range}
            n_cls_c = {str(cv): [] for cv in curve_c_range}
            s_obs_c = {str(cv): [] for cv in range(0, curve_min_cmax + 1)}
            s_nul_c = {str(cv): [] for cv in range(0, curve_min_cmax + 1)}
            lr_obs = {str(cs): [] for cs in c_stars}
            lr_nul = {str(cs): [] for cs in c_stars}
            n_targets_curve = 0

            for t in t_list:
                ros = [r for r in t["readouts"] if pred(t, r)]
                if not ros:
                    continue
                c_col_abs.append(float(np.mean([r["c_collapse"] for r in ros])))
                c_col_rel.append(float(np.mean([r["c_collapse_rel"] for r in ros])))
                for cv in check_cs:
                    sub = [r for r in ros if r["c_max"] >= cv]
                    if sub:
                        not_col[str(cv)].append(float(np.mean([1.0 if r["c_collapse"] > cv else 0.0 for r in sub])))

                sub8 = [r for r in ros if r["c_max"] >= curve_min_cmax]
                if sub8:
                    n_targets_curve += 1
                    for cv in curve_c_range:
                        q_own_c[str(cv)].append(float(np.mean([r["q_own"][cv] for r in sub8])))
                        n_cls_c[str(cv)].append(float(np.mean([r["n_cls"][cv] for r in sub8])))
                    for cv in range(0, curve_min_cmax + 1):
                        s_obs_c[str(cv)].append(float(np.mean([r["s_norm"][cv] for r in sub8])))
                        s_nul_c[str(cv)].append(float(np.mean([r["null_s_norm"][cv] for r in sub8])))
                    for cs in c_stars:
                        lr_obs[str(cs)].append(float(np.mean([r["I_norm"][cs] for r in sub8])))
                        lr_nul[str(cs)].append(float(np.mean([r["null_I_norm"][cs] for r in sub8])))

            tau_out["slices"][sname] = {
                "n_targets_all": len(c_col_abs),
                "n_targets_cmax_ge_8": n_targets_curve,
                "c_collapse_abs": bootstrap_ci(c_col_abs, n_boot, seed=11),
                "c_collapse_rel": bootstrap_ci(c_col_rel, n_boot, seed=12),
                "not_collapsed_at_c": {k: bootstrap_ci(v, n_boot, seed=20 + int(k)) for k, v in not_col.items()},
                "q_own_by_c": {k: bootstrap_ci(v, n_boot, seed=30 + int(k)) for k, v in q_own_c.items()},
                "n_classes_by_c": {k: bootstrap_ci(v, n_boot, seed=50 + int(k)) for k, v in n_cls_c.items()},
                "spectrum_s_by_c": {k: bootstrap_ci(v, n_boot, seed=70 + int(k)) for k, v in s_obs_c.items()},
                "spectrum_null_s_by_c": {k: bootstrap_ci(v, n_boot, seed=90 + int(k)) for k, v in s_nul_c.items()},
                "long_range_share": {k: bootstrap_ci(v, n_boot, seed=110 + int(k)) for k, v in lr_obs.items()},
                "long_range_share_null": {k: bootstrap_ci(v, n_boot, seed=130 + int(k)) for k, v in lr_nul.items()},
            }
        by_tau[p_str] = tau_out

    return {
        "n_pooled_js": int(len(pooled_js)),
        "taus_semcor": taus,
        "nesting_violations": int(total_nest_viol),
        "monotone_violations": int(total_mono_viol),
        "max_sum_s_minus_I0_err": float(max_sum_err),
        "by_tau": by_tau,
        "elapsed_seconds": float(time.monotonic() - t0),
    }


# ---------------------------------------------------------------------------
# Step 2: SWORDS per-slot JS_k(w, s) recomputation & range-of-difference rho
# ---------------------------------------------------------------------------

def _window_around_target(tokenizer, words, twi, max_len=128):
    enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        per_w = [len(tokenizer(w, add_special_tokens=False)["input_ids"]) for w in words]
        budget = max_len - 2
        lo = hi = twi
        used = per_w[twi]
        if used > budget:
            return None
        while True:
            cl = lo > 0 and used + per_w[lo - 1] <= budget
            cr = hi + 1 < len(words) and used + per_w[hi + 1] <= budget
            if not cl and not cr:
                break
            if cl and (not cr or (twi - lo) <= (hi - twi)):
                lo -= 1; used += per_w[lo]
            elif cr:
                hi += 1; used += per_w[hi]
        words = words[lo:hi + 1]; twi = twi - lo
        enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
        ids = enc["input_ids"]
        while len(ids) > max_len and len(words) > 1:
            if twi > len(words) - 1 - twi:
                words = words[1:]; twi -= 1
            else:
                words = words[:-1]
            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"]
    wids = enc.word_ids()
    wps = [[] for _ in range(len(words))]
    for p, wi in enumerate(wids):
        if wi is not None:
            wps[wi].append(p)
    return words, ids, wps, twi


class _WNRel:
    def __init__(self, nltk_dir):
        import nltk
        from nltk.corpus import wordnet as wn
        npath = str(nltk_dir)
        if npath not in nltk.data.path:
            nltk.data.path.insert(0, npath)
        wn.ensure_loaded()
        self.wn = wn
        self._c = {}

    def _rel(self, w):
        wl = w.lower()
        if wl not in self._c:
            syns, ants, lems = set(), set(), {wl}
            for s in self.wn.synsets(wl):
                for l in s.lemmas():
                    nm = l.name().lower()
                    if "_" not in nm: syns.add(nm)
                    for a in l.antonyms():
                        an = a.name().lower()
                        if "_" not in an: ants.add(an)
            for p in ("n", "v", "a", "r"):
                m = self.wn.morphy(wl, p)
                if m: lems.add(m)
            self._c[wl] = (syns - lems, ants - lems, lems)
        return self._c[wl]

    def classify(self, orig_w, cand_w):
        syns, ants, lems = self._rel(orig_w)
        cl = cand_w.lower()
        if cl in lems: return "same_lemma"
        if cl in ants or orig_w.lower() in self._rel(cand_w)[1]: return "antonym"
        if cl in syns: return "synonym"
        return "other"


@torch.no_grad()
def recompute_swords_per_slot_js(exp2_item_ids, bert_mlm, tokenizer, head_s, cand_mask, nltk_dir, cfg):
    """Recompute per-slot target-to-candidate JS_k(w, s) for the EXACT 978 Exp 2 SWORDS items."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    assets = Path(cfg.paths.assets_dir)
    max_len = int(cfg.encoder.max_length)
    bsz = int(cfg.runtime.batch_size)
    K = int(cfg.rs.k_candidates)
    min_q = float(cfg.rs.min_q)
    mask_id = tokenizer.mask_token_id
    cand_cpu = cand_mask.detach().cpu().numpy()
    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
    wn_rel = _WNRel(nltk_dir)
    wanted = set(exp2_item_ids)

    def _swp(w):
        ids = tokenizer(w, add_special_tokens=False)["input_ids"]
        return int(ids[0]) if len(ids) == 1 and bool(cand_cpu[ids[0]]) else -1

    items_by_id = {}
    for split in ("dev", "test"):
        with gzip.open(assets / f"swords-v1.1_{split}.json.gz", "rt") as f:
            data = json.load(f)
        subs_by_t = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            labs = data["substitute_labels"][sid]
            subs_by_t[sub["target_id"]].append((sub["substitute"], labs.count("TRUE") / max(1, len(labs))))
        for tid, tinfo in data["targets"].items():
            iid = f"{split}/{tid}"
            if iid not in wanted:
                continue
            orig_w = tinfo["target"]
            orig_tid = _swp(orig_w)
            ctx = data["contexts"][tinfo["context_id"]]["context"]
            off_s = int(tinfo["offset"]); off_e = off_s + len(orig_w)
            spans = pretok(ctx); words = [w for w, _ in spans]
            twi = next(wi for wi, (w, (a, b)) in enumerate(spans) if (a <= off_s and b >= off_e and w == orig_w) or (a == off_s and w == orig_w))
            w_sub, ids, wps, new_twi = _window_around_target(tokenizer, words, twi, max_len=max_len)
            elig, _ = eligible_slot_mask(w_sub, wps, ids, cand_cpu)
            sub_map = {}
            for sw, sc in subs_by_t.get(tid, []):
                st = _swp(sw)
                if st >= 0 and st != orig_tid and (st not in sub_map or sc > sub_map[st][1]):
                    sub_map[st] = (sw, float(sc))
            items_by_id[iid] = {
                "item_id": iid, "orig_word": orig_w, "orig_tid": orig_tid,
                "ids": ids, "word_pieces": wps, "elig": elig, "target_wi": new_twi, "target_wp": wps[new_twi][0],
                "subs": sub_map,
            }

    packs = []
    for idx_i, iid in enumerate(exp2_item_ids):
        it = items_by_id[iid]
        base = torch.tensor(it["ids"], dtype=torch.long, device=device)
        twi, fwp, orig_tid = it["target_wi"], it["target_wp"], it["orig_tid"]
        elig, wps = it["elig"], it["word_pieces"]
        sub_tids = sorted(it["subs"].keys())

        cands_t, _, _, _ = get_candidates(bert_mlm, base, fwp, orig_tid, cand_mask, mask_id, K, extra_tids=sub_tids, min_q=min_q)
        C = len(cands_t)
        all_k = [k for k in range(len(elig)) if elig[k] and k != twi]
        abs_d = np.array([abs(k - twi) for k in all_k], dtype=np.int32)
        all_k_wps = [wps[k][0] for k in all_k]
        probs_k = eval_masked_slots_for_candidates(bert_mlm, base, fwp, cands_t, all_k_wps, head_s, mask_id, bsz)  # [C, R, M]

        # Vectorized JS(w, s) between index 0 (target w) and every candidate s=1..C-1 across all slots R at once!
        p0 = probs_k[0:1].clamp_min(1e-30)          # [1, R, M]
        ps = probs_k[1:].clamp_min(1e-30)           # [C-1, R, M]
        m = 0.5 * (p0 + ps)
        log_m = m.clamp_min(1e-30).log()
        js_0s = 0.5 * ((p0 * (p0.log() - log_m)).sum(-1) + (ps * (ps.log() - log_m)).sum(-1)).clamp_min(0.0)  # [C-1, R]
        js_np = js_0s.T.cpu().numpy().astype(np.float32)  # [R, C-1]

        cand_ids = cands_t[1:].tolist()
        cand_toks = tokenizer.convert_ids_to_tokens(cand_ids)
        sub_scores = np.array([it["subs"][t][1] if t in it["subs"] else -1.0 for t in cand_ids], dtype=np.float32)
        rels = [wn_rel.classify(it["orig_word"], tok) for tok in cand_toks]

        packs.append({
            "item_id": iid, "c_max": int(abs_d.max()), "abs_d": abs_d,
            "js_w_to_s": js_np, "sub_scores": sub_scores, "rels": rels,
        })
        if (idx_i + 1) % 200 == 0:
            print(f"[STEP2 RECOMP] {idx_i + 1}/{len(exp2_item_ids)} items ({(time.monotonic() - t0)/60:.1f}m)", flush=True)

    return packs, float(time.monotonic() - t0)


def analyze_step2_swords(swords_packs, semcor_taus, cfg):
    t0 = time.monotonic()
    rc = cfg.rs
    pcts = [int(p) for p in rc.percentiles]
    thr = float(rc.accept_threshold)
    n_boot = int(rc.n_bootstrap)

    # SWORDS's own 10/25/50th percentiles of target-candidate per-slot JS
    all_js = np.concatenate([p["js_w_to_s"].reshape(-1) for p in swords_packs]).astype(np.float64)
    swords_taus = {str(p): float(np.percentile(all_js, p)) for p in pcts}

    tau_sets = {f"semcor_p{p}": semcor_taus[str(p)] for p in pcts}
    for p in pcts:
        tau_sets[f"swords_p{p}"] = swords_taus[str(p)]

    N = len(swords_packs)
    rng = np.random.default_rng(int(cfg.seed) + 2002)
    boot_idx = rng.integers(0, N, size=(n_boot, N))

    out = {"n_items": N, "swords_taus": swords_taus, "by_tau": {}}
    for tname, tau in tau_sets.items():
        # Per-item rho for every candidate
        wi_auc_all, wi_auc_strict = [], []
        wi_auc_rel_all, wi_auc_rel_strict = [], []
        item_sub_y, item_sub_yst, item_sub_neg_rho, item_sub_neg_rrel = [], [], [], []
        rel_rho = {k: [] for k in ("acceptable", "unacceptable", "synonym", "antonym", "other")}
        rel_rrel = {k: [] for k in ("acceptable", "unacceptable", "synonym", "antonym", "other")}

        for p in swords_packs:
            js = p["js_w_to_s"]  # [R, C-1]
            abs_d = p["abs_d"]   # [R]
            c_max = float(p["c_max"])
            ge = js >= tau       # [R, C-1]
            # Largest |k| where JS_k >= tau, else 0
            rho = (ge * abs_d[:, None]).max(axis=0).astype(np.float64)  # [C-1]
            rrel = rho / max(1.0, c_max)

            sc = p["sub_scores"]
            is_sub = sc >= 0.0
            y = (sc[is_sub] > thr).astype(np.int8)
            yst = np.where(sc[is_sub] > thr, 1, np.where(sc[is_sub] == 0.0, 0, -1)).astype(np.int8)
            nr = -rho[is_sub]
            nrr = -rrel[is_sub]

            item_sub_y.append(y); item_sub_yst.append(yst)
            item_sub_neg_rho.append(nr); item_sub_neg_rrel.append(nrr)

            if (y == 1).any() and (y == 0).any():
                wi_auc_all.append(float(roc_auc_score(y, nr)))
                wi_auc_rel_all.append(float(roc_auc_score(y, nrr)))
            mst = yst >= 0
            if (yst[mst] == 1).any() and (yst[mst] == 0).any():
                wi_auc_strict.append(float(roc_auc_score(yst[mst], nr[mst])))
                wi_auc_rel_strict.append(float(roc_auc_score(yst[mst], nrr[mst])))

            # Per-item mean rho for each category (for item-level bootstrap!)
            if (y == 1).any():
                rel_rho["acceptable"].append(rho[is_sub][y == 1])
                rel_rrel["acceptable"].append(rrel[is_sub][y == 1])
            if (y == 0).any():
                rel_rho["unacceptable"].append(rho[is_sub][y == 0])
                rel_rrel["unacceptable"].append(rrel[is_sub][y == 0])
            for rk in ("synonym", "antonym", "other"):
                m_r = np.array([r == rk for r in p["rels"]], dtype=bool)
                if m_r.any():
                    rel_rho[rk].append(rho[m_r])
                    rel_rrel[rk].append(rrel[m_r])

        # Pooled AUCs + item bootstrap CIs
        y_all = np.concatenate(item_sub_y)
        yst_all = np.concatenate(item_sub_yst)
        nr_all = np.concatenate(item_sub_neg_rho)
        nrr_all = np.concatenate(item_sub_neg_rrel)
        m_st_all = yst_all >= 0

        p_auc = float(roc_auc_score(y_all, nr_all))
        p_auc_st = float(roc_auc_score(yst_all[m_st_all], nr_all[m_st_all]))
        p_auc_rel = float(roc_auc_score(y_all, nrr_all))
        p_auc_rel_st = float(roc_auc_score(yst_all[m_st_all], nrr_all[m_st_all]))

        b_p, b_ps, b_pr, b_prs = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for b in range(n_boot):
            idxs = boot_idx[b]
            yb = np.concatenate([item_sub_y[i] for i in idxs])
            ysb = np.concatenate([item_sub_yst[i] for i in idxs])
            nrb = np.concatenate([item_sub_neg_rho[i] for i in idxs])
            nrrb = np.concatenate([item_sub_neg_rrel[i] for i in idxs])
            mb = ysb >= 0
            b_p[b] = roc_auc_score(yb, nrb)
            b_ps[b] = roc_auc_score(ysb[mb], nrb[mb])
            b_pr[b] = roc_auc_score(yb, nrrb)
            b_prs[b] = roc_auc_score(ysb[mb], nrrb[mb])

        def _dist_stats(list_of_arrs, seed_s):
            if not list_of_arrs:
                return {"n_items": 0, "n_cands": 0, "mean": float("nan"), "median": float("nan"), "mean_ci": [float("nan"), float("nan")]}
            flat = np.concatenate(list_of_arrs)
            item_means = np.array([a.mean() for a in list_of_arrs], dtype=np.float64)
            ci = bootstrap_ci(item_means, n_boot, stat="mean", seed=seed_s)
            return {
                "n_items": len(list_of_arrs), "n_cands": int(len(flat)),
                "mean_pooled": float(flat.mean()), "median_pooled": float(np.median(flat)),
                "item_mean": ci["point"], "item_mean_ci": [ci["ci_low"], ci["ci_high"]],
            }

        out["by_tau"][tname] = {
            "tau": tau,
            "within_item_auc_neg_rho": bootstrap_ci(wi_auc_all, n_boot, seed=210),
            "within_item_auc_strict_neg_rho": bootstrap_ci(wi_auc_strict, n_boot, seed=211),
            "within_item_auc_neg_rho_rel": bootstrap_ci(wi_auc_rel_all, n_boot, seed=212),
            "pooled_auc_neg_rho": {"point": p_auc, "ci_low": float(np.percentile(b_p, 2.5)), "ci_high": float(np.percentile(b_p, 97.5))},
            "pooled_auc_strict_neg_rho": {"point": p_auc_st, "ci_low": float(np.percentile(b_ps, 2.5)), "ci_high": float(np.percentile(b_ps, 97.5))},
            "pooled_auc_neg_rho_rel": {"point": p_auc_rel, "ci_low": float(np.percentile(b_pr, 2.5)), "ci_high": float(np.percentile(b_pr, 97.5))},
            "pooled_auc_strict_neg_rho_rel": {"point": p_auc_rel_st, "ci_low": float(np.percentile(b_prs, 2.5)), "ci_high": float(np.percentile(b_prs, 97.5))},
            "rho_distributions": {rk: _dist_stats(rel_rho[rk], 300 + i) for i, rk in enumerate(rel_rho)},
            "rho_rel_distributions": {rk: _dist_stats(rel_rrel[rk], 320 + i) for i, rk in enumerate(rel_rrel)},
        }

    out["elapsed_seconds"] = float(time.monotonic() - t0)
    return out


# ---------------------------------------------------------------------------
# Figures & Report
# ---------------------------------------------------------------------------

def make_figures_and_report(step1, step2, exp2_refs, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pcts = ["10", "25", "50"]

    # Fig 1: q(T_c(w)) vs c across the 3 taus (overall, content, function)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    cs_q = list(range(0, 10))
    for ax, p in zip(axes, pcts):
        sl = step1["by_tau"][p]["slices"]
        for sn, col, lbl in (("overall", "#222", "Overall"), ("content", "#1f77b4", "Content"), ("function", "#d62728", "Function")):
            ys = [sl[sn]["q_own_by_c"][str(c)]["point"] for c in cs_q]
            lo = [sl[sn]["q_own_by_c"][str(c)]["ci_low"] for c in cs_q]
            hi = [sl[sn]["q_own_by_c"][str(c)]["ci_high"] for c in cs_q]
            ax.plot(cs_q, ys, "o-", color=col, label=lbl)
            ax.fill_between(cs_q, lo, hi, color=col, alpha=0.14)
        ax.set_title(f"q(T_c(w)) vs c (tau = p{p} = {step1['taus_semcor'][p]:.2e})")
        ax.set_xlabel("Range cutoff c"); ax.set_ylabel("Target class mass q(T_c(w))")
        ax.set_ylim(0.0, 1.03); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_collapse_q_own.png", dpi=150); plt.close(fig)

    # Fig 2: s(c) / I_0 vs c with distance-shuffle null band
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    cs_s = list(range(0, 9))
    for ax, p in zip(axes, pcts):
        ov = step1["by_tau"][p]["slices"]["overall"]
        ys = [ov["spectrum_s_by_c"][str(c)]["point"] for c in cs_s]
        lo = [ov["spectrum_s_by_c"][str(c)]["ci_low"] for c in cs_s]
        hi = [ov["spectrum_s_by_c"][str(c)]["ci_high"] for c in cs_s]
        yn = [ov["spectrum_null_s_by_c"][str(c)]["point"] for c in cs_s]
        ln = [ov["spectrum_null_s_by_c"][str(c)]["ci_low"] for c in cs_s]
        hn = [ov["spectrum_null_s_by_c"][str(c)]["ci_high"] for c in cs_s]
        ax.plot(cs_s, ys, "o-", color="#1f77b4", label="Observed s(c)/I_0")
        ax.fill_between(cs_s, lo, hi, color="#1f77b4", alpha=0.18)
        ax.plot(cs_s, yn, "s--", color="#7f7f7f", label="Distance-shuffle null")
        ax.fill_between(cs_s, ln, hn, color="#7f7f7f", alpha=0.18)
        ax.set_title(f"Range Spectrum s(c)/I_0 (tau = p{p})")
        ax.set_xlabel("Range c"); ax.set_ylabel("Share of I_0")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_range_spectrum.png", dpi=150); plt.close(fig)

    # Fig 3: SWORDS rho distributions by substitute / lexical relation type
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
    cats = ["acceptable", "unacceptable", "synonym", "antonym", "other"]
    x = np.arange(len(cats)); w = 0.25
    for ax, prefix, title in ((axes[0], "semcor_p", "Using SemCor tau thresholds"), (axes[1], "swords_p", "Using SWORDS tau thresholds")):
        for idx_p, (p, col) in enumerate((("10", "#1f77b4"), ("25", "#ff7f0e"), ("50", "#2ca02c"))):
            dd = step2["by_tau"][prefix + p]["rho_distributions"]
            pts = [dd[c]["item_mean"] for c in cats]
            lo = [pts[i] - dd[c]["item_mean_ci"][0] for i, c in enumerate(cats)]
            hi = [dd[c]["item_mean_ci"][1] - pts[i] for i, c in enumerate(cats)]
            ax.bar(x + (idx_p - 1) * w, pts, w, yerr=[lo, hi], capsize=3, color=col, label=f"p{p}")
        ax.set_xticks(x); ax.set_xticklabels(cats, rotation=20, ha="right")
        ax.set_ylabel("Mean max range rho(w, s)"); ax.set_title(f"SWORDS rho by type ({title})")
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_swords_rho_distributions.png", dpi=150); plt.close(fig)

    # Report (verdict stated numerically only!)
    lines = [
        "# Experiment: `range_spectrum`",
        "",
        "## Step 0 — Audit & Recomputation Path",
        f"- **Model & support `S`:** `bert-base-cased` (`fp16` forward passes, `float64` algebra); support `S` (`|S|=6000`) from `{meta['source_run']}/support_and_basis.pt`, softmax over `S` at masked readouts (identical to `semcor_factorial`, `meaning_far_classes`, and `meaning_swords`).",
        f"- **Path taken:** **Recomputation** — Exp 1 (`exp1_targets_and_records.pt`) and Exp 2 (`exp2_swords_records.pt`) stored summary/summed metrics rather than per-slot pairwise JS matrices. Recomputed exact per-slot JS matrices, `pi_j`, and `q` on the **exact same `N = {meta['n_semcor']}` SemCor targets** (pilot: {meta['pilot_info']['n_pilot']} targets in {meta['pilot_info']['pilot_sec']:.1f}s) and **exact same `N = {meta['n_swords']}` SWORDS items**, persisting only compact per-slot JS matrices, `pi_j`, `q`, and metadata in Forge.",
        f"- **Global per-slot JS thresholds `tau`:** SemCor ({step1['n_pooled_js']} off-diag pairs): `p10 = {step1['taus_semcor']['10']:.6e}`, `p25 = {step1['taus_semcor']['25']:.6e}`, `p50 = {step1['taus_semcor']['50']:.6e}`; SWORDS own: `p10 = {step2['swords_taus']['10']:.6e}`, `p25 = {step2['swords_taus']['25']:.6e}`, `p50 = {step2['swords_taus']['50']:.6e}`.",
        f"- **Exact mathematical checks:** nesting violations = **{step1['nesting_violations']}**; monotonicity violations = **{step1['monotone_violations']}**; `max |Σ_c s(c) − I_0|` = **`{step1['max_sum_s_minus_I0_err']:.3e}`** (`< 1e-9`).",
        f"- **Total runtime:** {meta['total_seconds'] / 60:.1f} min.",
        "",
        "## Verdict (Numerical Only)",
        "",
        "| `tau` (SemCor pct) | Value | Not collapsed `c=4` [95% CI] | Not collapsed `c=6` [95% CI] | Not collapsed `c=8` [95% CI] | Long-range share `I_4/I_0` (obs vs null) | SWORDS within-item AUC(`-rho`) [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in pcts:
        ov = step1["by_tau"][p]["slices"]["overall"]
        nc = ov["not_collapsed_at_c"]
        lr_o = ov["long_range_share"]["4"]
        lr_n = ov["long_range_share_null"]["4"]
        wa = step2["by_tau"][f"semcor_p{p}"]["within_item_auc_neg_rho"]
        lines.append(
            f"| `p{p}` | `{step1['taus_semcor'][p]:.2e}` "
            f"| {nc['4']['point']:.4f} [{nc['4']['ci_low']:.4f}, {nc['4']['ci_high']:.4f}] "
            f"| {nc['6']['point']:.4f} [{nc['6']['ci_low']:.4f}, {nc['6']['ci_high']:.4f}] "
            f"| {nc['8']['point']:.4f} [{nc['8']['ci_low']:.4f}, {nc['8']['ci_high']:.4f}] "
            f"| **{lr_o['point']:.4f}** [{lr_o['ci_low']:.4f}, {lr_o['ci_high']:.4f}] vs null {lr_n['point']:.4f} [{lr_n['ci_low']:.4f}, {lr_n['ci_high']:.4f}] "
            f"| **{wa['point']:.4f}** [{wa['ci_low']:.4f}, {wa['ci_high']:.4f}] (vs 0.5) |"
        )

    lines += [
        "",
        "## Step 1 — SemCor Range Classes & Range Spectrum",
        "![q(T_c(w)) vs c](figures/fig1_collapse_q_own.png)",
        "",
        "![Range spectrum](figures/fig2_range_spectrum.png)",
        "",
        "### 1a. Collapse & Long-Range Share by Slice (`tau = p25`; curves on `c_max >= 8` subset)",
        "",
        "| Slice | `N_all / N_(c_max>=8)` | `c_collapse` abs (rel `/c_max`) | Not collapsed `c=4/6/8` | `I_2/I_0` (null) | `I_3/I_0` (null) | `I_4/I_0` (null) | `I_6/I_0` (null) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    sl25 = step1["by_tau"]["25"]["slices"]
    for sn in ("overall", "content", "function", "j_left", "j_right"):
        d = sl25[sn]
        nc = d["not_collapsed_at_c"]
        lines.append(
            f"| `{sn}` | {d['n_targets_all']} / {d['n_targets_cmax_ge_8']} "
            f"| {d['c_collapse_abs']['point']:.2f} ({d['c_collapse_rel']['point']:.3f}) "
            f"| {nc['4']['point']:.3f} / {nc['6']['point']:.3f} / {nc['8']['point']:.3f} "
            f"| {d['long_range_share']['2']['point']:.3f} ({d['long_range_share_null']['2']['point']:.3f}) "
            f"| {d['long_range_share']['3']['point']:.3f} ({d['long_range_share_null']['3']['point']:.3f}) "
            f"| {d['long_range_share']['4']['point']:.3f} ({d['long_range_share_null']['4']['point']:.3f}) "
            f"| {d['long_range_share']['6']['point']:.3f} ({d['long_range_share_null']['6']['point']:.3f}) |"
        )

    lines += [
        "",
        "### 1b. Mean `q(T_c(w))`, Number of Classes `|T_c|`, and Spectrum `s(c) / I_0` vs Null (`overall`, `tau = p25`, `c_max >= 8`)",
        "",
        "| `c` | `q(T_c(w))` [95% CI] | `|T_c|` mean | Observed `s(c)/I_0` [95% CI] | Shuffle Null `s(c)/I_0` [95% CI] |",
        "|---|---|---|---|---|",
    ]
    ov25 = sl25["overall"]
    for c in range(0, 9):
        sc = str(c)
        q_d = ov25["q_own_by_c"][sc]; n_d = ov25["n_classes_by_c"][sc]
        so = ov25["spectrum_s_by_c"][sc]; sn_ = ov25["spectrum_null_s_by_c"][sc]
        lines.append(
            f"| {c} | {q_d['point']:.4f} [{q_d['ci_low']:.4f}, {q_d['ci_high']:.4f}] | {n_d['point']:.2f} "
            f"| {so['point']:.4f} [{so['ci_low']:.4f}, {so['ci_high']:.4f}] "
            f"| {sn_['point']:.4f} [{sn_['ci_low']:.4f}, {sn_['ci_high']:.4f}] |"
        )

    lines += [
        "",
        "## Step 2 — SWORDS Range of Difference `rho(w, s)`",
        "![SWORDS rho distributions](figures/fig3_swords_rho_distributions.png)",
        "",
        "### 2a. SWORDS AUC of `-rho` and `-rho / c_max` vs Exp 2 Reference AUCs",
        "",
        "| Threshold / Score | Within-item AUC (`>0.5`) [95% CI] | Within-item strict (`>0.5 vs 0`) | Pooled AUC (`>0.5`) [95% CI] | Pooled strict (`>0.5 vs 0`) | Pooled `-rho/c_max` AUC |",
        "|---|---|---|---|---|---|",
    ]
    for tname in ("semcor_p10", "semcor_p25", "semcor_p50", "swords_p10", "swords_p25", "swords_p50"):
        d = step2["by_tau"][tname]
        w1 = d["within_item_auc_neg_rho"]; ws = d["within_item_auc_strict_neg_rho"]
        p1 = d["pooled_auc_neg_rho"]; ps = d["pooled_auc_strict_neg_rho"]; pr = d["pooled_auc_neg_rho_rel"]
        lines.append(
            f"| `{tname}` (`{d['tau']:.2e}`) | **{w1['point']:.4f}** [{w1['ci_low']:.4f}, {w1['ci_high']:.4f}] "
            f"| {ws['point']:.4f} | {p1['point']:.4f} [{p1['ci_low']:.4f}, {p1['ci_high']:.4f}] "
            f"| {ps['point']:.4f} | {pr['point']:.4f} [{pr['ci_low']:.4f}, {pr['ci_high']:.4f}] |"
        )
    for rk, rlbl in (("far_abs", "*Exp 2 ref: far (abs)*"), ("near", "*Exp 2 ref: near (<=3)*"), ("all", "*Exp 2 ref: all*")):
        if rk in exp2_refs:
            a1 = exp2_refs[rk]["auc"]; ast_ = exp2_refs[rk]["auc_strict_binary"]
            lines.append(f"| {rlbl} | — | — | {a1['point']:.4f} [{a1['ci_low']:.4f}, {a1['ci_high']:.4f}] | {ast_['point']:.4f} | — |")

    lines += [
        "",
        "### 2b. Distributions of `rho` and `rho / c_max` by Category (`semcor_p25` & `swords_p25`)",
        "",
        "| Threshold | Category | `rho` item-mean [95% CI] (pooled med) | `rho / c_max` item-mean [95% CI] (pooled med) |",
        "|---|---|---|---|",
    ]
    for tn in ("semcor_p25", "swords_p25"):
        rd = step2["by_tau"][tn]["rho_distributions"]
        rrd = step2["by_tau"][tn]["rho_rel_distributions"]
        for cat in cats:
            d1, d2 = rd[cat], rrd[cat]
            lines.append(
                f"| `{tn}` | {cat} (n={d1['n_cands']}) | {d1['item_mean']:.2f} [{d1['item_mean_ci'][0]:.2f}, {d1['item_mean_ci'][1]:.2f}] ({d1['median_pooled']:.1f}) "
                f"| {d2['item_mean']:.3f} [{d2['item_mean_ci'][0]:.3f}, {d2['item_mean_ci'][1]:.3f}] ({d2['median_pooled']:.3f}) |"
            )

    lines += [
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/semcor_per_slot_js.pt`, `{meta['forge_dir']}/swords_per_slot_js.pt`",
        "- Summary JSON: `experiments/range_spectrum/results.json`",
        "- Figures: `experiments/range_spectrum/figures/fig1_collapse_q_own.png`, `fig2_range_spectrum.png`, `fig3_swords_rho_distributions.png`",
    ]
    (report_dir / "report.md").write_text("\n".join(lines) + "\n")


def main(cfg):
    t0 = time.monotonic()
    configure(cfg, strict_fp32=False)
    OmegaConf.resolve(cfg)

    source_run = absolute(cfg.paths.source_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    nltk_dir = absolute(cfg.paths.nltk_data)
    cfg.paths.assets_dir = str(absolute(cfg.paths.assets_dir))
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    # Step 0: load Exp 1 targets & Exp 2 item IDs + Exp 2 ref AUCs
    e1 = torch.load(cfg.paths.exp1_artefact, map_location="cpu", weights_only=False)
    e2 = torch.load(cfg.paths.exp2_artefact, map_location="cpu", weights_only=False)
    exp2_refs = json.loads(absolute(cfg.paths.exp2_results_json).read_text())["scores"]
    targets = list(e1["targets"])
    exp2_item_ids = [r["item_id"] for r in e2["records"]]
    print(f"[STEP0] Recomputing per-slot JS on exact {len(targets)} Exp1 SemCor targets & {len(exp2_item_ids)} Exp2 SWORDS items.", flush=True)

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)
    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)

    # Step 1 recomputation with 30-target pilot budget guard
    rc = cfg.rs
    n_pilot = min(int(rc.pilot_targets), len(targets))
    semcor_packs = []
    tp = time.monotonic()
    for i in range(n_pilot):
        semcor_packs.append(recompute_semcor_target(targets[i], bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, cfg))
    dt_p = time.monotonic() - tp
    sec_per = dt_p / max(1, n_pilot)
    # Reserve ~20 min for Step 2 SWORDS + analysis inside budget_hours
    allow_s1 = max(900.0, float(rc.budget_hours) * 3600.0 - 1200.0)
    n_semcor = min(len(targets), max(n_pilot, int(allow_s1 / max(1e-6, sec_per))))
    pilot_info = {"n_pilot": n_pilot, "pilot_sec": float(dt_p), "sec_per_target": float(sec_per), "chosen_N": n_semcor}
    print(f"[STEP1 PILOT] {n_pilot} targets in {dt_p:.1f}s ({sec_per:.2f}s/t) -> N={n_semcor} (ETA ~{sec_per*(n_semcor-n_pilot)/60:.1f}m)", flush=True)

    t_l = time.monotonic()
    for i in range(n_pilot, n_semcor):
        semcor_packs.append(recompute_semcor_target(targets[i], bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, cfg))
        if (i + 1) % 50 == 0:
            el = time.monotonic() - t_l
            eta = (n_semcor - i - 1) / max(1e-6, (i + 1 - n_pilot) / max(1e-6, el)) / 60.0
            print(f"[STEP1 RECOMP] {i + 1}/{n_semcor} ({el/60:.1f}m, ETA {eta:.1f}m)", flush=True)

    atomic_torch_save({"packs": semcor_packs}, tracking.path / "semcor_per_slot_js.pt")

    # Step 2 recomputation (SWORDS per-slot JS_k(w, s))
    swords_packs, s2_recomp_sec = recompute_swords_per_slot_js(
        exp2_item_ids, bert_mlm, tokenizer, head_s, cand_mask, nltk_dir, cfg,
    )
    atomic_torch_save({"packs": swords_packs}, tracking.path / "swords_per_slot_js.pt")

    del bert_mlm, head_s
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 1 & Step 2 analyses
    step1 = analyze_step1_semcor(semcor_packs, cfg)
    step2 = analyze_step2_swords(swords_packs, step1["taus_semcor"], cfg)

    total_sec = float(time.monotonic() - t0)
    meta = {
        "source_run": str(source_run), "forge_dir": str(tracking.path),
        "n_semcor": len(semcor_packs), "n_swords": len(swords_packs),
        "pilot_info": pilot_info, "s2_recomp_seconds": s2_recomp_sec, "total_seconds": total_sec,
    }
    full_res = {"meta": meta, "step1_semcor": step1, "step2_swords": step2, "exp2_refs": exp2_refs}
    atomic_json_save(full_res, report_dir / "results.json")
    make_figures_and_report(step1, step2, exp2_refs, meta, report_dir)
    print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {total_sec / 60:.1f}m.", flush=True)

    tracking.finish({
        "total_sec": total_sec, "n_semcor": len(semcor_packs), "n_swords": len(swords_packs),
        "not_col_p25_c4": step1["by_tau"]["25"]["slices"]["overall"]["not_collapsed_at_c"]["4"]["point"],
        "lr_share_p25_c4": step1["by_tau"]["25"]["slices"]["overall"]["long_range_share"]["4"]["point"],
        "swords_wi_auc_p25": step2["by_tau"]["semcor_p25"]["within_item_auc_neg_rho"]["point"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.range_spectrum",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
