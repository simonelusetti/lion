"""Shared primitives for far-class equivalence partitions, JS divergence, ordering-averaged marginalisation, and CIs."""
from collections import Counter
import math
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
import torch

from library.marginal import (
    bert_full_vocab_logits,
    run_batched_support,
    support_probs_and_logp_vec,
)


# ---------------------------------------------------------------------------
# Eligibility, slot cutoffs, and STOP sentinel
# ---------------------------------------------------------------------------

def check_stop_sentinel(repo_root):
    return (Path(repo_root) / "experiments" / "STOP").exists()


def is_punctuation_word(word):
    return not any(ch.isalnum() for ch in word)


def eligible_slot_mask(words, word_pieces, ids, cand_mask_cpu):
    """Identify eligible single-WP, non-punctuation, non-sentence-final (before [SEP]) word positions.
    Returns (elig_bool [W], excl_counts dict)."""
    W = len(words)
    elig = np.zeros(W, dtype=bool)
    excl = Counter()
    last_wp_before_sep = len(ids) - 2  # ids[-1] is [SEP]
    for wi in range(W):
        wps = word_pieces[wi]
        if len(wps) != 1:
            excl["multi_wp"] += 1
            continue
        wp = wps[0]
        if wp >= last_wp_before_sep or wi == W - 1:
            excl["last_before_sep"] += 1
            continue
        if is_punctuation_word(words[wi]):
            excl["punctuation"] += 1
            continue
        tid = int(ids[wp])
        if not bool(cand_mask_cpu[tid]):
            excl["special_or_unused"] += 1
            continue
        elig[wi] = True
    return elig, dict(excl)


def far_slot_indices(elig_bool, target_i, param="absolute", *, c=4, rho=0.2, f=4, exclude=()):
    """Return sorted eligible far word indices relative to target_i under absolute, relative, or farthest cutoff."""
    W = len(elig_bool)
    excl = set(exclude)
    excl.add(target_i)
    if param == "absolute":
        return [k for k in range(W) if k not in excl and elig_bool[k] and abs(k - target_i) >= c]
    if param == "relative":
        thr = float(rho) * float(W)
        return [k for k in range(W) if k not in excl and elig_bool[k] and abs(k - target_i) >= thr]
    if param == "farthest":
        left = [k for k in range(W) if k not in excl and elig_bool[k] and (target_i - k) >= 3]
        right = [k for k in range(W) if k not in excl and elig_bool[k] and (k - target_i) >= 3]
        left_pick = sorted(left)[:f]          # smallest k => farthest left
        right_pick = sorted(right)[-f:] if f > 0 else []  # largest k => farthest right
        return sorted(left_pick + right_pick)
    raise ValueError(f"Unknown far cutoff parametrisation: {param}")


def near_slot_indices(elig_bool, target_i, *, max_d=3, exclude=()):
    W = len(elig_bool)
    excl = set(exclude)
    excl.add(target_i)
    return [k for k in range(W) if k not in excl and elig_bool[k] and 1 <= abs(k - target_i) <= max_d]


# ---------------------------------------------------------------------------
# Candidate set construction (top-K + orig + extras, drop q < 0.005 except orig/protected)
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_candidates(bert_mlm, base_ids, pos_wp, orig_tid, cand_mask, mask_id, K,
                   *, extra_tids=(), min_q=0.005, mask_extra_wps=()):
    """Compute proposal q(X_pos | x with pos and mask_extra_wps masked), select top-K + orig + extra_tids,
    renormalise, drop q < min_q (keeping orig_tid and extra_tids), and renormalise again.
    Returns (cands_t [C], q_t [C] float64, n_before_drop, q_mass_topK)."""
    device = base_ids.device
    L = len(base_ids)
    m_ids = base_ids.clone()
    m_ids[pos_wp] = mask_id
    for ew in mask_extra_wps:
        m_ids[ew] = mask_id
    logits = bert_full_vocab_logits(
        bert_mlm, m_ids[None], torch.ones(1, L, dtype=torch.bool, device=device),
        torch.tensor([0], device=device), torch.tensor([pos_wp], device=device),
    )[0]
    probs = logits.masked_fill(~cand_mask, -torch.inf).double().softmax(-1)

    top_ids = probs.topk(int(K)).indices.tolist()
    protected = {int(orig_tid)} | {int(t) for t in extra_tids}
    # Preserve deterministic order: orig_tid at index 0!
    cands = [int(orig_tid)]
    seen = {int(orig_tid)}
    for t in extra_tids:
        ti = int(t)
        if ti not in seen:
            cands.append(ti); seen.add(ti)
    for t in top_ids:
        ti = int(t)
        if ti not in seen:
            cands.append(ti); seen.add(ti)

    ct0 = torch.tensor(cands, dtype=torch.long, device=device)
    raw_p = probs[ct0]
    q_mass = float(raw_p.sum().item())
    q0 = raw_p / raw_p.sum().clamp_min(1e-30)
    n_before = len(cands)

    keep = [i for i, t in enumerate(cands) if (t in protected) or (float(q0[i].item()) >= min_q)]
    ct = ct0[keep]
    q_kept = probs[ct]
    q_norm = q_kept / q_kept.sum().clamp_min(1e-30)
    return ct, q_norm, n_before, q_mass


# ---------------------------------------------------------------------------
# Masked single-site evaluations & JS divergence matrices (float64)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_masked_slots_for_candidates(bert_mlm, base_ids, var_wp, cands_t, readout_wps, head_s, mask_id, batch_size):
    """For every candidate c in cands_t [C] placed at var_wp and every readout slot k in readout_wps [R],
    evaluate p(Y_k | X_var = c, rest) with ONLY k masked (strictly obeying hard rule).
    Returns probs [C, R, M] in float64."""
    device = base_ids.device
    C = len(cands_t)
    R = len(readout_wps)
    M = head_s["E_S_f16"].shape[0]
    if C == 0 or R == 0:
        return torch.empty(C, R, M, dtype=torch.float64, device=device)

    L = len(base_ids)
    # Build C * R rows: row (c_i * R + r_i) has var_wp = cands_t[c_i] and readout_wps[r_i] = mask_id
    rows = base_ids[None, None, :].expand(C, R, L).reshape(C * R, L).clone()
    rows[:, var_wp] = cands_t.repeat_interleave(R)
    r_wps_t = torch.tensor(readout_wps, dtype=torch.long, device=device)
    r_wps_rep = r_wps_t.repeat(C)
    rows[torch.arange(C * R, device=device), r_wps_rep] = mask_id

    ls = run_batched_support(
        bert_mlm, rows, list(range(C * R)), r_wps_rep.tolist(), head_s, batch_size,
    )
    p, _ = support_probs_and_logp_vec(ls, torch.full((C * R,), -1, dtype=torch.long, device=device))
    return p.view(C, R, M)


def js_divergence_matrix(probs):
    """Vectorized exact float64 pairwise JS divergence [C, C] (in nats) for probs [C, M]."""
    p = probs.double().clamp_min(1e-30)
    log_p = p.log()
    m = 0.5 * (p[:, None, :] + p[None, :, :])
    log_m = m.clamp_min(1e-30).log()
    kl_pm = (p[:, None, :] * (log_p[:, None, :] - log_m)).sum(-1)
    kl_qm = (p[None, :, :] * (log_p[None, :, :] - log_m)).sum(-1)
    js = 0.5 * (kl_pm + kl_qm)
    js.fill_diagonal_(0.0)
    return js.clamp_min(0.0)


def kl_div_single(p, q):
    """KL(p || q) in nats for float64 vectors [..., M]."""
    pc = p.double().clamp_min(1e-30)
    qc = q.double().clamp_min(1e-30)
    return (pc * (pc.log() - qc.log())).sum(-1).clamp_min(0.0)


# ---------------------------------------------------------------------------
# Ordering-averaged joint marginalisation (8 draws or exact <= 512)
# ---------------------------------------------------------------------------

@torch.no_grad()
def ordering_averaged_two_slot_draws(bert_mlm, base_ids, wp_a, wp_b, extra_mask_wps, cand_mask, mask_id, n_draws=8, rng=None):
    """Sample n_draws joint pairs (x'_a, x'_b) from ordering-averaged sequential q with a, b, extra_mask_wps masked.
    Half of draws use order (a -> b), half use order (b -> a). Returns (draws_a [n_draws], draws_b [n_draws]) LongTensors."""
    device = base_ids.device
    L = len(base_ids)
    n1 = n_draws // 2
    n2 = n_draws - n1
    if rng is None:
        rng = np.random.default_rng(0)

    # Mask a, b, and extra_mask_wps
    m_both = base_ids.clone()
    m_both[wp_a] = mask_id
    m_both[wp_b] = mask_id
    for ew in extra_mask_wps:
        m_both[ew] = mask_id

    # Marginals q(a | a,b,extra masked) and q(b | a,b,extra masked) in ONE pass!
    lg = bert_full_vocab_logits(
        bert_mlm, m_both[None].expand(2, L), torch.ones(2, L, dtype=torch.bool, device=device),
        torch.tensor([0, 1], device=device), torch.tensor([wp_a, wp_b], device=device),
    )
    qa = lg[0].masked_fill(~cand_mask, -torch.inf).double().softmax(-1).cpu().numpy()
    qb = lg[1].masked_fill(~cand_mask, -torch.inf).double().softmax(-1).cpu().numpy()
    qa /= qa.sum(); qb /= qb.sum()
    V = len(qa)

    a1 = rng.choice(V, size=n1, p=qa)
    b2 = rng.choice(V, size=n2, p=qb)

    # Conditionals: fill a1 -> sample b1; fill b2 -> sample a2 (all in ONE batched pass!)
    cond_rows = m_both[None].expand(n_draws, L).clone()
    cond_rows[:n1, wp_a] = torch.tensor(a1, dtype=torch.long, device=device)
    cond_rows[n1:, wp_b] = torch.tensor(b2, dtype=torch.long, device=device)
    cond_pos = torch.tensor([wp_b] * n1 + [wp_a] * n2, dtype=torch.long, device=device)
    lg_c = bert_full_vocab_logits(
        bert_mlm, cond_rows, torch.ones(n_draws, L, dtype=torch.bool, device=device),
        torch.arange(n_draws, device=device), cond_pos,
    )
    qc = lg_c.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1).cpu().numpy()

    b1 = np.array([rng.choice(V, p=qc[i] / qc[i].sum()) for i in range(n1)], dtype=np.int64)
    a2 = np.array([rng.choice(V, p=qc[n1 + i] / qc[n1 + i].sum()) for i in range(n2)], dtype=np.int64)

    da = torch.tensor(np.concatenate([a1, a2]), dtype=torch.long, device=device)
    db = torch.tensor(np.concatenate([b1, b2]), dtype=torch.long, device=device)
    return da, db


@torch.no_grad()
def ordering_averaged_two_slot_exact_q(bert_mlm, base_ids, wp_a, wp_b, cands_a, cands_b, extra_mask_wps, cand_mask, mask_id, batch_size):
    """Exact ordering-averaged joint distribution q(x'_a, x'_b) over cands_a x cands_b [Ca, Cb] in float64,
    with wp_a, wp_b, and extra_mask_wps masked during proposal steps."""
    device = base_ids.device
    L = len(base_ids)
    Ca, Cb = len(cands_a), len(cands_b)

    m_both = base_ids.clone()
    m_both[wp_a] = mask_id
    m_both[wp_b] = mask_id
    for ew in extra_mask_wps:
        m_both[ew] = mask_id

    # Marginals at a and b
    lg_m = bert_full_vocab_logits(
        bert_mlm, m_both[None].expand(2, L), torch.ones(2, L, dtype=torch.bool, device=device),
        torch.tensor([0, 1], device=device), torch.tensor([wp_a, wp_b], device=device),
    )
    pa = lg_m[0].masked_fill(~cand_mask, -torch.inf).double().softmax(-1)[cands_a]
    pa = pa / pa.sum().clamp_min(1e-30)
    pb = lg_m[1].masked_fill(~cand_mask, -torch.inf).double().softmax(-1)[cands_b]
    pb = pb / pb.sum().clamp_min(1e-30)

    # Conditionals: Ca rows with a filled (read b) + Cb rows with b filled (read a)
    rows_a = m_both[None].expand(Ca, L).clone()
    rows_a[:, wp_a] = cands_a
    rows_b = m_both[None].expand(Cb, L).clone()
    rows_b[:, wp_b] = cands_b
    all_r = torch.cat((rows_a, rows_b), dim=0)
    all_p = torch.tensor([wp_b] * Ca + [wp_a] * Cb, dtype=torch.long, device=device)
    lg_c = bert_full_vocab_logits(
        bert_mlm, all_r, torch.ones(Ca + Cb, L, dtype=torch.bool, device=device),
        torch.arange(Ca + Cb, device=device), all_p,
    )
    qc = lg_c.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)
    p_b_given_a = qc[:Ca][:, cands_b]
    p_b_given_a = p_b_given_a / p_b_given_a.sum(-1, keepdim=True).clamp_min(1e-30)  # [Ca, Cb]
    p_a_given_b = qc[Ca:][:, cands_a]
    p_a_given_b = p_a_given_b / p_a_given_b.sum(-1, keepdim=True).clamp_min(1e-30)  # [Cb, Ca]

    q_ab = pa[:, None] * p_b_given_a          # [Ca, Cb]
    q_ba = pb[None, :] * p_a_given_b.T        # [Ca, Cb]
    q_avg = 0.5 * (q_ab + q_ba)
    return q_avg / q_avg.sum().clamp_min(1e-30)


# ---------------------------------------------------------------------------
# Clustering (average-linkage & exact-nesting single-linkage) + ARI null + CIs
# ---------------------------------------------------------------------------

def cluster_average_linkage(D_mat, m):
    """Average-linkage hierarchical clustering cut into m clusters -> 0-indexed int array [C]."""
    D = np.asarray(D_mat, dtype=np.float64)
    C = D.shape[0]
    if C <= 1:
        return np.zeros(C, dtype=np.int32)
    if C <= m:
        return np.arange(C, dtype=np.int32)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    D = np.maximum(0.0, D)
    Z = linkage(squareform(D, checks=False), method="average")
    labs = fcluster(Z, t=int(m), criterion="maxclust")
    _, inv = np.unique(labs, return_inverse=True)
    return inv.astype(np.int32)


def cluster_single_linkage_threshold(D_mat, tau):
    """Exact single-linkage clustering at threshold tau via connected components on D <= tau.
    Guarantees strict mathematical nesting when D decreases monotonically."""
    D = np.asarray(D_mat, dtype=np.float64)
    C = D.shape[0]
    adj = (D <= float(tau))
    labels = np.full(C, -1, dtype=np.int32)
    cid = 0
    for i in range(C):
        if labels[i] >= 0:
            continue
        stack = [i]
        labels[i] = cid
        while stack:
            u = stack.pop()
            nbrs = np.where(adj[u])[0]
            for v in nbrs:
                if labels[v] < 0:
                    labels[v] = cid
                    stack.append(int(v))
        cid += 1
    return labels


def verify_partition_refines(labels_fine, labels_coarse):
    """Return True iff every cluster in labels_fine is a subset of a single cluster in labels_coarse."""
    mapping = {}
    for lf, lc in zip(labels_fine, labels_coarse):
        lf_i, lc_i = int(lf), int(lc)
        if lf_i in mapping and mapping[lf_i] != lc_i:
            return False
        mapping[lf_i] = lc_i
    return True


def null_ari_same_sizes(labels_a, labels_b, n_null=200, rng=None):
    """Compute n_null ARI values between labels_a and random permutations of labels_b (preserving exact cluster sizes)."""
    if rng is None:
        rng = np.random.default_rng(0)
    la = np.asarray(labels_a)
    lb = np.asarray(labels_b)
    out = np.empty(n_null, dtype=np.float64)
    for k in range(n_null):
        out[k] = adjusted_rand_score(la, rng.permutation(lb))
    return out


def bootstrap_ci(values, n_resamples=2000, stat="mean", seed=0):
    """Bootstrap 95% CI over targets (1D array, ignoring NaNs)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0, "point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    fn = np.mean if stat == "mean" else np.median
    pt = float(fn(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boots = np.mean(arr[idx], axis=1) if stat == "mean" else np.median(arr[idx], axis=1)
    return {
        "n": int(len(arr)),
        "point": pt,
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
    }
