"""Experiment far_tail: Characterizing the heavy tail of long-range JS effects (SemCor + SWORDS)."""
from collections import Counter, defaultdict, deque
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
from scipy.stats import spearmanr
import spacy
from spacy.tokens import Doc
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import (
    bootstrap_ci,
    eligible_slot_mask,
    eval_masked_slots_for_candidates,
    get_candidates,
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
# Helpers: SWORDS windowing, cluster bootstrap, spaCy parse & morphology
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
                lo -= 1
                used += per_w[lo]
            elif cr:
                hi += 1
                used += per_w[hi]
        words = words[lo:hi + 1]
        twi = twi - lo
        enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
        ids = enc["input_ids"]
        while len(ids) > max_len and len(words) > 1:
            if twi > len(words) - 1 - twi:
                words = words[1:]
                twi -= 1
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


def _quantiles(arr):
    a = np.asarray([x for x in arr if np.isfinite(x)], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0}
    out = {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
    }
    for q in (10, 25, 50, 75, 90, 95, 98, 99):
        out[f"p{q}"] = float(np.percentile(a, q))
    return out


def _top_share(arr, frac):
    a = np.asarray([x for x in arr if np.isfinite(x) and x >= 0.0], dtype=np.float64)
    if len(a) == 0 or a.sum() <= 0:
        return {"k": 0, "share": float("nan"), "threshold": float("nan")}
    k = max(1, int(np.ceil(len(a) * frac)))
    s = np.sort(a)[::-1]
    return {"k": int(k), "n": int(len(a)), "share": float(s[:k].sum() / s.sum()), "threshold": float(s[k - 1])}


def cluster_bootstrap_ci(values, cluster_ids, n_boot=2000, stat="mean", seed=0):
    """Cluster bootstrap 95% CI over target/item clusters for swap- or target-level values."""
    vals = np.asarray(values, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    ok = np.isfinite(vals)
    vals = vals[ok]
    cids = cids[ok]
    if len(vals) == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "n_clusters": 0}

    pt = float(vals.mean() if stat == "mean" else np.median(vals))
    uniq, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq)
    if n_c < 2:
        return {"point": pt, "ci_low": pt, "ci_high": pt, "n": int(len(vals)), "n_clusters": int(n_c)}

    rng = np.random.default_rng(seed)
    if stat == "mean":
        # Fast exact weighted cluster mean: sample cluster multiplicities
        c_sums = np.bincount(inv, weights=vals, minlength=n_c)
        c_cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        num = c_sums[idx].sum(axis=1)
        den = c_cnts[idx].sum(axis=1)
        boots = num / np.maximum(1.0, den)
    else:
        # Median over cluster-resampled elements
        members = [vals[inv == ci] for ci in range(n_c)]
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            pick = rng.integers(0, n_c, size=n_c)
            boots[b] = float(np.median(np.concatenate([members[p] for p in pick])))

    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": pt, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(vals)), "n_clusters": int(n_c)}


def cluster_spearman_ci(x, y, cluster_ids, n_boot=2000, seed=0):
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv, cids = xv[ok], yv[ok], cids[ok]
    if len(xv) < 3:
        return {"rho": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": int(len(xv))}
    rho_pt = float(spearmanr(xv, yv).statistic)
    uniq, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq)
    if n_c < 3:
        return {"rho": rho_pt, "ci_low": rho_pt, "ci_high": rho_pt, "n": int(len(xv)), "n_clusters": int(n_c)}

    # Group elements per cluster for exact cluster bootstrap
    cx = [xv[inv == ci] for ci in range(n_c)]
    cy = [yv[inv == ci] for ci in range(n_c)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    if len(xv) == n_c:
        # 1-to-1 target level: fast array indexing
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        for b in range(n_boot):
            boots[b] = float(spearmanr(xv[idx[b]], yv[idx[b]]).statistic)
    else:
        for b in range(n_boot):
            pick = rng.integers(0, n_c, size=n_c)
            bx = np.concatenate([cx[p] for p in pick])
            by = np.concatenate([cy[p] for p in pick])
            boots[b] = float(spearmanr(bx, by).statistic)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"rho": rho_pt, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(xv)), "n_clusters": int(n_c)}


def dep_tree_path_length(doc, i, j):
    """Shortest path length in undirected dependency graph between doc[i] and doc[j]."""
    if i == j:
        return 0
    adj = defaultdict(list)
    for tok in doc:
        if tok.head.i != tok.i:
            adj[tok.i].append(tok.head.i)
            adj[tok.head.i].append(tok.i)
    seen = {i}
    q = deque([(i, 0)])
    while q:
        u, d = q.popleft()
        for v in adj[u]:
            if v == j:
                return d + 1
            if v not in seen:
                seen.add(v)
                q.append((v, d + 1))
    return -1  # disconnected (multi-sentence window)


def is_agreeing_verb(doc, twi, k_star):
    """True if k_star is a VERB/AUX agreeing with target twi (subject/predicate or aux of target's predicate)."""
    tk = doc[k_star]
    tw = doc[twi]
    if tk.pos_ not in ("VERB", "AUX"):
        return False
    # Case 1: target is subject/expl of k_star directly
    if tw.dep_ in ("nsubj", "nsubjpass", "expl") and tw.head.i == k_star:
        return True
    # Case 2: target is subject of a verb V, and k_star is an AUX attached to V (or vice versa)
    if tw.dep_ in ("nsubj", "nsubjpass", "expl") and tk.dep_ in ("aux", "auxpass", "cop") and tk.head.i == tw.head.i:
        return True
    # Case 3: k_star is a finite verb whose subject is a descendant/head of target (e.g., head noun of NP)
    if tk.dep_ in ("aux", "auxpass") and tk.head.i == twi:
        return True
    if tw.pos_ in ("VERB", "AUX") and tk.dep_ in ("conj",) and tk.head.i == twi:
        return True
    # Case 4: k_star is subject's head verb and target is compound/det/amod directly inside subject NP? Keep strict: direct subj or shared clause head
    if tw.head.dep_ in ("nsubj", "nsubjpass") and (tw.head.head.i == k_star or (tk.dep_ in ("aux", "auxpass") and tk.head.i == tw.head.head.i)):
        return True
    return False


def is_coordinated_pair(doc, twi, k_star):
    """True if k_star is coordinated with twi (connected via conj chain)."""
    # Climb conj edges from both tokens to see if they share a coordination head
    def conj_root(idx):
        cur = doc[idx]
        steps = 0
        while cur.dep_ == "conj" and cur.head.i != cur.i and steps < 20:
            cur = cur.head
            steps += 1
        return cur.i
    return (doc[k_star].dep_ == "conj" or doc[twi].dep_ == "conj") and conj_root(twi) == conj_root(k_star)


def _morph_diff_flags(tok_w, tok_x):
    """Compare spaCy morphological features Number, Gender, Person, Tense between original w and candidate x."""
    mw, mx = tok_w.morph, tok_x.morph
    def _diff(feat, pron_spec=False):
        vw = set(mw.get(feat))
        vx = set(mx.get(feat))
        if vw and vx and vw != vx:
            return True
        if pron_spec and tok_w.pos_ == "PRON" and tok_x.pos_ == "PRON" and vw != vx:
            return True
        return False
    dn = _diff("Number")
    dg = _diff("Gender", pron_spec=True)
    dp = _diff("Person", pron_spec=True)
    dt = _diff("Tense")
    return {
        "diff_number": dn,
        "diff_gender": dg,
        "diff_person": dp,
        "diff_tense": dt,
        "any_morph_diff": dn or dg or dp or dt,
    }


def _surface_flags(word, pos, is_sent_initial):
    is_num = (pos == "NUM") or any(ch.isdigit() for ch in word)
    is_cap = len(word) > 0 and word[0].isupper()
    return {
        "pron": pos == "PRON",
        "det": pos == "DET",
        "num": is_num,
        "propn": pos == "PROPN",
        "cap": is_cap,
        "cap_noninit": is_cap and (not is_sent_initial),
        "propn_or_cap": (pos == "PROPN") or is_cap,
        "nonalpha": not word.isalpha(),
    }


# ---------------------------------------------------------------------------
# Stage 0: Reconstruct candidate token IDs, q weights, and sentences (GPU, ~3s)
# ---------------------------------------------------------------------------

@torch.no_grad()
def load_and_align_corpora(bert_mlm, tokenizer, cand_mask, cfg):
    """Align SemCor (400) and SWORDS (978) per-slot JS caches with exact words, cand_tids, and q."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    tc = cfg.tail
    K = int(tc.k_candidates)
    min_q = float(tc.min_q)
    mask_id = tokenizer.mask_token_id
    cand_cpu = cand_mask.detach().cpu().numpy()

    # --- SemCor 400 ---
    s1_packs = torch.load(cfg.paths.semcor_js_path, map_location="cpu", weights_only=False)["packs"]
    e1_targets = torch.load(cfg.paths.exp1_targets_path, map_location="cpu", weights_only=False)["targets"]
    e1_map = {t["target_id"]: t for t in e1_targets}
    js_fits_obj = torch.load(cfg.paths.js_decay_path, map_location="cpu", weights_only=False)
    fit_map = {f["target_id"]: f for f in js_fits_obj["per_target_fits"]}

    semcor_items = []
    max_q_err = 0.0
    for pack in s1_packs:
        tid = pack["target_id"]
        rec = e1_map[tid]
        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        twi = rec["target_wi"]
        fwp = rec["target_wp"]
        orig_tid = rec["orig_tid"]
        wps = rec["word_pieces"]

        aligned_readouts = []
        for r in pack["readouts"]:
            j_wi = twi + int(r["j_offset"])
            j_wp = wps[j_wi][0]
            cands_t, q_t, _, _ = get_candidates(
                bert_mlm, base, fwp, orig_tid, cand_mask, mask_id, K, min_q=min_q, mask_extra_wps=(j_wp,),
            )
            q_np = q_t.cpu().numpy()
            assert len(cands_t) == len(r["q"]), f"SemCor cand len mismatch on {tid} j={r['j_offset']}"
            err = float(np.max(np.abs(q_np - r["q"])))
            max_q_err = max(max_q_err, err)
            assert err < 2e-3, f"SemCor q mismatch {err} on {tid} j={r['j_offset']}"
            cand_ids = cands_t.tolist()
            aligned_readouts.append({
                "j_offset": int(r["j_offset"]),
                "j_wi": int(j_wi),
                "offsets_k": r["offsets_k"],          # [n_sk] signed k - twi
                "js_stack": r["js_stack"],            # [n_sk, Ci, Ci] float32
                "q": r["q"],                          # [Ci] float64
                "cand_ids": cand_ids,                 # [Ci], index 0 = orig_tid
                "cand_words": tokenizer.convert_ids_to_tokens(cand_ids),
            })

        semcor_items.append({
            "corpus": "semcor",
            "item_id": tid,
            "words": list(rec["words"]),
            "ids": list(rec["ids"]),
            "word_pieces": list(rec["word_pieces"]),
            "elig": list(rec["elig"]),
            "sent_len": int(rec["sent_len"]),
            "target_wi": int(twi),
            "target_wp": int(fwp),
            "orig_tid": int(orig_tid),
            "orig_word": rec["word"],
            "semcor_pos_tag": rec["pos_tag"],
            "pos_group": rec["pos_group"],
            "js_decay_fit": fit_map.get(tid),
            "readouts": aligned_readouts,
        })

    # --- SWORDS 978 ---
    s2_packs = torch.load(cfg.paths.swords_js_path, map_location="cpu", weights_only=False)["packs"]
    wanted = {p["item_id"] for p in s2_packs}
    assets = absolute(cfg.paths.assets_dir)
    max_len = int(cfg.encoder.max_length)
    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str

    def _swp(w):
        ids = tokenizer(w, add_special_tokens=False)["input_ids"]
        return int(ids[0]) if len(ids) == 1 and bool(cand_cpu[ids[0]]) else -1

    raw_swords = {}
    for split in ("dev", "test"):
        with gzip.open(assets / f"swords-v1.1_{split}.json.gz", "rt") as f:
            data = json.load(f)
        subs_by_t = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            labs = data["substitute_labels"][sid]
            subs_by_t[sub["target_id"]].append((sub["substitute"], labs.count("TRUE") / max(1, len(labs))))
        for tid_s, tinfo in data["targets"].items():
            iid = f"{split}/{tid_s}"
            if iid not in wanted:
                continue
            orig_w = tinfo["target"]
            orig_tid = _swp(orig_w)
            ctx = data["contexts"][tinfo["context_id"]]["context"]
            off_s = int(tinfo["offset"])
            off_e = off_s + len(orig_w)
            spans = pretok(ctx)
            words = [w for w, _ in spans]
            twi = next(wi for wi, (w, (a, b)) in enumerate(spans) if (a <= off_s and b >= off_e and w == orig_w) or (a == off_s and w == orig_w))
            w_sub, ids, wps, new_twi = _window_around_target(tokenizer, words, twi, max_len=max_len)
            elig, _ = eligible_slot_mask(w_sub, wps, ids, cand_cpu)
            sub_map = {}
            for sw, sc in subs_by_t.get(tid_s, []):
                st = _swp(sw)
                if st >= 0 and st != orig_tid and (st not in sub_map or sc > sub_map[st][1]):
                    sub_map[st] = (sw, float(sc))
            raw_swords[iid] = {
                "words": list(w_sub), "ids": list(ids), "word_pieces": list(wps),
                "elig": [bool(x) for x in elig], "sent_len": len(w_sub),
                "target_wi": int(new_twi), "target_wp": int(wps[new_twi][0]),
                "orig_tid": int(orig_tid), "orig_word": orig_w, "subs": sub_map,
            }

    swords_items = []
    for pack in s2_packs:
        iid = pack["item_id"]
        it = raw_swords[iid]
        base = torch.tensor(it["ids"], dtype=torch.long, device=device)
        twi, fwp, orig_tid = it["target_wi"], it["target_wp"], it["orig_tid"]
        elig = it["elig"]
        sub_tids = sorted(it["subs"].keys())
        cands_t, q_t, _, _ = get_candidates(
            bert_mlm, base, fwp, orig_tid, cand_mask, mask_id, K, extra_tids=sub_tids, min_q=min_q,
        )
        all_k = [k for k in range(len(elig)) if elig[k] and k != twi]
        offsets_k = np.array([k - twi for k in all_k], dtype=np.int32)
        assert len(all_k) == pack["js_w_to_s"].shape[0], f"SWORDS slot len mismatch on {iid}"
        assert len(cands_t) - 1 == pack["js_w_to_s"].shape[1], f"SWORDS cand len mismatch on {iid}"
        cand_ids = cands_t.tolist()
        swords_items.append({
            "corpus": "swords",
            "item_id": iid,
            "words": it["words"],
            "ids": it["ids"],
            "word_pieces": it["word_pieces"],
            "elig": elig,
            "sent_len": it["sent_len"],
            "target_wi": twi,
            "target_wp": fwp,
            "orig_tid": orig_tid,
            "orig_word": it["orig_word"],
            "semcor_pos_tag": None,
            "pos_group": None,
            "offsets_k": offsets_k,
            "js_w_to_s": pack["js_w_to_s"],          # [R, C-1] float32
            "sub_scores": pack["sub_scores"],        # [C-1] float32
            "rels": list(pack["rels"]),              # [C-1]
            "cand_ids": cand_ids,                    # [C], index 0 = orig_tid
            "cand_words": tokenizer.convert_ids_to_tokens(cand_ids),
            "q": q_t.cpu().numpy().astype(np.float64),  # [C]
        })

    print(
        f"[ALIGN DONE] SemCor={len(semcor_items)} (max q err={max_q_err:.2e}), "
        f"SWORDS={len(swords_items)} in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )
    return semcor_items, swords_items


# ---------------------------------------------------------------------------
# Part 1: Build target-level and swap-level tables & rankings
# ---------------------------------------------------------------------------

def build_target_and_swap_records(semcor_items, swords_items, cfg):
    far_min = int(cfg.tail.far_min)
    far_max = int(cfg.tail.far_max)
    n_top_slots = int(cfg.tail.n_top_slots)

    targets = []
    swaps = []

    # --- SemCor ---
    for item in semcor_items:
        twi = item["target_wi"]
        W = item["sent_len"]

        # Target-level D_target(k) per signed offset k, averaged across readouts where k != j
        d_by_off = defaultdict(list)
        # Swap-level: group by cand_tid across readouts
        swap_js_by_cand = defaultdict(lambda: defaultdict(list))
        swap_q_by_cand = defaultdict(list)
        swap_readouts_by_cand = defaultdict(list)
        swap_word_by_cand = {}

        for r in item["readouts"]:
            offs = r["offsets_k"]
            js_stack = r["js_stack"].astype(np.float64)  # [n_sk, Ci, Ci]
            q = r["q"].astype(np.float64)
            Ci = len(q)
            if Ci < 2:
                continue
            q_other = q[1:]
            q_sum = float(q_other.sum())
            if q_sum > 1e-30:
                d_tgt = (js_stack[:, 0, 1:] * q_other[None, :]).sum(axis=1) / q_sum  # [n_sk]
                for oi, off in enumerate(offs):
                    d_by_off[int(off)].append(float(d_tgt[oi]))

            for ci in range(1, Ci):
                ctid = int(r["cand_ids"][ci])
                swap_word_by_cand[ctid] = r["cand_words"][ci]
                swap_q_by_cand[ctid].append(float(q[ci]))
                swap_readouts_by_cand[ctid].append(int(r["j_offset"]))
                for oi, off in enumerate(offs):
                    swap_js_by_cand[ctid][int(off)].append(float(js_stack[oi, 0, ci]))

        # Aggregate target-level
        slot_d = {off: float(np.mean(vs)) for off, vs in d_by_off.items()}
        far_slots = [(off, val) for off, val in slot_d.items() if far_min <= abs(off) <= far_max]
        near_vals = [val for off, val in slot_d.items() if abs(off) == 1]
        if far_slots:
            far_vals = np.array([v for _, v in far_slots], dtype=np.float64)
            far_val = float(far_vals.mean())
            far_sum = float(far_vals.sum())
            best_idx = int(np.argmax(far_vals))
            k_star_off = int(far_slots[best_idx][0])
            k_star_wi = twi + k_star_off
            conc_val = float(far_vals[best_idx] / far_sum) if far_sum > 1e-30 else float("nan")
        else:
            far_val, k_star_off, k_star_wi, conc_val = float("nan"), None, None, float("nan")
        near_val = float(np.mean(near_vals)) if near_vals else float("nan")
        rel_val = float(far_val / near_val) if (np.isfinite(far_val) and np.isfinite(near_val) and near_val > 1e-30) else float("nan")

        targets.append({
            "corpus": "semcor",
            "item_id": item["item_id"],
            "target_key": f"semcor::{item['item_id']}",
            "orig_word": item["orig_word"],
            "orig_tid": item["orig_tid"],
            "semcor_pos_tag": item["semcor_pos_tag"],
            "pos_group": item["pos_group"],
            "sent_len": W,
            "target_wi": twi,
            "dist_left": twi,
            "dist_right": W - 1 - twi,
            "min_edge_dist": min(twi, W - 1 - twi),
            "far": far_val,
            "near": near_val,
            "rel": rel_val,
            "conc": conc_val,
            "k_star_off": k_star_off,
            "k_star_wi": k_star_wi,
            "n_far_slots": len(far_slots),
            "js_decay_fit": item["js_decay_fit"],
        })

        # Aggregate swap-level
        for ctid, off_dict in swap_js_by_cand.items():
            s_slot = {off: float(np.mean(vs)) for off, vs in off_dict.items()}
            s_far = [(off, val) for off, val in s_slot.items() if far_min <= abs(off) <= far_max]
            s_near = [val for off, val in s_slot.items() if abs(off) == 1]
            if not s_far:
                continue
            s_far.sort(key=lambda t: t[1], reverse=True)
            fv = np.array([v for _, v in s_far], dtype=np.float64)
            f_mean = float(fv.mean())
            f_sum = float(fv.sum())
            conc_s = float(fv[0] / f_sum) if f_sum > 1e-30 else float("nan")
            n_mean = float(np.mean(s_near)) if s_near else float("nan")
            r_val = float(f_mean / n_mean) if (np.isfinite(n_mean) and n_mean > 1e-30) else float("nan")
            swaps.append({
                "corpus": "semcor",
                "item_id": item["item_id"],
                "target_key": f"semcor::{item['item_id']}",
                "orig_word": item["orig_word"],
                "orig_tid": item["orig_tid"],
                "cand_word": swap_word_by_cand[ctid],
                "cand_tid": ctid,
                "q": float(np.mean(swap_q_by_cand[ctid])),
                "readout_js": sorted(set(swap_readouts_by_cand[ctid])),
                "sub_score": -1.0,
                "wn_rel": None,
                "semcor_pos_tag": item["semcor_pos_tag"],
                "sent_len": W,
                "target_wi": twi,
                "dist_left": twi,
                "dist_right": W - 1 - twi,
                "min_edge_dist": min(twi, W - 1 - twi),
                "far": f_mean,
                "near": n_mean,
                "rel": r_val,
                "conc": conc_s,
                "k_star_off": int(s_far[0][0]),
                "k_star_wi": twi + int(s_far[0][0]),
                "k_star_js": float(s_far[0][1]),
                "top_far_slots": [(int(off), twi + int(off), float(val)) for off, val in s_far[:n_top_slots]],
                "n_far_slots": len(s_far),
            })

    # --- SWORDS ---
    for item in swords_items:
        twi = item["target_wi"]
        W = item["sent_len"]
        offs = item["offsets_k"]
        js = item["js_w_to_s"].astype(np.float64)  # [R, C-1]
        q = item["q"].astype(np.float64)           # [C]
        n_c = js.shape[1]
        if n_c == 0:
            continue

        q_other = q[1:]
        q_sum = float(q_other.sum())
        d_tgt = (js * q_other[None, :]).sum(axis=1) / max(1e-30, q_sum)  # [R]
        abs_o = np.abs(offs)
        m_far = (abs_o >= far_min) & (abs_o <= far_max)
        m_near = abs_o == 1

        if m_far.any():
            f_idx = np.flatnonzero(m_far)
            fv = d_tgt[f_idx]
            far_val = float(fv.mean())
            f_sum = float(fv.sum())
            bi = int(np.argmax(fv))
            k_star_off = int(offs[f_idx[bi]])
            k_star_wi = twi + k_star_off
            conc_val = float(fv[bi] / f_sum) if f_sum > 1e-30 else float("nan")
        else:
            far_val, k_star_off, k_star_wi, conc_val = float("nan"), None, None, float("nan")
        near_val = float(d_tgt[m_near].mean()) if m_near.any() else float("nan")
        rel_val = float(far_val / near_val) if (np.isfinite(far_val) and np.isfinite(near_val) and near_val > 1e-30) else float("nan")

        targets.append({
            "corpus": "swords",
            "item_id": item["item_id"],
            "target_key": f"swords::{item['item_id']}",
            "orig_word": item["orig_word"],
            "orig_tid": item["orig_tid"],
            "semcor_pos_tag": None,
            "pos_group": None,
            "sent_len": W,
            "target_wi": twi,
            "dist_left": twi,
            "dist_right": W - 1 - twi,
            "min_edge_dist": min(twi, W - 1 - twi),
            "far": far_val,
            "near": near_val,
            "rel": rel_val,
            "conc": conc_val,
            "k_star_off": k_star_off,
            "k_star_wi": k_star_wi,
            "n_far_slots": int(m_far.sum()),
            "js_decay_fit": None,
        })

        if m_far.any():
            f_idx = np.flatnonzero(m_far)
            for ci in range(n_c):
                fv = js[f_idx, ci]
                order = np.argsort(fv)[::-1]
                f_mean = float(fv.mean())
                f_sum = float(fv.sum())
                conc_s = float(fv[order[0]] / f_sum) if f_sum > 1e-30 else float("nan")
                n_mean = float(js[m_near, ci].mean()) if m_near.any() else float("nan")
                r_val = float(f_mean / n_mean) if (np.isfinite(n_mean) and n_mean > 1e-30) else float("nan")
                top_slots = [
                    (int(offs[f_idx[oi]]), twi + int(offs[f_idx[oi]]), float(fv[oi]))
                    for oi in order[:n_top_slots]
                ]
                swaps.append({
                    "corpus": "swords",
                    "item_id": item["item_id"],
                    "target_key": f"swords::{item['item_id']}",
                    "orig_word": item["orig_word"],
                    "orig_tid": item["orig_tid"],
                    "cand_word": item["cand_words"][ci + 1],
                    "cand_tid": int(item["cand_ids"][ci + 1]),
                    "q": float(q[ci + 1]),
                    "readout_js": [],
                    "sub_score": float(item["sub_scores"][ci]),
                    "wn_rel": item["rels"][ci],
                    "semcor_pos_tag": None,
                    "sent_len": W,
                    "target_wi": twi,
                    "dist_left": twi,
                    "dist_right": W - 1 - twi,
                    "min_edge_dist": min(twi, W - 1 - twi),
                    "far": f_mean,
                    "near": n_mean,
                    "rel": r_val,
                    "conc": conc_s,
                    "k_star_off": top_slots[0][0],
                    "k_star_wi": top_slots[0][1],
                    "k_star_js": top_slots[0][2],
                    "top_far_slots": top_slots,
                    "n_far_slots": int(len(f_idx)),
                })

    return targets, swaps


def summarize_part1(targets, swaps, cfg):
    n_boot = int(cfg.tail.n_bootstrap)

    def _summarize_group(rows, label, seed_base):
        fars = [r["far"] for r in rows]
        nears = [r["near"] for r in rows]
        rels = [r["rel"] for r in rows]
        concs = [r["conc"] for r in rows]
        cids = [r["target_key"] for r in rows]

        valid_far = [r for r in rows if np.isfinite(r["far"])]
        valid_rel = [r for r in rows if np.isfinite(r["rel"])]
        by_far = sorted(valid_far, key=lambda r: r["far"], reverse=True)
        by_rel = sorted(valid_rel, key=lambda r: r["rel"], reverse=True)

        k2_far = max(1, int(np.ceil(0.02 * len(by_far))))
        k2_rel = max(1, int(np.ceil(0.02 * len(by_rel))))
        k1_far = max(1, int(np.ceil(0.01 * len(by_far))))
        k1_rel = max(1, int(np.ceil(0.01 * len(by_rel))))

        def _slim(r):
            d = {
                "corpus": r["corpus"], "item_id": r["item_id"], "orig_word": r["orig_word"],
                "far": r["far"], "near": r["near"], "rel": r["rel"], "conc": r["conc"],
                "k_star_off": r["k_star_off"],
            }
            if "cand_word" in r:
                d["cand_word"] = r["cand_word"]
                d["q"] = r["q"]
            return d

        return {
            "label": label,
            "n_total": len(rows),
            "n_valid_far": len(valid_far),
            "n_valid_rel": len(valid_rel),
            "dist_far": _quantiles(fars),
            "dist_near": _quantiles(nears),
            "dist_rel": _quantiles(rels),
            "dist_conc": _quantiles(concs),
            "top2pct_share_far": _top_share(fars, 0.02),
            "top1pct_share_far": _top_share(fars, 0.01),
            "spearman_far_near": cluster_spearman_ci(fars, nears, cids, n_boot=n_boot, seed=seed_base),
            "top2pct_by_far": [_slim(r) for r in by_far[:k2_far]],
            "top2pct_by_rel": [_slim(r) for r in by_rel[:k2_rel]],
            "top1pct_by_far_count": k1_far,
            "top1pct_by_rel_count": k1_rel,
            "top1pct_by_far_head": [_slim(r) for r in by_far[:min(25, k1_far)]],
            "top1pct_by_rel_head": [_slim(r) for r in by_rel[:min(25, k1_rel)]],
        }

    out = {
        "targets": {
            "semcor": _summarize_group([r for r in targets if r["corpus"] == "semcor"], "targets_semcor", 101),
            "swords": _summarize_group([r for r in targets if r["corpus"] == "swords"], "targets_swords", 102),
            "pooled": _summarize_group(targets, "targets_pooled", 103),
        },
        "swaps": {
            "semcor": _summarize_group([r for r in swaps if r["corpus"] == "semcor"], "swaps_semcor", 201),
            "swords": _summarize_group([r for r in swaps if r["corpus"] == "swords"], "swaps_swords", 202),
            "pooled": _summarize_group(swaps, "swaps_pooled", 203),
        },
    }
    return out


# ---------------------------------------------------------------------------
# Part 2: spaCy annotation & tail (top 2%) vs middle 50% feature comparisons
# ---------------------------------------------------------------------------

def annotate_and_compare_part2(semcor_items, swords_items, targets, swaps, cfg):
    t0 = time.monotonic()
    n_boot = int(cfg.tail.n_bootstrap)
    item_map = {f"semcor::{it['item_id']}": it for it in semcor_items}
    item_map.update({f"swords::{it['item_id']}": it for it in swords_items})

    # 1) Full spaCy parse (tagger + parser + morph + lemmatizer) on all 1,378 original sentences
    nlp_full = spacy.load("en_core_web_sm", disable=["ner"])
    all_keys = list(item_map.keys())
    orig_docs_raw = [Doc(nlp_full.vocab, words=item_map[k]["words"]) for k in all_keys]
    for name, proc in nlp_full.pipeline:
        orig_docs_raw = list(proc.pipe(orig_docs_raw, batch_size=256))
    orig_docs = dict(zip(all_keys, orig_docs_raw))
    print(f"[SPACY ORIG] Parsed {len(orig_docs)} original sentences in {time.monotonic() - t0:.1f}s.", flush=True)

    # Annotate target-level features
    for r in targets:
        doc = orig_docs[r["target_key"]]
        twi = r["target_wi"]
        tw = doc[twi]
        r["spacy_pos"] = tw.pos_
        r["target_pos"] = r["semcor_pos_tag"] if r["corpus"] == "semcor" else tw.pos_
        sf = _surface_flags(r["orig_word"], tw.pos_, twi == 0)
        for fk, fv in sf.items():
            r[f"orig_{fk}"] = fv
        ks = r["k_star_wi"]
        if ks is not None and 0 <= ks < len(doc):
            tk = doc[ks]
            r["k_star_word"] = tk.text
            r["k_star_pos"] = tk.pos_
            pl = dep_tree_path_length(doc, twi, ks)
            r["dep_path_len"] = float(pl) if pl >= 0 else float("nan")
            r["dep_connected"] = pl >= 0
            r["dep_direct"] = pl == 1
            r["dep_close"] = 1 <= pl <= 2
            r["k_star_agreeing_verb"] = is_agreeing_verb(doc, twi, ks)
            r["k_star_pron_or_det"] = tk.pos_ in ("PRON", "DET")
            r["k_star_coord"] = is_coordinated_pair(doc, twi, ks)
            r["k_star_any_conj"] = tk.dep_ == "conj"
            r["abs_k_star"] = abs(r["k_star_off"])
        else:
            r["k_star_word"] = ""
            r["k_star_pos"] = ""
            r["dep_path_len"] = float("nan")
            r["dep_connected"] = False
            r["dep_direct"] = False
            r["dep_close"] = False
            r["k_star_agreeing_verb"] = False
            r["k_star_pron_or_det"] = False
            r["k_star_coord"] = False
            r["k_star_any_conj"] = False
            r["abs_k_star"] = float("nan")

    # Identify which swaps need swapped-sentence spaCy POS + morph (union of top 2% and middle 50% across semcor/swords/pooled & far/rel, plus Part 3 cases)
    def _split_tail_mid(rows, metric):
        valid = [r for r in rows if np.isfinite(r[metric])]
        vals = np.array([r[metric] for r in valid], dtype=np.float64)
        p25, p75, p98 = np.percentile(vals, [25, 75, 98])
        tail = [r for r in valid if r[metric] >= p98]
        mid = [r for r in valid if p25 <= r[metric] <= p75]
        return tail, mid, {"p25": float(p25), "p75": float(p75), "p98": float(p98)}

    needed_swap_ids = set()
    for corp_filter in ("semcor", "swords", "pooled"):
        sub = swaps if corp_filter == "pooled" else [s for s in swaps if s["corpus"] == corp_filter]
        for met in ("far", "rel"):
            tl, md, _ = _split_tail_mid(sub, met)
            for s in tl:
                needed_swap_ids.add(id(s))
            for s in md:
                needed_swap_ids.add(id(s))

    # Run tagger+attribute_ruler+lemmatizer (no parser/ner) on swapped sentences for needed swaps
    t1 = time.monotonic()
    nlp_tag = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    swaps_to_tag = [s for s in swaps if id(s) in needed_swap_ids]
    swapped_docs = []
    for s in swaps_to_tag:
        wcopy = list(item_map[s["target_key"]]["words"])
        wcopy[s["target_wi"]] = s["cand_word"]
        swapped_docs.append(Doc(nlp_tag.vocab, words=wcopy))
    for name, proc in nlp_tag.pipeline:
        swapped_docs = list(proc.pipe(swapped_docs, batch_size=512))
    print(f"[SPACY SWAPS] Tagged {len(swaps_to_tag)} swapped sentences in {time.monotonic() - t1:.1f}s.", flush=True)

    # Annotate all swaps (original doc features for all; cand POS + morph for tagged swaps)
    tagged_doc_map = {id(s): d for s, d in zip(swaps_to_tag, swapped_docs)}
    for s in swaps:
        doc = orig_docs[s["target_key"]]
        twi = s["target_wi"]
        tw = doc[twi]
        s["spacy_pos"] = tw.pos_
        s["target_pos"] = s["semcor_pos_tag"] if s["corpus"] == "semcor" else tw.pos_
        sf_w = _surface_flags(s["orig_word"], tw.pos_, twi == 0)

        ks = s["k_star_wi"]
        tk = doc[ks]
        s["k_star_word"] = tk.text
        s["k_star_pos"] = tk.pos_
        pl = dep_tree_path_length(doc, twi, ks)
        s["dep_path_len"] = float(pl) if pl >= 0 else float("nan")
        s["dep_connected"] = pl >= 0
        s["dep_direct"] = pl == 1
        s["dep_close"] = 1 <= pl <= 2
        s["k_star_agreeing_verb"] = is_agreeing_verb(doc, twi, ks)
        s["k_star_pron_or_det"] = tk.pos_ in ("PRON", "DET")
        s["k_star_coord"] = is_coordinated_pair(doc, twi, ks)
        s["k_star_any_conj"] = tk.dep_ == "conj"
        s["abs_k_star"] = abs(s["k_star_off"])

        sdoc = tagged_doc_map.get(id(s))
        if sdoc is not None:
            tx = sdoc[twi]
            s["cand_pos"] = tx.pos_
            s["pos_changed"] = tw.pos_ != tx.pos_
            mf = _morph_diff_flags(tw, tx)
            s.update(mf)
            sf_x = _surface_flags(s["cand_word"], tx.pos_, twi == 0)
            for fk in sf_w:
                s[f"either_{fk}"] = bool(sf_w[fk] or sf_x[fk])
                s[f"orig_{fk}"] = bool(sf_w[fk])
                s[f"cand_{fk}"] = bool(sf_x[fk])

    # Helper to compare tail vs middle for a group of rows (target-level or swap-level)
    def _compare(rows, metric, is_swap, seed_base):
        tail, mid, cuts = _split_tail_mid(rows, metric)

        if is_swap:
            num_feats = [
                ("q", "mean"), ("q", "median"),
                ("conc", "mean"), ("conc", "median"),
                ("sent_len", "mean"), ("dist_left", "mean"), ("dist_right", "mean"), ("min_edge_dist", "mean"),
                ("abs_k_star", "mean"), ("dep_path_len", "mean"),
            ]
            bool_feats = [
                "pos_changed", "diff_number", "diff_gender", "diff_person", "diff_tense", "any_morph_diff",
                "either_pron", "either_det", "either_num", "either_propn", "either_cap", "either_cap_noninit",
                "either_propn_or_cap", "either_nonalpha",
                "dep_connected", "dep_direct", "dep_close",
                "k_star_agreeing_verb", "k_star_pron_or_det", "k_star_coord", "k_star_any_conj",
            ]
        else:
            num_feats = [
                ("conc", "mean"), ("conc", "median"),
                ("sent_len", "mean"), ("dist_left", "mean"), ("dist_right", "mean"), ("min_edge_dist", "mean"),
                ("abs_k_star", "mean"), ("dep_path_len", "mean"),
            ]
            bool_feats = [
                "orig_pron", "orig_det", "orig_num", "orig_propn", "orig_cap", "orig_cap_noninit",
                "orig_propn_or_cap", "orig_nonalpha",
                "dep_connected", "dep_direct", "dep_close",
                "k_star_agreeing_verb", "k_star_pron_or_det", "k_star_coord", "k_star_any_conj",
            ]

        feats_out = {}
        fi = 0
        for fname, stat in num_feats:
            key = f"{fname}_{stat}"
            t_ci = cluster_bootstrap_ci([r[fname] for r in tail], [r["target_key"] for r in tail], n_boot, stat=stat, seed=seed_base + fi)
            m_ci = cluster_bootstrap_ci([r[fname] for r in mid], [r["target_key"] for r in mid], n_boot, stat=stat, seed=seed_base + 500 + fi)
            feats_out[key] = {"tail": t_ci, "mid": m_ci, "diff": float(t_ci["point"] - m_ci["point"])}
            fi += 1

        for fname in bool_feats:
            t_ci = cluster_bootstrap_ci([1.0 if r[fname] else 0.0 for r in tail], [r["target_key"] for r in tail], n_boot, stat="mean", seed=seed_base + fi)
            m_ci = cluster_bootstrap_ci([1.0 if r[fname] else 0.0 for r in mid], [r["target_key"] for r in mid], n_boot, stat="mean", seed=seed_base + 500 + fi)
            feats_out[fname] = {"tail": t_ci, "mid": m_ci, "diff": float(t_ci["point"] - m_ci["point"])}
            fi += 1

        def _pos_dist(sub_rows, col):
            cnt = Counter(r[col] for r in sub_rows if r.get(col))
            tot = max(1, sum(cnt.values()))
            return {k: round(v / tot, 4) for k, v in cnt.most_common(10)}

        pos_out = {
            "target_pos_tail": _pos_dist(tail, "target_pos"),
            "target_pos_mid": _pos_dist(mid, "target_pos"),
            "spacy_pos_tail": _pos_dist(tail, "spacy_pos"),
            "spacy_pos_mid": _pos_dist(mid, "spacy_pos"),
            "k_star_pos_tail": _pos_dist(tail, "k_star_pos"),
            "k_star_pos_mid": _pos_dist(mid, "k_star_pos"),
            "k_star_top_words_tail": Counter(r["k_star_word"] for r in tail).most_common(12),
        }
        if is_swap:
            pos_out["cand_pos_tail"] = _pos_dist(tail, "cand_pos")
            pos_out["cand_pos_mid"] = _pos_dist(mid, "cand_pos")

        return {
            "n_tail": len(tail),
            "n_mid": len(mid),
            "n_tail_clusters": len({r["target_key"] for r in tail}),
            "n_mid_clusters": len({r["target_key"] for r in mid}),
            "cutoffs": cuts,
            "features": feats_out,
            "pos_distributions": pos_out,
        }

    out = {"targets": {}, "swaps": {}}
    sb = 1000
    for corp in ("semcor", "swords", "pooled"):
        t_sub = targets if corp == "pooled" else [r for r in targets if r["corpus"] == corp]
        s_sub = swaps if corp == "pooled" else [r for r in swaps if r["corpus"] == corp]
        out["targets"][corp] = {
            "by_far": _compare(t_sub, "far", False, sb),
            "by_rel": _compare(t_sub, "rel", False, sb + 2000),
        }
        out["swaps"][corp] = {
            "by_far": _compare(s_sub, "far", True, sb + 4000),
            "by_rel": _compare(s_sub, "rel", True, sb + 6000),
        }
        sb += 10000

    out["elapsed_seconds"] = float(time.monotonic() - t0)
    return out, orig_docs


# ---------------------------------------------------------------------------
# Part 3: Recompute p(Y_k | w) and p(Y_k | x) at top-3 far slots for <=60 tail + 30 middle swaps
# ---------------------------------------------------------------------------

@torch.no_grad()
def _recompute_slot_probs_semcor(item, cand_tid, readout_js, k_wi, bert_mlm, head_s, cand_mask, mask_id, k_j, bsz):
    """Recompute p(Y_k | X_0=w, j marginalised) and p(Y_k | X_0=x, j marginalised) averaged over readout_js."""
    device = cand_mask.device
    base = torch.tensor(item["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = item["target_wi"]
    fwp = item["target_wp"]
    orig_tid = item["orig_tid"]
    wps = item["word_pieces"]
    k_wp = wps[k_wi][0]
    cands_pair = torch.tensor([orig_tid, cand_tid], dtype=torch.long, device=device)

    pw_list, px_list, js_list = [], [], []
    for j_off in readout_js:
        j_wi = twi + int(j_off)
        j_wp = wps[j_wi][0]
        orig_j = int(base[j_wp].item())

        # Proposal fillers for j with BOTH j and k masked
        prop = base.clone()
        prop[j_wp] = mask_id
        prop[k_wp] = mask_id
        lj = bert_full_vocab_logits(
            bert_mlm, prop[None], torch.ones(1, L, dtype=torch.bool, device=device),
            torch.tensor([0], device=device), torch.tensor([j_wp], device=device),
        )[0]
        qj = lj.masked_fill(~cand_mask, -torch.inf).double().softmax(-1)
        fj = qj.topk(k_j).indices.tolist()
        if orig_j not in fj:
            fj.append(orig_j)
        fj_t = torch.tensor(fj, dtype=torch.long, device=device)
        wj_t = qj[fj_t] / qj[fj_t].sum().clamp_min(1e-30)
        Fj = len(fj)

        rows = base[None].expand(2 * Fj, L).clone()
        rows[:, k_wp] = mask_id
        rows[:, fwp] = cands_pair.repeat_interleave(Fj)
        rows[:, j_wp] = fj_t.repeat(2)
        ls = run_batched_support(bert_mlm, rows, list(range(2 * Fj)), [k_wp] * (2 * Fj), head_s, bsz)
        probs, _ = support_probs_and_logp_vec(ls, torch.full((2 * Fj,), -1, dtype=torch.long, device=device))
        probs = probs.view(2, Fj, -1)
        p_marg = (wj_t[None, :, None] * probs).sum(dim=1)  # [2, M] float64
        pw_j, px_j = p_marg[0], p_marg[1]
        m = 0.5 * (pw_j.clamp_min(1e-30) + px_j.clamp_min(1e-30))
        js_j = float(0.5 * ((pw_j.clamp_min(1e-30) * (pw_j.clamp_min(1e-30).log() - m.log())).sum()
                            + (px_j.clamp_min(1e-30) * (px_j.clamp_min(1e-30).log() - m.log())).sum()).clamp_min(0.0).item())
        pw_list.append(pw_j)
        px_list.append(px_j)
        js_list.append(js_j)

    pw = torch.stack(pw_list, dim=0).mean(dim=0).cpu().numpy()
    px = torch.stack(px_list, dim=0).mean(dim=0).cpu().numpy()
    return pw, px, float(np.mean(js_list))


@torch.no_grad()
def _recompute_slot_probs_swords(item, cand_tid, k_wi, bert_mlm, head_s, mask_id, bsz):
    device = head_s["E_S_f16"].device
    base = torch.tensor(item["ids"], dtype=torch.long, device=device)
    fwp = item["target_wp"]
    k_wp = item["word_pieces"][k_wi][0]
    cands_pair = torch.tensor([item["orig_tid"], cand_tid], dtype=torch.long, device=device)
    p = eval_masked_slots_for_candidates(bert_mlm, base, fwp, cands_pair, [k_wp], head_s, mask_id, bsz)[:, 0, :]  # [2, M]
    pw_t, px_t = p[0], p[1]
    m = 0.5 * (pw_t.clamp_min(1e-30) + px_t.clamp_min(1e-30))
    js_val = float(0.5 * ((pw_t.clamp_min(1e-30) * (pw_t.clamp_min(1e-30).log() - m.log())).sum()
                          + (px_t.clamp_min(1e-30) * (px_t.clamp_min(1e-30).log() - m.log())).sum()).clamp_min(0.0).item())
    return pw_t.cpu().numpy(), px_t.cpu().numpy(), js_val


def _mark_sentence(words, twi, k_wi):
    out = []
    for i, w in enumerate(words):
        if i == twi:
            out.append(f"**[[{w}]]**")
        elif i == k_wi:
            out.append(f"**<<{w}>>**")
        else:
            out.append(w)
    return " ".join(out)


def run_part3_recomputation(semcor_items, swords_items, swaps, orig_docs, bert_mlm, head_s, support_toks, cand_mask, tokenizer, cfg):
    t0 = time.monotonic()
    tc = cfg.tail
    top_k_far = int(tc.top_k_far)
    top_k_rel = int(tc.top_k_rel)
    n_mid_ref = int(tc.n_mid_ref)
    n_fill = int(tc.n_top_fillers)
    k_j = int(tc.k_j_fillers)
    bsz = int(cfg.runtime.batch_size)
    mask_id = tokenizer.mask_token_id

    item_map = {f"semcor::{it['item_id']}": it for it in semcor_items}
    item_map.update({f"swords::{it['item_id']}": it for it in swords_items})

    valid_far = sorted([s for s in swaps if np.isfinite(s["far"])], key=lambda s: s["far"], reverse=True)
    valid_rel = sorted([s for s in swaps if np.isfinite(s["rel"])], key=lambda s: s["rel"], reverse=True)

    top_far_list = valid_far[:top_k_far]
    top_rel_list = valid_rel[:top_k_rel]

    def _skey(s):
        return (s["corpus"], s["item_id"], s["cand_tid"])

    far_rank = {_skey(s): i + 1 for i, s in enumerate(top_far_list)}
    rel_rank = {_skey(s): i + 1 for i, s in enumerate(top_rel_list)}

    tail_ordered = []
    seen = set()
    for s in top_far_list + top_rel_list:
        sk = _skey(s)
        if sk not in seen:
            seen.add(sk)
            tail_ordered.append(s)

    # 30 random middle-50% swaps (by far, with finite rel)
    fars_all = np.array([s["far"] for s in valid_far], dtype=np.float64)
    p25, p75 = np.percentile(fars_all, [25, 75])
    mid_pool = [s for s in valid_far if p25 <= s["far"] <= p75 and np.isfinite(s["rel"]) and _skey(s) not in seen]
    rng = np.random.default_rng(int(cfg.seed))
    pick_idx = sorted(rng.choice(len(mid_pool), size=min(n_mid_ref, len(mid_pool)), replace=False).tolist())
    mid_selected = [mid_pool[i] for i in pick_idx]

    def _eval_case(s, group_name, idx_in_group):
        item = item_map[s["target_key"]]
        doc = orig_docs[s["target_key"]]
        twi = s["target_wi"]
        sk = _skey(s)
        slot_entries = []
        max_js_err = 0.0
        for off, k_wi, stored_js in s["top_far_slots"]:
            if s["corpus"] == "semcor":
                pw, px, recomp_js = _recompute_slot_probs_semcor(
                    item, s["cand_tid"], s["readout_js"], k_wi, bert_mlm, head_s, cand_mask, mask_id, k_j, bsz,
                )
            else:
                pw, px, recomp_js = _recompute_slot_probs_swords(
                    item, s["cand_tid"], k_wi, bert_mlm, head_s, mask_id, bsz,
                )
            max_js_err = max(max_js_err, abs(recomp_js - stored_js))
            dp = px - pw
            g_idx = np.argsort(dp)[::-1][:n_fill]
            l_idx = np.argsort(dp)[:n_fill]
            gained = [
                {"tok": support_toks[int(i)], "p_w": float(pw[i]), "p_x": float(px[i]), "dp": float(dp[i])}
                for i in g_idx if dp[i] > 0
            ]
            lost = [
                {"tok": support_toks[int(i)], "p_w": float(pw[i]), "p_x": float(px[i]), "dp": float(dp[i])}
                for i in l_idx if dp[i] < 0
            ]
            tk = doc[k_wi]
            pl = dep_tree_path_length(doc, twi, k_wi)
            slot_entries.append({
                "k_offset": int(off),
                "k_wi": int(k_wi),
                "k_word": item["words"][k_wi],
                "k_pos": tk.pos_,
                "k_dep": tk.dep_,
                "dep_path_len": int(pl),
                "stored_js": float(stored_js),
                "recomp_js": float(recomp_js),
                "marked_sentence": _mark_sentence(item["words"], twi, k_wi),
                "gained": gained,
                "lost": lost,
            })

        fr = far_rank.get(sk)
        rr = rel_rank.get(sk)
        if fr and rr:
            src = f"both (far#{fr}, rel#{rr})"
        elif fr:
            src = f"top_far#{fr}"
        elif rr:
            src = f"top_rel#{rr}"
        else:
            src = f"mid_ref#{idx_in_group + 1}"

        return {
            "case_id": f"{group_name}_{idx_in_group + 1:02d}",
            "group": group_name,
            "source_rank": src,
            "far_rank": fr,
            "rel_rank": rr,
            "corpus": s["corpus"],
            "item_id": s["item_id"],
            "orig_word": s["orig_word"],
            "cand_word": s["cand_word"],
            "target_pos": s["target_pos"],
            "cand_pos": s.get("cand_pos", ""),
            "q": float(s["q"]),
            "far": float(s["far"]),
            "near": float(s["near"]),
            "rel": float(s["rel"]),
            "conc": float(s["conc"]),
            "sub_score": float(s["sub_score"]),
            "wn_rel": s["wn_rel"],
            "max_js_recomp_err": float(max_js_err),
            "slots": slot_entries,
        }

    tail_cases = [_eval_case(s, "tail", i) for i, s in enumerate(tail_ordered)]
    mid_cases = [_eval_case(s, "mid", i) for i, s in enumerate(mid_selected)]

    max_err_all = max(c["max_js_recomp_err"] for c in tail_cases + mid_cases)
    n_both = sum(1 for c in tail_cases if c["far_rank"] and c["rel_rank"])
    print(
        f"[PART3 DONE] Recomputed {len(tail_cases)} tail cases (overlap={n_both}) + {len(mid_cases)} mid cases, "
        f"max JS err={max_err_all:.2e} in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )
    return {
        "n_tail_cases": len(tail_cases),
        "n_overlap_far_rel": n_both,
        "n_mid_cases": len(mid_cases),
        "max_js_recomp_err": float(max_err_all),
        "tail_cases": tail_cases,
        "mid_cases": mid_cases,
        "elapsed_seconds": float(time.monotonic() - t0),
    }


# ---------------------------------------------------------------------------
# Figures & Report
# ---------------------------------------------------------------------------

def _fmt_fillers(flist):
    return ", ".join(f"`{f['tok']}` ({f['p_w']:.3f}→{f['p_x']:.3f}, {f['dp']:+.3f})" for f in flist)


def make_figures_and_report(p1, p2, p3, targets, swaps, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Tail distributions (far, rel, conc) and far vs near scatter
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    for corp, col, lbl in (("semcor", "#1f77b4", "SemCor"), ("swords", "#ff7f0e", "SWORDS")):
        fvals = np.array([s["far"] for s in swaps if s["corpus"] == corp and np.isfinite(s["far"]) and s["far"] > 0])
        axes[0].hist(np.log10(fvals), bins=50, density=True, alpha=0.45, color=col, label=f"{lbl} (n={len(fvals)})")
        axes[0].axvline(np.log10(np.percentile(fvals, 98)), color=col, ls="--", lw=1.2)
    axes[0].set_title("Swap Far Effect: log10 far(w, x)")
    axes[0].set_xlabel("log10 mean JS (6 <= |k| <= 20)"); axes[0].set_ylabel("Density"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

    for corp, col, lbl in (("semcor", "#1f77b4", "SemCor"), ("swords", "#ff7f0e", "SWORDS")):
        sub = [t for t in targets if t["corpus"] == corp and np.isfinite(t["far"]) and np.isfinite(t["near"]) and t["far"] > 0 and t["near"] > 0]
        axes[1].scatter([t["near"] for t in sub], [t["far"] for t in sub], s=10, alpha=0.45, color=col, label=lbl)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_title("Target Level: far(w) vs near(w)")
    axes[1].set_xlabel("near(w) = D_target(1)"); axes[1].set_ylabel("far(w) = mean D_target(6..20)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)

    for corp, col, lbl in (("semcor", "#1f77b4", "SemCor"), ("swords", "#ff7f0e", "SWORDS")):
        cvals = np.array([s["conc"] for s in swaps if s["corpus"] == corp and np.isfinite(s["conc"])])
        fvals = np.array([s["far"] for s in swaps if s["corpus"] == corp and np.isfinite(s["conc"])])
        p98 = np.percentile(fvals, 98)
        axes[2].hist(cvals[fvals < p98], bins=30, density=True, alpha=0.35, color=col, ls="--", histtype="step", lw=1.4, label=f"{lbl} body")
        axes[2].hist(cvals[fvals >= p98], bins=30, density=True, alpha=0.45, color=col, label=f"{lbl} top 2% far")
    axes[2].set_title("Concentration conc(w, x): Top 2% Far vs Body")
    axes[2].set_xlabel("Max far slot share of sum(6..20)"); axes[2].set_ylabel("Density"); axes[2].legend(fontsize=7); axes[2].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_tail_distributions.png", dpi=150); plt.close(fig)

    # Fig 2: Feature separation (pooled swaps, top 2% vs middle 50%, by far and by rel)
    key_feats = [
        ("pos_changed", "POS changed"),
        ("any_morph_diff", "Any morph diff"),
        ("diff_number", "Diff number"),
        ("diff_tense", "Diff tense"),
        ("either_pron", "Either PRON"),
        ("either_det", "Either DET"),
        ("either_propn_or_cap", "Either PROPN/Cap"),
        ("either_num", "Either NUM"),
        ("either_nonalpha", "Either non-alpha"),
        ("dep_direct", "k* direct dep edge"),
        ("dep_close", "k* dep path <=2"),
        ("k_star_agreeing_verb", "k* agreeing verb"),
        ("k_star_pron_or_det", "k* PRON/DET"),
        ("k_star_coord", "k* coordinated"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    y_pos = np.arange(len(key_feats))
    for ax_i, (met, ttl) in enumerate((("by_far", "Pooled Swaps: Top 2% vs Mid 50% (by far)"), ("by_rel", "Pooled Swaps: Top 2% vs Mid 50% (by rel)"))):
        fd = p2["swaps"]["pooled"][met]["features"]
        t_pts = [fd[k]["tail"]["point"] for k, _ in key_feats]
        t_lo = [fd[k]["tail"]["point"] - fd[k]["tail"]["ci_low"] for k, _ in key_feats]
        t_hi = [fd[k]["tail"]["ci_high"] - fd[k]["tail"]["point"] for k, _ in key_feats]
        m_pts = [fd[k]["mid"]["point"] for k, _ in key_feats]
        m_lo = [fd[k]["mid"]["point"] - fd[k]["mid"]["ci_low"] for k, _ in key_feats]
        m_hi = [fd[k]["mid"]["ci_high"] - fd[k]["mid"]["point"] for k, _ in key_feats]
        axes[ax_i].errorbar(t_pts, y_pos - 0.14, xerr=[t_lo, t_hi], fmt="o", color="#d62728", ms=5, capsize=3, label="Top 2% tail")
        axes[ax_i].errorbar(m_pts, y_pos + 0.14, xerr=[m_lo, m_hi], fmt="s", color="#1f77b4", ms=5, capsize=3, label="Middle 50%")
        axes[ax_i].set_yticks(y_pos)
        axes[ax_i].set_yticklabels([lbl for _, lbl in key_feats], fontsize=9)
        axes[ax_i].invert_yaxis()
        axes[ax_i].set_xlabel("Rate (95% cluster-bootstrap CI)")
        axes[ax_i].set_title(ttl)
        axes[ax_i].grid(alpha=0.25, axis="x")
        axes[ax_i].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_feature_separation.png", dpi=150); plt.close(fig)

    # Report markdown
    ts_sc = p1["targets"]["semcor"]; ts_sw = p1["targets"]["swords"]; ts_pl = p1["targets"]["pooled"]
    ss_sc = p1["swaps"]["semcor"]; ss_sw = p1["swaps"]["swords"]; ss_pl = p1["swaps"]["pooled"]
    pf = p2["swaps"]["pooled"]["by_far"]["features"]
    pr = p2["swaps"]["pooled"]["by_rel"]["features"]

    lines = [
        "# Experiment: `far_tail`",
        "",
        "## Setup",
        f"- **Data:** re-analysis of stored per-slot JS from `range_spectrum` (`400` SemCor targets, `{ss_sc['n_total']}` SemCor swaps; `978` SWORDS items, `{ss_sw['n_total']}` SWORDS swaps; pooled `{ss_pl['n_total']}` swaps) plus `js_decay` fits and `spacy` (`en_core_web_sm`) parsing/morphology. Conventions: `bert-base-cased`, fp16 passes, float64 algebra, support `|S|=6000` (`{meta['source_run']}`), masked single-site readouts, SemCor `j` marginalised (`top-8 + orig`). Part 3 JS recomputation max abs discrepancy vs stored cache: `{p3['max_js_recomp_err']:.2e}`. Runtime: {meta['total_seconds'] / 60:.1f} min.",
        "",
        "## Numerical Verdict",
        f"- **Tail heaviness (top-2% share of total `far`):** targets — SemCor **{ts_sc['top2pct_share_far']['share']*100:.1f}%** (`k={ts_sc['top2pct_share_far']['k']}`), SWORDS **{ts_sw['top2pct_share_far']['share']*100:.1f}%** (`k={ts_sw['top2pct_share_far']['k']}`), pooled **{ts_pl['top2pct_share_far']['share']*100:.1f}%**; swaps — SemCor **{ss_sc['top2pct_share_far']['share']*100:.1f}%**, SWORDS **{ss_sw['top2pct_share_far']['share']*100:.1f}%**, pooled **{ss_pl['top2pct_share_far']['share']*100:.1f}%** (top-1% swaps hold **{ss_pl['top1pct_share_far']['share']*100:.1f}%**).",
        f"- **Far–near Spearman correlation (95% cluster-bootstrap CI):** targets — SemCor `ρ = {ts_sc['spearman_far_near']['rho']:.3f}` [{ts_sc['spearman_far_near']['ci_low']:.3f}, {ts_sc['spearman_far_near']['ci_high']:.3f}], SWORDS `ρ = {ts_sw['spearman_far_near']['rho']:.3f}` [{ts_sw['spearman_far_near']['ci_low']:.3f}, {ts_sw['spearman_far_near']['ci_high']:.3f}], pooled `ρ = {ts_pl['spearman_far_near']['rho']:.3f}` [{ts_pl['spearman_far_near']['ci_low']:.3f}, {ts_pl['spearman_far_near']['ci_high']:.3f}]; swaps — SemCor `ρ = {ss_sc['spearman_far_near']['rho']:.3f}` [{ss_sc['spearman_far_near']['ci_low']:.3f}, {ss_sc['spearman_far_near']['ci_high']:.3f}], SWORDS `ρ = {ss_sw['spearman_far_near']['rho']:.3f}` [{ss_sw['spearman_far_near']['ci_low']:.3f}, {ss_sw['spearman_far_near']['ci_high']:.3f}], pooled `ρ = {ss_pl['spearman_far_near']['rho']:.3f}` [{ss_pl['spearman_far_near']['ci_low']:.3f}, {ss_pl['spearman_far_near']['ci_high']:.3f}].",
        f"- **Concentration `conc` (share of `sum_{{6..20}} JS_k` on single largest slot `k*`):** pooled swaps — top 2% by `far` mean **{pf['conc_mean']['tail']['point']:.3f}** [{pf['conc_mean']['tail']['ci_low']:.3f}, {pf['conc_mean']['tail']['ci_high']:.3f}] (med `{pf['conc_median']['tail']['point']:.3f}`) vs middle 50% **{pf['conc_mean']['mid']['point']:.3f}** [{pf['conc_mean']['mid']['ci_low']:.3f}, {pf['conc_mean']['mid']['ci_high']:.3f}] (med `{pf['conc_median']['mid']['point']:.3f}`); top 2% by `rel` mean **{pr['conc_mean']['tail']['point']:.3f}** [{pr['conc_mean']['tail']['ci_low']:.3f}, {pr['conc_mean']['tail']['ci_high']:.3f}] vs middle 50% **{pr['conc_mean']['mid']['point']:.3f}**.",
        f"- **Strongest separating features (pooled swaps, top 2% vs middle 50%):** "
        f"by `far` — `conc` ({pf['conc_mean']['tail']['point']:.3f} vs {pf['conc_mean']['mid']['point']:.3f}), `either_propn_or_cap` ({pf['either_propn_or_cap']['tail']['point']*100:.1f}% vs {pf['either_propn_or_cap']['mid']['point']*100:.1f}%), `either_pron` ({pf['either_pron']['tail']['point']*100:.1f}% vs {pf['either_pron']['mid']['point']*100:.1f}%), `either_num` ({pf['either_num']['tail']['point']*100:.1f}% vs {pf['either_num']['mid']['point']*100:.1f}%), `any_morph_diff` ({pf['any_morph_diff']['tail']['point']*100:.1f}% vs {pf['any_morph_diff']['mid']['point']*100:.1f}%), `dep_path_len` ({pf['dep_path_len_mean']['tail']['point']:.2f} vs {pf['dep_path_len_mean']['mid']['point']:.2f}), `k*_pron_or_det` ({pf['k_star_pron_or_det']['tail']['point']*100:.1f}% vs {pf['k_star_pron_or_det']['mid']['point']*100:.1f}%), `k*_agreeing_verb` ({pf['k_star_agreeing_verb']['tail']['point']*100:.1f}% vs {pf['k_star_agreeing_verb']['mid']['point']*100:.1f}%); "
        f"by `rel` — `conc` ({pr['conc_mean']['tail']['point']:.3f} vs {pr['conc_mean']['mid']['point']:.3f}), `either_propn_or_cap` ({pr['either_propn_or_cap']['tail']['point']*100:.1f}% vs {pr['either_propn_or_cap']['mid']['point']*100:.1f}%), `either_pron` ({pr['either_pron']['tail']['point']*100:.1f}% vs {pr['either_pron']['mid']['point']*100:.1f}%), `q` mean ({pr['q_mean']['tail']['point']:.4f} vs {pr['q_mean']['mid']['point']:.4f}).",
        "",
        "## Part 1 — Distributions, Far–Near Correlation, and Top Rankings",
        "![Tail distributions](figures/fig1_tail_distributions.png)",
        "",
        "### 1a. Distributions of `far`, `rel`, `conc` and Far–Near Correlation",
        "",
        "| Level / Corpus | `N` | `far` med / p90 / p98 / max | Top-2% share of `far` | `rel` med / p90 / p98 | `conc` med / p90 | Spearman `ρ(far, near)` [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for grp_lbl, obj in (
        ("Targets: SemCor", ts_sc), ("Targets: SWORDS", ts_sw), ("Targets: Pooled", ts_pl),
        ("Swaps: SemCor", ss_sc), ("Swaps: SWORDS", ss_sw), ("Swaps: Pooled", ss_pl),
    ):
        df, dr, dc = obj["dist_far"], obj["dist_rel"], obj["dist_conc"]
        sp = obj["spearman_far_near"]
        lines.append(
            f"| {grp_lbl} | {obj['n_valid_far']} | {df['p50']:.3e} / {df['p90']:.3e} / {df['p98']:.3e} / {df['max']:.3e} "
            f"| **{obj['top2pct_share_far']['share']*100:.1f}%** "
            f"| {dr['p50']:.4f} / {dr['p90']:.4f} / {dr['p98']:.4f} "
            f"| {dc['p50']:.3f} / {dc['p90']:.3f} "
            f"| {sp['rho']:.3f} [{sp['ci_low']:.3f}, {sp['ci_high']:.3f}] |"
        )

    lines += [
        "",
        "### 1b. Top 2% Targets by `far` and by `rel` (SemCor `k=8`, SWORDS top 10 shown; full list in `results.json`)",
        "",
        "| Corpus / Rank | `item_id` | Word `w` | `far(w)` | `near(w)` | `rel(w)` | `conc(w)` | `k*` offset |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for corp_lbl, obj, lim in (
        ("SemCor top `far`", ts_sc["top2pct_by_far"], 8),
        ("SemCor top `rel`", ts_sc["top2pct_by_rel"], 8),
        ("SWORDS top `far`", ts_sw["top2pct_by_far"], 10),
        ("SWORDS top `rel`", ts_sw["top2pct_by_rel"], 10),
    ):
        for i, r in enumerate(obj[:lim], 1):
            lines.append(
                f"| {corp_lbl} #{i} | `{r['item_id']}` | `{r['orig_word']}` | {r['far']:.4f} | {r['near']:.4f} | {r['rel']:.4f} | {r['conc']:.3f} | {r['k_star_off']:+d} |"
            )

    lines += [
        "",
        "## Part 2 — Features of Top 2% Tail vs Middle 50%",
        "![Feature separation](figures/fig2_feature_separation.png)",
        "",
        "### 2a. Pooled Swaps: Top 2% Tail vs Middle 50% (by `far` and by `rel`, 2,000-Resample Cluster Bootstrap 95% CIs)",
        "",
        "| Feature | By `far`: Top 2% [95% CI] | By `far`: Mid 50% [95% CI] | By `rel`: Top 2% [95% CI] | By `rel`: Mid 50% [95% CI] |",
        "|---|---|---|---|---|",
    ]
    feat_rows = [
        ("conc_mean", "`conc` (mean)", False),
        ("conc_median", "`conc` (median)", False),
        ("q_mean", "`q(x)` (mean)", False),
        ("q_median", "`q(x)` (median)", False),
        ("sent_len_mean", "Sentence length", False),
        ("dist_left_mean", "Dist from left edge", False),
        ("dist_right_mean", "Dist from right edge", False),
        ("min_edge_dist_mean", "Min edge distance", False),
        ("abs_k_star_mean", "`|k*|` offset", False),
        ("dep_path_len_mean", "Dep path len (`twi`–`k*`)", False),
        ("pos_changed", "POS changed (`w` vs `x`)", True),
        ("any_morph_diff", "Any morph diff", True),
        ("diff_number", "Diff number", True),
        ("diff_gender", "Diff gender", True),
        ("diff_person", "Diff person", True),
        ("diff_tense", "Diff tense", True),
        ("either_pron", "Either PRON", True),
        ("either_det", "Either DET", True),
        ("either_num", "Either NUM", True),
        ("either_propn", "Either PROPN", True),
        ("either_cap", "Either capitalised", True),
        ("either_cap_noninit", "Either cap (non-initial)", True),
        ("either_propn_or_cap", "Either PROPN or cap", True),
        ("either_nonalpha", "Either non-alphabetic", True),
        ("dep_connected", "`k*` same parse tree", True),
        ("dep_direct", "`k*` direct dep edge (`len=1`)", True),
        ("dep_close", "`k*` dep path `<= 2`", True),
        ("k_star_agreeing_verb", "`k*` agreeing verb/aux", True),
        ("k_star_pron_or_det", "`k*` PRON or DET", True),
        ("k_star_coord", "`k*` coordinated with `w`", True),
        ("k_star_any_conj", "`k*` any `conj` token", True),
    ]
    def _fcell(ci_d, is_pct):
        if is_pct:
            return f"{ci_d['point']*100:.1f}% [{ci_d['ci_low']*100:.1f}, {ci_d['ci_high']*100:.1f}]"
        return f"{ci_d['point']:.3f} [{ci_d['ci_low']:.3f}, {ci_d['ci_high']:.3f}]"

    for fk, flbl, is_pct in feat_rows:
        lines.append(
            f"| {flbl} | {_fcell(pf[fk]['tail'], is_pct)} | {_fcell(pf[fk]['mid'], is_pct)} "
            f"| {_fcell(pr[fk]['tail'], is_pct)} | {_fcell(pr[fk]['mid'], is_pct)} |"
        )

    lines += [
        "",
        "### 2b. Per-Corpus Breakdown (Target-Level & Swap-Level Key Features, Top 2% vs Mid 50%)",
        "",
        "| Level / Corpus / Metric | `N_tail` / `N_mid` | `conc` mean (tail vs mid) | `dep_path_len` (tail vs mid) | `dep_close` (tail vs mid) | Top Target POS (tail) | Top `k*` POS (tail) |",
        "|---|---|---|---|---|---|---|",
    ]
    for lvl in ("targets", "swaps"):
        for corp in ("semcor", "swords"):
            for met in ("by_far", "by_rel"):
                obj = p2[lvl][corp][met]
                fd = obj["features"]
                pd = obj["pos_distributions"]
                tp = ", ".join(f"{k}:{v*100:.0f}%" for k, v in list(pd["target_pos_tail"].items())[:4])
                kp = ", ".join(f"{k}:{v*100:.0f}%" for k, v in list(pd["k_star_pos_tail"].items())[:4])
                lines.append(
                    f"| {lvl} {corp} `{met}` | {obj['n_tail']} / {obj['n_mid']} "
                    f"| {fd['conc_mean']['tail']['point']:.3f} vs {fd['conc_mean']['mid']['point']:.3f} "
                    f"| {fd['dep_path_len_mean']['tail']['point']:.2f} vs {fd['dep_path_len_mean']['mid']['point']:.2f} "
                    f"| {fd['dep_close']['tail']['point']*100:.1f}% vs {fd['dep_close']['mid']['point']*100:.1f}% "
                    f"| {tp} | {kp} |"
                )

    lines += [
        "",
        "## Part 3 — Qualitative Grouping of the Tail Cases (Qualitative Reading)",
        "<!-- QUALITATIVE_SECTION_PLACEHOLDER -->",
        f"*(Pending manual reading of all `{p3['n_tail_cases']}` deduplicated tail cases in `cases_for_inspection.json`.)*",
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/far_tail_artefacts.pt`",
        "- Summary JSON: `experiments/far_tail/results.json`",
        "- Inspected cases JSON: `experiments/far_tail/cases_for_inspection.json`",
        "- Figures: `experiments/far_tail/figures/fig1_tail_distributions.png`, `fig2_feature_separation.png`",
        "",
        "## Appendix — Full Table of Recomputed Tail Cases and Middle-50% Reference Cases",
        f"*(Tail: `{p3['n_tail_cases']}` deduplicated swaps from top 30 by `far` + top 30 by `rel`, overlap `{p3['n_overlap_far_rel']}`. Reference: `{p3['n_mid_cases']}` random middle-50% swaps. Each case shows its 3 most affected far slots `k` in `6 <= |k| <= 20`, with target `w` marked `**[[w]]**` and far slot `k` marked `**<<word>>**`.)*",
        "",
        "### Appendix A — Tail Cases (Top 30 by `far` ∪ Top 30 by `rel`)",
        "",
        "| Case | Rank / Stats | Sentence (`**[[w]]**` at 0, `**<<k>>**` at `k`) | `x` | `k` (JS) | Gained fillers (`p_w→p_x`, `+Δp`) | Lost fillers (`p_w→p_x`, `-Δp`) |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in p3["tail_cases"]:
        hdr = f"`{c['case_id']}` ({c['corpus']})"
        stats = f"{c['source_rank']}; far={c['far']:.3f}, rel={c['rel']:.2f}, conc={c['conc']:.2f}, q={c['q']:.3f}"
        for si, sl in enumerate(c["slots"]):
            sent = sl["marked_sentence"].replace("|", "\\|")
            k_lbl = f"{sl['k_offset']:+d} (`{sl['k_word']}`, JS={sl['recomp_js']:.3f})"
            lines.append(
                f"| {hdr if si == 0 else ''} | {stats if si == 0 else f'slot #{si+1}'} | {sent} | `{c['cand_word']}` | {k_lbl} | {_fmt_fillers(sl['gained'])} | {_fmt_fillers(sl['lost'])} |"
            )

    lines += [
        "",
        "### Appendix B — Middle-50% Reference Cases (`N = 30` Random Swaps)",
        "",
        "| Case | Stats | Sentence (`**[[w]]**` at 0, `**<<k>>**` at `k`) | `x` | `k` (JS) | Gained fillers (`p_w→p_x`, `+Δp`) | Lost fillers (`p_w→p_x`, `-Δp`) |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in p3["mid_cases"]:
        hdr = f"`{c['case_id']}` ({c['corpus']})"
        stats = f"far={c['far']:.4f}, rel={c['rel']:.3f}, conc={c['conc']:.2f}, q={c['q']:.3f}"
        for si, sl in enumerate(c["slots"]):
            sent = sl["marked_sentence"].replace("|", "\\|")
            k_lbl = f"{sl['k_offset']:+d} (`{sl['k_word']}`, JS={sl['recomp_js']:.4f})"
            lines.append(
                f"| {hdr if si == 0 else ''} | {stats if si == 0 else f'slot #{si+1}'} | {sent} | `{c['cand_word']}` | {k_lbl} | {_fmt_fillers(sl['gained'])} | {_fmt_fillers(sl['lost'])} |"
            )

    (report_dir / "report.md").write_text("\n".join(lines) + "\n")


def main(cfg):
    t0 = time.monotonic()
    configure(cfg, strict_fp32=False)
    OmegaConf.resolve(cfg)

    source_run = absolute(cfg.paths.source_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    support_toks = tokenizer.convert_ids_to_tokens(support_ids.tolist())
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)

    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)

    semcor_items, swords_items = load_and_align_corpora(bert_mlm, tokenizer, cand_mask, cfg)
    targets, swaps = build_target_and_swap_records(semcor_items, swords_items, cfg)
    print(f"[PART1] Built {len(targets)} targets and {len(swaps)} swaps.", flush=True)

    p1 = summarize_part1(targets, swaps, cfg)
    print(
        f"[PART1 DONE] Pooled targets top2% share={p1['targets']['pooled']['top2pct_share_far']['share']*100:.1f}%, "
        f"rho(far,near)={p1['targets']['pooled']['spearman_far_near']['rho']:.3f}; "
        f"swaps top2% share={p1['swaps']['pooled']['top2pct_share_far']['share']*100:.1f}%, "
        f"rho={p1['swaps']['pooled']['spearman_far_near']['rho']:.3f}.",
        flush=True,
    )

    p2, orig_docs = annotate_and_compare_part2(semcor_items, swords_items, targets, swaps, cfg)
    print(f"[PART2 DONE] Feature comparisons complete in {p2['elapsed_seconds']:.1f}s.", flush=True)

    p3 = run_part3_recomputation(semcor_items, swords_items, swaps, orig_docs, bert_mlm, head_s, support_toks, cand_mask, tokenizer, cfg)

    del bert_mlm, head_s
    torch.cuda.empty_cache()

    total_sec = float(time.monotonic() - t0)
    meta = {
        "source_run": str(source_run),
        "forge_dir": str(tracking.path),
        "total_seconds": total_sec,
    }
    atomic_torch_save({"targets": targets, "swaps_count": len(swaps), "part3_cases": p3}, tracking.path / "far_tail_artefacts.pt")
    atomic_json_save({"meta": meta, "part1": p1, "part2": p2, "part3_summary": {k: v for k, v in p3.items() if k not in ("tail_cases", "mid_cases")}}, report_dir / "results.json")
    atomic_json_save({"tail_cases": p3["tail_cases"], "mid_cases": p3["mid_cases"]}, report_dir / "cases_for_inspection.json")
    make_figures_and_report(p1, p2, p3, targets, swaps, meta, report_dir)
    print(f"[ALL DONE] far_tail finished in {total_sec / 60:.1f}m -> {report_dir / 'report.md'}", flush=True)

    tracking.finish({
        "total_sec": total_sec,
        "targets_top2_share": p1["targets"]["pooled"]["top2pct_share_far"]["share"],
        "swaps_top2_share": p1["swaps"]["pooled"]["top2pct_share_far"]["share"],
        "targets_spearman_far_near": p1["targets"]["pooled"]["spearman_far_near"]["rho"],
        "swaps_spearman_far_near": p1["swaps"]["pooled"]["spearman_far_near"]["rho"],
        "n_tail_cases": p3["n_tail_cases"],
        "max_js_recomp_err": p3["max_js_recomp_err"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.far_tail",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
