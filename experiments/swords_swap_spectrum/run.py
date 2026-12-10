"""Experiment swords_swap_spectrum: Inflected SWORDS swaps, readout-free range basis, and readout effect spectra."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time
import warnings

from forge import run, start_run
import lemminflect
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from sklearn.metrics import roc_auc_score
import spacy
from spacy.tokens import Doc
import statsmodels.formula.api as smf
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import (
    bootstrap_ci,
    eligible_slot_mask,
    eval_masked_slots_for_candidates,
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


INFLECTED_TAGS = {"VBD", "VBZ", "VBG", "VBN", "NNS", "JJR", "JJS", "RBR", "RBS"}
SPACY_TO_SWORDS_POS = {"NOUN": "NOUN", "PROPN": "NOUN", "VERB": "VERB", "AUX": "VERB", "ADJ": "ADJ", "ADV": "ADV"}
SWORDS_POS_ORDER = ("NOUN", "VERB", "ADJ", "ADV")


# ---------------------------------------------------------------------------
# Helpers: windowing, capitalisation, WordNet relations, mixed-effects fit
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


def _copy_case(target_word, inflected):
    if not inflected:
        return inflected
    if len(target_word) > 1 and target_word.isupper():
        return inflected.upper()
    if target_word[0].isupper():
        return inflected[0].upper() + inflected[1:]
    return inflected.lower()


def _inflect_substitute(lemma, tag, target_word):
    base = lemma.strip().lower()
    if tag in INFLECTED_TAGS:
        forms = lemminflect.getInflection(base, tag=tag)
        form = forms[0] if forms else base
    else:
        form = base
    return _copy_case(target_word, form)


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
                    if "_" not in nm:
                        syns.add(nm)
                    for a in l.antonyms():
                        an = a.name().lower()
                        if "_" not in an:
                            ants.add(an)
            for p in ("n", "v", "a", "r"):
                m = self.wn.morphy(wl, p)
                if m:
                    lems.add(m)
            self._c[wl] = (syns - lems, ants - lems, lems)
        return self._c[wl]

    def classify(self, orig_w, cand_w):
        syns, ants, lems = self._rel(orig_w)
        cl = cand_w.lower()
        if cl in lems:
            return "same_lemma"
        if cl in ants or orig_w.lower() in self._rel(cand_w)[1]:
            return "antonym"
        if cl in syns:
            return "synonym"
        return "other"


def _build_alpha_word_mask(tokenizer, cand_mask_device):
    """Subset of single-WP candidate mask containing strictly alphabetic word tokens."""
    cand_cpu = cand_mask_device.detach().cpu().numpy()
    vocab_size = len(cand_cpu)
    toks = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
    alpha = np.zeros(vocab_size, dtype=bool)
    for i, t in enumerate(toks):
        if cand_cpu[i] and isinstance(t, str) and len(t) > 0 and t.isalpha():
            alpha[i] = True
    return torch.tensor(alpha, dtype=torch.bool, device=cand_mask_device.device)


# ---------------------------------------------------------------------------
# Step 1 & Step 2: Load SWORDS, inflect substitutes, compute MLM probs & C
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_swords_dataset(bert_mlm, tokenizer, cand_mask, alpha_mask, nltk_dir, cfg):
    """Step 1 + Step 2: Build inflected grammatical SWORDS items, candidate sets C_a / C_b, and retention stats."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    assets = absolute(cfg.paths.assets_dir)
    max_len = int(cfg.encoder.max_length)
    K = int(cfg.spec.k_candidates)
    p_thr = float(cfg.spec.prob_filter_threshold)
    acc_thr = float(cfg.spec.accept_threshold)
    mask_id = tokenizer.mask_token_id
    cand_cpu = cand_mask.detach().cpu().numpy()
    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
    wn_rel = _WNRel(nltk_dir)

    def _swp_tid(word):
        ids = tokenizer(word, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and bool(cand_cpu[ids[0]]):
            return int(ids[0])
        return -1

    # 1) Read all SWORDS dev + test targets
    raw_entries = []
    target_stats = Counter()
    for split in ("dev", "test"):
        with gzip.open(assets / f"swords-v1.1_{split}.json.gz", "rt") as f:
            data = json.load(f)
        subs_by_t = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            labs = data["substitute_labels"][sid]
            score = labs.count("TRUE") / max(1, len(labs))
            subs_by_t[sub["target_id"]].append((sub["substitute"], float(score)))
        for tid_s, tinfo in data["targets"].items():
            target_stats["total_targets"] += 1
            orig_w = tinfo["target"]
            orig_tid = _swp_tid(orig_w)
            if orig_tid < 0:
                target_stats["dropped_target_multi_wp"] += 1
                continue
            ctx = data["contexts"][tinfo["context_id"]]["context"]
            off_s = int(tinfo["offset"])
            off_e = off_s + len(orig_w)
            spans = pretok(ctx)
            words = [w for w, _ in spans]
            twi = None
            for wi, (w, (a, b)) in enumerate(spans):
                if (a <= off_s and b >= off_e and w == orig_w) or (a == off_s and w == orig_w):
                    twi = wi
                    break
            if twi is None:
                target_stats["dropped_target_align"] += 1
                continue
            win = _window_around_target(tokenizer, words, twi, max_len=max_len)
            if win is None:
                target_stats["dropped_target_window"] += 1
                continue
            w_sub, ids, wps, new_twi = win
            elig, excl_slots = eligible_slot_mask(w_sub, wps, ids, cand_cpu)
            elig[new_twi] = False
            n_elig = int(elig.sum())
            if n_elig < 2:
                target_stats["dropped_too_few_slots"] += 1
                continue
            raw_entries.append({
                "item_id": f"{split}/{tid_s}",
                "split": split,
                "orig_word": orig_w,
                "orig_tid": orig_tid,
                "swords_pos": tinfo.get("pos", "UNK"),
                "orig_lemma": (tinfo.get("extra") or {}).get("coinco_lemma", orig_w.lower()),
                "words": list(w_sub),
                "ids": list(ids),
                "word_pieces": list(wps),
                "elig": [bool(x) for x in elig],
                "excl_slots": excl_slots,
                "target_wi": int(new_twi),
                "target_wp": int(wps[new_twi][0]),
                "raw_subs": subs_by_t.get(tid_s, []),
            })
            target_stats["retained_targets"] += 1

    # 2) Run spaCy on all retained contexts using exact pre-tokenized Doc
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    docs = [Doc(nlp.vocab, words=e["words"]) for e in raw_entries]
    for _, proc in nlp.pipeline:
        docs = list(proc.pipe(docs, batch_size=256))

    pos_agree = Counter()
    sub_ret = {
        "acceptable": Counter(),
        "unacceptable": Counter(),
        "mid": Counter(),
    }
    slot_excl_tot = Counter()
    all_infl_rows = []
    items = []

    def _cls(sc):
        if sc > acc_thr:
            return "acceptable"
        if sc == 0.0:
            return "unacceptable"
        return "mid"

    # 3) Inflect substitutes and compute full-vocab MLM probs at target slot
    for entry, doc in zip(raw_entries, docs):
        for ek, ev in entry["excl_slots"].items():
            slot_excl_tot[ek] += ev
        twi = entry["target_wi"]
        tok_sp = doc[twi]
        ptb_tag = tok_sp.tag_
        sp_pos = tok_sp.pos_
        sw_pos = entry["swords_pos"]
        pos_agree["total"] += 1
        if sp_pos == sw_pos:
            pos_agree["exact_match"] += 1
        if SPACY_TO_SWORDS_POS.get(sp_pos, sp_pos) == sw_pos:
            pos_agree["coarse_match"] += 1
        pos_agree[f"tag_inflected_{ptb_tag in INFLECTED_TAGS}"] += 1

        # Compute BERT full-vocab MLM distribution at target slot (target masked)
        base = torch.tensor(entry["ids"], dtype=torch.long, device=device)
        L = len(base)
        fwp = entry["target_wp"]
        m_ids = base.clone()
        m_ids[fwp] = mask_id
        logits = bert_full_vocab_logits(
            bert_mlm, m_ids[None], torch.ones(1, L, dtype=torch.bool, device=device),
            torch.tensor([0], device=device), torch.tensor([fwp], device=device),
        )[0]
        p_full = logits.double().softmax(-1)  # full-vocab MLM probability for grammaticality filter
        p_alpha = logits.masked_fill(~alpha_mask, -torch.inf).double().softmax(-1)
        top32_ids = p_alpha.topk(K).indices.tolist()

        # Inflect each substitute
        sub_by_tid = {}  # tid -> (inflected_word, lemma, score, cls_name, p_mlm)
        for raw_sub, sc in entry["raw_subs"]:
            cname = _cls(sc)
            sub_ret[cname]["raw"] += 1
            rs = raw_sub.strip()
            if not rs or len(rs.split()) > 1:
                sub_ret[cname]["dropped_multiword"] += 1
                continue
            infl_w = _inflect_substitute(rs, ptb_tag, entry["orig_word"])
            stid = _swp_tid(infl_w)
            if stid < 0:
                sub_ret[cname]["dropped_multi_wp"] += 1
                continue
            if stid == entry["orig_tid"]:
                sub_ret[cname]["dropped_same_as_target"] += 1
                continue
            p_val = float(p_full[stid].item())
            sub_ret[cname]["retained_a"] += 1
            if p_val >= p_thr:
                sub_ret[cname]["retained_b"] += 1
            # Deduplicate inflected collisions: keep highest score
            if stid not in sub_by_tid or sc > sub_by_tid[stid]["score"]:
                sub_by_tid[stid] = {
                    "tid": stid, "word": infl_w, "lemma": rs,
                    "score": sc, "cls": cname, "p_mlm": p_val,
                }
            all_infl_rows.append({
                "item_id": entry["item_id"],
                "context": " ".join(entry["words"]),
                "target": entry["orig_word"],
                "ptb_tag": ptb_tag,
                "swords_pos": sw_pos,
                "lemma": rs,
                "inflected": infl_w,
                "score": sc,
                "p_mlm": p_val,
            })

        # Unique substitute retention after dedup
        for info in sub_by_tid.values():
            sub_ret[info["cls"]]["unique_a"] += 1
            if info["p_mlm"] >= p_thr:
                sub_ret[info["cls"]]["unique_b"] += 1

        # Build candidate set C_a: index 0 = target, then top-32 alpha + all unique retained subs
        cands_a = [entry["orig_tid"]]
        seen = {entry["orig_tid"]}
        for t in top32_ids:
            if t not in seen:
                cands_a.append(int(t))
                seen.add(int(t))
        for t in sorted(sub_by_tid.keys()):
            if t not in seen:
                cands_a.append(int(t))
                seen.add(int(t))

        # C_b indices inside C_a: target + top-32 alpha + subs with p_mlm >= p_thr
        top32_set = set(top32_ids)
        idx_b = [
            i for i, t in enumerate(cands_a)
            if (i == 0) or (t in top32_set) or (t in sub_by_tid and sub_by_tid[t]["p_mlm"] >= p_thr)
        ]

        ct_a = torch.tensor(cands_a, dtype=torch.long, device=device)
        p_raw_a = p_full[ct_a].cpu().numpy().astype(np.float64)
        cand_words_a = tokenizer.convert_ids_to_tokens(cands_a)
        sub_scores_a = np.array([sub_by_tid[t]["score"] if t in sub_by_tid else -1.0 for t in cands_a], dtype=np.float64)
        sub_cls_a = ["target" if i == 0 else (sub_by_tid[t]["cls"] if t in sub_by_tid else "model_only") for i, t in enumerate(cands_a)]
        wn_rels_a = [
            "target" if i == 0 else wn_rel.classify(entry["orig_lemma"], sub_by_tid[t]["lemma"] if t in sub_by_tid else cand_words_a[i])
            for i, t in enumerate(cands_a)
        ]

        elig = np.array(entry["elig"], dtype=bool)
        all_k = [k for k in range(len(elig)) if elig[k] and k != twi]
        abs_d = np.array([abs(k - twi) for k in all_k], dtype=np.int32)
        signed_d = np.array([k - twi for k in all_k], dtype=np.int32)

        items.append({
            "item_id": entry["item_id"],
            "split": entry["split"],
            "orig_word": entry["orig_word"],
            "orig_tid": entry["orig_tid"],
            "swords_pos": sw_pos,
            "spacy_pos": sp_pos,
            "ptb_tag": ptb_tag,
            "words": entry["words"],
            "ids": entry["ids"],
            "word_pieces": entry["word_pieces"],
            "elig": entry["elig"],
            "target_wi": twi,
            "target_wp": fwp,
            "all_k": all_k,
            "abs_d": abs_d,
            "signed_d": signed_d,
            "c_max": int(abs_d.max()),
            "cands_a": cands_a,
            "cand_words_a": cand_words_a,
            "idx_b": idx_b,
            "p_raw_a": p_raw_a,
            "sub_scores_a": sub_scores_a,
            "sub_cls_a": sub_cls_a,
            "wn_rels_a": wn_rels_a,
            "has_both_a": ("acceptable" in sub_cls_a) and ("unacceptable" in sub_cls_a),
            "has_both_b": any(sub_cls_a[i] == "acceptable" for i in idx_b) and any(sub_cls_a[i] == "unacceptable" for i in idx_b),
        })

    # Sample 100 random inflection rows for eye-check appendix
    rng = np.random.default_rng(int(cfg.seed))
    n_samp = min(int(cfg.spec.n_inflection_sample), len(all_infl_rows))
    samp_idx = sorted(rng.choice(len(all_infl_rows), size=n_samp, replace=False).tolist())
    infl_sample = [all_infl_rows[i] for i in samp_idx]

    stats = {
        "target_stats": dict(target_stats),
        "pos_agreement": {
            "total": int(pos_agree["total"]),
            "exact_rate": float(pos_agree["exact_match"] / max(1, pos_agree["total"])),
            "coarse_rate": float(pos_agree["coarse_match"] / max(1, pos_agree["total"])),
            "inflected_tag_rate": float(pos_agree["tag_inflected_True"] / max(1, pos_agree["total"])),
        },
        "slot_exclusions": dict(slot_excl_tot),
        "substitute_retention": {k: dict(v) for k, v in sub_ret.items()},
        "n_items_has_both_a": int(sum(1 for it in items if it["has_both_a"])),
        "n_items_has_both_b": int(sum(1 for it in items if it["has_both_b"])),
        "mean_C_a": float(np.mean([len(it["cands_a"]) for it in items])),
        "mean_C_b": float(np.mean([len(it["idx_b"]) for it in items])),
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    print(
        f"[STEP1+2 DONE] Retained {len(items)}/{target_stats['total_targets']} targets "
        f"(POS exact={stats['pos_agreement']['exact_rate']*100:.1f}%, coarse={stats['pos_agreement']['coarse_rate']*100:.1f}%, "
        f"both_a={stats['n_items_has_both_a']}, both_b={stats['n_items_has_both_b']}, "
        f"mean |C_a|={stats['mean_C_a']:.1f}, |C_b|={stats['mean_C_b']:.1f}) in {stats['elapsed_seconds']:.1f}s.",
        flush=True,
    )
    return items, stats, infl_sample


# ---------------------------------------------------------------------------
# Step 3 & Step 4 Core Algebra: Range basis U_c, S_c and swap separation spectra
# ---------------------------------------------------------------------------

def _weights_from_raw_p(p_raw, weight_name):
    C = len(p_raw)
    q = p_raw / max(1e-30, float(p_raw.sum()))
    unif = np.full(C, 1.0 / C, dtype=np.float64)
    if weight_name == "q_mix":
        w = 0.5 * q + 0.5 * unif
    elif weight_name == "q":
        w = np.maximum(q, 1e-12)
        w = w / w.sum()
    elif weight_name == "uniform":
        w = unif
    else:
        raise ValueError(f"Unknown weight: {weight_name}")
    return w


@torch.no_grad()
def slot_eigendecomp_gpu(probs_k, w_np):
    """Given probs_k [R, C, M] float64 on GPU and weights w_np [C], compute A_k A_k^T eigendecomp in float64.
    Returns (evals_desc [R, C] np, evecs_desc [R, C, C] np)."""
    device = probs_k.device
    w_t = torch.tensor(w_np, dtype=torch.float64, device=device)
    sw_t = w_t.sqrt()
    L_k = probs_k.clamp_min(1e-30).log()                                    # [R, C, M]
    Lt_k = L_k - (w_t[None, :, None] * L_k).sum(dim=1, keepdim=True)        # [R, C, M]
    pbar_k = (w_t[None, :, None] * probs_k).sum(dim=1).clamp_min(0.0)       # [R, M]
    A_k = sw_t[None, :, None] * Lt_k * pbar_k.sqrt()[:, None, :]            # [R, C, M]
    G_k = torch.bmm(A_k, A_k.transpose(1, 2))                               # [R, C, C]
    G_k = 0.5 * (G_k + G_k.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(G_k)                                   # ascending
    evals = torch.flip(evals, dims=[1]).clamp_min(0.0).cpu().numpy()
    evecs = torch.flip(evecs, dims=[2]).cpu().numpy()
    return evals, evecs


def build_range_basis(evals, evecs, abs_d, w_np, variant, var_frac=0.05):
    """Build nested range basis U_c and orthogonal increments S_c from c = c_max down to 1 in u-space (u = sqrt(w) f).
    Returns dict with c_max, dim_U (array len c_max+1), sat_c (int or 0), Q_S (dict c -> [C, d_c]), Q_acc ([C, D]), nest_viol."""
    R, C = evals.shape
    c_max = int(abs_d.max())
    sqrt_w = np.sqrt(w_np)
    max_rank = C - 1

    # Select kept unit vectors u_i per slot k
    by_c = defaultdict(list)
    slot_u_by_c = defaultdict(list)  # keep (slot_idx, u_vec) for Step 6 attribution
    for ri in range(R):
        ev = evals[ri]
        tot_e = float(ev.sum())
        if tot_e <= 1e-18:
            continue
        if variant == "r1":
            k_sel = 1 if ev[0] > 1e-12 else 0
        elif variant == "r2":
            k_sel = int(min(2, (ev > 1e-12).sum()))
        elif variant == "p5":
            k_sel = int(((ev >= var_frac * tot_e) & (ev > 1e-12)).sum())
            if k_sel == 0 and ev[0] > 1e-12:
                k_sel = 1
        else:
            raise ValueError(f"Unknown variant: {variant}")
        if k_sel > 0:
            dc = int(abs_d[ri])
            for j in range(k_sel):
                u = evecs[ri, :, j]
                by_c[dc].append(u)
                slot_u_by_c[dc].append((ri, u))

    Q_acc = np.zeros((C, 0), dtype=np.float64)
    Q_S = {}
    dim_U = np.zeros(c_max + 1, dtype=np.int32)
    sat_c = 0

    for c in range(c_max, 0, -1):
        vecs = by_c.get(c)
        rem = max_rank - Q_acc.shape[1]
        if vecs and rem > 0:
            B = np.stack(vecs, axis=1)  # [C, m]
            # Project out sqrt_w (ensures exact w-mean zero)
            B = B - np.outer(sqrt_w, sqrt_w @ B)
            # Double-Gram-Schmidt projection out of Q_acc
            if Q_acc.shape[1] > 0:
                B = B - Q_acc @ (Q_acc.T @ B)
                B = B - Q_acc @ (Q_acc.T @ B)
            Ub, sb, _ = np.linalg.svd(B, full_matrices=False)
            k_keep = min(int((sb > 1e-10).sum()), rem)
            if k_keep > 0:
                Q_c = Ub[:, :k_keep]
                # Final hygiene re-orthogonalization
                Q_c = Q_c - np.outer(sqrt_w, sqrt_w @ Q_c)
                if Q_acc.shape[1] > 0:
                    Q_c = Q_c - Q_acc @ (Q_acc.T @ Q_c)
                Q_c, _ = np.linalg.qr(Q_c, mode="reduced")
                Q_S[c] = Q_c
                Q_acc = np.concatenate([Q_acc, Q_c], axis=1)
            else:
                Q_S[c] = np.zeros((C, 0), dtype=np.float64)
        else:
            Q_S[c] = np.zeros((C, 0), dtype=np.float64)
        dim_U[c] = Q_acc.shape[1]
        if sat_c == 0 and dim_U[c] >= max_rank:
            sat_c = c

    # Nesting check: dim_U[c] >= dim_U[c+1] for c = 1..c_max-1
    nest_viol = int(sum(1 for c in range(1, c_max) if dim_U[c] < dim_U[c + 1]))
    return {
        "c_max": c_max,
        "max_rank": max_rank,
        "dim_U": dim_U,
        "sat_c": int(sat_c),
        "saturated": bool(dim_U[1] >= max_rank),
        "Q_S": Q_S,
        "Q_acc": Q_acc,
        "slot_u_by_c": slot_u_by_c,
        "nest_viol": nest_viol,
    }


def compute_swap_spectra(basis, w_np, lr_cutoffs, max_c_curve):
    """Vectorized separation spectra for all candidates ci = 1..C-1 against target w (ci = 0)."""
    C = len(w_np)
    c_max = basis["c_max"]
    sw = np.sqrt(w_np)
    # G_diff[:, j] = e_{j+1}/sw[j+1] - e_0/sw[0] for j = 0..C-2
    G_diff = np.zeros((C, C - 1), dtype=np.float64)
    G_diff[0, :] = -1.0 / sw[0]
    G_diff[np.arange(1, C), np.arange(C - 1)] = 1.0 / sw[1:]

    total = (1.0 / w_np[1:]) + (1.0 / w_np[0])  # [C-1]
    d2_by_c = np.zeros((c_max + 1, C - 1), dtype=np.float64)
    for c in range(1, c_max + 1):
        Qc = basis["Q_S"][c]
        if Qc.shape[1] > 0:
            proj = Qc.T @ G_diff  # [d_c, C-1]
            d2_by_c[c] = (proj ** 2).sum(axis=0)

    visible = d2_by_c[1:].sum(axis=0)  # [C-1]
    max_rel_excess = float(np.max((visible - total) / np.maximum(1.0, total)))
    assert max_rel_excess < 1e-8, f"visible > total relative violation: {max_rel_excess}"
    visible_c = np.minimum(visible, total)
    vis_ok = visible_c > 1e-18
    safe_vis = np.where(vis_ok, visible_c, 1.0)

    lr = {}
    for c_star in lr_cutoffs:
        if c_star <= c_max:
            num = d2_by_c[c_star:].sum(axis=0)
        else:
            num = np.zeros(C - 1, dtype=np.float64)
        lr[c_star] = np.where(vis_ok, num / safe_vis, np.nan)

    cs = np.arange(1, c_max + 1, dtype=np.float64)[:, None]
    centroid = np.where(vis_ok, (cs * d2_by_c[1:]).sum(axis=0) / safe_vis, np.nan)
    vis_frac = visible_c / total

    norm_curve = np.full((max_c_curve, C - 1), np.nan, dtype=np.float64)
    lim = min(max_c_curve, c_max)
    for c in range(1, lim + 1):
        norm_curve[c - 1] = np.where(vis_ok, d2_by_c[c] / safe_vis, np.nan)

    return {
        "visible": visible_c.astype(np.float64),
        "total": total.astype(np.float64),
        "vis_frac": vis_frac.astype(np.float64),
        "centroid": centroid.astype(np.float64),
        "lr": {int(k): v.astype(np.float64) for k, v in lr.items()},
        "norm_curve": norm_curve.astype(np.float32),
        "max_excess": max_rel_excess,
    }


def extract_step6_directions(item, probs_b, basis_b, w_b, support_toks):
    """Step 6: Extract qualitative descriptions of S_c at c in {1, 2, 3, 4, 6, c_max} for headline (b, r1, q_mix)."""
    idx_b = item["idx_b"]
    cwords = [item["cand_words_a"][i] for i in idx_b]
    ccls = [item["sub_cls_a"][i] for i in idx_b]
    p_raw = item["p_raw_a"][idx_b]
    q_b = p_raw / max(1e-30, float(p_raw.sum()))
    sw = np.sqrt(w_b)
    c_max = basis_b["c_max"]
    abs_d = item["abs_d"]
    signed_d = item["signed_d"]
    all_k = item["all_k"]
    target_cs = sorted({c for c in (1, 2, 3, 4, 6, c_max) if 1 <= c <= c_max})
    probs_np = probs_b.cpu().numpy()  # [R, C_b, M]

    out_dirs = []
    for c in target_cs:
        Qc = basis_b["Q_S"][c]
        if Qc.shape[1] == 0:
            continue
        slot_us = basis_b["slot_u_by_c"].get(c, [])
        for di in range(Qc.shape[1]):
            q_vec = Qc[:, di]           # [C_b] in u-space
            f_vec = q_vec / sw          # [C_b] in function space
            order = np.argsort(f_vec)
            top5 = [
                {"word": cwords[i], "f": float(f_vec[i]), "q": float(q_b[i]), "cls": ccls[i]}
                for i in order[::-1][:5]
            ]
            bot5 = [
                {"word": cwords[i], "f": float(f_vec[i]), "q": float(q_b[i]), "cls": ccls[i]}
                for i in order[:5]
            ]
            # Contributing slot k at distance c: max squared overlap |q_vec^T u_k|^2
            best_ri, best_ov = None, -1.0
            for ri, u_k in slot_us:
                ov = float((q_vec @ u_k) ** 2)
                if ov > best_ov:
                    best_ov = ov
                    best_ri = ri
            if best_ri is None:
                cand_ris = np.flatnonzero(abs_d == c)
                best_ri = int(cand_ris[0])
            # Weighted probability shift along f at slot best_ri: dp_f(y) = sum_x w(x) f(x) p_k(x, y)
            wf = w_b * f_vec  # [C_b], sums to 0
            dp_f = wf @ probs_np[best_ri]  # [M]
            g_idx = np.argsort(dp_f)[::-1][:5]
            l_idx = np.argsort(dp_f)[:5]
            k_wi = int(all_k[best_ri])
            out_dirs.append({
                "c": int(c),
                "is_c_max": bool(c == c_max),
                "dir_idx": int(di),
                "slot_offset": int(signed_d[best_ri]),
                "slot_word": item["words"][k_wi],
                "top5_cands": top5,
                "bot5_cands": bot5,
                "gained_fillers": [{"tok": support_toks[int(i)], "dp": float(dp_f[i])} for i in g_idx if dp_f[i] > 0],
                "lost_fillers": [{"tok": support_toks[int(i)], "dp": float(dp_f[i])} for i in l_idx if dp_f[i] < 0],
            })
    return {
        "item_id": item["item_id"],
        "orig_word": item["orig_word"],
        "swords_pos": item["swords_pos"],
        "ptb_tag": item["ptb_tag"],
        "c_max": int(c_max),
        "context": " ".join(item["words"]),
        "directions": out_dirs,
    }


@torch.no_grad()
def process_item_step3(item, bert_mlm, head_s, mask_id, bsz, cfg, extract_s6=False, support_toks=None):
    """Run GPU masked forward passes ONCE for C_a and compute Steps 3+4 for all (filter a/b x 3 weights x 3 r-variants)."""
    device = head_s["E_S_f16"].device
    base = torch.tensor(item["ids"], dtype=torch.long, device=device)
    fwp = item["target_wp"]
    wps = item["word_pieces"]
    all_k_wps = [wps[k][0] for k in item["all_k"]]
    cands_t = torch.tensor(item["cands_a"], dtype=torch.long, device=device)

    # [C_a, R, M] -> transpose to [R, C_a, M]
    probs_a = eval_masked_slots_for_candidates(
        bert_mlm, base, fwp, cands_t, all_k_wps, head_s, mask_id, bsz,
    ).transpose(0, 1).contiguous()

    idx_b = item["idx_b"]
    idx_b_t = torch.tensor(idx_b, dtype=torch.long, device=device)
    probs_b = probs_a.index_select(1, idx_b_t)

    abs_d = item["abs_d"]
    lr_cutoffs = [int(c) for c in cfg.spec.lr_cutoffs]
    max_c_curve = int(cfg.spec.max_c_curve)
    var_frac = float(cfg.spec.var_energy_frac)

    configs_out = {}
    s6_pack = None
    nest_viols = 0
    max_excess = 0.0

    for filt_name, probs_f, p_raw_f in (
        ("a", probs_a, item["p_raw_a"]),
        ("b", probs_b, item["p_raw_a"][idx_b]),
    ):
        for w_name in ("q_mix", "q", "uniform"):
            w_np = _weights_from_raw_p(p_raw_f, w_name)
            evals, evecs = slot_eigendecomp_gpu(probs_f, w_np)
            for r_name in ("r1", "r2", "p5"):
                basis = build_range_basis(evals, evecs, abs_d, w_np, r_name, var_frac=var_frac)
                nest_viols += basis["nest_viol"]
                spec = compute_swap_spectra(basis, w_np, lr_cutoffs, max_c_curve)
                max_excess = max(max_excess, spec["max_excess"])
                key = f"{filt_name}|{r_name}|{w_name}"
                # Store compact dim_U up to max_c_curve + saturation + swap spectra
                dim_curve = np.full(max_c_curve, np.nan, dtype=np.float32)
                sat_curve = np.full(max_c_curve, np.nan, dtype=np.float32)
                lim = min(max_c_curve, basis["c_max"])
                for c in range(1, lim + 1):
                    dim_curve[c - 1] = float(basis["dim_U"][c])
                    sat_curve[c - 1] = 1.0 if basis["dim_U"][c] >= basis["max_rank"] else 0.0
                configs_out[key] = {
                    "c_max": basis["c_max"],
                    "max_rank": basis["max_rank"],
                    "sat_c": basis["sat_c"],
                    "saturated": basis["saturated"],
                    "dim_curve": dim_curve,
                    "sat_curve": sat_curve,
                    "visible": spec["visible"],
                    "vis_frac": spec["vis_frac"],
                    "centroid": spec["centroid"],
                    "lr": spec["lr"],
                    "norm_curve": spec["norm_curve"],
                }
                if extract_s6 and key == "b|r1|q_mix":
                    s6_pack = extract_step6_directions(item, probs_f, basis, w_np, support_toks)

    del probs_a, probs_b
    return {
        "item_id": item["item_id"],
        "swords_pos": item["swords_pos"],
        "ptb_tag": item["ptb_tag"],
        "c_max": item["c_max"],
        "n_slots": len(item["all_k"]),
        "idx_b": idx_b,
        "p_raw_a": item["p_raw_a"],
        "sub_cls_a": item["sub_cls_a"],
        "wn_rels_a": item["wn_rels_a"],
        "configs": configs_out,
        "nest_viols": nest_viols,
        "max_excess": max_excess,
    }, s6_pack


# ---------------------------------------------------------------------------
# Step 5: Effect spectrum at readouts j in {-2, -1, +1, +2} (filter b, r1, q_mix)
# ---------------------------------------------------------------------------

@torch.no_grad()
def process_item_step5(item, bert_mlm, head_s, cand_mask, mask_id, bsz, cfg):
    """Step 5 for one item (filter b, r1, q_mix): marginalise j in L_k, project R_j onto S_c, verify Delta_j identity."""
    device = head_s["E_S_f16"].device
    base = torch.tensor(item["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = item["target_wi"]
    fwp = item["target_wp"]
    wps = item["word_pieces"]
    elig = item["elig"]
    W = len(elig)
    M = head_s["E_S_f16"].shape[0]
    k_j = int(cfg.spec.k_j_fillers)
    lr_cutoffs = [int(c) for c in cfg.spec.lr_cutoffs]

    idx_b = item["idx_b"]
    cands_b = [item["cands_a"][i] for i in idx_b]
    cands_b_t = torch.tensor(cands_b, dtype=torch.long, device=device)
    Cb = len(cands_b)
    w_np = _weights_from_raw_p(item["p_raw_a"][idx_b], "q_mix")
    sw = np.sqrt(w_np)
    sub_cls_b = [item["sub_cls_a"][i] for i in idx_b]

    readout_js = [twi + off for off in (-2, -1, 1, 2) if 0 <= twi + off < W and elig[twi + off]]
    if not readout_js:
        return None

    # Precompute pi_j(x) for all eligible readout_js in ONE batched call!
    j_wps = [wps[j][0] for j in readout_js]
    pi_js_all = eval_masked_slots_for_candidates(
        bert_mlm, base, fwp, cands_b_t, j_wps, head_s, mask_id, bsz,
    )  # [Cb, n_j, M] float64

    readout_results = []
    max_id_err = 0.0
    nest_viols = 0

    for ji, j in enumerate(readout_js):
        j_wp = j_wps[ji]
        orig_j = int(base[j_wp].item())
        slots_k = [k for k in item["all_k"] if k != j]
        if not slots_k:
            continue
        n_sk = len(slots_k)
        abs_d_k = np.array([abs(k - twi) for k in slots_k], dtype=np.int32)

        # Proposals for j with BOTH j and k masked (one batched call for all n_sk slots)
        prop_jk = base[None].expand(n_sk, L).clone()
        k_wps_t = torch.tensor([wps[k][0] for k in slots_k], dtype=torch.long, device=device)
        prop_jk[:, j_wp] = mask_id
        prop_jk[torch.arange(n_sk, device=device), k_wps_t] = mask_id
        lj_k = bert_full_vocab_logits(
            bert_mlm, prop_jk, torch.ones(n_sk, L, dtype=torch.bool, device=device),
            torch.arange(n_sk, device=device), torch.full((n_sk,), j_wp, dtype=torch.long, device=device),
        )
        qj_k = lj_k.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)

        # Compute marginalised p(Y_k | X_0 = x, j marginalised) in slot chunks to bound VRAM
        probs_k_marg = torch.empty(n_sk, Cb, M, dtype=torch.float64, device=device)
        chunk_slots = 8
        for st_k in range(0, n_sk, chunk_slots):
            en_k = min(n_sk, st_k + chunk_slots)
            rows_list, pt_list, meta_k = [], [], []
            cur = 0
            for ki in range(st_k, en_k):
                k_wp = int(k_wps_t[ki].item())
                fj = qj_k[ki].topk(k_j).indices.tolist()
                if orig_j not in fj:
                    fj.append(orig_j)
                fj_t = torch.tensor(fj, dtype=torch.long, device=device)
                wj_t = qj_k[ki, fj_t] / qj_k[ki, fj_t].sum().clamp_min(1e-30)
                Fj = len(fj)
                blk = base[None].expand(Cb * Fj, L).clone()
                blk[:, k_wp] = mask_id
                blk[:, fwp] = cands_b_t.repeat_interleave(Fj)
                blk[:, j_wp] = fj_t.repeat(Cb)
                rows_list.append(blk)
                pt_list.extend([k_wp] * (Cb * Fj))
                meta_k.append((ki, cur, Fj, wj_t))
                cur += Cb * Fj
            all_rows = torch.cat(rows_list, dim=0)
            ls_all = run_batched_support(bert_mlm, all_rows, list(range(cur)), pt_list, head_s, bsz)
            p_all, _ = support_probs_and_logp_vec(ls_all, torch.full((cur,), -1, dtype=torch.long, device=device))
            for ki, r0, Fj, wj_t in meta_k:
                pk_blk = p_all[r0:r0 + Cb * Fj].view(Cb, Fj, M)
                probs_k_marg[ki] = (wj_t[None, :, None] * pk_blk).sum(dim=1)
            del all_rows, ls_all, p_all

        # Build range basis (r1, q_mix) with j excluded & marginalised
        evals, evecs = slot_eigendecomp_gpu(probs_k_marg, w_np)
        del probs_k_marg
        basis = build_range_basis(evals, evecs, abs_d_k, w_np, "r1")
        nest_viols += basis["nest_viol"]
        c_max = basis["c_max"]

        # Readout R_j(x) = log pi_j(x) - log pi_j(C), centred over candidates with weight w
        pi_j = pi_js_all[:, ji, :].cpu().numpy().astype(np.float64)   # [Cb, M]
        pbar_j = (w_np[:, None] * pi_j).sum(axis=0)                   # [M]
        R_j = np.log(np.maximum(pi_j, 1e-30)) - np.log(np.maximum(pbar_j, 1e-30))[None, :]
        R_j = R_j - (w_np[:, None] * R_j).sum(axis=0, keepdims=True)  # w-centred [Cb, M]

        # Project onto S_c in u-space: U_R = diag(sqrt(w)) R_j [Cb, M]
        U_R = sw[:, None] * R_j
        # G_diff_sub for labelled substitutes (acceptable or unacceptable)
        eval_idxs = [i for i in range(1, Cb) if sub_cls_b[i] in ("acceptable", "unacceptable")]
        if not eval_idxs:
            continue

        # Compute Pi_c R_j for every c with dim(S_c) > 0, and exact perp
        pi_c_list = {}
        sum_proj = np.zeros_like(R_j)
        for c in range(1, c_max + 1):
            Qc = basis["Q_S"][c]
            if Qc.shape[1] > 0:
                coeff = Qc.T @ U_R                              # [d_c, M]
                proj_c = (Qc @ coeff) / sw[:, None]             # [Cb, M]
                pi_c_list[c] = proj_c
                sum_proj += proj_c
        perp_R = R_j - sum_proj                                 # [Cb, M]

        # Per labelled swap x: Delta_j = sum_c piece_c + perp_piece; verify identity to 1e-9
        swap_effs = []
        for ci in eval_idxs:
            delta_j = R_j[ci] - R_j[0]                          # [M]
            perp_p = perp_R[ci] - perp_R[0]                     # [M]
            reconstructed = perp_p.copy()
            norm2_by_c = {}
            near_vec = np.zeros(M, dtype=np.float64)
            far_vec = np.zeros(M, dtype=np.float64)
            for c, proj_c in pi_c_list.items():
                pc = proj_c[ci] - proj_c[0]
                reconstructed += pc
                norm2_by_c[c] = float(np.sum(pbar_j * (pc ** 2)))
                if c <= 3:
                    near_vec += pc
                else:
                    far_vec += pc

            id_err = float(np.max(np.abs(delta_j - reconstructed)))
            max_id_err = max(max_id_err, id_err)
            assert id_err < 1e-9, f"Step 5 Delta_j identity error {id_err} on {item['item_id']} j={j-twi}"

            n2_delta = float(np.sum(pbar_j * (delta_j ** 2)))
            n2_perp = float(np.sum(pbar_j * (perp_p ** 2)))
            n2_sum_c = float(sum(norm2_by_c.values()))
            cross_total = n2_delta - (n2_sum_c + n2_perp)
            cross_near_far = float(2.0 * np.sum(pbar_j * near_vec * far_vec))

            lr_eff = {}
            for c_star in lr_cutoffs:
                num = float(sum(v for c, v in norm2_by_c.items() if c >= c_star))
                lr_eff[c_star] = num / n2_sum_c if n2_sum_c > 1e-18 else float("nan")
            centroid_eff = float(sum(c * v for c, v in norm2_by_c.items())) / n2_sum_c if n2_sum_c > 1e-18 else float("nan")

            swap_effs.append({
                "ci": int(ci),
                "cls": sub_cls_b[ci],
                "n2_delta": n2_delta,
                "n2_sum_c": n2_sum_c,
                "n2_perp": n2_perp,
                "cross_total": cross_total,
                "cross_share": cross_total / n2_delta if n2_delta > 1e-18 else float("nan"),
                "perp_share": n2_perp / n2_delta if n2_delta > 1e-18 else float("nan"),
                "cross_near_far": cross_near_far,
                "lr_eff": lr_eff,
                "centroid_eff": centroid_eff,
                "norm2_near": float(sum(v for c, v in norm2_by_c.items() if c <= 3)),
                "norm2_far": float(sum(v for c, v in norm2_by_c.items() if c >= 4)),
            })

        readout_results.append({
            "j_offset": int(j - twi),
            "c_max": int(c_max),
            "dim_U1": int(basis["dim_U"][1]),
            "swaps": swap_effs,
        })

    return {
        "item_id": item["item_id"],
        "swords_pos": item["swords_pos"],
        "readouts": readout_results,
        "max_id_err": max_id_err,
        "nest_viols": nest_viols,
    }


# ---------------------------------------------------------------------------
# Analysis & Statistical Aggregation (Steps 3, 4, 5)
# ---------------------------------------------------------------------------

def _analyze_config(item_records, key, cfg, do_controls=False):
    """Aggregate basis stats, paired diffs, within-item AUCs, spectra curves, POS slices, MixedLM, and WN secondary."""
    filt_name = key.split("|")[0]
    lr_cutoffs = [int(c) for c in cfg.spec.lr_cutoffs]
    max_c_curve = int(cfg.spec.max_c_curve)
    n_boot = int(cfg.spec.n_bootstrap)

    # Basis stats
    dim_mat = np.stack([r["configs"][key]["dim_curve"] for r in item_records], axis=0)
    sat_mat = np.stack([r["configs"][key]["sat_curve"] for r in item_records], axis=0)
    sat_cs = [r["configs"][key]["sat_c"] for r in item_records if r["configs"][key]["saturated"]]
    sat_any = [1.0 if r["configs"][key]["saturated"] else 0.0 for r in item_records]
    basis_stats = {
        "n_items": len(item_records),
        "frac_saturated_ever": float(np.mean(sat_any)),
        "sat_c_mean": float(np.mean(sat_cs)) if sat_cs else float("nan"),
        "sat_c_median": float(np.median(sat_cs)) if sat_cs else float("nan"),
        "dim_U_by_c": {str(c): float(np.nanmean(dim_mat[:, c - 1])) for c in range(1, max_c_curve + 1)},
        "sat_frac_by_c": {str(c): float(np.nanmean(sat_mat[:, c - 1])) for c in range(1, max_c_curve + 1)},
    }

    metrics = [f"LR({c})" for c in lr_cutoffs] + ["centroid", "vis_frac", "visible"]

    def _extract_metric_arr(cfg_rec, mname):
        if mname.startswith("LR("):
            c = int(mname[3:-1])
            return cfg_rec["lr"][c]
        return cfg_rec[mname]

    def _compare_pair(pos_label, neg_label, pos_filter=None, use_wn=False, seed_base=100):
        diffs = {m: [] for m in metrics}
        aucs = {m: [] for m in metrics}
        pos_means = {m: [] for m in metrics}
        neg_means = {m: [] for m in metrics}
        curves_pos, curves_neg = [], []

        for rec in item_records:
            if pos_filter is not None and rec["swords_pos"] != pos_filter:
                continue
            cr = rec["configs"][key]
            idx_use = rec["idx_b"] if filt_name == "b" else list(range(len(rec["sub_cls_a"])))
            labs = [rec["wn_rels_a"][i] if use_wn else rec["sub_cls_a"][i] for i in idx_use[1:]]
            m_pos = np.array([l == pos_label for l in labs], dtype=bool)
            m_neg = np.array([l == neg_label for l in labs], dtype=bool)
            if not (m_pos.any() and m_neg.any()):
                continue
            for m in metrics:
                arr = _extract_metric_arr(cr, m)
                vp = arr[m_pos]
                vn = arr[m_neg]
                vp = vp[np.isfinite(vp)]
                vn = vn[np.isfinite(vn)]
                if len(vp) == 0 or len(vn) == 0:
                    continue
                pm, nm = float(vp.mean()), float(vn.mean())
                pos_means[m].append(pm)
                neg_means[m].append(nm)
                diffs[m].append(pm - nm)
                y = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])
                s = np.concatenate([vp, vn])
                aucs[m].append(float(roc_auc_score(y, s)))

            nc = cr["norm_curve"]  # [max_c_curve, C-1]
            with np.errstate(all="ignore"):
                curves_pos.append(np.nanmean(nc[:, m_pos], axis=1))
                curves_neg.append(np.nanmean(nc[:, m_neg], axis=1))

        res = {}
        for mi, m in enumerate(metrics):
            res[m] = {
                "pos_mean": bootstrap_ci(pos_means[m], n_boot, seed=seed_base + mi * 4),
                "neg_mean": bootstrap_ci(neg_means[m], n_boot, seed=seed_base + mi * 4 + 1),
                "paired_diff": bootstrap_ci(diffs[m], n_boot, seed=seed_base + mi * 4 + 2),
                "within_auc": bootstrap_ci(aucs[m], n_boot, seed=seed_base + mi * 4 + 3),
            }
        curves_out = None
        if curves_pos and curves_neg:
            mp = np.stack(curves_pos, axis=0)
            mn = np.stack(curves_neg, axis=0)
            curves_out = {
                "n_items": int(len(mp)),
                "pos_by_c": {str(c): bootstrap_ci(mp[:, c - 1], n_boot, seed=seed_base + 200 + c) for c in range(1, max_c_curve + 1)},
                "neg_by_c": {str(c): bootstrap_ci(mn[:, c - 1], n_boot, seed=seed_base + 300 + c) for c in range(1, max_c_curve + 1)},
            }
        return {"metrics": res, "curves": curves_out}

    main_cmp = _compare_pair("acceptable", "unacceptable", seed_base=1000)

    out = {"basis_stats": basis_stats, "acc_vs_unacc": main_cmp}
    if do_controls:
        # POS stratification
        out["by_pos"] = {
            p: _compare_pair("acceptable", "unacceptable", pos_filter=p, seed_base=2000 + pi * 500)
            for pi, p in enumerate(SWORDS_POS_ORDER)
        }
        # WordNet secondary
        out["wn_secondary"] = {
            "syn_vs_other": _compare_pair("synonym", "other", use_wn=True, seed_base=5000),
            "ant_vs_other": _compare_pair("antonym", "other", use_wn=True, seed_base=6000),
            "syn_vs_ant": _compare_pair("synonym", "antonym", use_wn=True, seed_base=7000),
        }
        # Plausibility-controlled mixed-effects regression: y ~ is_acc + log_q + C(pos) + (1 | item_id)
        rows = []
        for rec in item_records:
            cr = rec["configs"][key]
            idx_use = rec["idx_b"] if filt_name == "b" else list(range(len(rec["sub_cls_a"])))
            p_raw_sub = rec["p_raw_a"][idx_use]
            q_sub = p_raw_sub / max(1e-30, float(p_raw_sub.sum()))
            for j, orig_i in enumerate(idx_use[1:]):
                cls = rec["sub_cls_a"][orig_i]
                if cls not in ("acceptable", "unacceptable"):
                    continue
                row = {
                    "item_id": rec["item_id"],
                    "is_acc": 1.0 if cls == "acceptable" else 0.0,
                    "log_q": float(np.log(max(1e-30, q_sub[j + 1]))),
                    "pos": rec["swords_pos"],
                }
                for m in metrics:
                    row[m] = float(_extract_metric_arr(cr, m)[j])
                rows.append(row)
        df = pd.DataFrame(rows)
        mixed_out = {}
        for m in metrics:
            sub_df = df[["item_id", "is_acc", "log_q", "pos", m]].dropna().rename(columns={m: "y"})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    md = smf.mixedlm("y ~ is_acc + log_q + C(pos)", sub_df, groups=sub_df["item_id"])
                    fit = md.fit(reml=True, method="lbfgs")
                    if not fit.converged:
                        fit = md.fit(reml=False, method="powell")
                    coef = float(fit.params["is_acc"])
                    se = float(fit.bse["is_acc"])
                    pval = float(fit.pvalues["is_acc"])
                    coef_q = float(fit.params["log_q"])
                    mixed_out[m] = {
                        "n_swaps": int(len(sub_df)),
                        "n_items": int(sub_df["item_id"].nunique()),
                        "coef_is_acc": coef,
                        "se": se,
                        "ci_low": coef - 1.96 * se,
                        "ci_high": coef + 1.96 * se,
                        "pvalue": pval,
                        "coef_log_q": coef_q,
                        "converged": bool(fit.converged),
                    }
                except Exception as exc:
                    mixed_out[m] = {"error": str(exc)}
        out["plausibility_mixedlm"] = mixed_out
    return out


def analyze_step5(step5_records, cfg):
    lr_cutoffs = [int(c) for c in cfg.spec.lr_cutoffs]
    n_boot = int(cfg.spec.n_bootstrap)
    metrics = [f"LR_eff({c})" for c in lr_cutoffs] + ["centroid_eff", "n2_delta", "perp_share", "cross_share"]

    diffs = {m: [] for m in metrics}
    aucs = {m: [] for m in metrics}
    acc_m = {m: [] for m in metrics}
    una_m = {m: [] for m in metrics}
    all_perp, all_cross, all_n2_near, all_n2_far, all_cross_nf = [], [], [], [], []
    max_id_err = 0.0
    nest_viols = 0

    for rec in step5_records:
        if rec is None:
            continue
        max_id_err = max(max_id_err, rec["max_id_err"])
        nest_viols += rec["nest_viols"]
        # Aggregate per item across its readouts j in {-2, -1, +1, +2}
        by_swap_cls = defaultdict(list)
        for ro in rec["readouts"]:
            for sw in ro["swaps"]:
                by_swap_cls[sw["cls"]].append(sw)
                all_perp.append(sw["perp_share"])
                all_cross.append(sw["cross_share"])
                all_n2_near.append(sw["norm2_near"])
                all_n2_far.append(sw["norm2_far"])
                all_cross_nf.append(sw["cross_near_far"])

        acc_list = by_swap_cls.get("acceptable", [])
        una_list = by_swap_cls.get("unacceptable", [])
        if not (acc_list and una_list):
            continue

        def _get(sw, m):
            if m.startswith("LR_eff("):
                return sw["lr_eff"][int(m[7:-1])]
            return sw[m]

        for m in metrics:
            va = np.array([_get(s, m) for s in acc_list], dtype=np.float64)
            vu = np.array([_get(s, m) for s in una_list], dtype=np.float64)
            va = va[np.isfinite(va)]
            vu = vu[np.isfinite(vu)]
            if len(va) == 0 or len(vu) == 0:
                continue
            am, um = float(va.mean()), float(vu.mean())
            acc_m[m].append(am)
            una_m[m].append(um)
            diffs[m].append(am - um)
            y = np.concatenate([np.ones(len(va)), np.zeros(len(vu))])
            sc = np.concatenate([va, vu])
            aucs[m].append(float(roc_auc_score(y, sc)))

    cmp_out = {}
    for mi, m in enumerate(metrics):
        cmp_out[m] = {
            "acc_mean": bootstrap_ci(acc_m[m], n_boot, seed=8000 + mi * 4),
            "unacc_mean": bootstrap_ci(una_m[m], n_boot, seed=8000 + mi * 4 + 1),
            "paired_diff": bootstrap_ci(diffs[m], n_boot, seed=8000 + mi * 4 + 2),
            "within_auc": bootstrap_ci(aucs[m], n_boot, seed=8000 + mi * 4 + 3),
        }

    return {
        "n_items_computed": int(sum(1 for r in step5_records if r is not None)),
        "max_id_err": float(max_id_err),
        "nest_viols": int(nest_viols),
        "piece_norms_summary": {
            "perp_share_mean": float(np.nanmean(all_perp)),
            "perp_share_median": float(np.nanmedian(all_perp)),
            "cross_share_mean": float(np.nanmean(all_cross)),
            "cross_share_median": float(np.nanmedian(all_cross)),
            "norm2_near_mean": float(np.nanmean(all_n2_near)),
            "norm2_far_mean": float(np.nanmean(all_n2_far)),
            "cross_near_far_mean": float(np.nanmean(all_cross_nf)),
        },
        "acc_vs_unacc": cmp_out,
    }


# ---------------------------------------------------------------------------
# Figures & Report
# ---------------------------------------------------------------------------

def make_figures_and_report(step1_stats, infl_sample, step3_summary, step5_summary, step6_items, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    max_c = int(meta["max_c_curve"])
    cs = list(range(1, max_c + 1))
    hl = step3_summary["b|r1|q_mix"]

    # Fig 1: Mean normalised spectra by class (headline + WordNet secondary)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
    cv = hl["acc_vs_unacc"]["curves"]
    for side, col, lbl in (("pos_by_c", "#2ca02c", "Acceptable (>0.5)"), ("neg_by_c", "#d62728", "Unacceptable (0)")):
        ys = [cv[side][str(c)]["point"] for c in cs]
        lo = [cv[side][str(c)]["ci_low"] for c in cs]
        hi = [cv[side][str(c)]["ci_high"] for c in cs]
        axes[0].plot(cs, ys, "o-", color=col, ms=3.8, label=lbl)
        axes[0].fill_between(cs, lo, hi, color=col, alpha=0.15)
    axes[0].set_title("Headline (Filter b, r=1, q_mix): Normalised Spectrum d_c^2 / visible")
    axes[0].set_xlabel("Range c = |k|"); axes[0].set_ylabel("Share of visible separation")
    axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

    wn_s = hl["wn_secondary"]
    for src, side, col, lbl in (
        (wn_s["syn_vs_other"]["curves"], "pos_by_c", "#1f77b4", "WordNet synonym"),
        (wn_s["ant_vs_other"]["curves"], "pos_by_c", "#d62728", "WordNet antonym"),
        (wn_s["syn_vs_other"]["curves"], "neg_by_c", "#7f7f7f", "Other"),
    ):
        if src is None:
            continue
        ys = [src[side][str(c)]["point"] for c in cs]
        axes[1].plot(cs, ys, "o-", color=col, ms=3.5, label=lbl)
    axes[1].set_title("Secondary (WordNet): Normalised Spectrum d_c^2 / visible")
    axes[1].set_xlabel("Range c = |k|"); axes[1].set_ylabel("Share of visible separation")
    axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_normalised_spectra.png", dpi=150); plt.close(fig)

    # Fig 2: dim U_c and saturation fraction against c across r variants
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    for r_name, col, lbl in (("r1", "#1f77b4", "r = 1 (primary)"), ("r2", "#ff7f0e", "r = 2"), ("p5", "#2ca02c", "5% energy threshold")):
        bs = step3_summary[f"b|{r_name}|q_mix"]["basis_stats"]
        axes[0].plot(cs, [bs["dim_U_by_c"][str(c)] for c in cs], "o-", color=col, ms=3.5, label=lbl)
        axes[1].plot(cs, [bs["sat_frac_by_c"][str(c)] for c in cs], "o-", color=col, ms=3.5, label=lbl)
    axes[0].set_title("Mean dim U_c vs c (Filter b, q_mix)")
    axes[0].set_xlabel("Cutoff c"); axes[0].set_ylabel("Mean dim U_c"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)
    axes[1].set_title("Fraction of Items Saturated (dim U_c = |C|-1)")
    axes[1].set_xlabel("Cutoff c"); axes[1].set_ylabel("Saturated fraction"); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_dim_Uc_and_saturation.png", dpi=150); plt.close(fig)

    # Fig 3: LR(c*) by class and POS
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
    cutoffs = [int(c) for c in meta["lr_cutoffs"]]
    x_pos = np.arange(len(cutoffs))
    acc_pts = [hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["pos_mean"]["point"] for c in cutoffs]
    una_pts = [hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["neg_mean"]["point"] for c in cutoffs]
    acc_err = [[hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["pos_mean"]["point"] - hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["pos_mean"]["ci_low"] for c in cutoffs],
               [hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["pos_mean"]["ci_high"] - hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["pos_mean"]["point"] for c in cutoffs]]
    una_err = [[hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["neg_mean"]["point"] - hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["neg_mean"]["ci_low"] for c in cutoffs],
               [hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["neg_mean"]["ci_high"] - hl["acc_vs_unacc"]["metrics"][f"LR({c})"]["neg_mean"]["point"] for c in cutoffs]]
    axes[0].bar(x_pos - 0.18, acc_pts, width=0.35, yerr=acc_err, capsize=3, color="#2ca02c", alpha=0.85, label="Acceptable")
    axes[0].bar(x_pos + 0.18, una_pts, width=0.35, yerr=una_err, capsize=3, color="#d62728", alpha=0.85, label="Unacceptable")
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels([f"LR({c})" for c in cutoffs])
    axes[0].set_ylabel("Mean long-range share"); axes[0].set_title("LR(c*) by Class (Headline)"); axes[0].grid(alpha=0.25, axis="y"); axes[0].legend(fontsize=8)

    p_x = np.arange(len(SWORDS_POS_ORDER))
    for ci_c, (c_val, col, off) in enumerate(((2, "#1f77b4", -0.18), (4, "#9467bd", 0.18))):
        m = f"LR({c_val})"
        pts = [hl["by_pos"][p]["metrics"][m]["paired_diff"]["point"] for p in SWORDS_POS_ORDER]
        lo = [hl["by_pos"][p]["metrics"][m]["paired_diff"]["point"] - hl["by_pos"][p]["metrics"][m]["paired_diff"]["ci_low"] for p in SWORDS_POS_ORDER]
        hi = [hl["by_pos"][p]["metrics"][m]["paired_diff"]["ci_high"] - hl["by_pos"][p]["metrics"][m]["paired_diff"]["point"] for p in SWORDS_POS_ORDER]
        axes[1].bar(p_x + off, pts, width=0.34, yerr=[lo, hi], capsize=3, color=col, alpha=0.85, label=f"Δ {m} (Acc − Unacc)")
    axes[1].axhline(0.0, color="#222", lw=0.9)
    axes[1].set_xticks(p_x); axes[1].set_xticklabels(SWORDS_POS_ORDER)
    axes[1].set_ylabel("Paired difference (Acc − Unacc)"); axes[1].set_title("Paired Δ LR(c*) by Target POS"); axes[1].grid(alpha=0.25, axis="y"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_lr_by_class_and_pos.png", dpi=150); plt.close(fig)

    # Markdown report
    def _ci(d, fmt=".4f"):
        return f"{d['point']:{fmt}} [{d['ci_low']:{fmt}}, {d['ci_high']:{fmt}}]"

    hm = hl["acc_vs_unacc"]["metrics"]
    mlm = hl["plausibility_mixedlm"]
    lines = [
        "# Experiment: `swords_swap_spectrum`",
        "",
        "## Setup & Pilot Extrapolation",
        f"- **Data:** SWORDS v1.1 dev + test (`{step1_stats['target_stats']['retained_targets']}/{step1_stats['target_stats']['total_targets']}` single-WP targets; ran `N_step3 = {meta['n_step3']}`, `N_step5 = {meta['n_step5']}`). Model: `bert-base-cased`, fp16 passes, float64 algebra, support `|S|=6000` (`{meta['source_run']}`).",
        f"- **Pilot timing:** Step 3 pilot (`{meta['pilot3_n']}` items): `{meta['pilot3_sec_per_item']:.2f}` s/item; Step 5 pilot (`{meta['pilot5_n']}` items): `{meta['pilot5_sec_per_item']:.2f}` s/item. Actual total runtime: `{meta['total_seconds'] / 60:.1f}` min.",
        f"- **Step 1 POS cross-check (spaCy vs SWORDS):** exact match `{step1_stats['pos_agreement']['exact_rate']*100:.1f}%`, coarse match (`PROPN→NOUN`, `AUX→VERB`) `{step1_stats['pos_agreement']['coarse_rate']*100:.1f}%`; inflected PTB tag on `{step1_stats['pos_agreement']['inflected_tag_rate']*100:.1f}%` of targets.",
        f"- **Checks:** Step 3 nesting violations = `{meta['step3_nest_viols']}`, max relative `(visible - total)/total` = `{meta['step3_max_excess']:.2e}`; Step 5 nesting violations = `{step5_summary['nest_viols']}`, max `Delta_j` identity error = `{step5_summary['max_id_err']:.2e}`.",
        "",
        "## Verdict (Numerical Only — Headline: Filter (b) `p >= 1e-4`, `r = 1`, `q_mix`)",
    ]
    for m in ("LR(2)", "LR(4)", "centroid", "vis_frac", "visible"):
        d = hm[m]
        reg = mlm.get(m, {})
        reg_str = f"coef={reg['coef_is_acc']:+.4f} [{reg['ci_low']:+.4f}, {reg['ci_high']:+.4f}] (p={reg['pvalue']:.2e})" if "coef_is_acc" in reg else str(reg.get("error", "n/a"))
        lines.append(
            f"- **`{m}` (`N_items = {d['paired_diff']['n']}`):** Acc = `{d['pos_mean']['point']:.4f}`, Unacc = `{d['neg_mean']['point']:.4f}`, "
            f"paired diff = **{_ci(d['paired_diff'], '+.4f')}**, within-item AUC = **{_ci(d['within_auc'])}**, "
            f"MixedLM (`class + log q + POS + (1|item)`): `{reg_str}`."
        )

    lines += [
        "",
        "## Step 1 — Inflection & Retention by Acceptability Class",
        "",
        "| Class | Raw subs | Dropped multi-word | Dropped multi-WP | Dropped = target | Retained (a) (unique) | Retained (b) `p>=1e-4` (unique) | Retention (b)/(a) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in ("acceptable", "unacceptable", "mid"):
        r = step1_stats["substitute_retention"][cname]
        ra = r.get("retained_a", 0)
        rb = r.get("retained_b", 0)
        lines.append(
            f"| `{cname}` | {r.get('raw', 0)} | {r.get('dropped_multiword', 0)} | {r.get('dropped_multi_wp', 0)} | {r.get('dropped_same_as_target', 0)} "
            f"| {ra} ({r.get('unique_a', 0)}) | {rb} ({r.get('unique_b', 0)}) | {100.0 * rb / max(1, ra):.1f}% |"
        )
    lines.append(f"- Items with both acceptable & unacceptable retained: filter (a) = `{step1_stats['n_items_has_both_a']}`, filter (b) = `{step1_stats['n_items_has_both_b']}`; mean `|C_a| = {step1_stats['mean_C_a']:.1f}`, mean `|C_b| = {step1_stats['mean_C_b']:.1f}`.")

    lines += [
        "",
        "## Step 3 — Range Basis Statistics (`dim U_c` & Saturation)",
        "![dim U_c and saturation](figures/fig2_dim_Uc_and_saturation.png)",
        "",
        "| Config (`filter|r|weight`) | Saturated ever | Sat `c` mean / med | `dim U_1` | `dim U_2` | `dim U_4` | `dim U_6` | `dim U_10` | `dim U_20` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("b|r1|q_mix", "b|r2|q_mix", "b|p5|q_mix", "a|r1|q_mix", "b|r1|q", "b|r1|uniform"):
        bs = step3_summary[key]["basis_stats"]
        du = bs["dim_U_by_c"]
        lines.append(
            f"| `{key}` | {bs['frac_saturated_ever']*100:.1f}% | {bs['sat_c_mean']:.1f} / {bs['sat_c_median']:.1f} "
            f"| {du['1']:.1f} | {du['2']:.1f} | {du['4']:.1f} | {du['6']:.1f} | {du['10']:.1f} | {du['20']:.1f} |"
        )

    lines += [
        "",
        "## Step 4 — Separation Spectra, POS Stratification, Robustness & WordNet Secondary",
        "![Normalised spectra](figures/fig1_normalised_spectra.png)",
        "",
        "![LR by class and POS](figures/fig3_lr_by_class_and_pos.png)",
        "",
        "### 4a. Robustness Table (All 18 Settings: Filter × Direction Variant × Weight)",
        "",
        "| Config | `N` | Δ `LR(2)` / AUC | Δ `LR(4)` / AUC | Δ `centroid` / AUC | Δ `vis_frac` / AUC | Raw `visible` Acc vs Unacc |",
        "|---|---:|---|---|---|---|---|",
    ]
    for filt in ("b", "a"):
        for r_name in ("r1", "r2", "p5"):
            for w_name in ("q_mix", "q", "uniform"):
                key = f"{filt}|{r_name}|{w_name}"
                m = step3_summary[key]["acc_vs_unacc"]["metrics"]
                tag = f"**`{key}`**" if key == "b|r1|q_mix" else f"`{key}`"
                lines.append(
                    f"| {tag} | {m['LR(2)']['paired_diff']['n']} "
                    f"| {m['LR(2)']['paired_diff']['point']:+.4f} / {m['LR(2)']['within_auc']['point']:.3f} "
                    f"| {m['LR(4)']['paired_diff']['point']:+.4f} / {m['LR(4)']['within_auc']['point']:.3f} "
                    f"| {m['centroid']['paired_diff']['point']:+.3f} / {m['centroid']['within_auc']['point']:.3f} "
                    f"| {m['vis_frac']['paired_diff']['point']:+.4f} / {m['vis_frac']['within_auc']['point']:.3f} "
                    f"| {m['visible']['pos_mean']['point']:.1f} vs {m['visible']['neg_mean']['point']:.1f} |"
                )

    lines += [
        "",
        "### 4b. POS Stratification & WordNet Secondary (Headline: `b|r1|q_mix`)",
        "",
        "| Slice | `N` | Δ `LR(2)` [95% CI] | AUC `LR(2)` | Δ `LR(4)` [95% CI] | AUC `LR(4)` | Δ `centroid` [95% CI] | Δ `vis_frac` [95% CI] |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    for p in SWORDS_POS_ORDER:
        m = hl["by_pos"][p]["metrics"]
        lines.append(
            f"| POS `{p}` | {m['LR(2)']['paired_diff']['n']} | {_ci(m['LR(2)']['paired_diff'], '+.4f')} | {m['LR(2)']['within_auc']['point']:.3f} "
            f"| {_ci(m['LR(4)']['paired_diff'], '+.4f')} | {m['LR(4)']['within_auc']['point']:.3f} "
            f"| {_ci(m['centroid']['paired_diff'], '+.3f')} | {_ci(m['vis_frac']['paired_diff'], '+.4f')} |"
        )
    for wkey, wlbl in (("syn_vs_other", "WN Synonym vs Other"), ("ant_vs_other", "WN Antonym vs Other"), ("syn_vs_ant", "WN Synonym vs Antonym")):
        m = hl["wn_secondary"][wkey]["metrics"]
        lines.append(
            f"| {wlbl} | {m['LR(2)']['paired_diff']['n']} | {_ci(m['LR(2)']['paired_diff'], '+.4f')} | {m['LR(2)']['within_auc']['point']:.3f} "
            f"| {_ci(m['LR(4)']['paired_diff'], '+.4f')} | {m['LR(4)']['within_auc']['point']:.3f} "
            f"| {_ci(m['centroid']['paired_diff'], '+.3f')} | {_ci(m['vis_frac']['paired_diff'], '+.4f')} |"
        )

    lines += [
        "",
        "## Step 5 — Effect Spectrum at Readouts `j ∈ {-2, -1, +1, +2}` (Filter b, `r=1`, `q_mix`)",
        f"- Items computed: `{step5_summary['n_items_computed']}`; max `Delta_j` identity error = `{step5_summary['max_id_err']:.2e}` (< 1e-9); nesting violations = `{step5_summary['nest_viols']}`.",
        f"- Piece norms (`pbar_j`-weighted): mean `||piece_near||² = {step5_summary['piece_norms_summary']['norm2_near_mean']:.4f}`, mean `||piece_far||² = {step5_summary['piece_norms_summary']['norm2_far_mean']:.4f}`, mean `2⟨near, far⟩ = {step5_summary['piece_norms_summary']['cross_near_far_mean']:+.4f}`, mean `perp_share = {step5_summary['piece_norms_summary']['perp_share_mean']:.4f}` (med `{step5_summary['piece_norms_summary']['perp_share_median']:.4f}`), mean `cross_share = {step5_summary['piece_norms_summary']['cross_share_mean']:+.4f}` (med `{step5_summary['piece_norms_summary']['cross_share_median']:+.4f}`).",
        "",
        "| Effect Metric | `N` | Acc mean | Unacc mean | Paired diff [95% CI] | Within-item AUC [95% CI] |",
        "|---|---:|---:|---:|---|---|",
    ]
    for m in ("LR_eff(2)", "LR_eff(3)", "LR_eff(4)", "LR_eff(6)", "centroid_eff", "n2_delta", "perp_share", "cross_share"):
        d = step5_summary["acc_vs_unacc"][m]
        lines.append(
            f"| `{m}` | {d['paired_diff']['n']} | {d['acc_mean']['point']:.4f} | {d['unacc_mean']['point']:.4f} "
            f"| {_ci(d['paired_diff'], '+.4f')} | {_ci(d['within_auc'])} |"
        )

    lines += [
        "",
        "## Step 6 — Qualitative Reading of Short-Range vs Long-Range Directions (Claude's Qualitative Reading)",
        "<!-- QUALITATIVE_SECTION_PLACEHOLDER -->",
        f"*(Pending manual reading of all `{len(step6_items)}` items in `directions_for_inspection.json`.)*",
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/swords_swap_spectrum_artefacts.pt`",
        "- Summary JSON: `experiments/swords_swap_spectrum/results.json`",
        "- Step 6 directions JSON: `experiments/swords_swap_spectrum/directions_for_inspection.json`",
        "- Figures: `experiments/swords_swap_spectrum/figures/fig1_normalised_spectra.png`, `fig2_dim_Uc_and_saturation.png`, `fig3_lr_by_class_and_pos.png`",
        "",
        "## Appendix A — 100 Random Inflection Check Rows",
        "",
        "| # | `item_id` | Target (`PTB` / `SWORDS`) | Lemma → Inflected | Score | `p_mlm` | Context (excerpt) |",
        "|---:|---|---|---|---:|---:|---|",
    ]
    for idx_r, row in enumerate(infl_sample, 1):
        ctx_short = row["context"].replace("|", "\\|")
        if len(ctx_short) > 120:
            ctx_short = ctx_short[:117] + "..."
        lines.append(
            f"| {idx_r} | `{row['item_id']}` | `{row['target']}` (`{row['ptb_tag']}`/`{row['swords_pos']}`) "
            f"| `{row['lemma']}` → `{row['inflected']}` | {row['score']:.2f} | {row['p_mlm']:.2e} | {ctx_short} |"
        )

    lines += [
        "",
        "## Appendix B — Step 6 Directions (`25` Random Items, Filter b, `r=1`, `q_mix`)",
        "",
        "| Item / Target (`POS`) | `c` (slot) | Top 5 candidates (`f > 0`) | Bottom 5 candidates (`f < 0`) | Gained fillers (`+Δp`) | Lost fillers (`-Δp`) |",
        "|---|---|---|---|---|---|",
    ]
    for it in step6_items:
        hdr = f"`{it['item_id']}` `{it['orig_word']}` (`{it['swords_pos']}`, `c_max={it['c_max']}`)"
        for di, d in enumerate(it["directions"]):
            t5 = ", ".join(f"`{x['word']}`({x['f']:+.1f})" for x in d["top5_cands"])
            b5 = ", ".join(f"`{x['word']}`({x['f']:+.1f})" for x in d["bot5_cands"])
            gf = ", ".join(f"`{x['tok']}`({x['dp']:+.3f})" for x in d["gained_fillers"])
            lf = ", ".join(f"`{x['tok']}`({x['dp']:+.3f})" for x in d["lost_fillers"])
            clbl = f"c={d['c']}{'*' if d['is_c_max'] else ''} ({d['slot_offset']:+d} `{d['slot_word']}`)"
            lines.append(f"| {hdr if di == 0 else ''} | {clbl} | {t5} | {b5} | {gf} | {lf} |")

    (report_dir / "report.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main Pipeline with Upfront Pilots, Budget Scaling, and Checkpointing
# ---------------------------------------------------------------------------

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
    alpha_mask = _build_alpha_word_mask(tokenizer, cand_mask)

    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)
    mask_id = tokenizer.mask_token_id
    bsz = int(cfg.runtime.batch_size)

    # Step 1 + Step 2
    items, step1_stats, infl_sample = build_swords_dataset(
        bert_mlm, tokenizer, cand_mask, alpha_mask, absolute(cfg.paths.nltk_dir), cfg,
    )

    # Deterministic order for pilots, Step 5 subset, and Step 6 subset
    rng = np.random.default_rng(int(cfg.seed))
    perm = rng.permutation(len(items)).tolist()
    ordered_items = [items[i] for i in perm]

    # Step 6 items: 25 random items with both acc/unacc under filter (b) and c_max >= 6
    s6_pool = [it["item_id"] for it in ordered_items if it["has_both_b"] and it["c_max"] >= 6]
    s6_ids = set(s6_pool[:int(cfg.spec.n_step6_items)])

    # Step 5 candidate pool: items with both acc/unacc under filter (b)
    s5_pool = [it for it in ordered_items if it["has_both_b"]]

    # --- UPFRONT PILOT 1: Step 3 on 30 items ---
    n_p3 = min(int(cfg.spec.n_pilot_step3), len(ordered_items))
    t_p3 = time.monotonic()
    step3_records = []
    step6_items = []
    for i in range(n_p3):
        it = ordered_items[i]
        rec, s6 = process_item_step3(
            it, bert_mlm, head_s, mask_id, bsz, cfg,
            extract_s6=(it["item_id"] in s6_ids), support_toks=support_toks,
        )
        step3_records.append(rec)
        if s6 is not None:
            step6_items.append(s6)
    p3_elapsed = time.monotonic() - t_p3
    sec_per_s3 = p3_elapsed / max(1, n_p3)
    est_s3_all = sec_per_s3 * len(ordered_items)
    print(
        f"[PILOT STEP3] {n_p3} items in {p3_elapsed:.1f}s ({sec_per_s3:.2f} s/item) -> "
        f"extrapolated all {len(ordered_items)} items = {est_s3_all / 60:.1f} min.",
        flush=True,
    )

    # --- UPFRONT PILOT 2: Step 5 on 10 items ---
    n_p5 = min(int(cfg.spec.n_pilot_step5), len(s5_pool))
    t_p5 = time.monotonic()
    step5_records = []
    for i in range(n_p5):
        step5_records.append(process_item_step5(s5_pool[i], bert_mlm, head_s, cand_mask, mask_id, bsz, cfg))
    p5_elapsed = time.monotonic() - t_p5
    sec_per_s5 = p5_elapsed / max(1, n_p5)
    n_s5_target = min(int(cfg.spec.n_step5_target), len(s5_pool))
    est_s5_target = sec_per_s5 * n_s5_target
    print(
        f"[PILOT STEP5] {n_p5} items in {p5_elapsed:.1f}s ({sec_per_s5:.2f} s/item) -> "
        f"extrapolated {n_s5_target} items = {est_s5_target / 60:.1f} min.",
        flush=True,
    )

    # Budget allocation (<= budget_hours)
    budget_sec = float(cfg.spec.budget_hours) * 3600.0
    if est_s3_all + est_s5_target <= budget_sec:
        n_s3_final = len(ordered_items)
        n_s5_final = n_s5_target
    elif est_s3_all <= 0.75 * budget_sec:
        n_s3_final = len(ordered_items)
        rem_sec = max(0.0, budget_sec - est_s3_all)
        n_s5_final = max(n_p5, min(n_s5_target, int(rem_sec / max(0.1, sec_per_s5))))
    else:
        n_s3_final = max(n_p3, min(len(ordered_items), int(0.75 * budget_sec / max(0.1, sec_per_s3))))
        n_s5_final = max(n_p5, min(n_s5_target, int(0.25 * budget_sec / max(0.1, sec_per_s5))))

    est_total_min = (sec_per_s3 * n_s3_final + sec_per_s5 * n_s5_final) / 60.0
    print(
        f"[BUDGET PLAN] N_step3={n_s3_final}/{len(ordered_items)}, N_step5={n_s5_final}/{n_s5_target} -> "
        f"projected total compute = {est_total_min:.1f} min (budget {cfg.spec.budget_hours:.1f} h).",
        flush=True,
    )

    # --- FULL STEP 3 (remaining items, checkpointed) ---
    ckpt3_path = tracking.path / "step3_checkpoint.pt"
    ckpt_every3 = int(cfg.spec.ckpt_every_step3)
    t_s3_run = time.monotonic()
    for i in range(n_p3, n_s3_final):
        it = ordered_items[i]
        rec, s6 = process_item_step3(
            it, bert_mlm, head_s, mask_id, bsz, cfg,
            extract_s6=(it["item_id"] in s6_ids), support_toks=support_toks,
        )
        step3_records.append(rec)
        if s6 is not None:
            step6_items.append(s6)
        done = i + 1
        if done % ckpt_every3 == 0 or done == n_s3_final:
            el = (time.monotonic() - t_s3_run) + p3_elapsed
            rate = done / max(1e-6, el)
            eta_m = (n_s3_final - done) / max(1e-6, rate) / 60.0
            atomic_torch_save({"done": done, "step3_records": step3_records, "step6_items": step6_items}, ckpt3_path)
            print(f"[STEP3] {done}/{n_s3_final} items ({el / 60:.1f}m elapsed, ETA {eta_m:.1f}m)", flush=True)

    # --- FULL STEP 5 (remaining items, checkpointed) ---
    ckpt5_path = tracking.path / "step5_checkpoint.pt"
    ckpt_every5 = int(cfg.spec.ckpt_every_step5)
    t_s5_run = time.monotonic()
    for i in range(n_p5, n_s5_final):
        step5_records.append(process_item_step5(s5_pool[i], bert_mlm, head_s, cand_mask, mask_id, bsz, cfg))
        done = i + 1
        if done % ckpt_every5 == 0 or done == n_s5_final:
            el = (time.monotonic() - t_s5_run) + p5_elapsed
            rate = done / max(1e-6, el)
            eta_m = (n_s5_final - done) / max(1e-6, rate) / 60.0
            atomic_torch_save({"done": done, "step5_records": step5_records}, ckpt5_path)
            print(f"[STEP5] {done}/{n_s5_final} items ({el / 60:.1f}m elapsed, ETA {eta_m:.1f}m)", flush=True)

    del bert_mlm, head_s
    torch.cuda.empty_cache()

    # --- Statistical aggregation (Steps 3, 4, 5) ---
    t_agg = time.monotonic()
    step3_summary = {}
    for filt in ("b", "a"):
        for r_name in ("r1", "r2", "p5"):
            for w_name in ("q_mix", "q", "uniform"):
                key = f"{filt}|{r_name}|{w_name}"
                step3_summary[key] = _analyze_config(step3_records, key, cfg, do_controls=(key == "b|r1|q_mix"))
    step5_summary = analyze_step5(step5_records, cfg)
    print(f"[AGG DONE] Statistical analysis & MixedLM finished in {time.monotonic() - t_agg:.1f}s.", flush=True)

    total_sec = float(time.monotonic() - t0)
    meta = {
        "source_run": str(source_run),
        "forge_dir": str(tracking.path),
        "max_c_curve": int(cfg.spec.max_c_curve),
        "lr_cutoffs": [int(c) for c in cfg.spec.lr_cutoffs],
        "pilot3_n": n_p3,
        "pilot3_sec_per_item": float(sec_per_s3),
        "pilot5_n": n_p5,
        "pilot5_sec_per_item": float(sec_per_s5),
        "n_step3": n_s3_final,
        "n_step5": n_s5_final,
        "step3_nest_viols": int(sum(r["nest_viols"] for r in step3_records)),
        "step3_max_excess": float(max(r["max_excess"] for r in step3_records)),
        "total_seconds": total_sec,
    }

    atomic_torch_save(
        {"step1_stats": step1_stats, "step3_records": step3_records, "step5_records": step5_records, "step6_items": step6_items},
        tracking.path / "swords_swap_spectrum_artefacts.pt",
    )
    atomic_json_save(
        {"meta": meta, "step1_stats": step1_stats, "step3_and_4": step3_summary, "step5": step5_summary},
        report_dir / "results.json",
    )
    atomic_json_save({"step6_items": step6_items, "infl_sample": infl_sample}, report_dir / "directions_for_inspection.json")
    make_figures_and_report(step1_stats, infl_sample, step3_summary, step5_summary, step6_items, meta, report_dir)
    print(f"[ALL DONE] swords_swap_spectrum finished in {total_sec / 60:.1f}m -> {report_dir / 'report.md'}", flush=True)

    hm = step3_summary["b|r1|q_mix"]["acc_vs_unacc"]["metrics"]
    tracking.finish({
        "total_sec": total_sec,
        "n_step3": n_s3_final,
        "n_step5": n_s5_final,
        "hl_diff_LR2": hm["LR(2)"]["paired_diff"]["point"],
        "hl_auc_LR2": hm["LR(2)"]["within_auc"]["point"],
        "hl_diff_LR4": hm["LR(4)"]["paired_diff"]["point"],
        "hl_auc_LR4": hm["LR(4)"]["within_auc"]["point"],
        "hl_diff_centroid": hm["centroid"]["paired_diff"]["point"],
        "hl_auc_centroid": hm["centroid"]["within_auc"]["point"],
        "hl_diff_vis_frac": hm["vis_frac"]["paired_diff"]["point"],
        "step5_max_id_err": step5_summary["max_id_err"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.swords_swap_spectrum",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
