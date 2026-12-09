"""Experiment 2 (meaning_swords): Does the far class track SWORDS human substitutability & antonyms?"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import time

from forge import run, start_run
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.far_classes import (
    check_stop_sentinel,
    cluster_average_linkage,
    eligible_slot_mask,
    eval_masked_slots_for_candidates,
    far_slot_indices,
    get_candidates,
    js_divergence_matrix,
    near_slot_indices,
)
from library.io import absolute
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    bert_full_vocab_logits,
    bert_hidden_only,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
)
from library.runtime import configure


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
        words = words[lo:hi + 1]
        twi = twi - lo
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


def load_swords_items(tokenizer, cand_mask, cfg):
    assets = Path(cfg.paths.assets_dir)
    max_len = int(cfg.encoder.max_length)
    c_def = int(cfg.exp2.default_c)
    cand_cpu = cand_mask.detach().cpu().numpy()
    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str

    def _single_wp(w):
        ids = tokenizer(w, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and bool(cand_cpu[ids[0]]):
            return int(ids[0])
        return -1

    items = []
    ret = Counter()
    excl_totals = Counter()
    tot_toks = 0

    for split in ("dev", "test"):
        with gzip.open(assets / f"swords-v1.1_{split}.json.gz", "rt") as f:
            data = json.load(f)
        subs_by_t = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            ret["raw_substitutes"] += 1
            labs = data["substitute_labels"][sid]
            sc = labs.count("TRUE") / max(1, len(labs))
            subs_by_t[sub["target_id"]].append((sub["substitute"], float(sc)))

        for tid, tinfo in sorted(data["targets"].items()):
            ret["raw_targets"] += 1
            orig_w = tinfo["target"]
            orig_tid = _single_wp(orig_w)
            if orig_tid < 0:
                ret["skip_target_multi_wp"] += 1
                continue
            ctx = data["contexts"][tinfo["context_id"]]["context"]
            off_s = int(tinfo["offset"])
            off_e = off_s + len(orig_w)
            spans = pretok(ctx)
            words = [w for w, _ in spans]
            twi = None
            for wi, (w, (a, b)) in enumerate(spans):
                if (a <= off_s and b >= off_e and w == orig_w) or (a == off_s and w == orig_w):
                    twi = wi; break
            if twi is None:
                ret["skip_align"] += 1
                continue
            win = _window_around_target(tokenizer, words, twi, max_len=max_len)
            if win is None:
                ret["skip_window"] += 1
                continue
            w_sub, ids, wps, new_twi = win
            if len(wps[new_twi]) != 1 or int(ids[wps[new_twi][0]]) != orig_tid:
                ret["skip_ctx_multi_wp"] += 1
                continue

            elig, ex = eligible_slot_mask(w_sub, wps, ids, cand_cpu)
            tot_toks += len(w_sub)
            for k, v in ex.items():
                excl_totals[k] += v

            # Require >= 2 eligible far slots on each side under default absolute cutoff
            f_abs = far_slot_indices(elig, new_twi, "absolute", c=c_def)
            if sum(1 for k in f_abs if k < new_twi) < 2 or sum(1 for k in f_abs if k > new_twi) < 2:
                ret["skip_lt2_far_per_side"] += 1
                continue

            # Keep single-WP substitutes (dedup by token id, keeping max score if duplicate casing)
            sub_map = {}
            for sw, sc in subs_by_t.get(tid, []):
                stid = _single_wp(sw)
                if stid < 0 or stid == orig_tid:
                    continue
                if stid not in sub_map or sc > sub_map[stid][1]:
                    sub_map[stid] = (sw, sc)
            if not sub_map:
                ret["skip_no_single_wp_subs"] += 1
                continue

            ret["kept_targets"] += 1
            ret["kept_substitutes"] += len(sub_map)
            items.append({
                "item_id": f"{split}/{tid}", "split": split, "pos": tinfo.get("pos", "UNK"),
                "orig_word": orig_w, "orig_tid": orig_tid,
                "words": w_sub, "ids": ids, "word_pieces": wps, "elig": elig.tolist(),
                "sent_len": len(w_sub), "n_wps": len(ids), "target_wi": new_twi, "target_wp": wps[new_twi][0],
                "subs": [{"word": sw, "tid": stid, "score": sc} for stid, (sw, sc) in sorted(sub_map.items())],
            })

    lens = [x["sent_len"] for x in items]
    wps_l = [x["n_wps"] for x in items]
    info = {
        "retention": dict(ret),
        "target_retention_rate": float(ret["kept_targets"] / max(1, ret["raw_targets"])),
        "sub_retention_rate": float(ret["kept_substitutes"] / max(1, ret["raw_substitutes"])),
        "total_tokens_scanned": tot_toks,
        "exclusion_counts": dict(excl_totals),
        "context_word_len_dist": {
            "min": int(min(lens)), "p25": float(np.percentile(lens, 25)), "median": float(np.median(lens)),
            "p75": float(np.percentile(lens, 75)), "max": int(max(lens)),
        },
        "context_wp_len_dist": {"median": float(np.median(wps_l)), "max": int(max(wps_l))},
    }
    return items, info


class WordNetLexRel:
    def __init__(self, nltk_dir):
        import nltk
        from nltk.corpus import wordnet as wn
        npath = str(nltk_dir)
        if npath not in nltk.data.path:
            nltk.data.path.insert(0, npath)
        wn.ensure_loaded()
        self.wn = wn
        self._cache = {}

    def relations(self, word):
        wl = word.lower()
        if wl not in self._cache:
            syns, ants, lems = set(), set(), {wl}
            for s in self.wn.synsets(wl):
                for l in s.lemmas():
                    name = l.name().lower()
                    if "_" not in name:
                        syns.add(name)
                    for a in l.antonyms():
                        an = a.name().lower()
                        if "_" not in an:
                            ants.add(an)
            for p in ("n", "v", "a", "r"):
                m = self.wn.morphy(wl, p)
                if m:
                    lems.add(m)
            syns -= lems
            ants -= lems
            self._cache[wl] = (syns, ants, lems)
        return self._cache[wl]

    def classify(self, orig_w, cand_w):
        syns, ants, lems = self.relations(orig_w)
        cl = cand_w.lower()
        if cl in lems:
            return "same_lemma"
        if cl in ants:
            return "antonym"
        # Check reverse antonym relation too
        _, c_ants, _ = self.relations(cand_w)
        if orig_w.lower() in c_ants:
            return "antonym"
        if cl in syns:
            return "synonym"
        return "other"


@torch.no_grad()
def evaluate_swords_item(item, bert_mlm, tokenizer, head_s, cand_mask, mask_id, wn_rel, cfg):
    device = cfg.runtime.device
    ec = cfg.exp2
    bsz = int(cfg.runtime.batch_size)
    K = int(ec.k_candidates)
    min_q = float(ec.min_q)
    m_grid = [int(x) for x in ec.m_grid]

    base = torch.tensor(item["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = item["target_wi"]
    fwp = item["target_wp"]
    orig_tid = item["orig_tid"]
    wps = item["word_pieces"]
    elig = np.array(item["elig"], dtype=bool)
    W = item["sent_len"]
    sub_tids = [s["tid"] for s in item["subs"]]

    # Candidate set: orig (idx 0) + all SWORDS substitutes + model top-K (dropping non-sub extras with q < 0.005)
    cands_t, q_t, n_bef, qmass = get_candidates(
        bert_mlm, base, fwp, orig_tid, cand_mask, mask_id, K, extra_tids=sub_tids, min_q=min_q,
    )
    C = len(cands_t)
    tid_to_ci = {int(t): i for i, t in enumerate(cands_t.tolist())}

    # Full-vocab log p(s | context with target masked) for MLM score
    m_base = base.clone(); m_base[fwp] = mask_id
    l_mlm = bert_full_vocab_logits(
        bert_mlm, m_base[None], torch.ones(1, L, dtype=torch.bool, device=device),
        torch.tensor([0], device=device), torch.tensor([fwp], device=device),
    )[0]
    logp_mlm = l_mlm.masked_fill(~cand_mask, -torch.inf).double().log_softmax(-1)

    # Layer-12 hidden state cosine between x_0 and every candidate s at target position
    h_rows = base[None].expand(C, L).clone()
    h_rows[:, fwp] = cands_t
    h_chunks = []
    for st in range(0, C, bsz):
        en = min(C, st + bsz)
        h_chunks.append(bert_hidden_only(
            bert_mlm, h_rows[st:en], torch.ones(en - st, L, dtype=torch.bool, device=device),
            torch.arange(en - st, device=device), torch.full((en - st,), fwp, dtype=torch.long, device=device),
        ).double())
    h_all = torch.cat(h_chunks, dim=0)  # [C, 768]
    h_norm = h_all / h_all.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    hid_cos = (h_norm @ h_norm[0]).cpu().numpy()  # cosine with orig (idx 0)

    # All eligible slots k != twi
    all_k = [k for k in range(W) if elig[k] and k != twi]
    all_k_wps = [wps[k][0] for k in all_k]
    probs_k = eval_masked_slots_for_candidates(bert_mlm, base, fwp, cands_t, all_k_wps, head_s, mask_id, bsz)

    js_by_k = {k: js_divergence_matrix(probs_k[:, idx_k, :]).cpu().numpy() for idx_k, k in enumerate(all_k)}

    def _sum_d(slots):
        D = np.zeros((C, C), dtype=np.float64)
        for k in slots:
            D += js_by_k[k]
        return D

    near_k = near_slot_indices(elig, twi, max_d=3)
    D_near = _sum_d(near_k)
    D_all = _sum_d(all_k)
    D_far_by_param = {}
    clusters_by_param = {}
    for param in ("absolute", "relative", "farthest"):
        fk = far_slot_indices(elig, twi, param, c=int(ec.default_c), rho=float(ec.default_rho), f=int(ec.default_f))
        Df = _sum_d(fk)
        D_far_by_param[param] = Df
        clusters_by_param[param] = {str(m): cluster_average_linkage(Df, m) for m in m_grid}

    # Score every SWORDS substitute
    sub_records = []
    for s in item["subs"]:
        ci = tid_to_ci[s["tid"]]
        rec_s = {
            "word": s["word"], "score": s["score"],
            "acceptable": bool(s["score"] > float(ec.accept_threshold)),
            "strict_binary": (1 if s["score"] > float(ec.accept_threshold) else (0 if s["score"] == 0.0 else -1)),
            "far_abs": float(-D_far_by_param["absolute"][0, ci]),
            "far_rel": float(-D_far_by_param["relative"][0, ci]),
            "far_fth": float(-D_far_by_param["farthest"][0, ci]),
            "near": float(-D_near[0, ci]),
            "all": float(-D_all[0, ci]),
            "mlm": float(logp_mlm[s["tid"]].item()),
            "hid": float(hid_cos[ci]),
            "in_far_class": {
                param: {str(m): bool(clusters_by_param[param][str(m)][ci] == clusters_by_param[param][str(m)][0]) for m in m_grid}
                for param in ("absolute", "relative", "farthest")
            },
        }
        sub_records.append(rec_s)

    # Antonyms / synonyms / random candidates across ALL candidates (excluding index 0 = orig)
    cand_toks = tokenizer.convert_ids_to_tokens(cands_t.tolist())
    rel_records = []
    for ci in range(1, C):
        rel = wn_rel.classify(item["orig_word"], cand_toks[ci])
        if rel == "same_lemma":
            continue
        rel_records.append({
            "word": cand_toks[ci], "rel": rel,
            "in_far_class": {
                param: {str(m): bool(clusters_by_param[param][str(m)][ci] == clusters_by_param[param][str(m)][0]) for m in m_grid}
                for param in ("absolute", "relative", "farthest")
            },
        })

    return {
        "item_id": item["item_id"], "orig_word": item["orig_word"], "pos": item["pos"],
        "n_cands": C, "n_before_drop": n_bef, "qmass": qmass,
        "subs": sub_records, "rel_cands": rel_records,
    }


def summarize_and_report(records, data_info, pilot_info, meta, report_dir):
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    m_grid = ["2", "3", "4", "6"]
    score_keys = ("far_abs", "far_rel", "far_fth", "near", "all", "mlm", "hid")
    n_boot = meta["n_bootstrap"]
    rng = np.random.default_rng(2026)

    # Item-level bootstrap over records
    N = len(records)
    boot_idx = rng.integers(0, N, size=(n_boot, N))

    def _pooled_metrics(rec_list, skey, strict=False):
        ys, ss, cs = [], [], []
        for r in rec_list:
            for s in r["subs"]:
                if strict:
                    if s["strict_binary"] < 0:
                        continue
                    ys.append(s["strict_binary"])
                else:
                    ys.append(int(s["acceptable"]))
                ss.append(s[skey])
                cs.append(s["score"])
        ys = np.asarray(ys); ss = np.asarray(ss); cs = np.asarray(cs)
        auc_v = float(roc_auc_score(ys, ss)) if len(np.unique(ys)) == 2 else float("nan")
        rho_v = float(spearmanr(ss, cs).statistic) if len(ss) > 2 else float("nan")
        return auc_v, rho_v

    # Fast pre-packed arrays per item for 2000-resample item bootstrap
    item_arrays = []
    for r in records:
        subs = r["subs"]
        item_arrays.append({
            "y": np.array([int(s["acceptable"]) for s in subs], dtype=np.int8),
            "y_st": np.array([s["strict_binary"] for s in subs], dtype=np.int8),
            "sc": np.array([s["score"] for s in subs], dtype=np.float64),
            **{k: np.array([s[k] for s in subs], dtype=np.float64) for k in score_keys},
        })

    score_summary = {}
    for sk in score_keys:
        auc_pt, rho_pt = _pooled_metrics(records, sk, strict=False)
        auc_st_pt, _ = _pooled_metrics(records, sk, strict=True)
        b_auc, b_auc_st, b_rho = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for b in range(n_boot):
            idxs = boot_idx[b]
            yb = np.concatenate([item_arrays[i]["y"] for i in idxs])
            sb = np.concatenate([item_arrays[i][sk] for i in idxs])
            cb = np.concatenate([item_arrays[i]["sc"] for i in idxs])
            b_auc[b] = roc_auc_score(yb, sb)
            b_rho[b] = spearmanr(sb, cb).statistic
            yst = np.concatenate([item_arrays[i]["y_st"] for i in idxs])
            m_st = yst >= 0
            b_auc_st[b] = roc_auc_score(yst[m_st], sb[m_st])
        score_summary[sk] = {
            "auc": {"point": auc_pt, "ci_low": float(np.percentile(b_auc, 2.5)), "ci_high": float(np.percentile(b_auc, 97.5))},
            "auc_strict_binary": {"point": auc_st_pt, "ci_low": float(np.percentile(b_auc_st, 2.5)), "ci_high": float(np.percentile(b_auc_st, 97.5))},
            "spearman": {"point": rho_pt, "ci_low": float(np.percentile(b_rho, 2.5)), "ci_high": float(np.percentile(b_rho, 97.5))},
        }

    # Far-class membership rates (acceptable vs unacceptable substitutes; antonyms vs synonyms vs other)
    class_rates = {}
    rel_rates = {}
    for param in ("absolute", "relative", "farthest"):
        class_rates[param] = {}
        rel_rates[param] = {}
        for m in m_grid:
            # Item-bootstrapped pooled rates
            acc_per = [(sum(s["in_far_class"][param][m] for s in r["subs"] if s["acceptable"]),
                        sum(1 for s in r["subs"] if s["acceptable"])) for r in records]
            una_per = [(sum(s["in_far_class"][param][m] for s in r["subs"] if not s["acceptable"]),
                        sum(1 for s in r["subs"] if not s["acceptable"])) for r in records]

            def _boot_rate(pairs):
                num = np.array([p[0] for p in pairs], dtype=np.float64)
                den = np.array([p[1] for p in pairs], dtype=np.float64)
                pt = float(num.sum() / max(1.0, den.sum()))
                br = num[boot_idx].sum(axis=1) / np.maximum(1.0, den[boot_idx].sum(axis=1))
                return {"n": int(den.sum()), "point": pt, "ci_low": float(np.percentile(br, 2.5)), "ci_high": float(np.percentile(br, 97.5))}

            class_rates[param][m] = {"acceptable": _boot_rate(acc_per), "unacceptable": _boot_rate(una_per)}
            rel_rates[param][m] = {}
            for rel_k in ("antonym", "synonym", "other"):
                rp = [(sum(c["in_far_class"][param][m] for c in r["rel_cands"] if c["rel"] == rel_k),
                       sum(1 for c in r["rel_cands"] if c["rel"] == rel_k)) for r in records]
                rel_rates[param][m][rel_k] = _boot_rate(rp)

    summary = {
        "meta": meta, "data_info": data_info, "pilot_info": pilot_info,
        "cands_remaining": {"mean": float(np.mean([r["n_cands"] for r in records])), "median": float(np.median([r["n_cands"] for r in records]))},
        "scores": score_summary, "substitute_class_rates": class_rates, "lexical_relation_rates": rel_rates,
    }

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
    lbls = ["far (abs)", "far (rel)", "far (fth)", "near (<=3)", "all", "mlm", "hid cos"]
    pts = [score_summary[k]["auc"]["point"] for k in score_keys]
    lo = [pts[i] - score_summary[k]["auc"]["ci_low"] for i, k in enumerate(score_keys)]
    hi = [score_summary[k]["auc"]["ci_high"] - pts[i] for i, k in enumerate(score_keys)]
    x = np.arange(len(score_keys))
    axes[0].bar(x, pts, yerr=[lo, hi], capsize=4, color=["#1f77b4", "#4e79a7", "#76b7b2", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"])
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylim(0.45, 1.0); axes[0].set_ylabel("AUC (acceptability > 0.5)")
    axes[0].set_title("Exp 2 SWORDS: Substitutability AUC (95% Item Boot CI)"); axes[0].grid(axis="y", alpha=0.25)

    ms = [2, 3, 4, 6]
    for rk, col, lbl in (("synonym", "#2ca02c", "WordNet synonym"), ("antonym", "#d62728", "WordNet antonym"), ("other", "#7f7f7f", "Random/other cand")):
        ys = [rel_rates["absolute"][str(m)][rk]["point"] for m in ms]
        axes[1].plot(ms, ys, "o-", color=col, label=lbl)
    axes[1].set_title("Exp 2: Rate in Target's Far Class (absolute c=4)")
    axes[1].set_xlabel("m clusters"); axes[1].set_ylabel("P(in target's far class)")
    axes[1].set_ylim(0.0, 1.0); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_swords_auc_and_antonyms.png", dpi=150); plt.close(fig)

    # Report
    ex = data_info["exclusion_counts"]
    ld = data_info["context_word_len_dist"]
    lines = [
        "# Experiment 2: `meaning_swords`",
        "",
        "## Setup & Data Retention",
        f"- **Model & support `S`:** `bert-base-cased` (`fp16` passes, `float64` algebra); support `S` (`|S|=6000`) from `{meta['source_run']}/support_and_basis.pt`, softmax over `S` at masked readouts (identical to `semcor_factorial`).",
        f"- **SWORDS retention:** {data_info['retention']['kept_targets']}/{data_info['retention']['raw_targets']} targets ({data_info['target_retention_rate']*100:.1f}%) and {data_info['retention']['kept_substitutes']}/{data_info['retention']['raw_substitutes']} substitutes ({data_info['sub_retention_rate']*100:.1f}%) retained after single-WP & `>=2` far-slots-per-side filter. Context word length: min={ld['min']}, p25={ld['p25']:.0f}, med={ld['median']:.0f}, p75={ld['p75']:.0f}, max={ld['max']}.",
        f"- **Slot exclusions (across {data_info['total_tokens_scanned']} tokens):** multi-WP={ex.get('multi_wp', 0)}, punctuation={ex.get('punctuation', 0)}, last-before-SEP={ex.get('last_before_sep', 0)}.",
        f"- **Sample & runtime:** `N = {len(records)}` items evaluated (`K = 32` + SWORDS substitutes + orig; mean remaining cands={summary['cands_remaining']['mean']:.1f}, med={summary['cands_remaining']['median']:.1f}). Pilot: {pilot_info['n_pilot']} items in {pilot_info['pilot_sec']:.1f}s; actual runtime = {meta['elapsed_seconds']/60:.1f} min.",
        "",
        "## Verdict: AUC, Spearman & Antonym Far-Class Rates",
        "![SWORDS AUC and antonyms](figures/fig1_swords_auc_and_antonyms.png)",
        "",
        "### Substitutability Scoring (Item-Bootstrap 95% CIs, 2,000 Resamples; SWORDS Acceptability Threshold `score > 0.5`)",
        "",
        "| Score | AUC (`score > 0.5`) [95% CI] | AUC strict (`>0.5` vs `0`) [95% CI] | Spearman `ρ` [95% CI] |",
        "|---|---|---|---|",
    ]
    for sk, lbl in zip(score_keys, lbls):
        d = score_summary[sk]
        lines.append(
            f"| `{lbl}` | **{d['auc']['point']:.4f}** [{d['auc']['ci_low']:.4f}, {d['auc']['ci_high']:.4f}] "
            f"| {d['auc_strict_binary']['point']:.4f} [{d['auc_strict_binary']['ci_low']:.4f}, {d['auc_strict_binary']['ci_high']:.4f}] "
            f"| {d['spearman']['point']:.4f} [{d['spearman']['ci_low']:.4f}, {d['spearman']['ci_high']:.4f}] |"
        )

    lines += [
        "",
        "### Rate of Substitutes & Lexical Relations Falling in Target's Far Class (`absolute c=4`)",
        "",
        "| `m` | Acceptable sub [95% CI] | Unacceptable sub [95% CI] | WordNet Antonym [95% CI] (n) | WordNet Synonym [95% CI] (n) | Random/Other [95% CI] (n) |",
        "|---|---|---|---|---|---|",
    ]
    for m in m_grid:
        ac = class_rates["absolute"][m]["acceptable"]
        un = class_rates["absolute"][m]["unacceptable"]
        an = rel_rates["absolute"][m]["antonym"]
        sy = rel_rates["absolute"][m]["synonym"]
        ot = rel_rates["absolute"][m]["other"]
        lines.append(
            f"| {m} | {ac['point']:.3f} [{ac['ci_low']:.3f}, {ac['ci_high']:.3f}] "
            f"| {un['point']:.3f} [{un['ci_low']:.3f}, {un['ci_high']:.3f}] "
            f"| **{an['point']:.3f}** [{an['ci_low']:.3f}, {an['ci_high']:.3f}] ({an['n']}) "
            f"| {sy['point']:.3f} [{sy['ci_low']:.3f}, {sy['ci_high']:.3f}] ({sy['n']}) "
            f"| {ot['point']:.3f} [{ot['ci_low']:.3f}, {ot['ci_high']:.3f}] ({ot['n']}) |"
        )

    lines += [
        "",
        "Far-class rates under `relative (ρ=0.2)` and `farthest (f=4)` at `m=3`: "
        + ", ".join(
            f"`{p}` acc={class_rates[p]['3']['acceptable']['point']:.3f} / unacc={class_rates[p]['3']['unacceptable']['point']:.3f} / ant={rel_rates[p]['3']['antonym']['point']:.3f} / syn={rel_rates[p]['3']['synonym']['point']:.3f}"
            for p in ("relative", "farthest")
        ) + ".",
        "",
        "## Artefacts",
        f"- Forge store: `{meta['forge_dir']}/exp2_swords_records.pt`",
        f"- Summary JSON: `experiments/meaning_swords/results.json`",
        f"- Figure: `experiments/meaning_swords/figures/fig1_swords_auc_and_antonyms.png`",
    ]
    atomic_json_save(summary, report_dir / "results.json")
    (report_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main(cfg):
    if check_stop_sentinel(Path(__file__).resolve().parents[2]):
        print("[EXP2] STOP sentinel detected (experiments/STOP); exiting immediately.", flush=True)
        return 0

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

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)
    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)
    wn_rel = WordNetLexRel(nltk_dir)

    items, data_info = load_swords_items(tokenizer, cand_mask, cfg)
    rng = random.Random(int(cfg.seed) + 22)
    rng.shuffle(items)
    print(f"[EXP2] Loaded {len(items)} eligible SWORDS items (retention {data_info['target_retention_rate']*100:.1f}%)", flush=True)

    # 30-target pilot
    ec = cfg.exp2
    n_pilot = min(int(ec.pilot_targets), len(items))
    records = []
    tp = time.monotonic()
    for i in range(n_pilot):
        records.append(evaluate_swords_item(items[i], bert_mlm, tokenizer, head_s, cand_mask, tokenizer.mask_token_id, wn_rel, cfg))
    dt_p = time.monotonic() - tp
    sec_per = dt_p / max(1, n_pilot)
    allow_sec = float(ec.budget_hours) * 3600.0
    n_target = min(len(items), max(n_pilot, int(allow_sec / max(1e-6, sec_per))))
    pilot_info = {
        "n_pilot": n_pilot, "pilot_sec": float(dt_p), "sec_per_item": float(sec_per),
        "projected_all_min": float(sec_per * len(items) / 60.0), "chosen_N": n_target,
    }
    print(f"[EXP2 PILOT] {n_pilot} items in {dt_p:.1f}s ({sec_per:.2f}s/item) -> chosen N={n_target} (ETA ~{sec_per*(n_target-n_pilot)/60:.1f}m)", flush=True)

    t_loop = time.monotonic()
    for i in range(n_pilot, n_target):
        records.append(evaluate_swords_item(items[i], bert_mlm, tokenizer, head_s, cand_mask, tokenizer.mask_token_id, wn_rel, cfg))
        if (i + 1) % 100 == 0:
            el = time.monotonic() - t_loop
            eta = (n_target - i - 1) / max(1e-6, (i + 1 - n_pilot) / max(1e-6, el)) / 60.0
            print(f"[EXP2] {i+1}/{n_target} ({el/60:.1f}m, ETA {eta:.1f}m)", flush=True)

    elapsed = float(time.monotonic() - t0)
    art_path = tracking.path / "exp2_swords_records.pt"
    atomic_torch_save({"records": records, "data_info": data_info}, art_path)

    meta = {
        "source_run": str(source_run), "forge_dir": str(tracking.path),
        "elapsed_seconds": elapsed, "n_bootstrap": int(ec.n_bootstrap),
    }
    summary = summarize_and_report(records, data_info, pilot_info, meta, report_dir)
    print(f"[EXP2 DONE] Report written to {report_dir / 'report.md'} in {elapsed/60:.1f}m.", flush=True)
    tracking.finish({
        "N": n_target, "elapsed_sec": elapsed,
        "auc_far_abs": summary["scores"]["far_abs"]["auc"]["point"],
        "auc_near": summary["scores"]["near"]["auc"]["point"],
        "auc_mlm": summary["scores"]["mlm"]["auc"]["point"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.meaning_swords",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
