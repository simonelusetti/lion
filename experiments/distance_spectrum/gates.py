"""Vectorized PyTorch implementations of Gates G0-G5 and controls for the distance spectrum."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy import optimize, stats
import torch
from torch.utils.data import DataLoader

from library.augmentation import mlm_vocab_mask
from library.data import BucketBatches, pad_rows
from library.runtime import sync


# ---------------------------------------------------------------------------
# Shared math, vocabulary, and jackknife primitives
# ---------------------------------------------------------------------------

def build_whole_word_mask(tokenizer, device):
    """Whole-word single-wordpiece non-special non-punctuation token mask for bert-base-cased."""
    base_mask, vocab = mlm_vocab_mask(tokenizer, device="cpu", roundtrip=True)
    clean = [
        bool(m) and (not tok.startswith("[")) and any(ch.isalnum() for ch in tok)
        for m, tok in zip(base_mask.tolist(), vocab)
    ]
    return torch.tensor(clean, dtype=torch.bool, device=device), vocab


def off_focal_softmax(logits, focal_ids):
    """Drop focal token logit (-inf) and softmax the remaining vocabulary."""
    masked = logits.scatter(-1, focal_ids.unsqueeze(-1), -torch.inf)
    return masked.softmax(-1)


def coarse_sqrt_z(probs, support_ids):
    """Coarse-grain probability distributions [N, V] to 513 sqrt-probability coords (512 + rest)."""
    p_s = probs.gather(-1, support_ids)
    in_support = torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, support_ids, True)
    p_rest = probs.masked_fill(in_support, 0.0).sum(-1, keepdim=True)
    return torch.cat((p_s, p_rest), dim=-1).clamp_min(0.0).sqrt()


def jackknife_stats(full_val, loo_vals, alpha=0.05):
    """Delete-1 jackknife SE and t-interval over axis 0 of loo_vals [F, ...]."""
    loo = np.asarray(loo_vals, dtype=np.float64)
    full = np.asarray(full_val, dtype=np.float64)
    F = loo.shape[0]
    mean_loo = loo.mean(axis=0)
    se = np.sqrt(((F - 1.0) / F) * np.sum((loo - mean_loo) ** 2, axis=0))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(1, F - 1)))
    return full, se, full - t_crit * se, full + t_crit * se


def precision_context(precision_mode, device):
    """Return autocast context matching the precision mode chosen in G0."""
    dev_type = torch.device(device).type
    if precision_mode == "bf16":
        return torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=True)
    if precision_mode == "fp16":
        return torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=True)
    return torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=False)


def set_tf32(enabled):
    torch.set_float32_matmul_precision("high" if enabled else "highest")
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.backends.cudnn.allow_tf32 = bool(enabled)


def _collate_id_rows(rows):
    batch = pad_rows(rows, {"ids": 0})
    batch["rows"] = rows
    return batch


# ---------------------------------------------------------------------------
# G0: Plumbing verification
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_g0(encoder, tokenizer, corpus, cfg):
    """Verify off-focal softmax, precision agreement (<1e-4 Hellinger), alignment, and determinism."""
    device = cfg.runtime.device
    lags = list(cfg.distance_spectrum.lags)
    occs = corpus["occurrences"][:100]
    sents = corpus["sentences"]

    rows = [{"ids": sents[o["sent_idx"]]["ids"], "wp_idx": o["wp_idx"], "tok_id": o["token_id"]} for o in occs]
    batch = pad_rows(rows, {"ids": 0})
    ids = batch["ids"].to(device)
    attn = batch["attention"].to(device)
    wp_pos = torch.tensor([r["wp_idx"] for r in rows], dtype=torch.long, device=device)
    focal_ids = torch.tensor([r["tok_id"] for r in rows], dtype=torch.long, device=device)

    # Strict fp32 reference
    set_tf32(False)
    logits_ref = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()

    # 1. Off-focal softmax vs explicit renormalization (fp64 ground truth + fp32 direct comparison)
    logits64 = logits_ref.double()
    z_drop64 = off_focal_softmax(logits64, focal_ids)
    p64 = logits64.softmax(-1)
    p64_zero = p64.scatter(-1, focal_ids.unsqueeze(-1), 0.0)
    z_renorm64 = p64_zero / p64_zero.sum(-1, keepdim=True)
    max_diff_fp64 = float((z_drop64 - z_renorm64).abs().max().item())

    z_drop32 = off_focal_softmax(logits_ref, focal_ids)
    max_diff_fp32_vs_fp64 = float((z_drop32.double() - z_renorm64).abs().max().item())

    p32 = logits_ref.softmax(-1)
    p32_zero = p32.scatter(-1, focal_ids.unsqueeze(-1), 0.0)
    denom32 = p32_zero.sum(-1, keepdim=True)
    z_naive32 = p32_zero / denom32.clamp_min(1e-30)
    max_diff_naive32 = float((z_naive32.double() - z_renorm64).abs().max().item())

    # 2. Precision check vs strict fp32 (Hellinger distance on off-focal distribution)
    sqrt_ref = z_drop32.sqrt()
    precision_checks = {}
    for mode, tf32_flag in (("bf16", True), ("fp16", True), ("fp32_tf32", True)):
        set_tf32(tf32_flag)
        with precision_context(mode, device):
            l_mode = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()
        z_mode = off_focal_softmax(l_mode, focal_ids)
        hellinger = ((sqrt_ref - z_mode.sqrt()).square().sum(-1) * 0.5).sqrt()
        precision_checks[mode] = {
            "mean_hellinger": float(hellinger.mean().item()),
            "max_hellinger": float(hellinger.max().item()),
            "passes_1e-4": bool(float(hellinger.max().item()) < 1e-4),
        }

    # Select fastest passing precision mode; otherwise stay strict fp32.
    selected_precision = "fp32"
    selected_tf32 = False
    for candidate, tf32_flag in (("bf16", True), ("fp16", True), ("fp32_tf32", True)):
        if precision_checks[candidate]["passes_1e-4"]:
            selected_precision = candidate
            selected_tf32 = tf32_flag
            break
    set_tf32(selected_tf32)

    # 3. Determinism check (same input twice under selected precision)
    with precision_context(selected_precision, device):
        out_a = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()
        out_b = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()
    det_max_diff = float((out_a - out_b).abs().max().item())

    # Quick throughput benchmark (sequences/sec on 100-item batch)
    sync(cfg)
    t0 = time.monotonic()
    for _ in range(5):
        with precision_context(selected_precision, device):
            _ = encoder(ids, attn, wp_pos, mlm=True)["logits"]
    sync(cfg)
    seq_per_sec = float(500.0 / max(1e-6, time.monotonic() - t0))

    # 4. 20 word/wordpiece alignment & lag examples (spread across strata)
    by_stratum = defaultdict(list)
    types = corpus["types"]
    for o in corpus["occurrences"]:
        st = types[o["type_id"]]["stratum"]
        if len(by_stratum[st]) < 7:
            by_stratum[st].append(o)
    sample20 = (by_stratum["function"][:7] + by_stratum["content"][:7] + by_stratum["proper"][:6])[:20]
    alignment_examples = []
    alignment_ok = True
    for o in sample20:
        s = sents[o["sent_idx"]]
        i = o["word_idx"]
        p = o["wp_idx"]
        tok_str = tokenizer.convert_ids_to_tokens(s["ids"][p])
        cls_sep_clean = (s["word_ids"][0] == -1) and (s["word_ids"][-1] == -1) and (s["word_ids"][p] == i)
        lag_map = {}
        for d in lags:
            j = i + d
            jp = s["single_pos"][j]
            w_str = s["words"][j]
            if jp >= 0:
                if s["word_ids"][jp] != j:
                    alignment_ok = False
                wp_str = tokenizer.convert_ids_to_tokens(s["ids"][jp])
            else:
                wp_str = "<multi-wp>"
            lag_map[str(d)] = {"word_idx": j, "word": w_str, "wp_idx": jp, "wp": wp_str}
        if not cls_sep_clean or tok_str != s["words"][i]:
            alignment_ok = False
        alignment_examples.append({
            "stratum": types[o["type_id"]]["stratum"],
            "focal_word": s["words"][i],
            "focal_word_idx": i,
            "focal_wp_idx": p,
            "focal_wp": tok_str,
            "num_words": len(s["words"]),
            "num_wordpieces": len(s["ids"]),
            "sentence": " ".join(s["words"]),
            "lags": lag_map,
        })

    passed = (max_diff_fp64 < 1e-10) and (det_max_diff == 0.0) and alignment_ok
    return {
        "status": "PASS" if passed else "FAIL",
        "max_abs_diff_off_focal_fp64": max_diff_fp64,
        "max_abs_diff_off_focal_fp32_vs_fp64": max_diff_fp32_vs_fp64,
        "max_abs_diff_naive_fp32_renorm": max_diff_naive32,
        "precision_checks": precision_checks,
        "selected_precision": selected_precision,
        "selected_tf32": selected_tf32,
        "determinism_max_abs_diff": det_max_diff,
        "alignment_all_valid": alignment_ok,
        "benchmark_seq_per_sec": seq_per_sec,
        "alignment_examples": alignment_examples,
    }


# ---------------------------------------------------------------------------
# G1: SWORDS meaningfulness check (off-focal vs masked column vs unigram)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_g1(encoder, tokenizer, swords_items, swords_stats, unigram_counts, allowed, precision_mode, cfg):
    """Evaluate off-focal vs masked column vs unigram P@10 & R@10 on SWORDS; decide z_mode."""
    device = cfg.runtime.device
    mask_id = tokenizer.mask_token_id
    allowed_cpu = allowed.cpu()

    # Corpus unigram top list (whole-word single-wordpiece tokens)
    unigram_ranked = [
        tid for tid, _ in sorted(unigram_counts.items(), key=lambda kv: kv[1], reverse=True)
        if tid < len(allowed_cpu) and bool(allowed_cpu[tid])
    ][:20]

    def score_preds(pred_ids, gold_set):
        hits = sum(1 for t in pred_ids if t in gold_set)
        return hits / 10.0, hits / max(1, len(gold_set))

    metrics = {
        name: {"p10_strict": [], "r10_strict": [], "p10_lenient": [], "r10_lenient": []}
        for name in ("off_focal", "off_focal_raw", "masked", "masked_raw", "unigram")
    }

    loader = DataLoader(
        swords_items,
        batch_size=int(cfg.runtime.batch_size),
        shuffle=False,
        collate_fn=_collate_id_rows,
        num_workers=0,
    )
    for batch in loader:
        rows = batch["rows"]
        ids = batch["ids"].to(device)
        attn = batch["attention"].to(device)
        wp_pos = torch.tensor([r["wp_pos"] for r in rows], dtype=torch.long, device=device)
        tok_ids = torch.tensor([r["token_id"] for r in rows], dtype=torch.long, device=device)

        with precision_context(precision_mode, device):
            off_logits = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()
            masked_ids = ids.clone()
            masked_ids[torch.arange(len(rows), device=device), wp_pos] = mask_id
            mask_logits = encoder(masked_ids, attn, wp_pos, mlm=True)["logits"].float()

        # Drop target token from off-focal (by definition) and from masked (substitute != target)
        off_raw = off_logits.scatter(-1, tok_ids.unsqueeze(-1), -torch.inf)
        mask_raw = mask_logits.scatter(-1, tok_ids.unsqueeze(-1), -torch.inf)
        off_clean = off_raw.masked_fill(~allowed, -torch.inf)
        mask_clean = mask_raw.masked_fill(~allowed, -torch.inf)

        top_map = {
            "off_focal": off_clean.topk(10, dim=-1).indices.cpu().tolist(),
            "off_focal_raw": off_raw.topk(10, dim=-1).indices.cpu().tolist(),
            "masked": mask_clean.topk(10, dim=-1).indices.cpu().tolist(),
            "masked_raw": mask_raw.topk(10, dim=-1).indices.cpu().tolist(),
        }
        for i, r in enumerate(rows):
            gs = set(r["gold_strict"])
            gl = set(r["gold_lenient"])
            for key, preds in top_map.items():
                p_s, r_s = score_preds(preds[i], gs)
                p_l, r_l = score_preds(preds[i], gl)
                metrics[key]["p10_strict"].append(p_s)
                metrics[key]["r10_strict"].append(r_s)
                metrics[key]["p10_lenient"].append(p_l)
                metrics[key]["r10_lenient"].append(r_l)
            uni = [t for t in unigram_ranked if t != r["token_id"]][:10]
            p_s, r_s = score_preds(uni, gs)
            p_l, r_l = score_preds(uni, gl)
            metrics["unigram"]["p10_strict"].append(p_s)
            metrics["unigram"]["r10_strict"].append(r_s)
            metrics["unigram"]["p10_lenient"].append(p_l)
            metrics["unigram"]["r10_lenient"].append(r_l)

    summary = {
        k: {m: float(np.mean(v)) for m, v in d.items()}
        for k, d in metrics.items()
    }
    off_p10 = summary["off_focal"]["p10_strict"]
    mask_p10 = summary["masked"]["p10_strict"]
    uni_p10 = summary["unigram"]["p10_strict"]
    ratio = off_p10 / max(1e-12, mask_p10)
    switch = (off_p10 < uni_p10) or (off_p10 < 0.5 * mask_p10)
    z_mode = "masked" if switch else "off_focal"
    return {
        "status": "DECISION",
        "decision": f"USE_{z_mode.upper()}",
        "z_mode": z_mode,
        "off_over_masked_p10_ratio": float(ratio),
        "num_items": len(swords_items),
        "swords_stats": swords_stats,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Originals, support sets S_a (512 + rest), and BERT top-50 proposals
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_originals_and_supports(encoder, tokenizer, corpus, z_mode, precision_mode, cfg):
    """Compute top-512 support S_a per type and exact 513-dim original sqrt(Z) for all occurrences."""
    device = cfg.runtime.device
    T = len(corpus["types"])
    V = len(tokenizer)
    S = int(cfg.distance_spectrum.support_size)
    sents = corpus["sentences"]
    occs = corpus["occurrences"]
    mask_id = tokenizer.mask_token_id

    mean_z = torch.zeros(T, V, dtype=torch.float64, device=device)
    type_counts = torch.zeros(T, dtype=torch.long, device=device)

    if z_mode == "off_focal":
        sent_focals = corpus["sent_focals"]
        sent_rows = [
            {"ids": sents[s_idx]["ids"], "focals": [occs[oid] for oid in oids]}
            for s_idx, oids in sorted(sent_focals.items())
        ]
        sampler = BucketBatches([len(r["ids"]) for r in sent_rows], int(cfg.runtime.batch_size), shuffle=False, seed=0)
        loader = DataLoader(sent_rows, batch_sampler=sampler, collate_fn=_collate_id_rows, num_workers=0)

        # Pass 1: accumulate exact mean off-focal distribution per type -> support sets S_a
        for batch in loader:
            rows = batch["rows"]
            ids = batch["ids"].to(device)
            attn = batch["attention"].to(device)
            pos_mask = torch.zeros_like(ids, dtype=torch.bool)
            b_tids, b_toks = [], []
            for b, r in enumerate(rows):
                for o in sorted(r["focals"], key=lambda x: x["wp_idx"]):
                    pos_mask[b, o["wp_idx"]] = True
                    b_tids.append(o["type_id"])
                    b_toks.append(o["token_id"])
            with precision_context(precision_mode, device):
                logits = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()
            tids_t = torch.tensor(b_tids, dtype=torch.long, device=device)
            toks_t = torch.tensor(b_toks, dtype=torch.long, device=device)
            z = off_focal_softmax(logits, toks_t).double()
            mean_z.index_add_(0, tids_t, z)
            type_counts.index_add_(0, tids_t, torch.ones_like(tids_t))

        mean_z /= type_counts.clamp_min(1)[:, None]
        support_ids = mean_z.topk(S, dim=-1).indices  # [T, 512] on device
        mean_support_mass = float(mean_z.gather(-1, support_ids).sum(-1).mean().item())

        # Pass 2: collect 513-dim original sqrt(Z) for every occurrence
        orig_sqrt_z = torch.empty(len(occs), S + 1, dtype=torch.float32, device="cpu")
        for batch in loader:
            rows = batch["rows"]
            ids = batch["ids"].to(device)
            attn = batch["attention"].to(device)
            pos_mask = torch.zeros_like(ids, dtype=torch.bool)
            b_oids, b_tids, b_toks = [], [], []
            for b, r in enumerate(rows):
                for o in sorted(r["focals"], key=lambda x: x["wp_idx"]):
                    pos_mask[b, o["wp_idx"]] = True
                    b_oids.append(o["occ_id"])
                    b_tids.append(o["type_id"])
                    b_toks.append(o["token_id"])
            with precision_context(precision_mode, device):
                logits = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()
            tids_t = torch.tensor(b_tids, dtype=torch.long, device=device)
            toks_t = torch.tensor(b_toks, dtype=torch.long, device=device)
            z = off_focal_softmax(logits, toks_t)
            sq = coarse_sqrt_z(z, support_ids[tids_t])
            orig_sqrt_z[b_oids] = sq.cpu()
    else:
        # Masked column mode: mask focal position itself per occurrence
        occ_rows = [
            {"ids": sents[o["sent_idx"]]["ids"], "occ": o}
            for o in occs
        ]
        sampler = BucketBatches([len(r["ids"]) for r in occ_rows], int(cfg.runtime.batch_size), shuffle=False, seed=0)
        loader = DataLoader(occ_rows, batch_sampler=sampler, collate_fn=_collate_id_rows, num_workers=0)

        for batch in loader:
            rows = batch["rows"]
            ids = batch["ids"].to(device)
            attn = batch["attention"].to(device)
            wp_pos = torch.tensor([r["occ"]["wp_idx"] for r in rows], dtype=torch.long, device=device)
            tids_t = torch.tensor([r["occ"]["type_id"] for r in rows], dtype=torch.long, device=device)
            ids[torch.arange(len(rows), device=device), wp_pos] = mask_id
            with precision_context(precision_mode, device):
                logits = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()
            z = logits.softmax(-1).double()
            mean_z.index_add_(0, tids_t, z)
            type_counts.index_add_(0, tids_t, torch.ones_like(tids_t))

        mean_z /= type_counts.clamp_min(1)[:, None]
        support_ids = mean_z.topk(S, dim=-1).indices
        mean_support_mass = float(mean_z.gather(-1, support_ids).sum(-1).mean().item())

        orig_sqrt_z = torch.empty(len(occs), S + 1, dtype=torch.float32, device="cpu")
        for batch in loader:
            rows = batch["rows"]
            ids = batch["ids"].to(device)
            attn = batch["attention"].to(device)
            wp_pos = torch.tensor([r["occ"]["wp_idx"] for r in rows], dtype=torch.long, device=device)
            tids_t = torch.tensor([r["occ"]["type_id"] for r in rows], dtype=torch.long, device=device)
            oids = [r["occ"]["occ_id"] for r in rows]
            ids[torch.arange(len(rows), device=device), wp_pos] = mask_id
            with precision_context(precision_mode, device):
                logits = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()
            z = logits.softmax(-1)
            orig_sqrt_z[oids] = coarse_sqrt_z(z, support_ids[tids_t]).cpu()

    # Build O(1) echo lookup table: vocab_to_slot[type_id, token_id] -> 0..511 or -1
    vocab_to_slot = torch.full((T, V), -1, dtype=torch.int16, device=device)
    slots = torch.arange(S, dtype=torch.int16, device=device)[None].expand(T, S)
    vocab_to_slot.scatter_(1, support_ids, slots)

    return {
        "support_ids": support_ids.cpu(),
        "vocab_to_slot": vocab_to_slot,
        "orig_sqrt_z": orig_sqrt_z,
        "mean_support_mass": mean_support_mass,
    }


@torch.no_grad()
def sample_proposals(encoder, tokenizer, corpus, allowed, precision_mode, cfg):
    """Mask each unique neighbor edit position once; filter top-50 to whole words != orig; sample K."""
    device = cfg.runtime.device
    sents = corpus["sentences"]
    occs = corpus["occurrences"]
    lags = list(cfg.distance_spectrum.lags)
    K = int(cfg.distance_spectrum.samples_per_edit)
    top_k = int(cfg.distance_spectrum.proposal_top_k)
    mask_id = tokenizer.mask_token_id

    # Collect unique (sent_idx, edit_word_idx) touched by any tracked focal occurrence
    edit_keys = {}  # (s_idx, j) -> edit_id
    edit_rows = []
    skipped_multi_wp = 0
    total_neighbor_links = 0

    for s_idx, oids in sorted(corpus["sent_focals"].items()):
        s = sents[s_idx]
        spos = s["single_pos"]
        seen_j = set()
        for oid in oids:
            i = occs[oid]["word_idx"]
            for d in lags:
                j = i + d
                total_neighbor_links += 1
                jp = spos[j]
                if jp < 0:
                    skipped_multi_wp += 1
                    continue
                if j not in seen_j:
                    seen_j.add(j)
                    key = (s_idx, j)
                    edit_keys[key] = len(edit_rows)
                    edit_rows.append({
                        "ids": s["ids"],
                        "sent_idx": s_idx,
                        "word_idx": j,
                        "wp_idx": jp,
                        "orig_tok_id": s["ids"][jp],
                    })

    N_edits = len(edit_rows)
    proposals = torch.full((N_edits, K), -1, dtype=torch.int32)
    valid_edit = torch.zeros(N_edits, dtype=torch.bool)

    rng = torch.Generator(device=device).manual_seed(int(cfg.seed) + 101)
    sampler = BucketBatches([len(r["ids"]) for r in edit_rows], int(cfg.runtime.proposal_batch_size), shuffle=False, seed=0)
    loader = DataLoader(edit_rows, batch_sampler=sampler, collate_fn=_collate_id_rows, num_workers=0)

    # Map row order back to edit_id
    for idx, r in enumerate(edit_rows):
        r["edit_id"] = idx

    for batch in loader:
        rows = batch["rows"]
        ids = batch["ids"].to(device)
        attn = batch["attention"].to(device)
        wp_pos = torch.tensor([r["wp_idx"] for r in rows], dtype=torch.long, device=device)
        orig_toks = torch.tensor([r["orig_tok_id"] for r in rows], dtype=torch.long, device=device)
        eids = [r["edit_id"] for r in rows]

        ids[torch.arange(len(rows), device=device), wp_pos] = mask_id
        with precision_context(precision_mode, device):
            logits = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()

        top_vals, top_ids = logits.topk(top_k, dim=-1)
        keep = allowed[top_ids] & (top_ids != orig_toks[:, None])
        has_any = keep.any(dim=-1)
        if has_any.any():
            sel_vals = top_vals[has_any].masked_fill(~keep[has_any], -torch.inf)
            sel_probs = sel_vals.softmax(-1)
            drawn_idx = torch.multinomial(sel_probs, K, replacement=True, generator=rng)
            drawn_toks = top_ids[has_any].gather(-1, drawn_idx).int().cpu()
            has_idx = has_any.nonzero().flatten().cpu().tolist()
            for local_pos, b_pos in enumerate(has_idx):
                eid = eids[b_pos]
                proposals[eid] = drawn_toks[local_pos]
                valid_edit[eid] = True

    skipped_empty_top50 = int((~valid_edit).sum().item())
    return {
        "edit_keys": edit_keys,
        "edit_rows": edit_rows,
        "proposals": proposals,
        "valid_edit": valid_edit,
        "stats": {
            "unique_edit_positions": N_edits,
            "valid_edit_positions": int(valid_edit.sum().item()),
            "skipped_empty_top50": skipped_empty_top50,
            "total_neighbor_links": total_neighbor_links,
            "skipped_multi_wp_links": skipped_multi_wp,
            "multi_wp_skip_fraction": float(skipped_multi_wp / max(1, total_neighbor_links)),
        },
    }


# ---------------------------------------------------------------------------
# G2: Signal collection, echo check, position/length bins, and off-manifold control
# ---------------------------------------------------------------------------

def _tercile_edges(values):
    arr = np.asarray(values, dtype=np.float64)
    q1, q2 = np.quantile(arr, [1.0 / 3.0, 2.0 / 3.0])
    return float(q1), float(q2)


def _bin3(val, edges):
    return 0 if val <= edges[0] else (1 if val <= edges[1] else 2)


@torch.no_grad()
def collect_responses_and_g2(encoder, tokenizer, corpus, orig_pack, prop_pack, z_mode, precision_mode, delta_dir, cfg):
    """Run all edited forward passes (sharing passes across focals in off_focal mode), stream 513-d Deltas."""
    device = cfg.runtime.device
    sents = corpus["sentences"]
    occs = corpus["occurrences"]
    types = corpus["types"]
    lags = list(cfg.distance_spectrum.lags)
    lag_to_idx = {d: idx for idx, d in enumerate(lags)}
    L_lags = len(lags)
    T = len(types)
    F = int(cfg.distance_spectrum.num_folds)
    K = int(cfg.distance_spectrum.samples_per_edit)
    S1 = int(cfg.distance_spectrum.support_size) + 1
    mask_id = tokenizer.mask_token_id

    support_ids = orig_pack["support_ids"].to(device)
    vocab_to_slot = orig_pack["vocab_to_slot"]
    orig_sqrt_z = orig_pack["orig_sqrt_z"].to(device)

    # Tercile edges for G4 time invariance (absolute word pos, relative word pos, sentence length)
    abs_pos_edges = _tercile_edges([o["word_idx"] for o in occs])
    rel_pos_edges = _tercile_edges([o["word_idx"] / len(sents[o["sent_idx"]]["words"]) for o in occs])
    len_edges = _tercile_edges([len(sents[o["sent_idx"]]["words"]) for o in occs])
    occ_pos_bin = [_bin3(o["word_idx"], abs_pos_edges) for o in occs]
    occ_rel_bin = [_bin3(o["word_idx"] / len(sents[o["sent_idx"]]["words"]), rel_pos_edges) for o in occs]
    occ_len_bin = [_bin3(len(sents[o["sent_idx"]]["words"]), len_edges) for o in occs]

    # Online accumulators
    trace_sum = torch.zeros(T, L_lags, F, dtype=torch.float64, device=device)
    sample_cnt = torch.zeros(T, L_lags, F, dtype=torch.long, device=device)
    echo_frac_sum = torch.zeros(T, L_lags, F, dtype=torch.float64, device=device)
    echo_sq_sum = torch.zeros(T, L_lags, dtype=torch.float64, device=device)
    total_sq_sum = torch.zeros(T, L_lags, dtype=torch.float64, device=device)

    pos_trace_sum = torch.zeros(3, T, L_lags, dtype=torch.float64, device=device)
    pos_cnt = torch.zeros(3, T, L_lags, dtype=torch.long, device=device)
    rel_trace_sum = torch.zeros(3, T, L_lags, dtype=torch.float64, device=device)
    rel_cnt = torch.zeros(3, T, L_lags, dtype=torch.long, device=device)
    len_trace_sum = torch.zeros(3, T, L_lags, dtype=torch.float64, device=device)
    len_cnt = torch.zeros(3, T, L_lags, dtype=torch.long, device=device)

    # Per-type binary buffers for 513-d fp32 deltas + (lag_idx, fold) uint8 metadata
    delta_dir = Path(delta_dir)
    delta_dir.mkdir(parents=True, exist_ok=True)
    delta_files = [open(delta_dir / f"type_{t:03d}.f32", "wb") for t in range(T)]
    meta_files = [open(delta_dir / f"type_{t:03d}.u8", "wb") for t in range(T)]
    type_written = [0] * T

    edit_rows = prop_pack["edit_rows"]
    proposals = prop_pack["proposals"]
    valid_edit = prop_pack["valid_edit"]
    sent_focals = corpus["sent_focals"]

    t_start = time.monotonic()
    total_forward_passes = 0

    try:
        if z_mode == "off_focal":
            # Build tasks: one per valid edit x K draws; each edit affects all nearby focals in sentence!
            tasks = []
            for eid, er in enumerate(edit_rows):
                if not bool(valid_edit[eid]):
                    continue
                s_idx = er["sent_idx"]
                j = er["word_idx"]
                affected = []
                for oid in sent_focals[s_idx]:
                    o = occs[oid]
                    d = j - o["word_idx"]
                    if d in lag_to_idx:
                        affected.append((oid, o["type_id"], o["wp_idx"], o["token_id"], lag_to_idx[d], o["fold"]))
                if not affected:
                    continue
                # Sort affected by wp_idx so boolean pos_mask.nonzero() matches exact order!
                affected.sort(key=lambda x: x[2])
                s_ids = sents[s_idx]["ids"]
                for k in range(K):
                    tasks.append({
                        "ids": s_ids,
                        "edit_wp": er["wp_idx"],
                        "orig_edit_tok": er["orig_tok_id"],
                        "alt_edit_tok": int(proposals[eid, k].item()),
                        "affected": affected,
                    })

            sampler = BucketBatches([len(r["ids"]) for r in tasks], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
            loader = DataLoader(tasks, batch_sampler=sampler, collate_fn=_collate_id_rows, num_workers=0)

            for step_idx, batch in enumerate(loader):
                rows = batch["rows"]
                ids = batch["ids"].to(device)
                attn = batch["attention"].to(device)
                B = len(rows)
                total_forward_passes += B

                edit_wps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
                alt_toks = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
                ids[torch.arange(B, device=device), edit_wps] = alt_toks

                pos_mask = torch.zeros_like(ids, dtype=torch.bool)
                b_oids, b_tids, b_ftoks, b_lags, b_folds = [], [], [], [], []
                b_orig_ed, b_alt_ed, b_pbin, b_rbin, b_lbin = [], [], [], [], []
                for b, r in enumerate(rows):
                    oe, ae = r["orig_edit_tok"], r["alt_edit_tok"]
                    for oid, tid, wp, ftok, lidx, fold in r["affected"]:
                        pos_mask[b, wp] = True
                        b_oids.append(oid)
                        b_tids.append(tid)
                        b_ftoks.append(ftok)
                        b_lags.append(lidx)
                        b_folds.append(fold)
                        b_orig_ed.append(oe)
                        b_alt_ed.append(ae)
                        b_pbin.append(occ_pos_bin[oid])
                        b_rbin.append(occ_rel_bin[oid])
                        b_lbin.append(occ_len_bin[oid])

                with precision_context(precision_mode, device):
                    logits = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()

                oids_t = torch.tensor(b_oids, dtype=torch.long, device=device)
                tids_t = torch.tensor(b_tids, dtype=torch.long, device=device)
                ftoks_t = torch.tensor(b_ftoks, dtype=torch.long, device=device)
                lags_t = torch.tensor(b_lags, dtype=torch.long, device=device)
                folds_t = torch.tensor(b_folds, dtype=torch.long, device=device)
                orig_ed_t = torch.tensor(b_orig_ed, dtype=torch.long, device=device)
                alt_ed_t = torch.tensor(b_alt_ed, dtype=torch.long, device=device)
                pbin_t = torch.tensor(b_pbin, dtype=torch.long, device=device)
                rbin_t = torch.tensor(b_rbin, dtype=torch.long, device=device)
                lbin_t = torch.tensor(b_lbin, dtype=torch.long, device=device)

                z_ed = off_focal_softmax(logits, ftoks_t)
                delta = coarse_sqrt_z(z_ed, support_ids[tids_t]) - orig_sqrt_z[oids_t]
                sq_norm = (delta * delta).sum(-1).double()

                m_rows = torch.arange(len(b_oids), device=device)
                s_o = vocab_to_slot[tids_t, orig_ed_t].long()
                s_a = vocab_to_slot[tids_t, alt_ed_t].long()
                e_o = delta[m_rows, s_o.clamp_min(0)].double().square() * (s_o >= 0)
                e_a = delta[m_rows, s_a.clamp_min(0)].double().square() * (s_a >= 0)
                echo_sq = e_o + e_a
                echo_frac = torch.where(sq_norm > 0, echo_sq / sq_norm.clamp_min(1e-30), torch.zeros_like(sq_norm))

                flat_tlf = (tids_t * L_lags + lags_t) * F + folds_t
                ones = torch.ones_like(flat_tlf)
                trace_sum.view(-1).index_add_(0, flat_tlf, sq_norm)
                sample_cnt.view(-1).index_add_(0, flat_tlf, ones)
                echo_frac_sum.view(-1).index_add_(0, flat_tlf, echo_frac)

                flat_tl = tids_t * L_lags + lags_t
                echo_sq_sum.view(-1).index_add_(0, flat_tl, echo_sq)
                total_sq_sum.view(-1).index_add_(0, flat_tl, sq_norm)

                flat_ptl = (pbin_t * T + tids_t) * L_lags + lags_t
                pos_trace_sum.view(-1).index_add_(0, flat_ptl, sq_norm)
                pos_cnt.view(-1).index_add_(0, flat_ptl, ones)

                flat_rtl = (rbin_t * T + tids_t) * L_lags + lags_t
                rel_trace_sum.view(-1).index_add_(0, flat_rtl, sq_norm)
                rel_cnt.view(-1).index_add_(0, flat_rtl, ones)

                flat_ltl = (lbin_t * T + tids_t) * L_lags + lags_t
                len_trace_sum.view(-1).index_add_(0, flat_ltl, sq_norm)
                len_cnt.view(-1).index_add_(0, flat_ltl, ones)

                # Stream deltas per type to disk (grouped by type within batch for fast sequential writes)
                delta_np = delta.float().cpu().numpy()
                order = np.argsort(b_tids, kind="mergesort")
                tids_sorted = np.asarray(b_tids, dtype=np.int32)[order]
                meta_sorted = np.stack((np.asarray(b_lags, dtype=np.uint8), np.asarray(b_folds, dtype=np.uint8)), axis=1)[order]
                delta_sorted = delta_np[order]
                uniq_t, starts, counts = np.unique(tids_sorted, return_index=True, return_counts=True)
                for ut, st, cnt in zip(uniq_t.tolist(), starts.tolist(), counts.tolist()):
                    delta_files[ut].write(np.ascontiguousarray(delta_sorted[st:st + cnt]).tobytes())
                    meta_files[ut].write(np.ascontiguousarray(meta_sorted[st:st + cnt]).tobytes())
                    type_written[ut] += cnt

                if (step_idx + 1) % 500 == 0:
                    elapsed = time.monotonic() - t_start
                    rate = total_forward_passes / max(1e-6, elapsed)
                    print(f"[G2] batch {step_idx + 1}/{len(loader)} | passes={total_forward_passes:,}/{len(tasks):,} | {rate:.0f} seq/s | {elapsed:.1f}s", flush=True)
        else:
            # Masked column fallback mode: each (occ, edit_j, k) masks focal & edits j
            tasks = []
            edit_keys = prop_pack["edit_keys"]
            for o in occs:
                s_idx = o["sent_idx"]
                s_ids = sents[s_idx]["ids"]
                for d in lags:
                    eid = edit_keys.get((s_idx, o["word_idx"] + d))
                    if eid is None or not bool(valid_edit[eid]):
                        continue
                    er = edit_rows[eid]
                    for k in range(K):
                        tasks.append({
                            "ids": s_ids,
                            "occ_id": o["occ_id"],
                            "type_id": o["type_id"],
                            "focal_wp": o["wp_idx"],
                            "lag_idx": lag_to_idx[d],
                            "fold": o["fold"],
                            "edit_wp": er["wp_idx"],
                            "orig_edit_tok": er["orig_tok_id"],
                            "alt_edit_tok": int(proposals[eid, k].item()),
                        })

            sampler = BucketBatches([len(r["ids"]) for r in tasks], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
            loader = DataLoader(tasks, batch_sampler=sampler, collate_fn=_collate_id_rows, num_workers=0)

            for step_idx, batch in enumerate(loader):
                rows = batch["rows"]
                ids = batch["ids"].to(device)
                attn = batch["attention"].to(device)
                B = len(rows)
                total_forward_passes += B
                arange_b = torch.arange(B, device=device)

                focal_wps = torch.tensor([r["focal_wp"] for r in rows], dtype=torch.long, device=device)
                edit_wps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
                alt_toks = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
                ids[arange_b, edit_wps] = alt_toks
                ids[arange_b, focal_wps] = mask_id

                with precision_context(precision_mode, device):
                    logits = encoder(ids, attn, focal_wps, mlm=True)["logits"].float()

                oids_t = torch.tensor([r["occ_id"] for r in rows], dtype=torch.long, device=device)
                tids_t = torch.tensor([r["type_id"] for r in rows], dtype=torch.long, device=device)
                lags_t = torch.tensor([r["lag_idx"] for r in rows], dtype=torch.long, device=device)
                folds_t = torch.tensor([r["fold"] for r in rows], dtype=torch.long, device=device)
                orig_ed_t = torch.tensor([r["orig_edit_tok"] for r in rows], dtype=torch.long, device=device)
                pbin_t = torch.tensor([occ_pos_bin[r["occ_id"]] for r in rows], dtype=torch.long, device=device)
                rbin_t = torch.tensor([occ_rel_bin[r["occ_id"]] for r in rows], dtype=torch.long, device=device)
                lbin_t = torch.tensor([occ_len_bin[r["occ_id"]] for r in rows], dtype=torch.long, device=device)

                z_ed = logits.softmax(-1)
                delta = coarse_sqrt_z(z_ed, support_ids[tids_t]) - orig_sqrt_z[oids_t]
                sq_norm = (delta * delta).sum(-1).double()

                s_o = vocab_to_slot[tids_t, orig_ed_t].long()
                s_a = vocab_to_slot[tids_t, alt_toks].long()
                e_o = delta[arange_b, s_o.clamp_min(0)].double().square() * (s_o >= 0)
                e_a = delta[arange_b, s_a.clamp_min(0)].double().square() * (s_a >= 0)
                echo_sq = e_o + e_a
                echo_frac = torch.where(sq_norm > 0, echo_sq / sq_norm.clamp_min(1e-30), torch.zeros_like(sq_norm))

                flat_tlf = (tids_t * L_lags + lags_t) * F + folds_t
                ones = torch.ones_like(flat_tlf)
                trace_sum.view(-1).index_add_(0, flat_tlf, sq_norm)
                sample_cnt.view(-1).index_add_(0, flat_tlf, ones)
                echo_frac_sum.view(-1).index_add_(0, flat_tlf, echo_frac)

                flat_tl = tids_t * L_lags + lags_t
                echo_sq_sum.view(-1).index_add_(0, flat_tl, echo_sq)
                total_sq_sum.view(-1).index_add_(0, flat_tl, sq_norm)

                flat_ptl = (pbin_t * T + tids_t) * L_lags + lags_t
                pos_trace_sum.view(-1).index_add_(0, flat_ptl, sq_norm)
                pos_cnt.view(-1).index_add_(0, flat_ptl, ones)

                flat_rtl = (rbin_t * T + tids_t) * L_lags + lags_t
                rel_trace_sum.view(-1).index_add_(0, flat_rtl, sq_norm)
                rel_cnt.view(-1).index_add_(0, flat_rtl, ones)

                flat_ltl = (lbin_t * T + tids_t) * L_lags + lags_t
                len_trace_sum.view(-1).index_add_(0, flat_ltl, sq_norm)
                len_cnt.view(-1).index_add_(0, flat_ltl, ones)

                b_tids = [r["type_id"] for r in rows]
                b_lags = [r["lag_idx"] for r in rows]
                b_folds = [r["fold"] for r in rows]
                delta_np = delta.float().cpu().numpy()
                order = np.argsort(b_tids, kind="mergesort")
                tids_sorted = np.asarray(b_tids, dtype=np.int32)[order]
                meta_sorted = np.stack((np.asarray(b_lags, dtype=np.uint8), np.asarray(b_folds, dtype=np.uint8)), axis=1)[order]
                delta_sorted = delta_np[order]
                uniq_t, starts, counts = np.unique(tids_sorted, return_index=True, return_counts=True)
                for ut, st, cnt in zip(uniq_t.tolist(), starts.tolist(), counts.tolist()):
                    delta_files[ut].write(np.ascontiguousarray(delta_sorted[st:st + cnt]).tobytes())
                    meta_files[ut].write(np.ascontiguousarray(meta_sorted[st:st + cnt]).tobytes())
                    type_written[ut] += cnt

                if (step_idx + 1) % 500 == 0:
                    elapsed = time.monotonic() - t_start
                    rate = total_forward_passes / max(1e-6, elapsed)
                    print(f"[G2-masked] batch {step_idx + 1}/{len(loader)} | passes={total_forward_passes:,}/{len(tasks):,} | {rate:.0f} seq/s | {elapsed:.1f}s", flush=True)
    finally:
        for f in delta_files:
            f.close()
        for f in meta_files:
            f.close()

    # Aggregate G2 statistics with 20-fold jackknife CIs
    ts = trace_sum.cpu().numpy()       # [T, 12, F]
    sc = sample_cnt.cpu().numpy()      # [T, 12, F]
    ef = echo_frac_sum.cpu().numpy()   # [T, 12, F]
    esq = echo_sq_sum.cpu().numpy()    # [T, 12]
    tsq = total_sq_sum.cpu().numpy()   # [T, 12]

    strata_map = {"all": list(range(T))}
    for st in ("function", "content", "proper"):
        strata_map[st] = [t["type_id"] for t in types if t["stratum"] == st]

    def summarize_group(type_indices):
        ts_g = ts[type_indices]
        sc_g = sc[type_indices]
        ef_g = ef[type_indices]
        full_type = ts_g.sum(axis=2) / np.maximum(1, sc_g.sum(axis=2))  # [Tg, 12]
        full_mean = full_type.mean(axis=0)
        loo_means = []
        for f in range(F):
            num = ts_g.sum(axis=2) - ts_g[:, :, f]
            den = sc_g.sum(axis=2) - sc_g[:, :, f]
            loo_means.append((num / np.maximum(1, den)).mean(axis=0))
        mean, se, lo, hi = jackknife_stats(full_mean, loo_means)

        # Echo mean per lag (average of per-sample echo fraction across types)
        echo_type = ef_g.sum(axis=2) / np.maximum(1, sc_g.sum(axis=2))
        echo_full = echo_type.mean(axis=0)
        echo_loo = []
        for f in range(F):
            num = ef_g.sum(axis=2) - ef_g[:, :, f]
            den = sc_g.sum(axis=2) - sc_g[:, :, f]
            echo_loo.append((num / np.maximum(1, den)).mean(axis=0))
        e_mean, e_se, e_lo, e_hi = jackknife_stats(echo_full, echo_loo)
        e_ratio = (esq[type_indices].sum(axis=0) / np.maximum(1e-30, tsq[type_indices].sum(axis=0))).tolist()
        return {
            "trace_mean": mean.tolist(),
            "trace_se": se.tolist(),
            "trace_ci95_lo": lo.tolist(),
            "trace_ci95_hi": hi.tolist(),
            "echo_mean_frac": e_mean.tolist(),
            "echo_ci95_lo": e_lo.tolist(),
            "echo_ci95_hi": e_hi.tolist(),
            "echo_energy_ratio": e_ratio,
        }

    profiles = {name: summarize_group(idxs) for name, idxs in strata_map.items()}
    pooled = profiles["all"]
    lo_all = pooled["trace_ci95_lo"]
    tr_all = pooled["trace_mean"]
    idx_m1, idx_p1 = lag_to_idx[-1], lag_to_idx[1]
    idx_m6, idx_p6 = lag_to_idx[-6], lag_to_idx[6]
    above_zero = all(v > 0 for v in lo_all)
    not_flat = (tr_all[idx_m1] > 1.5 * tr_all[idx_m6]) and (tr_all[idx_p1] > 1.5 * tr_all[idx_p6])
    echo_flags = [lags[i] for i, v in enumerate(pooled["echo_mean_frac"]) if v > 0.05]

    # Package time-invariance arrays for G4
    def bin_profiles(sum_t, cnt_t):
        s_np = sum_t.cpu().numpy()
        c_np = cnt_t.cpu().numpy()
        # Average across types that have count > 0 in each bin
        out = []
        for b in range(3):
            valid = c_np[b] > 0
            vals = np.where(valid, s_np[b] / np.maximum(1, c_np[b]), np.nan)
            out.append(np.nanmean(vals, axis=0).tolist())
        return out

    time_inv = {
        "abs_pos_edges": abs_pos_edges,
        "rel_pos_edges": rel_pos_edges,
        "len_edges": len_edges,
        "abs_pos_bins": bin_profiles(pos_trace_sum, pos_cnt),
        "rel_pos_bins": bin_profiles(rel_trace_sum, rel_cnt),
        "len_bins": bin_profiles(len_trace_sum, len_cnt),
    }

    return {
        "status": "PASS" if (above_zero and not_flat) else "FAIL",
        "lags": lags,
        "above_zero_all_lags": above_zero,
        "not_flat_in_distance": not_flat,
        "left_ratio_1_over_6": float(tr_all[idx_m1] / max(1e-12, tr_all[idx_m6])),
        "right_ratio_1_over_6": float(tr_all[idx_p1] / max(1e-12, tr_all[idx_p6])),
        "echo_flagged_lags_gt_5pct": echo_flags,
        "profiles": profiles,
        "total_forward_passes": total_forward_passes,
        "total_deltas_written": int(sum(type_written)),
        "elapsed_seconds": float(time.monotonic() - t_start),
        "type_written": type_written,
        "time_invariance_raw": time_inv,
        "per_type_trace": (ts.sum(axis=2) / np.maximum(1, sc.sum(axis=2))).tolist(),
        "per_type_fold_trace": ts,
        "per_type_fold_cnt": sc,
    }


@torch.no_grad()
def run_off_manifold_control(encoder, tokenizer, corpus, orig_pack, allowed, unigram_counts, z_mode, precision_mode, cfg):
    """Repeat G2 on ~2k occurrences with replacements sampled from corpus unigram distribution."""
    device = cfg.runtime.device
    sents = corpus["sentences"]
    occs = corpus["occurrences"]
    types = corpus["types"]
    lags = list(cfg.distance_spectrum.lags)
    lag_to_idx = {d: idx for idx, d in enumerate(lags)}
    L_lags = len(lags)
    T = len(types)
    F = int(cfg.distance_spectrum.num_folds)
    K = int(cfg.distance_spectrum.samples_per_edit)
    mask_id = tokenizer.mask_token_id
    target_n = int(cfg.distance_spectrum.off_manifold_occurrences)

    # Stratified sample of ~2,000 occurrences across types
    rng_py = random.Random(int(cfg.seed) + 202)
    by_type = defaultdict(list)
    for o in occs:
        by_type[o["type_id"]].append(o)
    per_type = max(1, math.ceil(target_n / max(1, T)))
    chosen_occs = []
    for t_id in range(T):
        pool = list(by_type[t_id])
        rng_py.shuffle(pool)
        chosen_occs.extend(pool[:per_type])
    chosen_occs = chosen_occs[:target_n]

    # Build unigram sampling distribution over allowed tokens
    allowed_cpu = allowed.cpu()
    uni_ids, uni_weights = [], []
    for tid, cnt in unigram_counts.items():
        if tid < len(allowed_cpu) and bool(allowed_cpu[tid]) and cnt > 0:
            uni_ids.append(tid)
            uni_weights.append(float(cnt))
    uni_ids_t = torch.tensor(uni_ids, dtype=torch.long)
    uni_probs_t = torch.tensor(uni_weights, dtype=torch.float64)
    uni_probs_t /= uni_probs_t.sum()
    rng_t = torch.Generator().manual_seed(int(cfg.seed) + 203)

    # Map chosen occurrences by sentence to share edited forward passes in off_focal mode
    chosen_by_sent = defaultdict(list)
    for o in chosen_occs:
        chosen_by_sent[o["sent_idx"]].append(o)

    support_ids = orig_pack["support_ids"].to(device)
    orig_sqrt_z = orig_pack["orig_sqrt_z"].to(device)
    trace_sum = torch.zeros(T, L_lags, F, dtype=torch.float64, device=device)
    sample_cnt = torch.zeros(T, L_lags, F, dtype=torch.long, device=device)

    tasks = []
    for s_idx, s_occs in sorted(chosen_by_sent.items()):
        s = sents[s_idx]
        spos = s["single_pos"]
        j_map = defaultdict(list)
        for o in s_occs:
            for d in lags:
                j = o["word_idx"] + d
                if spos[j] >= 0:
                    j_map[j].append((o["occ_id"], o["type_id"], o["wp_idx"], o["token_id"], lag_to_idx[d], o["fold"]))
        for j, affected in j_map.items():
            jp = spos[j]
            orig_tok = s["ids"][jp]
            # Sample K unigram replacements != orig_tok
            drawn = []
            while len(drawn) < K:
                cand = int(uni_ids_t[int(torch.multinomial(uni_probs_t, 1, generator=rng_t).item())].item())
                if cand != orig_tok:
                    drawn.append(cand)
            affected.sort(key=lambda x: x[2])
            for alt in drawn:
                if z_mode == "off_focal":
                    tasks.append({"ids": s["ids"], "edit_wp": jp, "alt_tok": alt, "affected": affected})
                else:
                    for item in affected:
                        tasks.append({"ids": s["ids"], "edit_wp": jp, "alt_tok": alt, "affected": [item]})

    sampler = BucketBatches([len(r["ids"]) for r in tasks], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
    loader = DataLoader(tasks, batch_sampler=sampler, collate_fn=_collate_id_rows, num_workers=0)
    for batch in loader:
        rows = batch["rows"]
        ids = batch["ids"].to(device)
        attn = batch["attention"].to(device)
        B = len(rows)
        arange_b = torch.arange(B, device=device)
        edit_wps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
        alt_toks = torch.tensor([r["alt_tok"] for r in rows], dtype=torch.long, device=device)
        ids[arange_b, edit_wps] = alt_toks

        if z_mode == "off_focal":
            pos_mask = torch.zeros_like(ids, dtype=torch.bool)
            b_oids, b_tids, b_ftoks, b_lags, b_folds = [], [], [], [], []
            for b, r in enumerate(rows):
                for oid, tid, wp, ftok, lidx, fold in r["affected"]:
                    pos_mask[b, wp] = True
                    b_oids.append(oid)
                    b_tids.append(tid)
                    b_ftoks.append(ftok)
                    b_lags.append(lidx)
                    b_folds.append(fold)
            with precision_context(precision_mode, device):
                logits = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()
            oids_t = torch.tensor(b_oids, dtype=torch.long, device=device)
            tids_t = torch.tensor(b_tids, dtype=torch.long, device=device)
            ftoks_t = torch.tensor(b_ftoks, dtype=torch.long, device=device)
            lags_t = torch.tensor(b_lags, dtype=torch.long, device=device)
            folds_t = torch.tensor(b_folds, dtype=torch.long, device=device)
            z_ed = off_focal_softmax(logits, ftoks_t)
        else:
            focal_wps = torch.tensor([r["affected"][0][2] for r in rows], dtype=torch.long, device=device)
            ids[arange_b, focal_wps] = mask_id
            with precision_context(precision_mode, device):
                logits = encoder(ids, attn, focal_wps, mlm=True)["logits"].float()
            oids_t = torch.tensor([r["affected"][0][0] for r in rows], dtype=torch.long, device=device)
            tids_t = torch.tensor([r["affected"][0][1] for r in rows], dtype=torch.long, device=device)
            lags_t = torch.tensor([r["affected"][0][4] for r in rows], dtype=torch.long, device=device)
            folds_t = torch.tensor([r["affected"][0][5] for r in rows], dtype=torch.long, device=device)
            z_ed = logits.softmax(-1)

        delta = coarse_sqrt_z(z_ed, support_ids[tids_t]) - orig_sqrt_z[oids_t]
        sq_norm = (delta * delta).sum(-1).double()
        flat_tlf = (tids_t * L_lags + lags_t) * F + folds_t
        trace_sum.view(-1).index_add_(0, flat_tlf, sq_norm)
        sample_cnt.view(-1).index_add_(0, flat_tlf, torch.ones_like(flat_tlf))

    ts = trace_sum.cpu().numpy()
    sc = sample_cnt.cpu().numpy()
    valid_t = sc.sum(axis=(1, 2)) > 0
    ts_v, sc_v = ts[valid_t], sc[valid_t]
    full_mean = (ts_v.sum(axis=2) / np.maximum(1, sc_v.sum(axis=2))).mean(axis=0)
    loo_means = []
    for f in range(F):
        num = ts_v.sum(axis=2) - ts_v[:, :, f]
        den = sc_v.sum(axis=2) - sc_v[:, :, f]
        loo_means.append((num / np.maximum(1, den)).mean(axis=0))
    mean, se, lo, hi = jackknife_stats(full_mean, loo_means)
    return {
        "num_occurrences": len(chosen_occs),
        "num_forward_passes": len(tasks),
        "trace_mean": mean.tolist(),
        "trace_se": se.tolist(),
        "trace_ci95_lo": lo.tolist(),
        "trace_ci95_hi": hi.tolist(),
    }


# ---------------------------------------------------------------------------
# G3: Information vs responsibility (unbiased ANOVA on unedited occurrences)
# ---------------------------------------------------------------------------

def _unbiased_anova_trace(X, group_ids):
    """Exact unbiased ANOVA trace estimator: SSB/N - ((G - 1)/N) * (SSW/(N - G))."""
    N = X.shape[0]
    if N <= 2:
        return np.nan
    _, inv, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    G = len(counts)
    if N <= G:
        return np.nan
    total_mean = X.mean(axis=0)
    sst = float(np.sum((X - total_mean) ** 2))
    # Group sums via bincount / add.at
    g_sums = np.zeros((G, X.shape[1]), dtype=np.float64)
    np.add.at(g_sums, inv, X)
    g_means = g_sums / counts[:, None]
    ssb = float(np.sum(counts[:, None] * (g_means - total_mean) ** 2))
    ssw = max(0.0, sst - ssb)
    return (ssb / N) - ((G - 1.0) / N) * (ssw / (N - G))


def run_g3(corpus, orig_pack, g2_res, cfg):
    """Compare unbiased ANOVA observational trace obs(d) vs interventional trace E(d) per stratum."""
    sents = corpus["sentences"]
    occs = corpus["occurrences"]
    types = corpus["types"]
    lags = list(cfg.distance_spectrum.lags)
    lag_to_idx = {d: idx for idx, d in enumerate(lags)}
    L_lags = len(lags)
    T = len(types)
    F = int(cfg.distance_spectrum.num_folds)
    orig_z = orig_pack["orig_sqrt_z"].numpy().astype(np.float64)

    by_type = defaultdict(list)
    for o in occs:
        by_type[o["type_id"]].append(o)

    obs_full = np.full((T, L_lags), np.nan, dtype=np.float64)
    obs_loo = np.full((F, T, L_lags), np.nan, dtype=np.float64)

    for t_id in range(T):
        t_occs = by_type[t_id]
        oids = [o["occ_id"] for o in t_occs]
        folds = np.asarray([o["fold"] for o in t_occs], dtype=np.int32)
        X = orig_z[oids]  # [N_t, 513]
        for l_idx, d in enumerate(lags):
            words_d = np.asarray([sents[o["sent_idx"]]["words"][o["word_idx"] + d] for o in t_occs], dtype=object)
            obs_full[t_id, l_idx] = _unbiased_anova_trace(X, words_d)
            for f in range(F):
                keep = folds != f
                obs_loo[f, t_id, l_idx] = _unbiased_anova_trace(X[keep], words_d[keep])

    # Interventional delete-1 per type for exact matched normalization comparison
    ts_int = g2_res["per_type_fold_trace"]
    sc_int = g2_res["per_type_fold_cnt"]
    int_full = ts_int.sum(axis=2) / np.maximum(1, sc_int.sum(axis=2))
    int_loo = np.stack([
        (ts_int.sum(axis=2) - ts_int[:, :, f]) / np.maximum(1, sc_int.sum(axis=2) - sc_int[:, :, f])
        for f in range(F)
    ], axis=0)

    idx_m1, idx_p1 = lag_to_idx[-1], lag_to_idx[1]

    def normalize_sides(arr):
        out = np.empty_like(arr, dtype=np.float64)
        for i, d in enumerate(lags):
            ref = arr[..., idx_m1] if d < 0 else arr[..., idx_p1]
            out[..., i] = arr[..., i] / np.where(np.abs(ref) > 1e-12, ref, np.nan)
        return out

    strata_map = {"all": list(range(T))}
    for st in ("function", "content", "proper"):
        strata_map[st] = [t["type_id"] for t in types if t["stratum"] == st]

    results_by_stratum = {}
    for name, idxs in strata_map.items():
        obs_m = np.nanmean(obs_full[idxs], axis=0)
        obs_m_loo = np.nanmean(obs_loo[:, idxs, :], axis=1)
        o_mean, o_se, o_lo, o_hi = jackknife_stats(obs_m, obs_m_loo)

        obs_norm_m = normalize_sides(obs_m)
        obs_norm_loo = normalize_sides(obs_m_loo)
        on_mean, on_se, on_lo, on_hi = jackknife_stats(obs_norm_m, obs_norm_loo)

        int_m = int_full[idxs].mean(axis=0)
        int_m_loo = int_loo[:, idxs, :].mean(axis=1)
        int_norm_m = normalize_sides(int_m)
        int_norm_loo = normalize_sides(int_m_loo)
        in_mean, in_se, in_lo, in_hi = jackknife_stats(int_norm_m, int_norm_loo)

        # Flatness metric: mean normalized level at far lags (|d| >= 4)
        far_idxs = [i for i, d in enumerate(lags) if abs(d) >= 4]
        obs_far = float(np.nanmean(on_mean[far_idxs]))
        int_far = float(np.nanmean(in_mean[far_idxs]))
        results_by_stratum[name] = {
            "obs_trace_mean": o_mean.tolist(),
            "obs_trace_ci95_lo": o_lo.tolist(),
            "obs_trace_ci95_hi": o_hi.tolist(),
            "obs_norm_mean": on_mean.tolist(),
            "obs_norm_ci95_lo": on_lo.tolist(),
            "obs_norm_ci95_hi": on_hi.tolist(),
            "interv_norm_mean": in_mean.tolist(),
            "interv_norm_ci95_lo": in_lo.tolist(),
            "interv_norm_ci95_hi": in_hi.tolist(),
            "obs_far_lag_mean_norm": obs_far,
            "interv_far_lag_mean_norm": int_far,
            "obs_flatter_than_interv": bool(obs_far > int_far),
        }

    flatter_all = results_by_stratum["all"]["obs_flatter_than_interv"]
    return {
        "status": "PASS" if flatter_all else "DECISION",
        "prediction_confirmed_obs_flatter": flatter_all,
        "lags": lags,
        "by_stratum": results_by_stratum,
    }


# ---------------------------------------------------------------------------
# G4: Superposition & Time Invariance (Fourier justification gate)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_g4(encoder, tokenizer, corpus, orig_pack, prop_pack, g2_res, z_mode, precision_mode, cfg):
    """Test double-edit superposition (sqrt-prob & centered-logit) and position/length invariance."""
    device = cfg.runtime.device
    sents = corpus["sentences"]
    occs = corpus["occurrences"]
    types = corpus["types"]
    pairs = [tuple(p) for p in cfg.distance_spectrum.superposition_pairs]
    target_n = int(cfg.distance_spectrum.superposition_occurrences)
    F = int(cfg.distance_spectrum.num_folds)
    mask_id = tokenizer.mask_token_id
    edit_keys = prop_pack["edit_keys"]
    proposals = prop_pack["proposals"]
    valid_edit = prop_pack["valid_edit"]
    support_ids = orig_pack["support_ids"].to(device)

    needed_lags = sorted({d for p in pairs for d in p})
    rng = random.Random(int(cfg.seed) + 404)

    # Prefer occurrences where all 4 pairs have valid BERT proposals
    eligible_all = defaultdict(list)
    for o in occs:
        s_idx, i = o["sent_idx"], o["word_idx"]
        ok = True
        for d in needed_lags:
            eid = edit_keys.get((s_idx, i + d))
            if eid is None or not bool(valid_edit[eid]):
                ok = False
                break
        if ok:
            eligible_all[o["type_id"]].append(o)

    per_type = max(1, math.ceil(target_n / max(1, len(types))))
    chosen_occs = []
    for t_id in range(len(types)):
        pool = list(eligible_all[t_id])
        rng.shuffle(pool)
        chosen_occs.extend(pool[:per_type])
    if len(chosen_occs) < target_n:
        # Top up from remaining eligible occurrences across any type
        used_ids = {o["occ_id"] for o in chosen_occs}
        rest = [o for pool in eligible_all.values() for o in pool if o["occ_id"] not in used_ids]
        rng.shuffle(rest)
        chosen_occs.extend(rest[:target_n - len(chosen_occs)])
    else:
        rng.shuffle(chosen_occs)
        chosen_occs = chosen_occs[:target_n]

    # Helper to compute both 513-d sqrt(Z) and 512-d centered logits on S_a
    def extract_both(ids_t, attn_t, focal_wps, tids_t, ftoks_t):
        if z_mode == "masked":
            ids_run = ids_t.clone()
            ids_run[torch.arange(len(ids_t), device=device), focal_wps] = mask_id
        else:
            ids_run = ids_t
        with precision_context(precision_mode, device):
            logits = encoder(ids_run, attn_t, focal_wps, mlm=True)["logits"].float()
        sup = support_ids[tids_t]  # [B, 512]
        z = logits.softmax(-1) if z_mode == "masked" else off_focal_softmax(logits, ftoks_t)
        sq = coarse_sqrt_z(z, sup)  # [B, 513]
        l_s = logits.gather(-1, sup)  # [B, 512]
        l_centered = l_s - l_s.mean(dim=-1, keepdim=True)
        return sq, l_centered

    # Collect per-pair interaction shares
    pair_results = {}
    all_sqrt_shares, all_logit_shares = [], []
    all_sqrt_num, all_sqrt_den = np.zeros(F), np.zeros(F)
    all_logit_num, all_logit_den = np.zeros(F), np.zeros(F)

    rows_base = [{"ids": sents[o["sent_idx"]]["ids"], "occ": o} for o in chosen_occs]
    sampler = BucketBatches([len(r["ids"]) for r in rows_base], int(cfg.runtime.batch_size), shuffle=False, seed=0)
    loader = DataLoader(rows_base, batch_sampler=sampler, collate_fn=_collate_id_rows, num_workers=0)

    # Accumulate per pair in one pass over the chosen occurrences (computing orig once per batch!)
    per_pair_buf = {
        p: {
            "sqrt_share": [], "logit_share": [], "fold": [],
            "sqrt_num": np.zeros(F), "sqrt_den": np.zeros(F),
            "logit_num": np.zeros(F), "logit_den": np.zeros(F),
        }
        for p in pairs
    }

    for batch in loader:
        rows = batch["rows"]
        ids = batch["ids"].to(device)
        attn = batch["attention"].to(device)
        B = len(rows)
        arange_b = torch.arange(B, device=device)
        focal_wps = torch.tensor([r["occ"]["wp_idx"] for r in rows], dtype=torch.long, device=device)
        tids_t = torch.tensor([r["occ"]["type_id"] for r in rows], dtype=torch.long, device=device)
        ftoks_t = torch.tensor([r["occ"]["token_id"] for r in rows], dtype=torch.long, device=device)
        folds_np = np.asarray([r["occ"]["fold"] for r in rows], dtype=np.int32)

        sq0, l0 = extract_both(ids, attn, focal_wps, tids_t, ftoks_t)

        # Cache single-edit outputs across needed_lags for this batch (avoids duplicate forward passes!)
        single_cache = {}
        for d in needed_lags:
            ids_d = ids.clone()
            edit_wps, alt_toks = [], []
            for r in rows:
                o = r["occ"]
                s = sents[o["sent_idx"]]
                j = o["word_idx"] + d
                eid = edit_keys[(o["sent_idx"], j)]
                edit_wps.append(s["single_pos"][j])
                alt_toks.append(int(proposals[eid, 0].item()))
            ew_t = torch.tensor(edit_wps, dtype=torch.long, device=device)
            at_t = torch.tensor(alt_toks, dtype=torch.long, device=device)
            ids_d[arange_b, ew_t] = at_t
            sq_d, l_d = extract_both(ids_d, attn, focal_wps, tids_t, ftoks_t)
            single_cache[d] = (sq_d - sq0, l_d - l0, ew_t, at_t)

        for p in pairs:
            d1, d2 = p
            dsq1, dl1, ew1, at1 = single_cache[d1]
            dsq2, dl2, ew2, at2 = single_cache[d2]
            ids_12 = ids.clone()
            ids_12[arange_b, ew1] = at1
            ids_12[arange_b, ew2] = at2
            sq12, l12 = extract_both(ids_12, attn, focal_wps, tids_t, ftoks_t)
            dsq12, dl12 = sq12 - sq0, l12 - l0

            num_sq = (dsq12 - dsq1 - dsq2).square().sum(-1).double().cpu().numpy()
            den_sq = (dsq1.square().sum(-1) + dsq2.square().sum(-1)).double().cpu().numpy()
            num_lg = (dl12 - dl1 - dl2).square().sum(-1).double().cpu().numpy()
            den_lg = (dl1.square().sum(-1) + dl2.square().sum(-1)).double().cpu().numpy()

            sh_sq = np.where(den_sq > 1e-18, num_sq / np.maximum(1e-18, den_sq), np.nan)
            sh_lg = np.where(den_lg > 1e-18, num_lg / np.maximum(1e-18, den_lg), np.nan)

            buf = per_pair_buf[p]
            buf["sqrt_share"].append(sh_sq)
            buf["logit_share"].append(sh_lg)
            buf["fold"].append(folds_np)
            for f in range(F):
                m = folds_np == f
                if m.any():
                    buf["sqrt_num"][f] += num_sq[m].sum()
                    buf["sqrt_den"][f] += den_sq[m].sum()
                    buf["logit_num"][f] += num_lg[m].sum()
                    buf["logit_den"][f] += den_lg[m].sum()

    for p in pairs:
        buf = per_pair_buf[p]
        sh_sq = np.concatenate(buf["sqrt_share"])
        sh_lg = np.concatenate(buf["logit_share"])
        folds = np.concatenate(buf["fold"])
        all_sqrt_shares.append(sh_sq)
        all_logit_shares.append(sh_lg)
        all_sqrt_num += buf["sqrt_num"]
        all_sqrt_den += buf["sqrt_den"]
        all_logit_num += buf["logit_num"]
        all_logit_den += buf["logit_den"]

        sq_loo = [float(np.nanmean(sh_sq[folds != f])) for f in range(F)]
        lg_loo = [float(np.nanmean(sh_lg[folds != f])) for f in range(F)]
        sq_m, _, sq_lo, sq_hi = jackknife_stats(float(np.nanmean(sh_sq)), sq_loo)
        lg_m, _, lg_lo, lg_hi = jackknife_stats(float(np.nanmean(sh_lg)), lg_loo)

        sq_rom_full = float(buf["sqrt_num"].sum() / max(1e-18, buf["sqrt_den"].sum()))
        lg_rom_full = float(buf["logit_num"].sum() / max(1e-18, buf["logit_den"].sum()))
        sq_rom_loo = [float((buf["sqrt_num"].sum() - buf["sqrt_num"][f]) / max(1e-18, buf["sqrt_den"].sum() - buf["sqrt_den"][f])) for f in range(F)]
        lg_rom_loo = [float((buf["logit_num"].sum() - buf["logit_num"][f]) / max(1e-18, buf["logit_den"].sum() - buf["logit_den"][f])) for f in range(F)]
        _, _, sq_rlo, sq_rhi = jackknife_stats(sq_rom_full, sq_rom_loo)
        _, _, lg_rlo, lg_rhi = jackknife_stats(lg_rom_full, lg_rom_loo)

        pair_results[f"({p[0]:+d},{p[1]:+d})"] = {
            "n": int(len(sh_sq)),
            "sqrt_mean": float(sq_m), "sqrt_ci95": [float(sq_lo), float(sq_hi)],
            "sqrt_median": float(np.nanmedian(sh_sq)),
            "sqrt_ratio_of_means": sq_rom_full, "sqrt_rom_ci95": [float(sq_rlo), float(sq_rhi)],
            "logit_mean": float(lg_m), "logit_ci95": [float(lg_lo), float(lg_hi)],
            "logit_median": float(np.nanmedian(sh_lg)),
            "logit_ratio_of_means": lg_rom_full, "logit_rom_ci95": [float(lg_rlo), float(lg_rhi)],
        }

    overall_sqrt_mean = float(np.nanmean(np.concatenate(all_sqrt_shares)))
    overall_logit_mean = float(np.nanmean(np.concatenate(all_logit_shares)))
    overall_sqrt_rom = float(all_sqrt_num.sum() / max(1e-18, all_sqrt_den.sum()))
    overall_logit_rom = float(all_logit_num.sum() / max(1e-18, all_logit_den.sum()))

    # Time invariance summary from G2 bin arrays
    ti = g2_res["time_invariance_raw"]
    def spread_stats(bins_3x12):
        arr = np.asarray(bins_3x12, dtype=np.float64)  # [3, 12]
        lag_mean = arr.mean(axis=0)
        rel_spread = (arr.max(axis=0) - arr.min(axis=0)) / np.maximum(1e-12, lag_mean)
        return {
            "bins": bins_3x12,
            "rel_spread_per_lag": rel_spread.tolist(),
            "mean_rel_spread": float(rel_spread.mean()),
            "max_rel_spread": float(rel_spread.max()),
        }

    abs_pos_inv = spread_stats(ti["abs_pos_bins"])
    rel_pos_inv = spread_stats(ti["rel_pos_bins"])
    len_inv = spread_stats(ti["len_bins"])

    # Conservative decision rule: both coordinate interaction shares < 0.2 AND mean & max spread check
    # Specifically: prompt states "if interaction share is small (< ~0.2) and traces vary < ~20% across position/length bins."
    sqrt_ok = overall_sqrt_mean < 0.20
    logit_ok = overall_logit_mean < 0.20
    pos_ok = abs_pos_inv["mean_rel_spread"] < 0.20 and abs_pos_inv["max_rel_spread"] < 0.25
    len_ok = len_inv["mean_rel_spread"] < 0.20 and len_inv["max_rel_spread"] < 0.25
    justified = bool(sqrt_ok and logit_ok and pos_ok and len_ok)

    return {
        "status": "DECISION",
        "decision": "FOURIER_JUSTIFIED" if justified else "FOURIER_NOT_JUSTIFIED",
        "fourier_justified": justified,
        "num_occurrences_tested": len(chosen_occs),
        "superposition_overall": {
            "sqrt_mean": overall_sqrt_mean,
            "sqrt_ratio_of_means": overall_sqrt_rom,
            "logit_mean": overall_logit_mean,
            "logit_ratio_of_means": overall_logit_rom,
        },
        "superposition_by_pair": pair_results,
        "time_invariance": {
            "abs_pos_edges": ti["abs_pos_edges"],
            "rel_pos_edges": ti["rel_pos_edges"],
            "len_edges": ti["len_edges"],
            "abs_position": abs_pos_inv,
            "rel_position": rel_pos_inv,
            "sentence_length": len_inv,
        },
        "criteria": {
            "sqrt_interaction_lt_0.2": sqrt_ok,
            "logit_interaction_lt_0.2": logit_ok,
            "abs_pos_variation_ok": pos_ok,
            "len_variation_ok": len_ok,
        },
    }


# ---------------------------------------------------------------------------
# G5: Spectral structure, Markov null, Champions, Interpretability, Controls
# ---------------------------------------------------------------------------

def _fit_markov_side(vals):
    """Fit vals[m] ≈ c * rho^m for m = 0..5 (corresponding to |d| = 1..6), c > 0, rho in (0, 1]."""
    y = np.asarray(vals, dtype=np.float64)
    m = np.arange(len(y), dtype=np.float64)
    c0 = max(float(y[0]), 1e-12)
    pos = y > 1e-15
    if pos.sum() >= 2:
        slope = np.polyfit(m[pos], np.log(y[pos]), 1)[0]
        rho0 = float(np.clip(np.exp(slope), 0.05, 0.99))
    else:
        rho0 = 0.5
    res = optimize.least_squares(
        lambda p: p[0] * (p[1] ** m) - y,
        x0=[c0, rho0],
        bounds=([0.0, 1e-4], [np.inf, 1.0]),
        max_nfev=100,
    )
    c_hat, rho_hat = float(res.x[0]), float(res.x[1])
    pred = c_hat * (rho_hat ** m)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(1e-30, ss_tot)
    return c_hat, rho_hat, pred, r2


def _eigh_desc(mat):
    """Symmetric eigendecomposition sorted descending."""
    vals, vecs = torch.linalg.eigh((mat + mat.T) * 0.5)
    return vals.flip(0), vecs.flip(1)


def _analyze_basis_profiles(M_fold, n_fold, E_h1, U, U_h0, lags, top_k, *, fit_markov=True):
    """Analyze top-K directions: jackknife peaks, monotone classification, Markov fits, champions."""
    L_lags = len(lags)
    F = M_fold.shape[1]
    lag_to_idx = {d: i for i, d in enumerate(lags)}
    left_idxs = [lag_to_idx[-k] for k in range(1, 7)]
    right_idxs = [lag_to_idx[k] for k in range(1, 7)]

    U_k = U[:, :top_k]  # [D, K]
    # Fast exact projection of per-fold covariances without materializing E_loo [F, 12, D, D]
    MU = torch.matmul(M_fold, U_k)  # [12, F, D, K]
    m_fold_diag = (MU * U_k[None, None, :, :]).sum(dim=2)  # [12, F, K]
    m_tot_diag = m_fold_diag.sum(dim=1)  # [12, K]
    n_tot = n_fold.sum(dim=1).clamp_min(1)  # [12]
    lam_full = (m_tot_diag / n_tot[:, None]).T.cpu().numpy()  # [K, 12]
    n_loo = (n_tot[:, None] - n_fold).clamp_min(1)  # [12, F]
    lam_loo = ((m_tot_diag[:, None, :] - m_fold_diag) / n_loo[:, :, None]).permute(1, 2, 0).cpu().numpy()  # [F, K, 12]

    # Cross-validated profiles: directions fit on Half 0 evaluated on Half 1
    U0_k = U_h0[:, :top_k]
    lam_cv = (torch.matmul(E_h1, U0_k) * U0_k[None, :, :]).sum(dim=1).T.cpu().numpy()  # [K, 12]

    # Vectorized jackknife SE for paired differences lambda_d - lambda_{d_prev} for |d| >= 2
    dir_records = []
    n_peaked = 0
    n_monotone = 0
    n_peaked_cv = 0
    n_markov_res_peaked = 0
    champion_lags_point = set()
    champion_lags_ci = set()

    for k in range(top_k):
        prof = lam_full[k]       # [12]
        prof_loo = lam_loo[:, k, :]  # [F, 12]
        _, prof_se, prof_lo, prof_hi = jackknife_stats(prof, prof_loo)

        # Peak detection: |d| >= 2 where (lambda_d - lambda_{d_prev}) 95% CI > 0
        sig_peaks = []
        max_prominence = -1e9
        best_peak_lag = None
        for d in lags:
            if abs(d) < 2:
                continue
            i_cur = lag_to_idx[d]
            i_prev = lag_to_idx[d - (1 if d > 0 else -1)]
            diff_full = prof[i_cur] - prof[i_prev]
            diff_loo = prof_loo[:, i_cur] - prof_loo[:, i_prev]
            _, _, d_lo, _ = jackknife_stats(diff_full, diff_loo)
            if d_lo > 0.0:
                prom = float(diff_full / max(1e-12, prof[i_prev]))
                sig_peaks.append({"lag": d, "diff": float(diff_full), "ci95_lo": float(d_lo), "rel_jump": prom})
                if prom > max_prominence:
                    max_prominence = prom
                    best_peak_lag = d

        # Check strict point-estimate monotonicity on both sides
        l_vals = prof[left_idxs]
        r_vals = prof[right_idxs]
        mono_left = bool(np.all(np.diff(l_vals) <= 0.0))
        mono_right = bool(np.all(np.diff(r_vals) <= 0.0))
        is_monotone = mono_left and mono_right
        is_peaked = len(sig_peaks) > 0
        if is_peaked:
            n_peaked += 1
        elif is_monotone:
            n_monotone += 1

        # Cross-validated peak check on U_h0 evaluated on E_h1
        cv_p = lam_cv[k]
        has_cv_peak = any(
            cv_p[lag_to_idx[d]] > cv_p[lag_to_idx[d - (1 if d > 0 else -1)]] * 1.05
            for d in lags if abs(d) >= 2
        )
        if has_cv_peak:
            n_peaked_cv += 1

        # Markov null fit per side (skipped in shuffled-lag null loop for speed)
        if fit_markov:
            c_l, rho_l, pred_l, r2_l = _fit_markov_side(l_vals)
            c_r, rho_r, pred_r, r2_r = _fit_markov_side(r_vals)
            markov_pred = np.zeros(L_lags, dtype=np.float64)
            markov_pred[left_idxs] = pred_l
            markov_pred[right_idxs] = pred_r
            markov_res_peaks = [
                d for d in lags if abs(d) >= 2 and prof_lo[lag_to_idx[d]] > markov_pred[lag_to_idx[d]]
            ]
            if markov_res_peaks:
                n_markov_res_peaked += 1
        else:
            c_l = rho_l = r2_l = c_r = rho_r = r2_r = 0.0
            markov_pred = np.zeros(L_lags, dtype=np.float64)
            markov_res_peaks = []

        # Champion property P: unique global maximum at lag d
        order_d = np.argsort(prof)[::-1]
        best_i, second_i = int(order_d[0]), int(order_d[1])
        if prof[best_i] > prof[second_i]:
            champion_lags_point.add(lags[best_i])
            diff_best_loo = prof_loo[:, best_i] - prof_loo[:, second_i]
            _, _, b_lo, _ = jackknife_stats(prof[best_i] - prof[second_i], diff_best_loo)
            if b_lo > 0.0:
                champion_lags_ci.add(lags[best_i])

        near_energy = float(prof[lag_to_idx[-1]] + prof[lag_to_idx[1]] + prof[lag_to_idx[-2]] + prof[lag_to_idx[2]])
        far_energy = float(sum(prof[lag_to_idx[d]] for d in lags if abs(d) >= 4))
        persistence = far_energy / max(1e-12, near_energy)

        dir_records.append({
            "dir_idx": k,
            "total_energy": float(prof.sum()),
            "profile": prof.tolist(),
            "profile_se": prof_se.tolist(),
            "profile_ci95_lo": prof_lo.tolist(),
            "profile_ci95_hi": prof_hi.tolist(),
            "is_peaked": is_peaked,
            "is_monotone": is_monotone,
            "sig_peaks": sig_peaks,
            "max_peak_prominence": float(max_prominence) if is_peaked else 0.0,
            "best_peak_lag": best_peak_lag,
            "markov_left": {"c": c_l, "rho": rho_l, "r2": r2_l},
            "markov_right": {"c": c_r, "rho": rho_r, "r2": r2_r},
            "markov_pred": markov_pred.tolist(),
            "markov_res_peaks": markov_res_peaks,
            "persistence_far_over_near": float(persistence),
            "champion_lag_point": lags[best_i],
        })

    return {
        "n_peaked": n_peaked,
        "n_monotone": n_monotone,
        "n_other": top_k - n_peaked - n_monotone,
        "n_peaked_cv": n_peaked_cv,
        "n_markov_res_peaked": n_markov_res_peaked,
        "champion_lags_point": sorted(champion_lags_point),
        "champion_lags_ci": sorted(champion_lags_ci),
        "directions": dir_records,
    }


def _fold_stability(U_h0, U_h1, k=5):
    """Direct |cos|, max-matched |cos|, and top-k subspace overlap between fold-half eigenvectors."""
    A = U_h0[:, :k]
    B = U_h1[:, :k]
    dots = (A.T @ B).abs().cpu().numpy()  # [k, k]
    direct = float(np.diag(dots).mean())
    row_ind, col_ind = optimize.linear_sum_assignment(-dots)
    matched = float(dots[row_ind, col_ind].mean())
    sv = torch.linalg.svdvals(A.T @ B).cpu().numpy()
    subspace = float(sv.mean())
    return {"direct_cos": direct, "matched_cos": matched, "subspace_overlap": subspace, "per_dir_direct": np.diag(dots).tolist()}


def _build_fold_covariances(deltas_gpu, lags_gpu, folds_gpu, L_lags, F):
    """Exact float64 M_fold[12, 20, D, D] and n_fold[12, 20] on GPU."""
    D = deltas_gpu.shape[1]
    M_fold = torch.zeros(L_lags, F, D, D, dtype=torch.float64, device=deltas_gpu.device)
    n_fold = torch.zeros(L_lags, F, dtype=torch.long, device=deltas_gpu.device)
    for l_idx in range(L_lags):
        m_l = lags_gpu == l_idx
        if not m_l.any():
            continue
        x_l = deltas_gpu[m_l]
        f_l = folds_gpu[m_l]
        for f in range(F):
            mf = f_l == f
            cnt = int(mf.sum().item())
            if cnt == 0:
                continue
            xf = x_l[mf]
            M_fold[l_idx, f] = xf.T @ xf
            n_fold[l_idx, f] = cnt
    return M_fold, n_fold


def _commutators_and_shared_offdiag(E):
    """Normalized commutators [12, 12] and shared-basis S off-diagonal energy fraction [12]."""
    L_lags = E.shape[0]
    norms = torch.linalg.matrix_norm(E, ord="fro")  # [12]
    comm = torch.zeros(L_lags, L_lags, dtype=torch.float64, device=E.device)
    for i in range(L_lags):
        for j in range(i + 1, L_lags):
            c = torch.linalg.matrix_norm(E[i] @ E[j] - E[j] @ E[i], ord="fro") / (norms[i] * norms[j]).clamp_min(1e-30)
            comm[i, j] = c
            comm[j, i] = c

    traces = torch.diagonal(E, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
    S = (E / traces[:, None, None]).sum(dim=0)
    _, U_S = _eigh_desc(S)
    # Off-diagonal energy fraction: 1 - sum_k (u_k^T E[d] u_k)^2 / ||E[d]||_F^2
    EU = torch.einsum("dij,jk->dik", E, U_S)
    diag_vals = torch.einsum("ik,dik->dk", U_S, EU)
    offdiag = 1.0 - (diag_vals.square().sum(-1) / norms.square().clamp_min(1e-30))
    return comm.cpu().numpy(), offdiag.clamp(0.0, 1.0).cpu().numpy(), S, U_S


@torch.no_grad()
def run_g5(corpus, orig_pack, g2_res, vocab, delta_dir, cfg):
    """Run G5 spectral structure, Markov null, champions, interpretability, fold stability, and shuffled-lag null."""
    device = cfg.runtime.device
    types = corpus["types"]
    T = len(types)
    lags = list(cfg.distance_spectrum.lags)
    L_lags = len(lags)
    F = int(cfg.distance_spectrum.num_folds)
    S1 = int(cfg.distance_spectrum.support_size) + 1
    top_k = int(cfg.distance_spectrum.g5_top_k_directions)
    n_shuf = int(cfg.distance_spectrum.g5_shuffle_replicates)
    delta_dir = Path(delta_dir)
    support_ids_cpu = orig_pack["support_ids"].numpy()

    comm_all = np.zeros((T, L_lags, L_lags), dtype=np.float64)
    offdiag_all = np.zeros((T, L_lags), dtype=np.float64)
    stab_S, stab_T = [], []

    # Per-basis aggregates ("T" = total energy sum_d E(d), "S" = normalized shared basis)
    basis_agg = {
        b: {
            "n_peaked": 0, "n_monotone": 0, "n_other": 0, "n_peaked_cv": 0, "n_markov_res_peaked": 0,
            "champions_point_by_stratum": defaultdict(Counter),
            "champions_ci_by_stratum": defaultdict(Counter),
            "markov_r2_left": [], "markov_r2_right": [], "markov_rho_left": [], "markov_rho_right": [],
        }
        for b in ("T", "S")
    }

    # Shuffled-lag null accumulators across R replicates
    shuf_comm_mean = np.zeros(n_shuf, dtype=np.float64)
    shuf_offdiag_mean = np.zeros(n_shuf, dtype=np.float64)
    shuf_peaked_T = np.zeros(n_shuf, dtype=np.int64)
    shuf_peaked_S = np.zeros(n_shuf, dtype=np.int64)
    shuf_champions_ci_T = [set() for _ in range(n_shuf)]
    shuf_champions_ci_S = [set() for _ in range(n_shuf)]

    # Candidate directions for interpretability (top 5 peaked & top 5 persistent overall, using T basis)
    interp_candidates = []
    rng_shuf = torch.Generator(device=device).manual_seed(int(cfg.seed) + 505)
    t0 = time.monotonic()

    for t_id in range(T):
        n_rows = g2_res["type_written"][t_id]
        if n_rows == 0:
            continue
        stratum = types[t_id]["stratum"]
        word = types[t_id]["word"]

        deltas_np = np.fromfile(delta_dir / f"type_{t_id:03d}.f32", dtype=np.float32).reshape(n_rows, S1)
        meta_np = np.fromfile(delta_dir / f"type_{t_id:03d}.u8", dtype=np.uint8).reshape(n_rows, 2)

        deltas_gpu = torch.from_numpy(deltas_np).to(device=device, dtype=torch.float64)
        lags_gpu = torch.from_numpy(meta_np[:, 0]).to(device=device, dtype=torch.long)
        folds_gpu = torch.from_numpy(meta_np[:, 1]).to(device=device, dtype=torch.long)

        M_fold, n_fold = _build_fold_covariances(deltas_gpu, lags_gpu, folds_gpu, L_lags, F)
        M_tot = M_fold.sum(dim=1)  # [12, D, D]
        n_tot = n_fold.sum(dim=1).clamp_min(1)
        E = M_tot / n_tot[:, None, None]

        # Two halves for fold stability & cross-validated checks
        half = F // 2
        E_h0 = M_fold[:, :half].sum(dim=1) / n_fold[:, :half].sum(dim=1).clamp_min(1)[:, None, None]
        E_h1 = M_fold[:, half:].sum(dim=1) / n_fold[:, half:].sum(dim=1).clamp_min(1)[:, None, None]

        comm_t, offdiag_t, S_mat, U_S = _commutators_and_shared_offdiag(E)
        comm_all[t_id] = comm_t
        offdiag_all[t_id] = offdiag_t

        T_mat = E.sum(dim=0)
        _, U_T = _eigh_desc(T_mat)

        # Fold-half bases
        tr_h0 = torch.diagonal(E_h0, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
        tr_h1 = torch.diagonal(E_h1, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
        _, U_S0 = _eigh_desc((E_h0 / tr_h0[:, None, None]).sum(dim=0))
        _, U_S1 = _eigh_desc((E_h1 / tr_h1[:, None, None]).sum(dim=0))
        _, U_T0 = _eigh_desc(E_h0.sum(dim=0))
        _, U_T1 = _eigh_desc(E_h1.sum(dim=0))

        st_s = _fold_stability(U_S0, U_S1, k=5)
        st_t = _fold_stability(U_T0, U_T1, k=5)
        stab_S.append(st_s)
        stab_T.append(st_t)

        # Analyze both T (total energy) and S (normalized shared basis)
        for bname, U_b, U0_b, st_b in (("T", U_T, U_T0, st_t), ("S", U_S, U_S0, st_s)):
            res_b = _analyze_basis_profiles(M_fold, n_fold, E_h1, U_b, U0_b, lags, top_k, fit_markov=True)
            agg = basis_agg[bname]
            agg["n_peaked"] += res_b["n_peaked"]
            agg["n_monotone"] += res_b["n_monotone"]
            agg["n_other"] += res_b["n_other"]
            agg["n_peaked_cv"] += res_b["n_peaked_cv"]
            agg["n_markov_res_peaked"] += res_b["n_markov_res_peaked"]
            for d in res_b["champion_lags_point"]:
                agg["champions_point_by_stratum"][stratum][d] += 1
                agg["champions_point_by_stratum"]["all"][d] += 1
            for d in res_b["champion_lags_ci"]:
                agg["champions_ci_by_stratum"][stratum][d] += 1
                agg["champions_ci_by_stratum"]["all"][d] += 1
            for rec in res_b["directions"]:
                agg["markov_r2_left"].append(rec["markov_left"]["r2"])
                agg["markov_r2_right"].append(rec["markov_right"]["r2"])
                agg["markov_rho_left"].append(rec["markov_left"]["rho"])
                agg["markov_rho_right"].append(rec["markov_right"]["rho"])

            # Save interpretability candidates from T basis (total energy)
            if bname == "T":
                U_cpu = U_b[:, :top_k].cpu().numpy()  # [513, top_k]
                # Direct fold-half stability for top-20 via matched max |cos| with U_T1[:, :top_k]
                dots20 = (U_T0[:, :top_k].T @ U_T1[:, :top_k]).abs().cpu().numpy()
                dir_stab = dots20.max(axis=1)
                sup_t = support_ids_cpu[t_id]

                def tok_name(slot_i):
                    return "<REST>" if slot_i == S1 - 1 else vocab[int(sup_t[slot_i])]

                for rec in res_b["directions"]:
                    k = rec["dir_idx"]
                    vec = U_cpu[:, k]
                    pos_idx = np.argsort(vec)[::-1][:10]
                    neg_idx = np.argsort(vec)[:10]
                    interp_candidates.append({
                        "type_id": t_id,
                        "word": word,
                        "stratum": stratum,
                        "dir_idx": k,
                        "fold_stability_cos": float(dir_stab[k]),
                        "total_energy": rec["total_energy"],
                        "is_peaked": rec["is_peaked"],
                        "max_peak_prominence": rec["max_peak_prominence"],
                        "best_peak_lag": rec["best_peak_lag"],
                        "persistence": rec["persistence_far_over_near"],
                        "markov_rho_mean": 0.5 * (rec["markov_left"]["rho"] + rec["markov_right"]["rho"]),
                        "profile": rec["profile"],
                        "profile_se": rec["profile_se"],
                        "top_pos": [(tok_name(int(i)), float(vec[i])) for i in pos_idx],
                        "top_neg": [(tok_name(int(i)), float(vec[i])) for i in neg_idx],
                    })

        # Shuffled-lag null control (R replicates within type)
        for r in range(n_shuf):
            perm = torch.randperm(n_rows, generator=rng_shuf, device=device)
            lags_shuf = lags_gpu[perm]
            Ms_fold, ns_fold = _build_fold_covariances(deltas_gpu, lags_shuf, folds_gpu, L_lags, F)
            Ms_tot = Ms_fold.sum(dim=1)
            ns_tot = ns_fold.sum(dim=1).clamp_min(1)
            Es = Ms_tot / ns_tot[:, None, None]
            Es_h1 = Ms_fold[:, half:].sum(dim=1) / ns_fold[:, half:].sum(dim=1).clamp_min(1)[:, None, None]

            c_s, od_s, _, Us_S = _commutators_and_shared_offdiag(Es)
            _, Us_T = _eigh_desc(Es.sum(dim=0))
            tri = np.triu_indices(L_lags, k=1)
            shuf_comm_mean[r] += float(c_s[tri].mean()) / T
            shuf_offdiag_mean[r] += float(od_s.mean()) / T

            # Fast jackknife peak count & champions under shuffled lags
            rs_T = _analyze_basis_profiles(Ms_fold, ns_fold, Es_h1, Us_T, Us_T, lags, top_k, fit_markov=False)
            rs_S = _analyze_basis_profiles(Ms_fold, ns_fold, Es_h1, Us_S, Us_S, lags, top_k, fit_markov=False)
            shuf_peaked_T[r] += rs_T["n_peaked"]
            shuf_peaked_S[r] += rs_S["n_peaked"]
            shuf_champions_ci_T[r].update(rs_T["champion_lags_ci"])
            shuf_champions_ci_S[r].update(rs_S["champion_lags_ci"])

        if (t_id + 1) % 20 == 0:
            print(f"[G5] processed {t_id + 1}/{T} types ({time.monotonic() - t0:.1f}s)", flush=True)

    # Summarize commutators & shared-basis off-diagonal energy overall and per stratum
    strata_map = {"all": list(range(T))}
    for st in ("function", "content", "proper"):
        strata_map[st] = [t["type_id"] for t in types if t["stratum"] == st]

    tri = np.triu_indices(L_lags, k=1)
    comm_by_stratum = {}
    offdiag_by_stratum = {}
    for name, idxs in strata_map.items():
        mat = comm_all[idxs].mean(axis=0)
        comm_by_stratum[name] = {
            "matrix": mat.tolist(),
            "mean_off_diag": float(mat[tri].mean()),
            "max_off_diag": float(mat[tri].max()),
        }
        od = offdiag_all[idxs].mean(axis=0)
        offdiag_by_stratum[name] = {
            "per_lag": od.tolist(),
            "mean": float(od.mean()),
        }

    # Select top 5 most peaked & top 5 most persistent fold-stable directions (max 1 per focal type for diversity, or overall)
    stable_cands = [c for c in interp_candidates if c["fold_stability_cos"] >= 0.5]
    if len(stable_cands) < 10:
        stable_cands = sorted(interp_candidates, key=lambda c: c["fold_stability_cos"], reverse=True)[:max(20, len(interp_candidates) // 4)]

    peaked_pool = [c for c in stable_cands if c["is_peaked"]]
    peaked_pool.sort(key=lambda c: c["max_peak_prominence"], reverse=True)
    if len(peaked_pool) < 5:
        # Supplement with highest |d|>=2 / |d|=1 ratio if fewer than 5 had strict CI peak
        extra = sorted(
            [c for c in stable_cands if not c["is_peaked"]],
            key=lambda c: max(c["profile"][i] / max(1e-12, c["profile"][5 if lags[i] < 0 else 6]) for i in range(L_lags) if abs(lags[i]) >= 2),
            reverse=True,
        )
        top5_peaked = (peaked_pool + extra)[:5]
    else:
        top5_peaked = peaked_pool[:5]

    # Persistent: require nontrivial energy (above 25th percentile of candidate energies) to avoid flat noise
    e_thresh = float(np.percentile([c["total_energy"] for c in stable_cands], 25))
    pers_pool = [c for c in stable_cands if c["total_energy"] >= e_thresh]
    pers_pool.sort(key=lambda c: c["persistence"], reverse=True)
    top5_persistent = pers_pool[:5]

    def finalize_basis(agg):
        total_dirs = T * top_k
        return {
            "total_directions": total_dirs,
            "n_peaked": int(agg["n_peaked"]),
            "frac_peaked": float(agg["n_peaked"] / max(1, total_dirs)),
            "n_monotone": int(agg["n_monotone"]),
            "frac_monotone": float(agg["n_monotone"] / max(1, total_dirs)),
            "n_other": int(agg["n_other"]),
            "n_peaked_cv": int(agg["n_peaked_cv"]),
            "n_markov_res_peaked": int(agg["n_markov_res_peaked"]),
            "markov_r2_left_mean": float(np.mean(agg["markov_r2_left"])),
            "markov_r2_right_mean": float(np.mean(agg["markov_r2_right"])),
            "markov_rho_left_mean": float(np.mean(agg["markov_rho_left"])),
            "markov_rho_right_mean": float(np.mean(agg["markov_rho_right"])),
            "champions_point_by_stratum": {
                st: {str(d): int(agg["champions_point_by_stratum"][st].get(d, 0)) for d in lags}
                for st in ("all", "function", "content", "proper")
            },
            "champions_ci_by_stratum": {
                st: {str(d): int(agg["champions_ci_by_stratum"][st].get(d, 0)) for d in lags}
                for st in ("all", "function", "content", "proper")
            },
        }

    def summarize_stab(st_list):
        return {
            "mean_direct_cos_top5": float(np.mean([x["direct_cos"] for x in st_list])),
            "mean_matched_cos_top5": float(np.mean([x["matched_cos"] for x in st_list])),
            "mean_subspace_overlap_top5": float(np.mean([x["subspace_overlap"] for x in st_list])),
            "per_rank_direct_cos": np.mean([x["per_dir_direct"] for x in st_list], axis=0).tolist(),
        }

    return {
        "status": "PASS",
        "lags": lags,
        "top_k_per_type": top_k,
        "commutators": comm_by_stratum,
        "shared_basis_offdiag": offdiag_by_stratum,
        "basis_total_energy": finalize_basis(basis_agg["T"]),
        "basis_shared_S": finalize_basis(basis_agg["S"]),
        "fold_stability": {
            "basis_total_energy": summarize_stab(stab_T),
            "basis_shared_S": summarize_stab(stab_S),
        },
        "shuffled_lag_null": {
            "replicates": n_shuf,
            "commutator_mean": float(shuf_comm_mean.mean()),
            "commutator_sd": float(shuf_comm_mean.std()),
            "offdiag_mean": float(shuf_offdiag_mean.mean()),
            "offdiag_sd": float(shuf_offdiag_mean.std()),
            "peaked_T_mean": float(shuf_peaked_T.mean()),
            "peaked_T_sd": float(shuf_peaked_T.std()),
            "peaked_S_mean": float(shuf_peaked_S.mean()),
            "peaked_S_sd": float(shuf_peaked_S.std()),
            "champion_ci_lags_T_per_rep": [sorted(s) for s in shuf_champions_ci_T],
            "champion_ci_lags_S_per_rep": [sorted(s) for s in shuf_champions_ci_S],
        },
        "top5_peaked": top5_peaked,
        "top5_persistent": top5_persistent,
        "elapsed_seconds": float(time.monotonic() - t0),
    }
