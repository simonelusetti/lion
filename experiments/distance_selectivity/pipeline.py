"""Corpus, shared support S, PCA basis B, V1 (main + online shuffled null), V2 (direct hooks), V3 (masked bridge)."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from library.augmentation import mlm_vocab_mask
from library.data import BucketBatches, TokenBank, pad_rows
from library.io import DATA

FUNCTION_WORDS = {
    "the", "of", "and", "in", "to", "a", "is", "was", "for", "that", "as", "with", "on", "by",
    "at", "from", "an", "be", "are", "were", "it", "he", "she", "they", "we", "you", "i",
    "his", "her", "their", "its", "our", "my", "your", "this", "these", "those", "which", "who",
    "whom", "whose", "where", "when", "while", "if", "or", "but", "not", "no", "nor", "so",
    "than", "then", "into", "over", "after", "before", "under", "between", "through", "during",
    "without", "within", "about", "against", "among", "around", "across", "along", "behind",
    "beyond", "near", "off", "out", "up", "down", "upon", "until", "since", "because", "although",
    "though", "unless", "whether", "have", "has", "had", "do", "does", "did", "will", "would",
    "can", "could", "may", "might", "must", "shall", "should", "been", "being", "am", "there",
    "here", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "only",
    "own", "same", "too", "very", "just", "also", "even", "still", "however", "thus", "therefore",
    "him", "them", "us", "me", "himself", "herself", "themselves", "itself", "what", "why", "how",
    "per", "via", "yet", "once", "now", "well", "many", "much", "several", "another", "every",
}
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(\[])")
PRE_SENT_PUNCT = {".", "!", "?", ";", ":", '"', "'", "``", "''", "(", "["}


def _collate_rows(rows):
    batch = pad_rows(rows, {"ids": 0})
    batch["rows"] = rows
    return batch


def build_whole_word_mask(tokenizer, device):
    base_mask, vocab = mlm_vocab_mask(tokenizer, device="cpu", roundtrip=True)
    clean = [
        bool(m) and (not tok.startswith("[")) and any(ch.isalnum() for ch in tok)
        for m, tok in zip(base_mask.tolist(), vocab)
    ]
    return torch.tensor(clean, dtype=torch.bool, device=device), vocab


def _split_raw(texts, max_sents):
    out = []
    for text in texts:
        text = text.strip()
        if not text or (text.startswith("=") and text.endswith("=")):
            continue
        text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        for chunk in SENT_SPLIT_RE.split(text):
            chunk = chunk.strip()
            if len(chunk) >= 40:
                out.append(chunk)
                if len(out) >= max_sents:
                    return out
    return out


def prepare_corpus_and_types(tokenizer, cfg):
    """Load WikiText-103 (fallback local), filter/dedupe, stratify 120 types, assign 10 sentence folds."""
    from datasets import load_dataset
    scfg = cfg.selectivity
    min_w, max_w, max_wp = int(scfg.min_words), int(scfg.max_words), int(scfg.max_wordpieces)
    max_lag = max(abs(d) for d in scfg.lags)
    rng = random.Random(int(cfg.seed))

    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        raw = _split_raw((r["text"] for r in ds), int(scfg.max_corpus_sentences))
        pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
        raw_word_sents = [[w for w, _ in pretok(s)] for s in raw]
        source = "Salesforce/wikitext wikitext-103-raw-v1 (train)"
    except Exception as exc:
        from library.datasets import fewnerd_parquet
        files = [fewnerd_parquet(sp, local_files_only=True) for sp in ("train", "validation", "test")]
        ds = load_dataset("parquet", data_files=files, split="train")
        raw_word_sents = [list(r["tokens"]) for _, r in zip(range(int(scfg.max_corpus_sentences)), ds)]
        source = f"local_fallback fewnerd ({type(exc).__name__})"

    seen, filtered = set(), []
    for words in raw_word_sents:
        if min_w <= len(words) <= max_w:
            k = tuple(words)
            if k not in seen:
                seen.add(k)
                filtered.append(words)

    unk_id = tokenizer.unk_token_id
    sentences = []
    for start in range(0, len(filtered), 4096):
        batch = filtered[start:start + 4096]
        enc = tokenizer(batch, is_split_into_words=True, add_special_tokens=True, truncation=False)
        for i, words in enumerate(batch):
            ids = enc["input_ids"][i]
            if len(ids) > max_wp:
                continue
            wids_raw = enc.word_ids(batch_index=i)
            W = len(words)
            counts, first_pos = [0] * W, [-1] * W
            word_ids = [-1] * len(ids)
            for p, wid in enumerate(wids_raw):
                if wid is None:
                    continue
                word_ids[p] = wid
                if counts[wid] == 0:
                    first_pos[wid] = p
                counts[wid] += 1
            single_pos = [first_pos[w] if (counts[w] == 1 and ids[first_pos[w]] != unk_id) else -1 for w in range(W)]
            sentences.append({"words": words, "ids": ids, "word_ids": word_ids, "single_pos": single_pos})

    type_occs, type_tok = defaultdict(list), {}
    for s_idx, sent in enumerate(sentences):
        words, ids, spos = sent["words"], sent["ids"], sent["single_pos"]
        W = len(words)
        for i in range(max_lag, W - max_lag):
            p = spos[i]
            if p < 0:
                continue
            w = words[i]
            if not w.isalpha() or (w[0].isupper() and words[i - 1] in PRE_SENT_PUNCT):
                continue
            tid = ids[p]
            if w not in type_tok:
                type_tok[w] = tid if tokenizer.convert_ids_to_tokens(tid) == w else -1
            if type_tok[w] == tid:
                type_occs[w].append((s_idx, i, p, tid))

    buckets = {"function": [], "content": [], "proper": []}
    for w, occs in type_occs.items():
        if type_tok.get(w, -1) < 0:
            continue
        if w.islower():
            if w in FUNCTION_WORDS:
                buckets["function"].append((len(occs), w))
            elif len(w) >= 3:
                buckets["content"].append((len(occs), w))
        elif w[0].isupper() and w[1:].islower() and len(w) >= 3 and w.lower() not in FUNCTION_WORDS:
            buckets["proper"].append((len(occs), w))

    target_k, min_occ, fb_occ, max_occ = (
        int(scfg.types_per_stratum), int(scfg.min_occ_per_type), int(scfg.fallback_min_occ), int(scfg.max_occ_per_type)
    )
    selected, notes = [], []
    for st in ("function", "content", "proper"):
        cands = sorted(buckets[st], reverse=True)
        qual = [(n, w) for n, w in cands if n >= min_occ]
        if len(qual) < target_k:
            qual = [(n, w) for n, w in cands if n >= fb_occ]
            notes.append(f"Stratum {st} relaxed min_occ {min_occ}->{fb_occ}")
        for n, w in qual[:target_k]:
            selected.append({"type_id": len(selected), "word": w, "token_id": int(type_tok[w]), "stratum": st, "corpus_count": int(n)})

    word_to_tid = {t["word"]: t["type_id"] for t in selected}
    shuffled = {}
    for t in selected:
        occs = list(type_occs[t["word"]])
        rng.shuffle(occs)
        shuffled[t["type_id"]] = occs

    sel_sents, covered = set(), Counter()
    for t_id in sorted(range(len(selected)), key=lambda t: selected[t]["corpus_count"]):
        for s_idx, _, _, _ in shuffled[t_id]:
            if covered[t_id] >= max_occ:
                break
            if s_idx in sel_sents:
                covered[t_id] += 1
        for s_idx, _, _, _ in shuffled[t_id]:
            if covered[t_id] >= max_occ:
                break
            if s_idx not in sel_sents:
                sel_sents.add(s_idx)
                covered[t_id] += 1

    sent_list = sorted(sel_sents)
    rng.shuffle(sent_list)
    num_folds = int(scfg.num_folds)
    compact = []
    for new_i, old_i in enumerate(sent_list):
        s = dict(sentences[old_i])
        s["fold"] = new_i % num_folds
        compact.append(s)

    raw_tracked = defaultdict(list)
    for s_idx, s in enumerate(compact):
        words, spos = s["words"], s["single_pos"]
        W = len(words)
        for i in range(max_lag, W - max_lag):
            p = spos[i]
            if p < 0:
                continue
            w = words[i]
            t_id = word_to_tid.get(w)
            if t_id is None or (w[0].isupper() and words[i - 1] in PRE_SENT_PUNCT):
                continue
            if s["ids"][p] == selected[t_id]["token_id"]:
                raw_tracked[t_id].append((s_idx, i, p, s["fold"]))

    occurrences, sent_focals = [], defaultdict(list)
    for t in selected:
        occs = raw_tracked[t["type_id"]]
        rng.shuffle(occs)
        occs = occs[:max_occ]
        t["used_count"] = len(occs)
        for s_idx, i, p, fold in occs:
            oid = len(occurrences)
            occurrences.append({"occ_id": oid, "sent_idx": s_idx, "word_idx": i, "wp_idx": p, "type_id": t["type_id"], "token_id": t["token_id"], "fold": fold})
            sent_focals[s_idx].append(oid)

    active = [i for i in range(len(compact)) if sent_focals[i]]
    if len(active) < len(compact):
        remap = {old: new for new, old in enumerate(active)}
        compact = [compact[i] for i in active]
        new_sf = defaultdict(list)
        for o in occurrences:
            o["sent_idx"] = remap[o["sent_idx"]]
            new_sf[o["sent_idx"]].append(o["occ_id"])
        sent_focals = new_sf

    meta = {
        "corpus_source": source,
        "filtered_deduped_sentences": len(sentences),
        "selected_sentences": len(compact),
        "num_types": len(selected),
        "types_by_stratum": dict(Counter(t["stratum"] for t in selected)),
        "total_occurrences": len(occurrences),
        "min_used_occ": min(t["used_count"] for t in selected),
        "max_used_occ": max(t["used_count"] for t in selected),
        "shrinkage_notes": notes,
    }
    return {"sentences": compact, "types": selected, "occurrences": occurrences, "sent_focals": dict(sent_focals), "meta": meta}


@torch.no_grad()
def build_shared_support_and_originals(encoder, tokenizer, corpus, cfg):
    """Build shared support S (top-50 off-focal >=20 occs, cap 6000) and cache orig_logits_S."""
    device = cfg.runtime.device
    V = len(tokenizer)
    sents, occs = corpus["sentences"], corpus["occurrences"]
    sent_rows = [
        {"ids": sents[s_idx]["ids"], "focals": sorted((occs[oid] for oid in oids), key=lambda x: x["wp_idx"])}
        for s_idx, oids in sorted(corpus["sent_focals"].items())
    ]
    sampler = BucketBatches([len(r["ids"]) for r in sent_rows], int(cfg.runtime.batch_size), shuffle=False, seed=0)
    loader = DataLoader(sent_rows, batch_sampler=sampler, collate_fn=_collate_rows, num_workers=0)

    # Pass 1: count distinct occurrences where each token is in top-50 off-focal predictions
    occ_freq = torch.zeros(V, dtype=torch.long, device=device)
    for batch in loader:
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        pos_mask = torch.zeros_like(ids, dtype=torch.bool)
        ftoks = []
        for b, r in enumerate(rows):
            for o in r["focals"]:
                pos_mask[b, o["wp_idx"]] = True
                ftoks.append(o["token_id"])
        logits = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()
        ftoks_t = torch.tensor(ftoks, dtype=torch.long, device=device)
        off_logits = logits.scatter(-1, ftoks_t[:, None], -torch.inf)
        top50 = off_logits.topk(50, dim=-1).indices
        occ_freq.index_add_(0, top50.reshape(-1), torch.ones(top50.numel(), dtype=torch.long, device=device))

    min_occ = int(cfg.selectivity.support_min_occ)
    cap = int(cfg.selectivity.support_max_size)
    qual = (occ_freq >= min_occ).nonzero().flatten()
    order = occ_freq[qual].argsort(descending=True)
    support_ids = qual[order[:cap]]  # [M] on device
    M = int(len(support_ids))

    vocab_to_s = torch.full((V,), -1, dtype=torch.long, device=device)
    vocab_to_s[support_ids] = torch.arange(M, dtype=torch.long, device=device)

    # Pass 2: cache original logits on S [N_occ, M] (CPU float32) & compute mean off-focal mass covered by S
    orig_logits_s = torch.empty(len(occs), M, dtype=torch.float32, device="cpu")
    mass_sum = 0.0
    n_tot = 0
    for batch in loader:
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        pos_mask = torch.zeros_like(ids, dtype=torch.bool)
        oids, ftoks = [], []
        for b, r in enumerate(rows):
            for o in r["focals"]:
                pos_mask[b, o["wp_idx"]] = True
                oids.append(o["occ_id"])
                ftoks.append(o["token_id"])
        logits = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()
        orig_logits_s[oids] = logits[:, support_ids].cpu()
        ftoks_t = torch.tensor(ftoks, dtype=torch.long, device=device)
        off_probs = logits.scatter(-1, ftoks_t[:, None], -torch.inf).softmax(-1)
        mass_sum += float(off_probs[:, support_ids].sum().item())
        n_tot += len(oids)

    return {
        "support_ids": support_ids.cpu(),
        "vocab_to_s": vocab_to_s,
        "orig_logits_s": orig_logits_s,
        "support_size": M,
        "mean_off_focal_mass": float(mass_sum / max(1, n_tot)),
    }


@torch.no_grad()
def sample_proposals(encoder, tokenizer, corpus, allowed, cfg):
    """Mask each unique single-wordpiece neighbor position once; sample K whole-word replacements from top-50."""
    device = cfg.runtime.device
    sents, occs = corpus["sentences"], corpus["occurrences"]
    lags = list(cfg.selectivity.lags)
    K = int(cfg.selectivity.samples_per_edit)
    top_k = int(cfg.selectivity.proposal_top_k)
    mask_id = tokenizer.mask_token_id

    edit_keys, edit_rows = {}, []
    skipped_multi, total_links = 0, 0
    for s_idx, oids in sorted(corpus["sent_focals"].items()):
        s = sents[s_idx]
        spos = s["single_pos"]
        seen_j = set()
        for oid in oids:
            i = occs[oid]["word_idx"]
            for d in lags:
                j = i + d
                total_links += 1
                jp = spos[j]
                if jp < 0:
                    skipped_multi += 1
                    continue
                if j not in seen_j:
                    seen_j.add(j)
                    eid = len(edit_rows)
                    edit_keys[(s_idx, j)] = eid
                    edit_rows.append({"edit_id": eid, "ids": s["ids"], "sent_idx": s_idx, "word_idx": j, "wp_idx": jp, "orig_tok_id": s["ids"][jp]})

    proposals = torch.full((len(edit_rows), K), -1, dtype=torch.int32)
    valid_edit = torch.zeros(len(edit_rows), dtype=torch.bool)
    rng = torch.Generator(device=device).manual_seed(int(cfg.seed) + 101)
    sampler = BucketBatches([len(r["ids"]) for r in edit_rows], int(cfg.runtime.proposal_batch_size), shuffle=False, seed=0)
    loader = DataLoader(edit_rows, batch_sampler=sampler, collate_fn=_collate_rows, num_workers=0)

    for batch in loader:
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        wp_pos = torch.tensor([r["wp_idx"] for r in rows], dtype=torch.long, device=device)
        orig_toks = torch.tensor([r["orig_tok_id"] for r in rows], dtype=torch.long, device=device)
        ids[torch.arange(len(rows), device=device), wp_pos] = mask_id
        logits = encoder(ids, attn, wp_pos, mlm=True)["logits"].float()
        top_vals, top_ids = logits.topk(top_k, dim=-1)
        keep = allowed[top_ids] & (top_ids != orig_toks[:, None])
        has_any = keep.any(dim=-1)
        if has_any.any():
            probs = top_vals[has_any].masked_fill(~keep[has_any], -torch.inf).softmax(-1)
            drawn = top_ids[has_any].gather(-1, torch.multinomial(probs, K, replacement=True, generator=rng)).int().cpu()
            for local_i, b_i in enumerate(has_any.nonzero().flatten().cpu().tolist()):
                eid = rows[b_i]["edit_id"]
                proposals[eid] = drawn[local_i]
                valid_edit[eid] = True

    return {
        "edit_keys": edit_keys,
        "edit_rows": edit_rows,
        "proposals": proposals,
        "valid_edit": valid_edit,
        "stats": {
            "unique_edits": len(edit_rows),
            "valid_edits": int(valid_edit.sum().item()),
            "skipped_empty_top50": int((~valid_edit).sum().item()),
            "multi_wp_skip_frac": float(skipped_multi / max(1, total_links)),
        },
    }


def _mask_and_center_delta(logits_ed_s, orig_s, vocab_to_s, ftoks_t, orig_ed_t, alt_ed_t):
    """Delta = logits_ed[S] - logits_orig[S]; (i) zero focal/orig/alt coords in S; (ii) center over S."""
    delta = logits_ed_s - orig_s
    rows = torch.arange(len(delta), device=delta.device)
    for tok_t in (ftoks_t, orig_ed_t, alt_ed_t):
        slot = vocab_to_s[tok_t]
        hit = slot >= 0
        if hit.any():
            delta[rows[hit], slot[hit]] = 0.0
    return delta - delta.mean(dim=-1, keepdim=True)


def _build_v1_tasks(corpus, prop_pack, cfg):
    sents, occs = corpus["sentences"], corpus["occurrences"]
    lags = list(cfg.selectivity.lags)
    lag_to_idx = {d: i for i, d in enumerate(lags)}
    K = int(cfg.selectivity.samples_per_edit)
    edit_rows, proposals, valid_edit = prop_pack["edit_rows"], prop_pack["proposals"], prop_pack["valid_edit"]
    sent_focals = corpus["sent_focals"]

    tasks = []
    for eid, er in enumerate(edit_rows):
        if not bool(valid_edit[eid]):
            continue
        s_idx, j = er["sent_idx"], er["word_idx"]
        affected = []
        for oid in sent_focals[s_idx]:
            o = occs[oid]
            d = j - o["word_idx"]
            if d in lag_to_idx:
                affected.append((oid, o["type_id"], o["wp_idx"], o["token_id"], lag_to_idx[d], o["fold"]))
        if not affected:
            continue
        affected.sort(key=lambda x: x[2])
        s_ids = sents[s_idx]["ids"]
        for k in range(K):
            tasks.append({
                "ids": s_ids, "edit_wp": er["wp_idx"],
                "orig_edit_tok": er["orig_tok_id"], "alt_edit_tok": int(proposals[eid, k].item()),
                "affected": affected,
            })
    return tasks


@torch.no_grad()
def fit_pca_basis(encoder, tasks, support_pack, cfg):
    """Collect ~50k train + 5k val masked centered Deltas across all lags/types and fit PCA basis B (>98% capture)."""
    device = cfg.runtime.device
    support_ids = support_pack["support_ids"].to(device)
    vocab_to_s = support_pack["vocab_to_s"]
    orig_logits_s = support_pack["orig_logits_s"]
    M = support_pack["support_size"]

    n_tr = int(cfg.selectivity.pilot_train_samples)
    n_va = int(cfg.selectivity.pilot_val_samples)
    rng = random.Random(int(cfg.seed) + 303)
    order = list(range(len(tasks)))
    rng.shuffle(order)

    # Take enough shuffled tasks to exceed n_tr + n_va Deltas
    pilot_tasks, total_est = [], 0
    for idx in order:
        pilot_tasks.append(tasks[idx])
        total_est += len(tasks[idx]["affected"])
        if total_est >= n_tr + n_va + 512:
            break

    sampler = BucketBatches([len(r["ids"]) for r in pilot_tasks], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
    loader = DataLoader(pilot_tasks, batch_sampler=sampler, collate_fn=_collate_rows, num_workers=0)

    cov = torch.zeros(M, M, dtype=torch.float64, device=device)
    n_seen_tr = 0
    val_chunks, n_seen_va = [], 0

    for batch in loader:
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        B = len(rows)
        edit_wps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
        alt_toks = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
        ids[torch.arange(B, device=device), edit_wps] = alt_toks

        pos_mask = torch.zeros_like(ids, dtype=torch.bool)
        b_oids, b_ftoks, b_oe, b_ae = [], [], [], []
        for b, r in enumerate(rows):
            for oid, _, wp, ftok, _, _ in r["affected"]:
                pos_mask[b, wp] = True
                b_oids.append(oid); b_ftoks.append(ftok)
                b_oe.append(r["orig_edit_tok"]); b_ae.append(r["alt_edit_tok"])

        logits_s = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()[:, support_ids]
        orig_s = orig_logits_s[b_oids].to(device)
        delta = _mask_and_center_delta(
            logits_s, orig_s, vocab_to_s,
            torch.tensor(b_ftoks, dtype=torch.long, device=device),
            torch.tensor(b_oe, dtype=torch.long, device=device),
            torch.tensor(b_ae, dtype=torch.long, device=device),
        )
        if n_seen_tr < n_tr:
            take = min(len(delta), n_tr - n_seen_tr)
            d_tr = delta[:take].double()
            cov.addmm_(d_tr.T, d_tr)
            n_seen_tr += take
            rem = delta[take:]
        else:
            rem = delta
        if len(rem) and n_seen_va < n_va:
            take_v = min(len(rem), n_va - n_seen_va)
            val_chunks.append(rem[:take_v].cpu())
            n_seen_va += take_v
        if n_seen_tr >= n_tr and n_seen_va >= n_va:
            break

    cov /= max(1, n_seen_tr)
    evals, evecs = torch.linalg.eigh((cov + cov.T) * 0.5)
    evals = evals.flip(0)
    evecs = evecs.flip(1)

    X_val = torch.cat(val_chunks, dim=0).to(device=device, dtype=torch.float64)
    val_tot = float(X_val.square().sum().item())

    dim = int(cfg.selectivity.pca_dim)
    min_cap = float(cfg.selectivity.pca_min_capture)
    capture = 0.0
    for cand_dim in (dim, 1536, 2048, 3072, M):
        cand_dim = min(cand_dim, M)
        B_cand = evecs[:, :cand_dim]
        capture = float((X_val @ B_cand).square().sum().item() / max(1e-30, val_tot))
        dim = cand_dim
        if capture > min_cap or cand_dim == M:
            break

    B_basis = evecs[:, :dim].float().cpu()  # [M, D]
    return {
        "B": B_basis,
        "dim": dim,
        "train_samples": n_seen_tr,
        "val_samples": n_seen_va,
        "val_energy_capture": capture,
        "train_energy_capture": float(evals[:dim].sum().item() / evals.clamp_min(0).sum().item()),
    }


@torch.no_grad()
def run_v1_sweep(encoder, tasks, corpus, support_pack, pca_pack, cfg):
    """Run all V1 edited passes; accumulate equal-weight-per-type E_fold[12,10,D,D] and 3 online shuffled-lag nulls."""
    device = cfg.runtime.device
    T = len(corpus["types"])
    L_lags = len(cfg.selectivity.lags)
    F = int(cfg.selectivity.num_folds)
    R = int(cfg.selectivity.shuffle_replicates)
    D = pca_pack["dim"]

    support_ids = support_pack["support_ids"].to(device)
    vocab_to_s = support_pack["vocab_to_s"]
    orig_logits_s = support_pack["orig_logits_s"]
    B_gpu = pca_pack["B"].to(device)  # [M, D]

    # Exact sample counts per (type, lag, fold) and exact per-type shuffled lag permutations!
    cnt_tlf = np.zeros((T, L_lags, F), dtype=np.int64)
    type_lag_lists = [[] for _ in range(T)]
    for t in tasks:
        for _, tid, _, _, lidx, fold in t["affected"]:
            cnt_tlf[tid, lidx, fold] += 1
            type_lag_lists[tid].append(lidx)

    cnt_tl = cnt_tlf.sum(axis=2)  # [T, 12]
    # Weight per sample in (type, lag) so sum over samples equals (1/T) sum_a E_a(d)
    sample_w_tl = np.where(cnt_tl > 0, 1.0 / (T * np.maximum(1, cnt_tl)), 0.0)
    sample_w_t = torch.from_numpy(sample_w_tl).to(device=device, dtype=torch.float64)

    # Pre-generate R exact within-type lag label permutations (preserves exact lag counts per type!)
    rng_np = np.random.default_rng(int(cfg.seed) + 707)
    shuf_perms = []
    for _ in range(R):
        rep_p = []
        for tid in range(T):
            arr = np.asarray(type_lag_lists[tid], dtype=np.uint8)
            rng_np.shuffle(arr)
            rep_p.append(arr)
        shuf_perms.append(rep_p)
    type_cursors = [0] * T

    # Keep fold covariances on CPU float64 (12*10*1024*1024*8 = 1.0 GB) and accumulate per batch on GPU
    E_fold_cpu = torch.zeros(L_lags, F, D, D, dtype=torch.float64)
    E_shuf_cpu = torch.zeros(R, L_lags, D, D, dtype=torch.float64)
    raw_trace_fold = np.zeros((L_lags, F), dtype=np.float64)

    # Also keep small batch-level GPU buffers flushed periodically to minimize CPU syncs
    E_fold_gpu = torch.zeros(L_lags, F, D, D, dtype=torch.float32, device=device)
    E_shuf_gpu = torch.zeros(R, L_lags, D, D, dtype=torch.float32, device=device)

    sampler = BucketBatches([len(r["ids"]) for r in tasks], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
    loader = DataLoader(tasks, batch_sampler=sampler, collate_fn=_collate_rows, num_workers=0)
    t0 = time.monotonic()
    passes = 0

    for step_idx, batch in enumerate(loader):
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        B_sz = len(rows)
        passes += B_sz
        edit_wps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
        alt_toks = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
        ids[torch.arange(B_sz, device=device), edit_wps] = alt_toks

        pos_mask = torch.zeros_like(ids, dtype=torch.bool)
        b_oids, b_tids, b_ftoks, b_lags, b_folds, b_oe, b_ae = [], [], [], [], [], [], []
        b_shuf = [[] for _ in range(R)]
        for b, r in enumerate(rows):
            oe, ae = r["orig_edit_tok"], r["alt_edit_tok"]
            for oid, tid, wp, ftok, lidx, fold in r["affected"]:
                pos_mask[b, wp] = True
                b_oids.append(oid); b_tids.append(tid); b_ftoks.append(ftok)
                b_lags.append(lidx); b_folds.append(fold); b_oe.append(oe); b_ae.append(ae)
                cur = type_cursors[tid]
                for rep in range(R):
                    b_shuf[rep].append(int(shuf_perms[rep][tid][cur]))
                type_cursors[tid] = cur + 1

        logits_s = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()[:, support_ids]
        orig_s = orig_logits_s[b_oids].to(device)
        tids_t = torch.tensor(b_tids, dtype=torch.long, device=device)
        lags_t = torch.tensor(b_lags, dtype=torch.long, device=device)
        folds_t = torch.tensor(b_folds, dtype=torch.long, device=device)

        delta = _mask_and_center_delta(
            logits_s, orig_s, vocab_to_s,
            torch.tensor(b_ftoks, dtype=torch.long, device=device),
            torch.tensor(b_oe, dtype=torch.long, device=device),
            torch.tensor(b_ae, dtype=torch.long, device=device),
        )
        w = sample_w_t[tids_t, lags_t]  # [N]
        # Raw S-space trace before PCA projection
        sq_raw = (delta.square().sum(-1).double() * w).cpu().numpy()
        for l_i, f_i, val in zip(b_lags, b_folds, sq_raw.tolist()):
            raw_trace_fold[l_i, f_i] += val

        z = delta @ B_gpu  # [N, D]
        wz = z * w.float()[:, None]

        # Accumulate E_fold[l, f]
        lf_key = lags_t * F + folds_t
        for key in lf_key.unique().tolist():
            m = lf_key == key
            E_fold_gpu[key // F, key % F].addmm_(wz[m].T, z[m])

        # Accumulate online shuffled-lag replicates
        for rep in range(R):
            sl_t = torch.tensor(b_shuf[rep], dtype=torch.long, device=device)
            w_s = sample_w_t[tids_t, sl_t].float()
            wz_s = z * w_s[:, None]
            for l_i in sl_t.unique().tolist():
                m = sl_t == l_i
                E_shuf_gpu[rep, l_i].addmm_(wz_s[m].T, z[m])

        # Flush fp32 GPU accumulators to fp64 CPU every 250 batches to prevent fp32 rounding drift
        if (step_idx + 1) % 250 == 0:
            E_fold_cpu += E_fold_gpu.double().cpu()
            E_fold_gpu.zero_()
            E_shuf_cpu += E_shuf_gpu.double().cpu()
            E_shuf_gpu.zero_()

        if (step_idx + 1) % 1000 == 0:
            el = time.monotonic() - t0
            print(f"[V1] batch {step_idx + 1}/{len(loader)} | passes={passes:,}/{len(tasks):,} | {passes / max(1e-6, el):.0f} seq/s | {el:.1f}s", flush=True)

    E_fold_cpu += E_fold_gpu.double().cpu()
    E_shuf_cpu += E_shuf_gpu.double().cpu()

    # Exact weight sum per (lag, fold) for unbiased delete-1 normalization
    fold_weight = (cnt_tlf * sample_w_tl[:, :, None]).sum(axis=0)  # [12, F], sums to 1.0 over F!
    return {
        "E_fold": E_fold_cpu,          # [12, F, D, D] float64
        "fold_weight": fold_weight,    # [12, F] float64
        "E_shuf": E_shuf_cpu,          # [R, 12, D, D] float64
        "raw_trace_fold": raw_trace_fold,
        "passes": passes,
        "elapsed_seconds": float(time.monotonic() - t0),
    }


def _stratified_occ_subsample(corpus, n_target, seed):
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for o in corpus["occurrences"]:
        by_type[o["type_id"]].append(o)
    T = len(corpus["types"])
    per_t = max(1, math.ceil(n_target / max(1, T)))
    chosen = []
    for t_id in range(T):
        pool = list(by_type[t_id])
        rng.shuffle(pool)
        chosen.extend(pool[:per_t])
    rng.shuffle(chosen)
    return chosen[:n_target]


@torch.no_grad()
def run_v2_direct_only(encoder, corpus, support_pack, prop_pack, pca_pack, cfg):
    """V2: freeze all hidden states except focal i and edited j at every BERT layer via forward hooks."""
    device = cfg.runtime.device
    model = encoder.model
    sents = corpus["sentences"]
    v2_lags = list(cfg.selectivity.v2_lags)
    lag_to_idx = {d: i for i, d in enumerate(v2_lags)}
    K2 = int(cfg.selectivity.v2_samples)
    D = pca_pack["dim"]
    T = len(corpus["types"])
    support_ids = support_pack["support_ids"].to(device)
    vocab_to_s = support_pack["vocab_to_s"]
    orig_logits_s = support_pack["orig_logits_s"]
    B_gpu = pca_pack["B"].to(device)
    edit_keys, proposals, valid_edit = prop_pack["edit_keys"], prop_pack["proposals"], prop_pack["valid_edit"]

    sub_occs = _stratified_occ_subsample(corpus, int(cfg.selectivity.v2_occurrences), int(cfg.seed) + 202)
    tasks = []
    cnt_tl = np.zeros((T, len(v2_lags)), dtype=np.int64)
    for o in sub_occs:
        s_idx, i = o["sent_idx"], o["word_idx"]
        s = sents[s_idx]
        for d in v2_lags:
            j = i + d
            eid = edit_keys.get((s_idx, j))
            if eid is None or not bool(valid_edit[eid]):
                continue
            jp = s["single_pos"][j]
            orig_ed = s["ids"][jp]
            for k in range(K2):
                tasks.append({
                    "ids": s["ids"], "occ_id": o["occ_id"], "type_id": o["type_id"],
                    "focal_wp": o["wp_idx"], "focal_tok": o["token_id"],
                    "edit_wp": jp, "orig_edit_tok": orig_ed, "alt_edit_tok": int(proposals[eid, k].item()),
                    "lag_idx": lag_to_idx[d],
                })
                cnt_tl[o["type_id"], lag_to_idx[d]] += 1

    # State shared with forward hooks on each BertLayer
    hook_state = {"active": False, "orig_h": None, "keep_mask": None}

    def make_hook(layer_idx):
        def _hook(_mod, _inp, output):
            if not hook_state["active"]:
                return output
            orig = hook_state["orig_h"][layer_idx]
            km = hook_state["keep_mask"]
            if isinstance(output, tuple):
                h = torch.where(km, output[0], orig)
                return (h, *output[1:])
            return torch.where(km, output, orig)
        return _hook

    handles = [layer.register_forward_hook(make_hook(l)) for l, layer in enumerate(model.bert.encoder.layer)]

    # Hook verification on first 16 tasks: (1) no edit + hooks == orig; (2) edit + keep_all == V1
    try:
        v_batch = _collate_rows(tasks[:16])
        v_rows = v_batch["rows"]
        v_ids, v_attn = v_batch["ids"].to(device), v_batch["attention"].to(device)
        ar = torch.arange(len(v_rows), device=device)
        fwps = torch.tensor([r["focal_wp"] for r in v_rows], dtype=torch.long, device=device)
        ewps = torch.tensor([r["edit_wp"] for r in v_rows], dtype=torch.long, device=device)
        atoks = torch.tensor([r["alt_edit_tok"] for r in v_rows], dtype=torch.long, device=device)

        hook_state["active"] = False
        orig_out = model.bert(v_ids, attention_mask=v_attn, output_hidden_states=True)
        orig_logits_ref = model.cls(orig_out.last_hidden_state[ar, fwps]).float()
        orig_layers = orig_out.hidden_states[1:]  # tuple of 12 [B, L, 768]

        # Test 1: no edit + freezing hook active -> must equal orig exactly
        km_2 = torch.zeros_like(v_ids, dtype=torch.bool)
        km_2[ar, fwps] = True
        km_2[ar, ewps] = True
        hook_state.update(active=True, orig_h=orig_layers, keep_mask=km_2[:, :, None])
        noedit_out = model.bert(v_ids, attention_mask=v_attn)
        noedit_diff = float((model.cls(noedit_out.last_hidden_state[ar, fwps]).float() - orig_logits_ref).abs().max().item())

        # Test 2: edit + no freezing (keep_mask all True) -> must equal unhooked V1 exactly
        v_ed = v_ids.clone()
        v_ed[ar, ewps] = atoks
        hook_state["active"] = False
        v1_ref = model.cls(model.bert(v_ed, attention_mask=v_attn).last_hidden_state[ar, fwps]).float()
        hook_state.update(active=True, orig_h=orig_layers, keep_mask=torch.ones_like(v_ids, dtype=torch.bool)[:, :, None])
        nofreeze_out = model.bert(v_ed, attention_mask=v_attn)
        nofreeze_diff = float((model.cls(nofreeze_out.last_hidden_state[ar, fwps]).float() - v1_ref).abs().max().item())
        hook_state["active"] = False

        # Run full V2 + matched V1 on the exact same 5k tasks
        active_types = int((cnt_tl.sum(axis=1) > 0).sum())
        w_tl = np.where(cnt_tl > 0, 1.0 / (max(1, active_types) * np.maximum(1, cnt_tl)), 0.0)
        w_t = torch.from_numpy(w_tl).to(device=device, dtype=torch.float64)

        E_direct = torch.zeros(len(v2_lags), D, D, dtype=torch.float64)
        E_total = torch.zeros(len(v2_lags), D, D, dtype=torch.float64)
        E_dir_gpu = torch.zeros(len(v2_lags), D, D, dtype=torch.float32, device=device)
        E_tot_gpu = torch.zeros(len(v2_lags), D, D, dtype=torch.float32, device=device)

        sampler = BucketBatches([len(r["ids"]) for r in tasks], int(cfg.runtime.batch_size), shuffle=False, seed=0)
        loader = DataLoader(tasks, batch_sampler=sampler, collate_fn=_collate_rows, num_workers=0)
        t0 = time.monotonic()

        for step_idx, batch in enumerate(loader):
            rows = batch["rows"]
            ids, attn = batch["ids"].to(device), batch["attention"].to(device)
            B_sz = len(rows)
            ar = torch.arange(B_sz, device=device)
            fwps = torch.tensor([r["focal_wp"] for r in rows], dtype=torch.long, device=device)
            ewps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
            ftoks = torch.tensor([r["focal_tok"] for r in rows], dtype=torch.long, device=device)
            oe_t = torch.tensor([r["orig_edit_tok"] for r in rows], dtype=torch.long, device=device)
            ae_t = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
            tids_t = torch.tensor([r["type_id"] for r in rows], dtype=torch.long, device=device)
            lags_t = torch.tensor([r["lag_idx"] for r in rows], dtype=torch.long, device=device)
            orig_s = orig_logits_s[[r["occ_id"] for r in rows]].to(device)

            # 1. Unedited pass -> layer outputs
            hook_state["active"] = False
            orig_layers = model.bert(ids, attention_mask=attn, output_hidden_states=True).hidden_states[1:]

            ids_ed = ids.clone()
            ids_ed[ar, ewps] = ae_t

            # 2. Direct-only edited pass (hooks active, keeping only focal_wp and edit_wp)
            km = torch.zeros_like(ids, dtype=torch.bool)
            km[ar, fwps] = True
            km[ar, ewps] = True
            hook_state.update(active=True, orig_h=orig_layers, keep_mask=km[:, :, None])
            h_dir = model.bert(ids_ed, attention_mask=attn).last_hidden_state[ar, fwps]
            logits_dir_s = model.cls(h_dir).float()[:, support_ids]

            # 3. Matched total (unfrozen V1) edited pass
            hook_state["active"] = False
            h_tot = model.bert(ids_ed, attention_mask=attn).last_hidden_state[ar, fwps]
            logits_tot_s = model.cls(h_tot).float()[:, support_ids]

            d_dir = _mask_and_center_delta(logits_dir_s, orig_s, vocab_to_s, ftoks, oe_t, ae_t) @ B_gpu
            d_tot = _mask_and_center_delta(logits_tot_s, orig_s, vocab_to_s, ftoks, oe_t, ae_t) @ B_gpu
            w = w_t[tids_t, lags_t].float()
            for l_i in lags_t.unique().tolist():
                m = lags_t == l_i
                E_dir_gpu[l_i].addmm_((d_dir[m] * w[m, None]).T, d_dir[m])
                E_tot_gpu[l_i].addmm_((d_tot[m] * w[m, None]).T, d_tot[m])

            if (step_idx + 1) % 200 == 0:
                E_direct += E_dir_gpu.double().cpu(); E_dir_gpu.zero_()
                E_total += E_tot_gpu.double().cpu(); E_tot_gpu.zero_()

        E_direct += E_dir_gpu.double().cpu()
        E_total += E_tot_gpu.double().cpu()
    finally:
        hook_state["active"] = False
        for h in handles:
            h.remove()

    return {
        "lags": v2_lags,
        "E_direct": E_direct,
        "E_total_matched": E_total,
        "hook_check_noedit_max_diff": noedit_diff,
        "hook_check_nofreeze_max_diff": nofreeze_diff,
        "num_occurrences": len(sub_occs),
        "num_samples": len(tasks),
        "elapsed_seconds": float(time.monotonic() - t0),
    }


@torch.no_grad()
def run_v3_unconstrained_far(encoder, tokenizer, corpus, support_pack, prop_pack, pca_pack, allowed, cfg):
    """V3: propose far replacements at j with [i..j] (inclusive) all masked; compare to matched V1."""
    device = cfg.runtime.device
    sents = corpus["sentences"]
    v3_lags = list(cfg.selectivity.v3_lags)
    lag_to_idx = {d: i for i, d in enumerate(v3_lags)}
    K3 = int(cfg.selectivity.v3_samples)
    top_k = int(cfg.selectivity.proposal_top_k)
    mask_id = tokenizer.mask_token_id
    D = pca_pack["dim"]
    T = len(corpus["types"])
    support_ids = support_pack["support_ids"].to(device)
    vocab_to_s = support_pack["vocab_to_s"]
    orig_logits_s = support_pack["orig_logits_s"]
    B_gpu = pca_pack["B"].to(device)
    edit_keys, v1_props, v1_valid = prop_pack["edit_keys"], prop_pack["proposals"], prop_pack["valid_edit"]

    sub_occs = _stratified_occ_subsample(corpus, int(cfg.selectivity.v3_occurrences), int(cfg.seed) + 202)
    prop_rows = []
    for o in sub_occs:
        s_idx, i = o["sent_idx"], o["word_idx"]
        s = sents[s_idx]
        for d in v3_lags:
            j = i + d
            eid = edit_keys.get((s_idx, j))
            if eid is None or not bool(v1_valid[eid]):
                continue
            jp = s["single_pos"][j]
            lo_w, hi_w = (i, j) if i < j else (j, i)
            mask_wps = [p for p, wid in enumerate(s["word_ids"]) if lo_w <= wid <= hi_w]
            prop_rows.append({
                "ids": s["ids"], "occ_id": o["occ_id"], "type_id": o["type_id"],
                "focal_wp": o["wp_idx"], "focal_tok": o["token_id"],
                "edit_wp": jp, "orig_edit_tok": s["ids"][jp],
                "mask_wps": mask_wps, "lag_idx": lag_to_idx[d], "v1_eid": eid,
            })

    # Step 1: masked-bridge proposals
    t0 = time.monotonic()
    rng = torch.Generator(device=device).manual_seed(int(cfg.seed) + 808)
    sampler_p = BucketBatches([len(r["ids"]) for r in prop_rows], int(cfg.runtime.proposal_batch_size), shuffle=False, seed=0)
    loader_p = DataLoader(prop_rows, batch_sampler=sampler_p, collate_fn=_collate_rows, num_workers=0)
    v3_tasks, v1_matched_tasks = [], []
    cnt_tl = np.zeros((T, len(v3_lags)), dtype=np.int64)

    for batch in loader_p:
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        for b, r in enumerate(rows):
            ids[b, r["mask_wps"]] = mask_id
        ewps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
        orig_t = torch.tensor([r["orig_edit_tok"] for r in rows], dtype=torch.long, device=device)
        logits = encoder(ids, attn, ewps, mlm=True)["logits"].float()
        top_vals, top_ids = logits.topk(top_k, dim=-1)
        keep = allowed[top_ids] & (top_ids != orig_t[:, None])
        has_any = keep.any(dim=-1)
        if has_any.any():
            probs = top_vals[has_any].masked_fill(~keep[has_any], -torch.inf).softmax(-1)
            drawn = top_ids[has_any].gather(-1, torch.multinomial(probs, K3, replacement=True, generator=rng)).int().cpu()
            for local_i, b_i in enumerate(has_any.nonzero().flatten().cpu().tolist()):
                r = rows[b_i]
                for k in range(K3):
                    base = {
                        "ids": r["ids"], "occ_id": r["occ_id"], "type_id": r["type_id"],
                        "focal_wp": r["focal_wp"], "focal_tok": r["focal_tok"],
                        "edit_wp": r["edit_wp"], "orig_edit_tok": r["orig_edit_tok"], "lag_idx": r["lag_idx"],
                    }
                    v3_tasks.append({**base, "alt_edit_tok": int(drawn[local_i, k].item())})
                    v1_matched_tasks.append({**base, "alt_edit_tok": int(v1_props[r["v1_eid"], k].item())})
                    cnt_tl[r["type_id"], r["lag_idx"]] += 1

    active_types = int((cnt_tl.sum(axis=1) > 0).sum())
    w_tl = np.where(cnt_tl > 0, 1.0 / (max(1, active_types) * np.maximum(1, cnt_tl)), 0.0)
    w_t = torch.from_numpy(w_tl).to(device=device, dtype=torch.float64)

    def eval_single_tasks(task_list):
        E_cpu = torch.zeros(len(v3_lags), D, D, dtype=torch.float64)
        E_gpu = torch.zeros(len(v3_lags), D, D, dtype=torch.float32, device=device)
        smp = BucketBatches([len(r["ids"]) for r in task_list], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
        ldr = DataLoader(task_list, batch_sampler=smp, collate_fn=_collate_rows, num_workers=0)
        for s_i, batch in enumerate(ldr):
            rows = batch["rows"]
            ids, attn = batch["ids"].to(device), batch["attention"].to(device)
            ar = torch.arange(len(rows), device=device)
            fwps = torch.tensor([r["focal_wp"] for r in rows], dtype=torch.long, device=device)
            ewps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
            ftoks = torch.tensor([r["focal_tok"] for r in rows], dtype=torch.long, device=device)
            oe_t = torch.tensor([r["orig_edit_tok"] for r in rows], dtype=torch.long, device=device)
            ae_t = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
            tids_t = torch.tensor([r["type_id"] for r in rows], dtype=torch.long, device=device)
            lags_t = torch.tensor([r["lag_idx"] for r in rows], dtype=torch.long, device=device)
            ids[ar, ewps] = ae_t
            logits_s = encoder(ids, attn, fwps, mlm=True)["logits"].float()[:, support_ids]
            orig_s = orig_logits_s[[r["occ_id"] for r in rows]].to(device)
            z = _mask_and_center_delta(logits_s, orig_s, vocab_to_s, ftoks, oe_t, ae_t) @ B_gpu
            w = w_t[tids_t, lags_t].float()
            for l_i in lags_t.unique().tolist():
                m = lags_t == l_i
                E_gpu[l_i].addmm_((z[m] * w[m, None]).T, z[m])
            if (s_i + 1) % 200 == 0:
                E_cpu += E_gpu.double().cpu(); E_gpu.zero_()
        E_cpu += E_gpu.double().cpu()
        return E_cpu

    E_v3 = eval_single_tasks(v3_tasks)
    E_v1_sub = eval_single_tasks(v1_matched_tasks)
    return {
        "lags": v3_lags,
        "E_v3": E_v3,
        "E_v1_matched": E_v1_sub,
        "num_occurrences": len(sub_occs),
        "num_samples": len(v3_tasks),
        "elapsed_seconds": float(time.monotonic() - t0),
    }


def load_coarsewsd_items(tokenizer, assets_dir):
    """Load CoarseWSD-20 single-wordpiece target occurrences grouped by word."""
    source = Path(assets_dir) / "data/CoarseWSD-20"
    bank = TokenBank(tokenizer)
    by_word = {}
    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue
        rows = []
        for split in ("train", "test"):
            data_lines = (folder / f"{split}.data.txt").read_text().splitlines()
            gold_lines = (folder / f"{split}.gold.txt").read_text().splitlines()
            for line, lab in zip(data_lines, gold_lines):
                pos_s, text = line.split("\t", 1)
                idx = bank.words(text.split(), int(pos_s), "coarsewsd")
                if idx is None:
                    continue
                row = bank.rows[idx]
                if len(row["pieces"]) != 1:
                    continue
                wp = row["pieces"][0]
                rows.append({"ids": row["ids"], "wp_pos": wp, "token_id": row["ids"][wp], "label": int(lab)})
        if len({r["label"] for r in rows}) >= 2:
            by_word[folder.name] = rows
    return by_word


def load_swords_items(tokenizer, assets_dir):
    """Load SWORDS dev+test single-wordpiece targets & single-wordpiece gold substitutes (score > 0.5)."""
    assets = Path(assets_dir)
    bank = TokenBank(tokenizer)
    items = []
    unk_id = tokenizer.unk_token_id
    for split in ("dev", "test"):
        with gzip.open(assets / f"swords-v1.1_{split}.json.gz", "rt") as stream:
            data = json.load(stream)
        subs_by_t = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            labs = data["substitute_labels"][sid]
            subs_by_t[sub["target_id"]].append((sub["substitute"], labs.count("TRUE") / len(labs)))
        for tid, target in data["targets"].items():
            t_ids = tokenizer(target["target"], add_special_tokens=False)["input_ids"]
            if len(t_ids) != 1 or t_ids[0] == unk_id:
                continue
            text = data["contexts"][target["context_id"]]["context"]
            b_idx = bank.text(text, target["offset"], target["offset"] + len(target["target"]), "swords")
            row = bank.rows[b_idx]
            if len(row["pieces"]) != 1:
                continue
            wp = row["pieces"][0]
            tok = row["ids"][wp]
            golds = sorted({
                s_ids[0] for s_str, sc in subs_by_t[tid]
                if sc > 0.5 and len(s_ids := tokenizer(s_str, add_special_tokens=False)["input_ids"]) == 1
                and s_ids[0] != unk_id and s_ids[0] != tok
            })
            if golds:
                items.append({"ids": row["ids"], "wp_pos": wp, "token_id": tok, "golds": golds})
    return items
