"""Regenerate Run 2's exact V1/V3 covariances plus 16 nested chunks, punct splits, and per-sample metadata in Forge run.path."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from library.augmentation import mlm_vocab_mask
from library.data import BucketBatches, pad_rows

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
CACHE_FILES = (
    "support_and_basis.pt", "E_fold.pt", "E_chunks.pt",
    "E_punct_split.pt", "E_shuf.pt", "E_v3.pt", "sample_meta.pt",
)


def _collate_rows(rows):
    batch = pad_rows(rows, {"ids": 0})
    batch["rows"] = rows
    return batch


def _build_masks(tokenizer, device):
    base_mask, vocab = mlm_vocab_mask(tokenizer, device="cpu", roundtrip=True)
    allowed = [
        bool(m) and (not tok.startswith("[")) and any(ch.isalnum() for ch in tok)
        for m, tok in zip(base_mask.tolist(), vocab)
    ]
    is_punct = [
        (i not in set(tokenizer.all_special_ids)) and (not any(ch.isalnum() for ch in tok))
        for i, tok in enumerate(vocab)
    ]
    return torch.tensor(allowed, dtype=torch.bool, device=device), is_punct, vocab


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


def _prepare_corpus(tokenizer, cfg):
    """Exact Run 2 corpus & 120 stratified focal types (seed=20261208), with 10 folds and 16 sentence chunks."""
    from datasets import load_dataset
    dcfg = cfg.diagnostics
    min_w, max_w, max_wp = int(dcfg.min_words), int(dcfg.max_words), int(dcfg.max_wordpieces)
    max_lag = max(abs(d) for d in dcfg.lags)
    rng = random.Random(int(cfg.seed))

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw = _split_raw((r["text"] for r in ds), int(dcfg.max_corpus_sentences))
    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
    raw_word_sents = [[w for w, _ in pretok(s)] for s in raw]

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
        int(dcfg.types_per_stratum), int(dcfg.min_occ_per_type), int(dcfg.fallback_min_occ), int(dcfg.max_occ_per_type)
    )
    selected = []
    for st in ("function", "content", "proper"):
        cands = sorted(buckets[st], reverse=True)
        qual = [(n, w) for n, w in cands if n >= min_occ] or [(n, w) for n, w in cands if n >= fb_occ]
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
    num_folds, num_chunks = int(dcfg.num_folds), int(dcfg.num_chunks)
    compact = []
    for new_i, old_i in enumerate(sent_list):
        s = dict(sentences[old_i])
        s["fold"] = new_i % num_folds
        s["chunk"] = new_i % num_chunks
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
                raw_tracked[t_id].append((s_idx, i, p, s["fold"], s["chunk"]))

    occurrences, sent_focals = [], defaultdict(list)
    for t in selected:
        occs = raw_tracked[t["type_id"]]
        rng.shuffle(occs)
        occs = occs[:max_occ]
        t["used_count"] = len(occs)
        for s_idx, i, p, fold, chunk in occs:
            oid = len(occurrences)
            occurrences.append({
                "occ_id": oid, "sent_idx": s_idx, "word_idx": i, "wp_idx": p,
                "type_id": t["type_id"], "token_id": t["token_id"], "fold": fold, "chunk": chunk,
            })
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

    return {"sentences": compact, "types": selected, "occurrences": occurrences, "sent_focals": dict(sent_focals)}


def _mask_and_center(logits_ed_s, orig_s, vocab_to_s, ftoks_t, orig_ed_t, alt_ed_t):
    delta = logits_ed_s - orig_s
    rows = torch.arange(len(delta), device=delta.device)
    for tok_t in (ftoks_t, orig_ed_t, alt_ed_t):
        slot = vocab_to_s[tok_t]
        hit = slot >= 0
        if hit.any():
            delta[rows[hit], slot[hit]] = 0.0
    return delta - delta.mean(dim=-1, keepdim=True)


@torch.no_grad()
def build_and_save_cache(encoder, tokenizer, cache_dir, cfg):
    """Build exact Run 2 matrices + 16 nested chunks + punct splits + V3 + sample_meta and persist to cache_dir."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = cfg.runtime.device
    dcfg = cfg.diagnostics
    timings = {}

    t0 = time.monotonic()
    allowed, is_punct_vocab, vocab = _build_masks(tokenizer, device)
    corpus = _prepare_corpus(tokenizer, cfg)
    sents, occs, types = corpus["sentences"], corpus["occurrences"], corpus["types"]
    T, L_lags = len(types), len(dcfg.lags)
    F, C_chunks, R = int(dcfg.num_folds), int(dcfg.num_chunks), int(dcfg.shuffle_replicates)
    lags = list(dcfg.lags)
    lag_to_idx = {d: i for i, d in enumerate(lags)}
    timings["prepare_corpus"] = time.monotonic() - t0
    print(f"[CACHE] corpus: {len(sents):,} sents, {len(occs):,} occs, {T} types ({timings['prepare_corpus']:.1f}s)", flush=True)

    # 1. Shared support S & orig_logits_S
    t0 = time.monotonic()
    V = len(tokenizer)
    sent_rows = [
        {"ids": sents[s_idx]["ids"], "focals": sorted((occs[oid] for oid in oids), key=lambda x: x["wp_idx"])}
        for s_idx, oids in sorted(corpus["sent_focals"].items())
    ]
    sampler = BucketBatches([len(r["ids"]) for r in sent_rows], int(cfg.runtime.batch_size), shuffle=False, seed=0)
    loader = DataLoader(sent_rows, batch_sampler=sampler, collate_fn=_collate_rows, num_workers=0)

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
        top50 = logits.scatter(-1, torch.tensor(ftoks, dtype=torch.long, device=device)[:, None], -torch.inf).topk(50, dim=-1).indices
        occ_freq.index_add_(0, top50.reshape(-1), torch.ones(top50.numel(), dtype=torch.long, device=device))

    qual = (occ_freq >= int(dcfg.support_min_occ)).nonzero().flatten()
    support_ids = qual[occ_freq[qual].argsort(descending=True)[:int(dcfg.support_max_size)]]
    M = int(len(support_ids))
    vocab_to_s = torch.full((V,), -1, dtype=torch.long, device=device)
    vocab_to_s[support_ids] = torch.arange(M, dtype=torch.long, device=device)

    orig_logits_s = torch.empty(len(occs), M, dtype=torch.float32)
    mass_sum, n_tot = 0.0, 0
    for batch in loader:
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        pos_mask = torch.zeros_like(ids, dtype=torch.bool)
        oids, ftoks = [], []
        for b, r in enumerate(rows):
            for o in r["focals"]:
                pos_mask[b, o["wp_idx"]] = True
                oids.append(o["occ_id"]); ftoks.append(o["token_id"])
        logits = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()
        orig_logits_s[oids] = logits[:, support_ids].cpu()
        off_p = logits.scatter(-1, torch.tensor(ftoks, dtype=torch.long, device=device)[:, None], -torch.inf).softmax(-1)
        mass_sum += float(off_p[:, support_ids].sum().item())
        n_tot += len(oids)
    mean_mass = mass_sum / max(1, n_tot)
    timings["shared_support"] = time.monotonic() - t0
    print(f"[CACHE] support |S|={M:,}, mass={mean_mass:.4f} ({timings['shared_support']:.1f}s)", flush=True)

    # 2. Proposals
    t0 = time.monotonic()
    K = int(dcfg.samples_per_edit)
    top_k = int(dcfg.proposal_top_k)
    mask_id = tokenizer.mask_token_id
    edit_keys, edit_rows = {}, []
    for s_idx, oids in sorted(corpus["sent_focals"].items()):
        s = sents[s_idx]
        spos = s["single_pos"]
        seen_j = set()
        for oid in oids:
            i = occs[oid]["word_idx"]
            for d in lags:
                j = i + d
                jp = spos[j]
                if jp < 0 or j in seen_j:
                    continue
                seen_j.add(j)
                eid = len(edit_rows)
                edit_keys[(s_idx, j)] = eid
                edit_rows.append({"edit_id": eid, "ids": s["ids"], "sent_idx": s_idx, "word_idx": j, "wp_idx": jp, "orig_tok_id": s["ids"][jp]})

    proposals = torch.full((len(edit_rows), K), -1, dtype=torch.int32)
    valid_edit = torch.zeros(len(edit_rows), dtype=torch.bool)
    rng = torch.Generator(device=device).manual_seed(int(cfg.seed) + 101)
    smp_p = BucketBatches([len(r["ids"]) for r in edit_rows], int(cfg.runtime.proposal_batch_size), shuffle=False, seed=0)
    for batch in DataLoader(edit_rows, batch_sampler=smp_p, collate_fn=_collate_rows, num_workers=0):
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        wps = torch.tensor([r["wp_idx"] for r in rows], dtype=torch.long, device=device)
        orig_t = torch.tensor([r["orig_tok_id"] for r in rows], dtype=torch.long, device=device)
        ids[torch.arange(len(rows), device=device), wps] = mask_id
        logits = encoder(ids, attn, wps, mlm=True)["logits"].float()
        tv, ti = logits.topk(top_k, dim=-1)
        keep = allowed[ti] & (ti != orig_t[:, None])
        has = keep.any(dim=-1)
        if has.any():
            probs = tv[has].masked_fill(~keep[has], -torch.inf).softmax(-1)
            drawn = ti[has].gather(-1, torch.multinomial(probs, K, replacement=True, generator=rng)).int().cpu()
            for loc_i, b_i in enumerate(has.nonzero().flatten().cpu().tolist()):
                eid = rows[b_i]["edit_id"]
                proposals[eid] = drawn[loc_i]
                valid_edit[eid] = True
    timings["proposals"] = time.monotonic() - t0
    print(f"[CACHE] proposals valid={int(valid_edit.sum()):,}/{len(edit_rows):,} ({timings['proposals']:.1f}s)", flush=True)

    # Build V1 tasks
    tasks = []
    for eid, er in enumerate(edit_rows):
        if not bool(valid_edit[eid]):
            continue
        s_idx, j = er["sent_idx"], er["word_idx"]
        affected = []
        for oid in corpus["sent_focals"][s_idx]:
            o = occs[oid]
            d = j - o["word_idx"]
            if d in lag_to_idx:
                affected.append((oid, o["type_id"], o["wp_idx"], o["token_id"], lag_to_idx[d], o["fold"], o["chunk"], o["word_idx"]))
        if not affected:
            continue
        affected.sort(key=lambda x: x[2])
        s_ids = sents[s_idx]["ids"]
        s_len = len(sents[s_idx]["words"])
        orig_is_punct = int(is_punct_vocab[er["orig_tok_id"]])
        for k in range(K):
            tasks.append({
                "ids": s_ids, "sent_idx": s_idx, "sent_len": s_len,
                "edit_word": j, "edit_wp": er["wp_idx"],
                "orig_edit_tok": er["orig_tok_id"], "alt_edit_tok": int(proposals[eid, k].item()),
                "is_punct": orig_is_punct, "affected": affected,
            })

    # 3. Pilot PCA basis B (exact Run 2 seed +303)
    t0 = time.monotonic()
    n_tr, n_va = int(dcfg.pilot_train_samples), int(dcfg.pilot_val_samples)
    rng_p = random.Random(int(cfg.seed) + 303)
    order = list(range(len(tasks)))
    rng_p.shuffle(order)
    pilot_tasks, est = [], 0
    for idx in order:
        pilot_tasks.append(tasks[idx])
        est += len(tasks[idx]["affected"])
        if est >= n_tr + n_va + 512:
            break
    cov = torch.zeros(M, M, dtype=torch.float64, device=device)
    n_seen_tr, n_seen_va, val_chunks = 0, 0, []
    smp_pil = BucketBatches([len(r["ids"]) for r in pilot_tasks], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
    for batch in DataLoader(pilot_tasks, batch_sampler=smp_pil, collate_fn=_collate_rows, num_workers=0):
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        ewps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
        atoks = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
        ids[torch.arange(len(rows), device=device), ewps] = atoks
        pos_mask = torch.zeros_like(ids, dtype=torch.bool)
        b_oids, b_ftoks, b_oe, b_ae = [], [], [], []
        for b, r in enumerate(rows):
            for oid, _, wp, ftok, _, _, _, _ in r["affected"]:
                pos_mask[b, wp] = True
                b_oids.append(oid); b_ftoks.append(ftok); b_oe.append(r["orig_edit_tok"]); b_ae.append(r["alt_edit_tok"])
        logits_s = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()[:, support_ids]
        delta = _mask_and_center(
            logits_s, orig_logits_s[b_oids].to(device), vocab_to_s,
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
            tv = min(len(rem), n_va - n_seen_va)
            val_chunks.append(rem[:tv].cpu())
            n_seen_va += tv
        if n_seen_tr >= n_tr and n_seen_va >= n_va:
            break
    cov /= max(1, n_seen_tr)
    _, evecs = torch.linalg.eigh(0.5 * (cov + cov.T))
    evecs = evecs.flip(1)
    X_val = torch.cat(val_chunks, dim=0).to(device=device, dtype=torch.float64)
    D = int(dcfg.pca_dim)
    B_gpu = evecs[:, :D].float()
    val_capture = float((X_val @ evecs[:, :D]).square().sum().item() / max(1e-30, float(X_val.square().sum().item())))
    timings["pca_basis"] = time.monotonic() - t0
    print(f"[CACHE] PCA dim={D}, val_capture={val_capture:.4f} ({timings['pca_basis']:.1f}s)", flush=True)

    torch.save({
        "support_ids": support_ids.cpu(), "B": B_gpu.cpu(), "dim": D,
        "support_size": M, "mean_off_focal_mass": mean_mass, "val_energy_capture": val_capture,
        "support_tokens": [vocab[int(i)] for i in support_ids.cpu().tolist()],
        "lags": lags, "types": types,
    }, cache_dir / "support_and_basis.pt")

    # 4. Pre-count weights for equal-weight-per-type V1, chunks, punct/nonpunct, and shuffled null
    cnt_tlf = np.zeros((T, L_lags, F), dtype=np.int64)
    cnt_tlc = np.zeros((T, L_lags, C_chunks), dtype=np.int64)
    cnt_tlf_p = np.zeros((T, L_lags, F), dtype=np.int64)
    cnt_tlf_np = np.zeros((T, L_lags, F), dtype=np.int64)
    type_lag_lists = [[] for _ in range(T)]
    total_samples = 0
    for t in tasks:
        isp = t["is_punct"]
        for _, tid, _, _, lidx, fold, chunk, _ in t["affected"]:
            cnt_tlf[tid, lidx, fold] += 1
            cnt_tlc[tid, lidx, chunk] += 1
            if isp:
                cnt_tlf_p[tid, lidx, fold] += 1
            else:
                cnt_tlf_np[tid, lidx, fold] += 1
            type_lag_lists[tid].append(lidx)
            total_samples += 1

    cnt_tl = cnt_tlf.sum(axis=2)
    cnt_tl_p = cnt_tlf_p.sum(axis=2)
    cnt_tl_np = cnt_tlf_np.sum(axis=2)

    w_tl = np.where(cnt_tl > 0, 1.0 / (T * np.maximum(1, cnt_tl)), 0.0)
    active_p = np.maximum(1, (cnt_tl_p > 0).sum(axis=0))
    active_np = np.maximum(1, (cnt_tl_np > 0).sum(axis=0))
    w_tl_p = np.where(cnt_tl_p > 0, 1.0 / (active_p[None, :] * np.maximum(1, cnt_tl_p)), 0.0)
    w_tl_np = np.where(cnt_tl_np > 0, 1.0 / (active_np[None, :] * np.maximum(1, cnt_tl_np)), 0.0)

    w_tl_g = torch.from_numpy(w_tl).to(device=device, dtype=torch.float32)
    w_p_g = torch.from_numpy(w_tl_p).to(device=device, dtype=torch.float32)
    w_np_g = torch.from_numpy(w_tl_np).to(device=device, dtype=torch.float32)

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

    # Float64 CPU master accumulators + float32 GPU buffers
    E_fold_cpu = torch.zeros(L_lags, F, D, D, dtype=torch.float64)
    E_chunk_cpu = torch.zeros(L_lags, C_chunks, D, D, dtype=torch.float64)
    E_p_cpu = torch.zeros(L_lags, F, D, D, dtype=torch.float64)
    E_np_cpu = torch.zeros(L_lags, F, D, D, dtype=torch.float64)
    E_shuf_cpu = torch.zeros(R, L_lags, D, D, dtype=torch.float64)

    E_fold_gpu = torch.zeros(L_lags, F, D, D, dtype=torch.float32, device=device)
    E_chunk_gpu = torch.zeros(L_lags, C_chunks, D, D, dtype=torch.float32, device=device)
    E_p_gpu = torch.zeros(L_lags, F, D, D, dtype=torch.float32, device=device)
    E_np_gpu = torch.zeros(L_lags, F, D, D, dtype=torch.float32, device=device)
    E_shuf_gpu = torch.zeros(R, L_lags, D, D, dtype=torch.float32, device=device)

    # Compact per-sample metadata arrays (~45 MB total)
    meta_arrays = {
        "sent_idx": np.empty(total_samples, dtype=np.int32),
        "sent_len": np.empty(total_samples, dtype=np.int16),
        "focal_word": np.empty(total_samples, dtype=np.int16),
        "edit_word": np.empty(total_samples, dtype=np.int16),
        "lag_idx": np.empty(total_samples, dtype=np.uint8),
        "type_id": np.empty(total_samples, dtype=np.uint8),
        "orig_tok": np.empty(total_samples, dtype=np.int32),
        "alt_tok": np.empty(total_samples, dtype=np.int32),
        "is_punct": np.empty(total_samples, dtype=np.uint8),
        "fold": np.empty(total_samples, dtype=np.uint8),
        "chunk": np.empty(total_samples, dtype=np.uint8),
        "delta_sq": np.empty(total_samples, dtype=np.float32),
    }
    m_cur = 0

    # Micro-buffer 8 batches of projected z before running grouped addmm_ (8x fewer kernel launches!)
    buf_z, buf_tid, buf_lag, buf_fold, buf_chunk, buf_isp = [], [], [], [], [], []
    buf_shuf = [[] for _ in range(R)]

    def flush_micro():
        if not buf_z:
            return
        Z = torch.cat(buf_z, dim=0)
        tids = torch.cat(buf_tid, dim=0)
        lgs = torch.cat(buf_lag, dim=0)
        flds = torch.cat(buf_fold, dim=0)
        chks = torch.cat(buf_chunk, dim=0)
        isps = torch.cat(buf_isp, dim=0)
        w = w_tl_g[tids, lgs]
        WZ = Z * w[:, None]

        lf = lgs * F + flds
        for k_val in lf.unique().tolist():
            m = lf == k_val
            E_fold_gpu[k_val // F, k_val % F].addmm_(WZ[m].T, Z[m])

        lc = lgs * C_chunks + chks
        for k_val in lc.unique().tolist():
            m = lc == k_val
            E_chunk_gpu[k_val // C_chunks, k_val % C_chunks].addmm_(WZ[m].T, Z[m])

        # Punctuation vs non-punctuation
        mp = isps == 1
        if mp.any():
            Zp, lf_p = Z[mp], lf[mp]
            WZp = Zp * w_p_g[tids[mp], lgs[mp]][:, None]
            for k_val in lf_p.unique().tolist():
                m = lf_p == k_val
                E_p_gpu[k_val // F, k_val % F].addmm_(WZp[m].T, Zp[m])
        mnp = ~mp
        if mnp.any():
            Znp, lf_np = Z[mnp], lf[mnp]
            WZnp = Znp * w_np_g[tids[mnp], lgs[mnp]][:, None]
            for k_val in lf_np.unique().tolist():
                m = lf_np == k_val
                E_np_gpu[k_val // F, k_val % F].addmm_(WZnp[m].T, Znp[m])

        for rep in range(R):
            sl = torch.cat(buf_shuf[rep], dim=0)
            WZs = Z * w_tl_g[tids, sl][:, None]
            for l_i in sl.unique().tolist():
                m = sl == l_i
                E_shuf_gpu[rep, l_i].addmm_(WZs[m].T, Z[m])
            buf_shuf[rep].clear()

        buf_z.clear(); buf_tid.clear(); buf_lag.clear(); buf_fold.clear(); buf_chunk.clear(); buf_isp.clear()

    t0 = time.monotonic()
    smp_v1 = BucketBatches([len(r["ids"]) for r in tasks], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
    ldr_v1 = DataLoader(tasks, batch_sampler=smp_v1, collate_fn=_collate_rows, num_workers=0)
    passes = 0

    for step_idx, batch in enumerate(ldr_v1):
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        B_sz = len(rows)
        passes += B_sz
        ewps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
        atoks = torch.tensor([r["alt_edit_tok"] for r in rows], dtype=torch.long, device=device)
        ids[torch.arange(B_sz, device=device), ewps] = atoks

        pos_mask = torch.zeros_like(ids, dtype=torch.bool)
        b_oids, b_tids, b_ftoks, b_lags, b_folds, b_chunks = [], [], [], [], [], []
        b_oe, b_ae, b_isp, b_sidx, b_slen, b_fw, b_ew = [], [], [], [], [], [], []
        b_sh = [[] for _ in range(R)]
        for b, r in enumerate(rows):
            oe, ae, isp = r["orig_edit_tok"], r["alt_edit_tok"], r["is_punct"]
            si, slen, ew = r["sent_idx"], r["sent_len"], r["edit_word"]
            for oid, tid, wp, ftok, lidx, fold, chunk, fw in r["affected"]:
                pos_mask[b, wp] = True
                b_oids.append(oid); b_tids.append(tid); b_ftoks.append(ftok)
                b_lags.append(lidx); b_folds.append(fold); b_chunks.append(chunk)
                b_oe.append(oe); b_ae.append(ae); b_isp.append(isp)
                b_sidx.append(si); b_slen.append(slen); b_fw.append(fw); b_ew.append(ew)
                cur = type_cursors[tid]
                for rep in range(R):
                    b_sh[rep].append(int(shuf_perms[rep][tid][cur]))
                type_cursors[tid] = cur + 1

        logits_s = encoder(ids, attn, pos_mask, mlm=True)["logits"].float()[:, support_ids]
        delta = _mask_and_center(
            logits_s, orig_logits_s[b_oids].to(device), vocab_to_s,
            torch.tensor(b_ftoks, dtype=torch.long, device=device),
            torch.tensor(b_oe, dtype=torch.long, device=device),
            torch.tensor(b_ae, dtype=torch.long, device=device),
        )
        z = delta @ B_gpu
        n_m = len(b_oids)
        sl = slice(m_cur, m_cur + n_m)
        meta_arrays["sent_idx"][sl] = b_sidx
        meta_arrays["sent_len"][sl] = b_slen
        meta_arrays["focal_word"][sl] = b_fw
        meta_arrays["edit_word"][sl] = b_ew
        meta_arrays["lag_idx"][sl] = b_lags
        meta_arrays["type_id"][sl] = b_tids
        meta_arrays["orig_tok"][sl] = b_oe
        meta_arrays["alt_tok"][sl] = b_ae
        meta_arrays["is_punct"][sl] = b_isp
        meta_arrays["fold"][sl] = b_folds
        meta_arrays["chunk"][sl] = b_chunks
        meta_arrays["delta_sq"][sl] = z.square().sum(-1).cpu().numpy()
        m_cur += n_m

        buf_z.append(z)
        buf_tid.append(torch.tensor(b_tids, dtype=torch.long, device=device))
        buf_lag.append(torch.tensor(b_lags, dtype=torch.long, device=device))
        buf_fold.append(torch.tensor(b_folds, dtype=torch.long, device=device))
        buf_chunk.append(torch.tensor(b_chunks, dtype=torch.long, device=device))
        buf_isp.append(torch.tensor(b_isp, dtype=torch.long, device=device))
        for rep in range(R):
            buf_shuf[rep].append(torch.tensor(b_sh[rep], dtype=torch.long, device=device))

        if (step_idx + 1) % 8 == 0:
            flush_micro()
        if (step_idx + 1) % 240 == 0:
            E_fold_cpu += E_fold_gpu.double().cpu(); E_fold_gpu.zero_()
            E_chunk_cpu += E_chunk_gpu.double().cpu(); E_chunk_gpu.zero_()
            E_p_cpu += E_p_gpu.double().cpu(); E_p_gpu.zero_()
            E_np_cpu += E_np_gpu.double().cpu(); E_np_gpu.zero_()
            E_shuf_cpu += E_shuf_gpu.double().cpu(); E_shuf_gpu.zero_()
        if (step_idx + 1) % 1000 == 0:
            el = time.monotonic() - t0
            print(f"[CACHE-V1] batch {step_idx + 1}/{len(ldr_v1)} | passes={passes:,}/{len(tasks):,} | {passes / max(1e-6, el):.0f} seq/s | {el:.1f}s", flush=True)

    flush_micro()
    E_fold_cpu += E_fold_gpu.double().cpu()
    E_chunk_cpu += E_chunk_gpu.double().cpu()
    E_p_cpu += E_p_gpu.double().cpu()
    E_np_cpu += E_np_gpu.double().cpu()
    E_shuf_cpu += E_shuf_gpu.double().cpu()
    del E_fold_gpu, E_chunk_gpu, E_p_gpu, E_np_gpu, E_shuf_gpu
    timings["V1_sweep"] = time.monotonic() - t0
    print(f"[CACHE-V1] done in {timings['V1_sweep']:.1f}s", flush=True)

    fold_weight = (cnt_tlf * w_tl[:, :, None]).sum(axis=0)
    chunk_weight = (cnt_tlc * w_tl[:, :, None]).sum(axis=0)
    w_p_fold = (cnt_tlf_p * w_tl_p[:, :, None]).sum(axis=0)
    w_np_fold = (cnt_tlf_np * w_tl_np[:, :, None]).sum(axis=0)

    torch.save({"E_fold": E_fold_cpu.float(), "fold_weight": torch.from_numpy(fold_weight), "lags": lags}, cache_dir / "E_fold.pt")
    torch.save({"E_chunk": E_chunk_cpu.float(), "chunk_weight": torch.from_numpy(chunk_weight), "lags": lags}, cache_dir / "E_chunks.pt")
    torch.save({
        "E_punct_fold": E_p_cpu.float(), "w_punct_fold": torch.from_numpy(w_p_fold),
        "E_nonpunct_fold": E_np_cpu.float(), "w_nonpunct_fold": torch.from_numpy(w_np_fold),
        "cnt_punct_by_lag": cnt_tl_p.sum(axis=0).tolist(),
        "cnt_nonpunct_by_lag": cnt_tl_np.sum(axis=0).tolist(),
        "lags": lags,
    }, cache_dir / "E_punct_split.pt")
    torch.save({"E_shuf": E_shuf_cpu.float(), "lags": lags}, cache_dir / "E_shuf.pt")
    torch.save({k: torch.from_numpy(v) for k, v in meta_arrays.items()}, cache_dir / "sample_meta.pt")

    # 5. V3 unconstrained far proposals (exact Run 2 seed +202 / +808)
    t0 = time.monotonic()
    v3_lags = list(dcfg.v3_lags)
    v3_l2i = {d: i for i, d in enumerate(v3_lags)}
    K3 = int(dcfg.v3_samples)
    rng_s = random.Random(int(cfg.seed) + 202)
    by_type = defaultdict(list)
    for o in occs:
        by_type[o["type_id"]].append(o)
    per_t = max(1, math.ceil(int(dcfg.v3_occurrences) / T))
    sub_occs = []
    for t_id in range(T):
        pool = list(by_type[t_id]); rng_s.shuffle(pool); sub_occs.extend(pool[:per_t])
    rng_s.shuffle(sub_occs)
    sub_occs = sub_occs[:int(dcfg.v3_occurrences)]

    prop_rows = []
    for o in sub_occs:
        s_idx, i = o["sent_idx"], o["word_idx"]
        s = sents[s_idx]
        for d in v3_lags:
            j = i + d
            eid = edit_keys.get((s_idx, j))
            if eid is None or not bool(valid_edit[eid]):
                continue
            jp = s["single_pos"][j]
            lo_w, hi_w = (i, j) if i < j else (j, i)
            mwps = [p for p, wid in enumerate(s["word_ids"]) if lo_w <= wid <= hi_w]
            prop_rows.append({
                "ids": s["ids"], "occ_id": o["occ_id"], "type_id": o["type_id"],
                "focal_wp": o["wp_idx"], "focal_tok": o["token_id"],
                "edit_wp": jp, "orig_edit_tok": s["ids"][jp],
                "mask_wps": mwps, "lag_idx": v3_l2i[d], "v1_eid": eid,
            })

    rng_v3 = torch.Generator(device=device).manual_seed(int(cfg.seed) + 808)
    smp_v3p = BucketBatches([len(r["ids"]) for r in prop_rows], int(cfg.runtime.proposal_batch_size), shuffle=False, seed=0)
    v3_tasks, v1m_tasks = [], []
    cnt_v3 = np.zeros((T, len(v3_lags)), dtype=np.int64)
    for batch in DataLoader(prop_rows, batch_sampler=smp_v3p, collate_fn=_collate_rows, num_workers=0):
        rows = batch["rows"]
        ids, attn = batch["ids"].to(device), batch["attention"].to(device)
        for b, r in enumerate(rows):
            ids[b, r["mask_wps"]] = mask_id
        ewps = torch.tensor([r["edit_wp"] for r in rows], dtype=torch.long, device=device)
        orig_t = torch.tensor([r["orig_edit_tok"] for r in rows], dtype=torch.long, device=device)
        logits = encoder(ids, attn, ewps, mlm=True)["logits"].float()
        tv, ti = logits.topk(top_k, dim=-1)
        keep = allowed[ti] & (ti != orig_t[:, None])
        has = keep.any(dim=-1)
        if has.any():
            probs = tv[has].masked_fill(~keep[has], -torch.inf).softmax(-1)
            drawn = ti[has].gather(-1, torch.multinomial(probs, K3, replacement=True, generator=rng_v3)).int().cpu()
            for loc_i, b_i in enumerate(has.nonzero().flatten().cpu().tolist()):
                r = rows[b_i]
                for k in range(K3):
                    base = {
                        "ids": r["ids"], "occ_id": r["occ_id"], "type_id": r["type_id"],
                        "focal_wp": r["focal_wp"], "focal_tok": r["focal_tok"],
                        "edit_wp": r["edit_wp"], "orig_edit_tok": r["orig_edit_tok"], "lag_idx": r["lag_idx"],
                    }
                    v3_tasks.append({**base, "alt_edit_tok": int(drawn[loc_i, k].item())})
                    v1m_tasks.append({**base, "alt_edit_tok": int(proposals[r["v1_eid"], k].item())})
                    cnt_v3[r["type_id"], r["lag_idx"]] += 1

    act_t = max(1, int((cnt_v3.sum(axis=1) > 0).sum()))
    w_v3 = torch.from_numpy(np.where(cnt_v3 > 0, 1.0 / (act_t * np.maximum(1, cnt_v3)), 0.0)).to(device=device, dtype=torch.float32)

    def _eval_v3(tlist):
        Ec = torch.zeros(len(v3_lags), D, D, dtype=torch.float64)
        Eg = torch.zeros(len(v3_lags), D, D, dtype=torch.float32, device=device)
        smp = BucketBatches([len(r["ids"]) for r in tlist], int(cfg.runtime.response_batch_size), shuffle=False, seed=0)
        for s_i, batch in enumerate(DataLoader(tlist, batch_sampler=smp, collate_fn=_collate_rows, num_workers=0)):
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
            z = _mask_and_center(logits_s, orig_logits_s[[r["occ_id"] for r in rows]].to(device), vocab_to_s, ftoks, oe_t, ae_t) @ B_gpu
            w = w_v3[tids_t, lags_t]
            for l_i in lags_t.unique().tolist():
                m = lags_t == l_i
                Eg[l_i].addmm_((z[m] * w[m, None]).T, z[m])
            if (s_i + 1) % 200 == 0:
                Ec += Eg.double().cpu(); Eg.zero_()
        return Ec + Eg.double().cpu()

    E_v3 = _eval_v3(v3_tasks)
    E_v1m = _eval_v3(v1m_tasks)
    timings["V3_sweep"] = time.monotonic() - t0
    print(f"[CACHE-V3] done in {timings['V3_sweep']:.1f}s", flush=True)
    torch.save({"E_v3": E_v3.float(), "E_v1_matched": E_v1m.float(), "lags": v3_lags}, cache_dir / "E_v3.pt")
    return timings


def load_cache(cache_dir):
    cache_dir = Path(cache_dir)
    return {name.removesuffix(".pt"): torch.load(cache_dir / name, map_location="cpu", weights_only=False) for name in CACHE_FILES}


def cache_complete(cache_dir):
    return cache_dir is not None and all((Path(cache_dir) / name).is_file() for name in CACHE_FILES)
