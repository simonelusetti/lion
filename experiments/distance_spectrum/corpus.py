"""Corpus loading, sentence/word alignment, stratified focal-type selection, and SWORDS items."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import re

from library.data import TokenBank
from library.io import DATA

# Closed-class function words (lowercase) used to cleanly separate function vs open-class content.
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


def _split_raw_paragraphs(texts, max_sentences):
    """Split WikiText-style paragraphs into clean raw sentences (skipping headers)."""
    sentences = []
    for text in texts:
        text = text.strip()
        if not text or (text.startswith("=") and text.endswith("=")):
            continue
        # Clean WikiText tokenization artifacts like " @-@ " -> "-" if present
        text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        for chunk in SENT_SPLIT_RE.split(text):
            chunk = chunk.strip()
            if len(chunk) >= 40:
                sentences.append(chunk)
                if len(sentences) >= max_sentences:
                    return sentences
    return sentences


def _pretokenize_words(text, tokenizer):
    """Split raw string into words via BERT's own PreTokenizer (separates punctuation cleanly)."""
    return [w for w, _ in tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(text)]


def load_raw_word_sentences(tokenizer, cfg):
    """Load English sentences as word lists: try WikiText-103 first, else local cached corpora."""
    from datasets import load_dataset
    max_raw = int(cfg.distance_spectrum.max_corpus_sentences)
    source_used = None
    word_sentences = []

    # 1. Try wikitext-103-raw-v1 train (cached or downloaded if network is available).
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        raw = _split_raw_paragraphs((row["text"] for row in ds), max_raw)
        word_sentences = [_pretokenize_words(s, tokenizer) for s in raw]
        source_used = "wikitext-103-raw-v1 (train)"
        return word_sentences, source_used
    except Exception as exc:
        wt103_err = f"{type(exc).__name__}: {exc}"

    # 2. Fallback: pool locally cached corpora (WikiText-2 + Few-NERD Wikipedia + CoNLL-2003 + SemCor + CoarseWSD-20 + SWORDS).
    parts = []
    # 2a. Local WikiText-2-raw-v1 parquet if cached
    wt2_root = Path.home() / ".cache/huggingface/hub/datasets--wikitext/snapshots"
    wt2_parquets = sorted(wt2_root.glob("*/wikitext-2-raw-v1/*.parquet"))
    if wt2_parquets:
        ds = load_dataset("parquet", data_files=[str(p) for p in wt2_parquets], split="train")
        raw = _split_raw_paragraphs((row["text"] for row in ds), max_raw)
        word_sentences.extend(_pretokenize_words(s, tokenizer) for s in raw)
        parts.append(f"wikitext-2-raw-v1({len(raw)})")

    # 2b. Local Few-NERD Wikipedia sentences (already word-tokenized)
    try:
        from library.datasets import fewnerd_parquet
        files = [fewnerd_parquet(sp, local_files_only=True) for sp in ("train", "validation", "test")]
        ds = load_dataset("parquet", data_files=files, split="train")
        n_before = len(word_sentences)
        for row in ds:
            word_sentences.append(list(row["tokens"]))
            if len(word_sentences) >= max_raw:
                break
        parts.append(f"fewnerd({len(word_sentences) - n_before})")
    except Exception:
        pass

    # 2c. Local CoNLL-2003
    if len(word_sentences) < max_raw:
        try:
            from library.datasets import build_conll2003
            ds = build_conll2003()
            n_before = len(word_sentences)
            for sp in ds:
                for row in ds[sp]:
                    word_sentences.append(list(row["tokens"]))
            parts.append(f"conll2003({len(word_sentences) - n_before})")
        except Exception:
            pass

    # 2d. Local SemCor
    if len(word_sentences) < max_raw:
        try:
            import nltk
            from nltk.corpus import semcor
            nltk_path = str(DATA / "nltk_data")
            if nltk_path not in nltk.data.path:
                nltk.data.path.insert(0, nltk_path)
            n_before = len(word_sentences)
            for sent in semcor.sents():
                word_sentences.append(list(sent))
            parts.append(f"semcor({len(word_sentences) - n_before})")
        except Exception:
            pass

    # 2e. Local CoarseWSD-20
    coarse_dir = DATA / "assets/data/CoarseWSD-20"
    if coarse_dir.exists() and len(word_sentences) < max_raw:
        n_before = len(word_sentences)
        for folder in sorted(coarse_dir.iterdir()):
            if not folder.is_dir():
                continue
            for sp in ("train", "test"):
                p = folder / f"{sp}.data.txt"
                if p.exists():
                    for line in p.read_text().splitlines():
                        parts_line = line.split("\t", 1)
                        if len(parts_line) == 2:
                            word_sentences.append(parts_line[1].split())
        parts.append(f"coarsewsd({len(word_sentences) - n_before})")

    # 2f. Local SWORDS contexts
    if len(word_sentences) < max_raw:
        n_before = len(word_sentences)
        for sp in ("dev", "test"):
            p = DATA / f"assets/swords-v1.1_{sp}.json.gz"
            if p.exists():
                with gzip.open(p, "rt") as stream:
                    d = json.load(stream)
                for ctx in d["contexts"].values():
                    for s in _split_raw_paragraphs([ctx["context"]], 50):
                        word_sentences.append(_pretokenize_words(s, tokenizer))
        parts.append(f"swords({len(word_sentences) - n_before})")

    source_used = f"local_fallback [{' + '.join(parts)}] (wikitext-103 unavailable: {wt103_err})"
    return word_sentences, source_used


def prepare_corpus_and_types(tokenizer, cfg):
    """Filter/dedupe sentences, align words->wordpieces, stratify ~120 focal types, select compact set."""
    ds_cfg = cfg.distance_spectrum
    min_w, max_w = int(ds_cfg.min_words), int(ds_cfg.max_words)
    max_wp = int(ds_cfg.max_wordpieces)
    max_lag = max(abs(d) for d in ds_cfg.lags)
    rng = random.Random(int(cfg.seed))

    raw_word_sents, corpus_source = load_raw_word_sentences(tokenizer, cfg)

    # Filter word length and dedupe
    seen = set()
    filtered_words = []
    for words in raw_word_sents:
        if not (min_w <= len(words) <= max_w):
            continue
        key = tuple(words)
        if key in seen:
            continue
        seen.add(key)
        filtered_words.append(words)

    # Batch-tokenize with BERT (fast Rust tokenizer) to align words <-> wordpieces.
    # For each sentence we keep: words, input_ids, word_pos (len W: wp idx if single-piece else -1),
    # word_ids (len L: word idx or -1 for [CLS]/[SEP]).
    unk_id = tokenizer.unk_token_id
    sentences = []
    unigram_counts = Counter()

    chunk = 4096
    for start in range(0, len(filtered_words), chunk):
        batch = filtered_words[start:start + chunk]
        enc = tokenizer(batch, is_split_into_words=True, add_special_tokens=True, truncation=False)
        for i, words in enumerate(batch):
            ids = enc["input_ids"][i]
            if len(ids) > max_wp:
                continue
            wids_raw = enc.word_ids(batch_index=i)
            W = len(words)
            counts = [0] * W
            first_pos = [-1] * W
            word_ids = [-1] * len(ids)
            for p, wid in enumerate(wids_raw):
                if wid is None:
                    continue
                word_ids[p] = wid
                if counts[wid] == 0:
                    first_pos[wid] = p
                counts[wid] += 1
            # Single-wordpiece position lookup (-1 if multi-wordpiece or [UNK] or empty)
            single_pos = [
                first_pos[w] if (counts[w] == 1 and ids[first_pos[w]] != unk_id) else -1
                for w in range(W)
            ]
            # Count corpus unigrams over single-wordpiece non-UNK tokens
            for w in range(W):
                p = single_pos[w]
                if p >= 0:
                    unigram_counts[ids[p]] += 1
            sentences.append({
                "words": words,
                "ids": ids,
                "word_ids": word_ids,
                "single_pos": single_pos,
            })

    # Count eligible interior occurrences per (surface word, token_id)
    # Interior means max_lag <= i <= W - 1 - max_lag (all signed lags exist inside sentence).
    type_occs = defaultdict(list)  # word -> list of (sent_idx, word_idx, wp_idx, tok_id)
    type_tok = {}
    for s_idx, sent in enumerate(sentences):
        words = sent["words"]
        ids = sent["ids"]
        spos = sent["single_pos"]
        W = len(words)
        for i in range(max_lag, W - max_lag):
            p = spos[i]
            if p < 0:
                continue
            w = words[i]
            if not w.isalpha():
                continue
            # For capitalized words, require previous token is not sentence-starting punctuation
            if w[0].isupper() and (words[i - 1] in PRE_SENT_PUNCT):
                continue
            tid = ids[p]
            # Verify round-trip single wordpiece
            if w not in type_tok:
                if tokenizer.convert_ids_to_tokens(tid) != w:
                    type_tok[w] = -1
                else:
                    type_tok[w] = tid
            if type_tok[w] != tid:
                continue
            type_occs[w].append((s_idx, i, p, tid))

    # Stratify candidate words
    fn_cands, content_cands, proper_cands = [], [], []
    for w, occs in type_occs.items():
        if type_tok.get(w, -1) < 0:
            continue
        n = len(occs)
        if w.islower():
            if w in FUNCTION_WORDS:
                fn_cands.append((n, w))
            elif len(w) >= 3:
                content_cands.append((n, w))
        elif w[0].isupper() and w[1:].islower() and len(w) >= 3:
            if w.lower() not in FUNCTION_WORDS:
                proper_cands.append((n, w))

    fn_cands.sort(reverse=True)
    content_cands.sort(reverse=True)
    proper_cands.sort(reverse=True)

    target_per_stratum = int(ds_cfg.types_per_stratum)
    min_occ = int(ds_cfg.min_occ_per_type)
    fallback_min = int(ds_cfg.fallback_min_occ)
    max_occ = int(ds_cfg.max_occ_per_type)

    selected = []
    shrinkage_notes = []
    for stratum, cands in (("function", fn_cands), ("content", content_cands), ("proper", proper_cands)):
        qual = [(n, w) for n, w in cands if n >= min_occ]
        used_thresh = min_occ
        if len(qual) < target_per_stratum:
            qual = [(n, w) for n, w in cands if n >= fallback_min]
            used_thresh = fallback_min
            shrinkage_notes.append(
                f"Stratum '{stratum}' relaxed min_occ {min_occ}->{fallback_min} (found {len(qual)} types)"
            )
        chosen = qual[:target_per_stratum]
        if len(chosen) < target_per_stratum:
            shrinkage_notes.append(
                f"Stratum '{stratum}' supplied {len(chosen)}/{target_per_stratum} types at min_occ={used_thresh}"
            )
        for n, w in chosen:
            selected.append({
                "word": w,
                "token_id": int(type_tok[w]),
                "stratum": stratum,
                "corpus_eligible_count": int(n),
            })

    # Assign type IDs 0..T-1
    for t_id, info in enumerate(selected):
        info["type_id"] = t_id
    word_to_tid = {info["word"]: info["type_id"] for info in selected}

    # Compact sentence selection: greedily cover rarest types first up to max_occ per type,
    # reusing occurrences of already-selected sentences for richer packing!
    selected_sent_set = set()
    type_order = sorted(range(len(selected)), key=lambda t: selected[t]["corpus_eligible_count"])
    # Pre-shuffle each type's occurrences deterministically
    shuffled_occs = {}
    for info in selected:
        occs = list(type_occs[info["word"]])
        rng.shuffle(occs)
        shuffled_occs[info["type_id"]] = occs

    # First pass: pick sentences needed to give every type up to max_occ occurrences
    covered_counts = Counter()
    for t_id in type_order:
        # Count occurrences already present in selected_sent_set
        for s_idx, _, _, _ in shuffled_occs[t_id]:
            if covered_counts[t_id] >= max_occ:
                break
            if s_idx in selected_sent_set:
                covered_counts[t_id] += 1
        for s_idx, _, _, _ in shuffled_occs[t_id]:
            if covered_counts[t_id] >= max_occ:
                break
            if s_idx not in selected_sent_set:
                selected_sent_set.add(s_idx)
                covered_counts[t_id] += 1

    # Re-index compact sentences and collect tracked occurrences (capped at max_occ per type)
    old_to_new = {}
    compact_sentences = []
    num_folds = int(ds_cfg.num_folds)
    sent_indices = sorted(selected_sent_set)
    rng.shuffle(sent_indices)
    for new_idx, old_idx in enumerate(sent_indices):
        old_to_new[old_idx] = new_idx
        s = dict(sentences[old_idx])
        s["fold"] = new_idx % num_folds
        compact_sentences.append(s)

    # Collect occurrences per type inside compact sentences, randomly capped at max_occ
    raw_tracked = defaultdict(list)
    for new_idx, s in enumerate(compact_sentences):
        words = s["words"]
        spos = s["single_pos"]
        W = len(words)
        for i in range(max_lag, W - max_lag):
            p = spos[i]
            if p < 0:
                continue
            w = words[i]
            t_id = word_to_tid.get(w)
            if t_id is None:
                continue
            if w[0].isupper() and (words[i - 1] in PRE_SENT_PUNCT):
                continue
            if s["ids"][p] != selected[t_id]["token_id"]:
                continue
            raw_tracked[t_id].append((new_idx, i, p, s["fold"]))

    occurrences = []  # list of dicts: {occ_id, sent_idx, word_idx, wp_idx, type_id, token_id, fold}
    sent_focals = defaultdict(list)
    for info in selected:
        t_id = info["type_id"]
        occs = raw_tracked[t_id]
        rng.shuffle(occs)
        occs = occs[:max_occ]
        info["used_count"] = len(occs)
        for s_idx, i, p, fold in occs:
            occ_id = len(occurrences)
            rec = {
                "occ_id": occ_id,
                "sent_idx": s_idx,
                "word_idx": i,
                "wp_idx": p,
                "type_id": t_id,
                "token_id": info["token_id"],
                "fold": fold,
            }
            occurrences.append(rec)
            sent_focals[s_idx].append(occ_id)

    # Prune any sentence that ended up with 0 tracked occurrences after capping
    active_sents = [i for i in range(len(compact_sentences)) if sent_focals[i]]
    if len(active_sents) < len(compact_sentences):
        remap = {old: new for new, old in enumerate(active_sents)}
        compact_sentences = [compact_sentences[i] for i in active_sents]
        new_sent_focals = defaultdict(list)
        for rec in occurrences:
            rec["sent_idx"] = remap[rec["sent_idx"]]
            new_sent_focals[rec["sent_idx"]].append(rec["occ_id"])
        sent_focals = new_sent_focals

    meta = {
        "corpus_source": corpus_source,
        "raw_sentences_read": len(raw_word_sents),
        "filtered_deduped_sentences": len(sentences),
        "selected_sentences": len(compact_sentences),
        "num_types": len(selected),
        "types_by_stratum": dict(Counter(t["stratum"] for t in selected)),
        "total_occurrences": len(occurrences),
        "min_used_occ": min(t["used_count"] for t in selected) if selected else 0,
        "max_used_occ": max(t["used_count"] for t in selected) if selected else 0,
        "shrinkage_notes": shrinkage_notes,
    }
    return {
        "sentences": compact_sentences,
        "types": selected,
        "occurrences": occurrences,
        "sent_focals": dict(sent_focals),
        "unigram_counts": dict(unigram_counts),
        "meta": meta,
    }


def load_swords_items(tokenizer, assets_dir):
    """Load SWORDS dev+test items with single-wordpiece targets and single-wordpiece gold substitutes."""
    assets = Path(assets_dir)
    bank = TokenBank(tokenizer)
    items = []
    stats = Counter()
    unk_id = tokenizer.unk_token_id
    for split in ("dev", "test"):
        path = assets / f"swords-v1.1_{split}.json.gz"
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        stats[f"{split}_raw_targets"] = len(data["targets"])
        subs_by_target = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            labels = data["substitute_labels"][sid]
            score = labels.count("TRUE") / len(labels)
            subs_by_target[sub["target_id"]].append((sub["substitute"], score))
        for tid, target in data["targets"].items():
            t_ids = tokenizer(target["target"], add_special_tokens=False)["input_ids"]
            if len(t_ids) != 1 or t_ids[0] == unk_id:
                stats["skipped_multi_wp_target"] += 1
                continue
            text = data["contexts"][target["context_id"]]["context"]
            bank_idx = bank.text(text, target["offset"], target["offset"] + len(target["target"]), "swords")
            row = bank.rows[bank_idx]
            if len(row["pieces"]) != 1:
                stats["skipped_context_multi_wp_target"] += 1
                continue
            wp_pos = row["pieces"][0]
            target_id = row["ids"][wp_pos]
            gold_strict = set()   # score > 0.5
            gold_lenient = set()  # score > 0.0
            for sub_str, score in subs_by_target[tid]:
                s_ids = tokenizer(sub_str, add_special_tokens=False)["input_ids"]
                if len(s_ids) != 1 or s_ids[0] == unk_id or s_ids[0] == target_id:
                    continue
                if score > 0.5:
                    gold_strict.add(s_ids[0])
                if score > 0.0:
                    gold_lenient.add(s_ids[0])
            if not gold_strict:
                stats["skipped_no_single_wp_gold"] += 1
                continue
            items.append({
                "split": split,
                "target_id_str": tid,
                "target": target["target"],
                "ids": row["ids"],
                "wp_pos": wp_pos,
                "token_id": target_id,
                "gold_strict": sorted(gold_strict),
                "gold_lenient": sorted(gold_lenient),
            })
            stats["kept_items"] += 1
    return items, dict(stats)
