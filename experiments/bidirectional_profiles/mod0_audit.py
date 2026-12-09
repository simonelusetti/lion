"""Module 0 — Audit all local datasets and verify GPU fp16 forward-pass throughput."""
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import torch

from library.datasets import build_conll2003
from experiments.bidirectional_profiles.common import bert_hidden_and_support_logits


def read_conll_file(path):
    """Parse external CoNLL file (NRB / WTS) -> list of (words, tags) normalizing entity prefixes."""
    sents, words, tags = [], [], []
    for line in Path(path).read_text().splitlines() + [""]:
        if not line.strip():
            if words:
                sents.append((words, tags))
                words, tags = [], []
            continue
        parts = line.split()
        tag = parts[-1]
        for src, dst in (("PERSON", "PER"), ("LOCATION", "LOC"), ("ORGANIZATION", "ORG")):
            tag = tag.replace(src, dst)
        words.append(parts[0])
        tags.append(tag)
    return sents


@torch.no_grad()
def run_module0_audit(bert_mlm, tokenizer, head_s, cfg):
    t0 = time.monotonic()
    assets = Path(cfg.paths.assets_dir)
    audit = {"downloads_performed": []}

    # 1. SWORDS
    swords_info = {}
    for sp in ("dev", "test"):
        fp = assets / f"swords-v1.1_{sp}.json.gz"
        with gzip.open(fp, "rt") as f:
            d = json.load(f)
        t0_item = next(iter(d["targets"].values()))
        s0_item = next(iter(d["substitutes"].values()))
        pos_counts = Counter(t["pos"] for t in d["targets"].values())
        score_vals = []
        for sid, labs in d["substitute_labels"].items():
            score_vals.append(round(labs.count("TRUE") / max(1, len(labs)), 2))
        swords_info[sp] = {
            "path": str(fp),
            "contexts": len(d["contexts"]),
            "targets": len(d["targets"]),
            "substitutes": len(d["substitutes"]),
            "target_fields": list(t0_item.keys()),
            "substitute_fields": list(s0_item.keys()),
            "pos_counts": dict(pos_counts),
            "n_score_ge_0.8": sum(v >= 0.8 for v in score_vals),
            "n_score_eq_0.0": sum(v == 0.0 for v in score_vals),
        }
    audit["swords"] = swords_info

    # 2. CoarseWSD-20
    cw_dir = assets / "data/CoarseWSD-20"
    cw_words = {}
    total_cw = 0
    for folder in sorted(cw_dir.iterdir()):
        if not folder.is_dir():
            continue
        cmap = json.loads((folder / "classes_map.txt").read_text())
        sense_counts = Counter()
        split_counts = {}
        for sp in ("train", "test"):
            golds = (folder / f"{sp}.gold.txt").read_text().splitlines()
            split_counts[sp] = len(golds)
            for g in golds:
                sense_counts[int(g)] += 1
        total_cw += sum(split_counts.values())
        cw_words[folder.name] = {
            "n_senses": len(cmap),
            "classes": cmap,
            "split_counts": split_counts,
            "sense_counts": {str(k): int(v) for k, v in sorted(sense_counts.items())},
        }
    audit["coarsewsd20"] = {
        "path": str(cw_dir),
        "n_words": len(cw_words),
        "total_instances": total_cw,
        "fields": ["position", "whitespace_tokens", "gold_sense_id", "classes_map"],
        "words": cw_words,
    }

    # 3. CoNLL-2003
    conll = build_conll2003()
    conll_info = {}
    for sp in ("train", "validation", "test"):
        ds = conll[sp]
        n_toks = sum(len(x["tokens"]) for x in ds)
        conll_info[sp] = {"sentences": len(ds), "tokens": n_toks, "fields": list(ds.column_names)}
    audit["conll2003"] = conll_info

    # 4. NRB & WTS
    for name, fname in (("nrb", "nrb.conll"), ("wts", "wts.conll")):
        fp = assets / fname
        if fp.exists():
            sents = read_conll_file(fp)
            tag_c = Counter(t for _, ts in sents for t in ts if t != "O")
            audit[name] = {
                "present": True,
                "path": str(fp),
                "sentences": len(sents),
                "tokens": sum(len(w) for w, _ in sents),
                "annotated_entity_tags": dict(tag_c),
                "fields": ["token", "bio_tag (single target entity annotated per sentence)"],
            }
        else:
            audit[name] = {"present": False, "path": str(fp)}

    # 5. GPU fp16 throughput check (batch=512, L=48, matching marginal_expansion)
    device = cfg.runtime.device
    bsz = int(cfg.runtime.batch_size)
    L = 48
    ids = torch.randint(1000, 10000, (bsz, L), device=device, dtype=torch.long)
    attn = torch.ones(bsz, L, device=device, dtype=torch.bool)
    pos_b = torch.arange(bsz, device=device)
    pos_t = torch.full((bsz,), 20, device=device, dtype=torch.long)
    for _ in range(3):
        bert_hidden_and_support_logits(bert_mlm, ids, attn, pos_b, pos_t, head_s)
    torch.cuda.synchronize()
    t_b = time.monotonic()
    n_iters = 20
    for _ in range(n_iters):
        bert_hidden_and_support_logits(bert_mlm, ids, attn, pos_b, pos_t, head_s)
    torch.cuda.synchronize()
    dt = time.monotonic() - t_b
    seq_per_sec = float((n_iters * bsz) / max(1e-6, dt))
    audit["gpu_throughput"] = {
        "batch_size": bsz,
        "seq_len": L,
        "seq_per_sec": seq_per_sec,
        "reference_marginal_expansion_seq_per_sec": 5400.0,
        "note": "BERT fp16 + support-sliced MLM head (6000 tokens)",
    }
    audit["elapsed_seconds"] = float(time.monotonic() - t0)
    return audit
