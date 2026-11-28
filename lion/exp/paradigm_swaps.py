"""Fixed-size scorer-free paradigm swaps across sequence labelling tasks."""
import math
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ..encoder import load_masked_encoder
from ..eval import pair_counts, paired_summary, predict_tokens, grouped_counts, slice_metrics, rowkeys
from ..io import absolute, launch, load_pt, make_main, read_csv, save_json, write_csv
from ..pools import encode_words, evaluate_readout_dir, fit_readouts, mlm_vocab_mask, sequential_mlm_fill
from ..runtime import autocast
from ..tasks import LABELS, TASKS, shared_mapping


def _root(cfg):
    return absolute(cfg.paradigm_swaps.results)


def _template(row, start, end, mask_id):
    original, wid = row["ids"].long(), row["word_ids"]
    left = (wid == start).nonzero()[0, 0]
    right = (wid == end - 1).nonzero()[-1, 0] + 1
    return torch.cat((original[:left], torch.full((end - start,), mask_id), original[right:])), int(left)


def _encode_words(tokenizer, row, start, end, replacement, task):
    words = row["words"][:start] + replacement + row["words"][end:]
    encoded = tokenizer(words, is_split_into_words=True, add_special_tokens=True,
                        truncation=True, max_length=tokenizer.model_max_length)
    wid = encoded.word_ids()
    kept = max(w for w in wid if w is not None) + 1
    return {
        "ids": torch.tensor(encoded["input_ids"]),
        "word_ids": torch.tensor([-1 if w is None else w for w in wid]),
        "words": words[:kept],
        "source_id": row["source_id"],
        "start": start,
        "end": start + len(replacement),
        "label": int(row["gold"][task][start]),
        "original_words": row["words"],
        "original_ids": row["ids"].clone(),
    }


@torch.no_grad()
def generate(cfg, out):
    task = cfg.paradigm_swaps.task
    originals = load_pt(absolute(cfg.paradigm_swaps.originals))
    lex = load_pt(absolute(cfg.paradigm_swaps.lexicon))
    anchors = load_pt(absolute(cfg.paradigm_swaps.mention_anchors))
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, use_fast=True, local_files_only=True)
    encoder = load_masked_encoder(cfg)
    allowed, _ = mlm_vocab_mask(tokenizer, cfg.runtime.device, roundtrip=True)
    mask_id = tokenizer.mask_token_id
    N = cfg.paradigm_swaps.count
    rng = torch.Generator(device=cfg.runtime.device).manual_seed(cfg.paradigm_swaps.seed)
    cpu = torch.Generator().manual_seed(cfg.paradigm_swaps.seed)
    all_pools, generation = {}, []

    for arm in list(cfg.paradigm_swaps.arms)[:2]:
        records, total, attempts, identities, risk_rejected, cursor = [], 0, 0, 0, 0, 0
        while total < N or cursor < len(anchors):
            batch = []
            step = len(anchors) - cursor if cursor < len(anchors) else N - total
            for _ in range(min(cfg.paradigm_swaps.generation_batch_size, step)):
                a = anchors[cursor] if cursor < len(anchors) else anchors[int(torch.randint(len(anchors), (1,), generator=cpu))]
                cursor += 1
                row = originals[a["source_id"]]
                ids, start = _template(row, a["start"], a["end"], mask_id)
                batch.append({"ids": ids, "mask_start": start, "slots": a["end"] - a["start"], "anchor": a})
            pending = batch
            while pending:
                fills = sequential_mlm_fill(encoder, pending, allowed, cfg, rng, cfg.paradigm_swaps.generation_batch_size)
                retry = []
                for t, fill in zip(pending, fills):
                    attempts += 1
                    a = t["anchor"]
                    row = originals[a["source_id"]]
                    replacement = tokenizer.convert_ids_to_tokens(fill.tolist())
                    if replacement == row["words"][a["start"]:a["end"]]:
                        identities += 1
                        continue
                    risk = any(w in lex["lookup"] and int(lex["counts"][lex["lookup"][w]].sum()) > 0
                               and int(lex["counts"][lex["lookup"][w]].argmax()) != a["label"] for w in replacement)
                    if arm.endswith("STRICT") and risk:
                        risk_rejected += 1
                        continue
                    r = _encode_words(tokenizer, row, a["start"], a["end"], replacement, task)
                    if r["end"] <= len(r["words"]):
                        records.append(r)
                        total += len(replacement)
                pending = retry
        all_pools[arm] = records
        generation.append({"arm": arm, "constructed_sentences": len(records), "fill_draws": attempts, "identity_rejections": identities, "lexicon_rejections": risk_rejected})

    sids = list(originals)
    lengths = torch.tensor([len(originals[s]["words"]) for s in sids])
    ends = lengths.cumsum(0)
    starts = ends - lengths
    flat = torch.randint(int(ends[-1]), (N,), generator=cpu)
    owner = torch.searchsorted(ends, flat, right=True)
    token_anchors = [{"source_id": sids[o], "start": int(i - starts[o]), "end": int(i - starts[o]) + 1}
                     for i, o in zip(flat, owner.tolist())]
    pending = [(idx, {"ids": _template(originals[a["source_id"]], a["start"], a["end"], mask_id)[0],
                      "mask_start": _template(originals[a["source_id"]], a["start"], a["end"], mask_id)[1],
                      "slots": 1, "anchor": a})
               for idx, a in enumerate(token_anchors)]
    records, attempts, identities = {}, 0, 0
    while pending:
        fills = sequential_mlm_fill(encoder, [t for _, t in pending], allowed, cfg, rng, cfg.paradigm_swaps.generation_batch_size)
        retry = []
        for (index, t), fill in zip(pending, fills):
            attempts += 1
            a = t["anchor"]
            row = originals[a["source_id"]]
            replacement = tokenizer.convert_ids_to_tokens(fill.tolist())
            if replacement == row["words"][a["start"]:a["end"]]:
                identities += 1
                flat_new = int(torch.randint(int(ends[-1]), (1,), generator=cpu))
                o = int(torch.searchsorted(ends, torch.tensor(flat_new), right=True))
                f = flat_new - int(starts[o])
                a = {"source_id": sids[o], "start": f, "end": f + 1}
                token_anchors[index] = a
                ids, start = _template(originals[a["source_id"]], f, f + 1, mask_id)
                retry.append((index, {"ids": ids, "mask_start": start, "slots": 1, "anchor": a}))
                continue
            records[index] = _encode_words(tokenizer, row, a["start"], a["end"], replacement, task)
        pending = retry
    all_pools["PARADIGM_TOKEN"] = [records[i] for i in range(N)]
    generation.append({"arm": "PARADIGM_TOKEN", "constructed_sentences": N, "fill_draws": attempts, "identity_rejections": identities})

    donors = defaultdict(list)
    for row in originals.values():
        for w, y in zip(row["words"], row["gold"][task].tolist()):
            donors[y].append(w)
    lwtr, attempts, identities = [], 0, 0
    for a in token_anchors:
        row = originals[a["source_id"]]
        options = donors[int(row["gold"][task][a["start"]])]
        while True:
            attempts += 1
            word = options[int(torch.randint(len(options), (1,), generator=cpu))]
            if word != row["words"][a["start"]]:
                break
            identities += 1
        lwtr.append(_encode_words(tokenizer, row, a["start"], a["end"], [word], task))
    all_pools["LWTR_TOKEN"] = lwtr
    generation.append({"arm": "LWTR_TOKEN", "constructed_sentences": N, "fill_draws": attempts, "identity_rejections": identities})

    for arm, recs in all_pools.items():
        items = [(i, f) for i, r in enumerate(recs) for f in range(r["start"], r["end"])]
        select = torch.randperm(len(items), generator=torch.Generator().manual_seed(cfg.paradigm_swaps.seed))[:N]
        items = [items[i] for i in select.tolist()]
        torch.save({"records": recs, "items": items}, out / f"{arm}.pt")
        requested = defaultdict(list)
        for item, (i, f) in enumerate(items):
            requested[i].append((item, f))
        feature_rows, selected, offset = [], torch.empty(N, dtype=torch.long), 0
        for i, pairs in requested.items():
            r = recs[i]
            n = len(r["words"])
            feature_rows.append({**r, "focals": torch.arange(n)})
            for item, f in pairs:
                selected[item] = offset + f
            offset += n
        features = encode_words(encoder, feature_rows, cfg)[selected]
        labels = torch.tensor([recs[i]["label"] for i, _ in items])
        torch.save({"features": features, "y": labels}, out / f"{arm}_features.pt")
    write_csv(out / "generation_counts.csv", generation)
    return {"arms": len(all_pools), "count_per_arm": N}


def train(cfg, out):
    raw = load_pt(absolute(cfg.originals_dir) / "raw.pt")
    validation = load_pt(absolute(cfg.paradigm_swaps.validation))
    arms = list(cfg.paradigm_swaps.arms)
    aug = [load_pt(_root(cfg) / "generate" / f"{a}_features.pt") for a in arms]
    num_labels = len(LABELS[cfg.paradigm_swaps.task])
    return fit_readouts(raw, aug, validation, cfg, out, arms, num_labels, list(cfg.paradigm_swaps.seeds))


def test(cfg, out):
    cache = load_pt(absolute(cfg.evaluation_cache))
    arms = list(cfg.paradigm_swaps.arms)
    reuse_dir = absolute(cfg.matched_results) / "test" if cfg.paradigm_swaps.reuse_heads else None
    return evaluate_readout_dir(
        cfg, out, cache, arms, cfg.paradigm_swaps.task, list(cfg.paradigm_swaps.seeds),
        train_dir=_root(cfg) / "train", reuse_dir=reuse_dir,
        reuse_heads=list(cfg.paradigm_swaps.reuse_heads),
    )


def slices(cfg, out):
    ref = load_pt(absolute(cfg.language_checks_results) / "prepare" / "reference.pt")
    rows = []
    for seed in cfg.paradigm_swaps.seeds:
        for split, d in ref["datasets"].items():
            saved = load_pt(_root(cfg) / "test" / f"seed{seed}_{split}.pt")
            pred = predict_tokens(saved["logits"], None if d["space"] == "native" else ref["mapping"])
            gold, freq, heads = d["gold"], d["frequency"], saved["heads"]
            for defn, key in [("raw", "raw_category"), ("labels_at_least_10pct", "robust_category")]:
                group = torch.where(freq == 0, 0, torch.where(freq <= 7, 1, torch.where(d[key] == 2, 3, 2)))
                names = ["unseen", "rare_1_7", "frequent_unambiguous", "frequent_ambiguous"]
                c = grouped_counts(pred, gold, group, 4)
                for h, head in enumerate(heads):
                    for g, name in enumerate(names):
                        rows.append({"seed": seed, "arm": head, "dataset": d["dataset"], "definition": defn, "token_type": name, "small_slice": int(c["n"][g]) < 50, **slice_metrics(c, h, g, 0)})
    write_csv(out / "per_seed.csv", rows)
    write_csv(out / "summary.csv", paired_summary(rows, ["arm", "dataset", "definition", "token_type"], ["accuracy", "token_micro_f1", "accuracy_gain", "token_f1_gain"]))
    return {"rows": len(rows)}


def pairs(cfg, out):
    reference = load_pt(absolute(cfg.natural_pairs_predictions))
    cache = load_pt(absolute(cfg.evaluation_cache))["sets"]["id"]["data"]
    keys = rowkeys(cache["sentence"], cfg.encoder.max_length)
    wanted = rowkeys(reference["sentence"], cfg.encoder.max_length)
    indices = torch.searchsorted(keys, wanted)
    lookup = {}
    word = torch.tensor([lookup.setdefault(w, len(lookup)) for w in reference["forms"]])
    gold, sentence = reference["gold"], reference["sentence"]
    K = len(LABELS[cfg.paradigm_swaps.task])
    rows = []
    for seed in cfg.paradigm_swaps.seeds:
        saved = load_pt(_root(cfg) / "test" / f"seed{seed}_id.pt")
        pred = saved["logits"][indices].argmax(-1)
        for group, mask in [("all_labels_including_O", torch.ones(len(gold), dtype=torch.bool)), ("entity_vs_entity", gold != 0)]:
            for h, a in enumerate(saved["heads"]):
                rows.append({"seed": seed, "arm": a, "group": group, **pair_counts(word[mask], gold[mask], pred[mask, h], sentence[mask], K, len(lookup))})
    write_csv(out / "per_seed.csv", rows)
    write_csv(out / "summary.csv", paired_summary(rows, ["arm", "group"], ["word_macro_pair_accuracy"], baseline="baseline", baseline_key="arm"))
    return {"rows": len(rows)}


HANDLERS = {"generate": generate, "train": train, "test": test, "slices": slices, "pairs": pairs}
main = make_main(HANDLERS, _root)

if __name__ == "__main__":
    launch("lion.exp.paradigm_swaps", "paradigm_swaps", list(HANDLERS))
