"""Paradigm, frequency-tail, and ambiguity checks across tasks."""
import csv
import json
import math
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ..encoder import load_masked_encoder
from ..eval import f1_from_counts, grouped_counts, paired_summary, predict_tokens, rowkeys, slice_metrics
from ..io import absolute, launch, load_pt, make_main, read_csv, save_json, write_csv
from ..pools import mlm_vocab_mask
from ..runtime import autocast
from ..tasks import LABELS, SHARED_NER, ambiguity_categories, collect_metadata, shared_mapping, word_counts


def _root(cfg):
    return absolute(cfg.language_checks.results)


def _bins(f):
    return torch.bucketize(f, torch.tensor([0, 1, 3, 7, 15, 31]), right=False)


def _corr(x, y, rank=False):
    if len(x) < 2:
        return None, "fewer than 2 points"
    if rank:
        def ranks(v):
            _, inv, n = v.unique(sorted=True, return_inverse=True, return_counts=True)
            return (n.cumsum(0) - n.double() / 2)[inv]
        x, y = ranks(x), ranks(y)
    dx, dy = x - x.mean(), y - y.mean()
    den = float(dx.norm() * dy.norm())
    return (float(dx @ dy / den), None) if den > 0 else (None, "constant vector")


def _isotonic(y):
    blocks = []
    for i, value in enumerate(y.tolist()):
        blocks.append([i, i + 1, value, 1])
        while len(blocks) > 1 and blocks[-2][2] < blocks[-1][2]:
            right, left = blocks.pop(), blocks.pop()
            w = left[3] + right[3]
            blocks.append([left[0], right[1], (left[2] * left[3] + right[2] * right[3]) / w, w])
    fitted = torch.empty_like(y)
    for start, end, value, _ in blocks:
        fitted[start:end] = value
    return fitted


def prepare(cfg, output):
    cache = load_pt(absolute(cfg.evaluation_cache))
    training = load_pt(absolute(cfg.originals_dir) / "raw.pt")
    forms, tests, sources, rows = collect_metadata(cfg, cache, absolute(cfg.originals_dir), return_rows=True)
    vocab = {}
    train = torch.tensor([vocab.setdefault(w, len(vocab)) for w in forms])
    test_ids = {k: torch.tensor([vocab.setdefault(w, len(vocab)) for w in wlist]) for k, wlist in tests.items()}
    V, K = len(vocab), len(cache["labels"])
    counts = word_counts(train, training["y"], K, V)
    mapping = shared_mapping(cache["labels"])
    shared = torch.zeros(V, len(SHARED_NER), dtype=torch.long).scatter_add_(1, mapping[None].expand(V, -1), counts)
    frequency = counts.sum(-1)

    scorer = load_pt(absolute(cfg.natural_pairs_predictions))
    native_keys = rowkeys(cache["sets"]["id"]["data"]["sentence"], cfg.encoder.max_length)
    old_keys = rowkeys(scorer["sentence"], cfg.encoder.max_length)
    pos = torch.searchsorted(old_keys, native_keys)
    avail = (pos < len(old_keys)) & (old_keys[pos.clamp_max(len(old_keys) - 1)] == native_keys)
    A = torch.full((len(native_keys),), -1, dtype=torch.long)
    A[avail] = scorer["prediction"][pos[avail]]

    samples, datasets = [], {}
    rng = torch.Generator().manual_seed(cfg.language_checks.seed)
    for split, item in cache["sets"].items():
        target = item["target"]
        space = "native" if split == "id" else "shared"
        local_counts = counts if space == "native" else shared
        majority, fallback = local_counts.argmax(-1), int(local_counts.sum(0).argmax())
        word = test_ids[split]
        freq = frequency[word]
        raw, _ = ambiguity_categories(local_counts, 0.0)
        robust, _ = ambiguity_categories(local_counts, 0.1)
        raw, robust = raw[word], robust[word]
        fb = _bins(freq)
        stratum = fb * 4 + (raw == 2).long() * 2 + (robust == 2).long()
        groups = stratum.unique(sorted=True)
        size = min(cfg.language_checks.sample_per_test, len(word))
        quota = size // len(groups)
        selected = torch.cat([(stratum == g).nonzero().flatten()[torch.randperm(int((stratum == g).sum()), generator=rng)[:quota]] for g in groups])
        remaining = torch.ones(len(word), dtype=torch.bool)
        remaining[selected] = False
        extra = remaining.nonzero().flatten()
        selected = torch.cat((selected, extra[torch.randperm(len(extra), generator=rng)[:size - len(selected)]])).sort().values
        lengths = torch.tensor([len(r["words"]) for r in rows[split]])
        end = lengths.cumsum(0)
        start = end - lengths
        owner = torch.searchsorted(end, selected, right=True)
        gold = item["data"]["y"] if space == "native" else shared_mapping(LABELS[target])[item["data"]["y"]]
        for index, o in zip(selected.tolist(), owner.tolist()):
            r = rows[split][o]
            f = index - int(start[o])
            wid = torch.tensor(r["word_ids"])
            positions = (wid == f).nonzero().flatten()
            original = torch.tensor(r["ids"])
            lo, hi = int(positions[0]), int(positions[-1]) + 1
            samples.append({
                "sample_id": len(samples), "split": split, "dataset": target, "space": space,
                "token_index": index, "sentence_index": o, "focal": f, "word": tests[split][index],
                "frequency": int(freq[index]), "frequency_bin": int(fb[index]),
                "raw_ambiguous": bool(raw[index] == 2), "robust_ambiguous": bool(robust[index] == 2),
                "gold": int(gold[index]),
                "identity": int(majority[word[index]]) if frequency[word[index]] else fallback,
                "A_prediction": int(A[index]) if split == "id" else -1,
                "sentence": " ".join(r["words"]),
                "masked_sentence": " ".join(r["words"][:f] + ["[MASK]"] + r["words"][f + 1:]),
                "ids": torch.cat((original[:lo], torch.tensor([103]), original[hi:])),
                "mask_position": lo,
            })
        datasets[split] = {
            "dataset": target, "space": space, "word_ids": word, "frequency": freq,
            "raw_category": raw, "robust_category": robust, "gold": gold,
            "stratum": stratum, "selected": selected,
        }
    torch.save({
        "train_word": train, "forms": forms, "lookup": vocab, "counts": counts,
        "shared_counts": shared, "frequency": frequency, "mapping": mapping,
        "labels": cache["labels"], "datasets": datasets,
    }, output / "reference.pt")
    torch.save(samples, output / "sample.pt")
    write_csv(output / "token_sample.csv", [{k: v for k, v in r.items() if k != "ids"} for r in samples])
    save_json(output / "sources.json", {"metadata_sources": sources})
    return {"samples": len(samples)}


def _collate_masked(rows):
    width = max(len(r["ids"]) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, :len(r["ids"])] = r["ids"]
        attention[i, :len(r["ids"])] = True
    return ids, attention, torch.tensor([r["mask_position"] for r in rows]), [r["sample_id"] for r in rows]


def _metrics(pred, gold):
    pred, gold = torch.as_tensor(pred), torch.as_tensor(gold)
    correct = pred == gold
    tp = int((correct & (gold != 0)).sum())
    fp = int((~correct & (pred > 0)).sum())
    fn = int((~correct & (gold != 0)).sum())
    return {
        "n": len(gold),
        "accuracy": float(correct.double().mean()) if len(gold) else None,
        "non_O_micro_f1": f1_from_counts(tp, fp, fn) if len(gold) else None,
        "tp": tp, "fp": fp, "fn": fn, "abstentions": int((pred < 0).sum()),
    }


@torch.no_grad()
def paradigm(cfg, output):
    reference = load_pt(_root(cfg) / "prepare" / "reference.pt")
    sample = load_pt(_root(cfg) / "prepare" / "sample.pt")
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, local_files_only=True)
    encoder = load_masked_encoder(cfg)
    allowed, tokens = mlm_vocab_mask(tokenizer, "cpu", roundtrip=False)
    known = torch.tensor([reference["lookup"].get(t, -1) for t in tokens])
    voting = allowed & (known >= 0)
    voting &= reference["frequency"][known.clamp_min(0)] > 0
    labels_by_space = {
        space: counts.argmax(-1)[known.clamp_min(0)]
        for space, counts in [("native", reference["counts"]), ("shared", reference["shared_counts"])]
    }
    out = {}
    fh = (output / "mlm_top50.csv").open("w", newline="")
    writer = csv.DictWriter(fh, fieldnames=[
        "sample_id", "dataset", "rank", "filler", "whole_word_probability",
        "full_vocab_probability", "training_frequency", "majority_native", "majority_shared", "receives_vote",
    ])
    writer.writeheader()
    loader = DataLoader(sample, batch_size=cfg.language_checks.mlm_batch_size, collate_fn=_collate_masked, num_workers=cfg.runtime.workers)
    for ids, attention, positions, indices in loader:
        with autocast(cfg):
            logits = encoder(ids.to(cfg.runtime.device), attention.to(cfg.runtime.device), positions.to(cfg.runtime.device), mlm=True)["logits"].float().cpu()
        full = logits.softmax(-1)
        whole = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
        mass, whole_mass = whole[:, voting].sum(-1), full[:, allowed].sum(-1)
        top_p, top_ix = whole.topk(cfg.language_checks.top_k, -1)
        top_vote = voting[top_ix]
        top_mass = (top_p * top_vote).sum(-1)
        for space, K in [("native", len(reference["labels"])), ("shared", len(SHARED_NER))]:
            lab = labels_by_space[space]
            score = torch.zeros(len(ids), K).scatter_add_(1, lab[None].expand(len(ids), -1), whole * voting)
            top_score = torch.zeros(len(ids), K).scatter_add_(1, lab[top_ix], top_p * top_vote)
            score[mass > 0] /= mass[mass > 0, None]
            top_score[top_mass > 0] /= top_mass[top_mass > 0, None]
            pred, top_pred = score.argmax(-1), top_score.argmax(-1)
            pred[mass == 0], top_pred[top_mass == 0] = -1, -1
            for i, index in enumerate(indices):
                if sample[index]["space"] == space:
                    out[index] = {
                        "paradigm": int(pred[i]), "top50": int(top_pred[i]),
                        "vote_mass": float(mass[i]), "top50_vote_mass": float(top_mass[i]),
                        "top50_total_mass": float(top_p[i].sum()),
                        "whole_word_mass_of_full_vocab": float(whole_mass[i]),
                        "full_vocab_vote_mass": float(full[i, voting].sum()),
                        "most_likely_filler": tokens[int(top_ix[i, 0])],
                    }
        for i, index in enumerate(indices):
            for rank, (tok, p) in enumerate(zip(top_ix[i].tolist(), top_p[i].tolist()), 1):
                writer.writerow({
                    "sample_id": index, "dataset": sample[index]["dataset"], "rank": rank,
                    "filler": tokens[tok], "whole_word_probability": p, "full_vocab_probability": float(full[i, tok]),
                    "training_frequency": int(reference["frequency"][known[tok]]) if known[tok] >= 0 else 0,
                    "majority_native": int(labels_by_space["native"][tok]) if voting[tok] else "",
                    "majority_shared": int(labels_by_space["shared"][tok]) if voting[tok] else "",
                    "receives_vote": bool(voting[tok]),
                })
    fh.close()
    rows = [{k: v for k, v in r.items() if k != "ids"} | out[r["sample_id"]] for r in sample]
    write_csv(output / "token_predictions.csv", rows)

    tables, failures, confusions, examples, hypotheses = [], [], [], [], []
    rng = torch.Generator().manual_seed(cfg.language_checks.seed)
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        ds = [r for r in rows if r["dataset"] == dataset]
        gold = torch.tensor([r["gold"] for r in ds])
        p = torch.tensor([r["paradigm"] for r in ds])
        word = torch.tensor([r["identity"] for r in ds])
        names = reference["labels"] if ds[0]["space"] == "native" else SHARED_NER
        for definition, ambkey in [("raw", "raw_ambiguous"), ("labels_at_least_10pct", "robust_ambiguous")]:
            amb = torch.tensor([r[ambkey] for r in ds])
            err = p != gold
            fb = torch.tensor([r["frequency_bin"] for r in ds])
            unseen, unambig = fb == 0, (~amb) & (fb != 0)
            gaps = [(g, abs(float((p[(fb == g) & unambig] == gold[(fb == g) & unambig]).double().mean()
                                  - (word[(fb == g) & unambig] == gold[(fb == g) & unambig]).double().mean())))
                    for g in range(1, 7) if ((fb == g) & unambig).any()]
            frequent = next((v for g, v in gaps if g == 6), None)
            closest = frequent is not None and frequent <= min(v for _, v in gaps) + 1e-12
            unseen_gain = float(((p[unseen] == gold[unseen]).double() - (word[unseen] == gold[unseen]).double()).mean())
            amb_share = float(amb.double().mean())
            err_amb_share = float(amb[err].double().mean()) if err.any() else 0.0
            hypotheses.append({
                "dataset": dataset, "definition": definition, "unseen_accuracy_gain": unseen_gain,
                "unseen_beats_identity": unseen_gain > 0, "frequent_unambiguous_abs_accuracy_gap": frequent,
                "frequent_unambiguous_closest": closest, "ambiguous_share_sample": amb_share,
                "ambiguous_share_paradigm_errors": err_amb_share,
                "error_overrepresentation": err_amb_share > amb_share,
                "PASS": unseen_gain > 0 and closest and err_amb_share > amb_share,
            })
            for partition, groups in [
                ("all", [("all", torch.ones(len(ds), dtype=torch.bool))]),
                ("frequency", [(cfg.language_checks.frequency_names[g], fb == g) for g in range(7)]),
                ("ambiguity", [("unseen", unseen), ("seen_unambiguous", unambig), ("seen_ambiguous", amb)]),
            ]:
                for group, mask in groups:
                    for model, key in [("paradigm", "paradigm"), ("top50", "top50"), ("identity", "identity"), ("A", "A_prediction")]:
                        pred = torch.tensor([r[key] for r in ds])
                        selected = mask & (pred >= 0 if model == "A" else torch.ones(len(ds), dtype=torch.bool))
                        mkey = "top50_vote_mass" if model == "top50" else "vote_mass"
                        tables.append({
                            "dataset": dataset, "definition": definition, "partition": partition,
                            "group": group, "model": model, "sample_n": int(mask.sum()), "available_n": int(selected.sum()),
                            **_metrics(pred[selected], gold[selected]),
                            "mean_vote_mass": sum(ds[i][mkey] for i in selected.nonzero().flatten().tolist()) / int(selected.sum()) if selected.any() else None,
                        })
        for pright in (False, True):
            for wright in (False, True):
                mask = ((p == gold) == pright) & ((word == gold) == wright)
                indices = mask.nonzero().flatten()
                cell = f"paradigm_{'right' if pright else 'wrong'}__word_{'right' if wright else 'wrong'}"
                failures.append({"dataset": dataset, "cell": cell, "n": len(indices)})
                for model, pred in [("paradigm", p), ("identity", word)]:
                    for (g, z), count in zip(*torch.unique(torch.stack((gold[mask], pred[mask]), 1), dim=0, return_counts=True)):
                        confusions.append({"dataset": dataset, "cell": cell, "model": model, "gold": names[int(g)], "prediction": names[int(z)] if z >= 0 else "ABSTAIN", "n": int(count)})
                for i in indices[torch.randperm(len(indices), generator=rng)[:20]].tolist():
                    examples.append({**ds[i], "cell": cell, "gold_name": names[int(gold[i])]})
    write_csv(output / "metrics.csv", tables)
    write_csv(output / "failure_cells.csv", failures)
    write_csv(output / "confusions.csv", confusions)
    write_csv(output / "failure_examples.csv", examples)
    write_csv(output / "hypothesis_A.csv", hypotheses)
    return {"samples": len(rows)}


def tail(cfg, output):
    reference = load_pt(_root(cfg) / "prepare" / "reference.pt")
    rows, rates = [], []
    tfreq = reference["frequency"]
    singleton_types, N = int((tfreq == 1).sum()), int(tfreq.sum())
    for split, d in reference["datasets"].items():
        freq = d["frequency"]
        rates.append({
            "dataset": d["dataset"], "tokens": len(freq),
            "unseen_rate": float((freq == 0).double().mean()),
            "singleton_rate": float((freq == 1).double().mean()),
            "Good_Turing_N1": singleton_types, "training_N": N,
            "Good_Turing_missing_mass": singleton_types / N if split == "id" else None,
        })
    write_csv(output / "coverage.csv", rates)
    runs = [("matched", absolute(cfg.matched_results), [0, 1, 2, 3, 4]),
            ("size_grid", absolute(cfg.historical_results), [0, 1, 2])]
    for run, path, seeds in runs:
        for seed in seeds:
            for split, d in reference["datasets"].items():
                cached = load_pt(path / "test" / f"seed{seed}_{split}.pt")
                pred = predict_tokens(cached["logits"], None if d["space"] == "native" else reference["mapping"])
                gold, fb, heads = d["gold"], _bins(d["frequency"]), cached["heads"]
                base = list(heads).index("baseline")
                partitions = [
                    ("frequency", "none", fb, list(cfg.language_checks.frequency_names)),
                    ("tail_endpoints", "none", torch.where(d["frequency"] <= 1, 0, torch.where(d["frequency"] >= 32, 1, -1)), ["freq_0_1", "freq_32plus"]),
                    ("bands", "none", torch.where(d["frequency"] == 0, 0, torch.where(d["frequency"] <= 7, 1, 2)), ["unseen", "rare_1_7", "frequent_8plus"]),
                ]
                for definition, key in [("raw", "raw_category"), ("labels_at_least_10pct", "robust_category")]:
                    cat = d[key]
                    grp = torch.where(d["frequency"] == 0, 0, torch.where(d["frequency"] <= 7, torch.where(cat == 2, 2, 1), torch.where(cat == 2, 4, 3)))
                    partitions.append(("frequency_ambiguity", definition, grp, ["unseen", "rare_unambiguous", "rare_ambiguous", "frequent_unambiguous", "frequent_ambiguous"]))
                for partition, definition, grp, names in partitions:
                    for subset in ("all_tokens", "gold_entity_tokens"):
                        sel = grp if subset == "all_tokens" else torch.where(gold != 0, grp, -1)
                        c = grouped_counts(pred, gold, sel, len(names))
                        for h, head in enumerate(heads):
                            for g, name in enumerate(names):
                                rows.append({"run": run, "seed": seed, "arm": head, "dataset": d["dataset"], "partition": partition, "definition": definition, "subset": subset, "bin": name, **slice_metrics(c, h, g, base)})
    write_csv(output / "per_seed.csv", rows)
    summary = paired_summary(rows, ["run", "arm", "dataset", "partition", "definition", "subset", "bin"], ["accuracy", "token_micro_f1", "accuracy_gain", "token_f1_gain"])
    write_csv(output / "summary.csv", summary)
    fits, fit_rows, hyp = [], [], []
    groups = defaultdict(list)
    for r in summary:
        if r["arm"] != "baseline" and r["partition"] == "frequency":
            groups[r["run"], r["arm"], r["dataset"], r["subset"]].append(r)
    datasets = {v["dataset"]: v for v in reference["datasets"].values()}
    for key, values in groups.items():
        values.sort(key=lambda r: list(cfg.language_checks.frequency_names).index(r["bin"]))
        freq = datasets[key[2]]["frequency"]
        midpoints = [0.0, 1.0, 2.5, 5.5, 11.5, 23.5, float(freq[freq >= 32].double().mean())]
        for metric in ("accuracy_gain", "token_f1_gain"):
            avail = [r for r in values if r[metric + "_mean"] is not None]
            y = torch.tensor([r[metric + "_mean"] for r in avail], dtype=torch.double)
            fit = _isotonic(y)
            violations = int((y[1:] > y[:-1]).sum())
            fits.append({"run": key[0], "arm": key[1], "dataset": key[2], "subset": key[3], "metric": metric, "RMSE": float((y - fit).square().mean().sqrt()), "observed_adjacent_increases": violations, "non_monotone_observed": violations > 0})
            for r, obs, fitted in zip(avail, y.tolist(), fit.tolist()):
                fit_rows.append({"run": key[0], "arm": key[1], "dataset": key[2], "subset": key[3], "metric": metric, "bin": r["bin"], "frequency_representative": midpoints[list(cfg.language_checks.frequency_names).index(r["bin"])], "observed_gain": obs, "fitted_gain": fitted, "residual": obs - fitted})
    write_csv(output / "fits.csv", fits)
    write_csv(output / "fit_residuals.csv", fit_rows)
    for run, arm, dataset in sorted({(r["run"], r["arm"], r["dataset"]) for r in summary if r["arm"] != "baseline"}):
        for metric in ("accuracy_gain", "token_f1_gain"):
            by = {r["bin"]: r for r in summary if (r["run"], r["arm"], r["dataset"], r["partition"], r["subset"]) == (run, arm, dataset, "tail_endpoints", "all_tokens")}
            low, high = by["freq_0_1"][metric + "_mean"], by["freq_32plus"][metric + "_mean"]
            hyp.append({"run": run, "arm": arm, "dataset": dataset, "metric": metric, "gain_0_1": low, "gain_32plus": high, "tail_exceeds_head": low is not None and high is not None and low > high})
    write_csv(output / "hypothesis_B.csv", hyp)
    return {"rows": len(rows)}


def frequency(cfg, output):
    reference = load_pt(_root(cfg) / "prepare" / "reference.pt")
    raw = load_pt(absolute(cfg.originals_dir) / "raw.pt")
    word = reference["train_word"]
    V = int(word.max()) + 1
    n = reference["counts"][:V].sum(-1)
    feat = raw["features"][:, 0] if raw["features"].ndim == 3 else raw["features"]
    sums = torch.zeros(V, feat.shape[-1], dtype=torch.double)
    squares = torch.zeros(V, dtype=torch.double)
    for start in range(0, len(word), 4096):
        x = feat[start:start + 4096].double()
        w = word[start:start + 4096]
        sums.index_add_(0, w, x)
        squares.index_add_(0, w, x.square().sum(-1))
    dispersion = (squares / n - sums.div(n[:, None]).square().sum(-1)).clamp_min(0)
    fb = _bins(n)
    rows, correlations = [], []
    for space, counts in [("native", reference["counts"][:V]), ("shared", reference["shared_counts"][:V])]:
        for threshold in (0.0, 0.1):
            cats, _ = ambiguity_categories(counts, threshold)
            trim = counts.double() if threshold == 0 else counts.double() * (counts.double() >= threshold * n[:, None])
            p = trim / trim.sum(-1, keepdim=True)
            entropy = -torch.special.xlogy(p, p).sum(-1)
            defn = "raw" if threshold == 0 else "labels_at_least_10pct"
            for g in range(1, 7):
                mask = fb == g
                eligible = mask & (n >= 2)
                rows.append({"space": space, "definition": defn, "bin": cfg.language_checks.frequency_names[g], "types": int(mask.sum()), "ambiguous_share": float((cats[mask] == 2).double().mean()), "mean_label_entropy_nats": float(entropy[mask].mean()), "dispersion_eligible_types": int(eligible.sum()), "mean_within_word_squared_distance": float(dispersion[eligible].mean()) if eligible.any() else None})
            chosen = [r for r in rows if r["space"] == space and r["definition"] == defn]
            for metric in ("ambiguous_share", "mean_label_entropy_nats", "mean_within_word_squared_distance"):
                valid = [(i, r) for i, r in enumerate(chosen) if r[metric] is not None]
                x = torch.tensor([i for i, _ in valid], dtype=torch.double)
                y = torch.tensor([r[metric] for _, r in valid], dtype=torch.double)
                corr, reason = _corr(x, y, True)
                correlations.append({"space": space, "definition": defn, "metric": metric, "frequency_bin_Spearman": corr, "undefined_reason": reason, "strictly_nondecreasing_observed": bool((y[1:] >= y[:-1]).all())})
    write_csv(output / "training_frequency.csv", rows)
    write_csv(output / "frequency_trends.csv", correlations)
    return {"training_types": V}


def report(cfg, output):
    truth = lambda v: v is True or v == "True"
    verdict = lambda flags: "PASS" if all(flags) else "FAIL" if not any(flags) else "MIXED"
    a = read_csv(_root(cfg) / "paradigm" / "hypothesis_A.csv")
    b = read_csv(_root(cfg) / "tail" / "hypothesis_B.csv")
    summary = read_csv(_root(cfg) / "tail" / "summary.csv")
    rows = read_csv(_root(cfg) / "tail" / "per_seed.csv")
    trends = read_csv(_root(cfg) / "frequency" / "frequency_trends.csv")
    raw_a = [r for r in a if r["definition"] == "raw"]
    status_A = verdict([truth(r["PASS"]) for r in raw_a])
    decisions = {}
    outcomes_B = []
    for metric in ("accuracy_gain", "token_f1_gain"):
        arms = sorted({(r["run"], r["arm"]) for r in b})
        success = [sum(truth(r["tail_exceeds_head"]) for r in b if (r["run"], r["arm"], r["metric"]) == (run, arm, metric)) > len([r for r in b if (r["run"], r["arm"], r["metric"]) == (run, arm, metric)]) / 2 for run, arm in arms]
        outcomes_B.append(sum(success) > len(success) / 2)
        decisions[metric] = {"arms_passing_majority_targets": sum(success), "arms": len(success), "passes": outcomes_B[-1]}
    status_B = verdict(outcomes_B)
    trend_pass = all(r["frequency_bin_Spearman"] and float(r["frequency_bin_Spearman"]) > 0 for r in trends if r["space"] == "native")
    selected_arms = sorted({(r["run"], r["arm"]) for r in summary if (r["run"] == "matched" and "_FLIP" in r["arm"]) or (r["run"] == "size_grid" and r["arm"] in ("uniform", "lambda0.001", "lambda0.01", "greedy"))})
    datasets = sorted({r["dataset"] for r in summary})
    contrasts = []
    for run, arm in selected_arms:
        for dataset in datasets:
            for defn in ("raw", "labels_at_least_10pct"):
                for metric in ("accuracy_gain", "token_f1_gain"):
                    sel = [r for r in rows if (r["run"], r["arm"], r["dataset"], r["partition"], r["definition"], r["subset"]) == (run, arm, dataset, "frequency_ambiguity", defn, "all_tokens") and r["bin"] in ("frequent_ambiguous", "frequent_unambiguous")]
                    diff = []
                    for seed in sorted({r["seed"] for r in sel}):
                        one = {r["bin"]: r for r in sel if r["seed"] == seed}
                        if one["frequent_ambiguous"][metric] and one["frequent_unambiguous"][metric]:
                            diff.append(float(one["frequent_ambiguous"][metric]) - float(one["frequent_unambiguous"][metric]))
                    v = torch.tensor(diff, dtype=torch.double)
                    contrasts.append({"run": run, "arm": arm, "dataset": dataset, "definition": defn, "metric": metric, "ambiguous_minus_unambiguous_gain": float(v.mean()) if len(v) else None, "ambiguous_gain_larger": bool(v.mean() > 0) if len(v) else None})
    counts_C = []
    for defn in ("raw", "labels_at_least_10pct"):
        for metric in ("accuracy_gain", "token_f1_gain"):
            sel = [r for r in contrasts if r["definition"] == defn and r["metric"] == metric]
            cnt = sum(r["ambiguous_gain_larger"] is True for r in sel)
            counts_C.append({"definition": defn, "metric": metric, "comparisons": len(sel), "ambiguous_better": cnt, "passes_majority": cnt > len(sel) / 2})
    context_pass = all(r["passes_majority"] for r in counts_C)
    mention_bands = []
    for dataset in datasets:
        for metric in ("accuracy_gain", "token_f1_gain"):
            sel = [r for r in summary if (r["run"], r["arm"], r["dataset"], r["partition"], r["subset"]) == ("matched", "MENTION", dataset, "bands", "all_tokens") and r[metric + "_mean"]]
            winner = max(sel, key=lambda r: float(r[metric + "_mean"]))
            mention_bands.append({"dataset": dataset, "metric": metric, "best_band": winner["bin"], "best_gain": float(winner[metric + "_mean"]), "best_is_unseen_or_rare": winner["bin"] != "frequent_8plus"})
    mention_pass = sum(r["best_is_unseen_or_rare"] for r in mention_bands if r["metric"] == "token_f1_gain") > len(datasets) / 2
    status_C = verdict([trend_pass, context_pass, mention_pass])
    write_csv(output / "hypothesis_C_contrasts.csv", contrasts)
    write_csv(output / "hypothesis_C_counts.csv", counts_C)
    write_csv(output / "MENTION_bands.csv", mention_bands)
    save_json(output / "decisions.json", {"A": status_A, "B": status_B, "C": status_C, "B_details": decisions})
    (output / "RESULTS.md").write_text(f"H_A: {status_A}\nH_B: {status_B}\nH_C: {status_C}\n")
    return {"A": status_A, "B": status_B, "C": status_C}


HANDLERS = {"prepare": prepare, "frequency": frequency, "tail": tail, "paradigm": paradigm, "report": report}
main = make_main(HANDLERS, _root)

if __name__ == "__main__":
    launch("lion.exp.language_checks", "language_checks", list(HANDLERS))
