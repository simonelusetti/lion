"""Classification, span/transfer, geometry/ranking, and exact KL evaluation primitives."""
from collections import defaultdict
import math

import torch

from .io import load_pt, read_csv, write_csv
from .labels import LABELS, NER, SHARED, bio, shared_label


# ---------------------------------------------------------------------------
# Token & sequence classification metrics
# ---------------------------------------------------------------------------

def metric_vectors(logits, target, num_labels):
    """Vectorized [N, H, K] token classification metrics across H heads."""
    n, conditions, _ = logits.shape
    prediction = logits.argmax(-1)
    offsets = torch.arange(conditions)[None] * num_labels * num_labels
    cells = target[:, None] * num_labels + prediction + offsets
    confusion = torch.bincount(cells.flatten(), minlength=conditions * num_labels * num_labels)
    confusion = confusion.reshape(conditions, num_labels, num_labels).float()
    correct = confusion.diagonal(dim1=-2, dim2=-1)
    wanted, predicted = confusion.sum(-1), confusion.sum(-2)
    ce = -logits.log_softmax(-1).gather(-1, target[:, None, None].expand(-1, conditions, 1)).squeeze(-1).mean(0)
    return {
        "accuracy": correct.sum(-1) / n,
        "macro_f1": (2 * correct / (wanted + predicted).clamp_min(1)).mean(-1),
        "balanced_accuracy": (correct / wanted.clamp_min(1)).mean(-1),
        "cross_entropy": ce,
    }


def predict_tokens(logits, mapping=None, batch_size=8192):
    """Argmax [N, H, K] logits, optionally summing probabilities into shared classes first."""
    out = torch.empty(logits.shape[:2], dtype=torch.long)
    width = int(mapping.max()) + 1 if mapping is not None else None
    for start in range(0, len(logits), batch_size):
        chunk = logits[start:start + batch_size]
        if mapping is None:
            out[start:start + batch_size] = chunk.argmax(-1)
        else:
            probs = chunk.softmax(-1)
            projected = torch.zeros(*chunk.shape[:2], width, dtype=probs.dtype)
            projected.scatter_add_(-1, mapping[None, None].expand_as(probs), probs)
            out[start:start + batch_size] = projected.argmax(-1)
    return out


def f1_from_counts(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def grouped_counts(pred, gold, groups, num_groups, outside=0):
    valid = groups >= 0
    pred, gold, groups = pred[valid], gold[valid], groups[valid]
    heads = pred.shape[1]
    keys = groups[:, None] + torch.arange(heads)[None] * num_groups
    correct = pred == gold[:, None]

    def count(mask):
        return torch.bincount(keys[mask], minlength=heads * num_groups).reshape(heads, num_groups)

    non_o = gold[:, None] != outside
    return {
        "n": torch.bincount(groups, minlength=num_groups),
        "entity_n": torch.bincount(groups[gold != outside], minlength=num_groups),
        "correct": count(correct),
        "tp": count(correct & non_o),
        "fp": count(~correct & (pred != outside)),
        "fn": count(~correct & non_o),
    }


def slice_metrics(counts, head, group, baseline=0):
    n = int(counts["n"][group])
    v = {k: int(counts[k][head, group]) for k in ("tp", "fp", "fn")}
    b = {k: int(counts[k][baseline, group]) for k in ("tp", "fp", "fn")}
    return {
        "n": n,
        "accuracy": float(counts["correct"][head, group] / n) if n else None,
        "accuracy_gain": float((counts["correct"][head, group] - counts["correct"][baseline, group]) / n) if n else None,
        "token_micro_f1": f1_from_counts(**v) if n else None,
        "token_f1_gain": f1_from_counts(**v) - f1_from_counts(**b) if n else None,
        **v, **{f"baseline_{k}": t for k, t in b.items()},
    }


def pair_counts(word, gold, pred, sentence, num_classes, num_types):
    def cross(count):
        return (count.sum(-1).square() - count.square().sum(-1)) // 2

    n = torch.bincount(word * num_classes + gold, minlength=num_types * num_classes).reshape(num_types, num_classes)
    correct = gold == pred
    c = torch.bincount((word * num_classes + gold)[correct], minlength=num_types * num_classes).reshape(num_types, num_classes)
    eligible, both = cross(n), cross(c)
    keys, group = torch.unique(torch.stack((word, sentence), 1), dim=0, return_inverse=True)
    sn = torch.bincount(group * num_classes + gold, minlength=len(keys) * num_classes).reshape(-1, num_classes)
    sc = torch.bincount((group * num_classes + gold)[correct], minlength=len(keys) * num_classes).reshape(-1, num_classes)
    eligible.scatter_add_(0, keys[:, 0], -cross(sn))
    both.scatter_add_(0, keys[:, 0], -cross(sc))
    joint = torch.bincount((word * num_classes + pred) * num_classes + gold,
                           minlength=num_types * num_classes * num_classes).reshape(num_types, num_classes, num_classes)
    same_prediction = cross(joint).sum(-1)
    sj = torch.bincount((group * num_classes + pred) * num_classes + gold,
                        minlength=len(keys) * num_classes * num_classes).reshape(len(keys), num_classes, num_classes)
    same_prediction.scatter_add_(0, keys[:, 0], -cross(sj).sum(-1))
    supported = eligible > 0
    return {
        "eligible_unordered_pairs": int(eligible.sum()),
        "both_correct_pairs": int(both.sum()),
        "pair_accuracy": float(both.sum() / eligible.sum()) if supported.any() else None,
        "prediction_differs_rate": float(1 - same_prediction.sum() / eligible.sum()) if supported.any() else None,
        "ambiguous_word_types": int(supported.sum()),
        "word_macro_pair_accuracy": float((both[supported].double() / eligible[supported]).mean()) if supported.any() else None,
    }


def rowkeys(sentence, max_length):
    position = torch.arange(len(sentence))
    begins = torch.ones(len(sentence), dtype=torch.bool)
    begins[1:] = sentence[1:] != sentence[:-1]
    offset = torch.where(begins, position, 0).cummax(0).values
    return sentence * (max_length + 1) + position - offset


def span_counts(predictions, gold, sentence, source_labels, target_labels, shared=False):
    def types(labels):
        if shared:
            return [shared_label(label) for label in labels]
        return [label[2:] if label.startswith(("B-", "I-")) else label for label in labels]

    source_types, target_types = types(source_labels), types(target_labels)
    vocabulary = {name: i + 1 for i, name in enumerate(sorted(set(source_types + target_types) - {"O"}))}
    vocabulary["O"] = 0
    source_type = torch.tensor([vocabulary[name] for name in source_types])
    target_type = torch.tensor([vocabulary[name] for name in target_types])
    ids = torch.cat((source_type[predictions], target_type[gold, None]), dim=1)
    begins = torch.cat((
        torch.tensor([label.startswith("B-") for label in source_labels])[predictions],
        torch.tensor([label.startswith("B-") for label in target_labels])[gold, None],
    ), dim=1)
    sentence_start = torch.ones(len(ids), dtype=torch.bool)
    sentence_start[1:] = sentence[1:] != sentence[:-1]
    begins |= sentence_start[:, None]
    begins[1:] |= ids[1:] != ids[:-1]
    begins &= ids != 0
    ends = torch.ones_like(begins)
    ends[:-1] = begins[1:] | (ids[:-1] != ids[1:]) | sentence_start[1:, None]
    ends &= ids != 0
    token = torch.arange(len(ids))[:, None]
    start = torch.where(begins, token, -1).cummax(dim=0).values
    matches = ends[:, :-1] & ends[:, -1:] & (ids[:, :-1] == ids[:, -1:]) & (start[:, :-1] == start[:, -1:])
    counts = ends.sum(0)
    return matches.sum(0), counts[:-1], counts[-1]


def span_scores(predictions, gold, sentence, source_labels, target_labels, shared=False):
    correct, predicted, expected = span_counts(predictions, gold, sentence, source_labels, target_labels, shared=shared)
    return 2 * correct.double() / (predicted + expected).clamp_min(1)


def evaluate_readouts(logits, data, source, target, source_labels, space):
    gold = data["y"]
    values = {}
    if space == "shared_ner":
        target_labels = LABELS[target]
        values["span_f1"] = span_scores(logits.argmax(-1), gold, data["sentence"], source_labels, target_labels, shared=True)
        mapping = torch.tensor([SHARED.index(shared_label(label)) for label in source_labels])
        probabilities = logits.softmax(-1)
        projected = probabilities.new_zeros(*logits.shape[:2], len(SHARED))
        projected.scatter_add_(-1, mapping[None, None].expand_as(probabilities), probabilities)
        logits = projected.clamp_min(torch.finfo(projected.dtype).tiny).log()
        labels = SHARED
        gold = torch.tensor([SHARED.index(shared_label(label)) for label in target_labels])[gold]
        pred = logits.argmax(-1)
        offsets = torch.arange(pred.shape[1])[None] * len(labels)
        cells = pred + offsets
        correct = torch.bincount(cells[pred == gold[:, None]], minlength=pred.shape[1] * len(labels)).view(-1, len(labels))
        denom = torch.bincount(gold, minlength=len(labels)) + torch.bincount(cells.flatten(), minlength=pred.shape[1] * len(labels)).view(-1, len(labels))
        values["entity_macro_f1"] = (2 * correct[:, 1:] / denom[:, 1:].clamp_min(1)).mean(-1)
    else:
        labels = source_labels
        if source in (*NER, "conll2000"):
            values["span_f1"] = span_scores(logits.argmax(-1), gold, data["sentence"], labels, labels)
    values.update(metric_vectors(logits, gold, len(labels)))
    return values


def scores(logits, targets, counts, labels, dataset):
    from seqeval.metrics import f1_score as seqeval_span_f1
    from sklearn.metrics import classification_report, f1_score
    prediction = logits.argmax(-1)
    report = classification_report(targets.tolist(), prediction.tolist(),
                                   labels=list(range(len(labels))), target_names=labels,
                                   output_dict=True, zero_division=0)
    result = {
        "accuracy": float((prediction == targets).float().mean()),
        "macro_f1": report["macro avg"]["f1-score"],
        "cross_entropy": float(torch.nn.functional.cross_entropy(logits.float(), targets)),
        "per_class": report,
    }
    if "O" in labels:
        outside = labels.index("O")
        result["entity_f1"] = float(f1_score((targets != outside).tolist(), (prediction != outside).tolist(), zero_division=0))
    is_bio = any(label.startswith(("B-", "I-")) for label in labels)
    if is_bio or dataset == "fewnerd":
        gold = [[labels[i] for i in row] for row in targets.split(counts)]
        pred = [[labels[i] for i in row] for row in prediction.split(counts)]
        if not is_bio:
            gold, pred = list(map(bio, gold)), list(map(bio, pred))
        result["span_f1"] = float(seqeval_span_f1(gold, pred, zero_division=0))
    return result


def transfer_scores(logits, targets, counts, source_labels, target_labels):
    from seqeval.metrics import f1_score as seqeval_span_f1
    from sklearn.metrics import f1_score
    source = torch.tensor([SHARED.index(shared_label(tag)) for tag in source_labels])
    target = torch.tensor([SHARED.index(shared_label(tag)) for tag in target_labels])
    pred, gold = source[logits.argmax(-1)], target[targets]

    def spans(sequence, names):
        tags = [names[int(index)] for index in sequence]
        if any(tag.startswith(("B-", "I-")) for tag in names):
            return [tag[:2] + shared_label(tag) if shared_label(tag) != "O" else "O" for tag in tags]
        return bio([shared_label(tag) for tag in tags])

    gold_spans = [spans(row, target_labels) for row in targets.split(counts)]
    pred_spans = [spans(row, source_labels) for row in logits.argmax(-1).split(counts)]
    return {
        "accuracy": float((pred == gold).float().mean()),
        "macro_f1": float(f1_score(gold, pred, labels=range(4), average="macro", zero_division=0)),
        "entity_macro_f1": float(f1_score(gold, pred, labels=[1, 2, 3], average="macro", zero_division=0)),
        "span_f1": float(seqeval_span_f1(gold_spans, pred_spans, zero_division=0)),
    }


def evaluate_cached_spans(evaluation_cache, seeds, output, logits_root):
    from seqeval.metrics import classification_report
    cache = load_pt(evaluation_cache)
    labels = cache["labels"]
    records, per_label = [], []
    for seed in seeds:
        for split, item in cache["sets"].items():
            if split == "validation":
                continue
            saved = load_pt(logits_root / f"seed{seed}_{split}.pt")
            gold, sentence = item["data"]["y"], item["data"]["sentence"]
            _, counts = torch.unique_consecutive(sentence, return_counts=True)
            target = item["target"]
            for space in (["native", "shared_ner"] if split == "id" else ["shared_ner"]):
                def tags(sequence, names):
                    seq = [names[int(i)] for i in sequence]
                    if space == "shared_ner":
                        seq = [("B-" if t.startswith("B-") else "I-" if t.startswith("I-") else "") + shared_label(t)
                               if shared_label(t) != "O" else "O" for t in seq]
                    return seq if any(t.startswith(("B-", "I-")) for t in seq) else bio(seq)
                target_names = labels if space == "native" else LABELS[target]
                truth = [tags(part, target_names) for part in gold.split(counts.tolist())]
                for h, name in enumerate(saved["heads"]):
                    predictions = saved["logits"][:, h].argmax(-1)
                    guess = [tags(part, labels) for part in predictions.split(counts.tolist())]
                    report = classification_report(truth, guess, output_dict=True, zero_division=0)
                    micro = report["micro avg"]
                    records.append({"seed": seed, "head": name, "target": target, "space": space,
                                    "span_f1": micro["f1-score"], "precision": micro["precision"], "recall": micro["recall"]})
                    for label, value in report.items():
                        per_label.append({"seed": seed, "head": name, "target": target, "space": space, "label": label, **value})
    summary = []
    for target, space in sorted({(r["target"], r["space"]) for r in records}):
        for name in dict.fromkeys(r["head"] for r in records):
            selected = [r for r in records if (r["target"], r["space"], r["head"]) == (target, space, name)]
            vals = torch.tensor([r["span_f1"] for r in selected])
            delta = torch.tensor([
                r["span_f1"] - next(b["span_f1"] for b in records if (b["seed"], b["target"], b["space"], b["head"]) == (r["seed"], target, space, "baseline"))
                for r in selected
            ])
            summary.append({
                "head": name, "target": target, "space": space,
                "mean_span_f1": float(vals.mean()), "seed_sd": float(vals.std()),
                "paired_delta_vs_baseline": float(delta.mean()), "paired_delta_seed_sd": float(delta.std()),
            })
    label_summary = []
    for name, target, space, label in sorted({(r["head"], r["target"], r["space"], r["label"]) for r in per_label}):
        selected = [r for r in per_label if (r["head"], r["target"], r["space"], r["label"]) == (name, target, space, label)]
        values = torch.tensor([r["f1-score"] for r in selected])
        label_summary.append({
            "head": name, "target": target, "space": space, "label": label,
            "mean_f1": float(values.mean()), "seed_sd": float(values.std()) if len(values) > 1 else None, "seeds": len(values),
        })
    write_csv(output / "seqeval_per_seed.csv", records)
    write_csv(output / "per_label_per_seed.csv", per_label)
    write_csv(output / "per_label_summary.csv", label_summary)
    write_csv(output / "seqeval_summary.csv", summary)
    return {"evaluations": len(records)}


def write_span_pairs(output):
    rows = read_csv(output / "seqeval_per_seed.csv")
    summary = []
    for target, space, head in sorted({(r["target"], r["space"], r["head"]) for r in rows}):
        selected = [r for r in rows if (r["target"], r["space"], r["head"]) == (target, space, head)]
        for metric in ("span_f1", "precision", "recall"):
            score = torch.tensor([float(r[metric]) for r in selected], dtype=torch.double)
            delta = torch.tensor([
                float(r[metric]) - float(next(b[metric] for b in rows if (b["seed"], b["target"], b["space"], b["head"]) == (r["seed"], target, space, "baseline")))
                for r in selected
            ], dtype=torch.double)
            summary.append({
                "target": target, "space": space, "head": head, "metric": metric, "seeds": len(score),
                "mean": float(score.mean()), "seed_sd": float(score.std()),
                "paired_mean": float(delta.mean()), "paired_sd": float(delta.std()),
                "paired_se": float(delta.std() / math.sqrt(len(delta))),
            })
    write_csv(output / "paired_summary.csv", summary)


def summarize_gains(rows, keys, metrics):
    groups, result = defaultdict(list), []
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    for key, values in groups.items():
        row = dict(zip(keys, key))
        row["seeds"] = len(values)
        row["n"] = sum(r["n"] for r in values) / len(values)
        for metric in metrics:
            x = torch.tensor([r[metric] for r in values if r[metric] is not None], dtype=torch.double)
            row[metric + "_mean"] = float(x.mean()) if len(x) else None
            row[metric + "_se"] = float(x.std() / math.sqrt(len(x))) if len(x) > 1 else None
        result.append(row)
    return result


def evaluate_readout_checkpoints(cfg, output, train_dir, arms, evaluation_cache, seeds, baseline_dir=None):
    from .taggers.ensemble import IndependentReadouts
    from .pools import predict_readouts
    cache = load_pt(evaluation_cache)
    K = len(cache["labels"])
    names = list(arms)
    for seed in seeds:
        saved = load_pt(train_dir / f"seed{seed}/model.pt")
        model = IndependentReadouts(cfg.tagger, saved.get("dimension", 768), K, len(arms)).to(cfg.runtime.device)
        model.load_state_dict(saved["state"])
        model.eval()
        for split, item in cache["sets"].items():
            if split == "validation":
                continue
            data = item["data"]
            logits = predict_readouts(model, data, cfg)
            if baseline_dir is not None:
                old = load_pt(baseline_dir / f"seed{seed}_{split}.pt")
                if not torch.equal(old["gold"], data["y"]) or not torch.equal(old["sentence"], data["sentence"]):
                    raise ValueError("Reused baseline logits do not align with raw test data")
                i = list(old["heads"]).index("baseline")
                logits = torch.cat((old["logits"][:, i:i + 1], logits), 1)
                names = ["baseline", *arms]
            torch.save({"logits": logits, "gold": data["y"], "sentence": data["sentence"], "heads": names},
                       output / f"seed{seed}_{split}.pt")
    evaluate_cached_spans(evaluation_cache, seeds, output, output)
    write_span_pairs(output)
    return {"heads": len(names), "seeds": len(seeds)}


# ---------------------------------------------------------------------------
# Representation geometry, ranking & lexical-semantics benchmark metrics
# ---------------------------------------------------------------------------

def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def pair_scores(x, a, b, center=None):
    norm = torch.nn.functional.normalize(x if center is None else x - center, dim=-1)
    result = []
    for start in range(0, len(a), 8192):
        ia = a[start:start + 8192].to(x.device)
        ib = b[start:start + 8192].to(x.device)
        result.append((norm[ia] * norm[ib]).sum(-1).cpu())
    return torch.cat(result)


def auc(scores, labels):
    """Exact tie-aware midrank binary AUROC."""
    labels = labels.bool()
    positive, negative = labels.sum(), (~labels).sum()
    if positive == 0 or negative == 0:
        return float("nan")
    order = scores.argsort(stable=True)
    _, inverse, counts = torch.unique_consecutive(scores[order], return_inverse=True, return_counts=True)
    ranks = (counts.cumsum(0).float() - (counts.float() - 1) / 2)[inverse]
    return float((ranks[labels[order]].sum() - positive * (positive + 1) / 2) / (positive * negative))


def spearman(a, b):
    def _ranks(x):
        order = x.argsort(stable=True)
        _, inverse, counts = torch.unique_consecutive(x[order], return_inverse=True, return_counts=True)
        mid = counts.cumsum(0).float() - (counts.float() - 1) / 2
        result = torch.empty_like(x, dtype=torch.float32)
        result[order] = mid[inverse]
        return result
    x, y = _ranks(a), _ranks(b)
    x, y = x - x.mean(), y - y.mean()
    denom = x.square().sum().sqrt() * y.square().sum().sqrt()
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


def rankrows(x):
    sorted_x, order = x.sort(dim=-1, stable=True)
    n = x.shape[-1]
    index = torch.arange(n, device=x.device).expand_as(order)
    first = torch.cat([torch.ones_like(sorted_x[:, :1], dtype=torch.bool), sorted_x[:, 1:] != sorted_x[:, :-1]], 1)
    last = torch.cat([sorted_x[:, :-1] != sorted_x[:, 1:], torch.ones_like(sorted_x[:, :1], dtype=torch.bool)], 1)
    begin = torch.where(first, index, 0).cummax(-1).values
    end = torch.where(last, index, n - 1).flip(-1).cummin(-1).values.flip(-1)
    result = torch.empty_like(x)
    result.scatter_(1, order, (begin + end).float() / 2)
    return result


def bootstrap_rho(a, b, resamples=500, seed=0):
    n = len(a)
    idx = torch.randint(n, (resamples, n), generator=torch.Generator().manual_seed(seed))
    values = []
    for start in range(0, len(idx), 50):
        ix = idx[start:start + 50].to(a.device)
        x, y = rankrows(a[ix]), rankrows(b[ix])
        x -= x.mean(-1, keepdim=True)
        y -= y.mean(-1, keepdim=True)
        values.append(((x * y).sum(-1) / (x.square().sum(-1) * y.square().sum(-1)).sqrt()).cpu())
    finite = torch.cat(values)
    finite = finite[finite.isfinite()]
    ci = torch.quantile(finite, torch.tensor([0.025, 0.975])) if len(finite) else torch.tensor([float("nan")] * 2)
    return float(ci[0]), float(ci[1])


def factorial_layout(pairs, held=False):
    pairs = [p for p in pairs if not held or p["held"]]
    cells = defaultdict(set)
    for p in pairs:
        cells[p["target"]].add(p["cell"])
    words = sorted(w for w, values in cells.items() if len(values) == 4)
    wi = {w: i for i, w in enumerate(words)}
    ci = {"SL": 0, "PS": 1, "SYN": 2, "CL": 3}
    pairs = [p for p in pairs if p["target"] in wi]
    group = torch.tensor([wi[p["target"]] * 4 + ci[p["cell"]] for p in pairs], dtype=torch.long)
    return {
        "pairs": pairs, "words": words,
        "a": torch.tensor([p["a"] for p in pairs], dtype=torch.long),
        "b": torch.tensor([p["b"] for p in pairs], dtype=torch.long),
        "group": group, "counts": torch.bincount(group, minlength=4 * len(words)).float(),
    }


def rlex(means):
    a, b = means[..., 1] - means[..., 2], means[..., 0] - means[..., 3]
    return torch.where(b.abs() > 1e-8, a / b, torch.full_like(a, float("nan")))


def factorial_metric(pair_sims, description, *, bootstrap=500, seed=0):
    if not description["words"]:
        return {"words": 0, "Rlex": float("nan")}
    values = torch.zeros(4 * len(description["words"])).index_add_(0, description["group"], pair_sims) / description["counts"]
    values = values.reshape(-1, 4)
    mean = values.mean(0)
    indices = torch.randint(len(values), (bootstrap, len(values)), generator=torch.Generator().manual_seed(seed))
    boot = rlex(values[indices].mean(1))
    finite = boot[boot.isfinite()]
    ci = torch.quantile(finite, torch.tensor([0.025, 0.975])) if len(finite) else torch.tensor([float("nan")] * 2)
    return {
        **{k: float(v) for k, v in zip(("SL", "PS", "SYN", "CL"), mean)},
        "PS_minus_SYN": float(mean[1] - mean[2]), "SL_minus_CL": float(mean[0] - mean[3]),
        "Rlex": float(rlex(mean)), "CI_low": float(ci[0]), "CI_high": float(ci[1]),
        "words": len(values), "pairs": len(pair_sims),
    }


def swords_metrics(pair_sims, items):
    binary = torch.tensor([p["binary"] for p in items])
    gold = torch.tensor([p["score"] for p in items])
    select = binary >= 0
    groups = defaultdict(list)
    for i, p in enumerate(items):
        groups[p["target"]].append(i)
    rhos, rank = [], []
    for ids in groups.values():
        ix = torch.tensor(ids)
        s, y, b = pair_sims[ix], gold[ix], binary[ix]
        good, bad = s[b == 1], s[b == 0]
        if len(good) and len(bad):
            rank.append(float(((good[:, None] > bad[None]).float() + 0.5 * (good[:, None] == bad[None])).mean()))
        if len(ix) >= 3:
            value = spearman(s, y)
            if math.isfinite(value):
                rhos.append(value)
    return {
        "scored_candidates": len(pair_sims), "binary_candidates": int(select.sum()), "targets": len(groups),
        "AUROC": auc(pair_sims[select], binary[select]),
        "paired_rank_accuracy": sum(rank) / len(rank) if rank else float("nan"),
        "paired_rank_target_SE": float(torch.tensor(rank).std() / len(rank)**0.5) if len(rank) > 1 else float("nan"),
        "Spearman_target_mean": sum(rhos) / len(rhos) if rhos else float("nan"),
        "Spearman_target_SE": float(torch.tensor(rhos).std() / len(rhos)**0.5) if len(rhos) > 1 else float("nan"),
        "Spearman_valid_targets": len(rhos),
    }


def scws_metrics(pair_sims, items, *, bootstrap=500, seed=0):
    gold = torch.tensor([p["rating"] for p in items])
    same = torch.tensor([p["same_word"] for p in items])
    ci = bootstrap_rho(pair_sims, gold, resamples=bootstrap, seed=seed)
    diff, rating = pair_sims[~same], gold[~same]
    nearest = (gold[same, None] - rating[None]).abs().argsort(dim=-1, stable=True)[:, :20]
    residual = pair_sims[same] - diff[nearest].mean(-1)
    return {
        "pairs": len(items), "same_word_pairs": int(same.sum()), "different_word_pairs": int((~same).sum()),
        "Spearman": spearman(pair_sims, gold), "CI_low": ci[0], "CI_high": ci[1],
        "same_word_Spearman": spearman(pair_sims[same], gold[same]),
        "different_word_Spearman": spearman(diff, rating),
        "spelling_inflation_gap": float(residual.mean()),
        "inflation_row_SE": float(residual.std() / len(residual)**0.5),
    }


def silhouette(x, y, limit=1500, seed=0):
    if len(x) > limit:
        ix = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:limit]
        x, y = x[ix], y[ix]
    z = torch.nn.functional.normalize(x, dim=-1)
    distance = (1 - z @ z.T).clamp_min(0)
    distance.fill_diagonal_(0)
    classes = y.unique()
    if len(classes) < 2:
        return float("nan"), len(x)
    intra = torch.empty(len(y), device=x.device)
    outside = []
    singleton = torch.zeros(len(y), dtype=torch.bool, device=x.device)
    for label in classes:
        selected = (y == label).to(x.device)
        n = int(selected.sum())
        mean = distance[:, selected].sum(-1) / n
        intra[selected] = distance[selected][:, selected].sum(-1) / max(1, n - 1)
        singleton[selected] = n == 1
        mean[selected] = float("inf")
        outside.append(mean)
    b = torch.stack(outside).min(0).values
    s = (b - intra) / torch.maximum(b, intra).clamp_min(1e-20)
    s[singleton] = 0
    return float(s.mean()), len(x)


def coarse_word(x, items, cfg, *, seed=42, linear_result=None):
    from .taggers import linear
    labels = torch.tensor([p["label"] for p in items])
    assignment = linear.folds(labels, cfg.evaluation.folds, seed)
    z = torch.nn.functional.normalize(x, dim=-1)
    sums, sizes = [], []
    for label in labels.unique():
        chosen = labels == label
        sums.append(z[chosen].sum(0))
        sizes.append(int(chosen.sum()))
    counts = torch.tensor(sizes, device=x.device)
    sums = torch.stack(sums)
    wn = (sums.square().sum(-1) - counts).sum()
    wd = (counts * (counts - 1)).sum()
    tn = z.sum(0).square().sum() - len(z)
    td = len(z) * (len(z) - 1)
    sl = float(wn / wd) if wd else float("nan")
    ps = float((tn - wn) / (td - wd)) if td > wd else float("nan")
    pred1 = linear.nearest_neighbor(x, labels, assignment)
    if linear_result is None:
        fit = linear.fit(x, labels, 1.0, cfg, seed=cfg.seed, assignment=assignment)
        prediction = linear.predict(fit, x, assignment)
        linear_result = {
            "linear_accuracy": float((prediction == labels).float().mean()),
            "gradient_max": fit["gradient_max"],
            "converged_gradient": fit["converged_gradient"],
            "iterations": fit["iterations"],
        }
    sil, n = silhouette(x, labels, cfg.evaluation.silhouette_per_word, seed)
    return {
        "instances": len(x), "senses": len(labels.unique()),
        "minimum_sense_count": int(torch.bincount(labels).min()),
        "SL": sl, "PS": ps, "SL_minus_PS": sl - ps,
        "NN_accuracy": float((pred1 == labels).float().mean()),
        "silhouette": sil, "silhouette_n": n, **linear_result,
    }


def compact_bank(data):
    """Restrict a saved multi-benchmark bank to only indices referenced by geometry tasks."""
    indices = set()
    for name in ("semcor", "coarse_modern_pairs", "scws"):
        for p in data.get(name, []):
            indices.update((p["a"], p["b"]))
    for p in data.get("coarsewsd", []):
        indices.add(p["bank"])
    for p in data.get("swords", []):
        indices.update((p["original"], p["generated"]))
    indices = sorted(indices)
    mapping = {i: j for j, i in enumerate(indices)}
    result = {"bank": [data["bank"][i] for i in indices]}
    fields = {"semcor": ("a", "b"), "coarse_modern_pairs": ("a", "b"), "coarsewsd": ("bank",),
              "swords": ("original", "generated"), "scws": ("a", "b")}
    for name, keys in fields.items():
        result[name] = [{**p, **{k: mapping[p[k]] for k in keys}} for p in data.get(name, [])]
    return indices, result


# ---------------------------------------------------------------------------
# Exact KL & diagnostic utilities
# ---------------------------------------------------------------------------

def stable_kl(logits, changed):
    """Full-vocabulary KL retaining quadratic accuracy near identical FP32 logits."""
    logp = logits.log_softmax(-1)
    p = logp.exp()
    delta = changed - logits
    mean = (p * delta).sum(-1, keepdim=True)
    a = delta - mean
    small = a.abs() < 0.01
    polynomial = a.square() * (0.5 + a * (1 / 6 + a * (1 / 24 + a * (1 / 120 + a / 720))))
    remainder = torch.where(small, polynomial, torch.expm1(a.clamp(max=40)) - a)
    residual = (p * a).sum(-1)
    near = torch.log1p((p * remainder).sum(-1) + residual) - residual
    large = torch.logsumexp(logp + a, -1) - residual
    return torch.where(a.abs().amax(-1) < 0.25, near, large)


def ambiguity_categories(counts, threshold=0.0):
    """Classify each word type as 0=unseen, 1=seen-unambiguous, 2=seen-ambiguous."""
    total = counts.sum(-1)
    valid = counts > 0 if threshold == 0 else (counts.double() >= threshold * total[:, None]) & (counts > 0)
    nlabels = valid.sum(-1)
    return torch.where(total == 0, 0, torch.where(nlabels <= 1, 1, 2)), nlabels


def shapley(base, arm):
    """Exact 3-category Shapley decomposition of non-O token micro-F1 gain."""
    vals = {}
    for bits in range(8):
        counts = [sum((arm if bits & (1 << g) else base)[g][j] for g in range(3)) for j in range(3)]
        vals[bits] = f1_from_counts(*counts)
    contributions = []
    for g in range(3):
        value = 0.0
        for bits in range(8):
            if bits & (1 << g):
                continue
            k = bits.bit_count()
            weight = math.factorial(k) * math.factorial(2 - k) / 6
            value += weight * (vals[bits | (1 << g)] - vals[bits])
        contributions.append(value)
    return contributions, vals[7] - vals[0]


def isotonic(y):
    """Unweighted decreasing isotonic regression (PAVA)."""
    blocks = []
    for i, value in enumerate(y.tolist()):
        blocks.append([i, i + 1, value, 1])
        while len(blocks) > 1 and blocks[-2][2] < blocks[-1][2]:
            right, left = blocks.pop(), blocks.pop()
            weight = left[3] + right[3]
            blocks.append([left[0], right[1], (left[2] * left[3] + right[2] * right[3]) / weight, weight])
    fitted = torch.empty_like(y)
    for start, end, value, _ in blocks:
        fitted[start:end] = value
    return fitted
