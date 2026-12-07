"""Pure tensor evaluation metrics: classification, spans, geometry, ranking, and exact KL."""
from collections import defaultdict
import math

import torch

from .labels import LABELS, NER, SHARED, shared_label


# ---------------------------------------------------------------------------
# Token, slice & span classification metrics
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


def classification_scores(gold, pred, labels):
    """Accuracy and macro-F1 over a specified subset of class IDs."""
    accuracy = float((gold == pred).float().mean())
    scores = []
    for label in labels:
        tp = ((gold == label) & (pred == label)).sum().float()
        fp = ((gold != label) & (pred == label)).sum().float()
        fn = ((gold == label) & (pred != label)).sum().float()
        scores.append(2 * tp / (2 * tp + fp + fn).clamp_min(1))
    return {"accuracy": accuracy, "macro_F1": float(torch.stack(scores).mean())}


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
        "correct": count(correct), "tp": count(correct & non_o),
        "fp": count(~correct & (pred != outside)), "fn": count(~correct & non_o),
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


def span_counts(predictions, gold, sentence, source_labels, target_labels, shared=False):
    def types(labels):
        if shared:
            return [shared_label(label) for label in labels]
        return [label[2:] if label.startswith(("B-", "I-")) else label for label in labels]

    source_types, target_types = types(source_labels), types(target_labels)
    vocabulary = {name: i + 1 for i, name in enumerate(sorted(set(source_types + target_types) - {"O"}))}
    vocabulary["O"] = 0
    ids = torch.cat((
        torch.tensor([vocabulary[name] for name in source_types])[predictions],
        torch.tensor([vocabulary[name] for name in target_types])[gold, None],
    ), dim=1)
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
        probs = logits.softmax(-1)
        projected = probs.new_zeros(*logits.shape[:2], len(SHARED))
        projected.scatter_add_(-1, mapping[None, None].expand_as(probs), probs)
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


def ambiguity_categories(counts, threshold=0.0):
    """Classify each word type as 0=unseen, 1=seen-unambiguous, 2=seen-ambiguous."""
    total = counts.sum(-1)
    valid = counts > 0 if threshold == 0 else (counts.double() >= threshold * total[:, None]) & (counts > 0)
    nlabels = valid.sum(-1)
    return torch.where(total == 0, 0, torch.where(nlabels <= 1, 1, 2)), nlabels


# ---------------------------------------------------------------------------
# Unified midranks, correlation, geometry & lexical benchmark metrics
# ---------------------------------------------------------------------------

def midranks(x):
    """Exact tie-aware 1-based midranks along the last dimension (1-D or 2-D)."""
    squeeze = x.ndim == 1
    if squeeze:
        x = x[None]
    sorted_x, order = x.sort(dim=-1, stable=True)
    n = x.shape[-1]
    index = torch.arange(n, device=x.device).expand_as(order)
    first = torch.cat([torch.ones_like(sorted_x[:, :1], dtype=torch.bool), sorted_x[:, 1:] != sorted_x[:, :-1]], 1)
    last = torch.cat([sorted_x[:, :-1] != sorted_x[:, 1:], torch.ones_like(sorted_x[:, :1], dtype=torch.bool)], 1)
    begin = torch.where(first, index, 0).cummax(-1).values
    end = torch.where(last, index, n - 1).flip(-1).cummin(-1).values.flip(-1)
    result = torch.empty_like(x, dtype=torch.float32)
    result.scatter_(1, order, (begin + end).float() / 2 + 1.0)
    return result[0] if squeeze else result


def auc(scores, labels):
    """Exact tie-aware midrank binary AUROC."""
    labels = labels.bool()
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = midranks(scores)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def spearman(a, b):
    x, y = midranks(a), midranks(b)
    x, y = x - x.mean(), y - y.mean()
    denom = x.square().sum().sqrt() * y.square().sum().sqrt()
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


def correlation(x, y, rank=False):
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        return None, "non-finite values"
    if x.unique().numel() < 2 or y.unique().numel() < 2:
        return None, "constant metric"
    if rank:
        x, y = midranks(x).double(), midranks(y).double()
    return float(torch.corrcoef(torch.stack((x, y)))[0, 1]), ""


def bootstrap_rho(a, b, resamples=500, seed=0):
    n = len(a)
    idx = torch.randint(n, (resamples, n), generator=torch.Generator().manual_seed(seed))
    values = []
    for start in range(0, len(idx), 50):
        ix = idx[start:start + 50].to(a.device)
        x, y = midranks(a[ix]), midranks(b[ix])
        x -= x.mean(-1, keepdim=True)
        y -= y.mean(-1, keepdim=True)
        values.append(((x * y).sum(-1) / (x.square().sum(-1) * y.square().sum(-1)).sqrt()).cpu())
    finite = torch.cat(values)
    finite = finite[finite.isfinite()]
    ci = torch.quantile(finite, torch.tensor([0.025, 0.975])) if len(finite) else torch.tensor([float("nan")] * 2)
    return float(ci[0]), float(ci[1])


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def pair_scores(x, a, b, center=None):
    norm = torch.nn.functional.normalize(x if center is None else x - center, dim=-1)
    return torch.cat([
        (norm[a[s:s + 8192].to(x.device)] * norm[b[s:s + 8192].to(x.device)]).sum(-1).cpu()
        for s in range(0, len(a), 8192)
    ])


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
    values = (torch.zeros(4 * len(description["words"])).index_add_(0, description["group"], pair_sims) / description["counts"]).reshape(-1, 4)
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
    outside, singleton = [], torch.zeros(len(y), dtype=torch.bool, device=x.device)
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
    counts, sums = torch.tensor(sizes, device=x.device), torch.stack(sums)
    wn, wd = (sums.square().sum(-1) - counts).sum(), (counts * (counts - 1)).sum()
    tn, td = z.sum(0).square().sum() - len(z), len(z) * (len(z) - 1)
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


def stable_kl(logits, changed):
    """Full-vocabulary KL retaining quadratic accuracy near identical FP32 logits."""
    logp = logits.log_softmax(-1)
    p = logp.exp()
    delta = changed - logits
    a = delta - (p * delta).sum(-1, keepdim=True)
    small = a.abs() < 0.01
    polynomial = a.square() * (0.5 + a * (1 / 6 + a * (1 / 24 + a * (1 / 120 + a / 720))))
    remainder = torch.where(small, polynomial, torch.expm1(a.clamp(max=40)) - a)
    residual = (p * a).sum(-1)
    near = torch.log1p((p * remainder).sum(-1) + residual) - residual
    large = torch.logsumexp(logp + a, -1) - residual
    return torch.where(a.abs().amax(-1) < 0.25, near, large)
