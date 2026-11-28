"""Word identity, within-word label variance, and Shapley gain attribution."""
import math
import time
from collections import defaultdict

import torch
from forge import start_run
from omegaconf import OmegaConf

from ..eval import f1_from_counts, grouped_counts, paired_summary, predict_tokens
from ..io import absolute, load_json, load_pt, read_csv, save_json, write_csv
from ..tasks import LABELS, SHARED_NER, ambiguity_categories, collect_metadata, shared_mapping, word_counts

CATEGORIES = ["unseen", "seen_unambiguous", "seen_ambiguous"]


def decompose(x, word):
    _, group = torch.unique(word, sorted=True, return_inverse=True)
    G = int(group.max()) + 1
    n = len(x)
    counts = torch.bincount(group, minlength=G).double()
    sums = torch.zeros(G, x.shape[1], dtype=torch.double).index_add_(0, group, x)
    means = sums / counts[:, None]
    global_mean = x.mean(0)
    total = float((x - global_mean).square().sum())
    within = float((x - means[group]).square().sum())
    between = float((counts[:, None] * (means - global_mean).square()).sum())
    return {
        "tokens": n,
        "word_types": G,
        "total_variance": total / (n - 1),
        "between_word_variance": between / (n - 1),
        "within_word_variance": within / (n - 1),
        "ICC": between / total,
        "identity_residual": (total - between - within) / (n - 1),
    }, group, counts, means, within


def variance_step(cfg, x, word, y, native_counts, output):
    order = word.argsort(stable=True)
    _, sizes = word[order].unique_consecutive(return_counts=True)
    offset, chosen = 0, []
    rng = torch.Generator().manual_seed(cfg.variance_analysis.seed)
    for size in sizes.tolist():
        indices = order[offset:offset + size]
        offset += size
        if size >= 2:
            chosen.append(indices[torch.randperm(size, generator=rng)[:cfg.variance_analysis.cap_per_word]])
    chosen = torch.cat(chosen)
    features = (x[chosen, 0] if x.ndim == 3 else x[chosen]).double()
    w, labels = word[chosen], y[chosen]
    rows = []
    for name, mask in [("all", torch.ones(len(chosen), dtype=torch.bool)), ("gold_entity_tokens", labels != 0)]:
        values, ids = features[mask], w[mask]
        for control in (False, True):
            if control:
                ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(cfg.variance_analysis.seed))]
            result, *_ = decompose(values, ids)
            rows.append({"layer": 12, "sample": name, "permuted_word_ids": control, "status": "computed", **result})
    ambiguity = []
    K = native_counts.shape[1]
    for threshold in cfg.variance_analysis.ambiguity_thresholds:
        cats, _ = ambiguity_categories(native_counts, threshold)
        mask = cats[w] == 2
        values, ids, gold = features[mask], w[mask], labels[mask]
        _, group, _, means, within = decompose(values, ids)
        G = int(group.max()) + 1
        cells = group * K + gold
        cell_counts = torch.bincount(cells, minlength=G * K).reshape(G, K)
        sums = torch.zeros(G * K, values.shape[1], dtype=torch.double).index_add_(0, cells, values).reshape(G, K, -1)
        centroids = sums / cell_counts.clamp_min(1)[:, :, None]
        explained = float((cell_counts[:, :, None] * (centroids - means[:, None]).square()).sum())
        predictions, majority, supported = [], [], []
        for start in range(0, len(values), 512):
            v, g, target = values[start:start + 512], group[start:start + 512], gold[start:start + 512]
            n = cell_counts[g]
            cent = centroids[g]
            dist = (v[:, None] - cent).square().sum(-1)
            dist[n == 0] = torch.inf
            owner = torch.arange(len(v))
            own = n[owner, target]
            leave = (sums[g, target] - v) / (own - 1).clamp_min(1)[:, None]
            dist[owner, target] = (v - leave).square().sum(-1)
            dist[owner[own <= 1], target[own <= 1]] = torch.inf
            predictions.append(dist.argmin(-1))
            n = n.clone()
            n[owner, target] -= 1
            majority.append(n.argmax(-1))
            supported.append(own > 1)
        pred, base, support = torch.cat(predictions), torch.cat(majority), torch.cat(supported)
        ambiguity.append({
            "layer": 12,
            "definition": "raw" if threshold == 0 else "labels_at_least_10pct",
            "tokens": len(values),
            "word_types": G,
            "within_variance_explained_by_label": explained / within,
            "within_word_variance": within / (len(values) - 1),
            "between_label_variance": explained / (len(values) - 1),
            "LOO_centroid_accuracy": float((pred == gold).double().mean()),
            "LOO_majority_accuracy": float((base == gold).double().mean()),
            "LOO_centroid_gain": float(((pred == gold).double() - (base == gold).double()).mean()),
            "gold_label_without_LOO_support": int((~support).sum()),
            "LOO_accuracy_gold_supported": float((pred[support] == gold[support]).double().mean()),
            "status": "computed",
        })
    write_csv(output / "variance.csv", rows)
    write_csv(output / "within_word_labels.csv", ambiguity)
    torch.save(chosen, output / "variance_sample_indices.pt")


def shapley(base, arm):
    scores = {}
    for bits in range(8):
        counts = [sum((arm if bits & (1 << g) else base)[g][j] for g in range(3)) for j in range(3)]
        scores[bits] = f1_from_counts(*counts)
    contributions = []
    for g in range(3):
        value = 0.0
        for bits in range(8):
            if bits & (1 << g):
                continue
            k = bits.bit_count()
            weight = math.factorial(k) * math.factorial(2 - k) / 6
            value += weight * (scores[bits | (1 << g)] - scores[bits])
        contributions.append(value)
    return contributions, scores[7] - scores[0]


def _pool_words(cfg, run, head):
    if run == "matched":
        sel = load_json(absolute(cfg.matched_results) / "match" / "selections.json")[head]
        pool = load_pt(absolute(cfg.matched_results) / "new_pools" / f"{sel['parent']}.pt")
        idx = sel["indices"]
        return [pool["word"][i] for i in idx], pool["y"][torch.tensor(idx)]
    pool = load_pt(absolute(cfg.matched_results) / "historical_pools" / f"{head}.pt")
    return pool["word"], pool["y"]


def _record(run, seed, head, dataset, definition, part, category_name, c, h, base,
            contribution=None, overall=None, relevant=None):
    g, name = category_name
    n = int(c["n"][g])
    tp, fp, fn = (int(c[k][h, g]) for k in ("tp", "fp", "fn"))
    bt, bp, bn = (int(c[k][base, g]) for k in ("tp", "fp", "fn"))
    score, baseline = f1_from_counts(tp, fp, fn), f1_from_counts(bt, bp, bn)
    return {
        "run": run, "seed": seed, "arm": head, "dataset": dataset, "definition": definition,
        "part": part, "category": name, "tokens": n, "gold_entity_tokens": int(c["entity_n"][g]),
        "accuracy": float(c["correct"][h, g] / n) if n else None,
        "token_micro_f1": score if n else None,
        "accuracy_gain": float((c["correct"][h, g] - c["correct"][base, g]) / n) if n else None,
        "token_f1_gain": score - baseline if n else None,
        "shapley_contribution": contribution, "overall_token_f1_gain": overall,
        "share_of_total_gain": contribution / overall if contribution is not None and overall else None,
        "flip_or_steered": relevant, "tp": tp, "fp": fp, "fn": fn, "status": "computed",
    }


def main(cfg):
    OmegaConf.resolve(cfg)
    torch.set_num_threads(cfg.runtime.threads)
    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    output = absolute(cfg.variance_analysis.results)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml")
    started = time.monotonic()

    cache = load_pt(absolute(cfg.evaluation_cache))
    training = load_pt(absolute(cfg.originals_dir) / "raw.pt")
    train_forms, test_forms, _ = collect_metadata(cfg, cache, absolute(cfg.originals_dir))
    vocab = {}
    train_word = torch.tensor([vocab.setdefault(w, len(vocab)) for w in train_forms])
    test_word = {k: torch.tensor([vocab.setdefault(w, len(vocab)) for w in wlist]) for k, wlist in test_forms.items()}
    V, K, y = len(vocab), len(cache["labels"]), training["y"]
    native_counts = word_counts(train_word, y, K, V)
    mapping = shared_mapping(cache["labels"])
    shared_counts = torch.zeros(V, len(SHARED_NER), dtype=torch.long).scatter_add_(1, mapping[None].expand(V, -1), native_counts)
    counts_by_space = {"native": native_counts, "shared": shared_counts}
    frequency = native_counts.sum(-1)

    stats = []
    for space, counts in counts_by_space.items():
        for threshold in cfg.variance_analysis.ambiguity_thresholds:
            cats, _ = ambiguity_categories(counts, threshold)
            definition = "raw" if threshold == 0 else "labels_at_least_10pct"
            sets = [("training", train_word, y if space == "native" else mapping[y])]
            for split, item in cache["sets"].items():
                if (split == "id") != (space == "native"):
                    continue
                gold = item["data"]["y"]
                gold = gold if space == "native" else shared_mapping(LABELS[item["target"]])[gold]
                sets.append((item["target"], test_word[split], gold))
            for dataset, w, gold in sets:
                for subset, mask in [("all_tokens", torch.ones(len(w), dtype=torch.bool)), ("gold_entity_tokens", gold != 0)]:
                    ids = w[mask]
                    unique = ids.unique()
                    tc = torch.bincount(cats[ids], minlength=3)
                    uc = torch.bincount(cats[unique], minlength=3)
                    for g, name in enumerate(CATEGORIES):
                        stats.append({
                            "dataset": dataset, "space": space, "definition": definition, "subset": subset,
                            "category": name, "tokens": int(tc[g]),
                            "token_share": float(tc[g] / len(ids)) if len(ids) else None,
                            "types": int(uc[g]),
                            "type_share": float(uc[g] / len(unique)) if len(unique) else None,
                            "status": "computed",
                        })
    write_csv(output / "word_statistics.csv", stats)
    variance_step(cfg, training["features"], train_word, y, native_counts, output)

    coverage, coverage_rows = {}, []
    runs = {"matched": (absolute(cfg.matched_results), [0, 1, 2, 3, 4]),
            "size_grid": (absolute(cfg.historical_results), [0, 1, 2])}
    for run, (path, seeds) in runs.items():
        heads = load_pt(path / "train" / "seed0" / "model.pt")["heads"]
        for head in heads:
            if head == "baseline":
                continue
            words, assigned = _pool_words(cfg, run, head)
            ids = torch.tensor([vocab.get(w, -1) for w in words])
            m = len(words)
            for seed in seeds:
                model = load_pt(path / "train" / f"seed{seed}" / "model.pt")
                epoch = int(model["epoch"][list(model["heads"]).index(head)])
                draws = round(epoch * len(y) * m / (len(y) + m))
                used = torch.arange(m) if draws >= m else torch.randperm(m, generator=torch.Generator().manual_seed(seed + 1000))[:draws]
                known, known_labels = ids[used], assigned[used]
                valid = known >= 0
                known, known_labels = known[valid], known_labels[valid]
                for space, counts in counts_by_space.items():
                    lab = known_labels if space == "native" else mapping[known_labels]
                    cov = torch.zeros(V, dtype=torch.bool)
                    cov[known] = True
                    dep = torch.zeros(V, dtype=torch.bool)
                    dep[known[lab != counts.argmax(-1)[known]]] = True
                    coverage[run, seed, head, space] = (cov, dep)
                coverage_rows.append({
                    "run": run, "seed": seed, "arm": head, "checkpoint_epoch": epoch, "pool_entries": m,
                    "augmented_presentations_to_checkpoint": draws, "pool_indices_encountered": len(used),
                    "all_pool_entries_seen": draws >= m,
                    "distinct_covered_forms": int(coverage[run, seed, head, "native"][0].sum()),
                    "outside_test_vocabulary_pool_entries": int((ids < 0).sum()), "status": "computed",
                })
    write_csv(output / "coverage_exposure.csv", coverage_rows)

    records = []
    for run, (path, seeds) in runs.items():
        for seed in seeds:
            for split, item in cache["sets"].items():
                dataset = item["target"]
                space = "native" if split == "id" else "shared"
                counts = counts_by_space[space]
                cached = load_pt(path / "test" / f"seed{seed}_{split}.pt")
                gold = item["data"]["y"]
                gold = gold if space == "native" else shared_mapping(LABELS[dataset])[gold]
                pred = predict_tokens(cached["logits"], None if space == "native" else mapping)
                heads = cached["heads"]
                base = list(heads).index("baseline")
                w = test_word[split]
                for threshold in cfg.variance_analysis.ambiguity_thresholds:
                    cats, _ = ambiguity_categories(counts, threshold)
                    groups = cats[w]
                    definition = "raw" if threshold == 0 else "labels_at_least_10pct"
                    c = grouped_counts(pred, gold, groups, 3)
                    base_counts = [[int(c[k][base, g]) for k in ("tp", "fp", "fn")] for g in range(3)]
                    for h, head in enumerate(heads):
                        contrib, total = shapley(base_counts, [[int(c[k][h, g]) for k in ("tp", "fp", "fn")] for g in range(3)])
                        for g, name in enumerate(CATEGORIES):
                            records.append(_record(run, seed, head, dataset, definition, "B", (g, name), c, h, base, contrib[g], total))
                        if head == "baseline":
                            continue
                        cov, dep = coverage[run, seed, head, space]
                        pair_pred = pred[:, [base, h]]
                        ambig = groups == 2
                        relevant = run == "size_grid" or "_FLIP" in head or "_AGREED" in head
                        for part, mask, grp, names in [
                            ("C_coverage", ambig, cov[w].long(), ["ambiguous_uncovered", "ambiguous_covered"]),
                            ("C_departure", ambig & cov[w], dep[w].long(), ["covered_no_majority_departure", "covered_majority_departure"]),
                        ]:
                            c2 = grouped_counts(pair_pred, gold, torch.where(mask, grp, -1), 2)
                            for g, name in enumerate(names):
                                records.append(_record(run, seed, head, dataset, definition, part, (g, name), c2, 1, 0, relevant=relevant))
                fg = torch.where(frequency[w] == 0, 0, torch.where(frequency[w] <= cfg.variance_analysis.rare_max_count, 1, 2))
                cf = grouped_counts(pred, gold, fg, 3)
                for h, head in enumerate(heads):
                    for g, name in enumerate(["unseen", "seen_rare_1_5", "seen_frequent_6plus"]):
                        records.append(_record(run, seed, head, dataset, "frequency", "B_frequency", (g, name), cf, h, base))
    write_csv(output / "per_seed.csv", records)
    summary = paired_summary(
        records, ["run", "arm", "dataset", "definition", "part", "category"],
        ["accuracy", "token_micro_f1", "accuracy_gain", "token_f1_gain", "shapley_contribution", "overall_token_f1_gain"],
    )
    write_csv(output / "summary.csv", summary)
    save_json(output / "runtime.json", {"seconds": time.monotonic() - started})
    tracking.finish({"runs": 2, "per_seed_rows": len(records), "summary_rows": len(summary)})
    return 0


if __name__ == "__main__":
    from ..io import ROOT
    from forge import run
    import sys
    run("lion.exp.variance", sys.argv[1:], main_module="variance", config_dir=str(ROOT / "conf"), config_name="variance_decomposition")
