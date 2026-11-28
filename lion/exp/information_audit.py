"""Counting-only information audit of saved labelled augmentation pools."""
import math
import time
from collections import defaultdict

import torch
from forge import start_run
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from ..io import absolute, load_json, load_pt, read_csv, save_json, write_csv
from ..tasks import SHARED_NER, shared_mapping, word_counts


def _entropy(keys):
    counts = torch.unique(keys, return_counts=True)[1].double()
    p = counts / counts.sum()
    return float(-(p * p.log()).sum() + (len(counts) - 1) / (2 * counts.sum()))


def _cmi(w, c, y, K, C):
    return _entropy(w * K + y) + _entropy(c * K + y) - _entropy(y) - _entropy((w * C + c) * K + y)


def _excess(w, c, y, K, C, seed, shuffles):
    rng = torch.Generator().manual_seed(seed)
    groups = [(y == g).nonzero().flatten() for g in y.unique()]
    observed = _cmi(w, c, y, K, C)
    null = []
    for _ in range(shuffles):
        perm = w.clone()
        for ix in groups:
            perm[ix] = w[ix[torch.randperm(len(ix), generator=rng)]]
        null.append(_cmi(perm, c, y, K, C))
    null_mean = sum(null) / len(null)
    return observed - null_mean, observed, null_mean


def _label_entropy(counts):
    n = counts.sum(1)
    p = counts.double() / n.clamp_min(1)[:, None]
    h = -(p * p.clamp_min(1e-300).log()).sum(1)
    seen = n > 0
    return float(h[seen].mean()), float((h * n).sum() / n.sum())


def _rank(x):
    _, inv, n = x.unique(sorted=True, return_inverse=True, return_counts=True)
    return (n.cumsum(0) - n.double() / 2)[inv]


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float(a @ b / d) if d > 0 else None


def _contexts(words, radius):
    return [
        tuple(words[j] if 0 <= j < len(words) else "<BOS>" if j < 0 else "<EOS>"
              for j in list(range(i - radius, i)) + list(range(i + 1, i + radius + 1)))
        for i in range(len(words))
    ]


def count(cfg, out):
    ref = load_pt(absolute(cfg.language_checks_results) / "prepare" / "reference.pt")
    raw = load_pt(absolute(cfg.originals_dir) / "raw.pt")
    forms, train_w = ref["forms"], ref["train_word"]
    lookup = dict(ref["lookup"])
    mapping = ref["mapping"]
    native_y = raw["y"]
    K_native = len(ref["labels"])
    K_shared = len(SHARED_NER)
    original_c = {1: [], 2: []}
    position = 0
    for r in read_csv(absolute(cfg.originals_dir) / "sentences.csv"):
        n = int(r["words"])
        words = forms[position:position + n]
        position += n
        for radius in original_c:
            original_c[radius].extend(_contexts(words, radius))
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, local_files_only=True)
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    selections = load_json(absolute(cfg.matched_results) / "match" / "selections.json")
    exposure = read_csv(absolute(cfg.variance_results) / "coverage_exposure.csv")
    arms = list(dict.fromkeys((r["run"], r["arm"]) for r in exposure))
    stats = []
    for run_name, arm in [("originals", "baseline")] + arms:
        if run_name == "originals":
            words, aug_y, aug_c = [], torch.empty(0, dtype=torch.long), {1: [], 2: []}
        else:
            if run_name == "matched":
                sel = selections[arm]
                pool = load_pt(absolute(cfg.matched_results) / "new_pools" / f"{sel['parent']}.pt")
                indices = sel["indices"]
            else:
                pool = load_pt(absolute(cfg.matched_results) / "historical_pools" / f"{arm}.pt")
                indices = range(len(pool["y"]))
            words = [pool["word"][i] for i in indices]
            aug_y = pool["y"][torch.tensor(list(indices))]
            aug_c = {1: [], 2: []}
            for i in indices:
                lo, hi = map(int, pool["offsets"][i:i + 2])
                slots = defaultdict(list)
                for token, j in zip(pool["input_ids"][lo:hi].tolist(), pool["word_ids"][lo:hi].tolist()):
                    if j >= 0:
                        slots[j].append(vocab[token])
                focal = int(pool["focal"][i])
                decoded = {j: tokenizer.convert_tokens_to_string(t) for j, t in slots.items()}
                last = max(slots)
                for radius in aug_c:
                    aug_c[radius].append(tuple(
                        decoded.get(j, "<BOS>" if j < 0 else "<EOS>" if j > last else "<EMPTY>")
                        for j in list(range(focal - radius, focal)) + list(range(focal + 1, focal + radius + 1))
                    ))
            del pool
        aug_w = torch.tensor([lookup.setdefault(w, len(lookup)) for w in words], dtype=torch.long)
        w = torch.cat((train_w, aug_w))
        N, V = len(aug_w), len(lookup)
        for space in ("native", "shared"):
            y0 = native_y if space == "native" else mapping[native_y]
            ya = aug_y if space == "native" else mapping[aug_y]
            y = torch.cat((y0, ya))
            K = K_native if space == "native" else K_shared
            base = word_counts(train_w, y0, K, V)
            added = word_counts(aug_w, ya, K, V)
            total = base + added
            seen, majority = base.sum(1) > 0, base.argmax(1)
            base_h, all_h = _label_entropy(base), _label_entropy(total)
            common = {
                "run": run_name, "arm": arm, "space": space, "N": N, "mixing_proportion": N / len(w),
                "S2a_departures": int(((ya != majority[aug_w]) & seen[aug_w]).sum()),
                "S2b_new_multilabel_types": int(((base.gt(0).sum(1) == 1) & (total.gt(0).sum(1) > 1)).sum()),
                "S2c_entropy_type_delta": all_h[0] - base_h[0],
                "S2c_entropy_token_delta": all_h[1] - base_h[1],
                "S3a_majority_occurrences": int(((ya == majority[aug_w]) & seen[aug_w]).sum()),
                "S3b_unseen_occurrences": int((~seen[aug_w]).sum()),
            }
            for radius in (1, 2):
                clook = {}
                c = torch.tensor([clook.setdefault(v, len(clook)) for v in original_c[radius] + aug_c[radius]])
                C = len(clook)
                pairs0 = set((c[:len(y0)] * K + y0).tolist())
                pairs = set((c * K + y).tolist())
                new = pairs - pairs0
                sample = torch.randperm(len(w), generator=torch.Generator().manual_seed(cfg.information_audit.seed))[:cfg.information_audit.sample_size]
                s1, plugin, null = _excess(w[sample], c[sample], y[sample], K, C, cfg.information_audit.seed, cfg.information_audit.shuffles)
                row = common | {
                    "context_radius": radius, "sample_n": len(sample), "S1a_excess_CMI": s1,
                    "CMI_MM": plugin, "shuffle_mean_CMI_MM": null,
                    "S1b_new_context_label_pairs": len(new),
                    "S1b_new_contexts": len(set(c[len(y0):].tolist()) - set(c[:len(y0)].tolist())),
                }
                stats.append(row)
    base = {(r["space"], r["context_radius"]): r for r in stats if r["run"] == "originals"}
    for r in stats:
        r["delta_CMI"] = r["S1a_excess_CMI"] - base[r["space"], r["context_radius"]]["S1a_excess_CMI"]
        r["S1_decoupling"] = -r["delta_CMI"]
        r["logN"] = math.log(max(1, r["N"]))
    write_csv(out / "arm_statistics.csv", stats)
    return stats


def merge(cfg, out, stats):
    gains = read_csv(absolute(cfg.language_checks_results) / "tail" / "summary.csv")
    by = {(r["run"], r["arm"], r["space"], r["context_radius"]): r for r in stats}
    rows = []
    for g in gains:
        if g["arm"] == "baseline" or g["subset"] != "all_tokens":
            continue
        if g["partition"] == "bands" and g["bin"] in ("unseen", "rare_1_7"):
            definitions, kind = ["raw", "labels_at_least_10pct"], ("unseen" if g["bin"] == "unseen" else "rare")
        elif g["partition"] == "frequency_ambiguity" and g["bin"] in ("frequent_unambiguous", "frequent_ambiguous"):
            definitions, kind = [g["definition"]], g["bin"]
        else:
            continue
        space = "native" if g["dataset"] == cfg.source_dataset else "shared"
        for definition in definitions:
            for radius in (1, 2):
                s = by[g["run"], g["arm"], space, radius]
                rows.append(s | {
                    "dataset": g["dataset"], "definition": definition, "token_type": kind,
                    "test_n": float(g["n"]), "small_slice": float(g["n"]) < cfg.information_audit.min_slice,
                    "accuracy_gain": float(g["accuracy_gain_mean"]), "token_f1_gain": float(g["token_f1_gain_mean"]),
                })
    write_csv(out / "merged_gains.csv", rows)
    return rows


S1 = ["S1_decoupling", "S1b_new_context_label_pairs"]
S2 = ["S2a_departures", "S2b_new_multilabel_types", "S2c_entropy_type_delta", "S2c_entropy_token_delta"]
S3 = ["S3a_majority_occurrences", "S3b_unseen_occurrences"]


def analyze(cfg, out, rows):
    correlations, regressions, errors = [], [], []
    for scope in ("matched", "size_grid", "pooled"):
        for radius in (1, 2):
            for definition in ("raw", "labels_at_least_10pct"):
                for kind in ("unseen", "rare", "frequent_unambiguous", "frequent_ambiguous"):
                    data = [r for r in rows if (scope == "pooled" or r["run"] == scope)
                            and r["context_radius"] == radius and r["definition"] == definition
                            and r["token_type"] == kind and not r["small_slice"]]
                    if not data:
                        continue
                    groups = [(r["run"], r["arm"]) for r in data]
                    unique = list(dict.fromkeys(groups))
                    groupid = torch.tensor([unique.index(g) for g in groups])
                    datasets = sorted(set(r["dataset"] for r in data))
                    z = torch.tensor([[r[k] for k in S1 + S2 + S3 + ["logN"]] for r in data], dtype=torch.double)
                    nuisance = torch.tensor([[1.0] + [float(r["dataset"] == d) for d in datasets[1:]]
                                             + ([float(r["run"] == "matched")] if scope == "pooled" else []) for r in data], dtype=torch.double)
                    meta = {"scope": scope, "context_radius": radius, "definition": definition, "token_type": kind, "rows": len(data), "arms": len(unique)}
                    for metric in ("accuracy_gain", "token_f1_gain"):
                        y = torch.tensor([r[metric] for r in data], dtype=torch.double)
                        for j, key in enumerate(S1 + S2 + S3 + ["logN"]):
                            correlations.append(meta | {"metric": metric, "statistic": key, "spearman": _corr(_rank(z[:, j]), _rank(y))})
                        for version in ("composites", "sub_statistics", "logN_only"):
                            def design(train, test):
                                sd = z[train].std(0, unbiased=False)
                                zx = (z[train] - z[train].mean(0)) / sd.clamp_min(1e-12)
                                zt = (z[test] - z[train].mean(0)) / sd.clamp_min(1e-12)
                                ys = y[train].std(unbiased=False).clamp_min(1e-12)
                                yt = (y[train] - y[train].mean()) / ys
                                names, a, b = [], [], []
                                if version == "composites":
                                    pos = 0
                                    for name, keys in [("S1", S1), ("S2", S2), ("S3", S3)]:
                                        ix = [j for j in range(pos, pos + len(keys)) if sd[j] > 1e-12]
                                        pos += len(keys)
                                        if ix:
                                            _, _, v = torch.linalg.svd(zx[:, ix], full_matrices=False)
                                            w = v[0] * (1 if float(v[0].sum()) >= 0 else -1)
                                            a.append(zx[:, ix] @ w)
                                            b.append(zt[:, ix] @ w)
                                            names.append(name)
                                elif version == "sub_statistics":
                                    for j, key in enumerate(S1 + S2 + S3):
                                        if sd[j] > 1e-12:
                                            a.append(zx[:, j])
                                            b.append(zt[:, j])
                                            names.append(key)
                                if sd[-1] > 1e-12:
                                    a.append(zx[:, -1])
                                    b.append(zt[:, -1])
                                    names.append("logN")
                                A = torch.stack(a, 1) if a else torch.empty(len(train), 0, dtype=torch.double)
                                B = torch.stack(b, 1) if b else torch.empty(len(test), 0, dtype=torch.double)
                                if A.shape[1]:
                                    sc = A.std(0, unbiased=False).clamp_min(1e-12)
                                    A, B = A / sc, B / sc
                                X = torch.cat((nuisance[train], A), 1)
                                T = torch.cat((nuisance[test], B), 1)
                                beta = torch.linalg.pinv(X) @ yt
                                return T @ beta * ys + y[train].mean(), beta, X, names

                            ix = torch.arange(len(data))
                            _, beta, X, names = design(ix, ix)
                            offset = X.shape[1] - len(names)
                            for j, name in enumerate(names):
                                regressions.append(meta | {"metric": metric, "version": version, "term": name, "standardized_beta": float(beta[offset + j])})
                            for gid, g in enumerate(unique):
                                tr, te = (groupid != gid).nonzero().flatten(), (groupid == gid).nonzero().flatten()
                                pred, *_ = design(tr, te)
                                err = pred - y[te]
                                errors.append(meta | {"metric": metric, "version": version, "held_out_run": g[0], "held_out_arm": g[1], "squared_error": float(err.square().mean()), "absolute_error": float(err.abs().mean())})
    write_csv(out / "correlations.csv", correlations)
    write_csv(out / "regressions.csv", regressions)
    write_csv(out / "leave_one_arm_out.csv", errors)
    bucket = defaultdict(list)
    for r in errors:
        bucket[tuple(r[k] for k in ("scope", "context_radius", "definition", "token_type", "metric", "version"))].append(r)
    summary = [dict(zip(("scope", "context_radius", "definition", "token_type", "metric", "version"), k)) | {"RMSE": math.sqrt(sum(r["squared_error"] for r in rs) / len(rs)), "MAE": sum(r["absolute_error"] for r in rs) / len(rs)} for k, rs in bucket.items()]
    write_csv(out / "prediction_errors.csv", summary)


def main(cfg):
    OmegaConf.resolve(cfg)
    torch.set_num_threads(cfg.runtime.threads)
    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    out = absolute(cfg.information_audit.results)
    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out / "config.yaml")
    start = time.monotonic()
    stats = count(cfg, out)
    rows = merge(cfg, out, stats)
    analyze(cfg, out, rows)
    save_json(out / "runtime.json", {"seconds": time.monotonic() - start})
    tracking.finish({"arms": len(stats) // 4 - 1})
    return 0


if __name__ == "__main__":
    import sys
    from forge import run
    from ..io import ROOT
    run("lion.exp.information_audit", sys.argv[1:], main_module="information_audit",
        config_dir=str(ROOT / "conf"), config_name="information_audit")
