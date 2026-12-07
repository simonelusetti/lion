"""Cached-feature readout training, MLM vocabulary/filling primitives, and matched-budget schedules."""
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .taggers.ensemble import IndependentReadouts, clip_heads
from .encoder import encode_words
from .eval import metric_vectors
from .io import atomic_save, load_pt, write_csv
from .runtime import autocast, pause


def _collate_templates(rows):
    width = max(len(r["ids"]) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, :len(r["ids"])] = r["ids"]
        attention[i, :len(r["ids"])] = True
    return ids, attention, rows


def mlm_vocab_mask(tokenizer, device, roundtrip=True):
    """Whole-word, non-special MLM vocabulary mask (optionally round-trip exact)."""
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    specials = set(tokenizer.all_special_ids)
    if roundtrip:
        rt = tokenizer(vocab, add_special_tokens=False)["input_ids"]
        mask = [not t.startswith("##") and i not in specials and rt[i] == [i] for i, t in enumerate(vocab)]
    else:
        mask = [not t.startswith("##") and i not in specials for i, t in enumerate(vocab)]
    return torch.tensor(mask, device=device), vocab


@torch.no_grad()
def sequential_mlm_fill(encoder, templates, allowed, cfg, rng, batch_size=32):
    """Left-to-right conditional MLM sampling over contiguous [MASK] slots."""
    results = []
    for ids, attention, rows in DataLoader(
        templates, batch_size=batch_size, collate_fn=_collate_templates, num_workers=cfg.runtime.workers,
    ):
        ids, attention = ids.to(cfg.runtime.device), attention.to(cfg.runtime.device)
        length = torch.tensor([r["slots"] for r in rows])
        starts = torch.tensor([r["mask_start"] for r in rows], device=ids.device)
        for j in range(int(length.max())):
            active = (length > j).nonzero().flatten().to(ids.device)
            positions = starts[active] + j
            with autocast(cfg):
                logits = encoder(ids[active], attention[active], positions, mlm=True)["logits"].float()
            logits[:, ~allowed] = -torch.inf
            ids[active, positions] = torch.multinomial(logits.softmax(-1), 1, generator=rng)[:, 0]
        for i, r in enumerate(rows):
            results.append(ids[i, int(r["mask_start"]):int(r["mask_start"]) + r["slots"]].cpu())
    return results


def schedule(sentence, cfg, seed):
    """Build sentence-grouped step schedule with exact token-budget parity across arms."""
    order = sentence.argsort(stable=True)
    _, counts = sentence[order].unique_consecutive(return_counts=True)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    words = [order[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    generator = torch.Generator().manual_seed(seed)
    stream, sizes, epochs, permutations = [], [], [], []
    for epoch in range(cfg.train.epochs):
        perm = torch.randperm(len(words), generator=generator) if cfg.train.shuffle else torch.arange(len(words))
        permutations.append(perm)
        stream.append(torch.cat([words[int(i)] for i in perm]))
        parts = counts[perm].split(cfg.train.batch_size)
        sizes.extend(int(part.sum()) for part in parts)
        epochs.extend([epoch + 1] * len(parts))
    stream = torch.cat(stream)
    batches, offset = [], 0
    for size, epoch in zip(sizes, epochs):
        batches.append({"baseline": stream[offset:offset + size], "epoch": epoch})
        offset += size
    return batches, {
        "sentence_permutations": torch.stack(permutations),
        "original_stream": stream,
        "labelled_tokens_per_step": torch.tensor(sizes),
        "baseline_original_presentations": offset,
        "optimizer_steps": len(batches),
        "sentence_batch_size": cfg.train.batch_size,
    }


def collate_step(rows):
    return rows[0]


def _flat_features(tensor):
    return tensor[:, 0] if tensor.ndim == 3 else tensor


class PairedSteps(Dataset):
    """Produce [B, H, D] batches mixing original and augmented pools at matched token counts."""

    def __init__(self, raw, augmented, batches, plan, seed, include_baseline=True):
        self.raw_x = _flat_features(raw["features"])
        self.raw_y = raw["y"]
        self.augmented = [
            {"x": _flat_features(a["features"]), "y": a["y"], "mixing_proportion": a.get("mixing_proportion")}
            for a in augmented
        ]
        self.batches = batches
        self.include_baseline = include_baseline
        self.dim = self.raw_x.shape[-1]
        self.slices, self.mixing_proportions = [], []
        sizes = plan["labelled_tokens_per_step"].tolist()
        total, nraw, stream = sum(sizes), len(self.raw_y), plan["original_stream"]
        for aug in self.augmented:
            n = len(aug["y"])
            ratio = aug["mixing_proportion"]
            if ratio is None:
                ratio = n / (nraw + n) if n else 0.0
            self.mixing_proportions.append(ratio)
            rng = torch.Generator().manual_seed(seed + 1000)
            needed = round(total * ratio)
            aug_stream = (
                torch.cat([torch.randperm(n, generator=rng) for _ in range((needed + n - 1) // n)])[:needed]
                if n and needed else torch.empty(0, dtype=torch.long)
            )
            arm_slices = []
            seen = old_aug = original = 0
            for size in sizes:
                seen += size
                end = round(seen * ratio)
                nv = end - old_aug
                no = size - nv
                arm_slices.append((stream[original:original + no], aug_stream[old_aug:end]))
                original += no
                old_aug = end
            self.slices.append(arm_slices)

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, index):
        b = self.batches[index]
        base = b["baseline"]
        heads = len(self.augmented) + int(self.include_baseline)
        x = torch.empty(len(base), heads, self.dim, dtype=torch.float32)
        y = torch.empty(len(base), heads, dtype=torch.long)
        offset = 0
        if self.include_baseline:
            x[:, 0] = self.raw_x[base].float()
            y[:, 0] = self.raw_y[base]
            offset = 1
        for h, aug in enumerate(self.augmented):
            orig_idx, aug_idx = self.slices[h][index]
            n = len(orig_idx)
            x[:n, h + offset] = self.raw_x[orig_idx].float()
            y[:n, h + offset] = self.raw_y[orig_idx]
            x[n:, h + offset] = aug["x"][aug_idx].float()
            y[n:, h + offset] = aug["y"][aug_idx]
        return {"x": x, "y": y, "epoch": b["epoch"]}


class Sentences(Dataset):
    def __init__(self, data, views=None, sample_draws=False):
        self.data = data
        self.views = views
        self.sample_draws = sample_draws
        self.order = data["sentence"].argsort(stable=True)
        _, counts = data["sentence"][self.order].unique_consecutive(return_counts=True)
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        a, b = self.offsets[index:index + 2].tolist()
        ids = self.order[a:b]
        if self.views is None:
            features = self.data["features"][ids]
        else:
            gathered = []
            for view in self.views:
                selected = view[ids]
                if view.ndim == 4:
                    if self.sample_draws:
                        pick = torch.randint(view.shape[2], selected.shape[:2])
                        selected = selected.gather(2, pick[..., None, None].expand(-1, -1, 1, view.shape[-1]))
                    selected = selected[:, :, 0]
                gathered.append(selected)
            features = torch.cat(gathered, dim=1)
        return {"x": features.float(), "y": self.data["y"][ids], "index": ids}


def collate_features(rows):
    return {key: torch.cat([row[key] for row in rows]) for key in rows[0]}


def feature_loader(data, cfg, train=False, views=None):
    if views is None:
        views = data.get("views")
    return DataLoader(
        Sentences(data, views, sample_draws=train), collate_fn=collate_features,
        batch_size=cfg.train.batch_size if train else cfg.runtime.batch_size,
        shuffle=train and cfg.train.shuffle, num_workers=cfg.runtime.workers,
        pin_memory=str(cfg.runtime.device).startswith("cuda"),
    )


@torch.no_grad()
def predict_readouts(model, data, cfg, views=None):
    model.eval()
    output = None
    for batch in feature_loader(data, cfg, views=views):
        with autocast(cfg):
            logits = model(batch["x"].to(cfg.runtime.device))
        if output is None:
            output = torch.empty(len(data["y"]), logits.shape[1], logits.shape[2])
        output[batch["index"]] = logits.float().cpu()
    return output


def fit_feature_views(raw, validation, views, validation_views, cfg, out, head_names, num_labels, seeds, dimension=768):
    """Train IndependentReadouts over alternative representation views on a shared schedule."""
    class Steps(Dataset):
        def __init__(self, batches):
            self.batches = batches
        def __len__(self):
            return len(self.batches)
        def __getitem__(self, index):
            batch = self.batches[index]
            ids = batch["baseline"]
            return {"x": views[ids].float(), "y": raw["y"][ids, None].expand(-1, len(head_names)), "epoch": batch["epoch"]}

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records, budgets = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        folder = out / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        core = IndependentReadouts(cfg.tagger, dimension, num_labels, len(head_names)).to(cfg.runtime.device)
        optimizer = torch.optim.AdamW(core.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        batches, plan = schedule(raw["sentence"], cfg, seed)
        steps = DataLoader(Steps(batches), batch_size=1, collate_fn=collate_step, num_workers=cfg.runtime.workers)
        best = torch.full((len(head_names),), -torch.inf)
        epoch_best = torch.zeros(len(head_names), dtype=torch.long)
        state = {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}
        history = []
        for number, batch in enumerate(steps):
            core.train()
            optimizer.zero_grad(set_to_none=True)
            with autocast(cfg):
                logits = core(batch["x"].to(cfg.runtime.device)).float()
            loss = F.cross_entropy(logits.permute(1, 2, 0), batch["y"].to(cfg.runtime.device).T, reduction="none").mean(-1).sum()
            loss.backward()
            if cfg.train.clip is not None:
                clip_heads(core, cfg.train.clip)
            optimizer.step()
            pause(cfg)
            epoch = batch["epoch"]
            if number + 1 < len(batches) and batches[number + 1]["epoch"] == epoch:
                continue
            criterion = metric_vectors(predict_readouts(core, validation, cfg, views=[validation_views]), validation["y"], num_labels)["macro_f1"]
            improved = criterion > best
            for k, v in core.state_dict().items():
                state[k][improved] = v.detach().cpu()[improved]
            best[improved] = criterion[improved]
            epoch_best[improved] = epoch
            for h, name in enumerate(head_names):
                history.append({"seed": seed, "head": name, "epoch": epoch, "dev_token_macro_f1": float(criterion[h])})
        torch.save({"state": state, "labels": num_labels, "heads": list(head_names), "epoch": epoch_best, "dimension": dimension}, folder / "model.pt")
        write_csv(folder / "history.csv", history)
        for h, name in enumerate(head_names):
            records.append({"seed": seed, "head": name, "selected_epoch": int(epoch_best[h]), "dev_token_macro_f1": float(best[h])})
            budgets.append({"seed": seed, "head": name, "optimizer_steps": len(batches), "labelled_token_presentations": int(plan["baseline_original_presentations"])})
        write_csv(out / "dev_selection.csv", records)
        write_csv(out / "budgets.csv", budgets)
    return {"models": len(records)}


def fit_readouts(raw, aug_pools, validation, cfg, out, arm_names, num_labels, seeds, include_baseline=False):
    """Train IndependentReadouts across seeds with matched token budgets and dev macro-F1 selection."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dim = _flat_features(raw["features"]).shape[-1]
    head_names = (["baseline"] if include_baseline else []) + list(arm_names)
    budgets, records = [], []
    for seed in seeds:
        folder = out / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        core = IndependentReadouts(cfg.tagger, dim, num_labels, len(head_names)).to(cfg.runtime.device)
        optimizer = torch.optim.AdamW(core.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        batches, plan = schedule(raw["sentence"], cfg, seed)
        dataset = PairedSteps(raw, aug_pools, batches, plan, seed, include_baseline=include_baseline)
        steps = DataLoader(dataset, batch_size=1, collate_fn=collate_step, num_workers=cfg.runtime.workers)
        best = torch.full((len(head_names),), -torch.inf)
        epoch_best = torch.zeros(len(head_names), dtype=torch.long)
        state = {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}
        history = []
        for number, batch in enumerate(steps):
            core.train()
            optimizer.zero_grad(set_to_none=True)
            with autocast(cfg):
                logits = core(batch["x"].to(cfg.runtime.device)).float()
            loss = F.cross_entropy(logits.permute(1, 2, 0), batch["y"].to(cfg.runtime.device).T, reduction="none")
            loss.mean(-1).sum().backward()
            if cfg.train.clip is not None:
                clip_heads(core, cfg.train.clip)
            optimizer.step()
            pause(cfg)
            epoch = batch["epoch"]
            if number + 1 < len(batches) and batches[number + 1]["epoch"] == epoch:
                continue
            criterion = metric_vectors(predict_readouts(core, validation, cfg), validation["y"], num_labels)["macro_f1"]
            improved = criterion > best
            for k, v in core.state_dict().items():
                state[k][improved] = v.detach().cpu()[improved]
            best[improved] = criterion[improved]
            epoch_best[improved] = epoch
            for h, name in enumerate(head_names):
                history.append({"seed": seed, "head": name, "epoch": epoch, "dev_token_macro_f1": float(criterion[h])})
        torch.save({"state": state, "labels": num_labels, "heads": head_names, "epoch": epoch_best}, folder / "model.pt")
        write_csv(folder / "history.csv", history)
        total_pres = int(plan["baseline_original_presentations"])
        for h, name in enumerate(head_names):
            aug_idx = h - int(include_baseline)
            aug_size = len(aug_pools[aug_idx]["y"]) if aug_idx >= 0 else 0
            aug_pres = sum(len(x[1]) for x in dataset.slices[aug_idx]) if aug_idx >= 0 else 0
            budgets.append({
                "seed": seed, "head": name, "augmentation_pool_size": aug_size,
                "optimizer_steps": len(batches), "labelled_token_presentations": total_pres,
                "original_token_presentations": total_pres - aug_pres,
                "augmented_token_presentations": aug_pres,
                "mixing_proportion": dataset.mixing_proportions[aug_idx] if aug_idx >= 0 else 0.0,
                "realized_mixing_proportion": aug_pres / total_pres,
            })
            records.append({"seed": seed, "head": name, "selected_epoch": int(epoch_best[h]),
                            "dev_token_macro_f1": float(best[h])})
        write_csv(out / "budgets.csv", budgets)
        write_csv(out / "dev_selection.csv", records)
    return {"heads": len(records)}


def _collate_ids(rows):
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def predict_tensor_readouts(model, x, batch_size=8192):
    model.eval()
    return torch.cat([model(batch).cpu() for batch in x.split(batch_size)])


def fit_mlp(x, y, cfg, seed, out_dir, *, validation=None, epochs=None, batch_size=2048, patience=3, clip=1.0):
    """Train tensorized [N, H, D] IndependentReadouts with per-head early stopping."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.pt"
    torch.manual_seed(seed)
    labels = int(y.max()) + 1
    model = IndependentReadouts(cfg.tagger, x.shape[-1], labels, x.shape[1]).to(cfg.runtime.device)
    if path.exists():
        saved = load_pt(path)
        model.load_state_dict(saved["state"])
        return model, saved
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    epochs = epochs or cfg.train.epochs
    rng = torch.Generator().manual_seed(seed)
    y_device = y.to(x.device)
    heads = x.shape[1]
    best = torch.full((heads,), -torch.inf)
    best_epoch = torch.zeros(heads, dtype=torch.long)
    stale = torch.zeros(heads, dtype=torch.long)
    active = torch.ones(heads, dtype=torch.bool)
    selected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history = []
    for epoch in range(1, epochs + 1):
        indices = DataLoader(torch.randperm(len(x), generator=rng).tolist(), batch_size=batch_size,
                             collate_fn=_collate_ids, num_workers=cfg.runtime.workers)
        model.train()
        chosen = active.nonzero().flatten().to(x.device)
        for ix in indices:
            ix = ix.to(x.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ix][:, chosen], heads=chosen)
            loss = F.cross_entropy(logits.permute(1, 2, 0), y_device[ix][None].expand(len(chosen), -1), reduction="none").mean(-1).sum()
            loss.backward()
            if clip is not None:
                clip_heads(model, clip)
            optimizer.step()
        if validation is None:
            selected = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch[:] = epoch
        else:
            vx, vy = validation
            score = metric_vectors(predict_tensor_readouts(model, vx), vy, labels)["macro_f1"]
            improve = (score > best) & active
            for name, value in model.state_dict().items():
                selected[name][improve.to(value.device)] = value.detach()[improve.to(value.device)]
            best[improve] = score[improve]
            best_epoch[improve] = epoch
            stale[active] += 1
            stale[improve] = 0
            active &= stale < patience
            history.extend({"epoch": epoch, "head": h, "validation_macro_F1": float(score[h])} for h in range(heads))
        if not active.any():
            break
    model.load_state_dict(selected)
    saved = {
        "state": {k: v.cpu() for k, v in selected.items()},
        "selected_epoch": best_epoch, "validation_macro_F1": best,
        "dimension": x.shape[-1], "classes": labels, "heads": heads,
        "seed": seed, "validation_used": validation is not None,
    }
    atomic_save(saved, path)
    if history:
        write_csv(out_dir / "history.csv", history)
    return model, saved


@torch.no_grad()
def encode_pool(encoder, records, items, labels, cfg):
    """Encode labelled (record, word-position) occurrences; context has no loss label."""
    requested = {}
    for item, (record, focal) in enumerate(items):
        requested.setdefault(record, []).append((item, focal))
    rows, order = [], []
    for record, entries in requested.items():
        rows.append({**records[record], "focals": torch.tensor([f for _, f in entries])})
        order.extend(i for i, _ in entries)
    features = encode_words(encoder, rows, cfg)[torch.tensor(order).argsort()]
    return {"features": features.to(torch.float16), "y": torch.as_tensor(labels)}


class PackedFocalRows(Dataset):
    """Group labelled words by generated sentence; encode each sentence only once."""

    def __init__(self, p):
        self.p = p
        self.order = p["items"][:, 0].argsort(stable=True)
        row, counts = p["items"][self.order, 0].unique_consecutive(return_counts=True)
        self.ends = counts.cumsum(0)
        self.starts = self.ends - counts
        lengths = p["offsets"][row + 1] - p["offsets"][row]
        self.row_order = lengths.argsort(stable=True)
        self.rows = row
        self.feature_order = torch.cat([self.order[self.starts[i]:self.ends[i]] for i in self.row_order.tolist()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        g = int(self.row_order[i])
        r = int(self.rows[g])
        lo, hi = self.p["offsets"][r:r + 2]
        ix = self.order[self.starts[g]:self.ends[g]]
        return {
            "ids": self.p["input_ids"][lo:hi].long(),
            "word_ids": self.p["word_ids"][lo:hi].long(),
            "focals": self.p["items"][ix, 1],
        }
