"""MLM context augmentation, steering probabilities, duplicate/source-first sampling, and cross-fitted cells."""
import time
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from .data import BucketBatches
from .encoder import focal_vectors
from .runtime import autocast

PATTERNS = ("word", "context", "both")
CELLS = tuple(f"{p}_{y}" for p in PATTERNS for y in ("same", "flip"))


def word_to_pieces(values, word_ids, special):
    return torch.where(word_ids >= 0, values.gather(1, word_ids.clamp_min(0)), special)


def chunk_size(ids, cfg, max_rows=None):
    limit = cfg.runtime.focal_chunk if max_rows is None else max_rows
    return max(1, min(limit, cfg.runtime.attention_budget // ids.shape[1]**2))


def focal_batches(batches, task, cfg):
    device = cfg.runtime.device
    for batch in batches:
        labeled = batch["gold"][task] >= 0
        focals = batch["focal"][labeled].to(device, non_blocking=True)
        owners = batch["owner"][labeled]
        lengths = batch["lengths"][owners]
        word_lengths = batch["word_counts"][owners]
        sentences = batch["sentence"][labeled]
        groups = batch["group"][labeled].to(device, non_blocking=True) if "group" in batch else None
        gold = batch["gold"][task][labeled].to(device, non_blocking=True)
        ids, attention, word_ids, hidden, counts = (
            batch[key].to(device, non_blocking=True) for key in ("ids", "attention", "word_ids", "hidden", "word_counts")
        )
        chunk = chunk_size(ids, cfg)
        pad = -len(focals) % chunk
        widths = F.pad(lengths, (0, pad)).view(-1, chunk).amax(dim=1).tolist()
        word_widths = F.pad(word_lengths, (0, pad)).view(-1, chunk).amax(dim=1).tolist()
        source = owners.tolist()
        owners = owners.to(device, non_blocking=True)
        for start, width, word_width in zip(range(0, len(focals), chunk), widths, word_widths):
            stop = min(start + chunk, len(focals))
            part = slice(start, stop)
            first, last = source[start], source[stop - 1]
            owner = owners[part]
            yield {
                "ids": ids[owner, :width], "attention": attention[owner, :width],
                "word_ids": word_ids[owner, :width], "hidden": hidden[first:last + 1, :word_width],
                "focal": focals[part], "owner": owner - first, "counts": counts[owner],
                "sentence": sentences[part], "gold": gold[part],
                "group": None if groups is None else groups[part],
            }


@torch.no_grad()
def mlm_probabilities(encoder, ids, attention, positions, special, cfg):
    with autocast(cfg):
        logits = encoder(ids, attention, positions, mlm=True)["logits"].float()
    logits[..., special["excluded"]] = -torch.inf
    return logits.softmax(-1)


@torch.no_grad()
def independent_fills(encoder, ids, attention, drop, draws, special, cfg, rng):
    """Sample from kept pieces and same-length mask slots in one parallel MLM pass."""
    fill = ids[:, None].expand(-1, draws, -1).transpose(1, 2).clone()
    active = drop.any(-1).nonzero().flatten()
    batch_rows = min(chunk_size(ids, cfg), max(1, cfg.runtime.mlm_position_budget // ids.shape[1]))
    for rows in active.split(batch_rows):
        if not len(rows):
            continue
        masked = ids[rows].masked_fill(drop[rows], special["mask"])
        positions = drop[rows]
        probabilities = mlm_probabilities(encoder, masked, attention[rows], positions, special, cfg)
        owner, column = positions.nonzero(as_tuple=True)
        fill[rows[owner], column] = torch.multinomial(probabilities, draws, replacement=True, generator=rng)
    return fill.transpose(1, 2)


def scorer_log_probs(scorer, features, cfg):
    with autocast(cfg):
        logits = scorer(features.float()[:, None]).squeeze(1).float()
    return logits.log_softmax(-1)


def draw_features(encoder, ids, attention, word_ids, focal, fills, cfg, gates=None, raw=None):
    n, draws, _ = fills.shape
    owners = torch.arange(n, device=ids.device).repeat_interleave(draws)
    size = chunk_size(ids, cfg, cfg.runtime.selector_score_batch_size)
    parts = []

    def interpolate(ids, attention, word_ids, focal, replacements, gates):
        with autocast(cfg):
            return focal_vectors(encoder, ids, attention, word_ids, focal, replacements, gates)

    if raw is not None:
        features = raw[:, None].expand(-1, draws, -1).clone()
        owner, draw = (fills != ids[:, None]).any(-1).nonzero(as_tuple=True)
        if len(owner):
            keys = torch.cat((owner[:, None], fills[owner, draw]), dim=-1)
            queries, inverse = torch.unique(keys, dim=0, return_inverse=True)
            for query in queries.split(size):
                row = query[:, 0]
                with autocast(cfg):
                    parts.append(focal_vectors(encoder, query[:, 1:].contiguous(), attention[row], word_ids[row], focal[row]))
            features[owner, draw] = torch.cat(parts)[inverse]
        return features
    for owner, replacement in zip(owners.split(size), fills.flatten(0, 1).split(size)):
        if gates is None:
            with autocast(cfg):
                parts.append(focal_vectors(encoder, replacement, attention[owner], word_ids[owner], focal[owner]))
        else:
            args = (ids[owner], attention[owner], word_ids[owner], focal[owner], replacement, gates[owner])
            parts.append(checkpoint(interpolate, *args, use_reentrant=False) if cfg.runtime.activation_checkpointing else interpolate(*args))
    return torch.cat(parts).reshape(n, draws, -1)


def steering_probabilities(reward, rule):
    """Chi-squared regularized candidate-selection distribution (uniform, greedy, or lambda*)."""
    r = reward.double()
    m = r.shape[-1]
    error = r.new_zeros(len(r))
    if rule == "uniform":
        p = torch.full_like(r, 1 / m)
    elif rule == "greedy":
        p = (r == r.max(-1, keepdim=True).values).double()
        p /= p.sum(-1, keepdim=True)
    else:
        lam = float(rule.removeprefix("lambda"))
        values = r.sort(dim=-1, descending=True).values
        k = torch.arange(1, m + 1, device=r.device, dtype=r.dtype)[None]
        thresholds = (values.cumsum(-1) - 2 * lam * m) / k
        active = torch.where(values > thresholds, k, 0).amax(-1).long()
        nu = thresholds.gather(1, (active - 1)[:, None])
        p = (r - nu).clamp_min(0) / (2 * lam * m)
        error = (p.sum(-1) - 1).abs()
        p /= p.sum(-1, keepdim=True)
    divergence = ((p - 1 / m).square() * m).sum(-1)
    effective = 1 / p.square().sum(-1)
    return p, divergence, effective, error


def exact_original(current, original, attention):
    return ((current == original) | ~attention).all(-1)


def input_key(row):
    return tuple(row["ids"].tolist())


def duplicate_counts(input_keys, source_ids, focal_spans):
    counts, by_source, focal_examples = {}, {}, set()
    for ids, source, focal in zip(input_keys, source_ids, focal_spans):
        counts[ids] = counts.get(ids, 0) + 1
        by_source.setdefault(source, set()).add(ids)
        focal_examples.add((ids, *focal))
    n = sum(counts.values())
    within_unique = sum(len(v) for v in by_source.values())
    return {
        "raw_items": n, "global_distinct_inputs": len(counts),
        "global_duplicate_excess": n - len(counts),
        "within_source_distinct_sum": within_unique,
        "within_source_duplicate_excess": n - within_unique,
        "distinct_focal_examples": len(focal_examples),
    }


def source_first_sample(candidates, sources, count, rng):
    """Seeded random passes over sources, taking one item per source before second items."""
    order = torch.randperm(len(candidates), generator=rng)
    group = sources[candidates]
    sorted_items = order[group[order].argsort(stable=True)]
    ids = group[sorted_items]
    begins = torch.cat((torch.ones(1, dtype=torch.bool), ids[1:] != ids[:-1]))
    positions = torch.arange(len(order))
    rank = torch.empty_like(order)
    rank[sorted_items] = positions - torch.where(begins, positions, 0).cummax(0).values
    return candidates[(rank.double() + torch.rand(len(order), generator=rng)).argsort()[:count]]


# ---------------------------------------------------------------------------
# Cross-fitted word/context cell proposal and scoring
# ---------------------------------------------------------------------------

def collate_cells(rows):
    width = max(len(r["ids"]) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    wid = torch.full_like(ids, -1)
    for i, r in enumerate(rows):
        n = len(r["ids"])
        ids[i, :n] = r["ids"]
        wid[i, :n] = r["word_ids"]
    return {
        "ids": ids, "word_ids": wid,
        "lengths": torch.tensor([len(r["ids"]) for r in rows]),
        "focal": torch.tensor([r["focal"] for r in rows]),
        "gold": torch.tensor([r["gold"] for r in rows]),
        "fold": torch.tensor([r["fold"] for r in rows]),
        "anchor": torch.tensor([r["anchor"] for r in rows]),
    }


def cell_batches(rows, cfg):
    sampler = BucketBatches([len(r["ids"]) for r in rows], cfg.crossfit.anchor_batch_size,
                            True, cfg.crossfit.generation_seed)

    class Bounded:
        def __iter__(self):
            for indices in sampler:
                L = max(len(rows[i]["ids"]) for i in indices)
                W = max(int(rows[i]["word_ids"].max()) + 1 for i in indices)
                size = max(1, min(len(indices), cfg.crossfit.attention_budget // (L * L),
                                  cfg.crossfit.masked_position_budget // max(1, W)))
                for start in range(0, len(indices), size):
                    yield indices[start:start + size]

    return DataLoader(rows, batch_sampler=Bounded(), collate_fn=collate_cells,
                      num_workers=cfg.runtime.workers, pin_memory=str(cfg.runtime.device).startswith("cuda"))


@torch.no_grad()
def propose_cell(batch, pattern, encoder, allowed, cfg, rng, draws, word_cache=None):
    ids, wid = batch["ids"], batch["word_ids"]
    B, L = ids.shape
    device = ids.device
    positions = torch.arange(L, device=device)[None]
    attention = positions < batch["lengths"][:, None]
    ordinary = wid >= 0
    focal = batch["focal"]
    W = int(wid.max()) + 1
    word = torch.arange(W, device=device)[None]
    word_counts = torch.zeros(B, W, device=device, dtype=torch.long).scatter_add_(1, wid.clamp_min(0), ordinary.long())
    first = ordinary & torch.cat((torch.ones(B, 1, device=device, dtype=torch.bool), wid[:, 1:] != wid[:, :-1]), 1)
    first_ids = torch.zeros(B, W, device=device, dtype=torch.long).scatter_add_(1, wid.clamp_min(0), ids * first)
    eligible = (word_counts > 0) & (word != focal[:, None])
    selected = torch.zeros_like(eligible)
    if pattern != 0:
        n = torch.floor(eligible.sum(-1) * cfg.crossfit.context_fraction + 0.5).long().clamp_min(1)
        ranks = torch.rand(eligible.shape, device=device, generator=rng).masked_fill(~eligible, torch.inf).argsort(-1).argsort(-1)
        selected = eligible & (ranks < n[:, None])
    if pattern != 1:
        selected.scatter_(1, focal[:, None], True)
    dropped = ordinary & selected.gather(1, wid.clamp_min(0))
    keep = attention & (~dropped | first)
    new_position = keep.long().cumsum(-1) - 1
    lengths = keep.sum(-1)
    width = int(lengths.max())
    owner = torch.arange(B, device=device)[:, None].expand_as(ids)
    masked = torch.zeros(B, width, device=device, dtype=torch.long)
    new_wid = torch.full_like(masked, -1)
    mask = torch.zeros_like(masked, dtype=torch.bool)
    masked[owner[keep], new_position[keep]] = torch.where(dropped, torch.full_like(ids, 103), ids)[keep]
    new_wid[owner[keep], new_position[keep]] = wid[keep]
    mask[owner[keep], new_position[keep]] = (dropped & first)[keep]
    new_attention = torch.arange(width, device=device)[None] < lengths[:, None]
    if pattern == 0 and word_cache is not None:
        slots = word_cache["slots"]
        missing = ~word_cache["ready"][slots]
        if missing.any():
            with autocast(cfg):
                logits = encoder(masked[missing], new_attention[missing], mask[missing], mlm=True)["logits"].float()
            logits[:, ~allowed] = -torch.inf
            word_cache["probabilities"][slots[missing]] = logits.softmax(-1)
            word_cache["ready"][slots[missing]] = True
        probabilities = word_cache["probabilities"][slots]
    else:
        with autocast(cfg):
            logits = encoder(masked, new_attention, mask, mlm=True)["logits"].float()
        logits[:, ~allowed] = -torch.inf
        probabilities = logits.softmax(-1)
    sample = torch.multinomial(probabilities, draws, replacement=True, generator=rng)
    candidates = masked[:, None].expand(-1, draws, -1).clone()
    mo, mp = mask.nonzero(as_tuple=True)
    candidates[mo, :, mp] = sample
    mw = new_wid[mo, mp]
    changed = (word_counts[mo, mw, None] != 1) | (sample != first_ids[mo, mw, None])
    changes = torch.zeros(B, draws, W, device=device, dtype=torch.bool)
    changes[mo, :, mw] = changed
    word_changed = changes.gather(2, focal[:, None, None].expand(-1, draws, 1)).squeeze(-1)
    context_changed = (changes & (word != focal[:, None])[:, None]).any(-1)
    valid = (word_changed if pattern != 1 else ~word_changed) & (context_changed if pattern != 0 else ~context_changed)
    return candidates, new_wid, lengths, valid, word_changed, context_changed


@torch.no_grad()
def score_cells(candidates, wid, lengths, focal, fold, encoder, teachers, cfg):
    B, K, L = candidates.shape
    flat = candidates.flatten(0, 1)
    words = wid[:, None].expand(-1, K, -1).reshape(-1, L)
    length = lengths.repeat_interleave(K)
    f = focal.repeat_interleave(K)
    teacher = 1 - fold.repeat_interleave(K)
    probabilities = torch.empty(B * K, teachers[0].output_bias.shape[-1], device=flat.device)
    size = max(1, min(cfg.crossfit.score_batch_size, cfg.crossfit.attention_budget // (L * L)))
    for start in range(0, len(flat), size):
        end = min(len(flat), start + size)
        position = words[start:end] == f[start:end, None]
        attention = torch.arange(L, device=flat.device)[None] < length[start:end, None]
        with autocast(cfg):
            h = encoder(flat[start:end], attention, position)["features"].float()
        owners = position.nonzero(as_tuple=True)[0]
        x = h.new_zeros(end - start, h.shape[-1]).index_add_(0, owners, h) / position.sum(-1)[:, None]
        for t, model in enumerate(teachers):
            take = teacher[start:end] == t
            if take.any():
                with autocast(cfg):
                    p = model(x[take, None]).squeeze(1).float().softmax(-1)
                probabilities[start:end][take] = p
    confidence, prediction = probabilities.max(-1)
    return prediction.reshape(B, K), confidence.reshape(B, K)


@torch.no_grad()
def score_new_cells(candidates, wid, lengths, focal, fold, valid, encoder, teachers, cfg, cache=None):
    """Skip reconstructions and repeated queries without changing IID sampling."""
    B, K, L = candidates.shape
    device = candidates.device
    prediction = torch.full((B, K), -1, dtype=torch.long, device=device)
    confidence = torch.zeros(B, K, device=device)
    pairs = valid.nonzero()
    if not len(pairs):
        return prediction, confidence, 0
    if cache is None:
        keys = torch.cat((pairs[:, :1], candidates[pairs[:, 0], pairs[:, 1]]), 1)
        unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
        owner, queries = unique[:, 0], unique[:, 1:]
        pred, conf = score_cells(queries[:, None], wid[owner], lengths[owner], focal[owner], fold[owner], encoder, teachers, cfg)
        prediction[pairs[:, 0], pairs[:, 1]] = pred[:, 0][inverse]
        confidence[pairs[:, 0], pairs[:, 1]] = conf[:, 0][inverse]
        return prediction, confidence, len(unique)
    position = (wid == focal[:, None]).long().argmax(-1)
    tokens = candidates.gather(2, position[:, None, None].expand(-1, K, 1)).squeeze(-1)
    slots = cache["slots"]
    known = cache["prediction"][slots[:, None], tokens]
    unknown = valid & (known < 0)
    new = unknown.nonzero()
    encoded = 0
    if len(new):
        keys = slots[new[:, 0]] * cache["prediction"].shape[1] + tokens[new[:, 0], new[:, 1]]
        unique, inverse = torch.unique(keys, return_inverse=True)
        first = torch.full((len(unique),), len(new), device=device, dtype=torch.long)
        first.scatter_reduce_(0, inverse, torch.arange(len(new), device=device), reduce="amin")
        owner, draw = new[first, 0], new[first, 1]
        pred, conf = score_cells(candidates[owner, draw][:, None], wid[owner], lengths[owner],
                                 focal[owner], fold[owner], encoder, teachers, cfg)
        cache["prediction"][slots[owner], tokens[owner, draw]] = pred[:, 0].short()
        cache["confidence"][slots[owner], tokens[owner, draw]] = conf[:, 0]
        encoded = len(unique)
    prediction[valid] = cache["prediction"][slots[:, None], tokens][valid].long()
    confidence[valid] = cache["confidence"][slots[:, None], tokens][valid]
    return prediction, confidence, encoded


@torch.no_grad()
def fill_cell_batch(batch, encoder, teachers, allowed, cfg, rng, max_proposals):
    device = cfg.runtime.device
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    B, L = b["ids"].shape
    found = torch.zeros(B, 6, dtype=torch.bool, device=device)
    output_ids = torch.zeros(B, 6, L, dtype=torch.int32, device=device)
    output_wid = torch.full_like(output_ids, -1)
    lengths = torch.zeros(B, 6, dtype=torch.long, device=device)
    labels = torch.full_like(lengths, -1)
    confidence = torch.zeros(B, 6, device=device)
    accepted_at = torch.zeros_like(lengths)
    attempts = torch.zeros(B, 3, device=device, dtype=torch.long)
    changed_rejections = torch.zeros_like(attempts)
    low_confidence = torch.zeros_like(attempts)
    start = time.monotonic()
    for pattern in range(3):
        possible = torch.ones(B, device=device, dtype=torch.bool) if pattern == 0 else b["word_ids"].max(-1).values >= 1
        for step in range(0, max_proposals, cfg.crossfit.draws_per_mask):
            pending = (~found[:, 2 * pattern:2 * pattern + 2].all(-1)) & possible
            active = pending.nonzero().flatten()
            if not len(active):
                break
            sub = {k: v[active] for k, v in b.items()}
            draws = min(cfg.crossfit.draws_per_mask, max_proposals - step)
            candidates, wid, lens, valid, _, _ = propose_cell(sub, pattern, encoder, allowed, cfg, rng, draws)
            pred, conf = score_cells(candidates, wid, lens, sub["focal"], sub["fold"], encoder, teachers, cfg)
            attempts[active, pattern] += draws
            changed_rejections[active, pattern] += (~valid).sum(-1)
            low_confidence[active, pattern] += (valid & (conf < cfg.crossfit.threshold)).sum(-1)
            for flip in (0, 1):
                cell = 2 * pattern + flip
                accept = valid & (conf >= cfg.crossfit.threshold) & ((pred != sub["gold"][:, None]) == bool(flip)) & (~found[active, cell, None])
                first = torch.where(accept, torch.arange(draws, device=device), draws).amin(-1)
                chosen = first < draws
                a, j, local = active[chosen], first[chosen], chosen.nonzero().flatten()
                width = candidates.shape[-1]
                found[a, cell] = True
                output_ids[a, cell, :width] = candidates[local, j].int()
                output_wid[a, cell, :width] = wid[local].int()
                lengths[a, cell] = lens[local]
                labels[a, cell] = pred[local, j]
                confidence[a, cell] = conf[local, j]
                accepted_at[a, cell] = step + j + 1
            if str(cfg.runtime.device).startswith("cuda"):
                torch.cuda.synchronize()
            if cfg.crossfit.batch_pause_seconds:
                time.sleep(cfg.crossfit.batch_pause_seconds)
    anchor, cell = found.nonzero(as_tuple=True)
    lens = lengths[anchor, cell]
    valid = torch.arange(L, device=device)[None] < lens[:, None]
    offsets = torch.cat((lens.new_zeros(1), lens.cumsum(0)))
    return {
        "anchor": b["anchor"][anchor].cpu(), "cell": cell.cpu(), "focal": b["focal"][anchor].cpu(),
        "source_gold": b["gold"][anchor].cpu(), "teacher": (1 - b["fold"][anchor]).cpu(),
        "y": labels[anchor, cell].cpu(), "confidence": confidence[anchor, cell].cpu(),
        "accepted_at": accepted_at[anchor, cell].cpu(),
        "input_ids": output_ids[anchor, cell][valid].cpu(), "word_ids": output_wid[anchor, cell][valid].cpu(),
        "offsets": offsets.cpu(), "batch_anchors": b["anchor"].cpu(), "found": found.cpu(),
        "attempts": attempts.cpu(), "change_rejections": changed_rejections.cpu(),
        "low_confidence": low_confidence.cpu(), "seconds": time.monotonic() - start,
    }
