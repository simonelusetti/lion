"""Retained capabilities from lion.certification.selector; provenance and consumers: archive/2026-11-29/capabilities.json."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from lion.runtime import autocast
from lion.components.frozen_data import focal_vectors

def chunk_size(ids, cfg, max_rows=None):
    limit = cfg.runtime.focal_chunk if max_rows is None else max_rows
    return max(1, min(limit, cfg.runtime.attention_budget // ids.shape[1] ** 2))

def focal_batches(batches, task, cfg):
    device = cfg.runtime.device
    for batch in batches:
        labeled = batch['gold'][task] >= 0
        focals = batch['focal'][labeled].to(device, non_blocking=True)
        owners = batch['owner'][labeled]
        lengths = batch['lengths'][owners]
        word_lengths = batch['word_counts'][owners]
        sentences = batch['sentence'][labeled]
        groups = batch['group'][labeled].to(device, non_blocking=True) if 'group' in batch else None
        gold = batch['gold'][task][labeled].to(device, non_blocking=True)
        (ids, attention, word_ids, hidden, counts) = (batch[key].to(device, non_blocking=True) for key in ('ids', 'attention', 'word_ids', 'hidden', 'word_counts'))
        chunk = chunk_size(ids, cfg)
        pad = -len(focals) % chunk
        widths = F.pad(lengths, (0, pad)).view(-1, chunk).amax(dim=1).tolist()
        word_widths = F.pad(word_lengths, (0, pad)).view(-1, chunk).amax(dim=1).tolist()
        source = owners.tolist()
        owners = owners.to(device, non_blocking=True)
        for (start, width, word_width) in zip(range(0, len(focals), chunk), widths, word_widths):
            stop = min(start + chunk, len(focals))
            part = slice(start, stop)
            (first, last) = (source[start], source[stop - 1])
            owner = owners[part]
            yield {'ids': ids[owner, :width], 'attention': attention[owner, :width], 'word_ids': word_ids[owner, :width], 'hidden': hidden[first:last + 1, :word_width], 'focal': focals[part], 'owner': owner - first, 'counts': counts[owner], 'sentence': sentences[part], 'gold': gold[part], 'group': None if groups is None else groups[part]}

@torch.no_grad()
def mlm_probabilities(encoder, ids, attention, positions, special, cfg):
    with autocast(cfg):
        logits = encoder(ids, attention, positions, mlm=True)['logits'].float()
    logits[..., special['excluded']] = -torch.inf
    return logits.softmax(-1)

@torch.no_grad()
def independent_fills(encoder, ids, attention, drop, draws, special, cfg, rng):
    """Sample from the kept pieces and same-length mask slots in one MLM pass."""
    fill = ids[:, None].expand(-1, draws, -1).transpose(1, 2).clone()
    active = drop.any(-1).nonzero().flatten()
    batch_rows = min(chunk_size(ids, cfg), max(1, cfg.runtime.mlm_position_budget // ids.shape[1]))
    for rows in active.split(batch_rows):
        if not len(rows):
            continue
        masked = ids[rows].masked_fill(drop[rows], special['mask'])
        positions = drop[rows]
        probabilities = mlm_probabilities(encoder, masked, attention[rows], positions, special, cfg)
        (owner, column) = positions.nonzero(as_tuple=True)
        fill[rows[owner], column] = torch.multinomial(probabilities, draws, replacement=True, generator=rng)
    return fill.transpose(1, 2)

def scorer_log_probs(scorer, features, cfg):
    with autocast(cfg):
        logits = scorer(features.float()[:, None]).squeeze(1).float()
    return logits.log_softmax(-1)

def draw_features(encoder, ids, attention, word_ids, focal, fills, cfg, gates=None, raw=None):
    (n, draws, _) = fills.shape
    owners = torch.arange(n, device=ids.device).repeat_interleave(draws)
    size = chunk_size(ids, cfg, cfg.runtime.selector_score_batch_size)
    parts = []

    def interpolate(ids, attention, word_ids, focal, replacements, gates):
        with autocast(cfg):
            return focal_vectors(encoder, ids, attention, word_ids, focal, replacements, gates)
    if raw is not None:
        features = raw[:, None].expand(-1, draws, -1).clone()
        (owner, draw) = (fills != ids[:, None]).any(-1).nonzero(as_tuple=True)
        if len(owner):
            keys = torch.cat((owner[:, None], fills[owner, draw]), dim=-1)
            (queries, inverse) = torch.unique(keys, dim=0, return_inverse=True)
            for query in queries.split(size):
                row = query[:, 0]
                with autocast(cfg):
                    parts.append(focal_vectors(encoder, query[:, 1:].contiguous(), attention[row], word_ids[row], focal[row]))
            features[owner, draw] = torch.cat(parts)[inverse]
        return features
    for (owner, replacement) in zip(owners.split(size), fills.flatten(0, 1).split(size)):
        if gates is None:
            with autocast(cfg):
                parts.append(focal_vectors(encoder, replacement, attention[owner], word_ids[owner], focal[owner]))
        else:
            args = (ids[owner], attention[owner], word_ids[owner], focal[owner], replacement, gates[owner])
            parts.append(checkpoint(interpolate, *args, use_reentrant=False) if cfg.runtime.activation_checkpointing else interpolate(*args))
    return torch.cat(parts).reshape(n, draws, -1)
