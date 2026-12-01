"""Retained capabilities from lion.guided_refinement.sampling_audit; provenance and consumers: archive/2026-11-29/capabilities.json."""

def key(row):
    return tuple(row['ids'].tolist())


def duplicate_counts(input_keys, source_ids, focal_spans):
    """Exact-input duplicate accounting for the planned matched pool comparisons.

    Keys contain non-padding model-input IDs. A focal example additionally
    includes its (start, end) span; reconstruction against a source is separate.
    Extracted counting convention: proposal_mechanisms.analyse.summary.
    """
    counts = {}
    by_source = {}
    focal_examples = set()
    for ids, source, focal in zip(input_keys, source_ids, focal_spans):
        counts[ids] = counts.get(ids, 0) + 1
        by_source.setdefault(source, set()).add(ids)
        focal_examples.add((ids, *focal))
    n = sum(counts.values())
    within_unique = sum(len(v) for v in by_source.values())
    return {'raw_items': n, 'global_distinct_inputs': len(counts),
            'global_duplicate_excess': n-len(counts),
            'within_source_distinct_sum': within_unique,
            'within_source_duplicate_excess': n-within_unique,
            'distinct_focal_examples': len(focal_examples)}


def source_first_sample(candidates, sources, count, rng):
    """Seeded random passes over sources, one item/source before second items."""
    import torch
    order=torch.randperm(len(candidates),generator=rng);group=sources[candidates];sorted_items=order[group[order].argsort(stable=True)];ids=group[sorted_items];begins=torch.cat((torch.ones(1,dtype=torch.bool),ids[1:]!=ids[:-1]));positions=torch.arange(len(order));rank=torch.empty_like(order);rank[sorted_items]=positions-torch.where(begins,positions,0).cummax(0).values
    return candidates[(rank.double()+torch.rand(len(order),generator=rng)).argsort()[:count]]
