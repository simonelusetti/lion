"""Shared training-word categories and explicitly saved original-data subsets."""
from pathlib import Path
import torch


def ambiguity_categories(counts, threshold=0.0):
    """Classify each word type as 0=unseen, 1=seen-unambiguous, 2=seen-ambiguous."""
    total = counts.sum(-1)
    valid = counts > 0 if threshold == 0 else (counts.double() >= threshold * total[:, None]) & (counts > 0)
    nlabels = valid.sum(-1)
    return torch.where(total == 0, 0, torch.where(nlabels <= 1, 1, 2)), nlabels


def cached_originals(source_run, originals_dir):
    """Load an explicitly saved fit subset and its frozen features, in bank order."""
    from .io import load_json, load_pt
    source_run, originals_dir = Path(source_run), Path(originals_dir)
    bank = load_pt(source_run / "prepare" / "sentences.pt")
    chosen = set(load_json(originals_dir / "subset.json")["source_ids"])
    rows = [r for r in bank["sets"]["train"] if r["source_id"] in chosen]
    raw = load_pt(originals_dir / "raw.pt")
    lengths = [len(r["focals"]) for r in rows]
    return bank, [{**r, "hidden": x} for r, x in zip(rows, raw["features"][:, 0].split(lengths))]
