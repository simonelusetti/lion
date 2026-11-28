"""Retained capabilities from lion.independent_judge.run; provenance and consumers: archive/2026-11-29/capabilities.json."""
from lion.components.utilities import absolute
from lion.components import students as students

def evaluation(cfg, output):
    students.test(cfg, output)
    return evaluation_from_logits(cfg, output, output)

def evaluation_from_logits(cfg, output, logits_root):
    from lion.eval import evaluate_cached_spans
    return evaluate_cached_spans(absolute(cfg.grid_pilot.evaluation_cache), cfg.augmentation.seeds, output, logits_root)
