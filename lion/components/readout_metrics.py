"""Retained capabilities from lion.certification.classify; provenance and consumers: archive/2026-11-29/capabilities.json."""
import torch
from lion.components.token_metadata import NER
from lion.components.token_metadata import SHARED
from lion.labels import LABELS
from lion.metrics import shared_label
from lion.components.readouts import metric_vectors

def span_counts(predictions, gold, sentence, source_labels, target_labels, shared=False):

    def types(labels):
        if shared:
            return [shared_label(label) for label in labels]
        return [label[2:] if label.startswith(('B-', 'I-')) else label for label in labels]
    (source_types, target_types) = (types(source_labels), types(target_labels))
    vocabulary = {name: i + 1 for (i, name) in enumerate(sorted(set(source_types + target_types) - {'O'}))}
    vocabulary['O'] = 0
    source_type = torch.tensor([vocabulary[name] for name in source_types])
    target_type = torch.tensor([vocabulary[name] for name in target_types])
    ids = torch.cat((source_type[predictions], target_type[gold, None]), dim=1)
    begins = torch.cat((torch.tensor([label.startswith('B-') for label in source_labels])[predictions], torch.tensor([label.startswith('B-') for label in target_labels])[gold, None]), dim=1)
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
    return (matches.sum(0), counts[:-1], counts[-1])

def span_scores(predictions, gold, sentence, source_labels, target_labels, shared=False):
    (correct, predicted, expected) = span_counts(predictions, gold, sentence, source_labels, target_labels, shared=shared)
    return 2 * correct.double() / (predicted + expected).clamp_min(1)

def evaluate(logits, data, source, target, source_labels, space):
    gold = data['y']
    values = {}
    if space == 'shared_ner':
        target_labels = LABELS[target]
        values['span_f1'] = span_scores(logits.argmax(-1), gold, data['sentence'], source_labels, target_labels, shared=True)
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
        denominator = torch.bincount(gold, minlength=len(labels)) + torch.bincount(cells.flatten(), minlength=pred.shape[1] * len(labels)).view(-1, len(labels))
        values['entity_macro_f1'] = (2 * correct[:, 1:] / denominator[:, 1:].clamp_min(1)).mean(-1)
    else:
        labels = source_labels
        if source in (*NER, 'conll2000'):
            values['span_f1'] = span_scores(logits.argmax(-1), gold, data['sentence'], labels, labels)
    values.update(metric_vectors(logits, gold, len(labels)))
    return values
