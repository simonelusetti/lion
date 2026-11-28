"""Retained capabilities from lion.proposal_mechanisms.train_pilot; provenance and consumers: archive/2026-11-29/capabilities.json."""
import torch
from tagger.ensemble import IndependentReadouts
from lion.components.utilities import absolute
from lion.components.utilities import write_csv
from lion.components import frozen_data as data
from lion.components.readouts import predict
from lion.components.readout_metrics import evaluate
from lion.components.readout_metrics import span_counts
from lion.labels import LABELS
from lion.components import proposals as generate

def head_names(cfg):
    return ('baseline', *cfg.mechanism_pilot.get('arms', generate.ARMS))

def augmentation_features(cfg, name):
    frames = [torch.load(root(cfg) / 'generate' / name / f'accepted_features_draw{draw}.pt', mmap=True, weights_only=False) for draw in range(cfg.mechanism_pilot.get('feature_draws', cfg.mechanisms.draws))]
    return {key: torch.cat([f[key] for f in frames]) for key in ('features', 'y')}

def root(cfg):
    return absolute(cfg.mechanism_pilot.results)

def train(cfg, output):
    from lion.pools import fit_readouts
    raw = torch.load(root(cfg) / 'prepare/raw.pt', mmap=True, weights_only=False)
    bank = data.load(cfg)
    labels = bank['labels']['ner']
    full = torch.load(data.paths(cfg) / 'scorer/full_features.pt', mmap=True, weights_only=False)
    validation = data.readout_data(bank['sets']['validation'], full['validation'], 'ner')
    names = head_names(cfg)
    aug = [augmentation_features(cfg, name) for name in names[1:]]
    result = fit_readouts(raw, aug, validation, cfg, output, names[1:], len(labels), cfg.augmentation.seeds, include_baseline=True)
    records = []
    for seed in cfg.augmentation.seeds:
        folder = output / f'seed{seed}'
        saved = torch.load(folder / 'model.pt', weights_only=False)
        core = IndependentReadouts(cfg.tagger, 768, len(labels), len(names)).to(cfg.runtime.device)
        core.load_state_dict(saved['state'])
        scores = evaluate(predict(core, validation, cfg), validation, 'fewnerd', 'fewnerd', labels, 'native')
        for (h, name) in enumerate(names):
            records.append({'seed': seed, 'head': name, 'epoch': int(saved['epoch'][h]), **{k: float(v[h]) for (k, v) in scores.items()}})
    write_csv(output / 'dev_per_seed.csv', records)
    return result

@torch.no_grad()
def test(cfg, output):
    evaluation = torch.load(absolute(cfg.grid_pilot.evaluation_cache), mmap=True, weights_only=False)
    labels = evaluation['labels']
    records = []
    for seed in cfg.augmentation.seeds:
        saved = torch.load(root(cfg) / 'train' / f'seed{seed}' / 'model.pt', weights_only=False)
        core = IndependentReadouts(cfg.tagger, 768, len(labels), len(head_names(cfg))).to(cfg.runtime.device)
        core.load_state_dict(saved['state'])
        core.eval()
        for (split, item) in evaluation['sets'].items():
            if split == 'validation':
                continue
            part = item['data']
            target = item['target']
            logits = predict(core, part, cfg)
            for space in ['native', 'shared_ner'] if split == 'id' else ['shared_ner']:
                scores = evaluate(logits, part, 'fewnerd', target, labels, space)
                (c, p, e) = span_counts(logits.argmax(-1), part['y'], part['sentence'], labels, LABELS[target] if space == 'shared_ner' else labels, shared=space == 'shared_ner')
                for (h, name) in enumerate(head_names(cfg)):
                    records.append({'seed': seed, 'head': name, 'target': target, 'space': space, 'span_f1': float(scores['span_f1'][h]), 'accuracy': float(scores['accuracy'][h]), 'precision': float(c[h] / p[h].clamp_min(1)), 'recall': float(c[h] / e.clamp_min(1))})
            torch.save({'logits': logits, 'gold': part['y'], 'sentence': part['sentence'], 'heads': head_names(cfg)}, output / f'seed{seed}_{split}.pt')
    summary = []
    for (target, space) in sorted({(r['target'], r['space']) for r in records}):
        baseline = torch.tensor([r['span_f1'] for r in records if (r['target'], r['space'], r['head']) == (target, space, 'baseline')])
        for name in head_names(cfg):
            score = torch.tensor([r['span_f1'] for r in records if (r['target'], r['space'], r['head']) == (target, space, name)])
            d = score - baseline
            summary.append({'target': target, 'space': space, 'head': name, 'mean_span_f1': float(score.mean()), 'seed_sd': float(score.std()), 'paired_delta_vs_baseline': float(d.mean()), 'paired_delta_seed_sd': float(d.std())})
    write_csv(output / 'per_seed.csv', records)
    write_csv(output / 'summary.csv', summary)
    return {'evaluations': len(records)}
