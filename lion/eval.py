"""Vectorized classification, span, slice, pair, and paired-seed evaluation."""
from collections import defaultdict
import math

import torch
from seqeval.metrics import f1_score as span_f1
from sklearn.metrics import classification_report, f1_score

from .tasks import LABELS, SHARED_NER, TASKS, shared_label, shared_mapping
from .io import load_pt, read_csv, write_csv


def bio(tags):
    previous = "O"
    output = []
    for tag in tags:
        output.append("O" if tag == "O" else ("I-" if tag == previous else "B-") + tag)
        previous = tag
    return output


def scores(logits, targets, counts, labels, dataset):
    prediction = logits.argmax(-1)
    report = classification_report(
        targets.tolist(), prediction.tolist(), labels=list(range(len(labels))),
        target_names=labels, output_dict=True, zero_division=0,
    )
    result = {
        "accuracy": float((prediction == targets).float().mean()),
        "macro_f1": report["macro avg"]["f1-score"],
        "cross_entropy": float(torch.nn.functional.cross_entropy(logits.float(), targets)),
        "per_class": report,
    }
    if "O" in labels:
        outside = labels.index("O")
        result["entity_f1"] = float(f1_score(
            (targets != outside).tolist(), (prediction != outside).tolist(), zero_division=0,
        ))
    if TASKS[dataset]["has_spans"]:
        is_bio = TASKS[dataset]["is_bio"]
        gold = [[labels[index] for index in row] for row in targets.split(counts)]
        pred = [[labels[index] for index in row] for row in prediction.split(counts)]
        if not is_bio:
            gold, pred = list(map(bio, gold)), list(map(bio, pred))
        result["span_f1"] = float(span_f1(gold, pred, zero_division=0))
    return result


def transfer_scores(logits, targets, counts, source_labels, target_labels):
    source = shared_mapping(source_labels)
    target = shared_mapping(target_labels)
    pred, gold = source[logits.argmax(-1)], target[targets]

    def spans(sequence, names):
        tags = [names[int(index)] for index in sequence]
        if any(tag.startswith(("B-", "I-")) for tag in names):
            return [tag[:2] + shared_label(tag) if shared_label(tag) != "O" else "O" for tag in tags]
        return bio([shared_label(tag) for tag in tags])

    gold_spans = [spans(row, target_labels) for row in targets.split(counts)]
    pred_spans = [spans(row, source_labels) for row in logits.argmax(-1).split(counts)]
    return {
        "accuracy": float((pred == gold).float().mean()),
        "macro_f1": float(f1_score(gold, pred, labels=range(len(SHARED_NER)), average="macro", zero_division=0)),
        "entity_macro_f1": float(f1_score(gold, pred, labels=[1, 2, 3], average="macro", zero_division=0)),
        "span_f1": float(span_f1(gold_spans, pred_spans, zero_division=0)),
    }


def metric_vectors(logits, target, num_labels):
    """Vectorized [N, H, K] token classification metrics across H heads."""
    n, conditions, _ = logits.shape
    prediction = logits.argmax(-1)
    offsets = torch.arange(conditions)[None] * num_labels * num_labels
    cells = target[:, None] * num_labels + prediction + offsets
    confusion = torch.bincount(cells.flatten(), minlength=conditions * num_labels * num_labels)
    confusion = confusion.reshape(conditions, num_labels, num_labels).float()
    correct = confusion.diagonal(dim1=-2, dim2=-1)
    wanted, predicted = confusion.sum(-1), confusion.sum(-2)
    ce = -logits.log_softmax(-1).gather(-1, target[:, None, None].expand(-1, conditions, 1)).squeeze(-1).mean(0)
    return {
        "accuracy": correct.sum(-1) / n,
        "macro_f1": (2 * correct / (wanted + predicted).clamp_min(1)).mean(-1),
        "balanced_accuracy": (correct / wanted.clamp_min(1)).mean(-1),
        "cross_entropy": ce,
    }


def span_counts(predictions, gold, sentence, source_labels, target_labels=None, shared=False):
    target_labels = source_labels if target_labels is None else target_labels

    def types(labels):
        if shared:
            return [shared_label(label) for label in labels]
        return [label[2:] if label.startswith(("B-", "I-")) else label for label in labels]

    source_types, target_types = types(source_labels), types(target_labels)
    vocabulary = {name: i + 1 for i, name in enumerate(sorted(set(source_types + target_types) - {"O"}))}
    vocabulary["O"] = 0
    source_type = torch.tensor([vocabulary[name] for name in source_types])
    target_type = torch.tensor([vocabulary[name] for name in target_types])
    ids = torch.cat((source_type[predictions], target_type[gold, None]), dim=1)
    begins = torch.cat((
        torch.tensor([label.startswith("B-") for label in source_labels])[predictions],
        torch.tensor([label.startswith("B-") for label in target_labels])[gold, None],
    ), dim=1)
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
    return matches.sum(0), counts[:-1], counts[-1]


def span_scores(predictions, gold, sentence, source_labels, target_labels=None, shared=False):
    correct, predicted, expected = span_counts(predictions, gold, sentence, source_labels, target_labels, shared)
    return 2 * correct.double() / (predicted + expected).clamp_min(1)


def evaluate_heads(logits, gold, sentence, source_labels, target_labels=None, shared=False, has_spans=True):
    """Evaluate [N, H, K] logits in native or shared NER space."""
    target_labels = source_labels if target_labels is None else target_labels
    values = {}
    if shared:
        if has_spans:
            values["span_f1"] = span_scores(logits.argmax(-1), gold, sentence, source_labels, target_labels, shared=True)
        src_map = shared_mapping(source_labels)
        tgt_map = shared_mapping(target_labels)
        probs = logits.softmax(-1)
        projected = probs.new_zeros(*logits.shape[:2], len(SHARED_NER))
        projected.scatter_add_(-1, src_map[None, None].expand_as(probs), probs)
        logits = projected.clamp_min(torch.finfo(projected.dtype).tiny).log()
        labels = SHARED_NER
        gold = tgt_map[gold]
        pred = logits.argmax(-1)
        offsets = torch.arange(pred.shape[1])[None] * len(labels)
        cells = pred + offsets
        correct = torch.bincount(cells[pred == gold[:, None]], minlength=pred.shape[1] * len(labels)).view(-1, len(labels))
        denom = (torch.bincount(gold, minlength=len(labels))
                 + torch.bincount(cells.flatten(), minlength=pred.shape[1] * len(labels)).view(-1, len(labels)))
        values["entity_macro_f1"] = (2 * correct[:, 1:] / denom[:, 1:].clamp_min(1)).mean(-1)
    else:
        labels = source_labels
        if has_spans:
            values["span_f1"] = span_scores(logits.argmax(-1), gold, sentence, labels, labels)
    values.update(metric_vectors(logits, gold, len(labels)))
    return values


def predict_tokens(logits, mapping=None, batch_size=8192):
    """Argmax [N, H, K] logits, optionally summing probabilities into shared classes first."""
    out = torch.empty(logits.shape[:2], dtype=torch.long)
    width = int(mapping.max()) + 1 if mapping is not None else None
    for start in range(0, len(logits), batch_size):
        chunk = logits[start:start + batch_size]
        if mapping is None:
            out[start:start + batch_size] = chunk.argmax(-1)
        else:
            probs = chunk.softmax(-1)
            projected = torch.zeros(*chunk.shape[:2], width, dtype=probs.dtype)
            projected.scatter_add_(-1, mapping[None, None].expand_as(probs), probs)
            out[start:start + batch_size] = projected.argmax(-1)
    return out


def f1_from_counts(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def grouped_counts(pred, gold, groups, num_groups, outside=0):
    valid = groups >= 0
    pred, gold, groups = pred[valid], gold[valid], groups[valid]
    heads = pred.shape[1]
    keys = groups[:, None] + torch.arange(heads)[None] * num_groups
    correct = pred == gold[:, None]

    def count(mask):
        return torch.bincount(keys[mask], minlength=heads * num_groups).reshape(heads, num_groups)

    non_o = gold[:, None] != outside
    return {
        "n": torch.bincount(groups, minlength=num_groups),
        "entity_n": torch.bincount(groups[gold != outside], minlength=num_groups),
        "correct": count(correct),
        "tp": count(correct & non_o),
        "fp": count(~correct & (pred != outside)),
        "fn": count(~correct & non_o),
    }


def slice_metrics(counts, head, group, baseline=0):
    n = int(counts["n"][group])
    v = {k: int(counts[k][head, group]) for k in ("tp", "fp", "fn")}
    b = {k: int(counts[k][baseline, group]) for k in ("tp", "fp", "fn")}
    return {
        "n": n,
        "accuracy": float(counts["correct"][head, group] / n) if n else None,
        "accuracy_gain": float((counts["correct"][head, group] - counts["correct"][baseline, group]) / n) if n else None,
        "token_micro_f1": f1_from_counts(**v) if n else None,
        "token_f1_gain": f1_from_counts(**v) - f1_from_counts(**b) if n else None,
        **v,
        **{f"baseline_{k}": t for k, t in b.items()},
    }


def pair_counts(word, gold, pred, sentence, num_classes, num_types):
    def cross(count):
        return (count.sum(-1).square() - count.square().sum(-1)) // 2

    n = torch.bincount(word * num_classes + gold, minlength=num_types * num_classes).reshape(num_types, num_classes)
    correct = gold == pred
    c = torch.bincount((word * num_classes + gold)[correct], minlength=num_types * num_classes).reshape(num_types, num_classes)
    eligible, both = cross(n), cross(c)
    keys, group = torch.unique(torch.stack((word, sentence), 1), dim=0, return_inverse=True)
    sn = torch.bincount(group * num_classes + gold, minlength=len(keys) * num_classes).reshape(-1, num_classes)
    sc = torch.bincount((group * num_classes + gold)[correct], minlength=len(keys) * num_classes).reshape(-1, num_classes)
    eligible.scatter_add_(0, keys[:, 0], -cross(sn))
    both.scatter_add_(0, keys[:, 0], -cross(sc))
    joint = torch.bincount((word * num_classes + pred) * num_classes + gold,
                           minlength=num_types * num_classes * num_classes).reshape(num_types, num_classes, num_classes)
    same_prediction = cross(joint).sum(-1)
    sj = torch.bincount((group * num_classes + pred) * num_classes + gold,
                        minlength=len(keys) * num_classes * num_classes).reshape(len(keys), num_classes, num_classes)
    same_prediction.scatter_add_(0, keys[:, 0], -cross(sj).sum(-1))
    supported = eligible > 0
    return {
        "eligible_unordered_pairs": int(eligible.sum()),
        "both_correct_pairs": int(both.sum()),
        "pair_accuracy": float(both.sum() / eligible.sum()) if supported.any() else None,
        "prediction_differs_rate": float(1 - same_prediction.sum() / eligible.sum()) if supported.any() else None,
        "ambiguous_word_types": int(supported.sum()),
        "word_macro_pair_accuracy": float((both[supported].double() / eligible[supported]).mean()) if supported.any() else None,
    }


def paired_summary(rows, keys, metrics, baseline=None, baseline_key="arm", seed_key="seed"):
    """Summarize per-seed rows with mean/SD/SE and optional paired differences vs baseline."""
    groups = defaultdict(list)
    by_seed = {}
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
        if baseline is not None:
            by_seed[(row[seed_key], *(row[k] for k in keys))] = row
    summary = []
    for key, values in groups.items():
        item = dict(zip(keys, key))
        item["seeds"] = len(values)
        if "n" in values[0]:
            item["n"] = sum(float(r["n"]) for r in values) / len(values)
        base_index = keys.index(baseline_key) if baseline is not None and baseline_key in keys else None
        for metric in metrics:
            vals = torch.tensor([float(r[metric]) for r in values if r[metric] is not None], dtype=torch.double)
            item[f"{metric}_mean"] = float(vals.mean()) if len(vals) else None
            item[f"{metric}_sd"] = float(vals.std()) if len(vals) > 1 else None
            item[f"{metric}_se"] = float(vals.std() / math.sqrt(len(vals))) if len(vals) > 1 else None
            if base_index is not None:
                base_key = list(key)
                base_key[base_index] = baseline
                deltas = [
                    float(r[metric]) - float(by_seed[(r[seed_key], *base_key)][metric])
                    for r in values
                    if r[metric] is not None and (r[seed_key], *base_key) in by_seed
                    and by_seed[(r[seed_key], *base_key)][metric] is not None
                ]
                if deltas:
                    d = torch.tensor(deltas, dtype=torch.double)
                    item[f"{metric}_paired_mean"] = float(d.mean())
                    item[f"{metric}_paired_sd"] = float(d.std()) if len(d) > 1 else None
                    item[f"{metric}_paired_se"] = float(d.std() / math.sqrt(len(d))) if len(d) > 1 else None
        summary.append(item)
    return summary


def rowkeys(sentence, max_length):
    position = torch.arange(len(sentence))
    begins = torch.ones(len(sentence), dtype=torch.bool)
    begins[1:] = sentence[1:] != sentence[:-1]
    offset = torch.where(begins, position, 0).cummax(0).values
    return sentence * (max_length + 1) + position - offset


def evaluate_cached_spans(evaluation_cache, seeds, output, logits_root):
    from seqeval.metrics import classification_report
    cache=load_pt(evaluation_cache);labels=cache['labels'];records=[];per_label=[]
    for seed in seeds:
        for split,item in cache['sets'].items():
            if split=='validation':continue
            saved=load_pt(logits_root/f'seed{seed}_{split}.pt');gold=item['data']['y'];sentence=item['data']['sentence'];_,counts=torch.unique_consecutive(sentence,return_counts=True);target=item['target']
            for space in (['native','shared_ner'] if split=='id' else ['shared_ner']):
                def tags(sequence,names,is_gold):
                    tags=[names[int(i)] for i in sequence]
                    if space=='shared_ner':tags=[('B-' if t.startswith('B-') else 'I-' if t.startswith('I-') else '')+shared_label(t) if shared_label(t)!='O' else 'O' for t in tags]
                    return tags if any(t.startswith(('B-','I-')) for t in tags) else bio(tags)
                target_names=labels if space=='native' else LABELS[target];truth=[tags(part,target_names,True) for part in gold.split(counts.tolist())]
                for h,name in enumerate(saved['heads']):
                    predictions=saved['logits'][:,h].argmax(-1);guess=[tags(part,labels,False) for part in predictions.split(counts.tolist())];report=classification_report(truth,guess,output_dict=True,zero_division=0);micro=report['micro avg']
                    records.append({'seed':seed,'head':name,'target':target,'space':space,'span_f1':micro['f1-score'],'precision':micro['precision'],'recall':micro['recall']})
                    for label,value in report.items():per_label.append({'seed':seed,'head':name,'target':target,'space':space,'label':label,**value})
    summary=[]
    for target,space in sorted({(r['target'],r['space']) for r in records}):
        for name in dict.fromkeys(r['head'] for r in records):
            selected=[r for r in records if (r['target'],r['space'],r['head'])==(target,space,name)];scores=torch.tensor([r['span_f1'] for r in selected]);delta=torch.tensor([r['span_f1']-next(b['span_f1'] for b in records if (b['seed'],b['target'],b['space'],b['head'])==(r['seed'],target,space,'baseline')) for r in selected]);summary.append({'head':name,'target':target,'space':space,'mean_span_f1':float(scores.mean()),'seed_sd':float(scores.std()),'paired_delta_vs_baseline':float(delta.mean()),'paired_delta_seed_sd':float(delta.std())})
    label_summary=[]
    for name,target,space,label in sorted({(r['head'],r['target'],r['space'],r['label']) for r in per_label}):
        selected=[r for r in per_label if (r['head'],r['target'],r['space'],r['label'])==(name,target,space,label)];values=torch.tensor([r['f1-score'] for r in selected]);label_summary.append({'head':name,'target':target,'space':space,'label':label,'mean_f1':float(values.mean()),'seed_sd':float(values.std()) if len(values)>1 else None,'seeds':len(values)})
    write_csv(output/'seqeval_per_seed.csv',records);write_csv(output/'per_label_per_seed.csv',per_label);write_csv(output/'per_label_summary.csv',label_summary);write_csv(output/'seqeval_summary.csv',summary);return {'evaluations':len(records)}

def write_span_pairs(output):
    rows=read_csv(output/'seqeval_per_seed.csv');summary=[]
    for target,space,head in sorted({(r['target'],r['space'],r['head']) for r in rows}):
        selected=[r for r in rows if (r['target'],r['space'],r['head'])==(target,space,head)]
        for metric in ('span_f1','precision','recall'):
            score=torch.tensor([float(r[metric]) for r in selected],dtype=torch.double);delta=torch.tensor([float(r[metric])-float(next(b[metric] for b in rows if (b['seed'],b['target'],b['space'],b['head'])==(r['seed'],target,space,'baseline'))) for r in selected],dtype=torch.double)
            summary.append({'target':target,'space':space,'head':head,'metric':metric,'seeds':len(score),'mean':float(score.mean()),'seed_sd':float(score.std()),'paired_mean':float(delta.mean()),'paired_sd':float(delta.std()),'paired_se':float(delta.std()/math.sqrt(len(delta)))})
    write_csv(output/'paired_summary.csv',summary)
    per_label=read_csv(output/'per_label_per_seed.csv');label_rows=[]
    for target,space,head,label in sorted({(r['target'],r['space'],r['head'],r['label']) for r in per_label}):
        selected=[r for r in per_label if (r['target'],r['space'],r['head'],r['label'])==(target,space,head,label)]
        for metric in ('f1-score','precision','recall'):
            pairs=[(r,next((b for b in per_label if (b['seed'],b['target'],b['space'],b['head'],b['label'])==(r['seed'],target,space,'baseline',label)),None)) for r in selected]
            available=[(r,b) for r,b in pairs if b is not None];score=torch.tensor([float(r[metric]) for r in selected],dtype=torch.double)
            delta=torch.tensor([float(r[metric])-float(b[metric]) for r,b in available],dtype=torch.double)
            label_rows.append({'target':target,'space':space,'head':head,'label':label,'metric':metric,'mean':float(score.mean()),'seed_sd':float(score.std()) if len(score)>1 else None,'paired_seeds':len(delta),'paired_mean':float(delta.mean()) if len(delta) else None,'paired_sd':float(delta.std()) if len(delta)>1 else None,'paired_se':float(delta.std()/math.sqrt(len(delta))) if len(delta)>1 else None})
    write_csv(output/'per_label_paired.csv',label_rows)


def summarize_gains(rows,keys,metrics):
    groups=defaultdict(list);result=[]
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    for key,values in groups.items():
        row=dict(zip(keys,key));row['seeds']=len(values);row['n']=sum(r['n'] for r in values)/len(values)
        for metric in metrics:
            x=torch.tensor([r[metric] for r in values if r[metric] is not None],dtype=torch.double);row[metric+'_mean']=float(x.mean()) if len(x) else None;row[metric+'_se']=float(x.std()/math.sqrt(len(x))) if len(x)>1 else None
        row['status']='computed from reused logits';result.append(row)
    return result
