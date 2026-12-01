"""Shared cached-prediction metrics and paired experiment summaries."""
from collections import defaultdict
import math
import torch
from .labels import LABELS
from .metrics import bio, shared_label
from .io import load_pt, read_csv, write_csv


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


def evaluate_readout_checkpoints(cfg, output, train_dir, arms, evaluation_cache, seeds, baseline_dir=None):
    """Evaluate new readouts on cached raw tests, optionally reusing baseline logits."""
    from tagger.ensemble import IndependentReadouts
    from .pools import predict_readouts
    cache=load_pt(evaluation_cache);K=len(cache['labels']);names=list(arms)
    for seed in seeds:
        saved=load_pt(train_dir/f'seed{seed}/model.pt')
        model=IndependentReadouts(cfg.tagger,768,K,len(arms)).to(cfg.runtime.device)
        model.load_state_dict(saved['state']);model.eval()
        for split,item in cache['sets'].items():
            if split=='validation':continue
            data=item['data'];logits=predict_readouts(model,data,cfg)
            if baseline_dir is not None:
                old=load_pt(baseline_dir/f'seed{seed}_{split}.pt')
                if not torch.equal(old['gold'],data['y']) or not torch.equal(old['sentence'],data['sentence']):
                    raise ValueError('Reused baseline logits do not align with raw test data')
                i=list(old['heads']).index('baseline');logits=torch.cat((old['logits'][:,i:i+1],logits),1);names=['baseline',*arms]
            torch.save({'logits':logits,'gold':data['y'],'sentence':data['sentence'],'heads':names},output/f'seed{seed}_{split}.pt')
    evaluate_cached_spans(evaluation_cache,seeds,output,output);write_span_pairs(output)
    return {'heads':len(names),'seeds':len(seeds)}
