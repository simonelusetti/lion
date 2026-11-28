"""Word identity, within-word labels, and cached test-prediction gain attribution."""
from ..tasks import ambiguity_categories as category
from ..eval import predict_tokens
from ..eval import grouped_counts as grouped
from ..eval import f1_from_counts as f1
import json,math,sys,time
from collections import defaultdict
import torch
import pyarrow.parquet as pq
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from forge import run,start_run
from omegaconf import OmegaConf
from lion.components.utilities import ROOT
from lion.components.utilities import absolute
from lion.components.utilities import save_json
from lion.components.utilities import write_csv
from lion.components.utilities import read_csv
from lion.components.utilities import dataset_config
from lion.components.token_metadata import token_path
from lion.components.token_metadata import SHARED
from lion.components.fewnerd import parquet
from ..labels import LABELS
from ..metrics import shared_label


CATEGORIES=['unseen','seen_unambiguous','seen_ambiguous']
def load(path):return torch.load(path,weights_only=False,mmap=True)
def collate(rows):return torch.stack(rows)


def collect_metadata(cfg,cache,return_rows=False):
    original=absolute(cfg.matched.originals_run)/'prepare';sentences=read_csv(original/'sentences.csv');native=pq.read_table(parquet('train'),columns=['tokens']).to_pylist();forms=[]
    for row in sentences:forms.extend(native[int(row['source_id'].split('/')[-1])]['tokens'][:int(row['words'])])
    tests={};token_rows={'id':[]};tokenizer=AutoTokenizer.from_pretrained(cfg.encoder.name,use_fast=True,local_files_only=True);raw=pq.read_table(parquet('test'),columns=['tokens','ner_tags']).to_pylist();words=[];gold=[]
    for start in range(0,len(raw),256):
        block=raw[start:start+256];encoded=tokenizer([r['tokens'] for r in block],is_split_into_words=True,add_special_tokens=True,truncation=True,max_length=cfg.encoder.max_length)
        for i,row in enumerate(block):
            kept=list(dict.fromkeys(w for w in encoded.word_ids(i) if w is not None));words.extend(row['tokens'][w] for w in kept);gold.extend(row['ner_tags'][w] for w in kept)
            if return_rows:
                packed={w:j for j,w in enumerate(kept)};token_rows['id'].append({'ids':encoded['input_ids'][i],'word_ids':[packed.get(w,-1) for w in encoded.word_ids(i)],'words':[row['tokens'][w] for w in kept]})
    tests['id']=words
    if not torch.equal(torch.tensor(gold),cache['sets']['id']['data']['y']):raise ValueError('Native test words do not align with cached gold')
    sources=[]
    for split,item in cache['sets'].items():
        if split=='id':continue
        target=item['target'];local=dataset_config(cfg,target);local.encoder.special_tokens=True;path=token_path(local)
        data=load_from_disk(path);rows=[r for r in data['test'] if r['labels']];words=[w for r in rows for w in r['words']];gold=torch.tensor([y for r in rows for y in r['labels']])
        if not torch.equal(gold,item['data']['y']):raise ValueError(f'{target}: cached word metadata/gold mismatch')
        tests[split]=words;sources.append({'target':target,'metadata_source':str(path),'word_metadata':'reused existing token cache'})
        if return_rows:token_rows[split]=rows
    return (forms,tests,sources,token_rows) if return_rows else (forms,tests,sources)








def shapley(base,arm):
    scores={}
    for bits in range(8):
        counts=[sum((arm if bits&(1<<g) else base)[g][j] for g in range(3)) for j in range(3)];scores[bits]=f1(*counts)
    contributions=[]
    for g in range(3):
        value=0.
        for bits in range(8):
            if bits&(1<<g):continue
            k=bits.bit_count();weight=math.factorial(k)*math.factorial(2-k)/6;value+=weight*(scores[bits|(1<<g)]-scores[bits])
        contributions.append(value)
    return contributions,scores[7]-scores[0]


def pool_words(cfg,run,head):
    if run=='matched':
        selection=json.loads((absolute(cfg.matched.results)/'match'/'selections.json').read_text())[head];pool=load(absolute(cfg.matched.results)/'new_pools'/f"{selection['parent']}.pt");indices=selection['indices']
        return [pool['word'][i] for i in indices],pool['y'][torch.tensor(indices)]
    pool=load(absolute(cfg.matched.results)/'historical_pools'/f'{head}.pt');return pool['word'],pool['y']


def record(run,seed,head,dataset,definition,part,category_name,c,h,base,contribution=None,overall=None,relevant=None):
    n=int(c['n'][category_name[0]])
    g,name=category_name;tp,fp,fn=(int(c[k][h,g]) for k in ('tp','fp','fn'));bt,bp,bn=(int(c[k][base,g]) for k in ('tp','fp','fn'));score=f1(tp,fp,fn);baseline=f1(bt,bp,bn)
    return {'run':run,'seed':seed,'arm':head,'dataset':dataset,'definition':definition,'part':part,'category':name,'tokens':n,'gold_entity_tokens':int(c['entity_n'][g]),'accuracy':float(c['correct'][h,g]/n) if n else None,'token_micro_f1':score if n else None,'accuracy_gain':float((c['correct'][h,g]-c['correct'][base,g])/n) if n else None,'token_f1_gain':score-baseline if n else None,'shapley_contribution':contribution,'overall_token_f1_gain':overall,'share_of_total_gain':contribution/overall if contribution is not None and overall else None,'flip_or_steered':relevant,'tp':tp,'fp':fp,'fn':fn,'status':'computed from reused test logits'}


def report(cfg):
    output=absolute(cfg.variance_analysis.results)
    rows=read_csv(output/'summary.csv')
    lines=['# Where augmentation gains and losses occur', '',
           'Computed from cached predictions. Baselines are paired within each run and seed. '
           'Raw and 10%-share ambiguity, frequency, covered/uncovered and departure slices are in the CSVs. '
           'Entity-type/domain breakdowns use the saved per-label evaluation tables; no encoder geometry is computed.', '',
           '| Run | Arm | Test | Word category (raw) | Δaccuracy, pp | Δnon-O token F1, pp |',
           '|---|---|---|---|---:|---:|']
    for r in rows:
        if r['definition']=='raw' and r['part']=='B' and r['arm']!='baseline':
            lines.append(f"| {r['run']} | {r['arm']} | {r['dataset']} | {r['category']} | {100*float(r['accuracy_gain_mean']):+.3f} ± {100*float(r['accuracy_gain_se']):.3f} | {100*float(r['token_f1_gain_mean']):+.3f} ± {100*float(r['token_f1_gain_se']):.3f} |")
    lines+=['', 'Uncertainty is paired seed SE. Token F1 is not span F1. '
            'Lexical ambiguity and majority labels are measurements, not gold validity judgments. '
            'Historical geometry source/config/results are archived; completed result files are unchanged.', '',
            'Files: per_seed.csv, summary.csv, word_statistics.csv, coverage_exposure.csv, '
            'reused_span_results_matched.csv, reused_span_results_size_grid.csv, method.json, config.yaml.']
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return 0



def main(cfg):
    if cfg.stage.experiment=='variance_report':return report(cfg)
    OmegaConf.resolve(cfg);torch.set_num_threads(cfg.runtime.threads);cfg.forge.store=str(absolute(cfg.forge.store));tracking=start_run(cfg);output=absolute(cfg.variance_analysis.results);output.mkdir(parents=True,exist_ok=True);OmegaConf.save(cfg,output/'config.yaml');started=time.monotonic();print('Loading cached features and word metadata',flush=True)
    cache=load(absolute(cfg.grid_pilot.evaluation_cache));training=load(absolute(cfg.matched.originals_run)/'prepare'/'raw.pt');train_forms,test_forms,metadata_sources=collect_metadata(cfg,cache);vocab={}
    def identifiers(words):return torch.tensor([vocab.setdefault(w,len(vocab)) for w in words])
    train_word=identifiers(train_forms);test_word={k:identifiers(w) for k,w in test_forms.items()};V=len(vocab);K=len(cache['labels']);y=training['y']
    if len(train_word)!=len(y):raise ValueError('Training forms/features have different lengths')
    native_counts=torch.bincount(train_word*K+y,minlength=V*K).reshape(V,K);mapping=torch.tensor([SHARED.index(shared_label(label)) for label in cache['labels']]);shared_counts=torch.zeros(V,len(SHARED),dtype=torch.long).scatter_add_(1,mapping[None].expand(V,-1),native_counts)
    counts_by_space={'native':native_counts,'shared':shared_counts};frequency=native_counts.sum(-1);word_lookup={w:i for w,i in vocab.items()};stats=[]
    for space,counts in counts_by_space.items():
        for threshold in cfg.variance_analysis.ambiguity_thresholds:
            cats,_=category(counts,threshold);definition='raw' if threshold==0 else 'labels_at_least_10pct';sets=[('training',train_word,y if space=='native' else mapping[y])]
            for split,item in cache['sets'].items():
                if (split=='id')!=(space=='native'):continue
                gold=item['data']['y'];names=LABELS[item['target']];gold=gold if space=='native' else torch.tensor([SHARED.index(shared_label(label)) for label in names])[gold];sets.append((item['target'],test_word[split],gold))
            for dataset,w,gold in sets:
                for subset,mask in [('all_tokens',torch.ones(len(w),dtype=torch.bool)),('gold_entity_tokens',gold!=0)]:
                    ids=w[mask];unique=ids.unique();token_counts=torch.bincount(cats[ids],minlength=3);type_counts=torch.bincount(cats[unique],minlength=3)
                    for g,name in enumerate(CATEGORIES):stats.append({'dataset':dataset,'space':space,'definition':definition,'subset':subset,'category':name,'tokens':int(token_counts[g]),'token_share':float(token_counts[g]/len(ids)) if len(ids) else None,'types':int(type_counts[g]),'type_share':float(type_counts[g]/len(unique)) if len(unique) else None,'status':'computed'})
    write_csv(output/'word_statistics.csv',stats);print('Word-type statistics saved; geometry is archived',flush=True)
    print('Loading augmentation coverage; selected-checkpoint exposure reconstructed',flush=True);coverage={};coverage_rows=[];seeds_by_run={'matched':[0,1,2,3,4],'size_grid':[0,1,2]};paths={'matched':absolute(cfg.matched.results),'size_grid':absolute(cfg.matched.historical_run)}
    for run,path in paths.items():
        saved=load(path/'train'/'seed0'/'model.pt');heads=saved['heads']
        for head in heads:
            if head=='baseline':continue
            words,assigned=pool_words(cfg,run,head);ids=torch.tensor([word_lookup.get(w,-1) for w in words]);m=len(words)
            for seed in seeds_by_run[run]:
                model=load(path/'train'/f'seed{seed}'/'model.pt');epoch=int(model['epoch'][list(model['heads']).index(head)]);draws=round(epoch*len(y)*m/(len(y)+m));used=torch.arange(m) if draws>=m else torch.randperm(m,generator=torch.Generator().manual_seed(seed+1000))[:draws];known=ids[used];known_labels=assigned[used];valid=known>=0;known=known[valid];known_labels=known_labels[valid]
                for space,counts in counts_by_space.items():
                    lab=known_labels if space=='native' else mapping[known_labels];covered=torch.zeros(V,dtype=torch.bool);covered[known]=True;departure=torch.zeros(V,dtype=torch.bool);departure[known[lab!=counts.argmax(-1)[known]]]=True;coverage[run,seed,head,space]=(covered,departure)
                coverage_rows.append({'run':run,'seed':seed,'arm':head,'checkpoint_epoch':epoch,'pool_entries':m,'augmented_presentations_to_checkpoint':draws,'pool_indices_encountered':len(used),'all_pool_entries_seen':draws>=m,'distinct_covered_forms':int(coverage[run,seed,head,'native'][0].sum()),'outside_test_vocabulary_pool_entries':int((ids<0).sum()),'status':'computed exact selected-checkpoint exposure from original Steps sampler'})
    write_csv(output/'coverage_exposure.csv',coverage_rows);records=[]
    for run,path in paths.items():
        for seed in seeds_by_run[run]:
            for split,item in cache['sets'].items():
                dataset=item['target'];space='native' if split=='id' else 'shared';counts=counts_by_space[space];cached=load(path/'test'/f'seed{seed}_{split}.pt');gold=item['data']['y'];gold=gold if space=='native' else torch.tensor([SHARED.index(shared_label(label)) for label in LABELS[dataset]])[gold];pred=predict_tokens(cached['logits'],None if space=='native' else mapping);heads=cached['heads'];base=list(heads).index('baseline');w=test_word[split]
                if not torch.equal(cached['gold'],item['data']['y']):raise ValueError('Cached test logits have different gold/order')
                for threshold in cfg.variance_analysis.ambiguity_thresholds:
                    cats,_=category(counts,threshold);groups=cats[w];definition='raw' if threshold==0 else 'labels_at_least_10pct';c=grouped(pred,gold,groups,3);base_counts=[[int(c[k][base,g]) for k in ('tp','fp','fn')] for g in range(3)]
                    for h,head in enumerate(heads):
                        contribution,total=shapley(base_counts,[[int(c[k][h,g]) for k in ('tp','fp','fn')] for g in range(3)])
                        for g,name in enumerate(CATEGORIES):records.append(record(run,seed,head,dataset,definition,'B',(g,name),c,h,base,contribution[g],total))
                        if head=='baseline':continue
                        covered,departure=coverage[run,seed,head,space];pair_pred=pred[:,[base,h]];ambiguous=groups==2;relevant=run=='size_grid' or '_FLIP' in head or '_AGREED' in head
                        for part,mask,group,names in [('C_coverage',ambiguous,covered[w].long(),['ambiguous_uncovered','ambiguous_covered']),('C_departure',ambiguous&covered[w],departure[w].long(),['covered_no_majority_departure','covered_majority_departure'])]:
                            grouped_ids=torch.where(mask,group,-1);c2=grouped(pair_pred,gold,grouped_ids,2)
                            for g,name in enumerate(names):records.append(record(run,seed,head,dataset,definition,part,(g,name),c2,1,0,relevant=relevant))
                frequency_groups=torch.where(frequency[w]==0,0,torch.where(frequency[w]<=cfg.variance_analysis.rare_max_count,1,2));cf=grouped(pred,gold,frequency_groups,3)
                for h,head in enumerate(heads):
                    for g,name in enumerate(['unseen','seen_rare_1_5','seen_frequent_6plus']):records.append(record(run,seed,head,dataset,'frequency','B_frequency',(g,name),cf,h,base))
                print(f'{run} seed{seed} {dataset}: cached predictions analyzed',flush=True)
    write_csv(output/'per_seed.csv',records);summary=[];grouped_records=defaultdict(list)
    for r in records:grouped_records[r['run'],r['arm'],r['dataset'],r['definition'],r['part'],r['category']].append(r)
    for key,rows in grouped_records.items():
        row=dict(zip(('run','arm','dataset','definition','part','category'),key));row['tokens_mean']=sum(r['tokens'] for r in rows)/len(rows);row['seeds']=len(rows)
        for metric in ('accuracy','token_micro_f1','accuracy_gain','token_f1_gain','shapley_contribution','overall_token_f1_gain'):
            values=torch.tensor([r[metric] for r in rows if r[metric] is not None],dtype=torch.double);row[metric+'_mean']=float(values.mean()) if len(values) else None;row[metric+'_sd']=float(values.std()) if len(values)>1 else None;row[metric+'_se']=float(values.std()/math.sqrt(len(values))) if len(values)>1 else None
        numerator=row['shapley_contribution_mean'];denominator=row['overall_token_f1_gain_mean'];row['share_of_mean_total_gain']=numerator/denominator if numerator is not None and denominator else None;row['near_zero_total_change']=abs(denominator)<.001 if denominator is not None else None;row['status']='computed';summary.append(row)
    write_csv(output/'summary.csv',summary)
    for run,path in paths.items():
        original=read_csv(path/'test'/('paired_summary.csv' if run=='matched' else 'summary.csv'));write_csv(output/f'reused_span_results_{run}.csv',[{**r,'status':'reused unchanged'} for r in original])
    save_json(output/'method.json',{'all_results': 'New statistics computed from reused original features, logits, token metadata and pool identities. Original span results copied unchanged with reused status. No model inference, generation, training, new annotations or GPU.', 'metadata': metadata_sources, 'native_metadata': 'Raw cached Few-NERD test tokens retokenized only for alignment; no encoder pass. Exact label vectors checked against feature cache. Training case-sensitive forms use the same native prefix convention as natural-pairs code.', 'ambiguity': 'Native 9 labels for Few-NERD; existing shared PER/ORG/LOC/O mapping for transfer. Train counts are recomputed in each label space. Raw positive labels versus labels with frequency >=10 percent. O counts; unseen has zero training occurrences.', 'predictions': 'Native argmax unchanged; shared token predictions use existing evaluate() probability-sum projection before argmax. This matches existing token metrics; category token-F1 is not span F1.', 'attribution': 'Exact Shapley decomposition over three disjoint categories: replace baseline TP/FP/FN counts by arm counts for each subset, average marginal F1 changes over all category orders. Contributions sum exactly to total token-micro-F1 change. Shares are signed; can exceed 100 percent or be negative; undefined at zero total, flagged unstable below 0.1 pp.', 'coverage': 'Actual selected checkpoint prefix of original Steps stream reconstructed. If presentations cover one shuffled pool pass all entries are seen; otherwise exact seed+1000 permutation prefix is used. Full source/focal assigned label matches use actual saved parent/selection indices. Baselines compared on the same arm-specific C masks.', 'rare_extension': 'Additional requested-identity diagnostic: rare seen means 1–5 original occurrences; frequent means >=6. These slices supplement, not replace, the requested ambiguity categories.', 'missing_caches': [], 'deviations': ['No layers6/9 because no encoder pass was needed, as instructed. Category gain shares use explicit nonlinear Shapley attribution rather than an invalid weighted average of F1 values.']})
    save_json(output/'runtime.json',{'seconds':time.monotonic()-started});report(cfg);tracking.finish({'runs':2,'per_seed_rows':len(records),'summary_rows':len(summary)});print(output,flush=True);return 0


if __name__=='__main__':run('lion.variance_decomposition',sys.argv[1:],main_module='run',config_dir=str(ROOT/'conf'),config_name='variance_decomposition')
