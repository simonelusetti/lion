"""Students on the new complete XOR corpus, its individual cells and controls."""
import json,sys,time,math
import torch
from omegaconf import OmegaConf
from forge import run,start_run
from ..io import ROOT,absolute,load_pt,save_json,read_csv,write_csv
from ..runtime import configure
from ..encoder import load_masked_encoder
from ..pools import fit_readouts,encode_words,PackedFocalRows
from ..eval import evaluate_readout_checkpoints
from ..components.frozen_data import full_readout_data
from ..components.sampling import source_first_sample

CELLS=('word_same','word_flip','context_same','context_flip')
ARMS=('ALL',*CELLS,'RANDOM_LABEL','MENTION')
DESCRIPTIONS=('All four new cells','Different word, same context; same label','Different word, same context; flipped label','Same word, different context; same label','Same word, different context; flipped label','Same new inputs, uniform-random labels','Same-type entity-mention replacement')

def root(cfg):return absolute(cfg.exclusive_comparison.results)


def prepare(cfg,out):
    source=absolute(cfg.exclusive.results);summary=json.loads((source/'summary.json').read_text());a=load_pt(absolute(cfg.crossfit.results)/'prepare/anchors.pt');K=len(a['labels']);parts=sorted((source/'parts').glob('*.pt'));vectors={k:[] for k in ['input_ids','word_ids','anchor','cell','focal','source_gold','teacher','y','confidence']};lengths=[];groups=[]
    for path in parts:
        r=load_pt(path);groups.append(r['groups']);lengths.append(r['offsets'][1:]-r['offsets'][:-1])
        for k in vectors:vectors[k].append(r[k])
    p={k:torch.cat(v) for k,v in vectors.items()};lengths=torch.cat(lengths);p['offsets']=torch.cat((torch.zeros(1,dtype=torch.long),lengths.cumsum(0)));p['groups']=torch.cat(groups);G=len(p['groups']);N=len(p['y']);p['source_anchor']=p['anchor'];p['items']=torch.stack((torch.arange(N),p['focal']),1)
    if N!=4*G or G!=summary['complete_groups'] or len(p['groups'].unique())!=G or not torch.equal(torch.bincount(p['cell'],minlength=4),torch.full((4,),G)) or int(p['cell'].max())>3:raise ValueError('New corpus is not the expected complete four-cell snapshot')
    # Check every source anchor has one of each cell, not merely balanced totals.
    keys=p['anchor']*4+p['cell']
    if len(keys.unique())!=N:raise ValueError('Duplicate anchor/cell entries in exported corpus')
    torch.save(p,out/'ALL.pt');rng=torch.Generator().manual_seed(cfg.exclusive_comparison.seed);random_y=torch.randint(K,(N,),generator=rng);torch.save({'y':random_y},out/'RANDOM_LABEL.pt');indices={cell:(p['cell']==j).nonzero().flatten() for j,cell in enumerate(CELLS)}
    prior=absolute(cfg.comparison.results);mention=load_pt(prior/'prepare/MENTION.pt');cached=load_pt(prior/'features/MENTION.pt')
    if not torch.equal(mention['y'],cached['y']):raise ValueError('MENTION cached features do not match pool labels')
    candidates=torch.arange(len(mention['y']));sources=mention['source_anchor'][mention['items'][:,0]]
    if len(candidates)<N:raise ValueError('Not enough saved mention-swap labels to match the pooled new corpus')
    selected=source_first_sample(candidates,sources,N,rng);indices['MENTION']=selected;torch.save(indices,out/'indices.pt');torch.save({'features':cached['features'][selected],'y':cached['y'][selected]},out/'MENTION.pt')
    rows=[]
    for arm,description in zip(ARMS,DESCRIPTIONS):
        ix=torch.arange(N) if arm in ('ALL','RANDOM_LABEL') else indices[arm];y=random_y if arm=='RANDOM_LABEL' else mention['y'][ix] if arm=='MENTION' else p['y'][ix];source_ids=sources[ix] if arm=='MENTION' else p['anchor'][ix];dist=torch.bincount(y,minlength=K);n=len(y)
        rows.append({'arm':arm,'description':description,'augmented_labels':n,'distinct_source_sentences':len(source_ids.unique()),'augmentation_fraction':n/(len(a['gold'])+n),'label_status':'uniform independent random' if arm=='RANDOM_LABEL' else 'same-type inherited labels' if arm=='MENTION' else 'opposite-half scorer pseudo-labels',**{f'label_{label}':int(dist[j]) for j,label in enumerate(a['labels'])}})
    write_csv(out/'sizes.csv',rows)
    protocol={'source_complete_corpus':str(source),'source_parts':[str(x) for x in parts],'complete_groups':G,'all_augmented_labels':N,'per_cell_labels':G,'original_sentences':len(a['fold']),'original_gold_words':len(a['gold']),'seeds':list(cfg.comparison.seeds),'arms':list(ARMS),'baseline_reused_from':str(prior),'source_snapshot_stop_reason':summary['stop_reason'],'random_label_rule':f'One iid uniform integer from 0..{K-1} per augmented focal, seed {cfg.exclusive_comparison.seed}, fixed and reused across training seeds/epochs. Not weighted by population; chance matches allowed. Original gold labels untouched.','random_agrees_with_pseudo_fraction':float((random_y==p['y']).float().mean()),'random_agrees_with_source_gold_fraction':float((random_y==p['source_gold']).float().mean()),'MENTION':'Reuse same-type different-string gold entity swaps generated from full train. No scorer filtering. Source-diverse fixed-seed subset with same 4G label count as ALL; frozen features reused.','scope':'Only the newly exported complete XOR groups for ALL, individual cells and random control. No both-changed variants and no partial groups. No global dedup that would break one-of-each-cell grouping. Original full train common to all arms.','comparison':'ALL/RANDOM_LABEL/MENTION are size matched at 4G; individual cells use all G examples each. Their dose is a quarter of ALL. Four cell arms share exactly the same G source anchors. Mention source/label composition can differ.','budgets':'Equal maximum optimizer steps and total labelled-token presentations, proportional original/augmentation mixing; originals have fewer presentations than baseline in augmented arms. Raw native-dev token macro-F1 selects checkpoints separately, same criterion for all.','random_control':'Same ordered ALL features and number of labels; only augmented y is replaced by uniform labels. No per-epoch redraw and no forced mismatch.'}
    save_json(out/'protocol.json',protocol);print(f'New-corpus grid: {G:,} complete anchors; {N:,} ALL/random/MENTION labels; {G:,} per cell',flush=True);return {'G':G,'N':N,'arms':len(ARMS)}


@torch.no_grad()
def features(cfg,out):
    encoder=load_masked_encoder(cfg);p=load_pt(root(cfg)/'prepare/ALL.pt');rows=PackedFocalRows(p);x=encode_words(encoder,rows,cfg)[rows.feature_order.argsort()].half();torch.save({'features':x,'y':p['y']},out/'ALL.pt');return {'encoded_focals':len(x)}


def train(cfg,out):
    a=load_pt(absolute(cfg.crossfit.results)/'prepare/anchors.pt');raw,validation,K=full_readout_data(absolute(cfg.source_run),a);all_pool=load_pt(root(cfg)/'features/ALL.pt');indices=load_pt(root(cfg)/'prepare/indices.pt');random=load_pt(root(cfg)/'prepare/RANDOM_LABEL.pt');aug=[all_pool]
    aug.extend({'features':all_pool['features'][indices[c]],'y':all_pool['y'][indices[c]]} for c in CELLS);aug.append({'features':all_pool['features'],'y':random['y']});aug.append(load_pt(root(cfg)/'prepare/MENTION.pt'))
    return fit_readouts(raw,aug,validation,cfg,out,ARMS,K,cfg.comparison.seeds,include_baseline=False)


def test(cfg,out):
    return evaluate_readout_checkpoints(cfg,out,root(cfg)/'train',ARMS,absolute(cfg.comparison.evaluation_cache),cfg.comparison.seeds,baseline_dir=absolute(cfg.comparison.results)/'test')


def report(cfg,out):
    protocol=json.loads((root(cfg)/'prepare/protocol.json').read_text());sizes=read_csv(root(cfg)/'prepare/sizes.csv');scores=read_csv(root(cfg)/'test/paired_summary.csv');per=read_csv(root(cfg)/'test/seqeval_per_seed.csv');contrasts=[]
    for target,space in [('fewnerd','native'),('conll2003','shared_ner'),('wnut','shared_ner'),('wikiann','shared_ner')]:
        for left,right in [('ALL','RANDOM_LABEL'),('ALL','MENTION')]:
            ds=[]
            for seed in cfg.comparison.seeds:
                r={x['head']:float(x['span_f1']) for x in per if (x['seed'],x['target'],x['space'])==(str(seed),target,space)};ds.append(r[left]-r[right])
            d=torch.tensor(ds,dtype=torch.double);contrasts.append({'target':target,'space':space,'left':left,'right':right,'mean_difference':float(d.mean()),'paired_seed_SE':float(d.std()/math.sqrt(len(d)))})
    write_csv(out/'paired_controls.csv',contrasts);table=[]
    lines=['# Classification with complete four-cell XOR augmentation','',f"Uses **only the new complete corpus** at `{protocol['source_complete_corpus']}`: {protocol['complete_groups']:,} source anchors, exactly four variants each. No old six-cell/both-changed or partial augmentation enters the cell arms. All students have the same full original Few-NERD training set: {protocol['original_sentences']:,} sentences / {protocol['original_gold_words']:,} gold words. Three paired seeds; old full-original baseline is reused exactly, new heads are trained for the requested arms.",'','## Span-F1 change from original-only baseline','', 'Percentage points, mean ± paired seed SE. Native Few-NERD and raw shared-label transfer tests.','', '| Training arm | Augmented labels | Few-NERD | CoNLL | WNUT | WikiANN |','|---|---:|---:|---:|---:|---:|']
    for arm,description in [('baseline','Original dataset only'),*zip(ARMS,DESCRIPTIONS)]:
        n=0 if arm=='baseline' else int(next(r['augmented_labels'] for r in sizes if r['arm']==arm));rs=[next(r for r in scores if (r['head'],r['target'],r['space'],r['metric'])==(arm,t,s,'span_f1')) for t,s in [('fewnerd','native'),('conll2003','shared_ner'),('wnut','shared_ner'),('wikiann','shared_ner')]];lines.append('| '+description+f' | {n:,} | '+' | '.join(f"{100*float(r['paired_mean']):+.3f} ± {100*float(r['paired_se']):.3f}" for r in rs)+' |');table.extend(rs)
    write_csv(out/'F1_differences.csv',table)
    lines+=['','## Direct pooled controls','', '| Test | ALL − uniform-random labels | ALL − MENTION |','|---|---:|---:|']
    for target in ['fewnerd','conll2003','wnut','wikiann']:
        rs=[next(r for r in contrasts if r['target']==target and r['right']==right) for right in ['RANDOM_LABEL','MENTION']];lines.append('| '+target+' | '+' | '.join(f"{100*r['mean_difference']:+.3f} ± {100*r['paired_seed_SE']:.3f}" for r in rs)+' |')
    lines+=['','## Experimental setup','',protocol['scope'],'',protocol['comparison'],'',protocol['random_label_rule'],f"Actual random-label agreement with saved pseudo-labels: {100*protocol['random_agrees_with_pseudo_fraction']:.2f}%; with source gold: {100*protocol['random_agrees_with_source_gold_fraction']:.2f}%. Uniform random labels include O and all eight entity types; they are not forced to be wrong.",'',protocol['MENTION'],'',protocol['budgets'],'', 'Recipe: frozen bert-base-cased block12, mean WordPiece pooling, MLP 768→256→9 with ReLU/dropout .1; AdamW lr .001, weight decay .01, clip1; ten scheduled epochs, batch64 original sentences, seeds0/1/2. Initial heads/common dropout/original stream are paired. Augmented loss covers focal/replaced positions only. Originals keep original labels. ALL and RANDOM_LABEL share exactly the same ordered input/features, pool size and data exposure.','', 'Checkpoint criterion: raw native-dev token macro-F1 for every head, never test F1. Raw native Few-NERD and existing CoNLL/WNUT/WikiANN shared O/PER/ORG/LOC span evaluation/BIO conversion are unchanged. Test inputs are not augmented. All comparisons are reported, with no test-based arm selection.','', 'Four individual cells now use the same source-anchor population; their label distributions differ by construction. MENTION source coverage and labels are not forced to match. Selecting only complete groups also selects a subset of training anchors, so this is not representative random augmentation of every training word. Scorer-assigned labels are not independently verified true changes.','', '| Arm | Source sentences | Augmented label fraction |','|---|---:|---:|']
    for r in sizes:lines.append(f"| {r['arm']} | {r['distinct_source_sentences']} | {100*float(r['augmentation_fraction']):.3f}% |")
    lines+=['','Absolute span-F1/precision/recall, seed SD and paired baseline differences: test/paired_summary.csv. Per-seed scores: test/seqeval_per_seed.csv. Requested deltas: report/F1_differences.csv; direct controls: report/paired_controls.csv. Exact pool snapshot and randomization: prepare/protocol.json, ALL.pt, RANDOM_LABEL.pt, indices.pt, sizes.csv. Label counts in sizes.csv. Actual optimizer/original/augmentation exposure: train/budgets.csv; selected epochs: train/dev_selection.csv. Full resolved config: config.yaml.']
    text='\n'.join(lines)+'\n';(out/'RESULTS.md').write_text(text);(root(cfg)/'RESULTS.md').write_text(text);return {'complete_groups':protocol['complete_groups'],'arms':len(ARMS)}


def main(cfg):
    OmegaConf.resolve(cfg);configure(cfg)
    if cfg.runtime.device.startswith('cuda'):
        total=torch.cuda.get_device_properties(cfg.runtime.device).total_memory;torch.cuda.set_per_process_memory_fraction(min(1.,cfg.exclusive_comparison.gpu_memory_gib*2**30/total),device=cfg.runtime.device)
    cfg.forge.store=str(absolute(cfg.forge.store));tracking=start_run(cfg);folder=root(cfg);folder.mkdir(parents=True,exist_ok=True);stage=cfg.stage.experiment;out=folder/stage;out.mkdir(exist_ok=True);OmegaConf.save(cfg,folder/'config.yaml');OmegaConf.save(cfg,out/'config.yaml');start=time.monotonic();print(f'Exclusive classification {stage}: {out}',flush=True)
    if not (folder/'timing.json').exists():save_json(folder/'timing.json',{'started_unix':time.time()})
    result={'prepare':prepare,'features':features,'train':train,'test':test,'report':report}[stage](cfg,out);save_json(out/'runtime.json',{'seconds':time.monotonic()-start});tracking.finish(result)
    if stage=='report':
        t=json.loads((folder/'timing.json').read_text());t['finished_unix']=time.time();t['wall_seconds']=t['finished_unix']-t['started_unix'];save_json(folder/'timing.json',t)
    return 0

if __name__=='__main__':
    stages=[None] if any(a.startswith('stage.experiment=') for a in sys.argv[1:]) else ['prepare','features','train','test','report']
    for stage in stages:
        code=run('lion.matched_regime',sys.argv[1:]+([] if stage is None else [f'stage.experiment={stage}']),main_module='exclusive_classification',config_dir=str(ROOT/'conf'),config_name='crossfit_grid')
        if code:sys.exit(code)
