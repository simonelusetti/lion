"""Matched-dose utility of each earlier cross-fitted cell and MENTION."""
import json,sys,time,math
import torch
from omegaconf import OmegaConf
from forge import run,start_run
from tagger.ensemble import IndependentReadouts
from ..io import ROOT,absolute,load_pt,save_json,read_csv,write_csv
from ..runtime import configure
from ..pools import fit_readouts,predict_readouts
from ..eval import evaluate_cached_spans,write_span_pairs
from ..components.frozen_data import full_readout_data
from ..components.sampling import source_first_sample
from ..components.context_cells import CELLS

ARMS=(*CELLS,'MENTION')
DESCRIPTIONS=('Word changed, context original; same label','Word changed, context original; flipped label','Word original, context changed; same label','Word original, context changed; flipped label','Word changed, context changed; same label','Word changed, context changed; flipped label','Same-type entity-mention replacement')

def root(cfg):return absolute(cfg.cell_ablation.results)


def prepare(cfg,out):
    prior=absolute(cfg.comparison.results);meta=load_pt(prior/'prepare/CELLS.pt');source=meta['source_anchor'][meta['items'][:,0]];counts=torch.bincount(meta['cell'],minlength=6);n=int(counts.min());n=n if cfg.cell_ablation.size is None else min(n,int(cfg.cell_ablation.size));rng=torch.Generator().manual_seed(cfg.cell_ablation.seed);rows=[];selection={};labels=load_pt(absolute(cfg.crossfit.results)/'prepare/anchors.pt')['labels']
    for arm in ARMS:
        path=prior/'prepare'/('MENTION.pt' if arm=='MENTION' else 'CELLS.pt');m=load_pt(path) if arm=='MENTION' else meta;candidates=torch.arange(len(m['y'])) if arm=='MENTION' else (meta['cell']==CELLS.index(arm)).nonzero().flatten();sources=m['source_anchor'][m['items'][:,0]];chosen=source_first_sample(candidates,sources,n,rng);selection[arm]=chosen;cache=load_pt(prior/'features'/path.name)
        if not torch.equal(cache['y'],m['y']):raise ValueError(f'{arm}: augmentation feature/label cache misalignment')
        torch.save({'features':cache['features'][chosen],'y':cache['y'][chosen]},out/f'{arm}.pt');distribution=torch.bincount(m['y'][chosen],minlength=len(labels));rows.append({'arm':arm,'description':DESCRIPTIONS[ARMS.index(arm)],'available_labels':len(candidates),'selected_labels':len(chosen),'distinct_source_sentences':len(sources[chosen].unique()),'O_labels':int(distribution[0]),'entity_labels':int(distribution[1:].sum()),'pool_status':'reused cached crossfit_comparison pool/features',**{f'label_{label}':int(distribution[j]) for j,label in enumerate(labels)}})
    torch.save(selection,out/'indices.pt');write_csv(out/'sizes.csv',rows)
    save_json(out/'protocol.json',{'matched_N':n,'original_sentences':131767,'original_gold_words':3227562,'augmented_label_share':n/(3227562+n),'arms':list(ARMS),'seeds':list(cfg.comparison.seeds),'baseline_reused_from':str(prior),'population':'Earlier deduplicated six-cell corpus and the previously generated MENTION pool; running complete-only XOR search is not read or modified.','selection':'Same N per arm; seeded source-first random passes within each cell/pool. No class/teacher-confidence/test-based reweighting. Different cells retain different source and label distributions.','training':'Each new head has full original train + this one N-label augmentation pool, fixed optimizer/total-labelled-token schedule, proportional mixing, same paired initialization/original stream, unchanged native-dev token macro-F1 selection. No BERT encoding, scorer training or generation. Baseline checkpoints and raw-test logits are reused exactly.','interpretation':'Equal-size predictive utility comparison, not a causal attribution of the pooled model improvement. Small matched dose is approximately 0.52% of labelled training exposure, compared with 9.29% in the earlier pooled run.','source_caches':[str(prior/'features/CELLS.pt'),str(prior/'features/MENTION.pt')],'pool_size_rule':'Minimum available cell count, optionally capped by CLI cell_ablation.size; MENTION is subsampled to the same count.'})
    print(f'Seven matched arms; N={n:,} labels/arm ({100*n/(3227562+n):.3f}% augmented supervision)',flush=True);return {'N':n,'arms':len(ARMS)}


def train(cfg,out):
    a=load_pt(absolute(cfg.crossfit.results)/'prepare/anchors.pt');raw,validation,K=full_readout_data(absolute(cfg.source_run),a);aug=[load_pt(root(cfg)/'prepare'/f'{arm}.pt') for arm in ARMS]
    return fit_readouts(raw,aug,validation,cfg,out,ARMS,K,cfg.comparison.seeds,include_baseline=False)


def test(cfg,out):
    from ..eval import evaluate_readout_checkpoints
    return evaluate_readout_checkpoints(cfg,out,root(cfg)/'train',ARMS,
        absolute(cfg.comparison.evaluation_cache),cfg.comparison.seeds,
        baseline_dir=absolute(cfg.comparison.results)/'test')


def report(cfg,out):
    scores=read_csv(root(cfg)/'test/paired_summary.csv');sizes=read_csv(root(cfg)/'prepare/sizes.csv');protocol=json.loads((root(cfg)/'prepare/protocol.json').read_text());selected=read_csv(root(cfg)/'train/dev_selection.csv');per=read_csv(root(cfg)/'test/seqeval_per_seed.csv');contrasts=[]
    for target,space in [('fewnerd','native'),('conll2003','shared_ner'),('wnut','shared_ner'),('wikiann','shared_ner')]:
        for arm in CELLS:
            delta=[]
            for seed in cfg.comparison.seeds:
                r={p['head']:float(p['span_f1']) for p in per if (p['seed'],p['target'],p['space'])==(str(seed),target,space)};delta.append(r[arm]-r['MENTION'])
            x=torch.tensor(delta,dtype=torch.double);contrasts.append({'arm':arm,'target':target,'space':space,'cell_minus_mention':float(x.mean()),'paired_seed_SE':float(x.std()/math.sqrt(len(x)))})
    write_csv(out/'cells_vs_mention.csv',contrasts)
    lines=['# Individual augmentation cells versus baseline and entity swaps','',f"Each of seven augmentation arms uses **{protocol['matched_N']:,} focal/replaced-word labels**, added to the same full Few-NERD original train (131,767 sentences, 3,227,562 gold words). Three paired seeds, fixed total labelled-token/optimizer budgets, native-dev token macro-F1 checkpoint selection, raw tests. No generation or encoder passes; the earlier full-original baseline is reused.",'','## Span-F1 change from baseline','', 'Percentage points, mean ± paired seed SE. These are six **separate** cell-specific classifiers and a separate MENTION classifier, not a decomposition of the earlier pooled student.','', '| Augmentation arm | Few-NERD native | CoNLL shared | WNUT shared | WikiANN shared |','|---|---:|---:|---:|---:|']
    joined=[]
    for arm,description in zip(ARMS,DESCRIPTIONS):
        rs=[next(r for r in scores if (r['head'],r['target'],r['space'],r['metric'])==(arm,t,s,'span_f1')) for t,s in [('fewnerd','native'),('conll2003','shared_ner'),('wnut','shared_ner'),('wikiann','shared_ner')]];lines.append('| '+description+' | '+' | '.join(f"{100*float(r['paired_mean']):+.3f} ± {100*float(r['paired_se']):.3f}" for r in rs)+' |');joined.extend(rs)
    write_csv(out/'F1_differences.csv',joined)
    lines+=['','## Exact comparison','',f"Matched size is the smallest available cell ({protocol['matched_N']:,}), so augmentation represents **{100*protocol['augmented_label_share']:.3f}%** of labelled pool/exposure. Every arm shares the same maximum optimizer steps and total labelled-token presentations. Augmented arms mix original and focal-label examples in proportion to their pool sizes; baseline uses originals only. Selected epochs may differ because checkpoint selection is identical, not forced to the same epoch.",'','The source is the **earlier six-cell partial corpus**, including both-changed cases. The ongoing complete-only XOR CPU corpus is separate. Same/flip means the opposite-half scorer\'s confident top class (≥0.5) compared with source gold. MENTION inherits same-type entity labels. Neither label source is verified gold in generated sentences.','',protocol['selection'],'','| Arm | Available labels | Selected labels | Source sentences | O labels |','|---|---:|---:|---:|---:|']
    for r in sizes:lines.append(f"| {r['arm']} | {r['available_labels']} | {r['selected_labels']} | {r['distinct_source_sentences']} | {r['O_labels']} |")
    lines+=['','Equal counts do not match source anchors, label composition or label accuracy. This measures usefulness at equal **small dose**; it does not establish a causal contribution to the previous 330,420-example pooled result. Cell rankings are descriptive, not a test-selected configuration for another evaluation.','', 'Recipe: frozen bert-base-cased block12 mean-WordPiece input, MLP 768→256→9, dropout .1, AdamW lr .001 / weight decay .01, 10 scheduled epochs, batch64 sentences, clip1. Seeds 0/1/2, same initial readout weights/common dropout/original ordering. Baseline from crossfit_comparison; original labels preserved; augmented losses only at labelled focal/replaced positions.','', 'Evaluation: existing span-F1/BIO/shared PER/ORG/LOC/O mapping on raw Few-NERD native and CoNLL/WNUT/WikiANN transfer tests. No augmented test inputs, no test-based checkpoint/arm selection.','', 'Files: report/F1_differences.csv (requested deltas); test/paired_summary.csv (absolute F1/P/R, seed SD and paired SE); test/seqeval_per_seed.csv; report/cells_vs_mention.csv; prepare/sizes.csv (source/label composition), prepare/indices.pt (exact selected pool indices); train/budgets.csv and dev_selection.csv; config.yaml.']
    text='\n'.join(lines)+'\n';(out/'RESULTS.md').write_text(text);(root(cfg)/'RESULTS.md').write_text(text);return {'arms':len(ARMS),'N':protocol['matched_N']}


def main(cfg):
    OmegaConf.resolve(cfg);configure(cfg)
    if cfg.runtime.device.startswith('cuda'):
        total=torch.cuda.get_device_properties(cfg.runtime.device).total_memory;torch.cuda.set_per_process_memory_fraction(min(1.,cfg.cell_ablation.gpu_memory_gib*2**30/total),device=cfg.runtime.device)
    cfg.forge.store=str(absolute(cfg.forge.store));tracking=start_run(cfg);folder=root(cfg);folder.mkdir(parents=True,exist_ok=True);stage=cfg.stage.experiment;out=folder/stage;out.mkdir(exist_ok=True);OmegaConf.save(cfg,folder/'config.yaml');OmegaConf.save(cfg,out/'config.yaml');started=time.monotonic();print(f'Cell ablation {stage}: {out}',flush=True)
    if not (folder/'timing.json').exists():save_json(folder/'timing.json',{'started_unix':time.time()})
    result={'prepare':prepare,'train':train,'test':test,'report':report}[stage](cfg,out);save_json(out/'runtime.json',{'seconds':time.monotonic()-started});tracking.finish(result)
    if stage=='report':
        t=json.loads((folder/'timing.json').read_text());t['finished_unix']=time.time();t['wall_seconds']=t['finished_unix']-t['started_unix'];save_json(folder/'timing.json',t)
    return 0

if __name__=='__main__':
    stages=[None] if any(a.startswith('stage.experiment=') for a in sys.argv[1:]) else ['prepare','train','test','report']
    for stage in stages:
        code=run('lion.matched_regime',sys.argv[1:]+([] if stage is None else [f'stage.experiment={stage}']),main_module='cell_ablation',config_dir=str(ROOT/'conf'),config_name='crossfit_grid')
        if code:sys.exit(code)
