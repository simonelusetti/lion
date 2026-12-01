"""Full-originals baseline vs size-matched MENTION and diverse cross-fitted cells."""
import json,sys,time,math,shutil
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import Dataset
from omegaconf import OmegaConf
from forge import run,start_run
from tagger.ensemble import IndependentReadouts
from ..io import ROOT,absolute,load_pt,save_json,read_csv,write_csv
from ..pools import encode_words,fit_readouts,predict_readouts
from ..runtime import configure
from ..encoder import load_masked_encoder
from ..eval import evaluate_cached_spans,write_span_pairs
from ..components import frozen_data

ARMS=('MENTION','CELLS')
def root(cfg):return absolute(cfg.comparison.results)


def pack(records,items,labels):
    lengths=torch.tensor([len(r[0]) for r in records]);offsets=torch.cat((torch.zeros(1,dtype=torch.long),lengths.cumsum(0)))
    return {'input_ids':torch.cat([r[0].int() for r in records]),'word_ids':torch.cat([r[1].int() for r in records]),'offsets':offsets,'source_anchor':torch.tensor([r[2] for r in records]),'items':torch.as_tensor(items,dtype=torch.long),'y':torch.as_tensor(labels,dtype=torch.long)}


def prepare(cfg,out):
    a=load_pt(absolute(cfg.crossfit.results)/'prepare/anchors.pt');rng=torch.Generator().manual_seed(cfg.comparison.seed);N=len(a['fold']);gold=a['gold'];wl=a['word_offsets'][1:]-a['word_offsets'][:-1];pl=a['offsets'][1:]-a['offsets'][:-1];sentence=torch.repeat_interleave(torch.arange(N),wl);boundary=torch.zeros(len(gold),dtype=torch.bool);boundary[a['word_offsets'][:-1]]=True
    start=(gold>0)&(boundary|torch.cat((torch.ones(1,dtype=torch.bool),gold[1:]!=gold[:-1])));end=(gold>0)&(torch.cat((boundary[1:],torch.ones(1,dtype=torch.bool)))|torch.cat((gold[:-1]!=gold[1:],torch.ones(1,dtype=torch.bool))));starts=start.nonzero().flatten();ends=end.nonzero().flatten()+1;kind=gold[starts];owner=sentence[starts];start_word=starts-a['word_offsets'][owner];span_words=ends-starts
    piece_owner=torch.arange(N).repeat_interleave(pl);wid=a['word_ids'];ordinary=wid>=0;global_word=a['word_offsets'][piece_owner]+wid.clamp_min(0);first=ordinary&torch.cat((torch.ones(1,dtype=torch.bool),wid[1:]!=wid[:-1]));piece_start=torch.zeros(len(gold),dtype=torch.long);piece_start[global_word[first]]=first.nonzero().flatten();piece_count=torch.bincount(global_word[ordinary],minlength=len(gold));ps=piece_start[starts];pe=piece_start[ends-1]+piece_count[ends-1]
    lex={};group=torch.tensor([lex.setdefault(tuple(a['input_ids'][lo:hi].tolist()),len(lex)) for lo,hi in zip(ps.tolist(),pe.tolist())]);donor=torch.full((len(starts),),-1,dtype=torch.long)
    for y in kind.unique():
        ix=(kind==y).nonzero().flatten();_,inv,counts=group[ix].unique(sorted=True,return_inverse=True,return_counts=True);base=counts.cumsum(0)-counts;remaining=len(ix)-counts[inv];valid=remaining>0;rank=torch.floor(torch.rand(len(ix),generator=rng)*remaining).long();rank+=torch.where(rank>=base[inv],counts[inv],0);ordered=ix[inv.argsort(stable=True)];donor[ix[valid]]=ordered[rank[valid]]
    valid=donor>=0;safe=donor.clamp_min(0);new_lengths=pl[owner]-(pe-ps)+(pe[safe]-ps[safe]);valid&=new_lengths<=cfg.encoder.max_length;eligible=valid.nonzero().flatten();candidate_labels=span_words[donor[eligible]];mention_total=int(candidate_labels.sum())
    # Exact generated-input + focal-span dedup, with random first representative.
    paths=sorted((absolute(cfg.crossfit.results)/'generate/parts').glob('*.pt'));grid=[];keys={};seen_count=[];conflicts=0
    for file in paths:
        r=load_pt(file)
        for j in range(len(r['y'])):
            lo,hi=r['offsets'][j:j+2].tolist();ids=r['input_ids'][lo:hi];words=r['word_ids'][lo:hi];f=int(r['focal'][j]);positions=(words==f).nonzero().flatten();key=(tuple(ids.tolist()),int(positions[0]),int(positions[-1])+1)
            row=(str(file),j,int(r['anchor'][j]),int(r['cell'][j]),int(r['y'][j]))
            if key in keys:
                k=keys[key];seen_count[k]+=1;conflicts+=grid[k][4]!=row[4]
                if torch.rand((),generator=rng)<1/seen_count[k]:grid[k]=row
            else:keys[key]=len(grid);grid.append(row);seen_count.append(1)
    del keys
    matched=min(mention_total,len(grid))
    if matched==0:raise ValueError('No nonempty matched augmentation comparison')
    # Randomize within each anchor, then select in passes over distinct sources.
    from ..components.sampling import source_first_sample
    g_anchor=torch.tensor([r[2] for r in grid]);selected=source_first_sample(torch.arange(len(grid)),g_anchor,matched,rng);byfile=defaultdict(list)
    for index in selected.tolist():file,j,anchor,cell,y=grid[index];byfile[file].append((j,anchor,cell,y))
    records=[];items=[];ys=[];cells=[];grid_sources=[]
    for file,entries in byfile.items():
        r=load_pt(file)
        for j,anchor,cell,y in entries:
            lo,hi=r['offsets'][j:j+2].tolist();row=len(records);records.append((r['input_ids'][lo:hi].clone(),r['word_ids'][lo:hi].clone(),anchor));items.append((row,int(r['focal'][j])));ys.append(y);cells.append(cell);grid_sources.append(anchor)
    cell_pool=pack(records,items,ys);cell_pool['cell']=torch.tensor(cells);torch.save(cell_pool,out/'CELLS.pt');del cell_pool,records,items
    # One actual same-type swap for each eligible source mention, then uniform
    # sampling of labelled replacement-token occurrences to the common budget.
    token_draw=torch.randperm(mention_total,generator=rng)[:matched];ends_tokens=candidate_labels.cumsum(0);start_tokens=ends_tokens-candidate_labels;which=torch.searchsorted(ends_tokens,token_draw,right=True);mention_id=eligible[which];within=token_draw-start_tokens[which];chosen,inv=mention_id.unique(sorted=True,return_inverse=True);records=[]
    for m in chosen.tolist():
        d=int(donor[m]);src=int(owner[m]);lo,hi=a['offsets'][src:src+2].tolist();old_start=int(ps[m]);old_end=int(pe[m]);donor_ids=a['input_ids'][ps[d]:pe[d]];donor_words=a['word_ids'][ps[d]:pe[d]]-int(start_word[d])+int(start_word[m]);shift=int(span_words[d]-span_words[m]);suffix=a['word_ids'][old_end:hi];suffix=torch.where(suffix>=0,suffix+shift,suffix);new_ids=torch.cat((a['input_ids'][lo:old_start],donor_ids,a['input_ids'][old_end:hi]));new_wid=torch.cat((a['word_ids'][lo:old_start],donor_words,suffix));records.append((new_ids,new_wid,src))
    items=torch.stack((inv,start_word[mention_id]+within),1);labels=kind[mention_id];mention_pool=pack(records,items,labels);torch.save(mention_pool,out/'MENTION.pt');mention_sources=owner[mention_id];grid_cells=torch.tensor(cells)
    summary={'full_original_sentences':N,'full_original_gold_tokens':len(gold),'student_seeds':list(cfg.comparison.seeds),'source_cell_corpus':str(absolute(cfg.crossfit.results)),'source_corpus_processed_anchors':int(json.loads((absolute(cfg.crossfit.results)/'report/summary.json').read_text())['processed_anchors']),'entity_mentions':len(starts),'eligible_mention_swaps':len(eligible),'mention_tokens_before_subsample':mention_total,'skipped_no_different_string_donor':int((donor<0).sum()),'skipped_overlength_swaps':int(((donor>=0)&(new_lengths>cfg.encoder.max_length)).sum()),'cell_raw_focals':int(json.loads((absolute(cfg.crossfit.results)/'report/summary.json').read_text())['augmented_focal_examples']),'cell_unique_input_focal_examples':len(grid),'duplicate_label_disagreements':conflicts,'matched_augmented_tokens':matched,'mention_distinct_source_sentences':len(mention_sources.unique()),'cell_distinct_source_sentences':len(torch.tensor(grid_sources).unique()),'cell_counts':torch.bincount(grid_cells,minlength=6).tolist(),'mention_label_counts':torch.bincount(labels,minlength=len(a['labels'])).tolist(),'cell_label_counts':torch.bincount(torch.tensor(ys),minlength=len(a['labels'])).tolist(),'pool_selection':'MENTION: one uniformly occurrence-sampled same-type donor with a different exact mention string for every eligible gold mention; no scorer filtering. Sample labelled replacement words uniformly to N. CELLS: deduplicate exact input plus focal span, then seeded randomized source-first round-robin selection to N. If all unique cells fit, use them all. Duplicate-label conflicts choose a seeded representative, not based on confidence.','student_training':'All 131767 originals and all original labels in baseline and both augmented arms. Same initialization/original stream, optimizer steps and total labelled-token budgets; augmented loss at selected replacement/focal positions only. Native-dev token macro-F1 selects checkpoints. Three paired seeds.','teacher_policy':'MENTION labels from same-type gold source/donor spans, no A/B filter. CELLS labels unchanged from opposite-half scorer. These are different label sources by design; no generated true-label claim.','scope':'Finished partial corpus only; no resumed grid generation. Source coverage and O/entity distributions can differ even at matched N. Old 2400-original baseline/results not used.'}
    source_summary=json.loads((absolute(cfg.crossfit.results)/'report/summary.json').read_text());summary['source_corpus_processed_anchors']=source_summary['processed_anchors'];save_json(out/'selection.json',summary)
    write_csv(out/'sizes.csv',[{'arm':arm,'seed':seed,'augmented_labelled_tokens':matched,'original_labelled_tokens':len(gold),'original_sentences':N} for arm in ARMS for seed in cfg.comparison.seeds]);print(f'Matched pools: {matched:,} labels per arm; original full train {N:,} sentences',flush=True)
    return {'matched_tokens':matched}


from ..pools import PackedFocalRows as PoolRows


@torch.no_grad()
def features(cfg,out):
    encoder=load_masked_encoder(cfg)
    for arm in ARMS:
        path=out/f'{arm}.pt'
        if path.exists():continue
        p=load_pt(root(cfg)/'prepare'/f'{arm}.pt');rows=PoolRows(p);started=time.monotonic();encoded=encode_words(encoder,rows,cfg);x=encoded[rows.feature_order.argsort()].half();torch.save({'features':x,'y':p['y']},path);print(f'{arm}: encoded {len(x):,} focal words in {time.monotonic()-started:.1f}s',flush=True)
    return {'arms':2}


def train(cfg,out):
    a=load_pt(absolute(cfg.crossfit.results)/'prepare/anchors.pt')
    raw,validation,K=frozen_data.full_readout_data(absolute(cfg.source_run),a)
    aug=[load_pt(root(cfg)/'features'/f'{name}.pt') for name in ARMS]
    return fit_readouts(raw,aug,validation,cfg,out,ARMS,K,cfg.comparison.seeds,include_baseline=True)


def test(cfg,out):
    cache=load_pt(absolute(cfg.comparison.evaluation_cache));a=load_pt(absolute(cfg.crossfit.results)/'prepare/anchors.pt');names=['baseline',*ARMS]
    for seed in cfg.comparison.seeds:
        saved=load_pt(root(cfg)/'train'/f'seed{seed}/model.pt');model=IndependentReadouts(cfg.tagger,768,len(a['labels']),len(names)).to(cfg.runtime.device);model.load_state_dict(saved['state']);model.eval()
        for split,item in cache['sets'].items():
            if split=='validation':continue
            x=item['data'];logits=predict_readouts(model,x,cfg);torch.save({'logits':logits,'gold':x['y'],'sentence':x['sentence'],'heads':names},out/f'seed{seed}_{split}.pt')
    evaluate_cached_spans(absolute(cfg.comparison.evaluation_cache),cfg.comparison.seeds,out,out);write_span_pairs(out);return {'seeds':len(cfg.comparison.seeds),'heads':len(names)}


def report(cfg,out):
    scores=read_csv(root(cfg)/'test/paired_summary.csv');per=read_csv(root(cfg)/'test/seqeval_per_seed.csv');info=json.loads((root(cfg)/'prepare/selection.json').read_text());contrasts=[]
    for target,space in sorted(set((r['target'],r['space']) for r in per)):
        for metric in ['span_f1','precision','recall']:
            ds=[]
            for seed in cfg.comparison.seeds:
                selected={r['head']:float(r[metric]) for r in per if (r['seed'],r['target'],r['space'])==(str(seed),target,space)};ds.append(selected['CELLS']-selected['MENTION'])
            d=torch.tensor(ds,dtype=torch.double);contrasts.append({'target':target,'space':space,'metric':metric,'cells_minus_mention':float(d.mean()),'paired_seed_SE':float(d.std()/math.sqrt(len(d))),'seeds':len(d)})
    write_csv(out/'cells_vs_mention.csv',contrasts);lines=['# Full-originals entity-swap vs cross-fitted cell comparison','',f"Full Few-NERD originals: {info['full_original_sentences']:,} sentences / {info['full_original_gold_tokens']:,} gold words. Each augmentation arm contributes exactly {info['matched_augmented_tokens']:,} focal/replaced-word labels. Three paired seeds; fixed optimizer/labelled-token budgets; native-dev token macro-F1 checkpoint selection. Test inputs remain raw.",'','| Test | MENTION − baseline Δspan F1 | CELLS − baseline Δspan F1 | CELLS − MENTION |','|---|---:|---:|---:|']
    for target,space in [('fewnerd','native'),('conll2003','shared_ner'),('wnut','shared_ner'),('wikiann','shared_ner')]:
        rs=[next(r for r in scores if (r['target'],r['space'],r['head'],r['metric'])==(target,space,arm,'span_f1')) for arm in ARMS];d=next(r for r in contrasts if (r['target'],r['space'],r['metric'])==(target,space,'span_f1'));lines.append(f"| {target} | {100*float(rs[0]['paired_mean']):+.3f} ± {100*float(rs[0]['paired_se']):.3f} | {100*float(rs[1]['paired_mean']):+.3f} ± {100*float(rs[1]['paired_se']):.3f} | {100*d['cells_minus_mention']:+.3f} ± {100*d['paired_seed_SE']:.3f} |")
    lines+=['','Differences are percentage points, mean ± paired seed SE. Absolute F1/precision/recall and seed SD: test/paired_summary.csv; per-seed scores: test/seqeval_per_seed.csv.','',f"MENTION source sentences: {info['mention_distinct_source_sentences']:,}; CELLS: {info['cell_distinct_source_sentences']:,}. Source coverage and augmented O/entity/label distributions differ; prepare/selection.json records both. This comparison uses the finished partial cell corpus, not a completed sevenfold corpus.",'',info['pool_selection'],'',info['teacher_policy'],'','MENTION uses one finite draw per eligible training mention and excludes exact mention identity. Overlength swaps are skipped. Coarse IO merges adjacent same-type spans, following the existing convention. All source/donor mentions come from the full training split; no scorer source-correctness or agreement filter. Both arms retain the same full original training population. No old small-data classifier or student cache is substituted.','', 'No new MLM/grid generation or scorer training. New frozen features are cached only for the selected pools. Resource limits match the shared GPU setting; training and representation batches yield between calls.']
    text='\n'.join(lines)+'\n';(out/'RESULTS.md').write_text(text);(root(cfg)/'RESULTS.md').write_text(text);return {'matched_tokens':info['matched_augmented_tokens']}


def main(cfg):
    OmegaConf.resolve(cfg);configure(cfg)
    if cfg.runtime.device.startswith('cuda'):
        total=torch.cuda.get_device_properties(cfg.runtime.device).total_memory;torch.cuda.set_per_process_memory_fraction(min(1.,cfg.crossfit.gpu_memory_gib*2**30/total),device=cfg.runtime.device)
    cfg.runtime.batch_pause_seconds=cfg.crossfit.batch_pause_seconds;cfg.forge.store=str(absolute(cfg.forge.store));tracking=start_run(cfg);folder=root(cfg);folder.mkdir(parents=True,exist_ok=True);stage=cfg.stage.experiment;out=folder/stage;out.mkdir(exist_ok=True);OmegaConf.save(cfg,folder/'config.yaml');OmegaConf.save(cfg,out/'config.yaml');started=time.monotonic();print(f'Crossfit comparison {stage}: {out}',flush=True)
    if not (folder/'timing.json').exists():save_json(folder/'timing.json',{'started_unix':time.time()})
    result={'prepare':prepare,'features':features,'train':train,'test':test,'report':report}[stage](cfg,out);save_json(out/'runtime.json',{'seconds':time.monotonic()-started});tracking.finish(result)
    if stage=='report':
        t=json.loads((folder/'timing.json').read_text());t['finished_unix']=time.time();t['wall_seconds']=t['finished_unix']-t['started_unix'];save_json(folder/'timing.json',t)
    return 0

if __name__=='__main__':
    stages=[None] if any(a.startswith('stage.experiment=') for a in sys.argv[1:]) else ['prepare','features','train','test','report']
    for stage in stages:
        code=run('lion.matched_regime',sys.argv[1:]+([] if stage is None else [f'stage.experiment={stage}']),main_module='crossfit_compare',config_dir=str(ROOT/'conf'),config_name='crossfit_grid')
        if code:sys.exit(code)
