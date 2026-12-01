"""Full-train cross-fitted six-cell corpus, one focal per sentence; no legacy filters."""
import json,math,sys,time,shutil
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from omegaconf import OmegaConf
from forge import run,start_run
from tagger.ensemble import IndependentReadouts
from ..io import ROOT,absolute,load_pt,save_json,write_csv
from ..runtime import configure
from ..pools import fit_readouts,mlm_vocab_mask
from ..components import context_cells as cells
from ..components import frozen_data as frozen
from ..encoder import load_masked_encoder


def root(cfg):return absolute(cfg.crossfit.results)


def prepare(cfg,out):
    source=absolute(cfg.source_run);bank=load_pt(source/'prepare/sentences.pt');rows=bank['sets']['train'];N=len(rows);rng=torch.Generator().manual_seed(cfg.crossfit.split_seed);order=torch.randperm(N,generator=rng);fold=torch.empty(N,dtype=torch.long);fold[order[:N//2]]=0;fold[order[N//2:]]=1;focal_rng=torch.Generator().manual_seed(cfg.crossfit.focal_seed);word_lengths=torch.tensor([len(r['focals']) for r in rows]);piece_lengths=torch.tensor([len(r['ids']) for r in rows]);word_offsets=torch.cat((torch.zeros(1,dtype=torch.long),word_lengths.cumsum(0)));offsets=torch.cat((torch.zeros(1,dtype=torch.long),piece_lengths.cumsum(0)));focals=torch.floor(torch.rand(N,generator=focal_rng)*word_lengths).long();gold=torch.cat([r['gold']['ner'] for r in rows]);keys=[tuple(r['ids'].tolist()) for r in rows];sets=[{keys[i] for i in (fold==f).nonzero().flatten().tolist()} for f in (0,1)]
    packed={'input_ids':torch.cat([r['ids'].int() for r in rows]),'word_ids':torch.cat([r['word_ids'].int() for r in rows]),'offsets':offsets,'word_offsets':word_offsets,'gold':gold,'focal':focals,'fold':fold,'source_id':[r['source_id'] for r in rows],'sentence':torch.tensor([r['sentence'] for r in rows]),'labels':bank['labels']['ner']}
    torch.save(packed,out/'anchors.pt');free=shutil.disk_usage(out).free;worst_ids=N*6*int(piece_lengths.max())*4;worst_both=worst_ids*2+N*6*100
    save_json(out/'population.json',{'source_cache':str(source),'source_sentences':N,'source_labelled_words':len(gold),'half_sentences':[int((fold==f).sum()) for f in (0,1)],'half_words':[int(word_lengths[fold==f].sum()) for f in (0,1)],'anchors':N,'requested_augmented_focals':6*N,'base_focals':N,'single_word_sentences':int((word_lengths==1).sum()),'exact_input_strings_shared_between_halves':len(sets[0]&sets[1]),'split_unit':'sentence row, random 50/50, no source-correctness or old scorer-fit/calibration filtering; duplicate strings can cross halves and are counted','free_disk_GiB':free/2**30,'conservative_output_upper_GiB':worst_both/2**30,'estimated_ids_and_word_alignment_GiB':12*int(piece_lengths.sum())*4/2**30,'feature_caching':'No generated focal features cached for whole corpus; token IDs and metadata only.'})
    if free<worst_both+2*2**30:raise OSError('Insufficient disk for conservative packed output bound plus 2 GiB reserve')
    save_json(out/'protocol.json',{'dataset':'Full native Few-NERD supervised train, 131767 rows from the existing pinned source bank; coarse IO labels, native dev used only for teacher checkpoint selection; tests untouched.','representation':'Frozen bert-base-cased block12, mean WordPiece features; reuse existing encoder features, never existing scorer weights.','teachers':'Fresh sentence-level 50/50 split. Train one MLP 768→256→9 per half, seeds 0 and 1, original full-half labels, ten epochs, AdamW lr=.001 wd=.01, batch64 sentences, dropout .1, raw native-dev token macro-F1 selection. Each anchor judged only by opposite-half teacher.','anchors':'One focal uniformly sampled among retained labelled words per original training sentence; O included. No original-prediction-correctness filter.','cells':list(cells.CELLS),'same_flip':'Opposite teacher argmax compared to original gold; accept top-class probability >= .5; no fixed alternative target label, no probability-summing over flip classes.','generation':'Each attempt starts from the original input. Randomly select round-half-up 50% of nonfocal word slots, minimum one when context exists, for context-changing patterns. Replace selected word spans with one [MASK] each. One parallel MLM pass; independent full-vocabulary draws restricted to round-trip whole non-special/non-## WordPieces (punctuation retained), temperature 1, no top-k/p. Word-changing patterns also mask focal span to one slot; context-only preserves every focal piece. Untouched context pieces retained exactly.','draw_sharing':'Up to eight independent completions from the same masked-input distributions; new context mask on the next round. No scorer steering. Reject actual axis reconstructions; never redraw unboundedly.','labels_and_loss':'Original full sentences retain all original labels in the reusable source artifact. Every augmented row carries only its focal pseudo-label. No inferred labels for other words.','budget':'At most 64 proposals per anchor/transformation, shared across same/flip targets. Six-hour generation wall limit; incomplete and unprocessed cells explicitly reported; 7x is an upper target in focal-example units, not a guaranteed 7x supervised-word or sentence count.','downstream':'Entity-swap vs diverse size-matched cell subset is the next comparison, not executed by this corpus-build launch; its training population/mixture must be explicit.'})
    print(f'Prepared {N} anchors; halves {int((fold==0).sum())}/{int((fold==1).sum())}; disk reserve OK',flush=True)
    return {'anchors':N}


def teachers(cfg,out):
    a=load_pt(root(cfg)/'prepare/anchors.pt');bank=load_pt(absolute(cfg.source_run)/'prepare/sentences.pt');features=load_pt(absolute(cfg.source_run)/'scorer/full_features.pt');validation=frozen.readout_data(bank['sets']['validation'],features['validation'],'ner');lengths=a['word_offsets'][1:]-a['word_offsets'][:-1];owner=torch.arange(len(lengths)).repeat_interleave(lengths);all_sentence=a['sentence'][owner]
    for half,seed in enumerate(cfg.crossfit.teacher_seeds):
        folder=out/f'half{half}';model_path=folder/f'seed{seed}/model.pt'
        if model_path.exists():print(f'Reusing this run\'s trained half{half} checkpoint',flush=True);continue
        take=a['fold'][owner]==half;raw={'features':features['train'][take,None],'y':a['gold'][take],'sentence':all_sentence[take]};fit_readouts(raw,[],validation,cfg,folder,[],len(a['labels']),[seed],include_baseline=True);del raw
    return {'teachers':2,'frozen_encoder_reused':True,'old_scorer_reused':False}


class Anchors(Dataset):
    def __init__(self,packed,indices=None):self.data=packed;self.indices=torch.arange(len(packed['fold'])) if indices is None else indices
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        i=int(self.indices[i]);a=self.data;lo,hi=a['offsets'][i:i+2];f=int(a['focal'][i]);return {'ids':a['input_ids'][lo:hi].long(),'word_ids':a['word_ids'][lo:hi].long(),'focal':f,'gold':int(a['gold'][a['word_offsets'][i]+f]),'fold':int(a['fold'][i]),'anchor':i}


def models(cfg):
    a=load_pt(root(cfg)/'prepare/anchors.pt');teachers=[]
    for half,seed in enumerate(cfg.crossfit.teacher_seeds):
        saved=load_pt(root(cfg)/'teachers'/f'half{half}'/f'seed{seed}/model.pt');model=IndependentReadouts(cfg.tagger,768,len(a['labels']),1).to(cfg.runtime.device);model.load_state_dict(saved['state']);teachers.append(model.eval().requires_grad_(False))
    encoder=load_masked_encoder(cfg);tokenizer=AutoTokenizer.from_pretrained(cfg.encoder.name,local_files_only=True);allowed,_=mlm_vocab_mask(tokenizer,cfg.runtime.device)
    return a,encoder,teachers,allowed


def benchmark(cfg,out):
    a,encoder,teacher,allowed=models(cfg);rng=torch.Generator().manual_seed(cfg.crossfit.generation_seed);indices=torch.randperm(len(a['fold']),generator=rng)[:cfg.crossfit.benchmark_anchors];dataset=Anchors(a,indices);results=[];started=time.monotonic()
    for i,batch in enumerate(cells.batches(dataset,cfg)):
        g=torch.Generator(device=cfg.runtime.device).manual_seed(cfg.crossfit.generation_seed+i);r=cells.fill_batch(batch,encoder,teacher,allowed,cfg,g,cfg.crossfit.benchmark_proposals);results.append(r)
    seconds=time.monotonic()-started;attempts=sum(int(r['attempts'].sum()) for r in results);counts=sum((r['found'].sum(0) for r in results),torch.zeros(6,dtype=torch.long));rate=attempts/seconds;N=len(a['fold']);worst=3*N*cfg.crossfit.proposals_per_pattern/rate
    info={'anchors':len(dataset),'seconds':seconds,'proposals':attempts,'proposals_per_second':rate,'found_by_cell':dict(zip(cells.CELLS,counts.tolist())),'benchmark_attempt_cap_per_pattern':cfg.crossfit.benchmark_proposals,'conservative_proposal_budget_hours_at_measured_rate':worst/3600,'minimum_6N_hours_at_measured_rate':6*N/rate/3600,'configured_generation_wall_hours':cfg.crossfit.generation_hours,'note':'Empirical throughput, not completion guarantee. Shared GPU contention and rare cells matter. Main run starts independently; benchmark observations are not added to the corpus.'};save_json(out/'estimate.json',info);print(json.dumps(info,indent=2),flush=True);return {'proposals_per_second':rate}


def generate(cfg,out):
    a,encoder,teacher,allowed=models(cfg);dataset=Anchors(a);started=time.monotonic();completed=0;deadline=started+cfg.crossfit.generation_hours*3600;parts=out/'parts';parts.mkdir(exist_ok=True)
    for i,batch in enumerate(cells.batches(dataset,cfg)):
        path=parts/f'{i:05d}.pt'
        if path.exists():continue
        if time.monotonic()>=deadline:print('Generation wall budget reached; incomplete cells will be reported',flush=True);break
        g=torch.Generator(device=cfg.runtime.device).manual_seed(cfg.crossfit.generation_seed+100000+i);result=cells.fill_batch(batch,encoder,teacher,allowed,cfg,g,cfg.crossfit.proposals_per_pattern);torch.save(result,path);completed+=len(batch['anchor'])
        if (i+1)%50==0:print(f'Generation batches {i+1}; new anchors {completed}/{len(dataset)}; elapsed {(time.monotonic()-started)/60:.1f} min',flush=True)
    return {'new_processed_anchors':completed,'seconds':time.monotonic()-started}


def report(cfg,out):
    a=load_pt(root(cfg)/'prepare/anchors.pt');N=len(a['fold']);found=torch.zeros(N,6,dtype=torch.bool);processed=torch.zeros(N,dtype=torch.bool);attempts=torch.zeros(N,3,dtype=torch.long);bad=torch.zeros_like(attempts);low=torch.zeros_like(attempts);totalbytes=0
    for path in sorted((root(cfg)/'generate/parts').glob('*.pt')):
        r=load_pt(path);idx=r['batch_anchors'];found[idx]=r['found'];processed[idx]=True;attempts[idx]=r['attempts'];bad[idx]=r['change_rejections'];low[idx]=r['low_confidence'];totalbytes+=path.stat().st_size
    counts=found.sum(0);metrics=[]
    for j,name in enumerate(cells.CELLS):metrics.append({'cell':name,'found':int(counts[j]),'missing':N-int(counts[j]),'coverage':float(counts[j]/N),'anchors_processed':int(processed.sum()),'total_anchors':N})
    write_csv(out/'cells.csv',metrics);write_csv(out/'anchor_status.csv',[{'anchor':i,'source_id':a['source_id'][i],'half':int(a['fold'][i]),'focal':int(a['focal'][i]),'gold':int(a['gold'][a['word_offsets'][i]+a['focal'][i]]),'processed':bool(processed[i]),'context_unavailable':bool(a['word_offsets'][i+1]-a['word_offsets'][i]<=1),'filled_cells':int(found[i].sum()),**{name:bool(found[i,j]) for j,name in enumerate(cells.CELLS)},**{p+'_attempts':int(attempts[i,j]) for j,p in enumerate(cells.PATTERNS)}} for i in range(N)])
    summary={'original_sentences':N,'original_gold_words':len(a['gold']),'augmented_focal_examples':int(found.sum()),'original_plus_augmented_focal_ratio':1+int(found.sum())/N,'complete_anchors':int(found.all(-1).sum()),'processed_anchors':int(processed.sum()),'unprocessed_anchors':int((~processed).sum()),'proposals':int(attempts.sum()),'actual_axis_change_rejections':int(bad.sum()),'valid_but_low_confidence':int(low.sum()),'pool_GiB':totalbytes/2**30,'free_disk_GiB':shutil.disk_usage(out).free/2**30,'cells':metrics};save_json(out/'summary.json',summary)
    lines=['# Cross-fitted word/context cell corpus','',f"Full Few-NERD train; one focal per sentence. {summary['augmented_focal_examples']:,} augmented focal examples from {N:,} source sentences. {summary['complete_anchors']:,} anchors filled all six cells. Effective focal-example multiplier {summary['original_plus_augmented_focal_ratio']:.3f}×; not a guarantee of label validity.",'','| Cell | Found | Coverage |','|---|---:|---:|']
    for r in metrics:lines.append(f"| {r['cell']} | {r['found']} | {100*r['coverage']:.2f}% |")
    lines+=['',f"Processed anchors: {summary['processed_anchors']}; unprocessed: {summary['unprocessed_anchors']}. Total proposals: {summary['proposals']:,}. Saved pool: {summary['pool_GiB']:.3f} GiB.",'','Opposite-half teacher top class ≥0.5; same/flip relative to source gold. No source-correctness filter. Candidate labels are pseudo-labels, not verified true changes. Missing cells remain missing; original rows and all their gold labels are retained in prepare/anchors.pt.','', 'Generated rows: packed input_ids, word_ids, offsets, anchor, focal, cell, assigned y, confidence, opposite teacher and acceptance attempt. Only the focal label is supervised. Runtime and budget are recorded in each stage. Benchmark is separate from generation.','', 'The entity-swap versus diverse size-matched subset comparison remains next; it has not been silently run with the old 2400-sentence student regime.']
    text='\n'.join(lines)+'\n';(out/'RESULTS.md').write_text(text);(root(cfg)/'RESULTS.md').write_text(text);return summary


def main(cfg):
    OmegaConf.resolve(cfg);configure(cfg)
    if cfg.runtime.device.startswith('cuda'):
        total=torch.cuda.get_device_properties(cfg.runtime.device).total_memory;torch.cuda.set_per_process_memory_fraction(min(1.,cfg.crossfit.gpu_memory_gib*2**30/total),device=cfg.runtime.device)
    cfg.forge.store=str(absolute(cfg.forge.store));tracking=start_run(cfg);folder=root(cfg);folder.mkdir(parents=True,exist_ok=True);out=folder/cfg.stage.experiment;out.mkdir(exist_ok=True);OmegaConf.save(cfg,folder/'config.yaml');OmegaConf.save(cfg,out/'config.yaml');start=time.monotonic();print(f'Crossfit grid {cfg.stage.experiment}: {out}',flush=True)
    result={'prepare':prepare,'teachers':teachers,'benchmark':benchmark,'generate':generate,'report':report}[cfg.stage.experiment](cfg,out);save_json(out/'runtime.json',{'seconds':time.monotonic()-start});tracking.finish(result);return 0


if __name__=='__main__':
    stages=[None] if any(v.startswith('stage.experiment=') for v in sys.argv[1:]) else ['prepare','teachers','benchmark','generate','report']
    for stage in stages:
        code=run('lion.matched_regime',sys.argv[1:]+([] if stage is None else [f'stage.experiment={stage}']),main_module='crossfit',config_dir=str(ROOT/'conf'),config_name='crossfit_grid')
        if code:sys.exit(code)
