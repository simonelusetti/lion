"""Complete-only XOR word/context groups: original plus four cross-fitted variants."""
import json,signal,sys,time,shutil,os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from forge import run,start_run
from ..io import ROOT,absolute,load_pt,save_json
from ..runtime import configure
from ..components import context_cells as cells
from .crossfit import models,Anchors

NAMES=('word_same','word_flip','context_same','context_flip')
REASONS={0:'unprocessed',1:'complete',2:'no_context',3:'word_budget_exhausted',4:'context_budget_exhausted',5:'in_progress'}
STOP=False

def request_stop(signum,frame):
    global STOP
    STOP=True

def root(cfg):return absolute(cfg.exclusive.results)

def atomic_save(value,path):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);os.replace(tmp,path)


def new_state(a,cfg,V):
    S=cfg.exclusive.active_slots;L=int((a['offsets'][1:]-a['offsets'][:-1]).max());N=len(a['fold'])
    return {'slot_anchor':torch.full((S,),-1,dtype=torch.long),'admission':torch.zeros(S,dtype=torch.long),'ids':torch.zeros(S,L,dtype=torch.long),'word_ids':torch.full((S,L),-1,dtype=torch.long),'lengths':torch.zeros(S,dtype=torch.long),'focal':torch.zeros(S,dtype=torch.long),'gold':torch.zeros(S,dtype=torch.long),'fold':torch.zeros(S,dtype=torch.long),'found':torch.zeros(S,4,dtype=torch.bool),'out_ids':torch.zeros(S,4,L,dtype=torch.int32),'out_wid':torch.full((S,4,L),-1,dtype=torch.int32),'out_lengths':torch.zeros(S,4,dtype=torch.long),'labels':torch.full((S,4),-1,dtype=torch.long),'confidence':torch.zeros(S,4),'accepted_at':torch.zeros(S,4,dtype=torch.long),'attempts':torch.zeros(S,2,dtype=torch.long),'word_pdf':torch.zeros(S,V),'pdf_ready':torch.zeros(S,dtype=torch.bool),'word_prediction':torch.full((S,V),-1,dtype=torch.int16),'word_confidence':torch.zeros(S,V),'status':torch.zeros(N,dtype=torch.int8),'anchor_attempts':torch.zeros(N,2,dtype=torch.long),'cursor':0,'next_shard':0,'groups':0,'warm_groups':0,'new_groups':0,'proposals':0,'encoded':0,'new_cells':0,'warm_cells':0,'last_success_unix':time.time(),'active_seconds':0.,'rng_state':torch.Generator().manual_seed(cfg.exclusive.seed).get_state(),'order':torch.randperm(N,generator=torch.Generator().manual_seed(cfg.exclusive.seed))}


def export_groups(s,slots,out):
    if not len(slots):return
    anchors=s['slot_anchor'][slots];lengths=s['out_lengths'][slots].reshape(-1);L=s['ids'].shape[1];keep=torch.arange(L)[None]<lengths[:,None];offsets=torch.cat((torch.zeros(1,dtype=torch.long),lengths.cumsum(0)))
    payload={'groups':anchors.clone(),'anchor':anchors.repeat_interleave(4),'cell':torch.arange(4).repeat(len(slots)),'focal':s['focal'][slots].repeat_interleave(4),'source_gold':s['gold'][slots].repeat_interleave(4),'teacher':(1-s['fold'][slots]).repeat_interleave(4),'y':s['labels'][slots].reshape(-1).clone(),'confidence':s['confidence'][slots].reshape(-1).clone(),'accepted_at':s['accepted_at'][slots].reshape(-1).clone(),'input_ids':s['out_ids'][slots].reshape(-1,L)[keep],'word_ids':s['out_wid'][slots].reshape(-1,L)[keep],'offsets':offsets,'attempts':s['attempts'][slots].clone()}
    atomic_save(payload,out/'parts'/f"{s['next_shard']:06d}.pt");s['next_shard']+=1;s['groups']+=len(slots);s['last_success_unix']=time.time();s['status'][anchors]=1;s['anchor_attempts'][anchors]=s['attempts'][slots];s['slot_anchor'][slots]=-1


def warm_index(cfg,N,out):
    cached=out/'warm_index.pt'
    if cached.exists():return load_pt(cached)
    paths=sorted((absolute(cfg.crossfit.results)/'generate/parts').glob('*.pt'));lookup=torch.full((N,),-1,dtype=torch.long);complete=torch.zeros(N,dtype=torch.bool);prior_attempts=torch.zeros(N,2,dtype=torch.long);parts=out/'parts';parts.mkdir(exist_ok=True)
    print(f'Indexing {len(paths)} cached shards and retaining all compatible complete groups',flush=True)
    for i,path in enumerate(paths):
        r=load_pt(path);lookup[r['batch_anchors']]=i;prior_attempts[r['batch_anchors']]=r['attempts'][:,:2];done=r['found'][:,:4].all(-1);groups=r['batch_anchors'][done];complete[groups]=True
        if len(groups):
            take=torch.isin(r['anchor'],groups)&(r['cell']<4);lengths=r['offsets'][1:]-r['offsets'][:-1];keep=take.repeat_interleave(lengths);chosen=lengths[take];payload={k:r[k][take].clone() for k in ['anchor','cell','focal','source_gold','teacher','y','confidence','accepted_at']};payload.update(groups=groups.clone(),input_ids=r['input_ids'][keep].clone(),word_ids=r['word_ids'][keep].clone(),offsets=torch.cat((torch.zeros(1,dtype=torch.long),chosen.cumsum(0))),attempts=r['attempts'][done,:2].clone());atomic_save(payload,parts/f'warm_{i:06d}.pt')
        if (i+1)%2000==0:print(f'Cached shards {i+1}/{len(paths)}; complete XOR groups reused={int(complete.sum())}',flush=True)
    result={'paths':[str(p) for p in paths],'part':lookup,'complete':complete,'prior_attempts':prior_attempts};torch.save(result,cached);return result


def admit(s,batch,warm,cfg):
    slots=(s['slot_anchor']<0).nonzero().flatten();N=len(batch['anchor']);slots=slots[:N];L=s['ids'].shape[1];width=batch['ids'].shape[1];anchors=batch['anchor'];s['ids'][slots]=0;s['word_ids'][slots]=-1;s['ids'][slots,:width]=batch['ids'];s['word_ids'][slots,:width]=batch['word_ids']
    for key in ['lengths','focal','gold','fold']:s[key][slots]=batch[key]
    s['slot_anchor'][slots]=anchors;s['admission'][slots]=torch.arange(s['cursor']-N,s['cursor']);s['found'][slots]=False;s['out_ids'][slots]=0;s['out_wid'][slots]=-1;s['out_lengths'][slots]=0;s['labels'][slots]=-1;s['confidence'][slots]=0;s['attempts'][slots]=0;s['accepted_at'][slots]=0;s['pdf_ready'][slots]=False;s['word_prediction'][slots]=-1;s['word_confidence'][slots]=0;s['status'][anchors]=5
    # Reuse only the compatible four cells, never the old both-changed cells.
    for part in warm['part'][anchors].unique().tolist():
        if part<0:continue
        r=load_pt(warm['paths'][part]);selected=(warm['part'][anchors]==part).nonzero().flatten();lookup={int(a):int(slots[i]) for i,a in zip(selected.tolist(),anchors[selected].tolist())}
        for j,a in enumerate(r['batch_anchors'].tolist()):
            if a in lookup:s['attempts'][lookup[a]]=r['attempts'][j,:2]
        for j,(anchor,cell) in enumerate(zip(r['anchor'].tolist(),r['cell'].tolist())):
            if anchor not in lookup or cell>=4:continue
            slot=lookup[anchor];lo,hi=r['offsets'][j:j+2].tolist();n=hi-lo;s['found'][slot,cell]=True;s['out_ids'][slot,cell,:n]=r['input_ids'][lo:hi];s['out_wid'][slot,cell,:n]=r['word_ids'][lo:hi];s['out_lengths'][slot,cell]=n;s['labels'][slot,cell]=r['y'][j];s['confidence'][slot,cell]=r['confidence'][j];s['accepted_at'][slot,cell]=r['accepted_at'][j];s['warm_cells']+=1
    return slots


def choose(s,pattern,cfg):
    live=s['slot_anchor']>=0;word_done=s['found'][:,:2].all(-1);pending=live&(~word_done if pattern==0 else word_done&~s['found'][:,2:].all(-1));available=pending.nonzero().flatten()
    if not len(available):return available
    oldest=available[s['admission'][available].argmin()];others=available[available!=oldest];others=others[(s['lengths'][others]-s['lengths'][oldest]).abs().argsort(stable=True)];ix=torch.cat((oldest[None],others))[:cfg.crossfit.anchor_batch_size];length=int(s['lengths'][ix].max());width=int(s['word_ids'][ix].max())+1;size=max(1,min(len(ix),cfg.crossfit.attention_budget//(length*length),cfg.crossfit.masked_position_budget//max(1,width)))
    return ix[:size]


def retire(s,cfg):
    live=s['slot_anchor']>=0;context=s['word_ids'].max(-1).values>=1;word_done=s['found'][:,:2].all(-1);reason=torch.zeros(len(live),dtype=torch.int8);reason[live&~context]=2;reason[live&~word_done&(s['attempts'][:,0]>=cfg.exclusive.proposals_per_pattern)]=3;reason[live&word_done&~s['found'][:,2:].all(-1)&(s['attempts'][:,1]>=cfg.exclusive.proposals_per_pattern)]=4;ix=(reason>0).nonzero().flatten()
    if len(ix):a=s['slot_anchor'][ix];s['status'][a]=reason[ix];s['anchor_attempts'][a]=s['attempts'][ix];s['slot_anchor'][ix]=-1


@torch.no_grad()
def step(s,pattern,ix,encoder,teachers,allowed,cfg,rng):
    sub={k:s[k][ix] for k in ['ids','word_ids','lengths','focal','gold','fold']};remaining=cfg.exclusive.proposals_per_pattern-s['attempts'][ix,pattern];draws=min(cfg.crossfit.draws_per_mask,int(remaining.min()));cache={'slots':ix,'probabilities':s['word_pdf'],'ready':s['pdf_ready'],'prediction':s['word_prediction'],'confidence':s['word_confidence']} if pattern==0 else None
    candidates,wid,lens,valid,_,_=cells.propose(sub,pattern,encoder,allowed,cfg,rng,draws,cache);pred,conf,encoded=cells.score_new(candidates,wid,lens,sub['focal'],sub['fold'],valid,encoder,teachers,cfg,cache);before=s['attempts'][ix,pattern].clone();s['attempts'][ix,pattern]+=draws;s['proposals']+=len(ix)*draws;s['encoded']+=encoded
    for flip in (0,1):
        cell=2*pattern+flip;accept=valid&(conf>=cfg.crossfit.threshold)&((pred!=sub['gold'][:,None])==bool(flip))&~s['found'][ix,cell,None];first=torch.where(accept,torch.arange(draws),draws).amin(-1);chosen=first<draws;slot=ix[chosen];local=chosen.nonzero().flatten();draw=first[chosen];width=candidates.shape[-1]
        s['found'][slot,cell]=True;s['out_ids'][slot,cell,:width]=candidates[local,draw].int();s['out_wid'][slot,cell,:width]=wid[local].int();s['out_lengths'][slot,cell]=lens[local];s['labels'][slot,cell]=pred[local,draw];s['confidence'][slot,cell]=conf[local,draw];s['accepted_at'][slot,cell]=before[chosen]+draw+1;s['new_cells']+=len(slot)


def progress(s,session_start,cfg):
    elapsed=s['active_seconds']+time.monotonic()-session_start;return {'complete_groups':s['groups'],'original_focal_examples':s['groups'],'augmented_focal_examples':4*s['groups'],'total_focal_examples':5*s['groups'],'warm_complete_groups':s['warm_groups'],'additional_completed_groups':s['new_groups'],'new_proposals':s['proposals'],'unique_new_scorer_encodings':s['encoded'],'newly_found_cells':s['new_cells'],'reused_cells':s['warm_cells'],'admitted_anchors':s['cursor'],'status_counts':{name:int((s['status']==code).sum()) for code,name in REASONS.items()},'active_seconds':elapsed,'seconds_since_last_complete_group':time.time()-s['last_success_unix'],'source_anchors':str(absolute(cfg.crossfit.results)/'prepare/anchors.pt'),'only_complete_four_cell_groups_exported':True}


def run_search(cfg,out):
    global STOP
    STOP=False
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,request_stop)
    a,encoder,teachers,allowed=models(cfg);N=len(a['fold']);warm=warm_index(cfg,N,out);checkpoint=out/'checkpoint.pt';s=load_pt(checkpoint) if checkpoint.exists() else new_state(a,cfg,len(allowed));s['status'][warm['complete']]=1
    if not checkpoint.exists():
        s['groups']=s['warm_groups']=int(warm['complete'].sum());s['warm_cells']=4*s['warm_groups'];s['anchor_attempts'][warm['complete']]=warm['prior_attempts'][warm['complete']]
    rng=torch.Generator();rng.set_state(s['rng_state']);(out/'parts').mkdir(exist_ok=True);started=time.monotonic();last_save=last_log=started;reason='all_anchors_finished';last_new_total=s['groups'];last_new_time=started
    # On resume give the search a fresh stall window; cumulative wall budget stays.
    s['last_success_unix']=time.time()
    def save():
        s['rng_state']=rng.get_state();atomic_save(s,checkpoint);save_json(out/'progress.json',progress(s,started,cfg))
    try:
        while True:
            if STOP or (out/'STOP').exists():reason='stop_requested';break
            now=time.monotonic()
            if s['active_seconds']+now-started>=cfg.exclusive.wall_hours*3600:reason='wall_budget';break
            if time.time()-s['last_success_unix']>=cfg.exclusive.no_success_minutes*60:reason='no_complete_group_plateau';break
            # Retire bounded failures and immediately replenish free slots.
            retire(s,cfg)
            free=int((s['slot_anchor']<0).sum())
            if free and s['cursor']<N:
                take=min(free,cfg.crossfit.anchor_batch_size,N-s['cursor']);indices=s['order'][s['cursor']:s['cursor']+take];s['cursor']+=take
                indices=indices[s['status'][indices]!=1]
                if not len(indices):continue
                take=len(indices)
                loader=DataLoader(Anchors(a,indices),batch_size=take,collate_fn=cells.collate,num_workers=0);batch=next(iter(loader));slots=admit(s,batch,warm,cfg);done=slots[s['found'][slots].all(-1)];s['warm_groups']+=len(done);export_groups(s,done,out);retire(s,cfg);save()
            if not (s['slot_anchor']>=0).any() and s['cursor']>=N:break
            for pattern in (0,1):
                ix=choose(s,pattern,cfg)
                if len(ix):step(s,pattern,ix,encoder,teachers,allowed,cfg,rng)
                done=((s['slot_anchor']>=0)&s['found'].all(-1)).nonzero().flatten()
                if len(done):s['new_groups']+=len(done);export_groups(s,done,out);save()
                if STOP or (out/'STOP').exists():break
            now=time.monotonic()
            if now-last_log>=cfg.exclusive.log_seconds:
                p=progress(s,started,cfg);delta=s['groups']-last_new_total;rate=delta/max(1,now-last_new_time)*3600;print(f"groups={s['groups']} (+{delta}, {rate:.1f}/h recently), admitted={s['cursor']}/{N}, new proposals={s['proposals']}, unique scored={s['encoded']}, active={p['status_counts']['in_progress']}, no new group for {p['seconds_since_last_complete_group']/60:.1f}m, elapsed={p['active_seconds']/3600:.2f}h",flush=True);save_json(out/'progress.json',p);last_log=now;last_new_total=s['groups'];last_new_time=now
            if now-last_save>=cfg.exclusive.checkpoint_seconds:save();last_save=now
    finally:
        s['active_seconds']+=time.monotonic()-started;s['rng_state']=rng.get_state();atomic_save(s,checkpoint);save_json(out/'progress.json',progress(s,time.monotonic(),cfg))
    return write_report(s,a,out,cfg,reason)


def write_report(s,a,out,cfg,reason):
    p=progress(s,time.monotonic(),cfg);p['stop_reason']=reason;p['limits']={'proposals_per_pattern_including_old_attempts':cfg.exclusive.proposals_per_pattern,'wall_hours':cfg.exclusive.wall_hours,'no_success_minutes':cfg.exclusive.no_success_minutes};save_json(out/'summary.json',p);torch.save({'status':s['status'],'attempts':s['anchor_attempts'],'reason_codes':REASONS},out/'anchor_status.pt')
    text='\n'.join(['# Complete-only exclusive word/context augmentation','',f"Retained **{s['groups']:,} complete groups**: {s['groups']:,} original focal examples plus {4*s['groups']:,} augmented focal examples = **{5*s['groups']:,} examples**, exactly 5× within the retained anchor population.",'','Every retained anchor has exactly one word-only/same-label, word-only/flip, context-only/same-label and context-only/flip example. No both-changed examples and no partial groups are exported. Originals are referenced through the unchanged source anchors file.','',f"Stop reason: {reason}. Additional CPU proposals: {s['proposals']:,}; unique newly encoded candidates: {s['encoded']:,}; cumulative active runtime: {s['active_seconds']/3600:.2f} hours.",'','Same original one-focal-per-sentence anchors, two half-trained scorers, source-gold comparison and top confidence ≥0.5 as crossfit_grid. Compatible saved word/context cells are reused; additional search runs on CPU. Context masks sample 50% of non-focal words; word-only changes only the focal word. Same parallel whole-word MLM distribution and identity rejection, no steering or extra source-correctness filter.','',f"At most {cfg.exclusive.proposals_per_pattern} proposals per transformation including cached prior attempts. Word-only failure discards the anchor before spending context-search work. Completed/discarded slots are replenished with new anchors. Word-only MLM distributions and scorer outputs for repeated filler words are cached, without changing IID sampling. Context reconstructions are skipped and within-batch identical context candidates are scored once.",'','This corpus conditions on finding all four outcomes: it is a selected subset, not representative of every training word. Opposite-scorer outcomes are pseudo-labels, not verified label validity. Text duplicates across halves remain as documented in the original source run.','', 'Progress: progress.json; resumable in-flight state and RNG: checkpoint.pt; completed groups: parts/*.pt; source split/IDs/gold: source_anchors in summary.json; anchor statuses: anchor_status.pt. Touch STOP or send SIGINT/SIGTERM to save and stop after the current small scoring chunk. Remove STOP before resuming the same command. Existing outputs are resumed, not overwritten.',''])
    (out/'RESULTS.md').write_text(text);return p


def main(cfg):
    configure(cfg);OmegaConf.resolve(cfg)
    if cfg.runtime.device!='cpu':raise ValueError('This protocol was requested on CPU')
    out=root(cfg);out.mkdir(parents=True,exist_ok=True)
    save_json(out/'corpus.json',{'source_run':str(absolute(cfg.crossfit.results)),'source_anchors':str(absolute(cfg.crossfit.results)/'prepare/anchors.pt'),'cell_names':NAMES,'group_format':'one referenced original focal gold example plus exactly four exported augmented focal pseudo-label examples','scorer_checkpoints':[str(absolute(cfg.crossfit.results)/'teachers'/f'half{i}'/f'seed{seed}'/'model.pt') for i,seed in enumerate(cfg.crossfit.teacher_seeds)],'label_rule':'opposite-half teacher top class >=0.5 compared against original gold; no new source filter','reuse':'compatible first-four-cell outputs from the old run; no both-changed variants','generation_device':cfg.runtime.device,'selection':'only anchors with all four cells; failed anchors discarded after finite budgets'})
    if shutil.disk_usage(out).free<2*2**30:raise OSError('Need at least 2 GiB free for checkpoints and completed shards')
    cfg.forge.store=str(absolute(cfg.forge.store));tracking=start_run(cfg);OmegaConf.save(cfg,out/'config.yaml');print(f'Exclusive cells CPU search: {out}',flush=True);result=run_search(cfg,out);tracking.finish(result);return 0

if __name__=='__main__':run('lion.matched_regime',sys.argv[1:],main_module='exclusive_cells',config_dir=str(ROOT/'conf'),config_name='crossfit_grid')
