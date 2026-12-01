"""Batched word/context interventions for matched_regime's cross-fitted cell dataset.

Patterns: changed word only, changed context only, both changed. Each has
same-gold/any-flip targets, judged by the opposite-half teacher. Changed slots
are one whole WordPiece; untouched words retain every original piece.
"""
import time
import torch
from torch.utils.data import DataLoader
from ..data import BucketBatches
from ..runtime import autocast

PATTERNS=('word','context','both')
CELLS=tuple(f'{p}_{y}' for p in PATTERNS for y in ('same','flip'))


def collate(rows):
    width=max(len(r['ids']) for r in rows);ids=torch.zeros(len(rows),width,dtype=torch.long);wid=torch.full_like(ids,-1)
    for i,r in enumerate(rows):
        n=len(r['ids']);ids[i,:n]=r['ids'];wid[i,:n]=r['word_ids']
    return {'ids':ids,'word_ids':wid,'lengths':torch.tensor([len(r['ids']) for r in rows]),
            'focal':torch.tensor([r['focal'] for r in rows]),'gold':torch.tensor([r['gold'] for r in rows]),
            'fold':torch.tensor([r['fold'] for r in rows]),'anchor':torch.tensor([r['anchor'] for r in rows])}


def batches(rows,cfg):
    sampler=BucketBatches([len(r['ids']) for r in rows],cfg.crossfit.anchor_batch_size,True,cfg.crossfit.generation_seed)
    # Bound both attention work and the number of MLM vocabulary distributions.
    class Bounded:
        def __iter__(self):
            for indices in sampler:
                L=max(len(rows[i]['ids']) for i in indices);W=max(int(rows[i]['word_ids'].max())+1 for i in indices)
                size=max(1,min(len(indices),cfg.crossfit.attention_budget//(L*L),cfg.crossfit.masked_position_budget//max(1,W)))
                for start in range(0,len(indices),size):yield indices[start:start+size]
    return DataLoader(rows,batch_sampler=Bounded(),collate_fn=collate,num_workers=cfg.runtime.workers,pin_memory=cfg.runtime.device.startswith('cuda'))


@torch.no_grad()
def propose(batch,pattern,encoder,allowed,cfg,rng,draws,word_cache=None):
    ids=batch['ids'];wid=batch['word_ids'];B,L=ids.shape;device=ids.device;positions=torch.arange(L,device=device)[None];attention=positions<batch['lengths'][:,None];ordinary=wid>=0;focal=batch['focal'];W=int(wid.max())+1;word=torch.arange(W,device=device)[None]
    word_counts=torch.zeros(B,W,device=device,dtype=torch.long).scatter_add_(1,wid.clamp_min(0),ordinary.long());first=ordinary&torch.cat((torch.ones(B,1,device=device,dtype=torch.bool),wid[:,1:]!=wid[:,:-1]),1)
    first_ids=torch.zeros(B,W,device=device,dtype=torch.long).scatter_add_(1,wid.clamp_min(0),ids*first)
    eligible=(word_counts>0)&(word!=focal[:,None]);selected=torch.zeros_like(eligible)
    if pattern!=0:
        n=torch.floor(eligible.sum(-1)*cfg.crossfit.context_fraction+0.5).long().clamp_min(1)
        ranks=torch.rand(eligible.shape,device=device,generator=rng).masked_fill(~eligible,torch.inf).argsort(-1).argsort(-1);selected=eligible&(ranks<n[:,None])
    if pattern!=1:selected.scatter_(1,focal[:,None],True)
    dropped=ordinary&selected.gather(1,wid.clamp_min(0));keep=attention&(~dropped|first);new_position=keep.long().cumsum(-1)-1;lengths=keep.sum(-1);width=int(lengths.max());owner=torch.arange(B,device=device)[:,None].expand_as(ids)
    masked=torch.zeros(B,width,device=device,dtype=torch.long);new_wid=torch.full_like(masked,-1);mask=torch.zeros_like(masked,dtype=torch.bool)
    masked[owner[keep],new_position[keep]]=torch.where(dropped,torch.full_like(ids,103),ids)[keep];new_wid[owner[keep],new_position[keep]]=wid[keep];mask[owner[keep],new_position[keep]]=(dropped&first)[keep];new_attention=torch.arange(width,device=device)[None]<lengths[:,None]
    if pattern==0 and word_cache is not None:
        slots=word_cache['slots'];missing=~word_cache['ready'][slots]
        if missing.any():
            with autocast(cfg):logits=encoder(masked[missing],new_attention[missing],mask[missing],mlm=True)['logits'].float()
            logits[:,~allowed]=-torch.inf
            word_cache['probabilities'][slots[missing]]=logits.softmax(-1)
            word_cache['ready'][slots[missing]]=True
        probabilities=word_cache['probabilities'][slots]
    else:
        with autocast(cfg):logits=encoder(masked,new_attention,mask,mlm=True)['logits'].float()
        logits[:,~allowed]=-torch.inf;probabilities=logits.softmax(-1)
    sample=torch.multinomial(probabilities,draws,replacement=True,generator=rng)
    candidates=masked[:,None].expand(-1,draws,-1).clone();mo,mp=mask.nonzero(as_tuple=True);candidates[mo,:,mp]=sample
    # Actual word changes, not merely selected mask positions. Multi-piece
    # originals necessarily differ from the sampled single-piece whole word.
    mw=new_wid[mo,mp];changed=(word_counts[mo,mw,None]!=1)|(sample!=first_ids[mo,mw,None]);changes=torch.zeros(B,draws,W,device=device,dtype=torch.bool);changes[mo,:,mw]=changed
    word_changed=changes.gather(2,focal[:,None,None].expand(-1,draws,1)).squeeze(-1);context_changed=(changes&(word!=focal[:,None])[:,None]).any(-1)
    valid=(word_changed if pattern!=1 else ~word_changed)&(context_changed if pattern!=0 else ~context_changed)
    return candidates,new_wid,lengths,valid,word_changed,context_changed


@torch.no_grad()
def score(candidates,wid,lengths,focal,fold,encoder,teachers,cfg):
    B,K,L=candidates.shape;flat=candidates.flatten(0,1);words=wid[:,None].expand(-1,K,-1).reshape(-1,L);length=lengths.repeat_interleave(K);f=focal.repeat_interleave(K);teacher=1-fold.repeat_interleave(K);probabilities=torch.empty(B*K,teachers[0].output_bias.shape[-1],device=flat.device)
    size=max(1,min(cfg.crossfit.score_batch_size,cfg.crossfit.attention_budget//(L*L)))
    for start in range(0,len(flat),size):
        end=min(len(flat),start+size);position=words[start:end]==f[start:end,None];attention=torch.arange(L,device=flat.device)[None]<length[start:end,None]
        with autocast(cfg):h=encoder(flat[start:end],attention,position)['features'].float()
        owners=position.nonzero(as_tuple=True)[0];x=h.new_zeros(end-start,h.shape[-1]).index_add_(0,owners,h)/position.sum(-1)[:,None]
        for t,model in enumerate(teachers):
            take=teacher[start:end]==t
            if take.any():
                with autocast(cfg):p=model(x[take,None]).squeeze(1).float().softmax(-1)
                probabilities[start:end][take]=p
    confidence,prediction=probabilities.max(-1)
    return prediction.reshape(B,K),confidence.reshape(B,K)


@torch.no_grad()
def fill_batch(batch,encoder,teachers,allowed,cfg,rng,max_proposals):
    device=cfg.runtime.device;b={k:v.to(device,non_blocking=True) for k,v in batch.items()};B,L=b['ids'].shape
    found=torch.zeros(B,6,dtype=torch.bool,device=device);output_ids=torch.zeros(B,6,L,dtype=torch.int32,device=device);output_wid=torch.full_like(output_ids,-1);lengths=torch.zeros(B,6,dtype=torch.long,device=device);labels=torch.full_like(lengths,-1);confidence=torch.zeros(B,6,device=device);accepted_at=torch.zeros_like(lengths);attempts=torch.zeros(B,3,device=device,dtype=torch.long);changed_rejections=torch.zeros_like(attempts);low_confidence=torch.zeros_like(attempts)
    start=time.monotonic()
    for pattern in range(3):
        possible=torch.ones(B,device=device,dtype=torch.bool) if pattern==0 else b['word_ids'].max(-1).values>=1
        for step in range(0,max_proposals,cfg.crossfit.draws_per_mask):
            pending=(~found[:,2*pattern:2*pattern+2].all(-1))&possible;active=pending.nonzero().flatten()
            if not len(active):break
            sub={k:v[active] for k,v in b.items()};draws=min(cfg.crossfit.draws_per_mask,max_proposals-step)
            candidates,wid,lens,valid,_,_=propose(sub,pattern,encoder,allowed,cfg,rng,draws);pred,conf=score(candidates,wid,lens,sub['focal'],sub['fold'],encoder,teachers,cfg);attempts[active,pattern]+=draws;changed_rejections[active,pattern]+=(~valid).sum(-1);low_confidence[active,pattern]+=(valid&(conf<cfg.crossfit.threshold)).sum(-1)
            for flip in (0,1):
                cell=2*pattern+flip;accept=valid&(conf>=cfg.crossfit.threshold)&((pred!=sub['gold'][:,None])==bool(flip))&(~found[active,cell,None]);first=torch.where(accept,torch.arange(draws,device=device),draws).amin(-1);chosen=first<draws;a=active[chosen];j=first[chosen];local=chosen.nonzero().flatten();width=candidates.shape[-1]
                found[a,cell]=True;output_ids[a,cell,:width]=candidates[local,j].int();output_wid[a,cell,:width]=wid[local].int();lengths[a,cell]=lens[local];labels[a,cell]=pred[local,j];confidence[a,cell]=conf[local,j];accepted_at[a,cell]=step+j+1
            if cfg.runtime.device.startswith('cuda'):torch.cuda.synchronize()
            if cfg.crossfit.batch_pause_seconds:time.sleep(cfg.crossfit.batch_pause_seconds)
    anchor,cell=found.nonzero(as_tuple=True);lens=lengths[anchor,cell];valid=torch.arange(L,device=device)[None]<lens[:,None];offsets=torch.cat((lens.new_zeros(1),lens.cumsum(0)))
    return {'anchor':b['anchor'][anchor].cpu(),'cell':cell.cpu(),'focal':b['focal'][anchor].cpu(),'source_gold':b['gold'][anchor].cpu(),'teacher':(1-b['fold'][anchor]).cpu(),'y':labels[anchor,cell].cpu(),'confidence':confidence[anchor,cell].cpu(),'accepted_at':accepted_at[anchor,cell].cpu(),'input_ids':output_ids[anchor,cell][valid].cpu(),'word_ids':output_wid[anchor,cell][valid].cpu(),'offsets':offsets.cpu(),'batch_anchors':b['anchor'].cpu(),'found':found.cpu(),'attempts':attempts.cpu(),'change_rejections':changed_rejections.cpu(),'low_confidence':low_confidence.cpu(),'seconds':time.monotonic()-start}


@torch.no_grad()
def score_new(candidates,wid,lengths,focal,fold,valid,encoder,teachers,cfg,cache=None):
    """Skip reconstructions and repeated queries without changing the sampler.

    Word-only cache keys are (active anchor slot, sampled token); context-only
    completions are deduplicated within this draw batch by anchor and exact IDs.
    """
    B,K,L=candidates.shape;device=candidates.device;prediction=torch.full((B,K),-1,dtype=torch.long,device=device);confidence=torch.zeros(B,K,device=device);pairs=valid.nonzero()
    if not len(pairs):return prediction,confidence,0
    if cache is None:
        keys=torch.cat((pairs[:,:1],candidates[pairs[:,0],pairs[:,1]]),1);unique,inverse=torch.unique(keys,dim=0,return_inverse=True);owner=unique[:,0];queries=unique[:,1:]
        pred,conf=score(queries[:,None],wid[owner],lengths[owner],focal[owner],fold[owner],encoder,teachers,cfg);prediction[pairs[:,0],pairs[:,1]]=pred[:,0][inverse];confidence[pairs[:,0],pairs[:,1]]=conf[:,0][inverse];return prediction,confidence,len(unique)
    position=(wid==focal[:,None]).long().argmax(-1);tokens=candidates.gather(2,position[:,None,None].expand(-1,K,1)).squeeze(-1);slots=cache['slots'];known=cache['prediction'][slots[:,None],tokens];unknown=valid&(known<0);new=unknown.nonzero();encoded=0
    if len(new):
        keys=slots[new[:,0]]*cache['prediction'].shape[1]+tokens[new[:,0],new[:,1]];unique,inverse=torch.unique(keys,return_inverse=True);first=torch.full((len(unique),),len(new),device=device,dtype=torch.long);first.scatter_reduce_(0,inverse,torch.arange(len(new),device=device),reduce='amin');owner=new[first,0];draw=new[first,1]
        pred,conf=score(candidates[owner,draw][:,None],wid[owner],lengths[owner],focal[owner],fold[owner],encoder,teachers,cfg);cache['prediction'][slots[owner],tokens[owner,draw]]=pred[:,0].short();cache['confidence'][slots[owner],tokens[owner,draw]]=conf[:,0];encoded=len(unique)
    prediction[valid]=cache['prediction'][slots[:,None],tokens][valid].long();confidence[valid]=cache['confidence'][slots[:,None],tokens][valid]
    return prediction,confidence,encoded
