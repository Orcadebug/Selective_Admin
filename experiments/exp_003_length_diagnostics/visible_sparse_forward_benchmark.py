from __future__ import annotations
import argparse,json,time
from typing import Iterable
import torch
import torch.nn.functional as F

from experiments.exp_003_length_diagnostics.selective_copy_visible_control import Config, Gen, VisibleControlMemory


def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)

def gather_positions(mask: torch.Tensor) -> torch.Tensor:
    rows=[]
    for b in range(mask.shape[0]):
        rows.append(mask[b].nonzero(as_tuple=False).squeeze(1))
    lens={int(r.numel()) for r in rows}
    if len(lens)!=1: raise RuntimeError(f'variable event counts unsupported in this benchmark: {lens}')
    return torch.stack(rows,0)

def dense_forward(model: VisibleControlMemory, tok: torch.Tensor, mode: str):
    # mode='all' writes every non-query token; mode='event' writes payload-after-marker only.
    B,L=tok.shape; c=model.cfg; h=model.norm(model.emb(tok)); is_key,is_value,is_query=model.visible_masks(tok)
    if mode=='event':
        gate=torch.zeros(B,L,device=tok.device,dtype=h.dtype); gate[is_value]=1.0
    elif mode=='all':
        gate=(~is_query).to(h.dtype)
    else: raise ValueError(mode)
    mem=torch.zeros(B,c.d_key,c.d_value,device=tok.device,dtype=h.dtype); pending=torch.zeros(B,c.d_key,device=tok.device,dtype=h.dtype); logits=[]
    for t in range(L):
        ht=h[:,t]; k=torch.tanh(model.key(ht)); v=torch.tanh(model.val(ht)); q=torch.tanh(model.query(ht))
        if is_query[:,t].any(): logits.append(model.out(torch.bmm(q.unsqueeze(1),mem).squeeze(1)))
        uk=torch.where(is_value[:,t,None],pending,k); read=torch.bmm(uk.unsqueeze(1),mem).squeeze(1); delta=v-read
        mem=mem+gate[:,t,None,None]*torch.bmm(uk.unsqueeze(2),delta.unsqueeze(1))/float(c.d_key)
        pending=torch.where(is_key[:,t,None],k,pending)
    return torch.stack(logits,1), mem

def sparse_visible_forward(model: VisibleControlMemory, tok: torch.Tensor):
    # Task-specific sparse path: h is computed for all tokens, but key/value/query projections
    # and memory updates run only on visible marker/payload/query positions.
    B,L=tok.shape; c=model.cfg; h=model.norm(model.emb(tok)); is_key,is_value,is_query=model.visible_masks(tok)
    payload_pos=gather_positions(is_value)  # [B,W]
    marker_pos=payload_pos-1
    qpos=torch.arange(L-c.num_queries,L,device=tok.device).expand(B,c.num_queries)
    ba=torch.arange(B,device=tok.device)
    mem=torch.zeros(B,c.d_key,c.d_value,device=tok.device,dtype=h.dtype)
    for j in range(payload_pos.shape[1]):
        mk=marker_pos[:,j]; pv=payload_pos[:,j]
        k=torch.tanh(model.key(h[ba,mk])); v=torch.tanh(model.val(h[ba,pv]))
        read=torch.bmm(k.unsqueeze(1),mem).squeeze(1); delta=v-read
        mem=mem+torch.bmm(k.unsqueeze(2),delta.unsqueeze(1))/float(c.d_key)
    logits=[]
    for j in range(c.num_queries):
        q=torch.tanh(model.query(h[ba,qpos[:,j]])); logits.append(model.out(torch.bmm(q.unsqueeze(1),mem).squeeze(1)))
    return torch.stack(logits,1), mem

def bench(fn,warmup,iters,device):
    for _ in range(warmup): out=fn()
    if device.type=='cuda': torch.cuda.synchronize()
    t0=time.perf_counter(); out=None
    for _ in range(iters): out=fn()
    if device.type=='cuda': torch.cuda.synchronize()
    return (time.perf_counter()-t0)*1000/iters,out

def run(args):
    torch.manual_seed(args.seed); device=dev(args.device); res={'device':str(device),'batch_size':args.batch_size,'num_slots':args.num_slots,'num_queries':args.num_queries}
    for nd in args.distractors:
        c=Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab,args.d_model,args.d_key,args.d_value)
        gen=Gen(c,args.seed+nd); b=gen.sample_batch(args.batch_size,device); model=VisibleControlMemory(c,routed=False).to(device).eval()
        dense_all_ms,(dense_all_logits,_) = bench(lambda: dense_forward(model,b['token_ids'],'all'),args.warmup,args.iters,device)
        dense_event_ms,(dense_event_logits,_) = bench(lambda: dense_forward(model,b['token_ids'],'event'),args.warmup,args.iters,device)
        sparse_ms,(sparse_logits,_) = bench(lambda: sparse_visible_forward(model,b['token_ids']),args.warmup,args.iters,device)
        res[str(c.seq_len)]={'num_distractors':nd,'dense_all_full_ms':dense_all_ms,'dense_event_full_ms':dense_event_ms,'sparse_visible_full_ms':sparse_ms,'speedup_vs_dense_all':dense_all_ms/max(sparse_ms,1e-9),'speedup_vs_dense_event':dense_event_ms/max(sparse_ms,1e-9),'write_rate':args.num_slots/c.seq_len,'max_logit_error_vs_dense_event':float((dense_event_logits-sparse_logits).abs().max().item())}
    return res

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--distractors',nargs='+',type=int,default=[495,1007,2031]); p.add_argument('--distractor-vocab',type=int,default=2048); p.add_argument('--payload-vocab',type=int,default=64); p.add_argument('--num-slots',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--d-model',type=int,default=64); p.add_argument('--d-key',type=int,default=32); p.add_argument('--d-value',type=int,default=32); p.add_argument('--warmup',type=int,default=5); p.add_argument('--iters',type=int,default=20); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
