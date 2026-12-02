from __future__ import annotations

import argparse, json, random, time
from dataclasses import dataclass
from typing import Iterable
import torch
from torch import nn
import torch.nn.functional as F

from experiments.exp_007_sparse_kda_transformer.train_eval import Config as GenConfig, Gen, masks, route_target, ce, dev
from experiments.exp_001_sparse_write_router.data import token_type_gate_means


@dataclass(frozen=True)
class Fg2Config:
    num_slots:int=8; num_queries:int=4; num_distractors:int=2031; filler_vocab:int=8192; value_vocab:int=64; decoy_count:int=8; overwrite_count:int=4; query_after_overwrites:bool=True
    d_model:int=128; d_key:int=64; d_value:int=64; router_hidden:int=64; ffn_mult:int=4; alpha_mode:str='learned'; route_combine:str='router_only'
    @property
    def gen(self):
        return GenConfig(self.num_slots,self.num_queries,self.num_distractors,self.filler_vocab,self.value_vocab,self.decoy_count,self.overwrite_count,self.query_after_overwrites,self.d_model,self.d_key,self.d_value,self.router_hidden,self.ffn_mult,1,self.alpha_mode,self.route_combine)
    @property
    def vocab_size(self): return self.gen.vocab_size
    @property
    def total_queries(self): return self.gen.total_queries
    @property
    def seq_len(self): return self.gen.seq_len


class Fg2SparseBlock(nn.Module):
    """Closer FG2-style bridge: channelwise beta scales key dimensions before update.

    This is still a sequential prototype, not an official chunkwise FG2-GDN kernel.
    The temporal sparse route g_t is separate from native channelwise beta_t.
    """
    def __init__(self, cfg:Fg2Config, routed:bool=True):
        super().__init__(); self.cfg=cfg; self.routed=routed
        D=cfg.d_model
        self.norm=nn.LayerNorm(D); self.k=nn.Linear(D,cfg.d_key); self.q=nn.Linear(D,cfg.d_key); self.v=nn.Linear(D,cfg.d_value)
        self.alpha=nn.Linear(D,cfg.d_key); self.beta=nn.Linear(D,cfg.d_key); self.read_out=nn.Linear(cfg.d_value,D)
        if routed: self.router=nn.Sequential(nn.Linear(2*D,cfg.router_hidden),nn.Tanh(),nn.Linear(cfg.router_hidden,1))
        self.ffn_norm=nn.LayerNorm(D); self.ffn=nn.Sequential(nn.Linear(D,cfg.ffn_mult*D),nn.GELU(),nn.Linear(cfg.ffn_mult*D,D))
        nn.init.zeros_(self.alpha.weight); nn.init.constant_(self.alpha.bias,2.0)
        nn.init.zeros_(self.beta.weight); nn.init.constant_(self.beta.bias,2.0)
        if routed:
            nn.init.xavier_uniform_(self.router[0].weight); nn.init.zeros_(self.router[0].bias); nn.init.xavier_uniform_(self.router[2].weight); nn.init.constant_(self.router[2].bias,-1.0)
    def forward(self,x,tok,hard_threshold=None):
        B,L,_=x.shape; c=self.cfg; u=self.norm(x); is_key,is_value,is_query=masks(tok,c.gen)
        mem=torch.zeros(B,c.d_key,c.d_value,device=x.device,dtype=x.dtype); pending=torch.zeros(B,c.d_key,device=x.device,dtype=x.dtype)
        ys=[]; gates=[]; beta_means=[]
        for t in range(L):
            ut=u[:,t]
            k=torch.tanh(self.k(ut)); q=torch.tanh(self.q(ut)); v=torch.tanh(self.v(ut))
            alpha=torch.sigmoid(self.alpha(ut)).unsqueeze(-1) if c.alpha_mode=='learned' else torch.ones(B,c.d_key,1,device=x.device,dtype=x.dtype)
            beta=torch.sigmoid(self.beta(ut))
            beta_mean=beta.mean(-1); beta_means.append(beta_mean)
            if self.routed:
                prev=torch.zeros_like(ut) if t==0 else u[:,t-1]
                r=torch.sigmoid(self.router(torch.cat([prev,ut],-1)).squeeze(-1))
                if c.route_combine=='beta_only': g=beta_mean
                elif c.route_combine=='router_only': g=r
                elif c.route_combine=='router_beta': g=r*beta_mean
                else: raise ValueError(c.route_combine)
            else:
                g=(~is_query[:,t]).to(x.dtype)
            if hard_threshold is not None: g=(g>=hard_threshold).to(x.dtype)
            readq=torch.bmm(q.unsqueeze(1),mem).squeeze(1); ys.append(self.read_out(readq))
            uk=torch.where(is_value[:,t,None],pending,k)
            # FG2-like channelwise beta: scale key channel before erase/write.
            khat=uk*torch.sqrt(beta.clamp_min(1e-6))
            read=torch.bmm(khat.unsqueeze(1),mem).squeeze(1); delta=v-read
            mem=alpha*mem + g[:,None,None]*torch.bmm(khat.unsqueeze(2),delta.unsqueeze(1))/float(c.d_key)
            pending=torch.where(is_key[:,t,None],k,pending); gates.append(g)
        y=torch.stack(ys,1); x=x+y; x=x+self.ffn(self.ffn_norm(x))
        return x, torch.stack(gates,1), torch.stack(beta_means,1)


class Fg2LM(nn.Module):
    def __init__(self,cfg:Fg2Config,mode:str):
        super().__init__(); self.cfg=cfg; self.mode=mode; routed=mode!='dense_fg2'
        self.emb=nn.Embedding(cfg.vocab_size,cfg.d_model); self.block=Fg2SparseBlock(cfg,routed); self.head=nn.Linear(cfg.d_model,cfg.vocab_size)
    def forward(self,tok,hard_threshold=None):
        x=self.emb(tok); x,g,beta=self.block(x,tok,hard_threshold)
        qmask=masks(tok,self.cfg.gen)[2]; logits=self.head(x[qmask].view(tok.shape[0],self.cfg.total_queries,-1))
        return {'all_query_logits':logits,'write_gate':g,'beta_gate':beta}


def cfg_from(args, nd): return Fg2Config(args.num_slots,args.num_queries,nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,args.alpha_mode,args.route_combine)

def eval_model(model,cfg,batch,steps,device,seed,thr,frac):
    gen=Gen(cfg.gen,seed,frac); acc=[]; exact=[]; wr=[]; key=[]; val=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch,device); out=model(b['token_ids'],thr); pred=out['all_query_logits'].argmax(-1); ok=pred==b['target_ids']; gm=token_type_gate_means(out['write_gate'],b['token_type_ids'])
        acc.append(float(ok.float().mean())); exact.append(float(ok.all(1).float().mean())); wr.append(float(out['write_gate'].mean())); key.append(gm['gate_on_key']); val.append(gm['gate_on_value']); dist.append(gm['gate_on_distractor'])
    m=lambda xs:float(sum(xs)/len(xs)); return {'seq_len':cfg.seq_len,'query_accuracy':m(acc),'exact_match':m(exact),'write_rate':m(wr),'gate_on_key':m(key),'gate_on_value':m(val),'gate_on_distractor':m(dist)}


def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device)
    max_nd=max(args.train_distractors+args.eval_distractors); base=cfg_from(args,max_nd)
    gens={nd:Gen(cfg_from(args,nd).gen,args.seed+nd,args.value_distractor_frac) for nd in args.train_distractors}
    res={'exp008_fg2_sparse_bridge':True,'device':str(device),'route_combine':args.route_combine,'alpha_mode':args.alpha_mode,'note':'Closer FG2-style channelwise beta bridge; sequential prototype, not official FG2-GDN.'}
    for mode in args.models:
        model=Fg2LM(base,mode).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for _ in range(args.steps):
            nd=random.choice(args.train_distractors); c=cfg_from(args,nd); b=gens[nd].sample_batch(args.batch_size,device); out=model(b['token_ids'])
            loss=ce(out['all_query_logits'],b['target_ids'])
            if mode!='dense_fg2':
                loss=loss+args.lambda_write*out['write_gate'].mean()
                if mode=='calibrated_sparse': loss=loss+args.route_supervision*F.binary_cross_entropy(out['write_gate'],route_target(b,c.gen,out['write_gate'].dtype))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()
        evals=[eval_model(model,cfg_from(args,nd),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold if mode!='dense_fg2' else None,args.value_distractor_frac) for nd in args.eval_distractors]
        res[mode]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':evals}
    return res


def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['dense_fg2','calibrated_sparse']); p.add_argument('--steps',type=int,default=600); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--eval-steps',type=int,default=4)
    p.add_argument('--alpha-mode',choices=['learned','identity'],default='learned'); p.add_argument('--route-combine',choices=['router_only','router_beta','beta_only'],default='router_only')
    p.add_argument('--d-model',type=int,default=128); p.add_argument('--d-key',type=int,default=64); p.add_argument('--d-value',type=int,default=64); p.add_argument('--router-hidden',type=int,default=64); p.add_argument('--ffn-mult',type=int,default=4)
    p.add_argument('--num-slots',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--decoy-count',type=int,default=8); p.add_argument('--overwrite-count',type=int,default=4); p.add_argument('--query-after-overwrites',action='store_true')
    p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239,495,1007,2031]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[2031,4079])
    p.add_argument('--filler-vocab',type=int,default=8192); p.add_argument('--value-vocab',type=int,default=64); p.add_argument('--value-distractor-frac',type=float,default=.25)
    p.add_argument('--lambda-write',type=float,default=.08); p.add_argument('--route-supervision',type=float,default=.2); p.add_argument('--hard-threshold',type=float,default=.1); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
