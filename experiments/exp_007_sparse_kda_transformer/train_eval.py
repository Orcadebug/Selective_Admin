from __future__ import annotations
import argparse,json,random,time
from dataclasses import dataclass
from typing import Iterable
import torch
from torch import nn
import torch.nn.functional as F
from experiments.exp_001_sparse_write_router.data import TokenType, token_type_gate_means

@dataclass(frozen=True)
class Config:
    num_slots:int=8; num_queries:int=4; num_distractors:int=239; filler_vocab:int=2048; value_vocab:int=64; decoy_count:int=0; overwrite_count:int=0; query_after_overwrites:bool=False
    d_model:int=128; d_key:int=64; d_value:int=64; router_hidden:int=64; ffn_mult:int=4; num_layers:int=1; alpha_mode:str="learned"; route_combine:str="router_beta"
    @property
    def remember_id(self): return self.filler_vocab
    @property
    def is_id(self): return self.filler_vocab+1
    @property
    def what_id(self): return self.filler_vocab+2
    @property
    def mention_id(self): return self.filler_vocab+3
    @property
    def maybe_id(self): return self.filler_vocab+4
    @property
    def slot_offset(self): return self.filler_vocab+5
    @property
    def value_offset(self): return self.filler_vocab+5+self.num_slots
    @property
    def vocab_size(self): return self.filler_vocab+5+self.num_slots+self.value_vocab
    @property
    def total_queries(self): return self.num_queries + (self.overwrite_count if self.query_after_overwrites else 0)
    @property
    def ideal_writes(self): return self.num_slots + self.overwrite_count
    @property
    def seq_len(self): return 4*self.num_slots+4*self.decoy_count+4*self.overwrite_count+self.num_distractors+2*self.total_queries

class Gen:
    def __init__(self,cfg:Config,seed=0,value_distractor_frac=0.25): self.cfg=cfg; self.g=torch.Generator().manual_seed(seed); self.value_distractor_frac=value_distractor_frac
    def _distractors(self,n):
        c=self.cfg; fill=torch.randint(0,c.filler_vocab,(n,),generator=self.g)
        if self.value_distractor_frac<=0: return fill.tolist()
        vals=torch.randint(c.value_offset,c.value_offset+c.value_vocab,(n,),generator=self.g); mask=torch.rand(n,generator=self.g)<self.value_distractor_frac
        return torch.where(mask,vals,fill).tolist()
    def sample_batch(self,batch,device):
        c=self.cfg; toks=torch.empty(batch,c.seq_len,dtype=torch.long); types=torch.empty_like(toks); targets=torch.empty(batch,c.total_queries,dtype=torch.long)
        for b in range(batch):
            slots=(torch.arange(c.num_slots)+c.slot_offset).tolist(); vals=(torch.randperm(c.value_vocab,generator=self.g)[:c.num_slots]+c.value_offset).tolist(); pairs=list(zip(slots,vals))
            initial_latest={s:v for s,v in pairs}
            facts=[([c.remember_id,s,c.is_id,v],[int(TokenType.distractor),int(TokenType.key),int(TokenType.distractor),int(TokenType.value)]) for s,v in pairs]
            overwrites=[]
            if c.overwrite_count>0:
                for j in torch.randint(0,c.num_slots,(c.overwrite_count,),generator=self.g).tolist():
                    nv=int(torch.randint(c.value_offset,c.value_offset+c.value_vocab,(1,),generator=self.g).item())
                    s=pairs[j][0]
                    overwrites.append(([c.remember_id,s,c.is_id,nv],[int(TokenType.distractor),int(TokenType.key),int(TokenType.distractor),int(TokenType.value)]))
            decoys=[]
            if c.decoy_count>0:
                for j in torch.randint(0,c.num_slots,(c.decoy_count,),generator=self.g).tolist():
                    dv=int(torch.randint(c.value_offset,c.value_offset+c.value_vocab,(1,),generator=self.g).item())
                    # Two decoy forms: MENTION slot IS value and REMEMBER slot MAYBE value.
                    # Decoy values are typed as distractors for gate diagnostics.
                    if bool(torch.randint(0,2,(1,),generator=self.g).item()):
                        decoys.append(([c.mention_id,pairs[j][0],c.is_id,dv],[int(TokenType.distractor)]*4))
                    else:
                        decoys.append(([c.remember_id,pairs[j][0],c.maybe_id,dv],[int(TokenType.distractor)]*4))
            blocks=facts+decoys+[([d],[int(TokenType.distractor)]) for d in self._distractors(c.num_distractors)]
            seq=[]; typ=[]
            for i in torch.randperm(len(blocks),generator=self.g).tolist(): ids,ts=blocks[i]; seq+=ids; typ+=ts
            # Optional true overwrites occur after the shuffled prefix. With
            # query_after_overwrites, each overwrite is immediately queried to test
            # time-correct mutable memory. Targets are updated online so repeated
            # same-slot overwrites do not leak future overwrite values into earlier
            # immediate-query labels.
            latest=dict(initial_latest)
            qi=0
            for ids,ts in overwrites:
                seq+=ids; typ+=ts
                slot=ids[1]; latest[slot]=ids[3]
                if c.query_after_overwrites:
                    seq += [c.what_id,slot]; typ += [int(TokenType.distractor),int(TokenType.query)]; targets[b,qi]=latest[slot]; qi+=1
            for j in torch.randperm(c.num_slots,generator=self.g)[:c.num_queries].tolist():
                slot=pairs[j][0]
                seq += [c.what_id,slot]; typ += [int(TokenType.distractor),int(TokenType.query)]; targets[b,qi]=latest[slot]; qi+=1
            toks[b]=torch.tensor(seq); types[b]=torch.tensor(typ)
        return {'token_ids':toks.to(device),'token_type_ids':types.to(device),'target_ids':targets.to(device)}

def masks(tok,c:Config):
    prev=torch.zeros_like(tok); prev[:,1:]=tok[:,:-1]
    prev2=torch.zeros_like(tok); prev2[:,2:]=tok[:,:-2]
    prev3=torch.zeros_like(tok); prev3[:,3:]=tok[:,:-3]
    is_slot=(tok>=c.slot_offset)&(tok<c.slot_offset+c.num_slots)
    slot_before_is=(prev2>=c.slot_offset)&(prev2<c.slot_offset+c.num_slots)
    is_key=is_slot&(prev==c.remember_id)
    # Contextual value role requires the full REMEMBER slot IS value pattern.
    # This prevents future decoy forms like MENTION slot IS value from being
    # treated as true writes merely because the previous token is IS.
    is_value=(tok>=c.value_offset)&(tok<c.value_offset+c.value_vocab)&(prev==c.is_id)&slot_before_is&(prev3==c.remember_id)
    is_query=is_slot&(prev==c.what_id)
    return is_key,is_value,is_query

def route_target(batch,c,dtype):
    return masks(batch['token_ids'],c)[1].to(dtype)

class SparseKdaBlock(nn.Module):
    def __init__(self,cfg:Config,routed=True,route_mode:str="learned"):
        super().__init__(); self.cfg=cfg; self.routed=routed; self.route_mode=route_mode
        D=cfg.d_model; self.norm=nn.LayerNorm(D); self.k=nn.Linear(D,cfg.d_key); self.q=nn.Linear(D,cfg.d_key); self.v=nn.Linear(D,cfg.d_value)
        self.alpha=nn.Linear(D,cfg.d_key); self.beta=nn.Linear(D,1); self.read_out=nn.Linear(cfg.d_value,D)
        if routed and route_mode=="learned": self.router=nn.Sequential(nn.Linear(2*D,cfg.router_hidden),nn.Tanh(),nn.Linear(cfg.router_hidden,1))
        self.ffn_norm=nn.LayerNorm(D); self.ffn=nn.Sequential(nn.Linear(D,cfg.ffn_mult*D),nn.GELU(),nn.Linear(cfg.ffn_mult*D,D))
        self.reset_parameters()
    def reset_parameters(self):
        # Retrieval tasks require long retention through distractor spans. Initialize
        # alpha near 1 and beta high, then let training adjust. This is a mini
        # KDA/GDN bridge, not a claim about default FG2 initialization.
        nn.init.zeros_(self.alpha.weight); nn.init.constant_(self.alpha.bias,5.0)
        nn.init.zeros_(self.beta.weight); nn.init.constant_(self.beta.bias,2.0)
        if self.routed and self.route_mode=="learned":
            nn.init.xavier_uniform_(self.router[0].weight); nn.init.zeros_(self.router[0].bias)
            nn.init.xavier_uniform_(self.router[2].weight); nn.init.constant_(self.router[2].bias,-1.0)
    def forward(self,x,tok,hard_threshold=None):
        B,L,_=x.shape; c=self.cfg; u=self.norm(x); is_key,is_value,is_query=masks(tok,c)
        mem=torch.zeros(B,c.d_key,c.d_value,device=x.device,dtype=x.dtype); pending=torch.zeros(B,c.d_key,device=x.device,dtype=x.dtype); ys=[]; gates=[]
        for t in range(L):
            ut=u[:,t]; k=torch.tanh(self.k(ut)); q=torch.tanh(self.q(ut)); v=torch.tanh(self.v(ut))
            a=(torch.ones(B,c.d_key,1,device=x.device,dtype=x.dtype) if c.alpha_mode=="identity" else torch.sigmoid(self.alpha(ut)).unsqueeze(-1)); beta=torch.sigmoid(self.beta(ut)).squeeze(-1)
            if self.routed and self.route_mode=="learned":
                prev=torch.zeros_like(ut) if t==0 else u[:,t-1]
                router_score=torch.sigmoid(self.router(torch.cat([prev,ut],-1)).squeeze(-1))
                if c.route_combine=="beta_only":
                    g=beta
                elif c.route_combine=="router_only":
                    g=router_score
                elif c.route_combine=="router_beta":
                    g=router_score*beta
                else:
                    raise ValueError(f"unknown route_combine={c.route_combine}")
            elif self.route_mode=="oracle_event":
                # Upper-bound sparse execution baseline: write exactly true
                # REMEMBER slot IS value events (including true overwrites).
                g=is_value[:,t].to(x.dtype)
            elif self.route_mode=="random_writer":
                # Capacity-matched negative control: write a random subset of
                # non-query positions with the same expected count as the oracle.
                p_write=min(1.0, float(c.ideal_writes)/max(float(c.seq_len-c.total_queries),1.0))
                g=(torch.rand(B,device=x.device)<p_write).to(x.dtype)
            elif self.route_mode in ["payload_classifier", "payload_no_context"]:
                # Token-identity leakage baselines: write every value-vocabulary
                # token, including value-token distractors, regardless of context.
                g=((tok[:,t]>=c.value_offset)&(tok[:,t]<c.value_offset+c.value_vocab)).to(x.dtype)
            else:
                g=torch.ones(B,device=x.device,dtype=x.dtype)*beta
            g=g*(~is_query[:,t]).to(g.dtype)
            if hard_threshold is not None and self.routed and self.route_mode=="learned": g=(g>=hard_threshold).to(g.dtype)
            readq=torch.bmm(q.unsqueeze(1),mem).squeeze(1); ys.append(self.read_out(readq))
            # payload_no_context is a stricter no-context baseline: it writes
            # value-token IDs but never uses the contextual pending slot key.
            uk=k if self.route_mode=="payload_no_context" else torch.where(is_value[:,t,None],pending,k); read=torch.bmm(uk.unsqueeze(1),mem).squeeze(1); delta=v-read
            mem=a*mem + g[:,None,None]*torch.bmm(uk.unsqueeze(2),delta.unsqueeze(1))/float(c.d_key)
            pending=torch.where(is_key[:,t,None],k,pending); gates.append(g)
        y=torch.stack(ys,1); x=x+y; x=x+self.ffn(self.ffn_norm(x)); return x,torch.stack(gates,1)

class MiniSparseKdaLM(nn.Module):
    def __init__(self,cfg:Config,mode:str):
        super().__init__(); self.cfg=cfg; self.mode=mode; routed=(mode not in ['dense_kda','payload_classifier','payload_no_context','oracle_event','random_writer'])
        route_mode=mode if mode in ['payload_classifier','payload_no_context','oracle_event','random_writer'] else 'learned'
        self.emb=nn.Embedding(cfg.vocab_size,cfg.d_model); self.blocks=nn.ModuleList([SparseKdaBlock(cfg,routed=routed,route_mode=route_mode) for _ in range(cfg.num_layers)]); self.head=nn.Linear(cfg.d_model,cfg.vocab_size)
    def forward(self,tok,hard_threshold=None):
        x=self.emb(tok); all_g=[]
        for b in self.blocks:
            x,g=b(x,tok,hard_threshold); all_g.append(g)
        is_query=masks(tok,self.cfg)[2]; logits=self.head(x[is_query].view(tok.shape[0],self.cfg.total_queries,-1))
        return {'all_query_logits':logits,'write_gate':torch.stack(all_g,0).mean(0)}

def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)
def ce(logits,tgt): return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),tgt.reshape(-1))
@torch.no_grad()
def eval_model(model,c,batch,steps,device,seed,thr,frac):
    gen=Gen(c,seed,frac); acc=[]; exact=[]; wr=[]; key=[]; val=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch,device); out=model(b['token_ids'],thr); pred=out['all_query_logits'].argmax(-1); ok=pred==b['target_ids']; gm=token_type_gate_means(out['write_gate'],b['token_type_ids'])
        acc.append(float(ok.float().mean())); exact.append(float(ok.all(1).float().mean())); wr.append(float(out['write_gate'].mean())); key.append(gm['gate_on_key']); val.append(gm['gate_on_value']); dist.append(gm['gate_on_distractor'])
    m=lambda xs:float(sum(xs)/len(xs)); return {'seq_len':c.seq_len,'query_accuracy':m(acc),'exact_match':m(exact),'write_rate':m(wr),'gate_on_key':m(key),'gate_on_value':m(val),'gate_on_distractor':m(dist),'query_acc_per_write':m(acc)/max(m(wr),1e-6)}

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device); max_nd=max(args.train_distractors+args.eval_distractors)
    base=Config(args.num_slots,args.num_queries,max_nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,args.num_layers,args.alpha_mode,args.route_combine)
    res={'device':str(device),'exp007_sparse_kda_transformer':True,'value_distractor_frac':args.value_distractor_frac,'decoy_count':args.decoy_count,'overwrite_count':args.overwrite_count,'query_after_overwrites':args.query_after_overwrites,'alpha_mode':args.alpha_mode,'route_combine':args.route_combine,'train_distractors':args.train_distractors}
    gens={nd:Gen(Config(args.num_slots,args.num_queries,nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,args.num_layers,args.alpha_mode,args.route_combine),args.seed+nd,args.value_distractor_frac) for nd in args.train_distractors}
    for mode in args.models:
        model=MiniSparseKdaLM(base,mode).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for _ in range(args.steps):
            nd=random.choice(args.train_distractors); c=Config(args.num_slots,args.num_queries,nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,args.num_layers,args.alpha_mode,args.route_combine)
            b=gens[nd].sample_batch(args.batch_size,device); out=model(b['token_ids']); loss=ce(out['all_query_logits'],b['target_ids'])
            if mode not in ['dense_kda','payload_classifier','payload_no_context','oracle_event','random_writer']:
                loss=loss+args.lambda_write*out['write_gate'].mean()
                if mode in ['calibrated_sparse','distilled_sparse']:
                    weight=args.route_supervision if mode=='calibrated_sparse' else args.distill_supervision
                    loss=loss+weight*F.binary_cross_entropy(out['write_gate'],route_target(b,c,out['write_gate'].dtype))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()
        evals=[eval_model(model,Config(args.num_slots,args.num_queries,nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,args.num_layers,args.alpha_mode,args.route_combine),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold if mode not in ['dense_kda','payload_classifier','payload_no_context','oracle_event','random_writer'] else None,args.value_distractor_frac) for nd in args.eval_distractors]
        res[mode]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':evals}
    return res

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['dense_kda','calibrated_sparse','distilled_sparse','task_write','payload_classifier','payload_no_context','oracle_event','random_writer']); p.add_argument('--steps',type=int,default=600); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--eval-steps',type=int,default=4); p.add_argument('--num-layers',type=int,default=1); p.add_argument('--alpha-mode',choices=['learned','identity'],default='learned'); p.add_argument('--route-combine',choices=['router_beta','router_only','beta_only'],default='router_beta'); p.add_argument('--d-model',type=int,default=128); p.add_argument('--d-key',type=int,default=64); p.add_argument('--d-value',type=int,default=64); p.add_argument('--router-hidden',type=int,default=64); p.add_argument('--ffn-mult',type=int,default=4); p.add_argument('--num-slots',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--decoy-count',type=int,default=0); p.add_argument('--overwrite-count',type=int,default=0); p.add_argument('--query-after-overwrites',action='store_true'); p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[239,495]); p.add_argument('--filler-vocab',type=int,default=2048); p.add_argument('--value-vocab',type=int,default=64); p.add_argument('--value-distractor-frac',type=float,default=0.25); p.add_argument('--lambda-write',type=float,default=.08); p.add_argument('--route-supervision',type=float,default=.2); p.add_argument('--distill-supervision',type=float,default=.05); p.add_argument('--hard-threshold',type=float,default=.1); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
