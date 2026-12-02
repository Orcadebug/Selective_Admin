from __future__ import annotations

import argparse, json, random, time
from dataclasses import dataclass
from typing import Iterable
import torch
from torch import nn
import torch.nn.functional as F

from experiments.exp_001_sparse_write_router.data import TokenType, token_type_gate_means


@dataclass(frozen=True)
class Config:
    num_keys:int=8; num_queries:int=4; num_distractors:int=1024; filler_vocab:int=8192; value_vocab:int=64; decoy_count:int=8; overwrite_count:int=4; query_after_overwrites:bool=True
    hard_decoy_templates:bool=False; surface_family:str='canonical'
    d_model:int=128; d_key:int=64; d_value:int=64; router_hidden:int=64; ffn_mult:int=4; alpha_mode:str='learned'; route_combine:str='router_only'; router_token_features:bool=False
    @property
    def the_id(self): return self.filler_vocab
    @property
    def value_word_id(self): return self.filler_vocab+1
    @property
    def of_id(self): return self.filler_vocab+2
    @property
    def key_word_id(self): return self.filler_vocab+3
    @property
    def is_id(self): return self.filler_vocab+4
    @property
    def might_id(self): return self.filler_vocab+5
    @property
    def be_id(self): return self.filler_vocab+6
    @property
    def mentioned_id(self): return self.filler_vocab+7
    @property
    def with_id(self): return self.filler_vocab+8
    @property
    def what_id(self): return self.filler_vocab+9
    @property
    def qmark_id(self): return self.filler_vocab+10
    @property
    def not_id(self): return self.filler_vocab+11
    @property
    def says_id(self): return self.filler_vocab+12
    @property
    def remember_id(self): return self.filler_vocab+13
    @property
    def as_id(self): return self.filler_vocab+14
    @property
    def update_id(self): return self.filler_vocab+15
    @property
    def to_id(self): return self.filler_vocab+16
    @property
    def assign_id(self): return self.filler_vocab+17
    @property
    def now_id(self): return self.filler_vocab+18
    @property
    def means_id(self): return self.filler_vocab+19
    @property
    def claim_id(self): return self.filler_vocab+20
    @property
    def maybe_id(self): return self.filler_vocab+21
    @property
    def later_id(self): return self.filler_vocab+22
    @property
    def rumor_id(self): return self.filler_vocab+23
    @property
    def could_id(self): return self.filler_vocab+24
    @property
    def deny_id(self): return self.filler_vocab+25
    @property
    def store_id(self): return self.filler_vocab+26
    @property
    def key_offset(self): return self.filler_vocab+27
    @property
    def value_offset(self): return self.filler_vocab+27+self.num_keys
    @property
    def vocab_size(self): return self.filler_vocab+27+self.num_keys+self.value_vocab
    @property
    def total_queries(self): return self.num_queries + (self.overwrite_count if self.query_after_overwrites else 0)
    @property
    def true_len(self): return 7
    @property
    def decoy_len(self): return 7
    @property
    def query_len(self): return 7
    @property
    def seq_len(self):
        return self.num_keys*self.true_len + self.overwrite_count*self.true_len + self.decoy_count*self.decoy_len + self.num_distractors + self.total_queries*self.query_len


def _surface_true_variants(c:Config,k:int,v:int):
    canonical = [c.the_id,c.value_word_id,c.of_id,c.key_word_id,k,c.is_id,v]
    mixed = [
        canonical,
        [c.remember_id,c.key_word_id,k,c.as_id,c.value_word_id,c.is_id,v],
    ]
    heldout = [
        [c.assign_id,c.key_word_id,k,c.now_id,c.value_word_id,c.to_id,v],
        [c.update_id,c.key_word_id,k,c.to_id,c.value_word_id,c.is_id,v],
        [c.means_id,c.key_word_id,k,c.as_id,c.value_word_id,c.is_id,v],
    ]
    if c.surface_family == 'canonical': return [canonical]
    if c.surface_family == 'mixed_train': return mixed
    if c.surface_family == 'heldout_eval': return heldout
    raise ValueError(f'unknown surface_family={c.surface_family!r}')


def _surface_decoy_variants(c:Config,k:int,v:int):
    canonical = [
        [c.the_id,c.value_word_id,c.of_id,c.key_word_id,k,c.might_id,v],
        [c.mentioned_id,c.key_word_id,k,c.with_id,c.value_word_id,c.of_id,v],
    ]
    if c.hard_decoy_templates:
        canonical += [
            [c.the_id,c.value_word_id,c.of_id,c.key_word_id,k,c.not_id,v],
            [c.the_id,c.value_word_id,c.of_id,c.key_word_id,k,c.says_id,v],
        ]
    mixed = list(canonical)
    heldout = mixed + [
        [c.claim_id,c.key_word_id,k,c.as_id,c.value_word_id,c.says_id,v],
        [c.deny_id,c.key_word_id,k,c.as_id,c.value_word_id,c.not_id,v],
        [c.maybe_id,c.key_word_id,k,c.later_id,c.value_word_id,c.might_id,v],
        [c.rumor_id,c.key_word_id,k,c.could_id,c.value_word_id,c.might_id,v],
    ]
    if c.surface_family == 'canonical': return canonical
    if c.surface_family == 'mixed_train': return mixed
    if c.surface_family == 'heldout_eval': return heldout
    raise ValueError(f'unknown surface_family={c.surface_family!r}')


class Gen:
    def __init__(self,cfg:Config,seed=0,value_distractor_frac=.25):
        self.cfg=cfg; self.g=torch.Generator().manual_seed(seed); self.value_distractor_frac=value_distractor_frac
    def _distractors(self,n):
        c=self.cfg; fill=torch.randint(0,c.filler_vocab,(n,),generator=self.g)
        if self.value_distractor_frac<=0: return fill.tolist()
        vals=torch.randint(c.value_offset,c.value_offset+c.value_vocab,(n,),generator=self.g); mask=torch.rand(n,generator=self.g)<self.value_distractor_frac
        return torch.where(mask,vals,fill).tolist()
    def true_fact(self,k,v):
        c=self.cfg; variants=_surface_true_variants(c,k,v); j=int(torch.randint(0,len(variants),(1,),generator=self.g).item())
        toks = variants[j]
        types = [int(TokenType.distractor)] * len(toks)
        for i, tok in enumerate(toks):
            if c.key_offset <= tok < c.key_offset + c.num_keys:
                types[i] = int(TokenType.key)
            elif c.value_offset <= tok < c.value_offset + c.value_vocab:
                types[i] = int(TokenType.value)
        return toks, types
    def decoy(self,k,v):
        c=self.cfg; variants=_surface_decoy_variants(c,k,v); j=int(torch.randint(0,len(variants),(1,),generator=self.g).item())
        return variants[j], [int(TokenType.distractor)]*7
    def query(self,k):
        c=self.cfg; return [c.what_id,c.is_id,c.value_word_id,c.of_id,c.key_word_id,k,c.qmark_id], [int(TokenType.distractor)]*5+[int(TokenType.query),int(TokenType.distractor)]
    def sample_batch(self,batch,device):
        c=self.cfg; toks=torch.empty(batch,c.seq_len,dtype=torch.long); types=torch.empty_like(toks); targets=torch.empty(batch,c.total_queries,dtype=torch.long)
        for b in range(batch):
            keys=(torch.arange(c.num_keys)+c.key_offset).tolist(); vals=(torch.randperm(c.value_vocab,generator=self.g)[:c.num_keys]+c.value_offset).tolist(); pairs=list(zip(keys,vals)); latest={k:v for k,v in pairs}
            blocks=[]
            for k,v in pairs: blocks.append(self.true_fact(k,v))
            for j in torch.randint(0,c.num_keys,(c.decoy_count,),generator=self.g).tolist():
                dv=int(torch.randint(c.value_offset,c.value_offset+c.value_vocab,(1,),generator=self.g).item()); blocks.append(self.decoy(pairs[j][0],dv))
            perm=torch.randperm(len(blocks),generator=self.g).tolist(); seq=[]; typ=[]
            gaps=[c.num_distractors//(len(blocks)+1)]*(len(blocks)+1)
            for i in range(c.num_distractors-sum(gaps)): gaps[i%len(gaps)]+=1
            for gi,bi in enumerate(perm):
                ds=self._distractors(gaps[gi]); seq+=ds; typ += [int(TokenType.distractor)]*len(ds)
                a,t=blocks[bi]; seq+=a; typ+=t
            ds=self._distractors(gaps[-1]); seq+=ds; typ += [int(TokenType.distractor)]*len(ds)
            qi=0
            for idx in torch.randperm(c.num_keys,generator=self.g)[:c.num_queries].tolist():
                k=pairs[idx][0]; a,t=self.query(k); seq+=a; typ+=t; targets[b,qi]=latest[k]; qi+=1
            for idx in torch.randint(0,c.num_keys,(c.overwrite_count,),generator=self.g).tolist():
                k=pairs[idx][0]; nv=int(torch.randint(c.value_offset,c.value_offset+c.value_vocab,(1,),generator=self.g).item())
                a,t=self.true_fact(k,nv); seq+=a; typ+=t; latest[k]=nv
                if c.query_after_overwrites:
                    a,t=self.query(k); seq+=a; typ+=t; targets[b,qi]=latest[k]; qi+=1
            toks[b]=torch.tensor(seq); types[b]=torch.tensor(typ)
        return {'token_ids':toks.to(device),'token_type_ids':types.to(device),'target_ids':targets.to(device)}


def masks(tok,c:Config):
    prev=torch.roll(tok,1,1); prev2=torch.roll(tok,2,1); prev3=torch.roll(tok,3,1); prev4=torch.roll(tok,4,1); prev5=torch.roll(tok,5,1); prev6=torch.roll(tok,6,1)
    is_key_tok=(tok>=c.key_offset)&(tok<c.key_offset+c.num_keys)
    is_val_tok=(tok>=c.value_offset)&(tok<c.value_offset+c.value_vocab)
    canonical_key = is_key_tok&(prev==c.key_word_id)&(prev2==c.of_id)&(prev3==c.value_word_id)&(prev4==c.the_id)
    alt_key = is_key_tok&(prev==c.key_word_id)&(
        (prev2==c.remember_id)|(prev2==c.update_id)|(prev2==c.assign_id)|(prev2==c.means_id)|
        (prev2==c.claim_id)|(prev2==c.maybe_id)|(prev2==c.rumor_id)|(prev2==c.deny_id)|(prev2==c.mentioned_id)
    )
    is_key = canonical_key | alt_key
    canonical_value = is_val_tok&(prev==c.is_id)&(prev2>=c.key_offset)&(prev2<c.key_offset+c.num_keys)&(prev3==c.key_word_id)&(prev4==c.of_id)&(prev5==c.value_word_id)&(prev6==c.the_id)
    remember_value = is_val_tok&(prev==c.is_id)&(prev2==c.value_word_id)&(prev3==c.as_id)&(prev4>=c.key_offset)&(prev4<c.key_offset+c.num_keys)&(prev5==c.key_word_id)&(prev6==c.remember_id)
    update_value = is_val_tok&(prev==c.is_id)&(prev2==c.value_word_id)&(prev3==c.to_id)&(prev4>=c.key_offset)&(prev4<c.key_offset+c.num_keys)&(prev5==c.key_word_id)&(prev6==c.update_id)
    assign_value = is_val_tok&(prev==c.to_id)&(prev2==c.value_word_id)&(prev3==c.now_id)&(prev4>=c.key_offset)&(prev4<c.key_offset+c.num_keys)&(prev5==c.key_word_id)&(prev6==c.assign_id)
    means_value = is_val_tok&(prev==c.is_id)&(prev2==c.value_word_id)&(prev3==c.as_id)&(prev4>=c.key_offset)&(prev4<c.key_offset+c.num_keys)&(prev5==c.key_word_id)&(prev6==c.means_id)
    is_value = canonical_value | remember_value | update_value | assign_value | means_value
    is_query=is_key_tok&(prev==c.key_word_id)&(prev2==c.of_id)&(prev3==c.value_word_id)&(prev4==c.is_id)&(prev5==c.what_id)
    return is_key,is_value,is_query


def route_target(batch,c,dtype): return masks(batch['token_ids'],c)[1].to(dtype)
def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)
def ce(logits,tgt): return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),tgt.reshape(-1))

class Block(nn.Module):
    def __init__(self,cfg:Config,routed=True):
        super().__init__(); self.cfg=cfg; self.routed=routed; D=cfg.d_model
        self.norm=nn.LayerNorm(D); self.k=nn.Linear(D,cfg.d_key); self.q=nn.Linear(D,cfg.d_key); self.v=nn.Linear(D,cfg.d_value); self.alpha=nn.Linear(D,cfg.d_key); self.beta=nn.Linear(D,cfg.d_key); self.read_out=nn.Linear(cfg.d_value,D)
        rin = 2*D + (4 if getattr(cfg,'router_token_features',False) else 0)
        if routed: self.router=nn.Sequential(nn.Linear(rin,cfg.router_hidden),nn.Tanh(),nn.Linear(cfg.router_hidden,1))
        self.ffn_norm=nn.LayerNorm(D); self.ffn=nn.Sequential(nn.Linear(D,cfg.ffn_mult*D),nn.GELU(),nn.Linear(cfg.ffn_mult*D,D))
        nn.init.zeros_(self.alpha.weight); nn.init.constant_(self.alpha.bias,2.0); nn.init.zeros_(self.beta.weight); nn.init.constant_(self.beta.bias,2.0)
        if routed: nn.init.constant_(self.router[2].bias,-1.0)
    def forward(self,x,tok,thr=None,gate_override=None):
        B,L,_=x.shape; c=self.cfg; u=self.norm(x); is_key,is_value,is_query=masks(tok,c)
        K=torch.tanh(self.k(u)); Q=torch.tanh(self.q(u)); V=torch.tanh(self.v(u))
        A=torch.sigmoid(self.alpha(u)) if c.alpha_mode=='learned' else None
        BT=torch.sigmoid(self.beta(u)); S=torch.sqrt(BT.clamp_min(1e-6)); BM=BT.mean(-1)
        if self.routed:
            prevu=torch.zeros_like(u); prevu[:,1:]=u[:,:-1]
            rin=[prevu,u]
            if getattr(c,'router_token_features',False):
                is_ctrl=((tok>=c.the_id)&(tok<c.key_offset))
                tt=torch.stack([(~is_key&~is_value&~is_query&~is_ctrl).to(x.dtype), is_key.to(x.dtype), is_value.to(x.dtype), is_ctrl.to(x.dtype)],-1)
                rin=rin+[tt]
            R=torch.sigmoid(self.router(torch.cat(rin,-1)).squeeze(-1))
            if c.route_combine=='beta_only': G=BM
            elif c.route_combine=='router_beta': G=R*BM
            else: G=R
        else:
            G=(~is_query).to(x.dtype)
        self.g_pre = G
        if gate_override is not None and isinstance(gate_override, torch.Tensor):
            G = gate_override.to(x.dtype)
        elif thr is not None: G=(G>=thr).to(x.dtype)
        elif gate_override is not None:
            pi, pv = gate_override
            if 0 <= pi < L:
                G = G.clone(); G[:, pi] = pv
        mem=torch.zeros(B,c.d_key,c.d_value,device=x.device,dtype=x.dtype); pending=torch.zeros(B,c.d_key,device=x.device,dtype=x.dtype); ys=[]; gates=[]
        for t in range(L):
            k=K[:,t]; q=Q[:,t]; v=V[:,t]; alpha=A[:,t].unsqueeze(-1) if A is not None else torch.ones(B,c.d_key,1,device=x.device,dtype=x.dtype)
            g=G[:,t]; s=S[:,t]
            readq=torch.bmm(q.unsqueeze(1),mem).squeeze(1); ys.append(self.read_out(readq)); uk=torch.where(is_value[:,t,None],pending,k); khat=uk*s; read=torch.bmm(khat.unsqueeze(1),mem).squeeze(1); delta=v-read; mem=alpha*mem+g[:,None,None]*torch.bmm(khat.unsqueeze(2),delta.unsqueeze(1))/float(c.d_key); pending=torch.where(is_key[:,t,None],k,pending); gates.append(g)
        y=torch.stack(ys,1); x=x+y; x=x+self.ffn(self.ffn_norm(x)); return x,torch.stack(gates,1)

class LM(nn.Module):
    def __init__(self,cfg:Config,mode:str):
        super().__init__(); self.cfg=cfg; self.mode=mode; self.emb=nn.Embedding(cfg.vocab_size,cfg.d_model); self.block=Block(cfg,routed=(mode!='dense')) ; self.head=nn.Linear(cfg.d_model,cfg.vocab_size)
    def forward(self,tok,thr=None,gate_override=None):
        x,g=self.block(self.emb(tok),tok,thr,gate_override); qmask=masks(tok,self.cfg)[2]; return {'all_query_logits':self.head(x[qmask].view(tok.shape[0],self.cfg.total_queries,-1)),'write_gate':g}

def eval_model(model,c,batch,steps,device,seed,thr,frac):
    gen=Gen(c,seed,frac); acc=[]; exact=[]; wr=[]; key=[]; val=[]; dist=[]; seq_fail=0; query_fail=0; n_seq=0; n_query=0
    for _ in range(steps):
        b=gen.sample_batch(batch,device); out=model(b['token_ids'],thr); pred=out['all_query_logits'].argmax(-1); ok=pred==b['target_ids']; gm=token_type_gate_means(out['write_gate'],b['token_type_ids']); acc.append(float(ok.float().mean())); exact_ok=ok.all(1); exact.append(float(exact_ok.float().mean())); wr.append(float(out['write_gate'].mean())); key.append(gm['gate_on_key']); val.append(gm['gate_on_value']); dist.append(gm['gate_on_distractor']); seq_fail += int((~exact_ok).sum().item()); query_fail += int((~ok).sum().item()); n_seq += int(ok.shape[0]); n_query += int(ok.numel())
    m=lambda xs:float(sum(xs)/len(xs)); return {'seq_len':c.seq_len,'surface_family':c.surface_family,'query_accuracy':m(acc),'exact_match':m(exact),'write_rate':m(wr),'ideal_write_rate':float((c.num_keys+c.overwrite_count)/c.seq_len),'n_sequences':n_seq,'sequence_failures':seq_fail,'n_queries':n_query,'query_failures':query_fail,'gate_on_key':m(key),'gate_on_value':m(val),'gate_on_distractor':m(dist)}

def cfg_from(args,nd,surface_family=None):
    fam = args.train_surface_family if surface_family is None else surface_family
    return Config(args.num_keys,args.num_queries,nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.hard_decoy_templates,fam,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,args.alpha_mode,args.route_combine,getattr(args,'router_token_features',False))

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device); base=cfg_from(args,max(args.train_distractors+args.eval_distractors),args.train_surface_family); gens={nd:Gen(cfg_from(args,nd,args.train_surface_family),args.seed+nd,args.value_distractor_frac) for nd in args.train_distractors}; res={'exp009_ruler_mutable_kv':True,'device':str(device),'route_combine':args.route_combine,'train_surface_family':args.train_surface_family,'eval_surface_family':args.eval_surface_family,'note':'RULER-style mutable KV transfer benchmark; still synthetic tokenized templates but can now reserve lexicalized surface families for heldout evaluation.','hard_decoy_templates':args.hard_decoy_templates}
    for mode in args.models:
        model=LM(base,mode).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for _ in range(args.steps):
            nd=random.choice(args.train_distractors); c=cfg_from(args,nd,args.train_surface_family); b=gens[nd].sample_batch(args.batch_size,device); out=model(b['token_ids']); loss=ce(out['all_query_logits'],b['target_ids'])
            if mode!='dense': loss=loss+args.lambda_write*out['write_gate'].mean()+args.route_supervision*F.binary_cross_entropy(out['write_gate'],route_target(b,c,out['write_gate'].dtype))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        res[mode]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':[]}
        for nd in args.eval_distractors:
            res[mode]['evals'].append(eval_model(model,cfg_from(args,nd,args.eval_surface_family),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold if mode!='dense' else None,args.value_distractor_frac))
    return res

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['dense','calibrated_sparse']); p.add_argument('--steps',type=int,default=600); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--eval-steps',type=int,default=4); p.add_argument('--num-keys',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--decoy-count',type=int,default=8); p.add_argument('--overwrite-count',type=int,default=4); p.add_argument('--query-after-overwrites',action='store_true'); p.add_argument('--hard-decoy-templates',action='store_true',help='Use extra negated/hypothetical same-length decoy templates such as NOT/SAYS that should not write.'); p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239,495,1007]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[1007,2031]); p.add_argument('--filler-vocab',type=int,default=8192); p.add_argument('--value-vocab',type=int,default=64); p.add_argument('--value-distractor-frac',type=float,default=.25); p.add_argument('--train-surface-family',choices=['canonical','mixed_train','heldout_eval'],default='canonical'); p.add_argument('--eval-surface-family',choices=['canonical','mixed_train','heldout_eval'],default='canonical'); p.add_argument('--d-model',type=int,default=128); p.add_argument('--d-key',type=int,default=64); p.add_argument('--d-value',type=int,default=64); p.add_argument('--router-hidden',type=int,default=64); p.add_argument('--ffn-mult',type=int,default=4); p.add_argument('--alpha-mode',choices=['learned','identity'],default='learned'); p.add_argument('--route-combine',choices=['router_only','router_beta','beta_only'],default='router_only'); p.add_argument('--lambda-write',type=float,default=.08); p.add_argument('--route-supervision',type=float,default=.2); p.add_argument('--hard-threshold',type=float,default=.1); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
