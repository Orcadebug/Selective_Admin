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
    num_slots:int=8; num_queries:int=4; num_distractors:int=47; distractor_vocab:int=256; payload_vocab:int=64; d_model:int=64; d_key:int=32; d_value:int=32; router_hidden:int=32
    @property
    def store_id(self): return self.distractor_vocab
    @property
    def query_id(self): return self.distractor_vocab+1
    @property
    def slot_offset(self): return self.distractor_vocab+2
    @property
    def payload_offset(self): return self.distractor_vocab+2+self.num_slots
    @property
    def vocab_size(self): return self.distractor_vocab+2+self.num_slots+self.payload_vocab
    @property
    def seq_len(self): return 3*self.num_slots+self.num_distractors+2*self.num_queries

class Gen:
    def __init__(self,cfg:Config,seed=0): self.cfg=cfg; self.g=torch.Generator().manual_seed(seed)
    def sample_batch(self,batch_size,device):
        c=self.cfg; toks=torch.empty(batch_size,c.seq_len,dtype=torch.long); types=torch.empty_like(toks); targets=torch.empty(batch_size,c.num_queries,dtype=torch.long)
        for b in range(batch_size):
            slots=(torch.arange(c.num_slots)+c.slot_offset).tolist(); vals=(torch.randperm(c.payload_vocab,generator=self.g)[:c.num_slots]+c.payload_offset).tolist(); pairs=list(zip(slots,vals))
            blocks=[([c.store_id,s,v],[int(TokenType.distractor),int(TokenType.key),int(TokenType.value)]) for s,v in pairs]
            ds=torch.randint(0,c.distractor_vocab,(c.num_distractors,),generator=self.g).tolist(); blocks += [([d],[int(TokenType.distractor)]) for d in ds]
            seq=[]; typ=[]
            for i in torch.randperm(len(blocks),generator=self.g).tolist(): ids,ts=blocks[i]; seq+=ids; typ+=ts
            for qi,j in enumerate(torch.randperm(c.num_slots,generator=self.g)[:c.num_queries].tolist()):
                seq += [c.query_id,pairs[j][0]]; typ += [int(TokenType.distractor),int(TokenType.query)]; targets[b,qi]=pairs[j][1]
            toks[b]=torch.tensor(seq); types[b]=torch.tensor(typ)
        return {'token_ids':toks.to(device),'token_type_ids':types.to(device),'target_ids':targets.to(device)}

class ControlTokenMemory(nn.Module):
    def __init__(self,cfg:Config,routed=True):
        super().__init__(); self.cfg=cfg; self.routed=routed
        self.emb=nn.Embedding(cfg.vocab_size,cfg.d_model); self.norm=nn.LayerNorm(cfg.d_model)
        self.key=nn.Linear(cfg.d_model,cfg.d_key); self.val=nn.Linear(cfg.d_model,cfg.d_value); self.query=nn.Linear(cfg.d_model,cfg.d_key); self.out=nn.Linear(cfg.d_value,cfg.vocab_size)
        if routed: self.router=nn.Sequential(nn.Linear(cfg.d_model,cfg.router_hidden),nn.Tanh(),nn.Linear(cfg.router_hidden,1))
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.normal_(self.emb.weight,0,0.02)
        for layer in [self.key,self.val,self.query,self.out]: nn.init.xavier_uniform_(layer.weight); nn.init.zeros_(layer.bias)
        if self.routed:
            nn.init.xavier_uniform_(self.router[0].weight); nn.init.zeros_(self.router[0].bias); nn.init.xavier_uniform_(self.router[2].weight); nn.init.constant_(self.router[2].bias,-1.0)
    def masks(self,tok):
        B,L=tok.shape; c=self.cfg
        prev=torch.zeros_like(tok); prev[:,1:]=tok[:,:-1]
        prev2=torch.zeros_like(tok); prev2[:,2:]=tok[:,:-2]
        is_slot=(tok>=c.slot_offset)&(tok<c.slot_offset+c.num_slots)
        is_key=is_slot & (prev==c.store_id)
        is_value=(prev2==c.store_id) & (prev>=c.slot_offset) & (prev<c.slot_offset+c.num_slots) & (tok>=c.payload_offset) & (tok<c.payload_offset+c.payload_vocab)
        is_query=is_slot & (prev==c.query_id)
        return is_key,is_value,is_query
    def forward(self,tok,hard_write_threshold=None):
        B,L=tok.shape; c=self.cfg; h=self.norm(self.emb(tok)); is_key,is_value,is_query=self.masks(tok)
        mem=torch.zeros(B,c.d_key,c.d_value,device=tok.device,dtype=h.dtype); pending=torch.zeros(B,c.d_key,device=tok.device,dtype=h.dtype); logits=[]; gates=[]
        for t in range(L):
            ht=h[:,t]; k=torch.tanh(self.key(ht)); v=torch.tanh(self.val(ht)); q=torch.tanh(self.query(ht))
            gate=torch.ones(B,device=tok.device,dtype=h.dtype) if not self.routed else torch.sigmoid(self.router(ht).squeeze(-1))
            gate=gate*(~is_query[:,t]).to(gate.dtype)
            if hard_write_threshold is not None: gate=(gate>=hard_write_threshold).to(gate.dtype)
            if is_query[:,t].any(): logits.append(self.out(torch.bmm(q.unsqueeze(1),mem).squeeze(1)))
            uk=torch.where(is_value[:,t,None],pending,k); read=torch.bmm(uk.unsqueeze(1),mem).squeeze(1); delta=v-read
            mem=mem+gate[:,None,None]*torch.bmm(uk.unsqueeze(2),delta.unsqueeze(1))/float(c.d_key)
            pending=torch.where(is_key[:,t,None],k,pending); gates.append(gate)
        return {'all_query_logits':torch.stack(logits,1),'write_gate':torch.stack(gates,1)}

def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)
def ce_all(logits,targets): return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1))
def target_from_visible(b,c,dtype):
    tok=b['token_ids']; prev=torch.zeros_like(tok); prev[:,1:]=tok[:,:-1]; prev2=torch.zeros_like(tok); prev2[:,2:]=tok[:,:-2]
    return ((prev2==c.store_id)&(prev>=c.slot_offset)&(prev<c.slot_offset+c.num_slots)&(tok>=c.payload_offset)&(tok<c.payload_offset+c.payload_vocab)).to(dtype)
@torch.no_grad()
def evaluate(model,c,batch,steps,device,seed,thr):
    gen=Gen(c,seed); acc=[]; exact=[]; wr=[]; key=[]; val=[]; fact=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch,device); out=model(b['token_ids'],thr); pred=out['all_query_logits'].argmax(-1); ok=pred==b['target_ids']; g=token_type_gate_means(out['write_gate'],b['token_type_ids'])
        acc.append(float(ok.float().mean())); exact.append(float(ok.all(1).float().mean())); wr.append(float(out['write_gate'].mean())); key.append(g['gate_on_key']); val.append(g['gate_on_value']); fact.append(g['gate_on_fact']); dist.append(g['gate_on_distractor'])
    m=lambda xs:float(sum(xs)/len(xs)); return {'seq_len':c.seq_len,'num_distractors':c.num_distractors,'query_accuracy':m(acc),'exact_match':m(exact),'write_rate':m(wr),'gate_on_key':m(key),'gate_on_value':m(val),'gate_on_fact':m(fact),'gate_on_distractor':m(dist),'query_acc_per_write':m(acc)/max(m(wr),1e-6)}
def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device); max_nd=max(args.train_distractors+args.eval_distractors); base=Config(args.num_slots,args.num_queries,max_nd,args.distractor_vocab,args.payload_vocab)
    results={'device':str(device),'control_tokens':True,'train_distractors':args.train_distractors,'route_supervision':args.route_supervision}
    gens={nd:Gen(Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.seed+nd) for nd in args.train_distractors}
    for name,routed in [('baseline',False),('routed',True)]:
        if name not in args.models: continue
        model=ControlTokenMemory(base,routed).to(device); opt=torch.optim.Adam(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for _ in range(args.steps):
            nd=random.choice(args.train_distractors); c=Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab); b=gens[nd].sample_batch(args.batch_size,device); out=model(b['token_ids']); loss=ce_all(out['all_query_logits'],b['target_ids'])
            if routed:
                loss=loss+args.lambda_write*out['write_gate'].mean()
                if args.route_supervision>0: loss=loss+args.route_supervision*F.binary_cross_entropy(out['write_gate'],target_from_visible(b,c,out['write_gate'].dtype))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()
        evals=[evaluate(model,Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold if routed else None) for nd in args.eval_distractors]
        results[name]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':evals}
    return results

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['baseline','routed']); p.add_argument('--steps',type=int,default=1600); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--eval-steps',type=int,default=8)
    p.add_argument('--num-slots',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239,495,1007]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[1007,2031]); p.add_argument('--distractor-vocab',type=int,default=2048); p.add_argument('--payload-vocab',type=int,default=64); p.add_argument('--lambda-write',type=float,default=.035); p.add_argument('--route-supervision',type=float,default=.05); p.add_argument('--hard-threshold',type=float,default=.1); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
