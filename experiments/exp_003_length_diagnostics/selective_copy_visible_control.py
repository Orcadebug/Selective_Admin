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
    def seq_len(self): return 2*self.num_slots+self.num_distractors+self.num_queries
    @property
    def slot_offset(self): return self.distractor_vocab
    @property
    def payload_offset(self): return self.distractor_vocab+self.num_slots
    @property
    def vocab_size(self): return self.distractor_vocab+self.num_slots+self.payload_vocab

class Gen:
    def __init__(self,cfg:Config,seed=0): self.cfg=cfg; self.g=torch.Generator().manual_seed(seed)
    def sample_batch(self,batch_size,device):
        c=self.cfg; toks=torch.empty(batch_size,c.seq_len,dtype=torch.long); types=torch.empty_like(toks); targets=torch.empty(batch_size,c.num_queries,dtype=torch.long)
        for b in range(batch_size):
            slots=(torch.arange(c.num_slots)+c.slot_offset).tolist(); vals=(torch.randperm(c.payload_vocab,generator=self.g)[:c.num_slots]+c.payload_offset).tolist(); pairs=list(zip(slots,vals))
            blocks=[([s,v],[int(TokenType.key),int(TokenType.value)]) for s,v in pairs]
            ds=torch.randint(0,c.distractor_vocab,(c.num_distractors,),generator=self.g).tolist(); blocks += [([d],[int(TokenType.distractor)]) for d in ds]
            seq=[]; typ=[]
            for i in torch.randperm(len(blocks),generator=self.g).tolist(): ids,ts=blocks[i]; seq+=ids; typ+=ts
            for qi,j in enumerate(torch.randperm(c.num_slots,generator=self.g)[:c.num_queries].tolist()): seq.append(pairs[j][0]); typ.append(int(TokenType.query)); targets[b,qi]=pairs[j][1]
            toks[b]=torch.tensor(seq); types[b]=torch.tensor(typ)
        return {'token_ids':toks.to(device),'token_type_ids':types.to(device),'target_ids':targets.to(device)}

class VisibleControlMemory(nn.Module):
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
    def visible_masks(self,tok):
        c=self.cfg; B,L=tok.shape; pos=torch.arange(L,device=tok.device)[None,:]
        is_query=pos >= (L-c.num_queries)
        is_marker=(tok>=c.slot_offset)&(tok<c.slot_offset+c.num_slots)
        is_key=is_marker & ~is_query
        prev_marker=torch.zeros_like(is_marker); prev_marker[:,1:]=is_key[:,:-1]
        is_value=prev_marker & ~is_query
        return is_key,is_value,is_query
    def forward(self,tok,hard_write_threshold=None):
        B,L=tok.shape; h=self.norm(self.emb(tok)); is_key,is_value,is_query=self.visible_masks(tok)
        mem=torch.zeros(B,self.cfg.d_key,self.cfg.d_value,device=tok.device,dtype=h.dtype); pending=torch.zeros(B,self.cfg.d_key,device=tok.device,dtype=h.dtype)
        gates=[]; logits=[]
        for t in range(L):
            ht=h[:,t]; k=torch.tanh(self.key(ht)); v=torch.tanh(self.val(ht)); q=torch.tanh(self.query(ht))
            gate=torch.ones(B,device=tok.device,dtype=h.dtype) if not self.routed else torch.sigmoid(self.router(ht).squeeze(-1))
            gate=gate*(~is_query[:,t]).to(gate.dtype)
            if hard_write_threshold is not None: gate=(gate>=hard_write_threshold).to(gate.dtype)
            if is_query[:,t].any(): logits.append(self.out(torch.bmm(q.unsqueeze(1),mem).squeeze(1)))
            uk=torch.where(is_value[:,t,None],pending,k); read=torch.bmm(uk.unsqueeze(1),mem).squeeze(1); delta=v-read
            mem=mem+gate[:,None,None]*torch.bmm(uk.unsqueeze(2),delta.unsqueeze(1))/float(self.cfg.d_key)
            pending=torch.where(is_key[:,t,None],k,pending); gates.append(gate)
        return {'all_query_logits':torch.stack(logits,1),'write_gate':torch.stack(gates,1)}

def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)
def ce_all(logits,targets): return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1))
def route_target(b,c,dtype):
    tok=b['token_ids']; pos=torch.arange(tok.shape[1],device=tok.device)[None,:]; is_query=pos >= (tok.shape[1]-c.num_queries); is_marker=(tok>=c.slot_offset)&(tok<c.slot_offset+c.num_slots)
    prev=torch.zeros_like(is_marker); prev[:,1:]=is_marker[:,:-1] & ~is_query[:,:-1]
    return (prev & ~is_query).to(dtype)
@torch.no_grad()
def evaluate(model,c,batch,steps,device,seed,thr):
    gen=Gen(c,seed); acc=[]; exact=[]; wr=[]; fact=[]; key=[]; value=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch,device); out=model(b['token_ids'],thr); pred=out['all_query_logits'].argmax(-1); ok=pred==b['target_ids']
        acc.append(float(ok.float().mean())); exact.append(float(ok.all(1).float().mean())); wr.append(float(out['write_gate'].mean())); g=token_type_gate_means(out['write_gate'],b['token_type_ids']); fact.append(g['gate_on_fact']); key.append(g.get('gate_on_key', float('nan'))); value.append(g.get('gate_on_value', float('nan'))); dist.append(g['gate_on_distractor'])
    m=lambda xs:float(sum(xs)/len(xs)); return {'seq_len':c.seq_len,'num_distractors':c.num_distractors,'query_accuracy':m(acc),'exact_match':m(exact),'write_rate':m(wr),'gate_on_fact':m(fact),'gate_on_key':m(key),'gate_on_value':m(value),'gate_on_distractor':m(dist),'query_acc_per_write':m(acc)/max(m(wr),1e-6)}
def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device); max_nd=max(args.train_distractors+args.eval_distractors); basecfg=Config(args.num_slots,args.num_queries,max_nd,args.distractor_vocab,args.payload_vocab)
    results={'device':str(device),'visible_control':True,'route_supervision':args.route_supervision,'train_distractors':args.train_distractors,'eval_thresholds':args.eval_thresholds}
    gens={nd:Gen(Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.seed+nd) for nd in args.train_distractors}
    for name,routed in [('baseline',False),('routed',True)]:
        if name not in args.models: continue
        model=VisibleControlMemory(basecfg,routed).to(device); opt=torch.optim.Adam(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for _ in range(args.steps):
            nd=random.choice(args.train_distractors); cfg=Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab); b=gens[nd].sample_batch(args.batch_size,device); out=model(b['token_ids']); loss=ce_all(out['all_query_logits'],b['target_ids'])
            if routed:
                loss=loss+args.lambda_write*out['write_gate'].mean()
                if args.route_supervision>0: loss=loss+args.route_supervision*F.binary_cross_entropy(out['write_gate'],route_target(b,cfg,out['write_gate'].dtype))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()

        if routed and args.eval_thresholds is not None:
            by_threshold={}
            for th in args.eval_thresholds:
                by_threshold[str(th)]=[evaluate(model,Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.batch_size,args.eval_steps,device,args.seed+1000+nd,float(th)) for nd in args.eval_distractors]
            evals=by_threshold
        else:
            evals=[evaluate(model,Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold if routed else None) for nd in args.eval_distractors]
        results[name]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':evals}
    return results

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['baseline','routed']); p.add_argument('--steps',type=int,default=2400); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--eval-steps',type=int,default=16)
    p.add_argument('--num-slots',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239,495]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[47,111,239,495]); p.add_argument('--distractor-vocab',type=int,default=512); p.add_argument('--payload-vocab',type=int,default=64); p.add_argument('--lambda-write',type=float,default=.035); p.add_argument('--route-supervision',type=float,default=.05); p.add_argument('--hard-threshold',type=float,default=.1); p.add_argument('--eval-thresholds',nargs='+',type=float,default=None,help='Optional list of hard thresholds to evaluate after one training run.'); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
