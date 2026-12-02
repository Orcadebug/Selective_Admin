from __future__ import annotations

import argparse, json, random, time
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from experiments.exp_001_sparse_write_router.data import TokenType, token_type_gate_means
from experiments.exp_001_sparse_write_router.models import AlwaysUpdateDeltaMemory, ModelConfig, RoutedWriteDeltaMemory

@dataclass(frozen=True)
class MultiQueryConfig:
    num_facts:int=8; num_queries:int=4; num_distractors:int=47; distractor_vocab:int=256; num_key_tokens:int=64; num_value_tokens:int=64
    @property
    def seq_len(self): return 2*self.num_facts+self.num_distractors+self.num_queries
    @property
    def key_offset(self): return self.distractor_vocab
    @property
    def value_offset(self): return self.distractor_vocab+self.num_key_tokens
    @property
    def vocab_size(self): return self.distractor_vocab+self.num_key_tokens+self.num_value_tokens

class MultiQueryGenerator:
    def __init__(self,cfg:MultiQueryConfig,seed:int=0): self.cfg=cfg; self.g=torch.Generator().manual_seed(seed)
    def sample_batch(self,batch_size:int,device):
        c=self.cfg; toks=torch.empty(batch_size,c.seq_len,dtype=torch.long); types=torch.empty_like(toks); targets=torch.empty(batch_size,c.num_queries,dtype=torch.long)
        for b in range(batch_size):
            keys=(torch.randperm(c.num_key_tokens,generator=self.g)[:c.num_facts]+c.key_offset).tolist(); vals=(torch.randperm(c.num_value_tokens,generator=self.g)[:c.num_facts]+c.value_offset).tolist(); pairs=list(zip(keys,vals))
            blocks=[([k,v],[int(TokenType.key),int(TokenType.value)]) for k,v in pairs]
            ds=torch.randint(0,c.distractor_vocab,(c.num_distractors,),generator=self.g).tolist(); blocks += [([d],[int(TokenType.distractor)]) for d in ds]
            perm=torch.randperm(len(blocks),generator=self.g).tolist(); seq=[]; typ=[]
            for i in perm: ids,ts=blocks[i]; seq+=ids; typ+=ts
            qidx=torch.randperm(c.num_facts,generator=self.g)[:c.num_queries].tolist()
            for qi,j in enumerate(qidx):
                seq.append(pairs[j][0]); typ.append(int(TokenType.query)); targets[b,qi]=pairs[j][1]
            toks[b]=torch.tensor(seq); types[b]=torch.tensor(typ)
        return {'token_ids':toks.to(device),'token_type_ids':types.to(device),'target_ids':targets.to(device)}

def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)
def build(name,vocab):
    if name=='baseline': return AlwaysUpdateDeltaMemory(ModelConfig(vocab_size=vocab))
    if name=='routed': return RoutedWriteDeltaMemory(ModelConfig(vocab_size=vocab))
    raise ValueError(name)
def fwd(model,name,b,thr):
    if name=='routed': return model(b['token_ids'],b['token_type_ids'],hard_write_threshold=thr)
    return model(b['token_ids'],b['token_type_ids'])
def ce_all(logits,targets): return F.cross_entropy(logits.reshape(-1,logits.shape[-1]), targets.reshape(-1))
@torch.no_grad()
def evaluate(model,name,c,batch_size,steps,device,seed,thr):
    gen=MultiQueryGenerator(c,seed); acc=[]; exact=[]; wr=[]; fact=[]; key=[]; value=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch_size,device); out=fwd(model,name,b,thr if name=='routed' else None); logits=out['all_query_logits']; pred=logits.argmax(-1); ok=(pred==b['target_ids'])
        acc.append(float(ok.float().mean().item())); exact.append(float(ok.all(dim=1).float().mean().item())); wr.append(float(out['write_gate'].mean().item())); g=token_type_gate_means(out['write_gate'],b['token_type_ids']); fact.append(g['gate_on_fact']); key.append(g.get('gate_on_key', float('nan'))); value.append(g.get('gate_on_value', float('nan'))); dist.append(g['gate_on_distractor'])
    mean=lambda xs:float(sum(xs)/len(xs))
    return {'seq_len':c.seq_len,'num_distractors':c.num_distractors,'query_accuracy':mean(acc),'exact_match':mean(exact),'write_rate':mean(wr),'gate_on_fact':mean(fact),'gate_on_key':mean(key),'gate_on_value':mean(value),'gate_on_distractor':mean(dist),'query_acc_per_write':mean(acc)/max(mean(wr),1e-6)}
def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device); results={'device':str(device),'train_distractors':args.train_distractors,'num_queries':args.num_queries}
    max_vocab=MultiQueryConfig(num_facts=args.num_facts,num_queries=args.num_queries,num_distractors=max(args.train_distractors+args.eval_distractors),distractor_vocab=args.distractor_vocab,num_key_tokens=args.num_key_tokens,num_value_tokens=args.num_value_tokens).vocab_size
    gens={nd:MultiQueryGenerator(MultiQueryConfig(args.num_facts,args.num_queries,nd,args.distractor_vocab,args.num_key_tokens,args.num_value_tokens),args.seed+nd) for nd in args.train_distractors}
    for name in args.models:
        model=build(name,max_vocab).to(device); opt=torch.optim.Adam(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for _ in range(args.steps):
            nd=random.choice(args.train_distractors); b=gens[nd].sample_batch(args.batch_size,device); out=fwd(model,name,b,None); loss=ce_all(out['all_query_logits'],b['target_ids'])
            if name=='routed':
                loss=loss+args.lambda_write*out['write_gate'].mean()
                if args.route_supervision>0:
                    target=(b['token_type_ids']==int(TokenType.value)).to(out['write_gate'].dtype); loss=loss+args.route_supervision*F.binary_cross_entropy(out['write_gate'],target)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()
        evals=[evaluate(model,name,MultiQueryConfig(args.num_facts,args.num_queries,nd,args.distractor_vocab,args.num_key_tokens,args.num_value_tokens),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold) for nd in args.eval_distractors]
        results[name]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':evals}
    return results

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['baseline','routed']); p.add_argument('--steps',type=int,default=2400); p.add_argument('--batch-size',type=int,default=48); p.add_argument('--eval-steps',type=int,default=24)
    p.add_argument('--num-facts',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[47,111,239]); p.add_argument('--distractor-vocab',type=int,default=256); p.add_argument('--num-key-tokens',type=int,default=64); p.add_argument('--num-value-tokens',type=int,default=64)
    p.add_argument('--lambda-write',type=float,default=0.035); p.add_argument('--route-supervision',type=float,default=0.05); p.add_argument('--hard-threshold',type=float,default=0.1); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
