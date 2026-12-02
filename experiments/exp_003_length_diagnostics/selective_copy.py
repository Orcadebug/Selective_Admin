from __future__ import annotations

import argparse, json, random, time
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from experiments.exp_001_sparse_write_router.data import TokenType, token_type_gate_means
from experiments.exp_001_sparse_write_router.models import AlwaysUpdateDeltaMemory, ModelConfig, RoutedWriteDeltaMemory


@dataclass(frozen=True)
class SelectiveCopyConfig:
    num_slots:int=8; num_queries:int=4; num_distractors:int=47; distractor_vocab:int=256; payload_vocab:int=64
    @property
    def seq_len(self): return 2*self.num_slots+self.num_distractors+self.num_queries
    @property
    def slot_offset(self): return self.distractor_vocab
    @property
    def payload_offset(self): return self.distractor_vocab+self.num_slots
    @property
    def vocab_size(self): return self.distractor_vocab+self.num_slots+self.payload_vocab


class SelectiveCopyGenerator:
    """RULER/selective-copy style: visible slot markers announce payloads to remember.

    Sequence contains random distractors plus (slot_marker, payload) events in random
    order. Final query tokens are slot markers; targets are the corresponding payloads.
    The natural sparse write event is the payload immediately following a visible marker.
    """
    def __init__(self,cfg:SelectiveCopyConfig,seed:int=0): self.cfg=cfg; self.g=torch.Generator().manual_seed(seed)
    def sample_batch(self,batch_size:int,device):
        c=self.cfg; toks=torch.empty(batch_size,c.seq_len,dtype=torch.long); types=torch.empty_like(toks); targets=torch.empty(batch_size,c.num_queries,dtype=torch.long)
        for b in range(batch_size):
            slots=(torch.arange(c.num_slots)+c.slot_offset).tolist()
            vals=(torch.randperm(c.payload_vocab,generator=self.g)[:c.num_slots]+c.payload_offset).tolist()
            pairs=list(zip(slots,vals))
            blocks=[([s,v],[int(TokenType.key),int(TokenType.value)]) for s,v in pairs]
            ds=torch.randint(0,c.distractor_vocab,(c.num_distractors,),generator=self.g).tolist(); blocks += [([d],[int(TokenType.distractor)]) for d in ds]
            perm=torch.randperm(len(blocks),generator=self.g).tolist(); seq=[]; typ=[]
            for i in perm: ids,ts=blocks[i]; seq+=ids; typ+=ts
            qidx=torch.randperm(c.num_slots,generator=self.g)[:c.num_queries].tolist()
            for qi,j in enumerate(qidx):
                seq.append(pairs[j][0]); typ.append(int(TokenType.query)); targets[b,qi]=pairs[j][1]
            toks[b]=torch.tensor(seq); types[b]=torch.tensor(typ)
        return {'token_ids':toks.to(device),'token_type_ids':types.to(device),'target_ids':targets.to(device)}


def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)
def build(name,vocab,use_type_embeddings=True):
    cfg=ModelConfig(vocab_size=vocab,use_type_embeddings=use_type_embeddings)
    if name=='baseline': return AlwaysUpdateDeltaMemory(cfg)
    if name=='routed': return RoutedWriteDeltaMemory(cfg)
    raise ValueError(name)
def fwd(model,name,b,thr):
    if name=='routed': return model(b['token_ids'],b['token_type_ids'],hard_write_threshold=thr)
    return model(b['token_ids'],b['token_type_ids'])
def ce_all(logits,targets): return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1))

def marker_payload_target(batch, cfg: SelectiveCopyConfig, dtype):
    # Route target derived from visible token ids, not token_type_ids: write the
    # token immediately following a slot marker in the body. Final query marker
    # tokens are excluded by position/type query mask. This is the natural
    # observable event boundary in selective-copy data.
    toks=batch['token_ids']; types=batch['token_type_ids']
    prev_is_marker=torch.zeros_like(toks, dtype=torch.bool)
    marker_lo=cfg.slot_offset; marker_hi=cfg.slot_offset+cfg.num_slots
    prev_is_marker[:,1:]=(toks[:,:-1] >= marker_lo) & (toks[:,:-1] < marker_hi)
    not_query=types != int(TokenType.query)
    return (prev_is_marker & not_query).to(dtype)

@torch.no_grad()
def evaluate(model,name,c,batch_size,steps,device,seed,thr):
    gen=SelectiveCopyGenerator(c,seed); acc=[]; exact=[]; wr=[]; fact=[]; key=[]; value=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch_size,device); out=fwd(model,name,b,thr if name=='routed' else None); pred=out['all_query_logits'].argmax(-1); ok=pred==b['target_ids']
        acc.append(float(ok.float().mean().item())); exact.append(float(ok.all(dim=1).float().mean().item())); wr.append(float(out['write_gate'].mean().item())); g=token_type_gate_means(out['write_gate'],b['token_type_ids']); fact.append(g['gate_on_fact']); key.append(g.get('gate_on_key', float('nan'))); value.append(g.get('gate_on_value', float('nan'))); dist.append(g['gate_on_distractor'])
    mean=lambda xs:float(sum(xs)/len(xs))
    return {'seq_len':c.seq_len,'num_distractors':c.num_distractors,'query_accuracy':mean(acc),'exact_match':mean(exact),'write_rate':mean(wr),'gate_on_fact':mean(fact),'gate_on_key':mean(key),'gate_on_value':mean(value),'gate_on_distractor':mean(dist),'query_acc_per_write':mean(acc)/max(mean(wr),1e-6)}

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device); results={'device':str(device),'train_distractors':args.train_distractors,'num_queries':args.num_queries,'num_slots':args.num_slots,'route_target':args.route_target,'use_type_embeddings':args.use_type_embeddings}
    max_vocab=SelectiveCopyConfig(args.num_slots,args.num_queries,max(args.train_distractors+args.eval_distractors),args.distractor_vocab,args.payload_vocab).vocab_size
    gens={nd:SelectiveCopyGenerator(SelectiveCopyConfig(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.seed+nd) for nd in args.train_distractors}
    for name in args.models:
        model=build(name,max_vocab,args.use_type_embeddings).to(device); opt=torch.optim.Adam(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for step in range(args.steps):
            nd=random.choice(args.train_distractors); b=gens[nd].sample_batch(args.batch_size,device); out=fwd(model,name,b,None); loss=ce_all(out['all_query_logits'],b['target_ids'])
            if name=='routed':
                if args.lambda_write_final is None:
                    cur_lambda=args.lambda_write
                elif step < args.lambda_warmup_steps:
                    cur_lambda=args.lambda_write
                else:
                    denom=max(1,args.steps-args.lambda_warmup_steps-1)
                    frac=(step-args.lambda_warmup_steps)/denom
                    cur_lambda=args.lambda_write + frac*(args.lambda_write_final-args.lambda_write)
                loss=loss+cur_lambda*out['write_gate'].mean()
                if args.route_supervision>0:

                    if args.route_target == 'token_type_value':
                        target=(b['token_type_ids']==int(TokenType.value)).to(out['write_gate'].dtype)
                    elif args.route_target == 'marker_payload':
                        target=marker_payload_target(b, SelectiveCopyConfig(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab), out['write_gate'].dtype)
                    else:
                        raise ValueError(args.route_target)
                    loss=loss+args.route_supervision*F.binary_cross_entropy(out['write_gate'],target)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()
        evals=[evaluate(model,name,SelectiveCopyConfig(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold) for nd in args.eval_distractors]
        results[name]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':evals,'lambda_write_start':args.lambda_write,'lambda_write_final':args.lambda_write_final,'lambda_warmup_steps':args.lambda_warmup_steps}
    return results


def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['baseline','routed']); p.add_argument('--steps',type=int,default=2400); p.add_argument('--batch-size',type=int,default=48); p.add_argument('--eval-steps',type=int,default=24)
    p.add_argument('--num-slots',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[47,111,239]); p.add_argument('--distractor-vocab',type=int,default=256); p.add_argument('--payload-vocab',type=int,default=64)
    p.add_argument('--lambda-write',type=float,default=0.035); p.add_argument('--lambda-write-final',type=float,default=None,help='If set, linearly anneal write penalty from --lambda-write to this value after warmup.'); p.add_argument('--lambda-warmup-steps',type=int,default=0,help='Steps to hold initial write penalty before annealing.'); p.add_argument('--use-type-embeddings',action=argparse.BooleanOptionalAction,default=True,help='Whether learned model inputs include token-type embeddings. Operational query/update masks still use types for this synthetic benchmark.'); p.add_argument('--route-supervision',type=float,default=0.05); p.add_argument('--route-target',choices=['token_type_value','marker_payload'],default='token_type_value',help='Route calibration target: hidden token type value, or payload-after-visible-marker derived from token ids.'); p.add_argument('--hard-threshold',type=float,default=0.1); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
