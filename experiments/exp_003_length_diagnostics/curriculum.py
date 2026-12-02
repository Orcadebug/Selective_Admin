from __future__ import annotations

import argparse, json, random, time
from typing import Iterable

import torch
import torch.nn.functional as F

from experiments.exp_001_sparse_write_router.data import SyntheticRecallConfig, SyntheticAssociativeRecallGenerator, TokenType, token_type_gate_means
from experiments.exp_001_sparse_write_router.models import ModelConfig, RoutedWriteDeltaMemory, AlwaysUpdateDeltaMemory


def dev(name): return torch.device('cpu' if name=='cuda' and not torch.cuda.is_available() else name)

def cfg(num_facts, num_distractors, distractor_vocab, key_tokens, value_tokens):
    return SyntheticRecallConfig(seq_len=2*num_facts+num_distractors+1, num_facts=num_facts, num_distractors=num_distractors, num_distractor_tokens=distractor_vocab, num_key_tokens=key_tokens, num_value_tokens=value_tokens)

def build(name, vocab):
    if name=='baseline': return AlwaysUpdateDeltaMemory(ModelConfig(vocab_size=vocab))
    if name=='routed': return RoutedWriteDeltaMemory(ModelConfig(vocab_size=vocab))
    raise ValueError(name)

def fwd(model,name,b,thr,topk=None):
    if name=='routed': return model(b['token_ids'], b['token_type_ids'], hard_write_threshold=thr, hard_write_topk=topk)
    return model(b['token_ids'], b['token_type_ids'])

@torch.no_grad()
def evaluate(model,name,c,batch_size,steps,device,seed,thr,topk=None):
    gen=SyntheticAssociativeRecallGenerator(c, seed=seed)
    acc=[]; wr=[]; fact=[]; key=[]; value=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch_size, device=device)
        out=fwd(model,name,b,thr if name=='routed' else None,topk if name=='routed' else None)
        acc.append(float((out['logits'].argmax(-1)==b['target_ids']).float().mean().item()))
        wr.append(float(out['write_gate'].mean().item()))
        g=token_type_gate_means(out['write_gate'], b['token_type_ids'])
        fact.append(g['gate_on_fact']); key.append(g.get('gate_on_key', float('nan'))); value.append(g.get('gate_on_value', float('nan'))); dist.append(g['gate_on_distractor'])
    mean=lambda xs: float(sum(xs)/len(xs))
    return {'seq_len': c.seq_len, 'num_distractors': c.num_distractors, 'accuracy': mean(acc), 'write_rate': mean(wr), 'gate_on_fact': mean(fact), 'gate_on_key': mean(key), 'gate_on_value': mean(value), 'gate_on_distractor': mean(dist), 'accuracy_per_write': mean(acc)/max(mean(wr),1e-6)}

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device)
    max_cfg=cfg(args.num_facts, max(args.train_distractors+args.eval_distractors), args.distractor_vocab, args.num_key_tokens, args.num_value_tokens)
    results={'device': str(device), 'train_distractors': args.train_distractors, 'eval_distractors': args.eval_distractors}
    gens={nd: SyntheticAssociativeRecallGenerator(cfg(args.num_facts,nd,args.distractor_vocab,args.num_key_tokens,args.num_value_tokens), seed=args.seed+nd) for nd in args.train_distractors}
    for name in args.models:
        model=build(name, max_cfg.vocab_size).to(device)
        opt=torch.optim.Adam(model.parameters(), lr=args.lr)
        losses=[]; t0=time.perf_counter()
        for step in range(args.steps):
            nd=random.choice(args.train_distractors)
            b=gens[nd].sample_batch(args.batch_size, device=device)
            out=fwd(model,name,b,None,args.train_topk if name=='routed' else None)
            loss=F.cross_entropy(out['logits'], b['target_ids'])
            if name=='routed':
                loss=loss+args.lambda_write*out['write_gate'].mean()
                if args.route_supervision > 0:
                    # Synthetic calibration objective: the minimal sufficient write
                    # event is the VALUE token, because the model writes VALUE under
                    # the pending preceding KEY. This reduces threshold sensitivity.
                    target=(b['token_type_ids']==int(TokenType.value)).to(out['write_gate'].dtype)
                    loss=loss+args.route_supervision*F.binary_cross_entropy(out['write_gate'], target)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()
        evals=[]
        for nd in args.eval_distractors:
            evals.append(evaluate(model,name,cfg(args.num_facts,nd,args.distractor_vocab,args.num_key_tokens,args.num_value_tokens),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold,args.eval_topk))
        results[name]={'train_loss': sum(losses)/len(losses), 'train_ms_per_step': (time.perf_counter()-t0)*1000/args.steps, 'evals': evals}
    return results

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--models', nargs='+', default=['baseline','routed'])
    p.add_argument('--steps', type=int, default=1200); p.add_argument('--batch-size', type=int, default=64); p.add_argument('--eval-steps', type=int, default=24)
    p.add_argument('--num-facts', type=int, default=8); p.add_argument('--train-distractors', nargs='+', type=int, default=[47,111]); p.add_argument('--eval-distractors', nargs='+', type=int, default=[47,111,239])
    p.add_argument('--distractor-vocab', type=int, default=256); p.add_argument('--num-key-tokens', type=int, default=64); p.add_argument('--num-value-tokens', type=int, default=64)
    p.add_argument('--lambda-write', type=float, default=0.02); p.add_argument('--train-topk', type=int, default=None, help='If set, train routed model with straight-through top-k write mask.'); p.add_argument('--route-supervision', type=float, default=0.0, help='Optional BCE calibration toward VALUE-token writes on synthetic task.'); p.add_argument('--hard-threshold', type=float, default=0.1); p.add_argument('--eval-topk', type=int, default=None, help='If set, ignore threshold and write only top-k gate positions per sequence during routed eval.'); p.add_argument('--lr', type=float, default=3e-3); p.add_argument('--seed', type=int, default=0)
    return p

def main(argv: Iterable[str] | None=None): print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))
if __name__=='__main__': main()
