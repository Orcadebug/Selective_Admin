from __future__ import annotations

import argparse, json, time
from typing import Iterable, Dict, List

import torch
import torch.nn.functional as F

from experiments.exp_001_sparse_write_router.data import SyntheticRecallConfig, SyntheticAssociativeRecallGenerator, TokenType, token_type_gate_means
from experiments.exp_001_sparse_write_router.models import ModelConfig, RoutedWriteDeltaMemory, AlwaysUpdateDeltaMemory


def dev(name: str):
    return torch.device('cpu' if name == 'cuda' and not torch.cuda.is_available() else name)


def cfg(num_facts, num_distractors, distractor_vocab, key_tokens, value_tokens):
    return SyntheticRecallConfig(seq_len=2*num_facts+num_distractors+1, num_facts=num_facts, num_distractors=num_distractors, num_distractor_tokens=distractor_vocab, num_key_tokens=key_tokens, num_value_tokens=value_tokens)


def build(name, vocab):
    if name == 'routed': return RoutedWriteDeltaMemory(ModelConfig(vocab_size=vocab))
    if name == 'baseline': return AlwaysUpdateDeltaMemory(ModelConfig(vocab_size=vocab))
    raise ValueError(name)


def forward(model, name, batch, threshold):
    if name == 'routed':
        return model(batch['token_ids'], batch['token_type_ids'], hard_write_threshold=threshold)
    return model(batch['token_ids'], batch['token_type_ids'])


def train(model, name, gen, steps, batch_size, device, lambda_write):
    opt=torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train(); losses=[]
    for _ in range(steps):
        b=gen.sample_batch(batch_size, device=device)
        out=forward(model,name,b,None)
        loss=F.cross_entropy(out['logits'], b['target_ids']) + (lambda_write*out['write_gate'].mean() if name=='routed' else 0.0)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
    return sum(losses)/len(losses)


@torch.no_grad()
def eval_random(model, name, c, batch_size, steps, device, seed, threshold):
    gen=SyntheticAssociativeRecallGenerator(c, seed=seed)
    acc=[]; wr=[]; fact=[]; dist=[]; query=[]
    for _ in range(steps):
        b=gen.sample_batch(batch_size, device=device)
        out=forward(model,name,b,threshold)
        acc.append(float((out['logits'].argmax(-1)==b['target_ids']).float().mean().item()))
        wr.append(float(out['write_gate'].mean().item()))
        g=token_type_gate_means(out['write_gate'], b['token_type_ids'])
        fact.append(g['gate_on_fact']); dist.append(g['gate_on_distractor']); query.append(g['gate_on_query'])
    mean=lambda x: float(sum(x)/len(x))
    return {'accuracy': mean(acc), 'write_rate': mean(wr), 'gate_on_fact': mean(fact), 'gate_on_distractor': mean(dist), 'gate_on_query': mean(query)}


def append_distractors(batch, extra, distractor_vocab, device):
    # Insert extra distractors immediately before final query, preserving all facts and query.
    bsz=batch['token_ids'].shape[0]
    gen=torch.Generator(device='cpu'); gen.manual_seed(12345 + extra)
    extra_ids=torch.randint(0, distractor_vocab, (bsz, extra), generator=gen, dtype=torch.long).to(device)
    extra_types=torch.full((bsz, extra), int(TokenType.distractor), dtype=torch.long, device=device)
    return {
        'token_ids': torch.cat([batch['token_ids'][:,:-1], extra_ids, batch['token_ids'][:,-1:]], dim=1),
        'token_type_ids': torch.cat([batch['token_type_ids'][:,:-1], extra_types, batch['token_type_ids'][:,-1:]], dim=1),
        'target_ids': batch['target_ids'],
    }


@torch.no_grad()
def eval_append(model, name, base_cfg, extras, batch_size, steps, device, seed, threshold):
    gen=SyntheticAssociativeRecallGenerator(base_cfg, seed=seed)
    out_by_extra=[]
    for extra in extras:
        acc=[]; wr=[]; fact=[]; dist=[]
        for _ in range(steps):
            b=gen.sample_batch(batch_size, device=device)
            bb=append_distractors(b, extra, base_cfg.distractor_vocab_size, device)
            out=forward(model,name,bb,threshold)
            acc.append(float((out['logits'].argmax(-1)==bb['target_ids']).float().mean().item()))
            wr.append(float(out['write_gate'].mean().item()))
            g=token_type_gate_means(out['write_gate'], bb['token_type_ids'])
            fact.append(g['gate_on_fact']); dist.append(g['gate_on_distractor'])
        mean=lambda x: float(sum(x)/len(x))
        out_by_extra.append({'extra_distractors_before_query': extra, 'seq_len': base_cfg.seq_len+extra, 'accuracy': mean(acc), 'write_rate': mean(wr), 'gate_on_fact': mean(fact), 'gate_on_distractor': mean(dist)})
    return out_by_extra


def run(args):
    torch.manual_seed(args.seed); device=dev(args.device)
    train_cfg=cfg(args.num_facts,args.train_distractors,args.distractor_vocab,args.num_key_tokens,args.num_value_tokens)
    res={'device': str(device), 'train_seq_len': train_cfg.seq_len, 'threshold': args.hard_threshold}
    for name in args.models:
        model=build(name, train_cfg.vocab_size).to(device)
        t0=time.perf_counter(); train_loss=train(model,name,SyntheticAssociativeRecallGenerator(train_cfg,args.seed),args.steps,args.batch_size,device,args.lambda_write)
        if device.type=='cuda': torch.cuda.synchronize()
        model_res={'train_loss': train_loss, 'train_ms_per_step': (time.perf_counter()-t0)*1000/args.steps}
        model_res['random_length_eval']=[]
        for nd in args.eval_distractors:
            ecfg=cfg(args.num_facts, nd, args.distractor_vocab, args.num_key_tokens, args.num_value_tokens)
            r=eval_random(model,name,ecfg,args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold if name=='routed' else None)
            r.update({'num_distractors': nd, 'seq_len': ecfg.seq_len})
            model_res['random_length_eval'].append(r)
        model_res['append_only_eval']=eval_append(model,name,train_cfg,args.append_extras,args.batch_size,args.eval_steps,device,args.seed+2000,args.hard_threshold if name=='routed' else None)
        res[name]=model_res
    return res


def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--models', nargs='+', default=['baseline','routed'])
    p.add_argument('--steps', type=int, default=800); p.add_argument('--batch-size', type=int, default=64); p.add_argument('--eval-steps', type=int, default=24)
    p.add_argument('--num-facts', type=int, default=8); p.add_argument('--train-distractors', type=int, default=47); p.add_argument('--eval-distractors', nargs='+', type=int, default=[47,111,239]); p.add_argument('--append-extras', nargs='+', type=int, default=[0,64,192])
    p.add_argument('--distractor-vocab', type=int, default=256); p.add_argument('--num-key-tokens', type=int, default=64); p.add_argument('--num-value-tokens', type=int, default=64)
    p.add_argument('--lambda-write', type=float, default=0.02); p.add_argument('--hard-threshold', type=float, default=0.1); p.add_argument('--seed', type=int, default=0)
    return p


def main(argv: Iterable[str] | None=None):
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))

if __name__=='__main__': main()
