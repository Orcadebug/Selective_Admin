from __future__ import annotations

import argparse, json, time
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F

from experiments.exp_001_sparse_write_router.data import SyntheticAssociativeRecallGenerator, SyntheticRecallConfig, token_type_gate_means
from experiments.exp_001_sparse_write_router.models import AlwaysUpdateDeltaMemory, ModelConfig, RoutedWriteDeltaMemory
from .models import HierarchicalConfig, HierarchicalRoutedDeltaMemory


def device(name: str) -> torch.device:
    return torch.device("cpu" if name == "cuda" and not torch.cuda.is_available() else name)


def make_cfg(num_facts: int, num_distractors: int, distractor_vocab: int, key_tokens: int, value_tokens: int) -> SyntheticRecallConfig:
    return SyntheticRecallConfig(seq_len=2*num_facts+num_distractors+1, num_facts=num_facts, num_distractors=num_distractors, num_distractor_tokens=distractor_vocab, num_key_tokens=key_tokens, num_value_tokens=value_tokens)


def build_model(name: str, vocab: int) -> torch.nn.Module:
    if name == "baseline": return AlwaysUpdateDeltaMemory(ModelConfig(vocab_size=vocab))
    if name == "routed": return RoutedWriteDeltaMemory(ModelConfig(vocab_size=vocab))
    if name == "hierarchical": return HierarchicalRoutedDeltaMemory(HierarchicalConfig(vocab_size=vocab))
    raise ValueError(name)


def forward(model, name: str, batch, hard_threshold: float | None):
    if name == "hierarchical":
        return model(batch["token_ids"], batch["token_type_ids"], hard_fast_threshold=hard_threshold, hard_slow_threshold=hard_threshold)
    if name == "routed":
        return model(batch["token_ids"], batch["token_type_ids"], hard_write_threshold=hard_threshold)
    return model(batch["token_ids"], batch["token_type_ids"])


def train_loss(model, name: str, batch, lambda_fast: float, lambda_slow: float):
    out = forward(model, name, batch, None)
    loss = F.cross_entropy(out["logits"], batch["target_ids"])
    if name == "hierarchical":
        loss = loss + lambda_fast*out["fast_gate"].mean() + lambda_slow*out["slow_gate"].mean()
    elif name == "routed":
        loss = loss + lambda_fast*out["write_gate"].mean()
    return loss


@torch.no_grad()
def eval_model(model, name: str, cfg, *, batch_size: int, steps: int, dev, seed: int, hard_threshold: float | None) -> Dict[str, float]:
    gen = SyntheticAssociativeRecallGenerator(cfg, seed=seed)
    acc=[]; loss=[]; wr=[]; fg=[]; sg=[]; fact=[]; dist=[]; query=[]
    for _ in range(steps):
        batch=gen.sample_batch(batch_size, device=dev)
        out=forward(model, name, batch, hard_threshold if name != "baseline" else None)
        loss.append(float(F.cross_entropy(out["logits"], batch["target_ids"]).item()))
        acc.append(float((out["logits"].argmax(-1)==batch["target_ids"]).float().mean().item()))
        wr.append(float(out["write_gate"].mean().item()))
        if name == "hierarchical":
            fg.append(float(out["fast_gate"].mean().item())); sg.append(float(out["slow_gate"].mean().item()))
        else:
            fg.append(float(out["write_gate"].mean().item())); sg.append(0.0)
        gates=token_type_gate_means(out["write_gate"], batch["token_type_ids"])
        fact.append(gates["gate_on_fact"]); dist.append(gates["gate_on_distractor"]); query.append(gates["gate_on_query"])
    mean=lambda xs: float(sum(xs)/len(xs))
    return {"seq_len": cfg.seq_len, "num_distractors": cfg.num_distractors, "accuracy": mean(acc), "loss": mean(loss), "write_rate": mean(wr), "fast_write_rate": mean(fg), "slow_write_rate": mean(sg), "gate_on_fact": mean(fact), "gate_on_distractor": mean(dist), "gate_on_query": mean(query), "accuracy_per_write": mean(acc)/max(mean(wr),1e-6)}


def run(args):
    torch.manual_seed(args.seed)
    dev=device(args.device)
    train_cfg=make_cfg(args.num_facts,args.train_distractors,args.distractor_vocab,args.num_key_tokens,args.num_value_tokens)
    hard_threshold = None if args.hard_threshold < 0 else args.hard_threshold
    results={"device": str(dev), "train_seq_len": train_cfg.seq_len, "hard_threshold": hard_threshold}
    for name in args.models:
        gen=SyntheticAssociativeRecallGenerator(train_cfg, seed=args.seed)
        model=build_model(name, train_cfg.vocab_size).to(dev)
        opt=torch.optim.Adam(model.parameters(), lr=args.lr)
        if dev.type=="cuda": torch.cuda.reset_peak_memory_stats(dev)
        start=time.perf_counter(); model.train()
        for _ in range(args.steps):
            batch=gen.sample_batch(args.batch_size, device=dev)
            opt.zero_grad(set_to_none=True); loss=train_loss(model,name,batch,args.lambda_fast,args.lambda_slow); loss.backward(); opt.step()
        if dev.type=="cuda": torch.cuda.synchronize()
        evals=[]
        for nd in args.eval_distractors:
            cfg=make_cfg(args.num_facts, nd, args.distractor_vocab, args.num_key_tokens, args.num_value_tokens)
            evals.append(eval_model(model,name,cfg,batch_size=args.batch_size,steps=args.eval_steps,dev=dev,seed=args.seed+1000+nd,hard_threshold=hard_threshold))
        peak = float(torch.cuda.max_memory_allocated(dev)/(1024**2)) if dev.type=="cuda" else None
        results[name]={"train_ms_per_step": (time.perf_counter()-start)*1000/args.steps, "peak_cuda_memory_mb": peak, "evals": evals}
    return results


def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--models", nargs="+", default=["baseline","routed","hierarchical"])
    p.add_argument("--steps", type=int, default=800); p.add_argument("--batch-size", type=int, default=64); p.add_argument("--eval-steps", type=int, default=32)
    p.add_argument("--num-facts", type=int, default=8); p.add_argument("--train-distractors", type=int, default=47); p.add_argument("--eval-distractors", nargs="+", type=int, default=[47,111,239])
    p.add_argument("--distractor-vocab", type=int, default=256); p.add_argument("--num-key-tokens", type=int, default=64); p.add_argument("--num-value-tokens", type=int, default=64)
    p.add_argument("--lambda-fast", type=float, default=0.01); p.add_argument("--lambda-slow", type=float, default=0.02); p.add_argument("--hard-threshold", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-3); p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Iterable[str] | None = None):
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))

if __name__ == "__main__": main()
