from __future__ import annotations

import argparse
import json
import time
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F

from .data import SyntheticAssociativeRecallGenerator, SyntheticRecallConfig, token_type_gate_means
from .models import AlwaysUpdateDeltaMemory, ModelConfig, RoutedWriteDeltaMemory


def _device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def _make_config(num_facts: int, num_distractors: int, distractor_vocab: int, key_tokens: int, value_tokens: int) -> SyntheticRecallConfig:
    return SyntheticRecallConfig(
        seq_len=2 * num_facts + num_distractors + 1,
        num_facts=num_facts,
        num_distractors=num_distractors,
        num_distractor_tokens=distractor_vocab,
        num_key_tokens=key_tokens,
        num_value_tokens=value_tokens,
    )


def _build_model(name: str, config: ModelConfig) -> torch.nn.Module:
    if name == "baseline":
        return AlwaysUpdateDeltaMemory(config)
    if name == "routed":
        return RoutedWriteDeltaMemory(config)
    raise ValueError(name)


def _loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor], lambda_write: float) -> torch.Tensor:
    out = model(batch["token_ids"], batch["token_type_ids"])
    return F.cross_entropy(out["logits"], batch["target_ids"]) + lambda_write * out["write_gate"].mean()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    cfg: SyntheticRecallConfig,
    *,
    batch_size: int,
    eval_steps: int,
    device: torch.device,
    seed: int,
    hard_threshold: float | None,
) -> Dict[str, float]:
    gen = SyntheticAssociativeRecallGenerator(cfg, seed=seed)
    model.eval()
    accs: List[float] = []
    write_rates: List[float] = []
    gate_fact: List[float] = []
    gate_dist: List[float] = []
    gate_query: List[float] = []
    losses: List[float] = []
    for _ in range(eval_steps):
        batch = gen.sample_batch(batch_size, device=device)
        out = model(batch["token_ids"], batch["token_type_ids"], hard_write_threshold=hard_threshold)
        losses.append(float(F.cross_entropy(out["logits"], batch["target_ids"]).item()))
        accs.append(float((out["logits"].argmax(dim=-1) == batch["target_ids"]).float().mean().item()))
        write_rates.append(float(out["write_gate"].mean().item()))
        gates = token_type_gate_means(out["write_gate"], batch["token_type_ids"])
        gate_fact.append(gates["gate_on_fact"])
        gate_dist.append(gates["gate_on_distractor"])
        gate_query.append(gates["gate_on_query"])
    mean = lambda xs: float(sum(xs) / len(xs))
    return {
        "seq_len": cfg.seq_len,
        "num_facts": cfg.num_facts,
        "num_distractors": cfg.num_distractors,
        "accuracy": mean(accs),
        "loss": mean(losses),
        "write_rate": mean(write_rates),
        "gate_on_fact": mean(gate_fact),
        "gate_on_distractor": mean(gate_dist),
        "gate_on_query": mean(gate_query),
    }


def run(args: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    dev = _device(args.device)
    train_cfg = _make_config(args.num_facts, args.train_distractors, args.distractor_vocab, args.num_key_tokens, args.num_value_tokens)
    train_gen = SyntheticAssociativeRecallGenerator(train_cfg, seed=args.seed)
    model_cfg = ModelConfig(vocab_size=train_cfg.vocab_size)
    results: Dict[str, object] = {"device": str(dev), "train_seq_len": train_cfg.seq_len, "eval_hard_threshold": args.eval_hard_threshold}
    for model_name in ["baseline", "routed"]:
        model = _build_model(model_name, model_cfg).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        model.train()
        start = time.perf_counter()
        for _ in range(args.steps):
            batch = train_gen.sample_batch(args.batch_size, device=dev)
            opt.zero_grad(set_to_none=True)
            loss = _loss(model, batch, args.lambda_write)
            loss.backward()
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_ms_per_step = (time.perf_counter() - start) * 1000.0 / args.steps
        evals = []
        for distractors in args.eval_distractors:
            cfg = _make_config(args.num_facts, distractors, args.distractor_vocab, args.num_key_tokens, args.num_value_tokens)
            evals.append(evaluate(model, cfg, batch_size=args.batch_size, eval_steps=args.eval_steps, device=dev, seed=args.seed + 1000 + distractors, hard_threshold=args.eval_hard_threshold if model_name == "routed" else None))
        peak = None
        if dev.type == "cuda":
            peak = float(torch.cuda.max_memory_allocated(dev) / (1024**2))
        results[model_name] = {"train_ms_per_step": train_ms_per_step, "peak_cuda_memory_mb": peak, "evals": evals}
    return results


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-001 length extrapolation for sparse routed memory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-steps", type=int, default=32)
    p.add_argument("--num-facts", type=int, default=8)
    p.add_argument("--train-distractors", type=int, default=47)
    p.add_argument("--eval-distractors", type=int, nargs="+", default=[47, 111, 239])
    p.add_argument("--distractor-vocab", type=int, default=256)
    p.add_argument("--num-key-tokens", type=int, default=64)
    p.add_argument("--num-value-tokens", type=int, default=64)
    p.add_argument("--lambda-write", type=float, default=0.02)
    p.add_argument("--eval-hard-threshold", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
