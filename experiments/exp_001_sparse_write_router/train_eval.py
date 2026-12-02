from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from typing import Dict, Iterable, Tuple, Type

import torch
import torch.nn.functional as F

from .data import (
    SyntheticAssociativeRecallGenerator,
    SyntheticRecallConfig,
    token_type_gate_means,
)
from .models import AlwaysUpdateDeltaMemory, ModelConfig, RoutedWriteDeltaMemory


def _resolve_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _step_loss(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    lambda_write: float,
    hard_write_threshold: float | None = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    outputs = model(
        batch["token_ids"],
        batch["token_type_ids"],
        hard_write_threshold=hard_write_threshold,
    )
    loss = F.cross_entropy(outputs["logits"], batch["target_ids"])
    write_rate = outputs["write_gate"].mean()
    total_loss = loss + lambda_write * write_rate
    return total_loss, outputs


def _timed_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    lambda_write: float,
    device: torch.device,
) -> Tuple[float, float]:
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    total_loss, _ = _step_loss(model, batch, lambda_write)
    total_loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return float(total_loss.item()), float(elapsed_ms)


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    generator: SyntheticAssociativeRecallGenerator,
    batch_size: int,
    eval_steps: int,
    lambda_write: float,
    device: torch.device,
    hard_write_threshold: float | None = None,
) -> Dict[str, float]:
    model.eval()
    losses = []
    accuracies = []
    write_rates = []
    gate_sums = {"gate_on_fact": [], "gate_on_distractor": [], "gate_on_query": []}

    for _ in range(eval_steps):
        batch = generator.sample_batch(batch_size=batch_size, device=device)
        total_loss, outputs = _step_loss(
            model, batch, lambda_write, hard_write_threshold=hard_write_threshold
        )
        logits = outputs["logits"]
        prediction = logits.argmax(dim=-1)
        accuracy = (prediction == batch["target_ids"]).float().mean()
        losses.append(float(total_loss.item()))
        accuracies.append(float(accuracy.item()))
        write_rates.append(float(outputs["write_gate"].mean().item()))

        gate_summary = token_type_gate_means(outputs["write_gate"], batch["token_type_ids"])
        for key in gate_sums:
            gate_sums[key].append(gate_summary[key])

    def _mean(values: Iterable[float]) -> float:
        values = list(values)
        return float(sum(values) / max(len(values), 1))

    return {
        "loss": _mean(losses),
        "accuracy": _mean(accuracies),
        "write_rate": _mean(write_rates),
        "gate_on_fact": _mean(gate_sums["gate_on_fact"]),
        "gate_on_distractor": _mean(gate_sums["gate_on_distractor"]),
        "gate_on_query": _mean(gate_sums["gate_on_query"]),
    }


def _build_model(
    model_name: str,
    config: ModelConfig,
) -> torch.nn.Module:
    if model_name == "baseline":
        return AlwaysUpdateDeltaMemory(config)
    if model_name == "routed":
        return RoutedWriteDeltaMemory(config)
    raise ValueError(f"Unknown model_name: {model_name}")


def run_single_model(
    model_name: str,
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    lambda_write: float,
    device: str,
    seed: int,
    num_facts: int,
    num_distractors: int,
    num_key_tokens: int,
    num_value_tokens: int,
    eval_steps: int,
    hard_write_threshold: float | None = None,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    resolved_device = _resolve_device(device)
    data_config = SyntheticRecallConfig(
        seq_len=seq_len,
        num_facts=num_facts,
        num_distractors=num_distractors,
        num_key_tokens=num_key_tokens,
        num_value_tokens=num_value_tokens,
    )
    train_generator = SyntheticAssociativeRecallGenerator(data_config, seed=seed)
    eval_generator = SyntheticAssociativeRecallGenerator(data_config, seed=seed + 1)
    model_config = ModelConfig(vocab_size=data_config.vocab_size)
    model = _build_model(model_name, model_config).to(resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)

    model.train()
    train_losses = []
    step_latencies = []
    for _ in range(steps):
        batch = train_generator.sample_batch(batch_size=batch_size, device=resolved_device)
        loss_value, latency_ms = _timed_step(model, optimizer, batch, lambda_write, resolved_device)
        train_losses.append(loss_value)
        step_latencies.append(latency_ms)

    eval_metrics = _evaluate(
        model,
        eval_generator,
        batch_size=batch_size,
        eval_steps=eval_steps,
        lambda_write=lambda_write,
        device=resolved_device,
        hard_write_threshold=hard_write_threshold,
    )

    peak_cuda_memory_mb = None
    if resolved_device.type == "cuda":
        peak_cuda_memory_mb = float(torch.cuda.max_memory_allocated(resolved_device) / (1024**2))

    result = {
        "model": model_name,
        "device": str(resolved_device),
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "seed": seed,
        "lambda_write": lambda_write,
        "eval_hard_write_threshold": hard_write_threshold,
        "train_loss": float(sum(train_losses) / max(len(train_losses), 1)),
        "latency_ms_per_step": float(sum(step_latencies) / max(len(step_latencies), 1)),
        "peak_cuda_memory_mb": peak_cuda_memory_mb,
    }
    result.update(eval_metrics)
    return result


def run_experiment(args: argparse.Namespace) -> Dict[str, Dict[str, float]]:
    common_kwargs = dict(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lambda_write=args.lambda_write,
        device=args.device,
        seed=args.seed,
        num_facts=args.num_facts,
        num_distractors=args.num_distractors,
        num_key_tokens=args.num_key_tokens,
        num_value_tokens=args.num_value_tokens,
        eval_steps=args.eval_steps,
        hard_write_threshold=args.eval_hard_threshold,
    )
    return {
        "baseline": run_single_model("baseline", **common_kwargs),
        "routed": run_single_model("routed", **common_kwargs),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EXP-001 sparse write-routed delta memory")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-facts", type=int, default=8)
    parser.add_argument("--num-distractors", type=int, default=47)
    parser.add_argument("--num-key-tokens", type=int, default=64)
    parser.add_argument("--num-value-tokens", type=int, default=64)
    parser.add_argument("--lambda-write", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--eval-hard-threshold",
        type=float,
        default=None,
        help="If set, binarize write gates at this threshold during evaluation only.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    metrics = run_experiment(args)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
