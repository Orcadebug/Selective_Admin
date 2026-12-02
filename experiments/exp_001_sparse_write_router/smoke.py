from __future__ import annotations

import argparse
import json
from typing import Dict, Iterable

import torch
import torch.nn.functional as F

from .data import SyntheticAssociativeRecallGenerator, SyntheticRecallConfig
from .models import AlwaysUpdateDeltaMemory, ModelConfig, RoutedWriteDeltaMemory


def _resolve_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


@torch.no_grad()
def _check_forward(model: torch.nn.Module, batch: Dict[str, torch.Tensor]) -> Dict[str, object]:
    outputs = model(batch["token_ids"], batch["token_type_ids"])
    logits = outputs["logits"]
    write_gate = outputs["write_gate"]
    assert logits.shape[0] == batch["target_ids"].shape[0]
    assert logits.ndim == 2
    assert write_gate.shape == batch["token_ids"].shape
    assert torch.isfinite(logits).all()
    assert torch.isfinite(write_gate).all()
    return {
        "logits_shape": list(logits.shape),
        "gate_shape": list(write_gate.shape),
        "write_rate": float(write_gate.mean().item()),
    }


def _check_backward(model: torch.nn.Module, batch: Dict[str, torch.Tensor]) -> float:
    outputs = model(batch["token_ids"], batch["token_type_ids"])
    loss = F.cross_entropy(outputs["logits"], batch["target_ids"]) + outputs["write_gate"].mean()
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    return float(loss.item())


def run_smoke(device: str = "cuda", seed: int = 0) -> Dict[str, object]:
    resolved_device = _resolve_device(device)
    torch.manual_seed(seed)

    config = SyntheticRecallConfig(seq_len=18, num_facts=4, num_distractors=9)
    generator = SyntheticAssociativeRecallGenerator(config, seed=seed)
    batch = generator.sample_batch(batch_size=4, device=resolved_device)
    model_config = ModelConfig(vocab_size=config.vocab_size, d_model=32, d_key=16, d_value=16)

    results: Dict[str, object] = {"device": str(resolved_device)}
    for name, model_cls in (
        ("baseline", AlwaysUpdateDeltaMemory),
        ("routed", RoutedWriteDeltaMemory),
    ):
        model = model_cls(model_config).to(resolved_device)
        model.train()
        forward_metrics = _check_forward(model, batch)
        loss_value = _check_backward(model, batch)
        results[name] = {
            "loss": loss_value,
            **forward_metrics,
        }

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EXP-001 correctness smoke test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    print(json.dumps(run_smoke(device=args.device, seed=args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
