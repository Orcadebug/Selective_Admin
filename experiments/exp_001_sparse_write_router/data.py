from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Optional

import torch


class TokenType(IntEnum):
    distractor = 0
    key = 1
    value = 2
    query = 3


@dataclass(frozen=True)
class SyntheticRecallConfig:
    seq_len: int = 64
    num_facts: int = 8
    num_distractors: int = 47
    num_key_tokens: int = 64
    num_value_tokens: int = 64
    # Number of distinct distractor token ids. Defaults to num_distractors for
    # backward compatibility, but can be held fixed while increasing the number
    # of distractor positions for length-extrapolation tests.
    num_distractor_tokens: int | None = None

    @property
    def expected_seq_len(self) -> int:
        return self.num_facts * 2 + self.num_distractors + 1

    @property
    def distractor_vocab_size(self) -> int:
        return self.num_distractors if self.num_distractor_tokens is None else self.num_distractor_tokens

    @property
    def vocab_size(self) -> int:
        return self.distractor_vocab_size + self.num_key_tokens + self.num_value_tokens

    @property
    def distractor_offset(self) -> int:
        return 0

    @property
    def key_offset(self) -> int:
        return self.distractor_vocab_size

    @property
    def value_offset(self) -> int:
        return self.distractor_vocab_size + self.num_key_tokens


def _validate_config(config: SyntheticRecallConfig) -> None:
    expected = config.expected_seq_len
    if config.seq_len != expected:
        raise ValueError(
            f"seq_len must equal 2 * num_facts + num_distractors + 1; "
            f"got seq_len={config.seq_len}, expected={expected}"
        )
    if config.num_key_tokens < config.num_facts:
        raise ValueError("num_key_tokens must be >= num_facts")
    if config.num_value_tokens < config.num_facts:
        raise ValueError("num_value_tokens must be >= num_facts")
    if config.distractor_vocab_size < 1:
        raise ValueError("distractor vocabulary must be non-empty")


class SyntheticAssociativeRecallGenerator:
    """Generates key/value recall sequences with interleaved distractors."""

    def __init__(
        self,
        config: Optional[SyntheticRecallConfig] = None,
        seed: int = 0,
    ) -> None:
        self.config = config or SyntheticRecallConfig()
        _validate_config(self.config)
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    def sample_batch(
        self,
        batch_size: int,
        device: Optional[torch.device | str] = None,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.config
        token_ids = torch.empty(batch_size, cfg.seq_len, dtype=torch.long)
        token_type_ids = torch.empty(batch_size, cfg.seq_len, dtype=torch.long)
        target_ids = torch.empty(batch_size, dtype=torch.long)

        for batch_index in range(batch_size):
            key_perm = torch.randperm(cfg.num_key_tokens, generator=self.generator)
            value_perm = torch.randperm(cfg.num_value_tokens, generator=self.generator)
            key_ids = (key_perm[: cfg.num_facts] + cfg.key_offset).tolist()
            value_ids = (value_perm[: cfg.num_facts] + cfg.value_offset).tolist()

            fact_pairs = list(zip(key_ids, value_ids))
            distractor_ids = (
                torch.randint(
                    low=cfg.distractor_offset,
                    high=cfg.distractor_offset + cfg.distractor_vocab_size,
                    size=(cfg.num_distractors,),
                    generator=self.generator,
                )
                .tolist()
            )

            blocks = []
            for key_id, value_id in fact_pairs:
                blocks.append(
                    (
                        [key_id, value_id],
                        [TokenType.key, TokenType.value],
                    )
                )
            for distractor_id in distractor_ids:
                blocks.append(([distractor_id], [TokenType.distractor]))

            block_perm = torch.randperm(len(blocks), generator=self.generator).tolist()
            sequence_ids = []
            sequence_types = []
            for block_index in block_perm:
                ids, types = blocks[block_index]
                sequence_ids.extend(ids)
                sequence_types.extend(int(t) for t in types)

            query_fact_index = int(
                torch.randint(0, cfg.num_facts, (1,), generator=self.generator).item()
            )
            query_key_id, query_value_id = fact_pairs[query_fact_index]
            sequence_ids.append(query_key_id)
            sequence_types.append(int(TokenType.query))
            target_ids[batch_index] = query_value_id

            if len(sequence_ids) != cfg.seq_len:
                raise AssertionError(
                    f"Generated sequence length {len(sequence_ids)} != expected {cfg.seq_len}"
                )

            token_ids[batch_index] = torch.tensor(sequence_ids, dtype=torch.long)
            token_type_ids[batch_index] = torch.tensor(sequence_types, dtype=torch.long)

        if device is not None:
            token_ids = token_ids.to(device)
            token_type_ids = token_type_ids.to(device)
            target_ids = target_ids.to(device)

        return {
            "token_ids": token_ids,
            "token_type_ids": token_type_ids,
            "target_ids": target_ids,
        }


def token_type_gate_means(
    write_gate: torch.Tensor, token_type_ids: torch.Tensor
) -> Dict[str, float]:
    """Summarize router behavior by token category."""
    if write_gate.shape != token_type_ids.shape:
        raise ValueError("write_gate and token_type_ids must have matching shapes")

    result: Dict[str, float] = {}
    masks = {
        "distractor": token_type_ids == int(TokenType.distractor),
        "key": token_type_ids == int(TokenType.key),
        "value": token_type_ids == int(TokenType.value),
        "query": token_type_ids == int(TokenType.query),
    }
    masks["fact"] = masks["key"] | masks["value"]
    for name, mask in masks.items():
        if mask.any():
            result[f"gate_on_{name}"] = float(write_gate[mask].mean().item())
        else:
            result[f"gate_on_{name}"] = float("nan")
    return result
