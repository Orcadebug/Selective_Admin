from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn

from .data import TokenType


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 64
    d_key: int = 32
    d_value: int = 32
    router_hidden: int = 32
    use_type_embeddings: bool = True


class _DeltaMemoryBase(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.type_embedding = nn.Embedding(len(TokenType), config.d_model)
        self.input_norm = nn.LayerNorm(config.d_model)
        self.key_proj = nn.Linear(config.d_model, config.d_key)
        self.value_proj = nn.Linear(config.d_model, config.d_value)
        self.query_proj = nn.Linear(config.d_model, config.d_key)
        self.output_head = nn.Linear(config.d_value, config.vocab_size)
        self._reset_parameters()

    @property
    def d_key(self) -> int:
        return self.config.d_key

    @property
    def d_value(self) -> int:
        return self.config.d_value

    def _reset_parameters(self) -> None:
        for module in (self.token_embedding, self.type_embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for layer in (self.key_proj, self.value_proj, self.query_proj, self.output_head):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def compute_write_gate(
        self, hidden: torch.Tensor, token_type_ids: torch.Tensor
    ) -> torch.Tensor:
        return torch.ones(hidden.shape[0], device=hidden.device, dtype=hidden.dtype)

    def forward(
        self,
        token_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        hard_write_threshold: float | None = None,
        hard_write_topk: int | None = None,
    ) -> Dict[str, torch.Tensor]:
        if token_ids.shape != token_type_ids.shape:
            raise ValueError("token_ids and token_type_ids must have the same shape")
        if token_ids.dim() != 2:
            raise ValueError("token_ids must have shape [batch, seq_len]")

        batch_size, seq_len = token_ids.shape
        hidden = self.token_embedding(token_ids)
        if self.config.use_type_embeddings:
            hidden = hidden + self.type_embedding(token_type_ids)
        hidden = self.input_norm(hidden)

        memory = token_ids.new_zeros(
            (batch_size, self.d_key, self.d_value), dtype=hidden.dtype
        )
        # The synthetic task presents facts as adjacent KEY, VALUE tokens.  A
        # value token should write the current value under the previous key;
        # otherwise the model would only learn token self-associations and the
        # task would not actually test key->value memory binding.
        pending_fact_key = token_ids.new_zeros(
            (batch_size, self.d_key), dtype=hidden.dtype
        )
        precomputed_gates = []
        for gate_timestep in range(seq_len):
            gate_hidden = hidden[:, gate_timestep, :]
            gate_types = token_type_ids[:, gate_timestep]
            gate = self.compute_write_gate(gate_hidden, gate_types)
            gate = gate * (gate_types != int(TokenType.query)).to(dtype=gate.dtype)
            if hard_write_threshold is not None:
                gate = (gate >= hard_write_threshold).to(dtype=gate.dtype)
            precomputed_gates.append(gate)
        gate_matrix = torch.stack(precomputed_gates, dim=1)
        if hard_write_topk is not None:
            k_top = min(max(int(hard_write_topk), 0), seq_len)
            if k_top == 0:
                gate_matrix = torch.zeros_like(gate_matrix)
            else:
                _, top_idx = torch.topk(gate_matrix, k=k_top, dim=1)
                top_mask = torch.zeros_like(gate_matrix)
                top_mask.scatter_(1, top_idx, 1.0)
                # Straight-through hard top-k: forward uses a discrete mask,
                # backward still trains the soft router scores.
                gate_matrix = gate_matrix + (top_mask - gate_matrix).detach()

        write_gates = []
        query_logits = None
        all_query_logits = []

        for timestep in range(seq_len):
            step_hidden = hidden[:, timestep, :]
            step_types = token_type_ids[:, timestep]
            is_key = step_types == int(TokenType.key)
            is_value = step_types == int(TokenType.value)
            is_query = step_types == int(TokenType.query)

            key = torch.tanh(self.key_proj(step_hidden))
            value = torch.tanh(self.value_proj(step_hidden))
            query = torch.tanh(self.query_proj(step_hidden))

            update_key = torch.where(is_value[:, None], pending_fact_key, key)
            gate = gate_matrix[:, timestep]
            write_gates.append(gate)

            if is_query.any():
                read_query = torch.bmm(query.unsqueeze(1), memory).squeeze(1)
                step_query_logits = self.output_head(read_query)
                query_logits = step_query_logits
                all_query_logits.append(step_query_logits)

            read_current = torch.bmm(update_key.unsqueeze(1), memory).squeeze(1)
            delta = value - read_current
            update = torch.bmm(update_key.unsqueeze(2), delta.unsqueeze(1)) / float(self.d_key)
            memory = memory + gate[:, None, None] * update

            pending_fact_key = torch.where(is_key[:, None], key, pending_fact_key)

        if query_logits is None:
            raise RuntimeError("No query token found in the batch")

        return {
            "logits": query_logits,
            "all_query_logits": torch.stack(all_query_logits, dim=1),
            "write_gate": torch.stack(write_gates, dim=1),
            "final_memory": memory,
        }


class AlwaysUpdateDeltaMemory(_DeltaMemoryBase):
    """Baseline with an always-on write gate."""

    pass


class RoutedWriteDeltaMemory(_DeltaMemoryBase):
    """Delta memory with a learned sparse write gate."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.router = nn.Sequential(
            nn.Linear(config.d_model, config.router_hidden),
            nn.Tanh(),
            nn.Linear(config.router_hidden, 1),
        )
        nn.init.xavier_uniform_(self.router[0].weight)
        nn.init.zeros_(self.router[0].bias)
        nn.init.xavier_uniform_(self.router[2].weight)
        nn.init.constant_(self.router[2].bias, -1.0)

    def compute_write_gate(
        self, hidden: torch.Tensor, token_type_ids: torch.Tensor
    ) -> torch.Tensor:
        logits = self.router(hidden).squeeze(-1)
        return torch.sigmoid(logits)
