from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn

from experiments.exp_001_sparse_write_router.data import TokenType


@dataclass
class HierarchicalConfig:
    vocab_size: int
    d_model: int = 64
    d_key: int = 32
    d_value: int = 32
    router_hidden: int = 32
    fast_decay: float = 0.97


class HierarchicalRoutedDeltaMemory(nn.Module):
    """Two-level routed delta memory: decaying fast state + protected slow state."""

    def __init__(self, config: HierarchicalConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.type_embedding = nn.Embedding(len(TokenType), config.d_model)
        self.input_norm = nn.LayerNorm(config.d_model)
        self.key_proj = nn.Linear(config.d_model, config.d_key)
        self.value_proj = nn.Linear(config.d_model, config.d_value)
        self.query_proj = nn.Linear(config.d_model, config.d_key)
        self.read_mix = nn.Linear(config.d_model, 1)
        self.output_head = nn.Linear(config.d_value, config.vocab_size)
        self.router = nn.Sequential(
            nn.Linear(config.d_model, config.router_hidden),
            nn.Tanh(),
            nn.Linear(config.router_hidden, 2),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for emb in (self.token_embedding, self.type_embedding):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        for layer in (self.key_proj, self.value_proj, self.query_proj, self.read_mix, self.output_head):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.router[0].weight)
        nn.init.zeros_(self.router[0].bias)
        nn.init.xavier_uniform_(self.router[2].weight)
        # Bias fast writes moderately on and slow writes off; the budget loss can learn sparsity.
        with torch.no_grad():
            self.router[2].bias[:] = torch.tensor([-1.0, -2.0])

    def forward(
        self,
        token_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        hard_fast_threshold: float | None = None,
        hard_slow_threshold: float | None = None,
    ) -> Dict[str, torch.Tensor]:
        if token_ids.shape != token_type_ids.shape or token_ids.dim() != 2:
            raise ValueError("token_ids/token_type_ids must have shape [batch, seq]")
        bsz, seq_len = token_ids.shape
        hidden = self.input_norm(self.token_embedding(token_ids) + self.type_embedding(token_type_ids))
        fast = token_ids.new_zeros((bsz, self.config.d_key, self.config.d_value), dtype=hidden.dtype)
        slow = token_ids.new_zeros((bsz, self.config.d_key, self.config.d_value), dtype=hidden.dtype)
        pending_key = token_ids.new_zeros((bsz, self.config.d_key), dtype=hidden.dtype)
        fast_gates = []
        slow_gates = []
        query_logits = None
        for t in range(seq_len):
            h = hidden[:, t]
            typ = token_type_ids[:, t]
            is_key = typ == int(TokenType.key)
            is_value = typ == int(TokenType.value)
            is_query = typ == int(TokenType.query)
            k = torch.tanh(self.key_proj(h))
            v = torch.tanh(self.value_proj(h))
            q = torch.tanh(self.query_proj(h))
            update_k = torch.where(is_value[:, None], pending_key, k)
            route = torch.sigmoid(self.router(h))
            fg, sg = route[:, 0], route[:, 1]
            if hard_fast_threshold is not None:
                fg = (fg >= hard_fast_threshold).to(fg.dtype)
            if hard_slow_threshold is not None:
                sg = (sg >= hard_slow_threshold).to(sg.dtype)
            not_query = (~is_query).to(fg.dtype)
            fg, sg = fg * not_query, sg * not_query
            fast_gates.append(fg)
            slow_gates.append(sg)
            if is_query.any():
                fast_read = torch.bmm(q.unsqueeze(1), fast).squeeze(1)
                slow_read = torch.bmm(q.unsqueeze(1), slow).squeeze(1)
                mix = torch.sigmoid(self.read_mix(h))
                read = (1.0 - mix) * fast_read + mix * slow_read
                query_logits = self.output_head(read)
            # Fast state decays every step; slow state is protected/no decay.
            fast = self.config.fast_decay * fast
            fast_current = torch.bmm(update_k.unsqueeze(1), fast).squeeze(1)
            slow_current = torch.bmm(update_k.unsqueeze(1), slow).squeeze(1)
            fast_delta = v - fast_current
            slow_delta = v - slow_current
            fast = fast + fg[:, None, None] * torch.bmm(update_k.unsqueeze(2), fast_delta.unsqueeze(1)) / float(self.config.d_key)
            slow = slow + sg[:, None, None] * torch.bmm(update_k.unsqueeze(2), slow_delta.unsqueeze(1)) / float(self.config.d_key)
            pending_key = torch.where(is_key[:, None], k, pending_key)
        if query_logits is None:
            raise RuntimeError("No query token found")
        fast_gate = torch.stack(fast_gates, dim=1)
        slow_gate = torch.stack(slow_gates, dim=1)
        return {
            "logits": query_logits,
            "fast_gate": fast_gate,
            "slow_gate": slow_gate,
            "write_gate": torch.maximum(fast_gate, slow_gate),
            "final_fast_memory": fast,
            "final_slow_memory": slow,
        }
