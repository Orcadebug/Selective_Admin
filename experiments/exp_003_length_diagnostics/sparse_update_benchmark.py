from __future__ import annotations

import argparse, json, time
from typing import Iterable

import torch


def device(name: str) -> torch.device:
    return torch.device('cpu' if name == 'cuda' and not torch.cuda.is_available() else name)


def dense_update(keys: torch.Tensor, values: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    # keys [B,L,Dk], values [B,L,Dv], gate [B,L]
    b, l, dk = keys.shape; dv = values.shape[-1]
    mem = torch.zeros(b, dk, dv, device=keys.device, dtype=keys.dtype)
    scale = 1.0 / float(dk)
    for t in range(l):
        k = keys[:, t]
        v = values[:, t]
        read = torch.bmm(k.unsqueeze(1), mem).squeeze(1)
        delta = v - read
        mem = mem + gate[:, t, None, None] * torch.bmm(k.unsqueeze(2), delta.unsqueeze(1)) * scale
    return mem


def sparse_oracle_update(keys: torch.Tensor, values: torch.Tensor, selected_idx: torch.Tensor) -> torch.Tensor:
    # selected_idx can be [K] (same positions for the whole batch) or [B,K]
    # (per-example positions). Per-example indices are sorted by construction;
    # iterating over event rank preserves causal order within every sequence.
    b, _, dk = keys.shape; dv = values.shape[-1]
    mem = torch.zeros(b, dk, dv, device=keys.device, dtype=keys.dtype)
    scale = 1.0 / float(dk)
    if selected_idx.dim() == 1:
        for j in range(selected_idx.numel()):
            t = int(selected_idx[j].item())
            k = keys[:, t]
            v = values[:, t]
            read = torch.bmm(k.unsqueeze(1), mem).squeeze(1)
            delta = v - read
            mem = mem + torch.bmm(k.unsqueeze(2), delta.unsqueeze(1)) * scale
    else:
        batch_arange = torch.arange(b, device=keys.device)
        for j in range(selected_idx.shape[1]):
            t = selected_idx[:, j]
            k = keys[batch_arange, t]
            v = values[batch_arange, t]
            read = torch.bmm(k.unsqueeze(1), mem).squeeze(1)
            delta = v - read
            mem = mem + torch.bmm(k.unsqueeze(2), delta.unsqueeze(1)) * scale
    return mem


def bench(fn, warmup: int, iters: int, dev: torch.device):
    for _ in range(warmup):
        out = fn()
    if dev.type == 'cuda': torch.cuda.synchronize()
    start = time.perf_counter()
    out = None
    for _ in range(iters):
        out = fn()
    if dev.type == 'cuda': torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters, out


def run(args):
    torch.manual_seed(args.seed)
    dev = device(args.device)
    results = {'device': str(dev), 'batch_size': args.batch_size, 'd_key': args.d_key, 'd_value': args.d_value, 'num_writes': args.num_writes, 'per_example': args.per_example}
    for seq_len in args.seq_lens:
        keys = torch.randn(args.batch_size, seq_len, args.d_key, device=dev) / (args.d_key ** 0.5)
        values = torch.randn(args.batch_size, seq_len, args.d_value, device=dev)
        if args.per_example:
            # Different selected event positions per sequence, sorted to preserve
            # causal update order for each row.
            noise = torch.rand(args.batch_size, seq_len, device=dev)
            selected = torch.topk(noise, k=args.num_writes, dim=1).indices.sort(dim=1).values
            sparse_gate = torch.zeros(args.batch_size, seq_len, device=dev)
            sparse_gate.scatter_(1, selected, 1.0)
        else:
            # Select evenly spaced write events, mimicking one event per fact while length grows.
            selected = torch.linspace(0, seq_len - 1, steps=args.num_writes, device=dev).round().long().unique()
            # Ensure exact num_writes if unique lost endpoints in small cases.
            if selected.numel() < args.num_writes:
                selected = torch.arange(args.num_writes, device=dev)
            selected = selected[:args.num_writes]
            sparse_gate = torch.zeros(args.batch_size, seq_len, device=dev)
            sparse_gate[:, selected] = 1.0
        dense_gate = torch.ones(args.batch_size, seq_len, device=dev)
        dense_ms, dense_mem = bench(lambda: dense_update(keys, values, dense_gate), args.warmup, args.iters, dev)
        masked_ms, masked_mem = bench(lambda: dense_update(keys, values, sparse_gate), args.warmup, args.iters, dev)
        sparse_ms, sparse_mem = bench(lambda: sparse_oracle_update(keys, values, selected), args.warmup, args.iters, dev)
        # masked_mem should equal sparse_mem because zero-gated dense updates are no-ops except numerical order through skipped zeros.
        max_err = float((masked_mem - sparse_mem).abs().max().item())
        results[str(seq_len)] = {
            'dense_all_ms': dense_ms,
            'dense_zero_gated_ms': masked_ms,
            'sparse_selected_ms': sparse_ms,
            'sparse_vs_dense_all_speedup': dense_ms / max(sparse_ms, 1e-9),
            'selected_write_rate': float(sparse_gate.mean().item()),
            'theoretical_update_reduction': float(seq_len / args.num_writes),
            'max_error_sparse_vs_zero_gated': max_err,
        }
    return results


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seq-lens', nargs='+', type=int, default=[64, 128, 256, 512])
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--d-key', type=int, default=64)
    p.add_argument('--d-value', type=int, default=64)
    p.add_argument('--num-writes', type=int, default=8)
    p.add_argument('--per-example', action='store_true', help='Use different selected write positions per batch element.')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    return p


def main(argv: Iterable[str] | None = None):
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))

if __name__ == '__main__': main()
