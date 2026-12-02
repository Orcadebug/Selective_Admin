from __future__ import annotations

import argparse
import json
import time
from typing import Iterable

import torch

from experiments.exp_007_sparse_kda_transformer.train_eval import Config, Gen, MiniSparseKdaLM, masks, route_target


def dev(name: str) -> torch.device:
    return torch.device('cpu' if name == 'cuda' and not torch.cuda.is_available() else name)


def gather_positions(mask: torch.Tensor) -> torch.Tensor:
    rows = [mask[b].nonzero(as_tuple=False).squeeze(1) for b in range(mask.shape[0])]
    lens = {int(r.numel()) for r in rows}
    if len(lens) != 1:
        raise RuntimeError(f'variable event counts unsupported in this benchmark: {lens}')
    return torch.stack(rows, 0)


def dense_forced_gate_forward(model: MiniSparseKdaLM, tok: torch.Tensor, gate_mode: str):
    """Full sequential EXP-007 forward with an externally specified write gate.

    gate_mode='all' approximates dense KDA memory mutation at every non-query token.
    gate_mode='event' mutates memory only at true REMEMBER slot IS value positions.
    This is a reference implementation for timing and exactness, not a training path.
    """
    block = model.blocks[0]
    c = model.cfg
    x = model.emb(tok)
    u = block.norm(x)
    is_key, is_value, is_query = masks(tok, c)
    if gate_mode == 'all':
        gate = (~is_query).to(u.dtype)
    elif gate_mode == 'event':
        gate = route_target({'token_ids': tok}, c, u.dtype)
    else:
        raise ValueError(gate_mode)

    B, L, _ = x.shape
    mem = torch.zeros(B, c.d_key, c.d_value, device=tok.device, dtype=u.dtype)
    pending = torch.zeros(B, c.d_key, device=tok.device, dtype=u.dtype)
    ys = []
    for t in range(L):
        ut = u[:, t]
        k = torch.tanh(block.k(ut))
        q = torch.tanh(block.q(ut))
        v = torch.tanh(block.v(ut))
        a = torch.ones(B, c.d_key, 1, device=tok.device, dtype=u.dtype) if c.alpha_mode == 'identity' else torch.sigmoid(block.alpha(ut)).unsqueeze(-1)
        readq = torch.bmm(q.unsqueeze(1), mem).squeeze(1)
        ys.append(block.read_out(readq))
        uk = torch.where(is_value[:, t, None], pending, k)
        read = torch.bmm(uk.unsqueeze(1), mem).squeeze(1)
        delta = v - read
        mem = a * mem + gate[:, t, None, None] * torch.bmm(uk.unsqueeze(2), delta.unsqueeze(1)) / float(c.d_key)
        pending = torch.where(is_key[:, t, None], k, pending)
    y = torch.stack(ys, 1)
    x = x + y
    x = x + block.ffn(block.ffn_norm(x))
    qmask = masks(tok, c)[2]
    logits = model.head(x[qmask].view(tok.shape[0], c.total_queries, -1))
    return logits, mem


def sparse_event_forward(model: MiniSparseKdaLM, tok: torch.Tensor):
    """Task-specific sparse EXP-007 path exactly matching dense event-gated logits.

    It still embeds and layer-normalizes every token, but it runs K/Q/V projections and
    memory updates only at syntactically relevant key/value/query positions, then runs
    FFN/head only at query positions. This is a fairer bridge than older standalone
    update microbenchmarks, while still not a generic LM speed claim.
    """
    block = model.blocks[0]
    c = model.cfg
    x = model.emb(tok)
    u = block.norm(x)
    _is_key, is_value, is_query = masks(tok, c)
    val_pos = gather_positions(is_value)
    # True EXP-007 writes are full REMEMBER slot IS value events, so the
    # corresponding key slot is exactly two positions before each true value.
    # Do not use the broader is_key mask: REMEMBER slot MAYBE value decoys are
    # key-like tokens for the dense parser's pending state but are not write keys.
    key_pos = val_pos - 2
    qpos = gather_positions(is_query)
    ba = torch.arange(tok.shape[0], device=tok.device)
    mem = torch.zeros(tok.shape[0], c.d_key, c.d_value, device=tok.device, dtype=u.dtype)

    # In the generator, every true value has the immediately preceding slot as key.
    # key_pos and val_pos are therefore aligned after block shuffling.
    for j in range(val_pos.shape[1]):
        hk = u[ba, key_pos[:, j]]
        hv = u[ba, val_pos[:, j]]
        k = torch.tanh(block.k(hk))
        v = torch.tanh(block.v(hv))
        # Match dense event mode: alpha is applied at value-update timesteps only;
        # non-event alpha decay is intentionally skipped for sparse execution.
        a = torch.ones(tok.shape[0], c.d_key, 1, device=tok.device, dtype=u.dtype) if c.alpha_mode == 'identity' else torch.sigmoid(block.alpha(hv)).unsqueeze(-1)
        read = torch.bmm(k.unsqueeze(1), mem).squeeze(1)
        delta = v - read
        mem = a * mem + torch.bmm(k.unsqueeze(2), delta.unsqueeze(1)) / float(c.d_key)

    query_xs = []
    for j in range(qpos.shape[1]):
        hq = u[ba, qpos[:, j]]
        q = torch.tanh(block.q(hq))
        readq = torch.bmm(q.unsqueeze(1), mem).squeeze(1)
        yq = block.read_out(readq)
        xq = x[ba, qpos[:, j]] + yq
        xq = xq + block.ffn(block.ffn_norm(xq))
        query_xs.append(xq)
    logits = model.head(torch.stack(query_xs, 1))
    return logits, mem


def bench(fn, warmup: int, iters: int, device: torch.device):
    out = None
    for _ in range(warmup):
        out = fn()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters, out


def run(args):
    if args.alpha_mode != 'identity':
        raise ValueError('sparse_forward_benchmark exact comparison requires --alpha-mode identity; learned alpha decays memory on skipped non-event tokens.')
    torch.manual_seed(args.seed)
    device = dev(args.device)
    res = {
        'device': str(device),
        'batch_size': args.batch_size,
        'num_slots': args.num_slots,
        'num_queries': args.num_queries,
        'decoy_count': args.decoy_count,
        'value_distractor_frac': args.value_distractor_frac,
        'alpha_mode': args.alpha_mode,
        'note': 'Task-specific EXP-007 query-logit timing; sparse path is not a generic LM speed claim.',
    }
    for nd in args.distractors:
        c = Config(
            num_slots=args.num_slots,
            num_queries=args.num_queries,
            num_distractors=nd,
            filler_vocab=args.filler_vocab,
            value_vocab=args.value_vocab,
            decoy_count=args.decoy_count,
            overwrite_count=0,
            d_model=args.d_model,
            d_key=args.d_key,
            d_value=args.d_value,
            router_hidden=args.router_hidden,
            ffn_mult=args.ffn_mult,
            num_layers=1,
            alpha_mode=args.alpha_mode,
        )
        gen = Gen(c, args.seed + nd, args.value_distractor_frac)
        batch = gen.sample_batch(args.batch_size, device)
        model = MiniSparseKdaLM(c, 'calibrated_sparse').to(device).eval()
        dense_all_ms, (dense_all_logits, _) = bench(lambda: dense_forced_gate_forward(model, batch['token_ids'], 'all'), args.warmup, args.iters, device)
        dense_event_ms, (dense_event_logits, _) = bench(lambda: dense_forced_gate_forward(model, batch['token_ids'], 'event'), args.warmup, args.iters, device)
        sparse_ms, (sparse_logits, _) = bench(lambda: sparse_event_forward(model, batch['token_ids']), args.warmup, args.iters, device)
        res[str(c.seq_len)] = {
            'num_distractors': nd,
            'dense_all_full_ms': dense_all_ms,
            'dense_event_full_ms': dense_event_ms,
            'sparse_event_query_ms': sparse_ms,
            'speedup_vs_dense_all': dense_all_ms / max(sparse_ms, 1e-9),
            'speedup_vs_dense_event': dense_event_ms / max(sparse_ms, 1e-9),
            'ideal_write_rate': args.num_slots / c.seq_len,
            'max_logit_error_vs_dense_event': float((dense_event_logits - sparse_logits).abs().max().item()),
        }
    return res


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--distractors', nargs='+', type=int, default=[495, 1007, 2031])
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--num-slots', type=int, default=8)
    p.add_argument('--num-queries', type=int, default=4)
    p.add_argument('--decoy-count', type=int, default=0)
    p.add_argument('--filler-vocab', type=int, default=4096)
    p.add_argument('--value-vocab', type=int, default=64)
    p.add_argument('--value-distractor-frac', type=float, default=0.25)
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--d-key', type=int, default=64)
    p.add_argument('--d-value', type=int, default=64)
    p.add_argument('--router-hidden', type=int, default=64)
    p.add_argument('--ffn-mult', type=int, default=4)
    p.add_argument('--alpha-mode', choices=['identity'], default='identity')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    return p


def main(argv: Iterable[str] | None = None):
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
