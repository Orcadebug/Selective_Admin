from __future__ import annotations

import argparse, json, random, time
from typing import Iterable
import torch
import torch.nn.functional as F

from experiments.exp_007_sparse_kda_transformer.train_eval import Config, Gen, MiniSparseKdaLM, masks, route_target, ce
from experiments.exp_007_sparse_kda_transformer.sparse_forward_benchmark import dense_forced_gate_forward, bench, gather_positions


def dev(name: str) -> torch.device:
    return torch.device('cpu' if name == 'cuda' and not torch.cuda.is_available() else name)


def router_scores_only(model: MiniSparseKdaLM, tok: torch.Tensor) -> torch.Tensor:
    """Compute router scores for all tokens without recurrent memory updates.

    This includes embedding, LayerNorm, beta/router projections and route-combine logic.
    It is the predicted-route overhead that an end-to-end sparse implementation must pay.
    Currently supports one-layer learned-router EXP-007 models.
    """
    block = model.blocks[0]
    c = model.cfg
    x = model.emb(tok)
    u = block.norm(x)
    B, L, _ = u.shape
    scores = []
    for t in range(L):
        ut = u[:, t]
        beta = torch.sigmoid(block.beta(ut)).squeeze(-1)
        prev = torch.zeros_like(ut) if t == 0 else u[:, t - 1]
        router = torch.sigmoid(block.router(torch.cat([prev, ut], -1)).squeeze(-1))
        if c.route_combine == 'beta_only':
            g = beta
        elif c.route_combine == 'router_only':
            g = router
        elif c.route_combine == 'router_beta':
            g = router * beta
        else:
            raise ValueError(c.route_combine)
        scores.append(g)
    return torch.stack(scores, 1)


def sparse_predicted_forward(model: MiniSparseKdaLM, tok: torch.Tensor, threshold: float, topk_writes: int = 0):
    """Sparse forward using predicted write positions from router scores.

    Query positions are still task-known via the query token mask; this benchmark removes
    oracle write positions but not task query extraction. Predicted write counts may vary
    across examples, so this path uses a ragged per-example loop. Exactness requires
    identity alpha and a correctly predicted set of write-value positions.
    """
    block = model.blocks[0]
    c = model.cfg
    x = model.emb(tok)
    u = block.norm(x)
    gate = router_scores_only(model, tok)
    if topk_writes and topk_writes > 0:
        pred_write = torch.zeros_like(gate, dtype=torch.bool)
        k = min(topk_writes, gate.shape[1])
        idx = torch.topk(gate, k=k, dim=1).indices
        pred_write.scatter_(1, idx, True)
    else:
        pred_write = gate > threshold
    is_query = masks(tok, c)[2]
    query_rows = [is_query[b].nonzero(as_tuple=False).squeeze(1) for b in range(tok.shape[0])]
    mems = []
    query_logits = []
    for b in range(tok.shape[0]):
        mem = torch.zeros(c.d_key, c.d_value, device=tok.device, dtype=u.dtype)
        vals = pred_write[b].nonzero(as_tuple=False).squeeze(1)
        # The EXP-007 event grammar places the slot key two tokens before a true value.
        # For false-positive predicted writes, we execute the same local assumption; this
        # intentionally exposes route mistakes in logit error and false-positive metrics.
        vals = vals[vals >= 2]
        for pos in vals.tolist():
            hk = u[b, pos - 2]
            hv = u[b, pos]
            k = torch.tanh(block.k(hk))
            v = torch.tanh(block.v(hv))
            read = torch.matmul(k.unsqueeze(0), mem).squeeze(0)
            delta = v - read
            mem = mem + torch.matmul(k.unsqueeze(1), delta.unsqueeze(0)) / float(c.d_key)
        xs = []
        for pos in query_rows[b].tolist():
            hq = u[b, pos]
            q = torch.tanh(block.q(hq))
            readq = torch.matmul(q.unsqueeze(0), mem).squeeze(0)
            xq = x[b, pos] + block.read_out(readq)
            xq = xq + block.ffn(block.ffn_norm(xq))
            xs.append(xq)
        query_logits.append(model.head(torch.stack(xs, 0)))
        mems.append(mem)
    return torch.stack(query_logits, 0), gate, pred_write


def train_model(args, cfg: Config, device: torch.device) -> MiniSparseKdaLM:
    model = MiniSparseKdaLM(cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = {nd: Gen(Config(args.num_slots,args.num_queries,nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,1,args.alpha_mode,args.route_combine), args.seed+nd, args.value_distractor_frac) for nd in args.train_distractors}
    for _ in range(args.train_steps):
        nd = random.choice(args.train_distractors)
        c = gens[nd].cfg
        b = gens[nd].sample_batch(args.batch_size, device)
        out = model(b['token_ids'])
        loss = ce(out['all_query_logits'], b['target_ids']) + args.lambda_write*out['write_gate'].mean() + args.route_supervision*F.binary_cross_entropy(out['write_gate'], route_target(b, c, out['write_gate'].dtype))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model.eval()


def run(args):
    if args.alpha_mode != 'identity':
        raise ValueError('predicted-route exact sparse timing currently requires identity alpha')
    torch.manual_seed(args.seed); random.seed(args.seed)
    device = dev(args.device)
    max_nd = max(args.train_distractors + args.eval_distractors)
    cfg = Config(args.num_slots,args.num_queries,max_nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,1,args.alpha_mode,args.route_combine)
    model = train_model(args, cfg, device)
    res = {'device': str(device), 'alpha_mode': args.alpha_mode, 'route_combine': args.route_combine, 'threshold': args.hard_threshold, 'thresholds': args.thresholds if args.thresholds else [args.hard_threshold], 'topk_writes': args.topk_writes, 'train_steps': args.train_steps, 'note': 'Predicted write-route sparse timing. Query positions are still task-known; exactness requires identity alpha.'}
    for nd in args.eval_distractors:
        c = Config(args.num_slots,args.num_queries,nd,args.filler_vocab,args.value_vocab,args.decoy_count,args.overwrite_count,args.query_after_overwrites,args.d_model,args.d_key,args.d_value,args.router_hidden,args.ffn_mult,1,args.alpha_mode,args.route_combine)
        gen = Gen(c, args.seed+1000+nd, args.value_distractor_frac)
        batch = gen.sample_batch(args.batch_size, device)
        dense_all_ms, (dense_all_logits, _) = bench(lambda: dense_forced_gate_forward(model, batch['token_ids'], 'all'), args.warmup, args.iters, device)
        dense_event_ms, (dense_event_logits, _) = bench(lambda: dense_forced_gate_forward(model, batch['token_ids'], 'event'), args.warmup, args.iters, device)
        router_ms, gate = bench(lambda: router_scores_only(model, batch['token_ids']), args.warmup, args.iters, device)
        true_write = route_target({'token_ids': batch['token_ids']}, c, torch.bool)
        thresholds = args.thresholds if args.thresholds else [args.hard_threshold]
        threshold_results = {}
        for thr in thresholds:
            pred_ms, (pred_logits, pred_gate, pred_write) = bench(lambda thr=thr: sparse_predicted_forward(model, batch['token_ids'], thr, 0), args.warmup, args.iters, device)
            route_exact = bool(torch.equal(pred_write, true_write))
            threshold_results[str(thr)] = {
                'predicted_sparse_total_ms': pred_ms,
                'speedup_vs_dense_all_including_router': dense_all_ms / max(pred_ms, 1e-9),
                'speedup_vs_dense_event_including_router': dense_event_ms / max(pred_ms, 1e-9),
                'predicted_write_rate': float(pred_write.float().mean().item()),
                'true_write_rate': float(true_write.float().mean().item()),
                'route_exact_match_all_tokens': route_exact,
                'route_false_positive_rate': float((pred_write & ~true_write).float().mean().item()),
                'route_false_negative_rate': float((~pred_write & true_write).float().mean().item()),
                'max_logit_error_vs_dense_event': float((dense_event_logits - pred_logits).abs().max().item()),
            }
        topk_results = {}
        for k in (args.topk_writes or []):
            pred_ms, (pred_logits, pred_gate, pred_write) = bench(lambda k=k: sparse_predicted_forward(model, batch['token_ids'], args.hard_threshold, k), args.warmup, args.iters, device)
            topk_results[str(k)] = {
                'predicted_sparse_total_ms': pred_ms,
                'speedup_vs_dense_all_including_router': dense_all_ms / max(pred_ms, 1e-9),
                'speedup_vs_dense_event_including_router': dense_event_ms / max(pred_ms, 1e-9),
                'predicted_write_rate': float(pred_write.float().mean().item()),
                'true_write_rate': float(true_write.float().mean().item()),
                'route_exact_match_all_tokens': bool(torch.equal(pred_write, true_write)),
                'route_false_positive_rate': float((pred_write & ~true_write).float().mean().item()),
                'route_false_negative_rate': float((~pred_write & true_write).float().mean().item()),
                'max_logit_error_vs_dense_event': float((dense_event_logits - pred_logits).abs().max().item()),
            }
        res[str(c.seq_len)] = {
            'num_distractors': nd,
            'dense_all_ms': dense_all_ms,
            'dense_event_ms': dense_event_ms,
            'router_scan_ms': router_ms,
            'threshold_results': threshold_results,
            'topk_results': topk_results,
        }
    return res


def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--train-steps', type=int, default=600)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--eval-distractors', nargs='+', type=int, default=[2031,4079])
    p.add_argument('--train-distractors', nargs='+', type=int, default=[47,111,239,495,1007,2031])
    p.add_argument('--num-slots', type=int, default=8); p.add_argument('--num-queries', type=int, default=4)
    p.add_argument('--decoy-count', type=int, default=8); p.add_argument('--overwrite-count', type=int, default=4); p.add_argument('--query-after-overwrites', action='store_true')
    p.add_argument('--filler-vocab', type=int, default=8192); p.add_argument('--value-vocab', type=int, default=64); p.add_argument('--value-distractor-frac', type=float, default=0.25)
    p.add_argument('--d-model', type=int, default=128); p.add_argument('--d-key', type=int, default=64); p.add_argument('--d-value', type=int, default=64); p.add_argument('--router-hidden', type=int, default=64); p.add_argument('--ffn-mult', type=int, default=4)
    p.add_argument('--alpha-mode', choices=['identity'], default='identity'); p.add_argument('--route-combine', choices=['router_only','router_beta','beta_only'], default='router_only')
    p.add_argument('--lambda-write', type=float, default=.08); p.add_argument('--route-supervision', type=float, default=.2); p.add_argument('--hard-threshold', type=float, default=.1); p.add_argument('--thresholds', nargs='*', type=float, default=None); p.add_argument('--topk-writes', nargs='*', type=int, default=None); p.add_argument('--lr', type=float, default=3e-3); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--warmup', type=int, default=3); p.add_argument('--iters', type=int, default=10)
    return p


def main(argv: Iterable[str] | None = None):
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
