from __future__ import annotations

"""Train EXP-009 neural models and emit frozen-protocol JSONL predictions.

This is the narrow GPU-facing bridge from the existing neural benchmark to the
new frozen JSONL protocol. It intentionally reuses ``train_eval.LM`` and the
RULER-style JSONL export rather than inventing another task.

Example GPU command (small, decisive):

python -m experiments.exp_009_ruler_mutable_kv.neural_frozen_eval \
  --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl \
  --predictions-out gpu/results/EXP-009-frozen-preds.jsonl \
  --report-out gpu/results/EXP-009-frozen-report.json \
  --mode calibrated_sparse --steps 600 --train-distractors 1007 2031 4079 \
  --route-supervision 0.05 --hard-decoy-templates --query-after-overwrites

The output report is produced by ``frozen_eval_protocol.py`` and includes
SHA-256 provenance plus shortcut baseline comparisons.
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Iterable

from experiments.exp_009_ruler_mutable_kv.frozen_eval_protocol import evaluate_protocol
from experiments.exp_009_ruler_mutable_kv.text_tokenizer import text_to_token_ids, output_surface


def import_torch_stack():
    import torch
    import torch.nn.functional as F
    from experiments.exp_009_ruler_mutable_kv.train_eval import Config, Gen, LM, ce, dev, route_target
    return torch, F, Config, Gen, LM, ce, dev, route_target


def write_run_state(path: Path, stage: str, payload: dict) -> None:
    """Persist small JSON state so interrupted dense/sparse baseline runs leave breadcrumbs."""
    state_path = path.with_suffix(path.suffix + '.run_state.json') if path.suffix else path.with_name(path.name + '.run_state.json')
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + '.tmp')
    tmp.write_text(json.dumps({'stage': stage, 'time_unix': time.time(), **payload}, indent=2, sort_keys=True) + '\n')
    tmp.replace(state_path)


def save_checkpoint(path: Path, model, train_metrics: dict, args) -> None:
    if not args.save_checkpoint:
        return
    torch, *_ = import_torch_stack()
    ckpt_path = Path(args.checkpoint_out) if args.checkpoint_out else path.with_suffix(path.suffix + '.checkpoint.pt')
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'mode': args.mode,
            'state_dict': model.state_dict(),
            'train_metrics': train_metrics,
            'seed': args.seed,
            'steps': args.steps,
            'batch_size': args.batch_size,
            'train_distractors': args.train_distractors,
            'route_supervision': args.route_supervision if args.mode != 'dense' else None,
        },
        ckpt_path,
    )


def cfg_from_row(row: dict, args, num_distractors: int | None = None):
    _, _, Config, *_ = import_torch_stack()
    rcfg = row['config']
    return Config(
        num_keys=int(rcfg['num_keys']),
        num_queries=int(rcfg['num_queries']),
        num_distractors=int(num_distractors if num_distractors is not None else rcfg['distractor_count']),
        filler_vocab=args.filler_vocab,
        value_vocab=int(rcfg['value_vocab']),
        decoy_count=int(rcfg['decoy_count']),
        overwrite_count=int(rcfg['overwrite_count']),
        query_after_overwrites=True,
        hard_decoy_templates=bool(rcfg.get('hard_decoy_templates', args.hard_decoy_templates)),
        d_model=args.d_model,
        d_key=args.d_key,
        d_value=args.d_value,
        router_hidden=args.router_hidden,
        ffn_mult=args.ffn_mult,
        alpha_mode=args.alpha_mode,
        route_combine=args.route_combine,
    )


def train_model(args, base_cfg, device):
    torch, F, Config, Gen, LM, ce, dev, route_target = import_torch_stack()
    model = LM(base_cfg, args.mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = {nd: Gen(Config(
        base_cfg.num_keys, base_cfg.num_queries, nd, base_cfg.filler_vocab, base_cfg.value_vocab,
        base_cfg.decoy_count, base_cfg.overwrite_count, base_cfg.query_after_overwrites,
        base_cfg.hard_decoy_templates, base_cfg.d_model, base_cfg.d_key, base_cfg.d_value,
        base_cfg.router_hidden, base_cfg.ffn_mult, base_cfg.alpha_mode, base_cfg.route_combine,
    ), args.seed + nd, args.value_distractor_frac) for nd in args.train_distractors}
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(args.steps):
        nd = random.choice(args.train_distractors)
        c = gens[nd].cfg
        batch = gens[nd].sample_batch(args.batch_size, device)
        out = model(batch['token_ids'])
        loss = ce(out['all_query_logits'], batch['target_ids'])
        if args.mode != 'dense':
            loss = loss + args.lambda_write * out['write_gate'].mean()
            if args.route_supervision:
                loss = loss + args.route_supervision * F.binary_cross_entropy(out['write_gate'], route_target(batch, c, out['write_gate'].dtype))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.steps):
            print(f'[train_{args.mode}] step {step + 1}/{args.steps} loss={losses[-1]:.4f}', flush=True)
    return model.eval(), {'train_loss': sum(losses) / len(losses), 'train_ms_per_step': (time.perf_counter() - t0) * 1000 / args.steps}


def predict_rows(model, rows: list[dict], cfg, device, threshold: float | None):
    torch, _, _, _, _, _, _, route_target = import_torch_stack()
    predictions = []
    query_counts = []
    write_rates: list[float] = []
    total_tokens = 0
    eval_s = 0.0
    invalid_predictions = 0
    invalid_prediction_rows = 0
    route_tp = route_fp = route_fn = route_tn = 0
    route_exact_rows = 0
    with torch.no_grad():
        for idx, row in enumerate(rows):
            token_ids = text_to_token_ids(row['input'], cfg)
            total_tokens += len(token_ids)
            tok = torch.tensor([token_ids], dtype=torch.long, device=device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(tok, threshold)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            eval_s += time.perf_counter() - t0
            gate = out['write_gate']
            write_rates.append(float(gate.mean().item()))
            if threshold is not None:
                pred_route = gate >= threshold
                true_route = route_target({'token_ids': tok}, cfg, gate.dtype).bool()
                route_tp += int((pred_route & true_route).sum().item())
                route_fp += int((pred_route & ~true_route).sum().item())
                route_fn += int((~pred_route & true_route).sum().item())
                route_tn += int((~pred_route & ~true_route).sum().item())
                route_exact_rows += int(bool(torch.equal(pred_route, true_route)))
            pred_ids = out['all_query_logits'].argmax(-1).squeeze(0).tolist()
            pred_values = []
            invalid_prediction_ids = []
            for x in pred_ids:
                try:
                    pred_values.append(output_surface(int(x), cfg))
                except ValueError:
                    invalid_prediction_ids.append(int(x))
                    pred_values.append(f'__INVALID_TOKEN_{int(x)}__')
            pred_row = {'id': str(row.get('id', row.get('index', idx))), 'predictions': pred_values}
            if invalid_prediction_ids:
                pred_row['invalid_prediction_ids'] = invalid_prediction_ids
                invalid_predictions += len(invalid_prediction_ids)
                invalid_prediction_rows += 1
            predictions.append(pred_row)
            query_counts.append(len(pred_values))
    route_precision = route_tp / (route_tp + route_fp) if (route_tp + route_fp) else 0.0
    route_recall = route_tp / (route_tp + route_fn) if (route_tp + route_fn) else 0.0
    route_f1 = 2 * route_precision * route_recall / (route_precision + route_recall) if (route_precision + route_recall) else 0.0
    metrics = {
        'num_rows': len(rows),
        'total_tokens': total_tokens,
        'total_queries': sum(query_counts),
        'frozen_eval_s': eval_s,
        'frozen_eval_ms_per_row': eval_s * 1000 / len(rows) if rows else 0.0,
        'frozen_eval_tokens_per_s': total_tokens / eval_s if eval_s else 0.0,
        'mean_write_rate': sum(write_rates) / len(write_rates) if write_rates else 0.0,
        'invalid_predictions': invalid_predictions,
        'invalid_prediction_rows': invalid_prediction_rows,
        'invalid_prediction_rate': invalid_predictions / sum(query_counts) if query_counts and sum(query_counts) else 0.0,
        'ideal_write_rate': float((cfg.num_keys + cfg.overwrite_count) / cfg.seq_len),
        'thresholded_route': threshold is not None,
        'route_true_positives': route_tp,
        'route_false_positives': route_fp,
        'route_false_negatives': route_fn,
        'route_true_negatives': route_tn,
        'route_precision': route_precision,
        'route_recall': route_recall,
        'route_f1': route_f1,
        'route_exact_event_set_match': route_exact_rows / len(rows) if rows and threshold is not None else None,
        'note': 'Timing is dense Python recurrent forward plus router/write accounting on frozen JSONL; it is not an optimized sparse kernel speed claim. Route precision/recall uses parser labels only as an evaluation audit, not as training supervision.',
    }
    return predictions, query_counts, metrics


def run(args):
    torch, _, _, _, _, _, dev, _ = import_torch_stack()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in Path(args.dataset).read_text().splitlines() if line.strip()]
    if args.max_eval_rows is not None:
        rows = rows[:args.max_eval_rows]
    if not rows:
        raise ValueError('empty dataset after applying --max-eval-rows')
    base_cfg = cfg_from_row(rows[0], args, max(args.train_distractors + [int(rows[0]['config']['distractor_count'])]))
    device = dev(args.device)
    if args.require_cuda and device.type != 'cuda':
        raise RuntimeError('CUDA is required for this GPU-facing proof run; refusing to fall back to CPU.')
    pred_out = Path(args.predictions_out)
    write_run_state(pred_out, 'initialized', {'dataset': args.dataset, 'mode': args.mode, 'num_eval_rows': len(rows), 'device': str(device)})
    write_run_state(pred_out, f'training_{args.mode}', {'steps': args.steps, 'batch_size': args.batch_size})
    model, train_metrics = train_model(args, base_cfg, device)
    save_checkpoint(pred_out, model, train_metrics, args)
    write_run_state(pred_out, f'trained_{args.mode}', {'train_metrics': train_metrics})
    eval_cfg = cfg_from_row(rows[0], args)
    threshold = None if args.mode == 'dense' else args.hard_threshold
    predictions, query_counts, frozen_eval_metrics = predict_rows(model, rows, eval_cfg, device, threshold)

    pred_out.parent.mkdir(parents=True, exist_ok=True)
    with pred_out.open('w') as f:
        for idx, row in enumerate(predictions):
            f.write(json.dumps(row, sort_keys=True) + '\n')
            if args.eval_flush_every and ((idx + 1) % args.eval_flush_every == 0 or (idx + 1) == len(predictions)):
                f.flush()
    write_run_state(pred_out, f'predicted_{args.mode}', {'predictions_out': str(pred_out), 'num_prediction_rows': len(predictions)})
    report = evaluate_protocol(Path(args.dataset), pred_out)
    report['neural_run'] = {
        'mode': args.mode,
        'seed': args.seed,
        'steps': args.steps,
        'batch_size': args.batch_size,
        'train_distractors': args.train_distractors,
        'max_eval_rows': args.max_eval_rows,
        'route_supervision': args.route_supervision if args.mode != 'dense' else None,
        'lambda_write': args.lambda_write if args.mode != 'dense' else None,
        'hard_threshold': threshold,
        'train_metrics': train_metrics,
        'frozen_eval_metrics': frozen_eval_metrics,
        'query_count_min': min(query_counts),
        'query_count_max': max(query_counts),
    }
    if args.report_out:
        out = Path(args.report_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    write_run_state(pred_out, 'complete', {'report_out': args.report_out, 'model_score': report.get('model_score', {})})
    return report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, help='Use complete multi-query heldout JSONL, e.g. heldout_hard_4k.jsonl.')
    p.add_argument('--predictions-out', required=True)
    p.add_argument('--max-eval-rows', type=int, default=None, help='Optional tiny CUDA smoke limit; omit for paper-facing full frozen eval.')
    p.add_argument('--report-out')
    p.add_argument('--device', default='cuda')
    p.add_argument('--require-cuda', action=argparse.BooleanOptionalAction, default=True, help='Refuse silent CPU fallback for paper-facing proof runs.')
    p.add_argument('--mode', choices=['dense', 'calibrated_sparse'], default='calibrated_sparse')
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--train-distractors', nargs='+', type=int, default=[1007, 2031, 4079])
    p.add_argument('--filler-vocab', type=int, default=8192)
    p.add_argument('--value-distractor-frac', type=float, default=.5)
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--d-key', type=int, default=64)
    p.add_argument('--d-value', type=int, default=64)
    p.add_argument('--router-hidden', type=int, default=64)
    p.add_argument('--ffn-mult', type=int, default=4)
    p.add_argument('--alpha-mode', choices=['learned', 'identity'], default='learned')
    p.add_argument('--route-combine', choices=['router_only', 'router_beta', 'beta_only'], default='router_only')
    p.add_argument('--lambda-write', type=float, default=.08)
    p.add_argument('--route-supervision', type=float, default=.05, help='Use 0 for no parser labels; small values test weakened privileged routing.')
    p.add_argument('--hard-threshold', type=float, default=.1)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--progress-every', type=int, default=25, help='Print train progress every N steps to keep remote GPU runners observable.')
    p.add_argument('--eval-flush-every', type=int, default=16, help='Flush prediction JSONL every N rows after scoring to preserve artifacts.')
    p.add_argument('--save-checkpoint', action=argparse.BooleanOptionalAction, default=True, help='Persist a model checkpoint after training for disconnect recovery.')
    p.add_argument('--checkpoint-out', default=None, help='Optional checkpoint path; defaults next to predictions with .checkpoint.pt suffix.')
    p.add_argument('--hard-decoy-templates', action='store_true')
    return p


def main(argv: Iterable[str] | None = None) -> None:
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
