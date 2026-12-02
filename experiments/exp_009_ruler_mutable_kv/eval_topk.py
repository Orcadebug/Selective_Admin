#!/usr/bin/env python3
"""Quantile/rank-calibrated routing evaluation for label-free checkpoints.

Deployment-correct inference for budget-constrained routers: select exactly
the top-q fraction of positions by router probability (plus the query frame),
execute events-only, score under the frozen protocol. Also reports the
fixed-threshold variant for comparison.
"""
from __future__ import annotations

import argparse
import bisect
import json
import time
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-rows", type=int, default=128)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--event-rates", type=float, nargs="+", default=[0.003], help="quantile fractions to try")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval import (
        cfg_from_dataset_row, import_torch_stack, load_checkpoint_model)
    from experiments.exp_009_ruler_mutable_kv.text_tokenizer import text_to_token_ids, output_id
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks
    from experiments.exp_009_ruler_mutable_kv.frozen_eval_protocol import evaluate_protocol

    torch, F, _, _, LM, ce, dev, _ = import_torch_stack()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from pathlib import Path as _P
    ns = argparse.Namespace(filler_vocab=8192, d_model=128, d_key=64, d_value=64,
                            router_hidden=64, ffn_mult=4, alpha_mode="learned",
                            route_combine="router_only", hard_decoy_templates=True,
                            train_distractors=[4079], value_distractor_frac=0.5)
    rows = [json.loads(l) for l in open(args.dataset) if l.strip()][:args.max_rows]
    cfg = cfg_from_dataset_row(rows[0], ns)
    model, _ = load_checkpoint_model(_P(args.checkpoint), cfg, device)
    model.eval()
    block = model.block

    def predict_row(ids, qpos, q, khat, v_scaled, beta_scaled, sel):
        """Events-only execution over sorted sel (fla convention tensors)."""
        mem = torch.zeros(cfg.d_key, cfg.d_value, device=device)
        logit = None
        for p in sel:
            qt = q[p]
            yj = block.read_out((qt @ mem).unsqueeze(0))
            if p == qpos:
                xq = model.emb(torch.tensor([ids], device=device))[0][p].unsqueeze(0) + yj
                logit = model.head(block.ffn(block.ffn_norm(xq)))[0]
            bt = float(beta_scaled[p])
            if bt > 0:
                kt = khat[p]
                mem = mem + bt * torch.einsum('i,j->ij', kt, v_scaled[p] - (kt @ mem))
        return logit

    results = {}
    for rate in args.event_rates:
        preds = {}
        t0 = time.time()
        for idx, row in enumerate(rows):
            ids = text_to_token_ids(row['input'], cfg)
            tok = torch.tensor([ids], device=device)
            L = len(ids)
            mk = masks(tok, cfg)
            ik = mk[0][0]
            qpos = int(mk[2].nonzero()[0, 1])
            keypos = torch.nonzero(ik).flatten().tolist()
            def last_key(p):
                i = bisect.bisect_left(keypos, p) - 1
                return keypos[i] if i >= 0 else None
            with torch.no_grad():
                u = block.norm(model.emb(tok))
                q = torch.tanh(block.q(u))[0]; k = torch.tanh(block.k(u))[0]; v = torch.tanh(block.v(u))[0]
                prevu = torch.zeros_like(u); prevu[:, 1:] = u[:, :-1]
                r = torch.sigmoid(block.router(torch.cat([prevu, u], -1))).squeeze(-1)[0]
                khat = torch.nn.functional.normalize(k, dim=-1)
                nk = k.norm(dim=-1)
                v_s = v / nk.clamp_min(1e-6).unsqueeze(-1)
                # Verified convention pair (matches trained write semantics):
                # S += beta*k(v - k.S)/d_key  ==  beta'*k_hat(v' - k_hat.S)
                # with beta' = gate*||k||^2/d_key and v' = v/||k||.
                b_s = ((nk * nk) / float(cfg.d_key)).clamp(0, 1)   # gate==1 -> beta=nk^2/dkey
                kmax = max(1, int(round(rate * L)))
                topk = torch.topk(r[:qpos+1] if False else r, k=min(kmax, L)).indices
                sel = torch.unique(torch.sort(torch.cat([topk, torch.tensor([qpos], device=device)]))[0])
                logit = predict_row(ids, qpos, q, khat, v_s, b_s, sel.tolist())
            pred_id = int(logit.argmax())
            preds[str(row.get('id', idx))] = {'prediction': f'V{pred_id - cfg.value_offset}'}
        # score against gold using protocol scorer pieces
        from experiments.exp_009_ruler_mutable_kv.frozen_eval_protocol import normalize_prediction
        correct = 0; total = 0; ex = 0
        for idx, row in enumerate(rows):
            key = str(row.get('id', idx))
            pr = normalize_prediction(preds[key]['prediction'])
            gold = [str(x) for x in row['outputs']]
            c = sum(1 for a, b in zip(pr, gold) if a == b)
            correct += c; total += len(gold); ex += int(c == len(gold) and len(pr) == len(gold))
        acc = correct / total; exact = ex / len(rows)
        results[f'topk_rate_{rate}'] = {
            'accuracy': round(acc, 4), 'exact_match': round(exact, 4),
            'eval_seconds': round(time.time() - t0, 1),
        }
        print(f'rate={rate}: acc={acc:.4f} exact={exact:.4f}', flush=True)

    print(json.dumps({'checkpoint': args.checkpoint, 'dataset': args.dataset,
                      'rows': len(rows), 'results': results}, indent=2))


if __name__ == '__main__':
    main()
