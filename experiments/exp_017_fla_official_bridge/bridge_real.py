#!/usr/bin/env python3
"""Integration proof: OFFICIAL FLA kernel reproduces the trained model's
sparse execution exactly on real activations.

For each frozen-protocol row:
  1. run the python-loop model (thresholded sparse writes) -> query logits;
  2. recompute the same per-position q/k/v/log-alpha/gates from model weights
     and feed the OFFICIAL chunk_gated_delta_rule kernel over the full
     sequence with beta=hard gates -> read the query position through the
     same read_out/head -> official-kernel logits;
  3. compare (integration exactness), and additionally report the
     routed-subsequence approximation error (skipped decay between events).

Also times both fla arms at real sparsity.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-rows", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--train-distractors", type=int, nargs="+", default=[47, 111, 239, 495, 1007, 2031, 4079])
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval import (
        cfg_from_dataset_row, import_torch_stack, load_checkpoint_model)
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks
    from experiments.exp_009_ruler_mutable_kv.text_tokenizer import text_to_token_ids

    torch, F, _, _, LM, ce, dev, _ = import_torch_stack()
    assert torch.cuda.is_available(), "official FLA triton kernels require CUDA"
    device = torch.device("cuda")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_kernel

    rows = [json.loads(l) for l in open(args.dataset) if l.strip()][:args.max_rows]
    base_cfg = cfg_from_dataset_row(rows[0], argparse.Namespace(
        filler_vocab=8192, d_model=128, d_key=64, d_value=64, router_hidden=64,
        ffn_mult=4, alpha_mode="learned", route_combine="router_only",
        hard_decoy_templates=True, train_distractors=args.train_distractors,
        value_distractor_frac=0.5),
        max(args.train_distractors + [int(rows[0]['config']['distractor_count'])]))
    eval_cfg = cfg_from_dataset_row(rows[0], argparse.Namespace(
        filler_vocab=8192, d_model=128, d_key=64, d_value=64, router_hidden=64,
        ffn_mult=4, alpha_mode="learned", route_combine="router_only",
        hard_decoy_templates=True, train_distractors=args.train_distractors,
        value_distractor_frac=0.5))
    model, ckpt = load_checkpoint_model(Path(args.checkpoint), base_cfg, device)
    model.eval()
    block = model.block

    out_rows = []
    t_fladense = t_flarouted = t_python = 0.0
    for row in rows:
        ids = text_to_token_ids(row['input'], eval_cfg)
        tok = torch.tensor([ids], device=device)
        B, L = 1, len(ids)

        # ---- python-loop reference (the frozen protocol semantics) ----
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            out_py = model(tok, args.threshold)
        torch.cuda.synchronize(); t_python += time.perf_counter() - t0
        py_logits = out_py['all_query_logits'][0, 0]  # total_queries == 1

        # ---- recompute per-position tensors exactly as the fast kernel does ----
        with torch.no_grad():
            u = block.norm(model.emb(tok))
            q = torch.tanh(block.q(u)); k = torch.tanh(block.k(u)); v = torch.tanh(block.v(u))
            alpha = torch.sigmoid(block.alpha(u))            # [B,L,DK] per-channel decay
            beta_pre = torch.sigmoid(block.beta(u))
            prevu = torch.zeros_like(u); prevu[:, 1:] = u[:, :-1]
            r = torch.sigmoid(block.router(torch.cat([prevu, u], -1))).squeeze(-1)
            G = r if eval_cfg.route_combine == 'router_only' else r * beta_pre.mean(-1)
            hard = (G >= args.threshold).float()             # [B,L] thresholded writes
            qpos = int(torch.nonzero(masks(tok, eval_cfg)[2])[0, 1])

            # ---- official kernel, gated dense (writes only at hard gates) ----
            qk = q.unsqueeze(2); kk = k.unsqueeze(2); vk = v.unsqueeze(2)
            g_log = torch.log(alpha.clamp_min(1e-6)).unsqueeze(2)      # [B,L,1,DK]
            b_hard = hard.unsqueeze(2)                                  # [B,L,1]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            res_d = fla_kernel(q=qk, k=kk, v=vk, g=g_log, beta=b_hard, output_final_state=True)
            torch.cuda.synchronize(); t_fladense += time.perf_counter() - t0
            o_d, st_d = res_d[0], res_d[-1]
            if isinstance(st_d, tuple): st_d = st_d[0]
            # read query position: o[t] = q_t . S_{t-1}; our model reads S at query too
            read_q = o_d[0, qpos, 0]                                    # [DV]
            fla_logits = model.head(block.read_out(read_q.unsqueeze(0)))[0]

            # ---- routed subsequence (events + query), same betas ----
            sel = torch.unique(torch.cat([(hard[0] > 0).nonzero(as_tuple=True)[0],
                                          torch.tensor([qpos], device=device)]))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            res_r = fla_kernel(q=qk[:, sel], k=kk[:, sel], v=vk[:, sel],
                               g=g_log[:, sel], beta=b_hard[:, sel], output_final_state=True)
            torch.cuda.synchronize(); t_flarouted += time.perf_counter() - t0
            o_r, st_r = res_r[0], res_r[-1]
            if isinstance(st_r, tuple): st_r = st_r[0]
            read_rq = o_r[0, -1, 0]
            fla_logits_routed = model.head(block.read_out(read_rq.unsqueeze(0)))[0]
            sel_rate = float(len(sel)) / L

        d_int = (fla_logits - py_logits).abs().max().item()
        agree_int = int(fla_logits.argmax() == py_logits.argmax()) and d_int < 1e-3
        d_state = (st_d.float() - st_r.float()).abs().max().item()
        agree_routed = int(fla_logits_routed.argmax() == py_logits.argmax())
        gold = row['outputs'][0]
        from experiments.exp_009_ruler_mutable_kv.text_tokenizer import output_id
        gold_id = output_id(gold, eval_cfg)
        out_rows.append({
            'id': row.get('id'), 'L': L,
            'official_vs_python_logit_maxdiff': round(d_int, 6),
            'official_matches_python': bool(agree_int),
            'official_pred_surface_ok': bool(fla_logits.argmax().item() == gold_id),
            'python_pred_surface_ok': bool(py_logits.argmax().item() == gold_id),
            'routed_subseq_state_maxdiff_vs_gated_dense': round(d_state, 4),
            'routed_subseq_matches_python_pred': bool(agree_routed),
            'selected_fraction': round(sel_rate, 5),
        })

    n = len(out_rows)
    summary = {
        'rows': n,
        'official_kernel_matches_python_all_rows': all(r['official_matches_python'] for r in out_rows),
        'mean_official_vs_python_logit_maxdiff': sum(r['official_vs_python_logit_maxdiff'] for r in out_rows) / n,
        'official_pred_agrees_gold_rows': sum(r['official_pred_surface_ok'] for r in out_rows),
        'python_pred_agrees_gold_rows': sum(r['python_pred_surface_ok'] for r in out_rows),
        'mean_routed_subseq_state_maxdiff': sum(r['routed_subseq_state_maxdiff_vs_gated_dense'] for r in out_rows) / n,
        'routed_subseq_pred_agrees_python_rows': sum(r['routed_subseq_matches_python_pred'] for r in out_rows),
        'wall_clock_s_python_loop': round(t_python, 4),
        'wall_clock_s_fla_gated_dense': round(t_fladense, 4),
        'wall_clock_s_fla_routed_subseq': round(t_flarouted, 4),
        'claim_boundary': 'Official fla chunk_gated_delta_rule vs python-loop reference on real trained activations, thresholded sparse semantics (decay everywhere, writes at hard gates). Routed subsequence skips inter-event decay and is reported as approximation error.',
    }
    print(json.dumps({'summary': summary, 'rows': out_rows}, indent=2), flush=True)


if __name__ == '__main__':
    main()
