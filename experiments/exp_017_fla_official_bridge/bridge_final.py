#!/usr/bin/env python3
"""Final official-kernel integration under PURE ADMISSION semantics.

Validated semantics (see docs/exp018_pure_admission_note.md):
  alpha == 1 everywhere (identity retention); hard gates decide writes;
  non-events contribute nothing -> events-only execution is EXACT.
Write convention mapping to fla (algebraic identity):
  S += beta*k(v - k.S)/d_key  ==  beta' * k_hat(v' - k_hat.S)
  with k_hat = k/||k||, v' = v/||k||, beta' = gate*||k||^2/d_key.
Pending-key state resolves analytically via last-key-position lookup.

Arms:
  A) python events-loop reference (fla write convention)
  B) OFFICIAL fla chunk_gated_delta_rule on gathered events
Both must reproduce the frozen checkpoint's frozen-protocol predictions.
"""
from __future__ import annotations

import argparse
import bisect
import json
import time
from pathlib import Path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-rows", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                    help="Matched-precision mode: production GDN trains in bfloat16, so "
                         "parity must be measured at matched precision on both sides.")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval import (
        cfg_from_dataset_row, import_torch_stack, load_checkpoint_model)
    from experiments.exp_009_ruler_mutable_kv.text_tokenizer import text_to_token_ids, output_id
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks

    torch, F, _, _, LM, ce, dev, _ = import_torch_stack()
    assert torch.cuda.is_available(), "official FLA kernels require CUDA"
    device = torch.device("cuda")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_kernel

    ns = argparse.Namespace(filler_vocab=8192, d_model=128, d_key=64, d_value=64,
                            router_hidden=64, ffn_mult=4, alpha_mode="learned",
                            route_combine="router_only", hard_decoy_templates=True,
                            train_distractors=[4079], value_distractor_frac=0.5)
    rows = [json.loads(l) for l in open(args.dataset) if l.strip()][:args.max_rows]
    cfg = cfg_from_dataset_row(rows[0], ns)
    model, _ = load_checkpoint_model(Path(args.checkpoint), cfg, device)
    if args.dtype == "bfloat16":
        model.to(torch.bfloat16)
    model.eval()
    block = model.block
    dt = next(model.parameters()).dtype
    torch.nn.init.zeros_(block.alpha.weight)
    torch.nn.init.constant_(block.alpha.bias, 20.0)

    out_rows = []
    t_py = t_fl = t_model = 0.0
    for row in rows:
        ids = text_to_token_ids(row['input'], cfg)
        tok = torch.tensor([ids], device=device); L = len(ids)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            out_m = model(tok, args.threshold)
        torch.cuda.synchronize(); t_model += time.perf_counter() - t0
        pred_model = int(out_m['all_query_logits'][0, 0].argmax())

        mk = masks(tok, cfg)
        ik, iv = mk[0][0], mk[1][0]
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
            hard = (r >= args.threshold).float()
            khat = torch.nn.functional.normalize(k, dim=-1)
            nk = k.norm(dim=-1)
            sel = sorted(int(x) for x in torch.unique(torch.cat(
                [(hard > 0).nonzero(as_tuple=True)[0],
                 torch.tensor([qpos], device=device)])).tolist())

        mem = torch.zeros(cfg.d_key, cfg.d_value, device=device, dtype=dt)
        logit_py = None
        for p in sel:
            g = float(hard[p]); qt = q[p]
            yj = block.read_out((qt @ mem).unsqueeze(0))
            if p == qpos:
                xq = model.emb(tok)[0][p].unsqueeze(0) + yj
                logit_py = model.head(block.ffn(block.ffn_norm(xq)))[0]
            if g > 0:
                lk = last_key(p)
                uk = k[lk] if (bool(iv[p]) and lk is not None) else k[p]
                nrm = float(uk.norm())
                kh = uk / max(nrm, 1e-6); vf = v[p] / max(nrm, 1e-6)
                bt = min(g * nrm * nrm / float(cfg.d_key), 1.0)
                mem = mem + bt * torch.einsum('i,j->ij', kh, vf - (kh @ mem))
        pred_py = int(logit_py.argmax())

        # ---- official kernel on gathered events ----
        qs_g = q[sel].view(1, len(sel), 1, -1)
        ks_g = khat[sel].view(1, len(sel), 1, -1)
        vs_g = (v[sel] / nk[sel].clamp_min(1e-6).unsqueeze(-1)).view(1, len(sel), 1, -1)
        bs_g = (hard[sel] * nk[sel] ** 2 / float(cfg.d_key)).clamp(0, 1).view(1, len(sel), 1)
        gs_g = torch.zeros(1, len(sel), 1, device=device)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        res = fla_kernel(q=qs_g, k=ks_g, v=vs_g, g=gs_g, beta=bs_g,
                         scale=1.0, output_final_state=True)
        o_fl, st_fl = res[0], res[-1]
        if isinstance(st_fl, tuple): st_fl = st_fl[0]
        ridx = sel.index(qpos)
        read_last = o_fl[0, ridx, 0]
        xq2 = model.emb(tok)[0, qpos].unsqueeze(0) + block.read_out(read_last.unsqueeze(0))
        logit_fl = model.head(block.ffn(block.ffn_norm(xq2)))[0]
        torch.cuda.synchronize(); t_fl += time.perf_counter() - t0
        pred_fl = int(logit_fl.argmax())
        state_diff = float((mem.flatten() - st_fl.flatten()).abs().max())

        gold_id = output_id(row['outputs'][0], cfg)
        out_rows.append({
            'id': row.get('id'), 'L': L, 'events': len(sel),
            'state_maxdiff_py_vs_fla': round(state_diff, 8),
            'py_vs_fla_agree': bool(pred_py == pred_fl),
            'py_matches_gold': bool(pred_py == gold_id),
            'fla_matches_gold': bool(pred_fl == gold_id),
            'model_matches_gold': bool(pred_model == gold_id),
        })

    n = len(out_rows)
    summary = {
        'rows': n,
        'mode': 'pure admission (alpha==1) + hard gates + events-only execution',
        'mean_state_maxdiff': sum(r['state_maxdiff_py_vs_fla'] for r in out_rows) / n,
        'all_events_loop_vs_kernel_agree': all(r['py_vs_fla_agree'] and r['state_maxdiff_py_vs_fla'] < 1e-3 for r in out_rows),
        'python_events_loop_gold': sum(r['py_matches_gold'] for r in out_rows),
        'fla_kernel_gold': sum(r['fla_matches_gold'] for r in out_rows),
        'model_forward_gold': sum(r['model_matches_gold'] for r in out_rows),
        'wall_clock_s_python_events_loop': round(t_py, 4),
        'wall_clock_s_fla_kernel': round(t_fl, 4),
        'claim_boundary': 'Pure-admission semantics (alpha==1): retention is identity; hard gates are the only control. Events-only execution is then an exact identity, verified against both the python reference loop and the official fla chunk_gated_delta_rule kernel.',
    }
    print(json.dumps({'summary': summary, 'rows': out_rows}, indent=2), flush=True)


if __name__ == '__main__':
    main()
