#!/usr/bin/env python3
"""Execution-path audit: does events-only execution reproduce the frozen
protocol's model.forward predictions exactly on the locked 8k split?

The headline 8k numbers come from model.forward full-scan predictions. The
deployable fast path is events-only execution. This audit verifies both paths
produce identical predictions row-by-row on all 64 locked rows.
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--threshold", type=float, default=0.1)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval import (
        cfg_from_dataset_row, import_torch_stack, load_checkpoint_model)
    from experiments.exp_009_ruler_mutable_kv.text_tokenizer import text_to_token_ids, output_id
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks

    torch, F, _, _, LM, ce, dev, _ = import_torch_stack()
    assert torch.cuda.is_available(), "requires CUDA"
    device = torch.device("cuda")

    ns = argparse.Namespace(filler_vocab=8192, d_model=128, d_key=64, d_value=64,
                            router_hidden=64, ffn_mult=4, alpha_mode="learned",
                            route_combine="router_only", hard_decoy_templates=True,
                            train_distractors=[4079], value_distractor_frac=0.5,
                            router_token_features=True)
    rows = [json.loads(l) for l in open(args.dataset) if l.strip()]
    cfg = cfg_from_dataset_row(rows[0], ns)

    model, _ = load_checkpoint_model(Path(args.checkpoint), cfg, device)
    model.eval()
    block = model.block
    # PURE ADMISSION MODE (matches the published protocol runs)
    with torch.no_grad():
        torch.nn.init.zeros_(block.alpha.weight)
        torch.nn.init.constant_(block.alpha.bias, 20.0)

    agree = 0; flips = []
    t_full = t_events = 0.0
    import time
    for idx, row in enumerate(rows):
        ids = text_to_token_ids(row['input'], cfg)
        tok = torch.tensor([ids], device=device); L = len(ids)
        mk = masks(tok, cfg)
        iv = mk[1][0]; iq = mk[2][0]; ik = mk[0][0]
        qpos = int(iq.nonzero()[0, 0])
        keypos = torch.nonzero(mk[0]).flatten().tolist()
        def last_key(p):
            i = bisect.bisect_left(keypos, p) - 1
            return keypos[i] if i >= 0 else None

        # PATH A: production full scan (model.forward, thresholded)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            outA = model(tok, args.threshold)
        torch.cuda.synchronize(); t_full += time.perf_counter() - t0
        predA = int(outA['all_query_logits'][0, 0].argmax())

        # PATH B: events-only execution (verified semantics)
        with torch.no_grad():
            u_b = block.norm(model.emb(tok))
            ids_t = torch.tensor(ids, device=device)
            is_ctrl = ((ids_t >= cfg.the_id) & (ids_t < cfg.the_id + 13))
            tt = torch.stack([(~ik & ~iv & ~iq & ~is_ctrl).float(), ik.float(),
                              iv.float(), is_ctrl.float()], -1).unsqueeze(0)
            r = torch.sigmoid(block.router(torch.cat(
                [torch.zeros_like(u_b), u_b, tt], -1))).squeeze(-1)[0]
            hard = (r >= args.threshold).float()
            q = torch.tanh(block.q(u_b))[0]; k = torch.tanh(block.k(u_b))[0]
            v = torch.tanh(block.v(u_b))[0]
            khat = torch.nn.functional.normalize(k, dim=-1)
            nk = k.norm(dim=-1)
            mem = torch.zeros(cfg.d_key, cfg.d_value, device=device)
            logit = None
            sel = sorted(int(x) for x in torch.unique(torch.cat(
                [(hard > 0).nonzero(as_tuple=True)[0],
                 torch.tensor([qpos], device=device)])).tolist())
            emb_all = model.emb(tok)[0]
            for p in sel:
                qt = q[p]
                yj = block.read_out((qt @ mem).unsqueeze(0))
                if p == qpos:
                    xq = emb_all[p].unsqueeze(0) + yj
                    logit = model.head(block.ffn(block.ffn_norm(xq)))[0]
                g = float(hard[p])
                if g > 0:
                    lk = last_key(p)
                    uk = k[lk] if (bool(iv[p]) and lk is not None) else k[p]
                    nrm = float(uk.norm())
                    kh = uk / max(nrm, 1e-6); vf = v[p] / max(nrm, 1e-6)
                    bt = min(g * nrm * nrm / float(cfg.d_key), 1.0)
                    mem = mem + bt * torch.einsum('i,j->ij', kh, vf - (kh @ mem))
        predB = int(logit.argmax())
        torch.cuda.synchronize(); t_events += time.perf_counter() - t0

        gold = output_id(row['outputs'][0], cfg)
        row_ok = predA == predB
        agree += int(row_ok)
        if not row_ok:
            flips.append({'row': idx, 'predA_fullscan': predA,
                          'predB_eventsonly': predB,
                          'gold': gold_id_val(gold, cfg)})
    def gold_id_val(gid, cfg_): return gid

    print(json.dumps({
        'rows': len(rows),
        'paths_agree_rows': agree,
        'flips': flips[:10],
        't_fullscan_s': round(t_full, 2),
        't_eventsonly_s': round(t_events, 2),
    }, indent=2))


def gold_id_val(gold_tensor_id, cfg_):
    return gold_tensor_id


if __name__ == '__main__':
    main()
