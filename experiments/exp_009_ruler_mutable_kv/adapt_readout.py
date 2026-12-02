#!/usr/bin/env python3
"""Readout adaptation: freeze router+memory machinery, fine-tune the readout
path (block.read_out + ffn + head) on a DISJOINT official-template train split,
then evaluate on the locked eval split. Router/write semantics frozen.

Tests the EXP-021 diagnosis that 16k zero-shot degradation localizes to value
readout generalization rather than admission.
"""
from __future__ import annotations

import argparse
import bisect
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--eval-split", required=True)
    ap.add_argument("--max-train-rows", type=int, default=48)
    ap.add_argument("--train-steps", type=int, default=150)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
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
                            train_distractors=[4079], value_distractor_frac=0.5)
    def load_rows(p):
        return [json.loads(l) for l in open(p) if l.strip()]
    train_rows = load_rows(args.train_split)[:args.max_train_rows]
    eval_rows = load_rows(args.eval_split)
    cfg = cfg_from_dataset_row(eval_rows[0], ns)

    model, _ = load_checkpoint_model(Path(args.checkpoint), cfg, device)
    model.to(device); model.eval()
    block = model.block
    # PURE ADMISSION MODE: alpha == 1
    with torch.no_grad():
        torch.nn.init.zeros_(block.alpha.weight)
        torch.nn.init.constant_(block.alpha.bias, 20.0)

    # freeze all; unfreeze readout path only
    readout_names = {n for n, _ in model.named_parameters()
                     if ('read_out' in n or 'head' in n or 'ffn' in n)}
    for n, p in model.named_parameters():
        p.requires_grad_(n in readout_names)
    readout_params = [p for n, p in model.named_parameters() if p.requires_grad]
    print(f"readout params trainable: {sum(p.numel() for p in readout_params)}")
    opt = torch.optim.AdamW(readout_params, lr=args.lr)

    _exact_src_loaded = {}

    def events_forward(ids_list):
        """Verbatim production Block.forward (source-executed) -> query logits."""
        if 'fn' not in _exact_src_loaded:
            import torch.nn as nn
            full_src = (Path(__file__).resolve().parent / 'train_eval.py').read_text()
            sig = 'def forward(self,x,tok,thr=None,gate_override=None):'
            i = full_src.find(sig)
            j1 = full_src.find('\n    def ', i + 10)
            j2 = full_src.find('\nclass ', i + 10)
            j = min(x for x in (j1, j2) if x != -1)
            body = 'def exact_forward(self,x,tok,thr=None,gate_override=None):' + full_src[i+len(sig):j]
            body = body.replace('self.g_pre = G', 'pass')
            gns = {'torch': torch, 'nn': torch.nn, 'F': torch.nn.functional}
            exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n'
                 'from experiments.exp_009_ruler_mutable_kv.train_eval import masks\n' + body, gns)
            _exact_src_loaded['fn'] = gns['exact_forward']
        tok = torch.tensor([ids_list], device=device)
        with torch.no_grad() if _no_grad_flag[0] else torch.enable_grad():
            xr, gr = _exact_src_loaded['fn'](block, model.emb(tok), tok, thr_val, None)
        qpos = int(masks(tok, cfg)[2].nonzero()[0, 1])
        return model.head(block.ffn(block.ffn_norm(xr[0, qpos].unsqueeze(0))))[0]

    _no_grad_flag = [False]
    thr_val = args.threshold
    ids_t = None  # placeholder to avoid NameError in events_forward

    def evaluate(split_rows):
        ok = 0; n = 0
        with torch.no_grad():
            for row in split_rows:
                ids = text_to_token_ids(row['input'], cfg)
                logit = events_forward(ids)
                ok += int(int(logit.argmax()) == output_id(row['outputs'][0], cfg)); n += 1
        return ok / n

    acc_pre = evaluate(eval_rows)
    print(f"pre-adaptation locked-eval acc: {acc_pre:.4f}", flush=True)

    t0 = time.time()
    for step in range(args.train_steps):
        row = train_rows[step % len(train_rows)]
        ids = text_to_token_ids(row['input'], cfg)
        logit = events_forward(ids)
        gold = output_id(row['outputs'][0], cfg)
        loss = F.cross_entropy(logit.unsqueeze(0), torch.tensor([gold], device=device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 25 == 0:
            print(f"[adapt {step+1}/{args.train_steps}] loss={float(loss):.4f}", flush=True)
    print(f"adaptation wall clock: {time.time()-t0:.1f}s")

    acc_post = evaluate(eval_rows)
    print(json.dumps({
        "pre_adaptation_acc": round(acc_pre, 4),
        "post_adaptation_acc": round(acc_post, 4),
        "train_steps": args.train_steps,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "claim_boundary": "Readout-only adaptation on a disjoint official-template train split (different seed); router and write semantics frozen throughout.",
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
