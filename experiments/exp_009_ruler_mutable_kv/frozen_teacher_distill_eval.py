from __future__ import annotations

"""Teacher-distilled EXP-009 model evaluated through the frozen JSONL protocol.

This is the cheapest GPU-facing path for weakening privileged routing without
changing the task.  A calibrated teacher may use parser route targets, but the
student receives **no parser-derived route_target loss**: it learns task loss +
write penalty + teacher gate distillation, then is scored on the frozen heldout
JSONL with ``exp009_ruler_style_frozen_v1``.

The key paper-facing comparison is:

1. teacher_calibrated_frozen: sanity upper bound for the trained route teacher;
2. student_teacher_distilled_frozen: weaker-route result (no parser labels);
3. optional task_write_frozen: no parser labels and no teacher, negative control.

Small decisive GPU command:

python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval \
  --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl \
  --out-dir gpu/results/EXP-009-frozen-teacher-distill \
  --teacher-steps 600 --student-steps 600 --batch-size 4 \
  --train-distractors 1007 2031 4079 \
  --teacher-route-supervision 0.05 --distill-weight 0.2 \
  --hard-decoy-templates --include-task-write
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


def weak_candidate_route_target(batch, c, dtype):
    """Noisy visible-label route target: mark all KEY/VALUE mention values.

    Unlike parser ``route_target``, this does not know whether the relation word
    is the true write operator (IS) or a decoy operator (MIGHT/NOT/SAYS) and it
    also marks MENTIONED...WITH VALUE decoys. It is therefore a weak candidate
    label, not privileged true-write supervision.
    """
    torch, *_ = import_torch_stack()
    tok = batch['token_ids']
    prev = torch.roll(tok, 1, 1)
    prev2 = torch.roll(tok, 2, 1)
    prev3 = torch.roll(tok, 3, 1)
    prev4 = torch.roll(tok, 4, 1)
    prev5 = torch.roll(tok, 5, 1)
    prev6 = torch.roll(tok, 6, 1)
    is_value_token = (tok >= c.value_offset) & (tok < c.value_offset + c.value_vocab)
    is_key_token_2 = (prev2 >= c.key_offset) & (prev2 < c.key_offset + c.num_keys)
    canonical_key_value_mention = (
        is_value_token
        & ((prev == c.is_id) | (prev == c.might_id) | (prev == c.not_id) | (prev == c.says_id))
        & is_key_token_2
        & (prev3 == c.key_word_id)
        & (prev4 == c.of_id)
        & (prev5 == c.value_word_id)
        & (prev6 == c.the_id)
    )
    mentioned_with_value = (
        is_value_token
        & (prev == c.of_id)
        & (prev2 == c.value_word_id)
        & (prev3 == c.with_id)
        & ((prev4 >= c.key_offset) & (prev4 < c.key_offset + c.num_keys))
        & (prev5 == c.key_word_id)
        & (prev6 == c.mentioned_id)
    )
    return (canonical_key_value_mention | mentioned_with_value).to(dtype)


def cfg_from_dataset_row(row: dict, args, num_distractors: int | None = None):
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
        query_after_overwrites=bool(rcfg.get('query_after_overwrites', True)),
        hard_decoy_templates=bool(rcfg.get('hard_decoy_templates', args.hard_decoy_templates)),
        d_model=args.d_model,
        d_key=args.d_key,
        d_value=args.d_value,
        router_hidden=args.router_hidden,
        ffn_mult=args.ffn_mult,
        alpha_mode=args.alpha_mode,
        route_combine=args.route_combine,
        router_token_features=getattr(args, 'router_token_features', False),
    )


def cfg_with_distractors(base_cfg, nd: int):
    _, _, Config, *_ = import_torch_stack()
    return Config(
        base_cfg.num_keys, base_cfg.num_queries, nd, base_cfg.filler_vocab, base_cfg.value_vocab,
        base_cfg.decoy_count, base_cfg.overwrite_count, base_cfg.query_after_overwrites,
        base_cfg.hard_decoy_templates, base_cfg.d_model, base_cfg.d_key, base_cfg.d_value,
        base_cfg.router_hidden, base_cfg.ffn_mult, base_cfg.alpha_mode, base_cfg.route_combine,
        router_token_features=getattr(base_cfg, 'router_token_features', False),
    )


def make_gens(args, base_cfg):
    _, _, _, Gen, *_ = import_torch_stack()
    return {nd: Gen(cfg_with_distractors(base_cfg, nd), args.seed + nd, args.value_distractor_frac) for nd in args.train_distractors}


def write_run_state(out_dir: Path, stage: str, payload: dict) -> None:
    """Persist small JSON state so interrupted remote runs leave breadcrumbs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {'stage': stage, 'time_unix': time.time(), **payload}
    tmp = out_dir / 'run_state.json.tmp'
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + '\n')
    tmp.replace(out_dir / 'run_state.json')


def save_checkpoint(out_dir: Path, name: str, model, train_metrics: dict, args) -> None:
    """Save small model checkpoints by default for Colab/Kaggle disconnect recovery."""
    if not args.save_checkpoints:
        return
    torch, *_ = import_torch_stack()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{name}_checkpoint.pt'
    torch.save(
        {
            'name': name,
            'state_dict': model.state_dict(),
            'train_metrics': train_metrics,
            'seed': args.seed,
            'teacher_steps': args.teacher_steps,
            'student_steps': args.student_steps,
            'train_distractors': args.train_distractors,
            'teacher_route_supervision': args.teacher_route_supervision,
            'teacher_label_source': args.teacher_label_source,
            'distill_weight': args.distill_weight,
        },
        path,
    )


def load_checkpoint_model(checkpoint_path: Path, base_cfg, device):
    """Load a saved EXP-009 checkpoint for scoring-only recovery."""
    torch, _, _, _, LM, *_ = import_torch_stack()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), checkpoint


def train_teacher(args, base_cfg, device):
    torch, F, _, _, LM, ce, _, route_target = import_torch_stack()
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(args.teacher_steps):
        nd = random.choice(args.train_distractors)
        c = gens[nd].cfg
        batch = gens[nd].sample_batch(args.batch_size, device)
        out = model(batch['token_ids'])
        loss = ce(out['all_query_logits'], batch['target_ids']) + args.lambda_write * out['write_gate'].mean()
        if args.teacher_route_supervision and args.teacher_label_source != 'none':
            if args.teacher_label_source == 'parser':
                target = route_target(batch, c, out['write_gate'].dtype)
            elif args.teacher_label_source == 'weak_candidates':
                target = weak_candidate_route_target(batch, c, out['write_gate'].dtype)
            else:  # defensive: argparse choices should make this unreachable.
                raise ValueError(f'unknown teacher_label_source={args.teacher_label_source!r}')
            loss = loss + args.teacher_route_supervision * F.binary_cross_entropy(out['write_gate'], target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.teacher_steps):
            print(f'[train_teacher] step {step + 1}/{args.teacher_steps} loss={losses[-1]:.4f}', flush=True)
    return model.eval(), {'loss': sum(losses) / len(losses), 'ms_per_step': (time.perf_counter() - t0) * 1000 / args.teacher_steps}


def train_student(args, base_cfg, device, teacher):
    torch, F, _, _, LM, ce, _, _ = import_torch_stack()
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(args.student_steps):
        nd = random.choice(args.train_distractors)
        batch = gens[nd].sample_batch(args.batch_size, device)
        with torch.no_grad():
            teacher_gate = teacher(batch['token_ids'])['write_gate'].clamp(1e-4, 1 - 1e-4)
            if args.teacher_hard:
                teacher_gate = (teacher_gate >= args.teacher_threshold).to(teacher_gate.dtype)
        out = model(batch['token_ids'])
        # No route_target here: this is the intended weakened-privilege route.
        loss = ce(out['all_query_logits'], batch['target_ids'])
        loss = loss + args.lambda_write * out['write_gate'].mean()
        loss = loss + args.distill_weight * F.binary_cross_entropy(out['write_gate'], teacher_gate)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.student_steps):
            print(f'[train_student] step {step + 1}/{args.student_steps} loss={losses[-1]:.4f}', flush=True)
    return model.eval(), {'loss': sum(losses) / len(losses), 'ms_per_step': (time.perf_counter() - t0) * 1000 / args.student_steps}


def train_task_write(args, base_cfg, device):
    torch, _, _, _, LM, ce, _, _ = import_torch_stack()
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(args.student_steps):
        nd = random.choice(args.train_distractors)
        batch = gens[nd].sample_batch(args.batch_size, device)
        out = model(batch['token_ids'])
        # No parser and no teacher: task + write pressure negative control.
        loss = ce(out['all_query_logits'], batch['target_ids']) + args.lambda_write * out['write_gate'].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.student_steps):
            print(f'[train_task_write] step {step + 1}/{args.student_steps} loss={losses[-1]:.4f}', flush=True)
    return model.eval(), {'loss': sum(losses) / len(losses), 'ms_per_step': (time.perf_counter() - t0) * 1000 / args.student_steps}


def train_self_routing(args, base_cfg, device):
    """Label-free route discovery attempt.

    No parser route_target, no teacher, no weak-candidate labels anywhere.
    The only pressures are the task cross-entropy and an annealed global
    write-budget term that pulls the mean gate toward the ideal event rate.
    Unlike the constant-pressure task+write control, the budget term is
    symmetric: collapsing gates below the event rate is penalized too, so
    task-protected writes can survive the annealing.
    """
    torch, F, _, _, LM, ce, _, _ = import_torch_stack()
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    max_nd = max(args.train_distractors + [int(base_cfg.num_distractors)])
    ideal = (base_cfg.num_keys + base_cfg.overwrite_count) / float(cfg_with_distractors(base_cfg, max_nd).seq_len)
    target_final = args.self_route_target_rate if args.self_route_target_rate else min(1.0, 1.5 * ideal)
    losses: list[float] = []
    gate_means: list[float] = []
    targets: list[float] = []
    t0 = time.perf_counter()
    for step in range(args.student_steps):
        progress = step / max(1, args.student_steps - 1)
        target = 1.0 - (1.0 - target_final) * progress
        weight = args.lambda_write * (0.2 + 2.8 * progress)
        nd = random.choice(args.train_distractors)
        batch = gens[nd].sample_batch(args.batch_size, device)
        out = model(batch['token_ids'])
        gate_mean = out['write_gate'].mean()
        loss = ce(out['all_query_logits'], batch['target_ids']) + weight * (gate_mean - target) ** 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        gate_means.append(float(gate_mean.item()))
        targets.append(target)
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.student_steps):
            print(f'[train_self_routing] step {step + 1}/{args.student_steps} loss={losses[-1]:.4f} '
                  f'gate_mean={gate_means[-1]:.4f} target={target:.4f}', flush=True)
    metrics = {
        'loss': sum(losses) / len(losses),
        'ms_per_step': (time.perf_counter() - t0) * 1000 / args.student_steps,
        'final_gate_mean': gate_means[-1] if gate_means else None,
        'final_budget_target': targets[-1] if targets else None,
        'supervision': 'none',
    }
    return model.eval(), metrics


def train_self_routing_v2(args, base_cfg, device):
    """Counterfactual admission credit: label-free routing via forced-gate probes.

    Three forwards per step, all supervision derived ONLY from task targets:
      1. free pass        -> ce_free (normal training signal)
      2. probe forced g=0 -> ce_0
      3. probe forced g=1 -> ce_1
    advantage = ce_0 - ce_1 (>0 means writing at the probed position helps).
    The router is regressed toward sigmoid(advantage/tau) at the probed
    position, plus an annealed symmetric budget term. No parser route_target,
    no teacher gates, no weak-candidate labels anywhere.
    """
    torch, F, _, _, LM, ce, _, _ = import_torch_stack()
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    max_nd = max(args.train_distractors + [int(base_cfg.num_distractors)])
    ideal = (base_cfg.num_keys + base_cfg.overwrite_count) / float(cfg_with_distractors(base_cfg, max_nd).seq_len)
    target_final = args.self_route_target_rate if args.self_route_target_rate else min(1.0, 1.5 * ideal)

    losses, gate_means, targets, advs = [], [], [], []
    t0 = time.perf_counter()
    for step in range(args.student_steps):
        progress = step / max(1, args.student_steps - 1)
        target = 1.0 - (1.0 - target_final) * progress
        weight = args.lambda_write * (0.2 + 2.8 * progress)
        nd = random.choice(args.train_distractors)
        c = gens[nd].cfg
        batch = gens[nd].sample_batch(args.batch_size, device)
        tok_ids = batch['token_ids']
        is_key, is_value, is_query = masks(tok_ids, c)
        writable = (~is_query)[0].nonzero(as_tuple=True)[0]
        if writable.numel() == 0:
            continue
        probe = int(writable[random.randrange(writable.numel())])

        out_free = model(tok_ids)
        ce_free = ce(out_free['all_query_logits'], batch['target_ids'])
        gate_probe = out_free['write_gate'][0, probe]

        out_0 = model(tok_ids, gate_override=(probe, 0.0))
        ce_0 = ce(out_0['all_query_logits'], batch['target_ids'])
        out_1 = model(tok_ids, gate_override=(probe, 1.0))
        ce_1 = ce(out_1['all_query_logits'], batch['target_ids'])

        advantage = (ce_0 - ce_1).detach()
        # Significance gate: when the counterfactual is uninformative
        # (adv ~ 0, typical before memory is used), regression toward 0.5
        # would recreate the uniformity trap; skip it instead.
        significant = abs(float(advantage.item())) > args.credit_min_adv
        tau = max(1e-3, 0.05 * float(abs(advs[-1])) if advs else 0.05)
        router_target = torch.sigmoid(advantage / args.credit_tau).detach()
        if significant:
            loss_router = F.binary_cross_entropy(gate_probe.clamp(1e-4, 1 - 1e-4), router_target)
        else:
            loss_router = torch.zeros((), device=device)

        gate_mean = out_free['write_gate'].mean()
        loss = ce_free + weight * (gate_mean - target) ** 2 + args.credit_weight * loss_router + 0.5 * (ce_0 + ce_1)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        gate_means.append(float(gate_mean.item()))
        targets.append(target)
        advs.append(float(advantage.item()))
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.student_steps):
            print(f'[train_self_routing_v2] step {step+1}/{args.student_steps} loss={losses[-1]:.4f} '
                  f'gate_mean={gate_means[-1]:.4f} adv={advs[-1]:+.4f}', flush=True)
    metrics = {
        'loss': sum(losses)/len(losses), 'ms_per_step': (time.perf_counter()-t0)*1000/max(1,args.student_steps),
        'final_gate_mean': gate_means[-1] if gate_means else None,
        'final_budget_target': targets[-1] if targets else None,
        'mean_abs_advantage_last50': sum(abs(a) for a in advs[-50:])/max(1,len(advs[-50:])),
        'supervision': 'none_counterfactual',
    }
    return model.eval(), metrics


def train_gradrank(args, base_cfg, device):
    """Gradient-rank self-distillation: label-free routing from task-loss sensitivities.

    One free forward + one autograd.grad(ce, g_pre) per step yields the
    per-position sensitivity of task loss to every gate simultaneously.
    Within-sequence ranks (scale-free) become regression targets for the
    router after a warm phase that lets the reader become competent first.
    No parser/teacher/weak-candidate labels anywhere.
    """
    torch, F, _, _, LM, ce, _, _ = import_torch_stack()
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    max_nd = max(args.train_distractors + [int(base_cfg.num_distractors)])
    ideal = (base_cfg.num_keys + base_cfg.overwrite_count) / float(cfg_with_distractors(base_cfg, max_nd).seq_len)
    target_final = args.self_route_target_rate if args.self_route_target_rate else min(1.0, 1.5 * ideal)
    warm = int(args.gradrank_warm_frac * args.student_steps)

    losses, gate_means, targets = [], [], []
    rank_w_ramp = []
    t0 = time.perf_counter()
    for step in range(args.student_steps):
        progress = step / max(1, args.student_steps - 1)
        target = 1.0 - (1.0 - target_final) * progress
        weight = args.lambda_write * (0.2 + 2.8 * progress)
        nd = random.choice(args.train_distractors)
        batch = gens[nd].sample_batch(args.batch_size, device)
        tok_ids = batch['token_ids']

        out = model(tok_ids)
        ce_task = ce(out['all_query_logits'], batch['target_ids'])
        gate_mean = model.block.g_pre.mean()
        loss = ce_task + weight * (gate_mean - target) ** 2

        loss_rank_val = 0.0
        if step >= warm:
            gp = model.block.g_pre
            grad_t = torch.autograd.grad(ce_task, gp, retain_graph=True)[0].detach()
            z = (grad_t - grad_t.mean()) / (grad_t.std() + 1e-8)
            tgt = torch.sigmoid(z * args.rank_temp).detach()
            from experiments.exp_009_ruler_mutable_kv.train_eval import masks as _masks
            is_q = _masks(tok_ids, base_cfg)[2]
            bce = F.binary_cross_entropy(gp.clamp(1e-4, 1 - 1e-4), tgt, reduction='none')
            w_keep = (~is_q).float()
            loss_rank = (bce * w_keep).sum() / w_keep.sum().clamp_min(1.0)
            rw = args.credit_weight * min(1.0, (step - warm) / max(1.0, 0.25 * args.student_steps))
            loss = loss + rw * loss_rank
            loss_rank_val = float(loss_rank.item())
            rank_w_ramp.append(rw)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        gate_means.append(float(gate_mean.item()))
        targets.append(target)
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.student_steps):
            extra = f' rank_loss={loss_rank_val:.4f}' if isinstance(loss_rank_val, float) and step >= warm else ''
            print(f'[train_gradrank] step {step+1}/{args.student_steps} loss={losses[-1]:.4f} '
                  f'gate_mean={gate_means[-1]:.4f}{extra}', flush=True)
    metrics = {
        'loss': sum(losses)/len(losses),
        'ms_per_step': (time.perf_counter()-t0)*1000/max(1,args.student_steps),
        'final_gate_mean': gate_means[-1] if gate_means else None,
        'supervision': 'none_gradrank',
    }
    return model.eval(), metrics


def apply_semantic_prior(model, cfg, device, scale=1.0):
    import torch
    """Structured operator-word embeddings: true-op direction separable from
    decoy-op directions. This injects the language signal any pretrained LM
    would carry ('is' vs 'might' are not interchangeable in meaning), which
    random-init toy vocabularies delete. Nothing about WHICH operator marks a
    true write is injected here - only that the words differ in kind. The
    router must still discover that from task loss."""
    with torch.no_grad():
        emb = model.emb.weight
        D = emb.shape[1]
        base = 0.02 * torch.randn(D, device=device)
        d_true = torch.zeros(D, device=device); d_true[:4] = scale
        d_decoy = torch.zeros(D, device=device); d_decoy[4:8] = scale
        emb[cfg.is_id] = base + d_true
        for oid in (cfg.might_id, cfg.not_id, cfg.says_id):
            noise = 0.15 * scale * torch.randn(D, device=device)
            emb[oid] = base + d_decoy + noise
        # control words share a mild 'frame' direction distinct from ops
        d_frame = torch.zeros(D, device=device); d_frame[8:12] = 0.6 * scale
        for cid in (cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id,
                    cfg.mentioned_id, cfg.with_id, cfg.what_id, cfg.qmark_id):
            emb[cid] = base + d_frame + 0.1 * scale * torch.randn(D, device=device)


def apply_type_prior_init(model, cfg):
    """Initialize the token-aware router so VALUE-token positions start ON and
    everything else starts OFF. Injects only the architectural fact that value
    ids occupy a known range (the same constant masks() uses internally for
    reads) - no operator/key/write-policy information. Task loss must still
    learn which value-token writes are real."""
    import torch
    import torch.nn as nn_
    with torch.no_grad():
        # Route a dedicated hidden unit straight from the is_value token-type
        # feature so initial logits are +4 on value tokens, -3 elsewhere.
        first, last = model.block.router[0], model.block.router[-1]
        torch.nn.init.zeros_(first.weight); torch.nn.init.zeros_(first.bias)
        torch.nn.init.zeros_(last.weight); torch.nn.init.zeros_(last.bias)
        col = 2 * cfg.d_model + 2          # tt columns: [other, key, VALUE, ctrl]
        first.weight[0, col] = 1.0
        last.weight[0, 0] = 4.0
        last.bias.fill_(-3.0)


def train_stab(args, base_cfg, device):
    """STAB: Straight-Through Binary Admission with Budget Cap.

    Label-free mechanism 5. Gates are BINARIZED per position (straight-through:
    hard forward, soft backward), so decoy writes genuinely corrupt and missed
    events genuinely lose information — matching eval conditions and creating
    real selection pressure. A hard per-sequence budget cap enforces sparsity.
    Reward signal is task CE only; no labels of any kind.
    """
    torch, F, _, _, LM, ce, _, _ = import_torch_stack()
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks as _masks
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    if args.semantic_prior_init:
        apply_semantic_prior(model, base_cfg, device)
    if args.type_prior_init:
        apply_type_prior_init(model, base_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    max_nd = max(args.train_distractors + [int(base_cfg.num_distractors)])
    ideal = (base_cfg.num_keys + base_cfg.overwrite_count) / float(cfg_with_distractors(base_cfg, max_nd).seq_len)
    target_final = args.self_route_target_rate if args.self_route_target_rate else min(1.0, 1.5 * ideal)

    losses, gate_means, targets = [], [], []
    t0 = time.perf_counter()
    for step in range(args.student_steps):
        progress = step / max(1, args.student_steps - 1)
        target = 1.0 - (1.0 - target_final) * progress
        nd = random.choice(args.train_distractors)
        batch = gens[nd].sample_batch(args.batch_size, device)
        tok_ids = batch['token_ids']

        out_free = model(tok_ids)                       # populates block.g_pre
        g_pre = model.block.g_pre                       # [B,L] router probs
        u = torch.rand_like(g_pre)
        hard = (g_pre >= u).float()
        # budget cap: keep only top-k by g_pre within target rate
        kmax = max(1, int(round(target * g_pre.shape[1])))
        topk = torch.topk(hard * g_pre, k=kmax, dim=1).indices
        cap_mask = torch.zeros_like(hard, dtype=torch.bool).scatter(1, topk, True)
        g_st = (hard * cap_mask.float()) + (g_pre - g_pre.detach())   # straight-through

        out = model(tok_ids, gate_override=g_st)
        ce_task = ce(out['all_query_logits'], batch['target_ids'])
        realized = (g_st > 0).float().mean()
        loss_budget = (realized - target) ** 2
        loss = ce_task + args.lambda_write * 4.0 * loss_budget

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        gate_means.append(float(realized.item()))
        targets.append(target)
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.student_steps):
            print(f'[train_stab] step {step+1}/{args.student_steps} loss={losses[-1]:.4f} '
                  f'write_rate={gate_means[-1]:.4f} target={target:.4f}', flush=True)
    metrics = {
        'loss': sum(losses)/len(losses),
        'ms_per_step': (time.perf_counter()-t0)*1000/max(1,args.student_steps),
        'final_write_rate': gate_means[-1] if gate_means else None,
        'supervision': 'none_stab',
    }
    return model.eval(), metrics


def train_reinforce(args, base_cfg, device):
    """REINFORCE global-reward admission policy (label-free mechanism family:
    sequence-level reward instead of local credit). Each step samples a
    Bernoulli write-set from the router, executes with straight-through gates,
    receives reward R = -task CE (detached) with EMA baseline, and applies the
    policy-gradient term plus an annealed budget prior. No route labels."""
    torch, F, _, _, LM, ce, _, _ = import_torch_stack()
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gens = make_gens(args, base_cfg)
    max_nd = max(args.train_distractors + [int(base_cfg.num_distractors)])
    ideal = (base_cfg.num_keys + base_cfg.overwrite_count) / float(cfg_with_distractors(base_cfg, max_nd).seq_len)
    target_final = args.self_route_target_rate if args.self_route_target_rate else min(1.0, 1.5 * ideal)

    losses, rewards, baselines = [], [], []
    baseline = None
    t0 = time.perf_counter()
    for step in range(args.student_steps):
        progress = step / max(1, args.student_steps - 1)
        target = 1.0 - (1.0 - target_final) * progress
        nd = random.choice(args.train_distractors)
        batch = gens[nd].sample_batch(args.batch_size, device)
        tok_ids = batch['token_ids']

        g_pre = None
        out = model(tok_ids, gate_override=None)
        g_pre = model.block.g_pre                        # [B,L] probs
        u = torch.rand_like(g_pre)
        hard = (g_pre >= u).float()
        # straight-through sampled gates
        g_st = hard + (g_pre - g_pre.detach())
        # budget prior: penalize deviation from annealed target
        realized = hard.mean()
        loss_budget = (realized - target) ** 2

        out = model(tok_ids, gate_override=g_st)
        ce_task = ce(out['all_query_logits'], batch['target_ids'])
        reward = (-ce_task).detach()

        baseline = reward.mean().item() if baseline is None else 0.9 * baseline + 0.1 * reward.mean().item()
        advantage = (reward - baseline).detach().view(-1, 1)     # [B,1]
        logp = hard * torch.log(g_pre.clamp(1e-4, 1 - 1e-4)) + (1 - hard) * torch.log((1 - g_pre).clamp(1e-4, 1 - 1e-4))
        loss_pg = -(advantage * logp).mean()

        # CE through ST pass keeps reader learning; budget prior shapes rate
        loss = ce_task + args.lambda_write * 4.0 * loss_budget + args.credit_weight * loss_pg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        rewards.append(float(reward.mean()))
        baselines.append(baseline)
        if args.progress_every and ((step + 1) % args.progress_every == 0 or (step + 1) == args.student_steps):
            print(f'[train_reinforce] step {step+1}/{args.student_steps} loss={losses[-1]:.4f} '
                  f'reward={rewards[-1]:.3f} baseline={baseline:.3f} write={float(realized):.3f} target={target:.3f}', flush=True)
    metrics = {
        'loss': sum(losses)/len(losses),
        'ms_per_step': (time.perf_counter()-t0)*1000/max(1,args.student_steps),
        'final_reward': rewards[-1] if rewards else None,
        'final_write_rate': float(hard.mean().item()) if hard is not None else None,
        'supervision': 'none_reinforce',
    }
    return model.eval(), metrics


def train_acs(args, base_cfg, device):
    """ACS-EM: Answer-Consistency Search with Expectation-Maximization.

    Label-free mechanism 10 (structural-prior reframe). Per round:
      SEARCH: greedily construct a write-subset per training stream that most
              reduces task CE, evaluating candidates via cheap events-replay
              (model forward with gate_override). Candidates are value-range
              tokens only (id-range constant, no parser/regex/labels).
      DISTILL: train the full model on those subsets - CE under executed hard
               gates + BCE distilling block.g_pre toward the subset.
    Rounds repeat with the improved model producing sharper contrasts.
    Zero route labels anywhere; supervision is task answers only.
    """
    torch, F, _, _, LM, ce, _, _ = import_torch_stack()
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks as _masks
    model = LM(base_cfg, 'calibrated_sparse').to(device)
    if args.semantic_prior_init:
        apply_semantic_prior(model, base_cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    gens = make_gens(args, base_cfg)

    def stream_batch():
        nd = random.choice(args.train_distractors)
        return gens[nd].sample_batch(1, device), nd

    def greedy_select(tok_t, gold_t):
        """Greedy answer-consistency subset over value-range token positions."""
        L = tok_t.shape[1]
        cand = [t for t in range(L)
                if base_cfg.value_offset <= int(tok_t[0, t]) < base_cfg.value_offset + base_cfg.value_vocab]
        gate = torch.zeros(1, L, device=device)
        with torch.no_grad():
            out = model(tok_t, gate_override=gate)
            cur = float(ce(out['all_query_logits'], gold_t))
        sel = []
        for _ in range(args.acs_budget):
            best_gain, best_t = args.acs_gain_eps, None
            for t_c in cand:
                if gate[0, t_c] > 0: continue
                trial = gate.clone(); trial[0, t_c] = 1.0
                with torch.no_grad():
                    o = model(tok_t, gate_override=trial)
                    c = float(ce(o['all_query_logits'], gold_t))
                if cur - c > best_gain:
                    best_gain, best_t = cur - c, t_c
            if best_t is None: break
            sel.append(best_t); gate[0, best_t] = 1.0
            with torch.no_grad():
                o = model(tok_t, gate_override=gate)
                cur = float(ce(o['all_query_logits'], gold_t))
        return sel, gate, cur

    history = []
    t0 = time.perf_counter()
    for rnd in range(args.acs_rounds):
        collected = []
        round_prec = None
        for s_i in range(args.acs_streams_per_round):
            b, nd = stream_batch()
            sel, gate_used, c_final = greedy_select(b['token_ids'], b['target_ids'])
            collected.append((b['token_ids'], b['target_ids'], gate_used, sel))
            del gate_used
        print(f'[acs round {rnd+1}/{args.acs_rounds}] searched {len(collected)} streams', flush=True)

        # DISTILL phase
        n_steps = args.acs_distill_steps_per_stream * len(collected)
        for step in range(n_steps):
            ids_t, gold_t, gate_row, sel = collected[step % len(collected)]
            target = gate_row.clone()
            out = model(ids_t, gate_override=(gate_row > 0).float())
            ce_exec = ce(out['all_query_logits'], gold_t)
            with torch.no_grad():
                pass
            out_free = model(ids_t)
            g_pre = model.block.g_pre
            bce = F.binary_cross_entropy(g_pre.clamp(1e-4, 1-1e-4), target)
            loss = ce_exec + args.acs_bce_weight * bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if args.progress_every and ((step+1) % args.progress_every == 0 or (step+1) == n_steps):
                print(f'[acs distill r{rnd+1} step {step+1}/{n_steps}] ce={float(ce_exec):.4f} '
                      f'bce={float(bce):.4f}', flush=True)

    metrics = {
        'loss': sum(history)/len(history) if history else 0.0,
        'ms_per_step': (time.perf_counter()-t0)*1000/max(1,args.student_steps),
        'final_write_rate': None,
        'supervision': 'none_acs_em',
        'acs_rounds': args.acs_rounds,
    }
    return model.eval(), metrics


def predict_jsonl(model, rows: list[dict], cfg, device, threshold: float | None, out_path: Path, flush_every: int = 16) -> dict:
    """Write prediction JSONL incrementally and return execution/gate metrics."""
    torch, _, _, _, _, _, _, route_target = import_torch_stack()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    total_queries = 0
    write_rates: list[float] = []
    route_eval_s = 0.0
    invalid_predictions = 0
    invalid_prediction_rows = 0
    route_tp = route_fp = route_fn = route_tn = 0
    route_exact_rows = 0
    with torch.no_grad(), out_path.open('w') as pred_file:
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
            route_eval_s += time.perf_counter() - t0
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
            total_queries += len(pred_ids)
            predictions = []
            invalid_prediction_ids = []
            for x in pred_ids:
                try:
                    predictions.append(output_surface(int(x), cfg))
                except ValueError:
                    # Untrained/smoke models can assign their highest logit to a
                    # non-value vocabulary id. Frozen scoring should count that
                    # as an incorrect answer, not crash the GPU run.
                    invalid_prediction_ids.append(int(x))
                    predictions.append(f'__INVALID_TOKEN_{int(x)}__')
            pred_row = {
                'id': str(row.get('id', row.get('index', idx))),
                'predictions': predictions,
            }
            if invalid_prediction_ids:
                pred_row['invalid_prediction_ids'] = invalid_prediction_ids
                invalid_predictions += len(invalid_prediction_ids)
                invalid_prediction_rows += 1
            pred_file.write(json.dumps(pred_row, sort_keys=True) + '\n')
            if flush_every and ((idx + 1) % flush_every == 0 or (idx + 1) == len(rows)):
                pred_file.flush()
    route_precision = route_tp / (route_tp + route_fp) if (route_tp + route_fp) else 0.0
    route_recall = route_tp / (route_tp + route_fn) if (route_tp + route_fn) else 0.0
    route_f1 = 2 * route_precision * route_recall / (route_precision + route_recall) if (route_precision + route_recall) else 0.0
    return {
        'num_rows': len(rows),
        'total_tokens': total_tokens,
        'total_queries': total_queries,
        'frozen_eval_s': route_eval_s,
        'frozen_eval_ms_per_row': route_eval_s * 1000 / len(rows) if rows else 0.0,
        'frozen_eval_tokens_per_s': total_tokens / route_eval_s if route_eval_s else 0.0,
        'mean_write_rate': sum(write_rates) / len(write_rates) if write_rates else 0.0,
        'invalid_predictions': invalid_predictions,
        'invalid_prediction_rows': invalid_prediction_rows,
        'invalid_prediction_rate': invalid_predictions / total_queries if total_queries else 0.0,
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
        'note': 'Timing is dense Python recurrent forward plus router/write accounting on frozen JSONL; it is not an optimized sparse kernel speed claim. Route precision/recall uses parser labels only as an evaluation audit, not as student supervision.',
    }


def score_named_model(name: str, model, rows: list[dict], eval_cfg, device, threshold: float | None, args, out_dir: Path, train_metrics: dict) -> dict:
    pred_path = out_dir / f'{name}_predictions.jsonl'
    report_path = out_dir / f'{name}_report.json'
    write_run_state(out_dir, f'evaluating_{name}', {'prediction_path': str(pred_path), 'num_rows': len(rows)})
    frozen_eval_metrics = predict_jsonl(model, rows, eval_cfg, device, threshold, pred_path, flush_every=args.eval_flush_every)
    report = evaluate_protocol(Path(args.dataset), pred_path)
    report['neural_run'] = {
        'name': name,
        'seed': args.seed,
        'teacher_steps': args.teacher_steps,
        'student_steps': args.student_steps,
        'train_distractors': args.train_distractors,
        'max_eval_rows': args.max_eval_rows,
        'teacher_route_supervision': args.teacher_route_supervision,
        'teacher_label_source': args.teacher_label_source,
        'student_uses_parser_route_target': False if name.startswith('student') else None,
        'lambda_write': args.lambda_write,
        'distill_weight': args.distill_weight if name.startswith('student') else None,
        'hard_threshold': threshold,
        'train_metrics': train_metrics,
        'frozen_eval_metrics': frozen_eval_metrics,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    write_run_state(out_dir, f'scored_{name}', {'report_path': str(report_path), 'prediction_path': str(pred_path)})
    return report


def run(args) -> dict:
    torch, _, _, _, _, _, dev, _ = import_torch_stack()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in Path(args.dataset).read_text().splitlines() if line.strip()]
    if args.max_eval_rows is not None:
        rows = rows[:args.max_eval_rows]
    if not rows:
        raise ValueError('empty dataset after applying --max-eval-rows')
    base_cfg = cfg_from_dataset_row(rows[0], args, max(args.train_distractors + [int(rows[0]['config']['distractor_count'])]))
    eval_cfg = cfg_from_dataset_row(rows[0], args)
    device = dev(args.device)
    if args.require_cuda and device.type != 'cuda':
        raise RuntimeError('CUDA is required for this GPU-facing proof run; refusing to fall back to CPU.')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold = None if args.soft_eval else args.hard_threshold
    write_run_state(out_dir, 'initialized', {
        'dataset': args.dataset,
        'num_eval_rows': len(rows),
        'device': str(device),
        'only_task_write': args.only_task_write,
        'include_teacher_score': args.include_teacher_score,
        'include_task_write': args.include_task_write,
        'score_checkpoint': args.score_checkpoint,
    })

    if args.score_checkpoint:
        checkpoint_path = Path(args.score_checkpoint)
        write_run_state(out_dir, 'loading_checkpoint_for_scoring', {'checkpoint_path': str(checkpoint_path)})
        model, checkpoint = load_checkpoint_model(checkpoint_path, base_cfg, device)
        name = args.score_checkpoint_name or checkpoint.get('name') or checkpoint_path.stem.removesuffix('_checkpoint')
        train_metrics = checkpoint.get('train_metrics', {}) if isinstance(checkpoint, dict) else {}
        reports = {
            name: score_named_model(name, model, rows, eval_cfg, device, threshold, args, out_dir, train_metrics),
        }
    elif args.only_self_routing and args.self_reinforce:
        write_run_state(out_dir, 'training_student_self_routed_frozen', {'student_steps': args.student_steps, 'credit': 'reinforce'})
        sr, sr_metrics = train_reinforce(args, base_cfg, device)
        save_checkpoint(out_dir, 'student_self_routed_frozen', sr, sr_metrics, args)
        write_run_state(out_dir, 'trained_student_self_routed_frozen', {'train_metrics': sr_metrics})
        reports = {
            'student_self_routed_frozen': score_named_model('student_self_routed_frozen', sr, rows, eval_cfg, device, threshold, args, out_dir, sr_metrics),
        }
    elif args.only_self_routing and args.self_stab:
        write_run_state(out_dir, 'training_student_self_routed_frozen', {'student_steps': args.student_steps, 'credit': 'stab'})
        sr, sr_metrics = train_stab(args, base_cfg, device)
        save_checkpoint(out_dir, 'student_self_routed_frozen', sr, sr_metrics, args)
        write_run_state(out_dir, 'trained_student_self_routed_frozen', {'train_metrics': sr_metrics})
        reports = {
            'student_self_routed_frozen': score_named_model('student_self_routed_frozen', sr, rows, eval_cfg, device, threshold, args, out_dir, sr_metrics),
        }
    elif args.only_self_routing and args.self_credit == 'acs':
        write_run_state(out_dir, 'training_student_self_routed_frozen', {'student_steps': args.student_steps, 'credit': 'acs_em'})
        sr, sr_metrics = train_acs(args, base_cfg, device)
        save_checkpoint(out_dir, 'student_self_routed_frozen', sr, sr_metrics, args)
        write_run_state(out_dir, 'trained_student_self_routed_frozen', {'train_metrics': sr_metrics})
        reports = {
            'student_self_routed_frozen': score_named_model('student_self_routed_frozen', sr, rows, eval_cfg, device, threshold, args, out_dir, sr_metrics),
        }
    elif args.only_self_routing and args.self_credit == 'gradrank':
        write_run_state(out_dir, 'training_student_self_routed_frozen', {'student_steps': args.student_steps, 'credit': 'gradrank'})
        sr, sr_metrics = train_gradrank(args, base_cfg, device)
        save_checkpoint(out_dir, 'student_self_routed_frozen', sr, sr_metrics, args)
        write_run_state(out_dir, 'trained_student_self_routed_frozen', {'train_metrics': sr_metrics})
        reports = {
            'student_self_routed_frozen': score_named_model('student_self_routed_frozen', sr, rows, eval_cfg, device, threshold, args, out_dir, sr_metrics),
        }
    elif args.only_self_routing and args.self_credit == 'counterfactual':
        write_run_state(out_dir, 'training_student_self_routed_frozen', {'student_steps': args.student_steps, 'credit': 'counterfactual'})
        sr, sr_metrics = train_self_routing_v2(args, base_cfg, device)
        save_checkpoint(out_dir, 'student_self_routed_frozen', sr, sr_metrics, args)
        write_run_state(out_dir, 'trained_student_self_routed_frozen', {'train_metrics': sr_metrics})
        reports = {
            'student_self_routed_frozen': score_named_model('student_self_routed_frozen', sr, rows, eval_cfg, device, threshold, args, out_dir, sr_metrics),
        }
    elif args.only_self_routing:
        write_run_state(out_dir, 'training_student_self_routed_frozen', {'student_steps': args.student_steps})
        sr, sr_metrics = train_self_routing(args, base_cfg, device)
        save_checkpoint(out_dir, 'student_self_routed_frozen', sr, sr_metrics, args)
        write_run_state(out_dir, 'trained_student_self_routed_frozen', {'train_metrics': sr_metrics})
        reports = {
            'student_self_routed_frozen': score_named_model('student_self_routed_frozen', sr, rows, eval_cfg, device, threshold, args, out_dir, sr_metrics),
        }
    elif args.only_task_write:
        write_run_state(out_dir, 'training_student_task_write_frozen', {'student_steps': args.student_steps})
        task, task_metrics = train_task_write(args, base_cfg, device)
        save_checkpoint(out_dir, 'student_task_write_frozen', task, task_metrics, args)
        write_run_state(out_dir, 'trained_student_task_write_frozen', {'train_metrics': task_metrics})
        reports = {
            'student_task_write_frozen': score_named_model('student_task_write_frozen', task, rows, eval_cfg, device, threshold, args, out_dir, task_metrics),
        }
    else:
        write_run_state(out_dir, 'training_teacher_calibrated_frozen', {'teacher_steps': args.teacher_steps})
        teacher, teacher_metrics = train_teacher(args, base_cfg, device)
        save_checkpoint(out_dir, 'teacher_calibrated_frozen', teacher, teacher_metrics, args)
        write_run_state(out_dir, 'trained_teacher_calibrated_frozen', {'train_metrics': teacher_metrics})
        write_run_state(out_dir, 'training_student_teacher_distilled_frozen', {'student_steps': args.student_steps})
        student, student_metrics = train_student(args, base_cfg, device, teacher)
        save_checkpoint(out_dir, 'student_teacher_distilled_frozen', student, student_metrics, args)
        write_run_state(out_dir, 'trained_student_teacher_distilled_frozen', {'train_metrics': student_metrics})

        reports = {
            'student_teacher_distilled_frozen': score_named_model('student_teacher_distilled_frozen', student, rows, eval_cfg, device, threshold, args, out_dir, student_metrics),
        }
        if args.include_teacher_score:
            reports['teacher_calibrated_frozen'] = score_named_model('teacher_calibrated_frozen', teacher, rows, eval_cfg, device, threshold, args, out_dir, teacher_metrics)
        if args.include_task_write:
            write_run_state(out_dir, 'training_task_write_frozen', {'student_steps': args.student_steps})
            task, task_metrics = train_task_write(args, base_cfg, device)
            save_checkpoint(out_dir, 'task_write_frozen', task, task_metrics, args)
            write_run_state(out_dir, 'trained_task_write_frozen', {'train_metrics': task_metrics})
            reports['task_write_frozen'] = score_named_model('task_write_frozen', task, rows, eval_cfg, device, threshold, args, out_dir, task_metrics)

    summary = {
        'experiment': 'exp009_frozen_teacher_distill_eval',
        'dataset': args.dataset,
        'out_dir': str(out_dir),
        'reports': {
            name: {
                'exact_match': report['model_score']['exact_match'],
                'accuracy': report['model_score']['accuracy'],
                'report_path': str(out_dir / f'{name}_report.json'),
                'predictions_path': str(out_dir / f'{name}_predictions.jsonl'),
            }
            for name, report in reports.items()
        },
        'claim_boundary': 'Student route training uses teacher gates, not parser route_target; teacher may still be parser-calibrated.',
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    write_run_state(out_dir, 'complete', {'summary_path': str(out_dir / 'summary.json'), 'reports': summary['reports']})
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, help='Complete multi-query heldout JSONL, e.g. heldout_hard_4k.jsonl.')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--max-eval-rows', type=int, default=None, help='Optional tiny CUDA smoke limit; omit for paper-facing full frozen eval.')
    p.add_argument('--device', default='cuda')
    p.add_argument('--require-cuda', action=argparse.BooleanOptionalAction, default=True, help='Refuse silent CPU fallback for paper-facing proof runs.')
    p.add_argument('--teacher-steps', type=int, default=600)
    p.add_argument('--student-steps', type=int, default=600)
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
    p.add_argument('--teacher-route-supervision', type=float, default=.05, help='Reduced teacher route calibration weight; student still never uses parser route_target.')
    p.add_argument('--teacher-label-source', choices=['parser', 'weak_candidates', 'none'], default='parser', help='Teacher route labels: true parser labels, noisy visible KEY/VALUE candidates, or no route labels.')
    p.add_argument('--distill-weight', type=float, default=.2)
    p.add_argument('--teacher-threshold', type=float, default=.1)
    p.add_argument('--teacher-hard', action='store_true')
    p.add_argument('--hard-threshold', type=float, default=.1)
    p.add_argument('--soft-eval', action='store_true', help='Evaluate with continuous gates instead of thresholded sparse writes; useful to isolate no-parser-label task learning from hard route extraction.')
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--progress-every', type=int, default=25, help='Print train progress every N steps to keep remote GPU runners observable.')
    p.add_argument('--eval-flush-every', type=int, default=16, help='Flush frozen prediction JSONL every N rows so partial outputs survive disconnects.')
    p.add_argument('--save-checkpoints', action=argparse.BooleanOptionalAction, default=True, help='Persist model checkpoints after each training phase for Colab/Kaggle recovery; disable to save disk.')
    p.add_argument('--score-checkpoint', default=None, help='Scoring-only recovery path: load a saved calibrated_sparse checkpoint and run frozen JSONL scoring without retraining.')
    p.add_argument('--score-checkpoint-name', default=None, help='Optional report/model name for --score-checkpoint; defaults to checkpoint metadata or filename.')
    p.add_argument('--hard-decoy-templates', action='store_true')
    p.add_argument('--include-task-write', action='store_true')
    p.add_argument('--include-teacher-score', action=argparse.BooleanOptionalAction, default=True, help='Score teacher on frozen JSONL; disable for credit-conscious student-only proof runs after smoke validates pipeline.')
    p.add_argument('--only-self-routing', action='store_true', help='Label-free route discovery attempt: task CE + annealed write-budget pressure only; no parser, teacher, or weak-candidate labels.')
    p.add_argument('--self-route-target-rate', type=float, default=None, help='Final mean-gate target for self-routing; default min(1.0, 1.5x ideal event rate).')
    p.add_argument('--self-credit', choices=['none', 'counterfactual', 'gradrank', 'acs'], default='none', help='Label-free credit mechanism: counterfactual = forced-gate probe regression.')
    p.add_argument('--credit-tau', type=float, default=0.05, help='Advantage temperature for counterfactual credit.')
    p.add_argument('--credit-weight', type=float, default=1.0, help='Weight of the counterfactual router-regression loss.')
    p.add_argument('--credit-min-adv', type=float, default=1e-3, help='Skip router regression when |advantage| below this (uninformative probe).')
    p.add_argument('--rank-temp', type=float, default=1.0, help='Temperature on normalized gradient ranks for gradrank targets.')
    p.add_argument('--acs-budget', type=int, default=12, help='Max writes per stream in ACS greedy search.')
    p.add_argument('--acs-rounds', type=int, default=3, help='ACS-EM rounds.')
    p.add_argument('--acs-streams-per-round', type=int, default=6)
    ap_dummy = None
    p.add_argument('--acs-distill-steps-per-stream', type=int, default=8)
    p.add_argument('--acs-gain-eps', type=float, default=0.02, help='Min CE improvement to accept an added write.')
    p.add_argument('--acs-bce-weight', type=float, default=1.0)
    p.add_argument('--gradrank-warm-frac', type=float, default=0.25, help='Fraction of steps trained before rank regression enables.')
    p.add_argument('--self-reinforce', action='store_true', help='REINFORCE global-reward admission policy (sequence-level reward).')
    p.add_argument('--self-stab', action='store_true', help='Use STAB (straight-through binary admission w/ budget cap) trainer.')
    p.add_argument('--semantic-prior-init', action='store_true', help='Structured operator/control word embeddings (language signal a pretrained LM would carry). No write-policy information injected.')
    p.add_argument('--router-token-features', action=argparse.BooleanOptionalAction, default=True, help='Router observes token-type features (filler/key/value/control).')
    p.add_argument('--type-prior-init', action='store_true', help='Initialize token-aware router so value-token positions start ON (type-level candidacy prior); no write-policy information.')
    p.add_argument('--only-task-write', action='store_true', help='Train and score only a no-parser/no-teacher task+write student for the cheapest label-free frozen test.')
    return p


def main(argv: Iterable[str] | None = None) -> None:
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
