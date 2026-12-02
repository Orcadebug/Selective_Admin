from __future__ import annotations

import argparse, json, random, time
from typing import Iterable
import torch
import torch.nn.functional as F

from experiments.exp_009_ruler_mutable_kv.train_eval import Config, Gen, LM, ce, dev, eval_model, route_target


def make_cfg(args, nd: int) -> Config:
    return Config(
        args.num_keys, args.num_queries, nd, args.filler_vocab, args.value_vocab,
        args.decoy_count, args.overwrite_count, args.query_after_overwrites,
        args.hard_decoy_templates, args.d_model, args.d_key, args.d_value,
        args.router_hidden, args.ffn_mult, args.alpha_mode, args.route_combine,
    )


def train_teacher(args, cfg, gens, device):
    teacher = LM(cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr)
    for _ in range(args.teacher_steps):
        nd = random.choice(args.train_distractors)
        c = gens[nd].cfg
        b = gens[nd].sample_batch(args.batch_size, device)
        out = teacher(b['token_ids'])
        loss = ce(out['all_query_logits'], b['target_ids'])
        loss = loss + args.lambda_write * out['write_gate'].mean()
        loss = loss + args.route_supervision * F.binary_cross_entropy(out['write_gate'], route_target(b, c, out['write_gate'].dtype))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return teacher.eval()


def train_student(args, cfg, gens, device, teacher):
    student = LM(cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)
    for _ in range(args.student_steps):
        nd = random.choice(args.train_distractors)
        b = gens[nd].sample_batch(args.batch_size, device)
        with torch.no_grad():
            t_gate = teacher(b['token_ids'])['write_gate'].clamp(1e-4, 1 - 1e-4)
            if args.teacher_hard:
                t_gate = (t_gate > args.teacher_threshold).to(t_gate.dtype)
        out = student(b['token_ids'])
        loss = ce(out['all_query_logits'], b['target_ids'])
        loss = loss + args.lambda_write * out['write_gate'].mean()
        # No parser-derived route_target here: student route training signal is teacher output only.
        loss = loss + args.distill_weight * F.binary_cross_entropy(out['write_gate'], t_gate)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return student.eval()


def train_task_write(args, cfg, gens, device):
    # Negative control: learns task loss plus sparsity pressure, but receives no parser or teacher route labels.
    model = LM(cfg, 'calibrated_sparse').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for _ in range(args.student_steps):
        nd = random.choice(args.train_distractors)
        b = gens[nd].sample_batch(args.batch_size, device)
        out = model(b['token_ids'])
        loss = ce(out['all_query_logits'], b['target_ids']) + args.lambda_write * out['write_gate'].mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model.eval()


def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed)
    device = dev(args.device)
    base = make_cfg(args, max(args.train_distractors + args.eval_distractors))
    gens = {nd: Gen(make_cfg(args, nd), args.seed + nd, args.value_distractor_frac) for nd in args.train_distractors}
    res = {
        'exp009_teacher_distill': True,
        'device': str(device),
        'route_combine': args.route_combine,
        'hard_decoy_templates': args.hard_decoy_templates,
        'teacher_steps': args.teacher_steps,
        'student_steps': args.student_steps,
        'distill_weight': args.distill_weight,
        'teacher_hard': args.teacher_hard,
        'note': 'RULER-style student route loss uses teacher gates, not parser route_target; teacher itself is calibrated with parser labels.',
    }
    t0 = time.perf_counter(); teacher = train_teacher(args, base, gens, device); res['teacher_train_s'] = time.perf_counter() - t0
    t0 = time.perf_counter(); student = train_student(args, base, gens, device, teacher); res['student_train_s'] = time.perf_counter() - t0
    task = train_task_write(args, base, gens, device) if args.include_task_write else None
    for name, model, thr in [('teacher_calibrated', teacher, args.hard_threshold), ('student_teacher_distilled', student, args.hard_threshold)]:
        res[name] = {'evals': [eval_model(model, make_cfg(args, nd), args.batch_size, args.eval_steps, device, args.seed + 1000 + nd, thr, args.value_distractor_frac) for nd in args.eval_distractors]}
    if task is not None:
        res['task_write'] = {'evals': [eval_model(task, make_cfg(args, nd), args.batch_size, args.eval_steps, device, args.seed + 2000 + nd, args.hard_threshold, args.value_distractor_frac) for nd in args.eval_distractors]}
    return res


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--teacher-steps', type=int, default=600); p.add_argument('--student-steps', type=int, default=600)
    p.add_argument('--batch-size', type=int, default=4); p.add_argument('--eval-steps', type=int, default=4)
    p.add_argument('--d-model', type=int, default=128); p.add_argument('--d-key', type=int, default=64); p.add_argument('--d-value', type=int, default=64); p.add_argument('--router-hidden', type=int, default=64); p.add_argument('--ffn-mult', type=int, default=4)
    p.add_argument('--num-keys', type=int, default=8); p.add_argument('--num-queries', type=int, default=4); p.add_argument('--decoy-count', type=int, default=8); p.add_argument('--overwrite-count', type=int, default=4); p.add_argument('--query-after-overwrites', action='store_true'); p.add_argument('--hard-decoy-templates', action='store_true')
    p.add_argument('--train-distractors', nargs='+', type=int, default=[47,111,239,495,1007]); p.add_argument('--eval-distractors', nargs='+', type=int, default=[2031])
    p.add_argument('--filler-vocab', type=int, default=8192); p.add_argument('--value-vocab', type=int, default=64); p.add_argument('--value-distractor-frac', type=float, default=.25)
    p.add_argument('--alpha-mode', choices=['learned','identity'], default='learned'); p.add_argument('--route-combine', choices=['router_only','router_beta','beta_only'], default='router_only')
    p.add_argument('--lambda-write', type=float, default=.08); p.add_argument('--route-supervision', type=float, default=.2); p.add_argument('--distill-weight', type=float, default=.2); p.add_argument('--teacher-threshold', type=float, default=.1); p.add_argument('--teacher-hard', action='store_true'); p.add_argument('--hard-threshold', type=float, default=.1); p.add_argument('--lr', type=float, default=3e-3); p.add_argument('--seed', type=int, default=0); p.add_argument('--include-task-write', action='store_true')
    return p


def main(argv: Iterable[str] | None = None):
    print(json.dumps(run(parser().parse_args(argv)), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
