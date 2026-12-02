# GPU Worker Runbook — EXP-009 Next Proof Candidate

Updated: 2026-08-20T03:37:02

Purpose: run exactly one CUDA-backed weak-candidate teacher-distillation proof attempt while conserving credits.

## 0. Do not run on CPU

The runner fails if CUDA is unavailable. Do not bypass this for paper evidence.

## 1. Optional tiny CUDA smoke

Use only to catch setup errors:

```bash
cd <repo-root>
PROOF_SMOKE=1 scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-smoke
```

Expected: it writes `env_probe.json`, reports, `proof_summary.md`, and `breakthrough_decision.json`. Smoke is **not** paper evidence.

## 2. Full primary run

Run once:

```bash
cd <repo-root>
scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

This runs only the weak-candidate teacher route labels and no-parser-label student. It does not run the parser fallback.

## 3. First files to inspect

1. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/breakthrough_decision.json`
2. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/proof_summary.md`
3. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/student_teacher_distilled_frozen_report.json`
4. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/env_probe.json`


## 3.5 Disconnect-recovery files

The frozen teacher-distill evaluator now writes recovery breadcrumbs during long remote runs:

- `run_state.json` records the latest stage (`training_*`, `trained_*`, `evaluating_*`, `scored_*`, or `complete`).
- `*_checkpoint.pt` files are saved after each training phase by default (`--no-save-checkpoints` disables this only if disk is constrained).
- `*_predictions.jsonl` is flushed incrementally during frozen scoring (`--eval-flush-every`, default 16 rows), so a disconnect can still reveal partial progress.

If a runtime disconnects before `summary.json`, inspect `run_state.json` first before relaunching. Do not blindly start another GPU run if a completed report already exists.

If a checkpoint exists but reports are missing, use scoring-only recovery instead of retraining from scratch:

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval   --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl   --out-dir gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005   --score-checkpoint gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/student_teacher_distilled_frozen_checkpoint.pt   --score-checkpoint-name student_teacher_distilled_frozen   --train-distractors 1007 2031 4079   --teacher-label-source weak_candidates   --teacher-route-supervision 0.05   --hard-decoy-templates
```



## 3.6 Pre-relaunch inspection

Before spending another GPU allocation on a previously named run, inspect the local run directory:

```bash
python3 scripts/inspect_exp009_run_dir.py gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005 --out-json docs/paper_assets/exp009_primary_run_dir_inspection.json --out-md docs/exp009_primary_run_dir_inspection.md
```

If it recommends `RUN_SUMMARIZER_ONLY`, `RUN_BREAKTHROUGH_GATE_ONLY`, or `STOP_*`, do that instead of relaunching. Only `NO_RECOVERABLE_ARTIFACTS` justifies a fresh small GPU run once a backend is available.



## 3.7 Recovery-safe launch wrapper

When using a CUDA runtime for the primary target, prefer the recovery-safe wrapper:

```bash
SKIP_TEACHER_SCORE=1 INCLUDE_TASK_WRITE=1 bash scripts/run_exp009_recovery_safe_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

It runs `inspect_exp009_run_dir.py` first and launches the one-shot candidate only when the recommendation is `NO_RECOVERABLE_ARTIFACTS`. If reports, decisions, predictions, or checkpoints are present, it refuses duplicate GPU training and tells the worker to summarize, gate, or recover instead.



## 3.8 Final GPU spend preflight

Immediately before allocating GPU, run:

```bash
python3 scripts/preflight_exp009_gpu_spend.py --check-colab
```

Only proceed if it says `ALLOW_ONE_FRESH_RECOVERY_SAFE_GPU_RUN`; use its recommended command. If it says `DO_NOT_START_FRESH_GPU`, follow the listed recovery/summarization reason first.

## 4. Report back criteria

Report immediately if:

- `breakthrough_decision.json` says `BREAKTHROUGH_CANDIDATE`; or
- the run fails mechanically; or
- `NO_BREAKTHROUGH` but the teacher succeeds and student fails, because that changes the next research decision.

Do not launch fallback or 8k follow-up without explicit approval unless instructed elsewhere.
