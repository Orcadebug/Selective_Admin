> **Archival note (2026-08-29):** This document reflects a pre-breakthrough / pre-canonical-manuscript phase of the project. For current paper status, start from `paper/full_draft_v1.tex`, `paper_ingredients/00_START_HERE.md`, and `paper_ingredients/02_strategy_and_claims/current_state_summary.md`.

# Next Proof Package — Final Local Handoff

Updated: 2026-08-20T03:38:15

## Status

Local, torch-free preparation is complete and now includes stronger frozen controls plus a recovered supporting EXP-013 Kaggle result.

Important supporting evidence: `gpu/results/EXP-013-run-002.md` shows a teacher-distilled student (trained from teacher gates, not direct parser route targets) with exact/query accuracy 1.0 at ~4k, ~8k, and ~16k in the online synthetic evaluator; the no-teacher task+write control is 0.0. This supports the reduced-supervision/generalization story but is **not** the final frozen JSONL breakthrough because the teacher is parser-calibrated and the scorer is not the frozen heldout protocol. See `docs/exp013_teacher16k_kaggle_note.md`.

The remaining blocker is empirical: run exactly one CUDA-backed weak-candidate frozen teacher-distillation experiment and inspect `breakthrough_decision.json`.

## One command for GPU worker

Optional smoke only:

```bash
PROOF_SMOKE=1 scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-smoke
```

Full primary run:

```bash
scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

## First readout

Open:

1. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/breakthrough_decision.json`
2. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/proof_summary.md`
3. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/student_teacher_distilled_frozen_report.json`
4. `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/env_probe.json`

## Breakthrough rule

`BREAKTHROUGH_CANDIDATE` requires the student to beat locked non-privileged controls on accuracy and exact match, not use parser route targets, and pass route-quality gate(s). Otherwise report `NO_BREAKTHROUGH` and do not run follow-ups without approval.

## Local verifier

```bash
python3 scripts/verify_next_proof_package.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```

Current local state: verifier OK; tests pass locally except torch-dependent tests skip because local torch is unavailable.


## Objective audit

Before claiming completion, run/read:

```bash
python3 scripts/audit_next_proof_package.py --out-json docs/paper_assets/next_proof_package_objective_audit.json --out-md docs/next_proof_package_objective_audit.md
```

Current audit status is `BLOCKED_ON_DECISIVE_FROZEN_GPU_RESULT`. This is intentional honesty: local package infrastructure is strong, but the decisive frozen no-parser-label student result is still absent.


## Artifact index

For a reviewer/reproducer-oriented hash inventory, run/read:

```bash
python3 scripts/build_next_proof_artifact_index.py
```

Outputs:

- `docs/next_proof_artifact_index.md`
- `docs/paper_assets/next_proof_artifact_index.json`

Current index status is `NO_DECISIVE_FROZEN_BREAKTHROUGH_ARTIFACT`, by design until the frozen no-parser-label GPU decision exists.


## Pre-relaunch inspection

Before relaunching any EXP-009 GPU run, use:

```bash
python3 scripts/inspect_exp009_run_dir.py <run_dir>
```

Current primary target inspection is stored in `docs/exp009_primary_run_dir_inspection.md` and says `NO_RECOVERABLE_ARTIFACTS` for `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005`.


## Preferred GPU launch command

To conserve credits, prefer the recovery-safe wrapper over calling the one-shot runner directly:

```bash
SKIP_TEACHER_SCORE=1 INCLUDE_TASK_WRITE=1 bash scripts/run_exp009_recovery_safe_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

It refuses to retrain if local artifacts indicate summarization, breakthrough gating, or checkpoint scoring should be attempted first.


## GPU spend preflight

Immediately before using GPU, run:

```bash
python3 scripts/preflight_exp009_gpu_spend.py --check-colab
```

Current preflight artifact: `docs/exp009_gpu_spend_preflight.md`. It currently allows exactly one fresh recovery-safe run when a backend is available and recommends:

```bash
SKIP_TEACHER_SCORE=1 INCLUDE_TASK_WRITE=1 bash scripts/run_exp009_recovery_safe_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```


## Current GPU backend blocker

Latest attempt to run the decisive experiment is blocked by backend availability/tooling, not local package readiness. See `docs/exp009_current_gpu_backend_blocker.md`.

- Colab T4 allocation: `Service Unavailable`.
- Kaggle student-only mission: failed before accessible execution/logs (`Expecting value: line 1 column 1 (char 0)` and `kernels.get` permission denied).
- No active Colab sessions.
- No decisive frozen `breakthrough_decision.json` exists.
