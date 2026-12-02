# Candidate GPU Mission — EXP-009 Frozen Teacher-Distill Eval

Status: candidate only, not placed in `gpu/missions/pending/` and not executed.

## Why this is the next cheapest decisive run

This single mission addresses the highest-priority open goal: weaken privileged parser routing while scoring on the frozen benchmark-style heldout protocol.

The student model uses no parser `route_target` loss. It learns from task loss + write penalty + teacher gate distillation. The teacher can now be trained from weak visible KEY/VALUE candidate labels instead of true parser write labels.

## Cheapest no-true-route-label command

This is the most interesting first shot: teacher route labels are **weak visible KEY/VALUE candidates**, so they include true writes and decoy mentions (`MIGHT`/`NOT`/`SAYS`/`MENTIONED`). The teacher must use task loss to disambiguate; the student sees only teacher gates.

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval   --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl   --out-dir gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005   --teacher-steps 600 --student-steps 600 --batch-size 4   --train-distractors 1007 2031 4079   --teacher-label-source weak_candidates   --teacher-route-supervision 0.05 --distill-weight 0.2   --hard-decoy-templates --include-task-write
```

## Safer reduced-parser-label fallback

Only run if the weak-candidate teacher fails mechanically or cannot train:

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval   --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl   --out-dir gpu/results/EXP-009-frozen-teacher-distill-parser-rs005   --teacher-steps 600 --student-steps 600 --batch-size 4   --train-distractors 1007 2031 4079   --teacher-label-source parser   --teacher-route-supervision 0.05 --distill-weight 0.2   --hard-decoy-templates --include-task-write
```

## Success criteria

- `student_teacher_distilled_frozen` beats all non-privileged shortcut/sparse controls on the frozen multi-query heldout:
  - target accuracy > 0.7178 (`latest_any_key_value` shortcut);
  - target exact sequence match preferably high, ideally near 1.0.
- `task_write_frozen` remains poor, preserving the negative control.
- Generated files include:
  - `summary.json`
  - `teacher_calibrated_frozen_report.json`
  - `student_teacher_distilled_frozen_report.json`
  - optional `task_write_frozen_report.json`
  - prediction JSONL files with SHA-256 provenance in each report.

## If primary command succeeds

Run exactly one follow-up with lower weak route supervision, not a broad sweep:

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval   --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl   --out-dir gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs001   --teacher-steps 600 --student-steps 600 --batch-size 4   --train-distractors 1007 2031 4079   --teacher-label-source weak_candidates   --teacher-route-supervision 0.01 --distill-weight 0.2   --hard-decoy-templates --include-task-write
```



## Optional tiny CUDA smoke

Before the full run, a GPU worker may do a mechanical CUDA smoke only:

```bash
PROOF_SMOKE=1 scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-smoke
```

This uses 2 teacher steps, 2 student steps, batch size 1, and 2 eval rows. It is only a setup/script check, not paper evidence. If it passes, run the default one-shot once.

## One-shot runner

To reduce manual worker error, the primary command plus post-run summary is also packaged as:

```bash
scripts/run_exp009_next_proof_candidate.sh
```

Optional custom output directory:

```bash
scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

Environment variables can reduce runtime for a smoke (`TEACHER_STEPS`, `STUDENT_STEPS`, `BATCH_SIZE`), but paper-facing use should keep the defaults unless explicitly documented.

## Post-run summary command

After either teacher-distill command completes, summarize reports against the frozen controls:

```bash
python3 scripts/summarize_exp009_frozen_reports.py   gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/*_report.json   --out gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/proof_summary.json   --markdown-out gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/proof_summary.md
```

Use `proof_summary.md` as the first readout. A promising result requires `student_breakthrough=true` plus acceptable route F1 / exact event-set audit.


## Optional length-generalization command

Only run after the 4k weak-candidate student is promising. This uses the same trained/eval script but scores on the frozen 8k split prepared locally:

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval   --dataset data/exp009_ruler_style/heldout_hard_8k.jsonl   --out-dir gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005-eval8k   --teacher-steps 600 --student-steps 600 --batch-size 4   --train-distractors 1007 2031 4079   --teacher-label-source weak_candidates   --teacher-route-supervision 0.05 --distill-weight 0.2   --hard-decoy-templates --include-task-write
```

Interpretation: this is a train-on-1k/2k/4k distractor curriculum with frozen 8k heldout scoring. Run it only if the 4k proof is already worth extending.

## Fair dense baseline command, if needed

Only run after the teacher-distill result is promising or if a reviewer-baseline table needs it. The dense path now has progress, checkpoint, run-state, and invalid-prediction safeguards, so it should not silently lose all evidence on disconnect:

```bash
python -m experiments.exp_009_ruler_mutable_kv.neural_frozen_eval   --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl   --predictions-out gpu/results/EXP-009-frozen-dense-preds.jsonl   --report-out gpu/results/EXP-009-frozen-dense-report.json   --mode dense --steps 600 --batch-size 4   --train-distractors 1007 2031 4079   --hard-decoy-templates
```

## Credit-conscious runner toggles

The one-shot runner supports `SKIP_TEACHER_SCORE=1` to train the teacher but score only the no-parser-label student on frozen JSONL, and `INCLUDE_TASK_WRITE=1` to add the task+write negative control when budget allows. Default mission remains candidate-only; use student-only first when Colab output timeouts are the bottleneck.

`ONLY_TASK_WRITE=1` trains/scores only a task+write no-parser/no-teacher student for the cheapest label-free frozen test when distillation scoring is too slow.

`SOFT_EVAL=1` evaluates continuous memory gates without hard thresholding. Treat it as a no-parser-label task-learning isolation, not a sparse-efficiency claim.


## Disconnect-recovery behavior

`frozen_teacher_distill_eval.py` now writes `run_state.json` at each stage, saves `*_checkpoint.pt` after training phases by default, and flushes prediction JSONL rows during frozen evaluation. These artifacts are intended to prevent wasting another GPU allocation after a Colab/Kaggle disconnect. If disk space is tight, pass `--no-save-checkpoints`; otherwise keep the default.


## Checkpoint scoring-only recovery

If a remote run finishes training and writes `*_checkpoint.pt` but disconnects before frozen reports, do not retrain. Use the checkpoint scoring path on a CUDA runtime:

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval   --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl   --out-dir gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005   --score-checkpoint gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/student_teacher_distilled_frozen_checkpoint.pt   --score-checkpoint-name student_teacher_distilled_frozen   --train-distractors 1007 2031 4079   --teacher-label-source weak_candidates   --teacher-route-supervision 0.05   --hard-decoy-templates
```

Then run the normal summarizer and breakthrough gate. This path exists only to recover trained weights after disconnects; it should not be used to change the protocol or cherry-pick checkpoints.
