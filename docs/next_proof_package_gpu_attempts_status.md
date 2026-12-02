# EXP-009 GPU Attempts Status

Updated: 2026-08-21T08:21:13

## Current runtime state

`colab sessions` reports no active sessions.

## New empirical evidence

### Mechanical smoke passed

- `gpu/results/EXP-009-smoke-colab-002.md`: CUDA smoke passed on T4 after invalid non-value predictions were made scoreable as wrong answers instead of crashing.

### No-parser/no-teacher task+write frozen 4k run completed, but failed

- `gpu/results/EXP-009-frozen-taskwrite-4k-a100-001.md`: completed on A100.
- Model: `student_task_write_frozen`, trained with task loss + write pressure only.
- No parser route labels and no teacher gates.
- Frozen 4k multi-query result: accuracy `0.0185546875`, exact match `0.0`.
- Best locked non-privileged control remains `latest_any_key_value`: accuracy `0.7177734375`, exact `0.015625`.
- Decision: `NO_BREAKTHROUGH`.
- Route audit: mean write rate collapsed to `5.4115675993671175e-06`, route F1 `0.0`.

This is a useful negative: sparsity/write pressure alone is not enough; correct event-conditioned admission remains necessary.

## Operational failures / blockers

- Full weak-candidate teacher-distilled student attempts on A100/T4 exceeded Colab CLI/session limits before producing artifacts.
- A100 quota is now rejected by Colab; L4 was also rejected; T4 creation returned service unavailable in the latest attempt.
- Kaggle runner was attempted, but current private-kernel slug/status handling failed (`Permission kernels.get denied`) before logs/results were accessible.

## Remaining decisive target

Still missing:

```text
gpu/results/EXP-009-frozen-weak-studentonly-4k-s600-b4-rs005/breakthrough_decision.json
```

or another frozen 4k decision file where a student with no parser route labels beats the frozen controls.

## Best next move

Do not spend more GPU blindly. Next engineering step should reduce run time and make long runs checkpoint/result-safe before another GPU launch:

1. Add student-only/frozen-eval checkpointing or row-sharded evaluation so partial results survive Colab disconnects.
2. Add progress prints during teacher/student training to avoid opaque multi-hour periods.
3. Fix Kaggle slug/status handling or use an explicit public/private-accessible kernel slug.
4. Then rerun the no-parser-label student-only frozen 4k candidate.


## Update 2026-08-21T08:24:26

Implemented additional credit-safety/reliability changes before further GPU spend:

- `frozen_teacher_distill_eval.py` now supports `--soft-eval` to evaluate continuous gates without hard thresholding. This isolates no-parser-label task learning from hard sparse route extraction; it is explicitly **not** a sparse-efficiency claim.
- `frozen_teacher_distill_eval.py` now prints training progress every `--progress-every` steps so long remote runs are observable.
- `scripts/run_exp009_next_proof_candidate.sh` exposes `SOFT_EVAL=1` and `ONLY_TASK_WRITE=1` toggles.
- `scripts/run_gpu_mission_colab.py` and `scripts/run_gpu_mission_kaggle.py` now stream subprocess stdout/stderr live instead of waiting for command completion, reducing opaque/no-output timeout risk.

Attempted to allocate Colab T4 after these changes, but Colab returned `Service Unavailable`. A100/H100/G4/L4 quota was already rejected in the prior attempts. `colab sessions` remains empty.

Recommended next approved GPU command when a GPU is available:

```bash
ONLY_TASK_WRITE=1 SOFT_EVAL=1 SKIP_TEACHER_SCORE=1 STUDENT_STEPS=600 BATCH_SIZE=4   TRAIN_DISTRACTORS='47 111 239 495 1007 2031'   scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-taskwrite-soft-4k-s600-b4
```

This is the cheapest next falsification/success test: no parser labels, no teacher gates, frozen 4k, continuous gates. If it beats controls, it proves no-parser-label task learning on the locked benchmark but must be reported honestly as not yet sparse-efficiency evidence. If it fails, retry the teacher-distilled no-parser-student candidate only after GPU availability returns.


## Update 2026-08-21T09:07:46 — Kaggle/Colab runner status

- Colab GPU allocation is still unavailable (`T4` returned Service Unavailable; higher accelerators quota-rejected earlier). No active Colab sessions.
- Fixed local runner bugs discovered while trying to use Kaggle/Colab safely:
  - nested remote f-string streaming bug in both Colab and Kaggle runners;
  - Kaggle runner now keeps default kernel title aligned with slug and can include only `data/exp009_ruler_style` plus `docs/paper_assets` instead of all `data`/`docs`.
- Kaggle smoke submission still failed before execution: `kaggle kernels push` returned `Expecting value: line 1 column 1 (char 0)` and no accessible kernel/logs appeared. This is now a platform/CLI blocker rather than experiment evidence.

Current useful empirical result remains the completed A100 negative:
`gpu/results/EXP-009-frozen-taskwrite-4k-a100-001.md` (`NO_BREAKTHROUGH`, accuracy 0.01855, exact 0.0).

Next non-wasteful action requires a working GPU backend. When available, run a **single cheap soft no-parser test** first; if it beats frozen controls, then do hard sparse/8k follow-up. If it fails, do not spend on broader sweeps.


## Update 2026-08-21T09:11:07 — stronger frozen controls added

Added two cheap, non-neural skeptical controls to the frozen JSONL baseline suite and regenerated all four frozen protocol reports:

- `budget_matched_evenly_spaced_sparse`: admits the same number of visible KEY/VALUE candidate mentions as the true write budget, spread across the context.
- `budget_matched_query_key_last_sparse`: a deliberately strong query-aware sparse heuristic that knows which keys will be queried and spends its write budget on the latest visible candidate mentions for those keys, but still cannot distinguish true `IS` writes from decoys (`MIGHT`, `NOT`, `SAYS`, `MENTIONED`).

Updated primary 4k multi-query controls:

- `latest_any_key_value`: accuracy `0.7177734375`, exact `0.015625`.
- `budget_matched_query_key_last_sparse`: accuracy `0.65625`, exact `0.0078125`.
- `budget_matched_last_candidate_sparse`: accuracy `0.6162109375`, exact `0.0`.

Updated 8k multi-query controls:

- `latest_any_key_value`: accuracy `0.6875`, exact `0.015625`.
- `budget_matched_query_key_last_sparse`: accuracy `0.65625`, exact `0.015625`.
- `budget_matched_last_candidate_sparse`: accuracy `0.611328125`, exact `0.0`.

This raises the bar against “maybe a simple sparse heuristic does this” while preserving the honest oracle boundary: `latest_true` remains a privileged symbolic parser upper bound, not a fair non-privileged control.


## Update 2026-08-21T09:19:16 — frozen run disconnect recovery added

To avoid repeating the previous failure mode (long GPU run lost before decisive artifacts), `experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py` now persists recovery state during the run:

- `run_state.json` is atomically updated at initialization, each training phase, each scoring phase, and completion.
- `*_checkpoint.pt` is saved after teacher/student/task-write training by default (`--no-save-checkpoints` is available only if disk is constrained).
- prediction JSONL files are flushed incrementally during frozen scoring (`--eval-flush-every`, default 16 rows).

Updated docs: `docs/next_proof_package_gpu_worker_runbook.md` and `docs/next_proof_package_gpu_mission_candidate.md`.

Validation: `python3 -m py_compile experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py`; full local tests `37 OK / 11 skipped`; package verifier OK.


## Update 2026-08-21T09:21:26 — learned dense baseline made result-safe

The learned dense/comparable-budget baseline path (`experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py --mode dense`) now has the same operational safeguards needed before spending GPU:

- progress prints (`--progress-every`) so remote runs do not look hung;
- invalid/non-value predictions become `__INVALID_TOKEN_<id>__` and count incorrect instead of crashing;
- run-state breadcrumbs next to the prediction file;
- post-training checkpoint by default (`--save-checkpoint` / `--no-save-checkpoint`, optional `--checkpoint-out`);
- flushed prediction JSONL writes (`--eval-flush-every`).

This does not spend GPU and does not add empirical dense-baseline evidence yet, but it makes the fair learned dense baseline command safer to run only if the weak-candidate result becomes promising or a reviewer table requires it.

Validation: py_compile OK; full local tests `38 OK / 11 skipped`; package verifier OK.


## Update 2026-08-21T09:32:24 — checkpoint scoring-only recovery added

`frozen_teacher_distill_eval.py` now supports scoring a saved checkpoint without retraining:

```bash
--score-checkpoint <path> --score-checkpoint-name student_teacher_distilled_frozen
```

This closes another GPU-waste failure mode: if Colab/Kaggle disconnects after training writes `*_checkpoint.pt` but before frozen reports/proof summaries, the next runtime can score the checkpoint on the frozen JSONL heldout instead of repeating the full training phase. The runbook and candidate mission docs include the recovery command.


## Update 2026-08-21T12:53:11 — backend blocker after allowed preflight

Preflight allowed one recovery-safe run, but backend attempts failed before decisive CUDA artifacts:

- Colab T4: `colab new -s research_worker --gpu T4` failed with `Service Unavailable`; no active session remains.
- Kaggle: `EXP-009-frozen-weak-kaggle-studentonly-001` failed before accessible execution/logs (`kaggle kernels push` returned `Expecting value: line 1 column 1 (char 0)` and status/log calls returned `kernels.get` permission denied).

Details: `docs/exp009_current_gpu_backend_blocker.md` and `gpu/results/EXP-009-frozen-weak-kaggle-studentonly-001.md`.
