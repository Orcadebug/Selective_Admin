> **Archival note (2026-08-29):** This document reflects a pre-breakthrough / pre-canonical-manuscript phase of the project. For current paper status, start from `paper/full_draft_v1.tex`, `paper_ingredients/00_START_HERE.md`, and `paper_ingredients/02_strategy_and_claims/current_state_summary.md`.

# EXP-009 Current GPU Backend Blocker

Updated: 2026-08-21

## Status

The local package is ready for one recovery-safe frozen weak-candidate/no-parser-label GPU run, but available remote backends failed before producing decisive artifacts.

## Latest backend attempts

### Colab T4 allocation

Command attempted:

```bash
colab new -s research_worker --gpu T4
```

Result: failed before runtime allocation with Colab service unavailable.

Preserved log:

```text
codex_outputs/exp009_colab_new_t4_attempt2.log
```

Key error:

```text
ColabRequestError: Failed to issue request POST ... variant=GPU&accelerator=T4: Service Unavailable
```

Latest `colab sessions` check still reports no active sessions.

### Kaggle P100 attempt

Mission:

```text
gpu/missions/done/EXP-009-frozen-weak-kaggle-studentonly-001.md
```

Result file:

```text
gpu/results/EXP-009-frozen-weak-kaggle-studentonly-001.md
```

Command inside mission:

```bash
SKIP_TEACHER_SCORE=1 TEACHER_STEPS=350 STUDENT_STEPS=350 BATCH_SIZE=1 TRAIN_DISTRACTORS='47 111 239 495 1007 2031 4079' scripts/run_exp009_recovery_safe_candidate.sh gpu/results/EXP-009-frozen-weak-kaggle-studentonly-001
```

Result: failed before accessible execution/logs. Kaggle push returned:

```text
Expecting value: line 1 column 1 (char 0)
```

and repeated status/log calls returned:

```text
Permission 'kernels.get' was denied
```

No CUDA output, no frozen report, and no `breakthrough_decision.json` were produced.

## Current decision

Do **not** mark the research goal complete. The decisive frozen no-parser-label/weak-candidate result is still missing.

The next useful action requires one of:

1. a working Colab GPU allocation, then run:

```bash
SKIP_TEACHER_SCORE=1 INCLUDE_TASK_WRITE=1 bash scripts/run_exp009_recovery_safe_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

2. a fixed/accessible Kaggle kernel submission path;
3. another CUDA backend where the repository can be synced and the recovery-safe command can run.

Until then, only local torch-free documentation/audit improvements remain possible.

## Resolution update: Kaggle regen-003 succeeded

After the failed backend attempts above, the Kaggle path was fixed by minimizing bundled assets, regenerating the frozen 4k JSONL/protocol report in-kernel, and invoking shell wrappers through `bash` so executable bits were not required after zip extraction. Mission `EXP-009-frozen-weak-kaggle-regen-003` completed with `Status: pass` and produced `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json` with `ok=true`.

This document is retained as provenance for the earlier backend blocker, but it is no longer the active blocker for the 4k frozen proof.
