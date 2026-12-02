# Next Proof Package Colab Status

Updated: 2026-08-20T16:52:14

## Current Colab state

No active Colab sessions are running. The A100 session `research_worker_a100` was stopped on user request.

## What happened

1. Fixed `scripts/colab_cli_wrapper.py` so the Colab runner is syntactically valid.
2. Launched a T4 Colab smoke for EXP-009.
   - `gpu/results/EXP-009-smoke-colab-001.md`: failed because smoke model predicted a non-value token and frozen prediction rendering crashed.
3. Patched `experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py` so invalid/non-value token predictions are written as `__INVALID_TOKEN_<id>__` and counted incorrect instead of crashing.
4. Re-ran smoke on T4.
   - `gpu/results/EXP-009-smoke-colab-002.md`: passed mechanically; produced smoke `NO_BREAKTHROUGH` as expected for 2 train steps / 2 rows.
5. Tried the full primary T4 run.
   - `gpu/results/EXP-009-full-colab-001.md`: failed operationally after ~2 hours with Colab CLI output timeout/session loss before result artifacts were produced.
6. Started an A100 retry, then immediately cancelled/stopped it on user request.
   - Mission moved to `gpu/missions/cancelled/EXP-009-full-colab-a100-002.md`.
   - `codex_outputs/exp009_full_colab_a100_002_runner.log` is empty because the wrapper call was aborted before writing a local result.

## Current blocker

The research-grade proof result is still missing. Required artifact remains:

```text
gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/breakthrough_decision.json
```

## Recommended next GPU action when approved

Restart an A100 or L4/T4 session and run the primary command, but only while the user is available or after they explicitly allow unattended execution:

```bash
scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

Do not run fallback parser-label or 8k follow-up until the primary decision file exists and is inspected.
