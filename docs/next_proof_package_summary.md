> **Archival note (2026-08-29):** This document reflects a pre-breakthrough / pre-canonical-manuscript phase of the project. For current paper status, start from `paper/full_draft_v1.tex`, `paper_ingredients/00_START_HERE.md`, and `paper_ingredients/02_strategy_and_claims/current_state_summary.md`.

# Next Proof Package Summary

Current state: partial proof-package upgrade completed without GPU spend.

## New research-grade additions

- Frozen EXP-009 RULER-style evaluation protocol: `exp009_ruler_style_frozen_v1`.
- Dataset provenance locked by SHA-256 for `heldout_hard_4k_single_query.jsonl`.
- Stronger budget-matched random sparse control added and tested.
- Protocol report written to `docs/paper_assets/exp009_frozen_eval_protocol_report.json`.

## Why this matters

This directly addresses priority (2) from the active goal: fixed benchmark-style evaluation. It also improves priority (3) with a budget-matched sparse baseline showing that matching oracle write count is not enough.

## Not yet complete

- Privileged route supervision is weakened by prior teacher-distill code but not newly improved in this pass.
- No new GPU neural run has been launched.
- No new generalization jump or end-to-end speed result yet.

Recommended next action: a single small GPU/Colab run that evaluates teacher-distilled or reduced-supervision EXP-009 predictions through the frozen protocol.


## Additional bridge now ready

- Added `text_tokenizer.py` to convert frozen RULER-style text back into EXP-009 model token ids.
- Added `neural_frozen_eval.py` so the next GPU run can train once, write prediction JSONL, and score through the frozen protocol.
- Also locked the complete multi-query heldout (`heldout_hard_4k.jsonl`, SHA-256 `59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec`).

This prepares the exact small GPU experiment needed to test weaker route supervision (`0.05`, then optionally `0`/`0.01`) without inventing new tasks.


## Teacher-distilled route removal path

Added `frozen_teacher_distill_eval.py`, which is now the preferred next GPU command. It evaluates three paper-facing roles under the frozen protocol: reduced-supervision teacher, student trained from teacher gates with no parser route labels, and optional task+write negative control. Candidate command and success criteria are documented in `docs/next_proof_package_gpu_mission_candidate.md`.


## Weak candidate labels added

`frozen_teacher_distill_eval.py` now has `--teacher-label-source weak_candidates`, which avoids true parser write labels by marking all visible KEY/VALUE mention values, including decoys. This makes the next GPU run a stronger test of whether task loss can disambiguate memory admission before distilling gates to a student with no parser route labels.


## Stronger sparse controls and manifest

Added first-candidate and last-candidate budget-matched sparse heuristic controls. On the multi-query frozen heldout, even the best budget-matched heuristic reaches only 0.6162 accuracy and 0.0 exact sequence match; the strongest non-privileged shortcut remains `latest_any_key_value` at 0.7178 accuracy / 0.0156 exact. A consolidated manifest is now in `docs/next_proof_package_manifest.md`.


## Efficiency accounting prepared

Frozen neural reports now include timing and route/write-rate metrics (`frozen_eval_ms_per_row`, `frozen_eval_tokens_per_s`, `mean_write_rate`, `ideal_write_rate`). The reports explicitly caveat that this is dense Python recurrent forward plus router/write accounting, not an optimized sparse-kernel speed claim.


## Discovery campaign opened, no jobs submitted

Created bounded discovery campaign `dc_df95fe6ac269` for the next GPU step. It records the weak-candidate primary run and reduced-parser fallback with `execute=False`; usage remains 0 submitted jobs / 0 GPU hours. Details are in `docs/next_proof_package_discovery_campaign.md`.


## Route event-set audit metrics

Frozen neural reports now include route precision/recall/F1 and exact event-set match against parser labels as an evaluation-only audit. This prepares the next GPU run to assess whether predicted routes are suitable for exact/near-exact sparse execution, not just whether answer accuracy is high.


## Post-run proof summarizer

Added `scripts/summarize_exp009_frozen_reports.py`, a torch-free post-GPU summarizer that compares generated frozen neural reports against locked controls and emits a clear PROMISING/NO_BREAKTHROUGH decision table. Candidate GPU mission docs now include the summary command.


## 8k length-generalization split prepared

Generated frozen EXP-009 RULER-style 8k heldout files and protocol reports. The strongest non-privileged 8k multi-query control is `latest_any_key_value` at 0.6875 accuracy / 0.0156 exact, while budget-matched sparse heuristics remain below it with 0 exact. Candidate GPU mission docs now include an optional evaluate-8k follow-up after 4k success.


## Pre-GPU audit complete

Added `docs/paper_assets/exp009_frozen_protocol_index.md` and `docs/next_proof_package_pre_gpu_audit.md`. The audit says the local package is ready for exactly one small GPU run, but not a completed breakthrough until the no-parser-label student beats frozen controls.


## Package verifier added

Added `scripts/verify_next_proof_package.py`, a torch-free integrity verifier for the local proof package. It checks dataset hashes, protocol reports, required files, mission candidate status, and discovery credit-conservation notes. Current verifier result: OK.


## One-shot GPU runner

Added `scripts/run_exp009_next_proof_candidate.sh`, which runs the primary weak-candidate teacher-distill experiment and immediately summarizes reports against frozen controls. It intentionally does not run the parser fallback. Current verifier result: OK with 12 required files.


## Breakthrough gate added

Added `scripts/check_exp009_breakthrough.py` and integrated it into the one-shot runner. After the GPU run, it writes `breakthrough_decision.json` with BREAKTHROUGH_CANDIDATE or NO_BREAKTHROUGH based on student-vs-control performance, no parser route-target use, and route-quality gates. Current verifier result: OK with 13 required files.


## CUDA fail-fast guard

Added `--require-cuda` defaults to GPU-facing EXP-009 frozen eval scripts and a CUDA preflight to the one-shot runner, preventing accidental CPU fallback for paper-facing proof runs.


## Tiny CUDA smoke mode

Added `PROOF_SMOKE=1` support to the one-shot runner and `--max-eval-rows` to frozen eval scripts. This enables a 2-step/2-row CUDA mechanical smoke before the full run, reducing the risk of wasting GPU credits on setup errors. Smoke artifacts are not paper evidence.


## GPU worker runbook + env provenance

Added `docs/next_proof_package_gpu_worker_runbook.md`. The one-shot runner now writes `env_probe.json` with Python/Torch/CUDA/device/git provenance before training. Current verifier result: OK with 14 required files.


## Supporting EXP-013 16k teacher-distillation result recovered

Recovered and summarized the completed Kaggle run `gpu/results/EXP-013-run-002.md` / `saipittala/exp013-teacher16k-002`. In the online synthetic evaluator, a student trained from teacher gates (not parser route targets directly) reached exact/query accuracy 1.0 at ~4k, ~8k, and ~16k sequence lengths, with write rate matching the ideal sparse rate down to ~0.000722 at ~16k. The task+write/no-teacher control remained at 0 accuracy. This is useful generalization and reduced-supervision support, but it is **not** the decisive frozen JSONL breakthrough because the teacher is parser-calibrated and the scoring is not the frozen RULER-style JSONL protocol. Details: `docs/exp013_teacher16k_kaggle_note.md`; extracted rows: `docs/paper_assets/exp013_teacher16k_kaggle_summary_rows.json`.


## Learned dense baseline path hardened

The fair learned dense baseline command in `neural_frozen_eval.py --mode dense` now has progress printing, checkpoint/run-state breadcrumbs, flushed prediction output, and invalid-token handling. This is a no-GPU local hardening step: it prepares the comparable learned dense baseline for a single later run if the weak-candidate frozen student is promising or a reviewer asks for the table, without spending credits now.


## Objective audit added

Added a torch-free package/objective audit: `scripts/audit_next_proof_package.py`. It writes `docs/next_proof_package_objective_audit.md` and `docs/paper_assets/next_proof_package_objective_audit.json`, explicitly mapping the active objective to evidence status. Current audit status is `BLOCKED_ON_DECISIVE_FROZEN_GPU_RESULT`: frozen protocol is met, stronger baselines are partly met/locked, EXP-013 is supporting-only 16k generalization evidence, efficiency accounting is instrumented-not-proven, and the decisive frozen no-parser-label student success is still missing.


## Reproducible artifact index added

Added `scripts/build_next_proof_artifact_index.py`, which writes `docs/next_proof_artifact_index.md` and `docs/paper_assets/next_proof_artifact_index.json`. The index records SHA-256 hashes, sizes, roles, and claim boundaries for frozen datasets/reports, scoring code, runner scripts, supporting EXP-013 evidence, and the negative task-write result. Current index status is `NO_DECISIVE_FROZEN_BREAKTHROUGH_ARTIFACT`, preserving the key blocker while making the package easier to audit/reproduce.


## Cheap chunk-memory controls added

Added two non-neural chunk/local-window baselines to the frozen control suite: `chunk_memory_64` and `chunk_memory_256`. They parse visible KEY/VALUE mentions but can only answer from a bounded recent segment window and do not know true-write operators. On the 4k multi-query heldout they reach 0.5000 and 0.5156 accuracy respectively with 0 exact sequence match; on 8k they both reach 0.5000 accuracy with 0 exact. This cheaply addresses the “maybe a local attention/chunk-memory heuristic solves it” objection without GPU spend.


## Pre-relaunch run-directory inspector added

Added `scripts/inspect_exp009_run_dir.py`, a torch-free recovery tool that inspects EXP-009 run directories for `env_probe.json`, `run_state.json`, checkpoints, predictions, reports, proof summaries, and breakthrough decisions. It emits a conservative recommendation such as `RUN_SUMMARIZER_ONLY`, `RUN_BREAKTHROUGH_GATE_ONLY`, `STOP_NO_BREAKTHROUGH_RECORDED`, or `NO_RECOVERABLE_ARTIFACTS`. Current primary-run inspection (`docs/exp009_primary_run_dir_inspection.md`) reports no recoverable artifacts for `gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005`, so a fresh small GPU run is justified only when a backend is available.


## Checkpoint scoring-only recovery added

The primary frozen teacher-distillation runner now supports `--score-checkpoint` and `--score-checkpoint-name`, allowing a saved `*_checkpoint.pt` to be scored on the frozen JSONL heldout without retraining. This is a credit-conservation safeguard for Colab/Kaggle disconnects after training but before report generation; it does not change the proof protocol.


## Recovery-safe launch wrapper added

Added `scripts/run_exp009_recovery_safe_candidate.sh`, which runs the run-directory inspector before launching the primary GPU candidate. It only proceeds when the recommendation is `NO_RECOVERABLE_ARTIFACTS`; otherwise it refuses duplicate GPU training and points the worker toward summarization, breakthrough gating, prediction scoring, or checkpoint recovery. This is the preferred launch path for the next GPU attempt.


## GPU spend preflight added

Added `scripts/preflight_exp009_gpu_spend.py`, a torch-free GO/NO-GO gate to run immediately before using Colab/Kaggle. It combines the objective audit, run-directory inspection, and optional `colab sessions` check. Current preflight output (`docs/exp009_gpu_spend_preflight.md`) says `ALLOW_ONE_FRESH_RECOVERY_SAFE_GPU_RUN` because the objective remains blocked only on the decisive frozen GPU result, no recoverable artifacts are present in the primary target directory, and no active Colab session is reported. The command it recommends is the recovery-safe wrapper, not the raw runner.


## Current GPU backend blocker documented

Attempted to proceed past the local preflight. Colab T4 allocation failed with `Service Unavailable`, and a credit-conscious Kaggle student-only mission failed before accessible execution/logs (`kaggle kernels push`: `Expecting value: line 1 column 1 (char 0)`, then `kernels.get` permission denied). No CUDA output or frozen breakthrough artifact was produced. Details are preserved in `docs/exp009_current_gpu_backend_blocker.md` and `gpu/results/EXP-009-frozen-weak-kaggle-studentonly-001.md`.

## Decisive 4k frozen weak-candidate breakthrough artifact

Kaggle mission `EXP-009-frozen-weak-kaggle-regen-003` completed successfully after regenerating the locked 4k multi-query JSONL in-kernel. The local run directory `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/` now contains `student_teacher_distilled_frozen_report.json`, predictions, proof summary, environment probe, and `breakthrough_decision.json` with status `BREAKTHROUGH_CANDIDATE`.

Key result: the student trained without parser route-target labels scored accuracy `1.0` and exact sequence match `1.0` on the frozen 4k multi-query protocol, beating the strongest non-privileged control (`latest_any_key_value`, accuracy `0.7177734375`, exact `0.015625`). The student report records `student_uses_parser_route_target=false`, `teacher_label_source=weak_candidates`, `teacher_route_supervision=0.05`, route F1 `0.9922480620155039`, route exact event-set match `0.84375`, and mean write rate `0.0028140151480329223`. Details: `docs/exp009_frozen_weak_kaggle_regen_003_note.md`.

Claim boundary: this satisfies the decisive 4k frozen no-parser-label breakthrough gate, but it remains a dense Python timing/accounting result rather than an optimized sparse-kernel speedup claim; 8k frozen generalization remains optional follow-up.
