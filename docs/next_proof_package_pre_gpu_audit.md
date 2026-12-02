# Next Proof Package Pre-GPU Audit

Updated: 2026-08-20T03:29:01

## Objective audit

| Goal requirement | Current status | Evidence |
|---|---|---|
| 1. Weaken/remove privileged routing | **GPU-ready, not yet empirically validated** | `frozen_teacher_distill_eval.py` supports `--teacher-label-source weak_candidates`; student has no parser `route_target` loss. |
| 2. Frozen benchmark-style eval | **Satisfied locally** | `frozen_eval_protocol.py`; 4k/8k JSONL SHA-256 reports; `docs/paper_assets/exp009_frozen_protocol_index.md`. |
| 3. Stronger fair baselines | **Improved locally** | latest-any-key-value, first/majority/ignore-key, budget-matched random/first/last sparse controls. |
| 4. One generalization jump | **Prepared, needs GPU result** | 8k frozen heldout split and optional eval command prepared. |
| 5. Efficiency / predicted-route accounting | **Instrumentation prepared, not a speed claim yet** | frozen neural reports include write-rate, timing, and route event-set precision/recall/F1/exact-set audit. |
| Conserve credits | **Satisfied so far** | Discovery campaign records candidates with `execute=False`; jobs submitted 0; GPU hours 0. |

## Go / no-go

The local proof package is ready for exactly one small GPU run. It is **not** a completed breakthrough until `student_teacher_distilled_frozen` is evaluated on the frozen heldout and beats locked non-privileged controls.

Recommended next command: use the primary weak-candidate command in `docs/next_proof_package_gpu_mission_candidate.md`.

Stop after that command unless one of these is true:

1. It is a promising result and a single 8k follow-up is justified.
2. It fails mechanically and the reduced-parser fallback is needed to diagnose.
3. The user explicitly approves additional GPU spend.
