# Final Publication Tables — SparseKDA Temporal Write Sparsification

Scope: current paper-facing evidence for EXP-007, the minimal learned-alpha SparseKDA bridge. All claims are bounded to synthetic/control-language corrected overwrite retrieval with calibrated route supervision unless explicitly stated.

## Common EXP-007 task settings

Task grammar:

```text
REMEMBER slot IS value      # true write
MENTION slot IS value       # decoy, no write
REMEMBER slot MAYBE value   # decoy, no write
WHAT slot                   # query
```

Corrected online overwrite target: after an overwrite event for a slot, immediate/future queries must return the latest value. Value tokens can also appear as distractors (`value_distractor_frac=0.25`), so strict token-identity payload routing fails. Preferred sparse route: `router_only` with hard threshold `0.1`.

## Table 1 — Corrected 2k robustness

Train lengths: distractors 47/111/239/495/1007 (or 2031 included for some runs as noted in result files). Eval length: distractors 2031, seq_len2127. Model: one-layer learned-alpha mini SparseKDA, d_model128, d_key64, d_value64, 8 slots, 4 initial queries + 4 overwrite queries, 8 decoys, 4 overwrites. Ideal event write rate: 12/2127 = 0.00564.

| Run | Seed | Eval seq | Eval sample | Model | Exact | Query acc | Seq failures | Query failures | Write rate |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| EXP-007-run-020 | 100 | 2127 | 24 seq / 192 queries | oracle_event | 1.0000 | 1.0000 | 0/24 | 0/192 | 0.00564 |
| EXP-007-run-020 | 100 | 2127 | 24 seq / 192 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/24 | 0/192 | 0.00744 |
| EXP-007-run-021 | 101 | 2127 | 24 seq / 192 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/24 | 0/192 | 0.00739 |
| EXP-007-run-022 | 102 | 2127 | 24 seq / 192 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/24 | 0/192 | 0.00776 |
| EXP-007-run-020 | 100 | 2127 | 24 seq / 192 queries | random_writer | 0.0000 | failed | 24/24 | failed | matched/sparse |
| EXP-007-run-020 | 100 | 2127 | 24 seq / 192 queries | payload_no_context | 0.0000 | failed | 24/24 | failed | dense value writes |

Aggregate calibrated_sparse: 0/72 sequence failures, 0/576 query failures, mean write rate 0.00753 (~1.33x oracle). With zero observed failures, rule-of-three upper bounds are approximately 4.2% sequence failure rate and 0.52% query failure rate over this eval distribution.

## Table 2 — Corrected 4k robustness and larger eval

Train lengths: distractors 47/111/239/495/1007/2031. Eval length: distractors 4079, seq_len4175. Same model/task settings as Table 1. Ideal event write rate: 12/4175 = 0.00287.

| Run | Seed | Eval seq | Eval sample | Model | Exact | Query acc | Seq failures | Query failures | Write rate |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| EXP-007-run-024 | 104 | 4175 | 8 seq / 64 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/8 | 0/64 | 0.00377 |
| EXP-007-run-025 | 105 | 4175 | 8 seq / 64 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/8 | 0/64 | 0.00368 |
| EXP-007-run-026 | 106 | 4175 | 8 seq / 64 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/8 | 0/64 | 0.00395 |
| EXP-007-run-028 | 107 | 4175 | 32 seq / 256 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00396 |
| EXP-007-run-029 | 108 | 4175 | 128 seq / 1024 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/128 | 0/1024 | 0.00386 |
| EXP-007-run-029 | 108 | 4175 | 128 seq / 1024 queries | random_writer | 0.0000 | 0.0195 | 128/128 | 1004/1024 | 0.00284 |
| EXP-007-run-029 | 108 | 4175 | 128 seq / 1024 queries | payload_no_context | 0.0000 | 0.5527 | 128/128 | 458/1024 | 0.24909 |

Aggregate calibrated_sparse small-eval seeds 104/105/106: 0/24 sequence failures, 0/192 query failures, mean write rate 0.00380 (~1.32x oracle). Larger run-029 alone: 0/128 sequence failures and 0/1024 query failures; rule-of-three upper bounds approximately 2.3% sequence failure and 0.29% query failure over that eval distribution.

## Table 3 — Route-combine ablation

EXP-007-run-016, corrected overwrite task, seq_len591.

| Route combine | Exact | Query acc | Write rate | Interpretation |
|---|---:|---:|---:|---|
| beta_only | 0.9167 | 0.9896 | 0.3058 | native beta alone is not a sparse event detector; many distractors are written |
| router_only | 1.0000 | 1.0000 | 0.0264 | contextual event router gives sparse exact writes |
| router_beta | 1.0000 | 1.0000 | 0.0264 | comparable to router_only; router is the main effective component in this setup |

## Table 4 — Sparse execution timing caveated benchmark

EXP-007-run-027. Important caveat: exact sparse execution uses identity alpha and known event/query positions. It exactly matches dense event-gated logits under those assumptions; it does not solve learned-alpha sparse skipping or generic LM inference acceleration.

| Seq len | Dense all recurrent ms | Dense event-gated ms | Sparse event/query ms | Speedup vs dense all | Max logit error |
|---:|---:|---:|---:|---:|---:|
| 2103 | 1243.24 | not primary | 8.13 | 152.83x | ~1e-6 |
| 4151 | 2570.54 | 2640.18 | 9.75 | 263.55x | 9.54e-7 |

## Table 5 — Weak-supervision probe

EXP-007-run-030, seq_len2127. `distilled_sparse` still uses direct route labels, but at a 4x lower BCE weight (0.05 vs 0.2).

| Model | Route-label weight | Exact | Query acc | Write rate | Claim |
|---|---:|---:|---:|---:|---|
| calibrated_sparse | 0.20 | 1.0000 | 1.0000 | 0.00735 | standard calibrated route |
| distilled_sparse | 0.05 | 1.0000 | 1.0000 | 0.00735 | reduced route-label pressure works in this seed |
| task_write | 0.00 + write penalty | 0.0000 | 0.0000 | 0.00004 | task/write loss collapses to no writes |
| random_writer | matched sparse | 0.0000 | 0.0104 | 0.00580 | matched sparse random writes fail |
| payload_no_context | token/value identity | 0.0000 | 0.5625 | 0.24555 | no-context value writes fail exact |

## Table addendum — Provenance-enabled 4k rerun

EXP-007-run-033 is the first 4k accuracy rerun after validating the provenance-enabled runner. It should be cited in reproducibility-sensitive contexts because its result file includes exact command, local code hashes, and remote Python/Torch/CUDA/GPU metadata.

| Run | Seed | Eval seq | Eval sample | Model | Exact | Query acc | Seq failures | Query failures | Write rate | Provenance |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| EXP-007-run-033 | 111 | 4175 | 32 seq / 256 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00379 | code hashes + Python/Torch/CUDA/GPU |
| EXP-007-run-033 | 111 | 4175 | 32 seq / 256 queries | random_writer | 0.0000 | 0.0039 | 32/32 | 255/256 | 0.00296 | same |
| EXP-007-run-033 | 111 | 4175 | 32 seq / 256 queries | payload_no_context | 0.0000 | 0.5547 | 32/32 | 114/256 | 0.24971 | same |

Run-033 environment: Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. Code hashes: `train_eval.py` aaf5def871d7bb0c; `sparse_forward_benchmark.py` 8a2b716f3decb8bd; `run_gpu_mission_colab.py` 69519dd4cf1d16f5.

## Table addendum — Provenance-enabled 4k reruns aggregate

Provenance-enabled 4k reruns now include seeds 111 and 112 with exact command, code hashes, and remote environment metadata.

| Run | Seed | Eval seq | Eval sample | Model | Exact | Query acc | Seq failures | Query failures | Write rate | Provenance |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| EXP-007-run-033 | 111 | 4175 | 32 seq / 256 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00379 | code hashes + Python/Torch/CUDA/GPU |
| EXP-007-run-034 | 112 | 4175 | 32 seq / 256 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00402 | code hashes + Python/Torch/CUDA/GPU |
| EXP-007-run-034 | 112 | 4175 | 32 seq / 256 queries | random_writer | 0.0000 | 0.0195 | 32/32 | 251/256 | 0.00295 | same |
| EXP-007-run-034 | 112 | 4175 | 32 seq / 256 queries | payload_no_context | 0.0000 | 0.5625 | 32/32 | 112/256 | 0.24976 | same |

Aggregate provenance-enabled calibrated_sparse reruns: 0/64 sequence failures, 0/512 query failures, mean write rate 0.00391. Rule-of-three upper bounds: approximately 4.7% sequence failure and 0.59% query failure over this 4k eval distribution.

## Table addendum — Completed 3-seed provenance-enabled 4k reruns

Provenance-enabled 4k reruns now include seeds 111/112/113 with exact commands, code hashes, and remote environment metadata.

| Run | Seed | Eval seq | Eval sample | Model | Exact | Query acc | Seq failures | Query failures | Write rate | Provenance |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| EXP-007-run-033 | 111 | 4175 | 32 seq / 256 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00379 | code hashes + Python/Torch/CUDA/GPU |
| EXP-007-run-034 | 112 | 4175 | 32 seq / 256 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00402 | code hashes + Python/Torch/CUDA/GPU |
| EXP-007-run-035 | 113 | 4175 | 32 seq / 256 queries | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00388 | code hashes + Python/Torch/CUDA/GPU |

Aggregate provenance-enabled calibrated_sparse reruns: 0/96 sequence failures, 0/768 query failures, mean write_rate ≈0.00390. Rule-of-three upper bounds: approximately 3.1% sequence failure and 0.39% query failure over this 4k eval distribution.

## Table addendum — Predicted-route sparse timing pilot

EXP-007-run-038 is the first successful predicted-write-route sparse timing result. It should not replace the exact oracle-position timing table; it is an intermediate end-to-end accounting result that includes router scanning overhead and exposes route false positives.

| Run | Seq len | Dense all ms | Pred sparse total ms | Speedup incl router | True write | Pred write | FP/FN | Max logit err | Caveat |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| EXP-007-run-038 | 2127 | 1242.37 | 642.06 | 1.93x | 0.00564 | 0.00752 | 0.00188 / 0.0 | 26.37 | predicted writes, task-known queries, identity alpha |
| EXP-007-run-038 | 4175 | 2482.17 | 1249.79 | 1.99x | 0.00287 | 0.00347 | 0.00060 / 0.0 | 20.79 | predicted writes, task-known queries, identity alpha |

Takeaway: predicted sparse execution is now implemented and gives ~2x total speedup in the current Python benchmark, but threshold 0.1 has false-positive writes and does not exactly match dense event-gated logits. The exact ~264x figure remains an oracle/known-position component timing, not an end-to-end predicted-route result.

## Table addendum — Predicted-route threshold sweep

EXP-007-run-039 sweeps thresholds for predicted-write sparse timing at seq_len4175. No threshold recovered exact dense-event-gated logits. The best speedup remains about 2x including router overhead, but route false positives/false negatives remain a limitation.

| Threshold | Pred write | FP | FN | Speedup incl router | Max logit err | Conclusion |
|---:|---:|---:|---:|---:|---:|---|
| 0.1 | 0.00401 | 0.00114 | 0.00000 | 1.99x | 23.01 | extra writes |
| 0.2--0.7 | 0.00389 | 0.00102 | 0.00000 | ~1.95--2.03x | 23.08 | same route plateau |
| 0.9 | 0.00000 | 0.00000 | 0.00287 | 2.05x | 20.63 | misses all writes |

Paper-safe takeaway: predicted-route sparse execution is implemented and gives nontrivial speedup, but exact predicted-route sparse execution is not solved. The known-position timing remains a component upper bound, while run-039 is an honest end-to-end predicted-route pilot.

## Table addendum — Predicted-route top-k calibration

EXP-007-run-040 tests top-k route selection at seq_len4175. Even when selecting the known event count k=12, the router does not exactly recover the oracle event set.

| Selection | Pred write | FP | FN | Speedup incl router | Max logit err | Conclusion |
|---|---:|---:|---:|---:|---:|---|
| threshold 0.1 | 0.00389 | 0.00102 | 0.00000 | 1.98x | 25.04 | all true writes plus extra writes |
| top-k 12 | 0.00287 | 0.00060 | 0.00060 | 2.02x | 25.99 | correct count but some wrong positions |
| top-k 15 | 0.00359 | 0.00078 | 0.00006 | 1.95x | 25.17 | near zero FN but extra writes |
| top-k 16 | 0.00383 | 0.00096 | 0.00000 | 1.96x | 25.37 | no FN but extra writes |

Paper-safe takeaway: the predicted-route sparse path now handles threshold and top-k selection, but neither gives exact event-set recovery. Route calibration/ranking is the next bottleneck for exact predicted sparse execution.

## Table addendum — Teacher-student route distillation

EXP-007-run-041 is the first positive teacher-student route-distillation result. The teacher uses parser-calibrated labels; the student uses teacher gate outputs only.

| Seq len | Model | Exact | Query acc | Write rate | Claim boundary |
|---:|---|---:|---:|---:|---|
| 2127 | teacher_calibrated | 1.0000 | 1.0000 | 0.00776 | calibrated teacher |
| 2127 | student_teacher_distilled | 1.0000 | 1.0000 | 0.00776 | student uses teacher gates, not parser labels |
| 2127 | task_write | 0.0000 | 0.0156 | 0.01023 | task/write-only fails |
| 4175 | teacher_calibrated | 1.0000 | 1.0000 | 0.00385 | calibrated teacher |
| 4175 | student_teacher_distilled | 1.0000 | 1.0000 | 0.00386 | student uses teacher gates, not parser labels |
| 4175 | task_write | 0.0000 | 0.0078 | 0.00963 | task/write-only fails |

This strengthens the route-learning section as a teacher-distillation proof of transfer. It does not establish label-free route discovery because the teacher still depends on calibrated route labels.

## Table addendum — EXP-008 closer FG2-style bridge

EXP-008-run-002 is the first successful closer FG2/GDN-style integration pilot. It uses channelwise beta and FG2-like key scaling while keeping the temporal sparse route separate.

| Seq len | Model | Exact | Query acc | Write rate | Interpretation |
|---:|---|---:|---:|---:|---|
| 2127 | dense_fg2 | 0.2500 | 0.8438 | 0.99624 | dense all-token channelwise-beta writes suffer interference |
| 2127 | calibrated_sparse | 1.0000 | 1.0000 | 0.00749 | sparse temporal route exact with near-event writes |
| 4175 | dense_fg2 | 0.0625 | 0.8125 | 0.99808 | dense exact match worsens at 4k |
| 4175 | calibrated_sparse | 1.0000 | 1.0000 | 0.00377 | sparse temporal route remains exact |

Safe claim: temporal sparse write routing composes with a closer channelwise-beta FG2-style recurrent memory prototype on the corrected overwrite benchmark. Unsafe claim: official FG2-GDN integration or chunkwise-parallel production speedup is proven.

## Table addendum — EXP-008 route-combine ablation

EXP-008-run-003 shows that native channelwise beta does not by itself become a sparse event selector.

| Route combine | Seq len | Exact | Query acc | Write rate | Conclusion |
|---|---:|---:|---:|---:|---|
| beta_only | 2127 | 0.6250 | 0.9219 | 0.26434 | over-writes distractors, not sparse |
| beta_only | 4175 | 0.4375 | 0.9219 | 0.25988 | over-writes distractors, exact worsens |
| router_only | 4175 | 1.0000 | 1.0000 | 0.00377 | from run-002; separate route works |
| router_beta | 4175 | 1.0000 | 1.0000 | 0.00383 | router controls sparsity; beta can modulate writes |

This is important for the paper: temporal sparse routing is not merely thresholding FG2/GDN's existing beta gate.

## Table addendum — EXP-008 4k multi-seed robustness

EXP-008 now has a three-seed 4k robustness aggregate for the closer channelwise-beta sparse bridge.

| Run | Seed | Seq len | Exact | Query acc | Seq failures | Query failures | Write rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-008-run-002 | 121 | 4175 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00377 |
| EXP-008-run-004 | 124 | 4175 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00380 |
| EXP-008-run-004 | 125 | 4175 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00377 |

Aggregate: 0/48 sequence failures, 0/384 query failures, mean write_rate≈0.00378. This is the main robustness support for the closer FG2-style architecture-prototype section.

## Table addendum — EXP-009 RULER-style mutable KV transfer pilot

EXP-009-run-001 is the first positive recognizable-transfer benchmark result using naturalized/RULER-style key-value templates.

| Run | Seq len | Model | Exact | Query acc | Write rate | Failure count | Claim boundary |
|---|---:|---|---:|---:|---:|---|---|
| EXP-009-run-001 | 2227 | dense | 0.0000 | 0.5078 | 0.99641 | 16/16 seq failed | dense all-token memory interferes |
| EXP-009-run-001 | 2227 | calibrated_sparse | 1.0000 | 1.0000 | 0.00539 | 0/16 seq, 0/128 query failures | RULER-style synthetic template, calibrated route |

This materially improves real-task transfer, but should be described as RULER-style/template transfer rather than official benchmark performance.

## Table addendum — EXP-009 4k RULER-style mutable KV transfer

EXP-009-run-002 scales the recognizable RULER-style mutable KV template benchmark to ~4k and adds route ablations.

| Run | Seq len | Route/model | Exact | Query acc | Failures | Write rate | Conclusion |
|---|---:|---|---:|---:|---|---:|---|
| EXP-009-run-002 | 4275 | dense | 0.0000 | 0.7109 | 16/16 seq, 37/128 queries | 0.99813 | dense all-token memory interferes |
| EXP-009-run-002 | 4275 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0/16 seq, 0/128 queries | 0.00281 | exact, ideal event writes |
| EXP-009-run-002 | 4275 | calibrated_sparse/beta_only | 0.5000 | 0.9062 | 8/16 seq, 12/128 queries | 0.29336 | native beta over-writes |
| EXP-009-run-002 | 4275 | calibrated_sparse/router_beta | 1.0000 | 1.0000 | 0/16 seq, 0/128 queries | 0.00281 | exact, ideal event writes |

This materially improves the real-transfer section. It should be described as RULER-style synthetic template transfer, not official RULER benchmark performance.

## Table addendum — EXP-009 4k multi-seed RULER-style transfer

EXP-009 now has a three-seed 4k robustness aggregate for the RULER-style mutable KV template transfer benchmark.

| Run | Seed | Seq len | Exact | Query acc | Seq failures | Query failures | Write rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-009-run-002 | 127 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00281 |
| EXP-009-run-003 | 130 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00282 |
| EXP-009-run-003 | 131 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00297 |

Aggregate: 0/48 sequence failures, 0/384 query failures, mean write_rate≈0.00287. This is the main robustness support for the recognizable-transfer section.

## Table addendum — EXP-009 8k scale pilot

| Run | Seed | Seq len | Exact | Query acc | Failures | Write rate | Claim boundary |
|---|---:|---:|---:|---:|---|---:|---|
| EXP-009-run-004 | 132 | 8371 | 1.0000 | 1.0000 | 0/8 seq, 0/64 queries | 0.00143 | single-seed 8k RULER-style synthetic template, calibrated route |

Ideal write rate is 12/8371=0.00143. This supports event-count scaling but should be marked as a pilot rather than a robust 8k benchmark.

## Table addendum — EXP-009 hard anti-shortcut decoys

| Run | Seq len | Setting | Route/model | Exact | Query acc | Failures | Write rate | Conclusion |
|---|---:|---|---|---:|---:|---|---:|---|
| EXP-009-run-005 | 4331 | hard_decoy_templates, 16 decoys, 50% value distractors | dense | 0.0000 | 0.5000 | 16/16 seq, 64/128 queries | 0.99815 | dense all-token memory interferes |
| EXP-009-run-005 | 4331 | hard_decoy_templates, 16 decoys, 50% value distractors | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0/16 seq, 0/128 queries | 0.00283 | exact, near-ideal event writes |
| EXP-009-run-005 | 4331 | hard_decoy_templates, 16 decoys, 50% value distractors | calibrated_sparse/beta_only | 0.0000 | 0.0156 | 16/16 seq, 126/128 queries | 0.00000 | beta gate is not reliable event selector |

This is the strongest anti-shortcut stress result for EXP-009, but remains calibrated synthetic-template evidence.

## Table addendum — EXP-009 teacher-student route transfer pilot

| Run | GPU | Seq len | Model | Exact | Query acc | Write rate | Claim boundary |
|---|---|---:|---|---:|---:|---:|---|
| EXP-009-run-006 | L4 | 2227 | teacher calibrated | 1.0000 | 1.0000 | 0.00539 | parser-calibrated teacher |
| EXP-009-run-006 | L4 | 2227 | student teacher-distilled | 1.0000 | 1.0000 | 0.00539 | route loss uses teacher gates only |
| EXP-009-run-006 | L4 | 2227 | task_write no-route-label | 0.0000 | 0.0000 | 0.00000 | negative control |

This supports route transfer on EXP-009, not label-free discovery.

## Table addendum — EXP-009 event-count W scaling pilot

| Run | GPU | W | True writes | Seq len | Exact | Query acc | Write rate | Ideal rate | Claim boundary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| EXP-009-run-007 | L4 | 0 | 8 | 4219 | 0.5000 | 0.8125 | 0.00190 | 0.00190 | ideal write rate but retrieval not robust |
| EXP-009-run-007 | L4 | 16 | 24 | 4443 | 1.0000 | 1.0000 | 0.00540 | 0.00540 | positive small pilot |
| EXP-009-run-007 | L4 | 32 | 40 | 4667 | 1.0000 | 1.0000 | 0.00857 | 0.00857 | positive small pilot |

This provides partial event-count scaling evidence. It should be reported as a pilot; W=0 is a negative/undertrained case and the sample size is small.

## Table addendum — EXP-010/011 same-window span and hard-decoy pilots

EXP-010-run-002 and EXP-011-run-001 provide the current cleanest next-package pilot evidence for the claim that bigger windows alone are insufficient: dense and routed policies see the same contexts, but dense mutates recurrent memory at almost every token and fails, while routed sparse writes near the true event count and stays exact.

| Run/setting | Policy | Seq len | Exact | Query acc | Write rate | Caveat |
|---|---|---:|---:|---:|---:|---|
| EXP-010 4k | dense all-token | 4275 | 0.0000 | 0.5000 | 0.99813 | pilot, synthetic RULER-style |
| EXP-010 4k | routed sparse | 4275 | 1.0000 | 1.0000 | 0.00281 | calibrated route |
| EXP-010 8k | dense all-token | 8371 | 0.0000 | 0.5000 | 0.99904 | pilot, synthetic RULER-style |
| EXP-010 8k | routed sparse | 8371 | 1.0000 | 1.0000 | 0.00143 | calibrated route |
| EXP-010 16k | routed sparse | 16563 | 1.0000 | 1.0000 | 0.00072 | no dense 16k baseline yet |
| EXP-011 hard 4k | dense all-token | 4331 | 0.0000 | 0.1875 | 0.99815 | hard decoys, single seed |
| EXP-011 hard 4k | routed sparse | 4331 | 1.0000 | 1.0000 | 0.00277 | calibrated route |
| EXP-011 hard 8k | dense all-token | 8427 | 0.0000 | 0.1875 | 0.99905 | hard decoys, single seed |
| EXP-011 hard 8k | routed sparse | 8427 | 1.0000 | 1.0000 | 0.00148 | calibrated route |

Safe claim: in controlled calibrated RULER-style pilots, same-window reliability is governed by memory admission policy rather than context span alone. Unsafe claim: official RULER/LongBench or label-free route learning is solved.

## Table addendum — EXP-011 hard anti-shortcut four-seed aggregate

Combined seeds: 210 (`EXP-011-run-001`) and 211/212/213 (`EXP-011-run-002`). Setting: hard decoy templates, 16 decoys, value_distractor_frac=0.5, same 4k/8k windows for dense and routed sparse policies.

| Policy | Seq failures | Query failures | Aggregate query acc | Mean 4k write rate | Mean 8k write rate | Claim boundary |
|---|---:|---:|---:|---:|---:|---|
| dense all-token | 16/16 | 87/128 | 0.3203 | 0.99815 | 0.99905 | consistently fails under dense recurrent interference in this setup |
| calibrated routed sparse | 0/16 | 0/128 | 1.0000 | 0.00280 | 0.00154 | calibrated route, small synthetic eval |

Paper-safe phrasing: across four pilot seeds in the hardest synthetic setting, reliability tracks memory admission policy rather than available window size.

## Table addendum — EXP-010 16k same-window contrast

EXP-010-run-005 adds the missing 16k dense baseline after the Kaggle runner was patched to exclude `data/` from embedded bundles.

| Policy | Seq len | Exact | Query acc | Write rate | Train ms/step | Claim boundary |
|---|---:|---:|---:|---:|---:|---|
| dense all-token | 16563 | 0.0000 | 0.3750 | 0.99952 | 5116.7 | small eval; dense interference |
| calibrated routed sparse | 16563 | 1.0000 | 1.0000 | 0.00072 | 6286.4 | calibrated route; event-rate writes |

Safe phrasing: the same-window memory-policy contrast extends to a 16k pilot in the controlled RULER-style setting.

## Table addendum — EXP-012 route-supervision ablation

| Route supervision | Seq len | Exact | Query acc | Write rate | Gate on value | Gate on distractor | Claim boundary |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.2 | 4331 | 1.0000 | 1.0000 | 0.00277 | 1.0000 | 0.0000 | calibrated/supervised route |
| 0.2 | 8427 | 1.0000 | 1.0000 | 0.00142 | 1.0000 | 0.0000 | calibrated/supervised route |
| 0.0 | 4331 | 0.0000 | 0.0000 | 0.00358 | 0.0000 | 0.00361 | label-free route not solved |
| 0.0 | 8427 | 0.0000 | 0.0000 | 0.00249 | 0.0000 | 0.00250 | sparse wrong writes |

Paper-safe takeaway: sparse writes must be correct writes; the current reliable route is supervised/calibrated rather than discovered without route labels.

## Table addendum — EXP-010 larger-eval span contrast

EXP-010-run-006 increases the same-window span eval to 8 sequences per span and 64 query decisions per span per policy.

| Span | Policy | Seq failures | Query failures | Query acc | Write rate |
|---|---|---:|---:|---:|---:|
| 4k | dense all-token | 8/8 | 34/64 | 0.46875 | 0.99813 |
| 4k | calibrated routed sparse | 0/8 | 0/64 | 1.00000 | 0.00281 |
| 8k | dense all-token | 8/8 | 33/64 | 0.48438 | 0.99904 |
| 8k | calibrated routed sparse | 0/8 | 0/64 | 1.00000 | 0.00143 |
| 16k | dense all-token | 8/8 | 34/64 | 0.46875 | 0.99952 |
| 16k | calibrated routed sparse | 0/8 | 0/64 | 1.00000 | 0.00073 |

Aggregate: dense fails 24/24 sequences and 101/192 queries; routed sparse fails 0/24 sequences and 0/192 queries. Paper-safe claim: controlled calibrated memory admission, rather than window size alone, determines reliability in this synthetic recurrent-memory prototype.

## Table addendum — EXP-011 larger hard-decoy eval

EXP-011-run-003 increases the hard-decoy setting to 8 eval sequences per span.

| Span | Policy | Seq failures | Query failures | Query acc | Write rate | Claim implication |
|---|---|---:|---:|---:|---:|---|
| hard 4k | dense all-token | 8/8 | 31/64 | 0.515625 | 0.99815 | dense still fails exact |
| hard 4k | calibrated routed sparse | 0/8 | 0/64 | 1.000000 | 0.00280 | exact at 4k |
| hard 8k | dense all-token | 8/8 | 32/64 | 0.500000 | 0.99905 | dense still fails exact |
| hard 8k | calibrated routed sparse | 1/8 | 1/64 | 0.984375 | 0.00147 | one larger-eval failure |

Paper-safe implication: hard-decoy routed sparse is much more reliable than dense all-token mutation, but larger eval reveals a nonzero 8k failure rate. Avoid absolute language such as "always exact" for the hard setting.

## Figure/table source — reliability scaling summary

`paper/figures/reliability_scaling_summary.svg` combines:

- EXP-010-run-006 larger-eval 4k/8k/16k normal setting;
- EXP-011-run-003 larger-eval hard 4k/8k setting.

| Setting | Dense seq fail rate | Routed seq fail rate | Dense write rate | Routed write rate |
|---|---:|---:|---:|---:|
| 4k | 1.000 | 0.000 | 0.99813 | 0.00281 |
| 8k | 1.000 | 0.000 | 0.99904 | 0.00143 |
| 16k | 1.000 | 0.000 | 0.99952 | 0.00073 |
| hard 4k | 1.000 | 0.000 | 0.99815 | 0.00280 |
| hard 8k | 1.000 | 0.125 | 0.99905 | 0.00147 |

Safe claim: reliability is controlled by memory admission in these calibrated synthetic pilots; hard 8k is robust but not failure-free.
