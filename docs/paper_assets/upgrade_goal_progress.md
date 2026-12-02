# Upgrade Goal Progress

This file tracks the active goal to upgrade the recurrent-memory paper evidence package while conserving Colab compute.

## Goal targets

| Target | Current progress | Remaining blocker |
|---|---|---|
| Official benchmark path | Existing EXP-009 JSONL bridge exports multi-query and single-query QA rows. Latest update adds RULER-compatible manifest fields (`index`, `input`, `outputs`, `answer_prefix`, `length`, `length_w_model_temp`) and documents an upstream RULER interface inspection in `official_ruler_bridge_note.md`. | Still not official RULER harness/scoring; blocker is that the recurrent-memory prototype is not a drop-in autoregressive LM served by RULER wrappers. |
| Less privileged routing | EXP-013-run-002 adds hard-decoy teacher-gate route transfer through 16k: the student uses teacher gates, not parser route targets, and is exact at 4k/8k/16k while task_write no-route-label fails all spans. | Still not label-free: the teacher remains parser-calibrated; larger/multi-seed replications remain future work. |
| 16k hard-setting robustness | EXP-013-run-001 hard-decoy calibrated sparse 16k pilot is exact over 8 sequences / 64 queries; EXP-013-run-002 independently has teacher/student exact at hard 16k over 4 sequences / 32 queries. | Pilot-sized/single-seed; dense hard-16k same-setting baseline was not rerun. |
| Fairer baselines | Added no-GPU symbolic controls: majority true fact, latest global value recency, true-write parser ignoring key identity, plus task_write no-route-label neural/prototype control in EXP-013-run-002. | Public LM / attention-only neural baselines remain future work. |

## Latest local upgrade: fairer JSONL shortcut controls

Files changed:

- `experiments/exp_009_ruler_mutable_kv/evaluate_jsonl_baselines.py`
- `tests/test_exp009_jsonl_baselines.py`
- `data/exp009_ruler_style/heldout_hard_4k_baselines.json`
- `data/exp009_ruler_style/heldout_hard_4k_single_query_baselines.json`
- `data/exp009_ruler_style/README.md`
- `docs/results_log.md`
- `docs/consolidated_claims.md`

Single-query 1024-row held-out hard bridge audit:

| Baseline | Accuracy | Exact match | What it tests |
|---|---:|---:|---|
| latest_true | 1.0000 | 1.0000 | oracle true-write parser / export semantics |
| first_true | 0.5088 | 0.5088 | overwrite-insensitive first-write shortcut |
| majority_true | 0.5117 | 0.5117 | frequency-over-true-facts shortcut |
| latest_any_key_value | 0.7178 | 0.7178 | decoy-as-write key/value shortcut |
| latest_global_value | 0.5078 | 0.5078 | key-agnostic last-value recency shortcut |
| latest_true_ignore_key | 0.5576 | 0.5576 | true-write parsing without key binding |

Interpretation: the bridge is more auditable and less vulnerable to trivial symbolic-shortcut objections, while still being only RULER-style / official-shape rather than official RULER scoring.

## Compute conservation status

No Colab was used for this update. Work was local/no-GPU only.

## Official benchmark path update

A temporary read-only clone of `NVIDIA/RULER` was inspected. Official synthetic manifests use fields such as `index`, `input`, `outputs`, `length`, `length_w_model_temp`, and `answer_prefix`. The EXP-009 exporter now emits those fields for both the multi-query and single-query bridge exports. See `docs/paper_assets/official_ruler_bridge_note.md` for the mapping and remaining official-scoring blocker.

### Kaggle runner bundle fix and qgpu003 smoke

Diagnosis: recent quick Kaggle pushes failed with HTTP 400 `SaveKernel` after `paper_ingredients/` accumulated large local JSONL artifacts. The Kaggle runner excluded `data/`, docs, paper, and result directories but not `paper_ingredients/` or `papers/`, causing the embedded bundle to include a 61MB JSONL and a PDF. `scripts/run_gpu_mission_kaggle.py` now excludes `paper_ingredients` and `papers`; `tests/test_scaffold.py` checks these exclusions. Local bundle size dropped to ~107KB. Smoke mission `gpu/results/qgpu003.md` passed on Kaggle and reported `GPU=Tesla P100-PCIE-16GB`, confirming the runner push path works again.

### RULER bridge length-accounting correction

Auditor feedback noted that the prior `length` fields counted EXP-009 segments, not text/model tokens. The exporter now writes `length` as a whitespace-token approximation, `length_w_model_temp=length+1`, `length_unit='whitespace_tokens'`, and `segment_length` for the original EXP-009 part count. This remains not official RULER tokenizer accounting, but avoids conflating segment counts with benchmark token lengths.

### EXP-009 evaluator robustness metrics added

`experiments/exp_009_ruler_mutable_kv/train_eval.py` now reports explicit eval counts in addition to mean exact/query accuracy: `n_sequences`, `sequence_failures`, `n_queries`, `query_failures`, and `ideal_write_rate`. This addresses the next 16k-hard robustness requirement by making future result logs directly auditable rather than requiring failure counts to be inferred from means and eval batch sizes. No GPU was used for this code hardening.

### EXP-013-run-001 — hard-decoy calibrated sparse 16k robustness pilot

Purpose: address the active goal's stronger 16k hard-setting robustness target with a Kaggle-first sparse-only pilot, avoiding Colab. This run uses EXP-009 mutable-KV with `hard_decoy_templates`, `decoy-count 16`, `value_distractor_frac 0.5`, calibrated/router-only sparse admission, train distractors through 8k, and held-out eval at 16k.

Backend/provenance: Kaggle kernel `saipittala/exp013-hard16k-001`, launched with `scripts/run_gpu_mission_kaggle.py EXP-013-run-001 --setup-p100-torch --slug exp013-hard16k-001 --title "EXP013 Hard16k 001" --timeout 7200 --poll-seconds 180`. Runner bundle was fixed before launch to exclude `paper_ingredients/` and `papers/`; `qgpu003` smoke passed. Full result and code hashes are in `gpu/results/EXP-013-run-001.md`. No Colab session was used.

Result: calibrated_sparse at seq_len16619 achieved exact_match=1.0 and query_accuracy=1.0 over n_sequences=8 / n_queries=64 with sequence_failures=0 and query_failures=0. Write rate was 0.0007220651, matching ideal_write_rate 12/16619=0.0007220651; gate_on_value=1.0 and gate_on_key/gate_on_distractor=0.0. Training time on Kaggle P100 after setup was ~6825 ms/step.

Interpretation: this materially improves the hard-setting 16k story: calibrated sparse memory admission remains exact at 16k under hard decoys in a larger pilot eval. Boundary: single seed, sparse-only, calibrated route, synthetic/RULER-style prototype; dense 16k failure is inherited from EXP-010 non-hard and hard 4k/8k EXP-011 rather than rerun in this exact hard-16k setting. Next if spending more compute: sparse-only replication seeds 217/218 or hard teacher-student route transfer.

### EXP-013-run-002 — hard-decoy teacher-student route transfer through 16k

Purpose: address the less-privileged routing target with a Kaggle-first teacher-student route-transfer pilot under the hard decoy setting and 16k evaluation. The student receives route supervision only from teacher gates, not parser `route_target`; the teacher remains parser-calibrated. A task+write sparse negative control receives no parser or teacher route labels.

Backend/provenance: Kaggle kernel `saipittala/exp013-teacher16k-002`, launched with `scripts/run_gpu_mission_kaggle.py EXP-013-run-002 --setup-p100-torch --slug exp013-teacher16k-002 --title "EXP013 Teacher16k 002" --timeout 9000 --poll-seconds 180`. Full result and code hashes are in `gpu/results/EXP-013-run-002.md`. No Colab session was used.

Settings: EXP-009 mutable KV, `hard_decoy_templates`, `decoy-count 16`, `value_distractor_frac 0.5`, train distractors through 8k, eval at seq_len4331/8427/16619, 4 eval sequences / 32 queries per span. Teacher steps=350, student steps=350, hard teacher threshold=0.1, `route_combine=router_only`, `include_task_write`.

Results: teacher_calibrated and student_teacher_distilled were exact at 4k/8k/16k: exact_match=1.0, query_accuracy=1.0, sequence_failures=0/4, query_failures=0/32 at each span, with write_rate exactly matching ideal event rates (0.0027707, 0.0014240, 0.0007221) and gate_on_value=1/key=0/distractor=0. The task_write negative control failed completely at all spans: exact_match=0, query_accuracy=0, sequence_failures=4/4, query_failures=32/32, gate_on_value=0, and tiny distractor-only write rates.

Interpretation: this materially strengthens the routing story. It shows hard-decoy route transfer from a calibrated teacher through 16k, while no-route-label task+sparsity training fails. Boundary: not label-free route discovery; the teacher is still parser-calibrated, eval is single-seed/small, and the task remains controlled/RULER-style synthetic. Safe claim: teacher-gate route transfer works in a hard 16k pilot and is less privileged than direct parser labels for the student. Unsafe claim: label-free routing solved.
