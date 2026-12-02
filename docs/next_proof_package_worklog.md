# Next Proof Package Worklog

Status: IN PROGRESS — no GPU credits spent in this pass.

Updated: 2026-08-20T03:11:19

## Completed locally

1. Added a fixed, torch-free frozen evaluation protocol:
   - `experiments/exp_009_ruler_mutable_kv/frozen_eval_protocol.py`
   - Protocol id: `exp009_ruler_style_frozen_v1`
   - Validates JSONL schema, records dataset SHA-256, evaluates symbolic baselines, and can score model prediction JSONL by exact match / token accuracy.

2. Added a stronger budget-matched sparse control baseline:
   - `budget_matched_random_sparse` in `evaluate_jsonl_baselines.py`
   - It receives the same write budget as the number of true writes but randomly admits candidate KEY/VALUE mentions, proving that sparse write count alone is insufficient.

3. Locked the existing frozen heldout bridge:
   - Dataset: `data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl`
   - SHA-256: `e791040b77544601ebe456929297e402835a44d83011ce48be68164fd0f7490f`
   - Rows/outputs: 1024 / 1024
   - Report: `docs/paper_assets/exp009_frozen_eval_protocol_report.json`

4. Local torch-free validation passed:
   ```bash
   python3 -m unittest tests/test_exp009_jsonl_baselines.py tests/test_exp009_frozen_eval_protocol.py tests/test_exp009_ruler_style_export.py -v
   ```
   Result: 8 targeted tests OK. Full local discovery also passed: 24 tests OK, 11 torch-dependent tests skipped because local torch is not installed. `python3 scripts/check_paper_assets.py` also passed.

## Frozen heldout symbolic controls

On `heldout_hard_4k_single_query.jsonl`:

| Baseline | Exact / Accuracy |
|---|---:|
| latest_true parser upper-bound | 1.0000 |
| latest_any_key_value shortcut | 0.7178 |
| latest_true_ignore_key | 0.5576 |
| majority_true | 0.5117 |
| first_true | 0.5088 |
| latest_global_value | 0.5078 |
| budget_matched_random_sparse | 0.3535 |

Interpretation: the fixed heldout is not solved by recency, first-write, majority, key-ignoring, or budget-matched random sparse controls. The `latest_true` score is an intentionally privileged parser upper-bound/scorer sanity check, not a fair learned model baseline.

## Next cheapest decisive step

Do **not** run a broad GPU sweep. The next minimal GPU mission should train/evaluate one existing EXP-009 teacher-student or reduced-supervision model and emit predictions/scores under `exp009_ruler_style_frozen_v1`, then compare against these locked baselines.

Candidate mission: one seed, hard decoys, train at 2k/4k and evaluate frozen 4k single-query; optionally include reduced teacher route supervision schedule if implemented before launch.


---

## 2026-08-20T03:14:31 — Neural frozen-eval bridge prepared locally

No GPU credits spent.

Added torch-free tokenizer bridge:
- `experiments/exp_009_ruler_mutable_kv/text_tokenizer.py`
- Maps RULER-style text (`THE VALUE OF KEY K0 IS V1`, decoys, queries, fillers) back to EXP-009 token ids.
- Handles exported filler ids larger than model filler vocab by deterministic modulo folding; fillers are semantically inert.

Added GPU-facing neural frozen-eval runner:
- `experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py`
- Trains an existing EXP-009 `dense` or `calibrated_sparse` model, emits prediction JSONL, then scores it with `exp009_ruler_style_frozen_v1`.
- Defaults to weakened route supervision (`--route-supervision 0.05`) rather than the older stronger parser-calibration value (`0.2`). `--route-supervision 0` is available as the no-parser-label stress test.

Locked the complete multi-query frozen heldout too:
- Dataset: `data/exp009_ruler_style/heldout_hard_4k.jsonl`
- SHA-256: `59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec`
- Rows/outputs: 128 / 1024
- Report: `docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json`

Multi-query shortcut controls:

| Baseline | Accuracy | Exact sequence match |
|---|---:|---:|
| latest_true parser upper-bound | 1.0000 | 1.0000 |
| latest_any_key_value shortcut | 0.7178 | 0.0156 |
| latest_true_ignore_key | 0.5576 | 0.0000 |
| majority_true | 0.5117 | 0.0000 |
| first_true | 0.5088 | 0.0000 |
| latest_global_value | 0.5078 | 0.0000 |
| budget_matched_random_sparse | 0.3877 | 0.0000 |

Validation:
```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: 26 tests OK, 11 torch-dependent tests skipped locally; paper asset sanity checks passed.

Small decisive GPU command now available, but not launched:
```bash
python -m experiments.exp_009_ruler_mutable_kv.neural_frozen_eval \
  --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl \
  --predictions-out gpu/results/EXP-009-frozen-weak-route-preds.jsonl \
  --report-out gpu/results/EXP-009-frozen-weak-route-report.json \
  --mode calibrated_sparse --steps 600 --batch-size 4 \
  --train-distractors 1007 2031 4079 \
  --route-supervision 0.05 --hard-decoy-templates
```

Recommended GPU spend: run only the command above first. If it clears the shortcut baselines with near/exact match, follow with a single `--route-supervision 0` or `0.01` stress test. Avoid broad sweeps.


---

## 2026-08-20T03:16:48 — Teacher-distilled frozen eval path added

No GPU credits spent.

Added:
- `experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py`
- `tests/test_exp009_frozen_teacher_distill_eval.py`
- `docs/next_proof_package_gpu_mission_candidate.md`

What it enables:
- Trains a reduced-supervision calibrated teacher (`--teacher-route-supervision` default `0.05`).
- Trains a student with **no parser route_target loss**: task loss + write penalty + teacher gate distillation only.
- Scores teacher, student, and optional task+write negative control through the frozen JSONL protocol.
- Emits prediction JSONL and report JSON with SHA-256 provenance.

Validation:
```bash
python3 -m unittest tests/test_exp009_frozen_teacher_distill_eval.py tests/test_exp009_text_tokenizer.py tests/test_exp009_frozen_eval_protocol.py -v
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: targeted tests OK; full local discovery 28 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.

Next action remains a single small GPU run from `docs/next_proof_package_gpu_mission_candidate.md`, not a broad sweep.


---

## 2026-08-20T03:18:59 — Weak-candidate route-label option added

No GPU credits spent.

Upgrade to priority #1 (remove privileged routing):
- `frozen_teacher_distill_eval.py` now supports `--teacher-label-source weak_candidates`.
- Weak candidate labels mark all visible KEY/VALUE mention values, including decoys (`MIGHT`, `NOT`, `SAYS`, and `MENTIONED ... WITH VALUE`).
- This is intentionally noisy: it does **not** know the true write operator. The teacher must use task loss to disambiguate, and the student still receives no parser `route_target` loss.

Updated GPU candidate:
- `docs/next_proof_package_gpu_mission_candidate.md` now recommends the weak-candidate teacher as the first run.
- Reduced parser-label teacher is only a fallback.

Validation:
```bash
python3 -m py_compile experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py
python3 -m unittest tests/test_exp009_frozen_teacher_distill_eval.py -v
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: full local discovery 29 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:20:43 — Stronger sparse heuristic controls + manifest

No GPU credits spent.

Priority #3 improvement:
- Added two deterministic budget-matched heuristic sparse controls:
  - `budget_matched_first_candidate_sparse`
  - `budget_matched_last_candidate_sparse`
- These complement `budget_matched_random_sparse` and test whether simple position-biased sparse admission can solve the frozen heldout when given the true write budget.

Regenerated frozen protocol reports:
- `docs/paper_assets/exp009_frozen_eval_protocol_report.json`
- `docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json`

Multi-query heldout non-privileged controls now top out at:
- `latest_any_key_value`: accuracy 0.7178, exact 0.0156
- `budget_matched_last_candidate_sparse`: accuracy 0.6162, exact 0.0000
- `budget_matched_random_sparse`: accuracy 0.3877, exact 0.0000
- `budget_matched_first_candidate_sparse`: accuracy 0.1738, exact 0.0000

Added package index:
- `docs/next_proof_package_manifest.md`

Validation:
```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: 29 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:22:09 — Frozen neural reports now include efficiency accounting

No GPU credits spent.

Priority #5 preparation:
- `frozen_teacher_distill_eval.py` now records frozen-eval timing/write metrics for teacher, student, and task-write control reports.
- `neural_frozen_eval.py` now records the same metrics for dense/sparse one-model frozen runs.

Metrics added under `neural_run.frozen_eval_metrics`:
- `num_rows`
- `total_tokens`
- `total_queries`
- `frozen_eval_s`
- `frozen_eval_ms_per_row`
- `frozen_eval_tokens_per_s`
- `mean_write_rate`
- `ideal_write_rate`
- `thresholded_route`

Caveat included in reports: this is dense Python recurrent forward plus router/write accounting on frozen JSONL, **not** an optimized sparse-kernel speed claim. It is intended to make the next GPU run's efficiency accounting honest before any systems claim.

Validation:
```bash
python3 -m py_compile experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: 30 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:23:42 — Discovery campaign opened without submitting jobs

Used the discovery tool to bound the next GPU-search step while conserving credits.

Campaign id: `dc_df95fe6ac269`

Recorded baseline:
- best non-privileged frozen control: `latest_any_key_value`, accuracy 0.7178, exact 0.0156.

Recorded two candidates with `execute=False`:
1. `exp_3b554d94c339` — weak-candidate teacher labels, no true route labels, no parser-label student.
2. `exp_c6d50dfcc469` — reduced parser-label fallback (`0.05`), no parser-label student.

Budget status after recording candidates:
- jobs submitted: 0
- estimated GPU hours: 0
- max compute jobs: 2

Details: `docs/next_proof_package_discovery_campaign.md`.


---

## 2026-08-20T03:25:10 — Route event-set audit metrics added

No GPU credits spent.

Priority #5 / predicted-route preparation:
- `frozen_teacher_distill_eval.py` and `neural_frozen_eval.py` now add route event-set audit metrics to frozen neural reports.
- Metrics include `route_precision`, `route_recall`, `route_f1`, TP/FP/FN/TN counts, and `route_exact_event_set_match`.
- These metrics compare thresholded predicted routes against parser event labels **only for evaluation audit**, not for student training.

Why it matters:
- The next GPU run will show not just answer accuracy and write rate, but whether the predicted route actually selects the event set exactly/near-exactly.
- This directly supports the decision boundary for any future sparse-execution claim: high answer accuracy with bad route precision/recall is not enough for exact predicted-route execution.

Validation:
```bash
python3 -m py_compile experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: 30 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:26:36 — Post-GPU proof summarizer added

No GPU credits spent.

Added:
- `scripts/summarize_exp009_frozen_reports.py`
- `tests/test_summarize_exp009_frozen_reports.py`

Purpose:
- After the one small GPU run, compare teacher/student/task-write frozen reports against locked non-privileged controls.
- Emit `proof_summary.json` and `proof_summary.md` with a clear `PROMISING` vs `NO_BREAKTHROUGH` decision.
- Include accuracy, exact match, write rate, route F1/exact event-set match, and ms/row in one table.

Updated:
- `docs/next_proof_package_gpu_mission_candidate.md` now includes the post-run summary command.

Validation:
```bash
python3 -m py_compile scripts/summarize_exp009_frozen_reports.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: 32 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:28:16 — Frozen 8k length-generalization split prepared

No GPU credits spent.

Priority #4 preparation:
- Generated `data/exp009_ruler_style/heldout_hard_8k.jsonl` (64 examples, 512 outputs).
- Generated `data/exp009_ruler_style/heldout_hard_8k_single_query.jsonl` (512 single-query rows).
- Same EXP-009 RULER-style task, hard decoys, decoy_count 16, overwrite_count 4, value_distractor_frac 0.5; distractor_count 8175.

Frozen protocol reports:
- `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json`
- `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_single_query.json`

8k SHA-256:
- multi-query: `29d4e8a3d25c13425f7c4231a36f21e59a85f1a1f8f63d1243927758a9f5ccd3`
- single-query: `e0dc2ef89452ccba0f95ddf42080794c9dbc813d73014c50a8991e9ce6dcfd1c`

8k multi-query non-privileged controls:
- `latest_any_key_value`: accuracy 0.6875, exact 0.0156
- `budget_matched_last_candidate_sparse`: accuracy 0.6113, exact 0.0000
- `budget_matched_random_sparse`: accuracy 0.3730, exact 0.0000
- `budget_matched_first_candidate_sparse`: accuracy 0.1348, exact 0.0000

Updated:
- `data/exp009_ruler_style/README.md`
- `docs/next_proof_package_manifest.md`
- `docs/next_proof_package_gpu_mission_candidate.md` with optional evaluate-8k follow-up command.

Validation:
```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: 32 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:29:12 — Frozen protocol index + pre-GPU audit

No GPU credits spent.

Added:
- `docs/paper_assets/exp009_frozen_protocol_index.md`
- `docs/next_proof_package_pre_gpu_audit.md`

Purpose:
- Consolidate all frozen 4k/8k splits, SHA-256 IDs, best non-privileged controls, and post-run scoring commands.
- Audit the active goal before spending GPU.

Pre-GPU audit conclusion:
- Local proof package is ready for exactly one small GPU run.
- It is not a completed breakthrough until `student_teacher_distilled_frozen` beats locked non-privileged controls on frozen heldout.
- Continue to stop after the primary weak-candidate run unless the result is promising, fails mechanically, or the user approves more GPU spend.


---

## 2026-08-20T03:30:20 — Next proof package verifier added

No GPU credits spent.

Added:
- `scripts/verify_next_proof_package.py`
- `tests/test_verify_next_proof_package.py`

Purpose:
- Torch-free integrity check for the prepared next proof package before spending GPU.
- Verifies required implementation/docs exist.
- Verifies 4 frozen dataset SHA-256s.
- Verifies 4 frozen protocol reports point to the expected datasets and contain required baselines.
- Verifies the GPU mission remains candidate-only and discovery campaign documents `execute=False` / zero submitted jobs.

Validation:
```bash
python3 scripts/verify_next_proof_package.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: verifier OK (4 datasets, 4 reports, 11 required files); full local discovery 33 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:31:31 — One-shot GPU runner added

No GPU credits spent.

Added:
- `scripts/run_exp009_next_proof_candidate.sh`
- `tests/test_next_proof_candidate_script.py`

Purpose:
- Reduce Colab/GPU worker manual error by packaging the primary weak-candidate run and post-run summarizer into one command.
- The script runs only `--teacher-label-source weak_candidates`; it does not run the parser-label fallback.
- It writes `proof_summary.json` and `proof_summary.md` after the neural reports.

Validation:
```bash
bash -n scripts/run_exp009_next_proof_candidate.sh
python3 scripts/verify_next_proof_package.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: verifier OK (4 datasets, 4 reports, 12 required files); full local discovery 34 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:32:54 — Breakthrough gate added to one-shot runner

No GPU credits spent.

Added:
- `scripts/check_exp009_breakthrough.py`
- `tests/test_check_exp009_breakthrough.py`

Updated:
- `scripts/run_exp009_next_proof_candidate.sh` now writes `breakthrough_decision.json` after `proof_summary.json/md`.
- The breakthrough gate is conservative: student must beat best non-privileged frozen controls on accuracy and exact match, must not have used parser route targets, and can require route-quality gates such as `MIN_ROUTE_F1` (default 0.90 in the runner).
- The gate is non-fatal in the runner (`|| true`) so a no-breakthrough result still preserves all experiment artifacts.

Validation:
```bash
bash -n scripts/run_exp009_next_proof_candidate.sh
python3 scripts/verify_next_proof_package.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: verifier OK (4 datasets, 4 reports, 13 required files); full local discovery 36 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:34:07 — CUDA fail-fast guard added

No GPU credits spent.

Added guardrails against accidental CPU execution:
- `frozen_teacher_distill_eval.py` now has `--require-cuda/--no-require-cuda` with default `--require-cuda`; it refuses silent CPU fallback for paper-facing proof runs.
- `neural_frozen_eval.py` has the same guard.
- `scripts/run_exp009_next_proof_candidate.sh` now runs a CUDA preflight (`torch.cuda.is_available()`) and exits before training if no CUDA device exists.

Why it matters:
- `train_eval.dev('cuda')` intentionally falls back to CPU when CUDA is unavailable, which is useful for scaffolding but dangerous for a paper-facing GPU mission.
- The one-shot runner now fails fast instead of wasting time or producing non-authoritative CPU results.

Validation:
```bash
bash -n scripts/run_exp009_next_proof_candidate.sh
python3 -m py_compile experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py scripts/verify_next_proof_package.py
python3 scripts/verify_next_proof_package.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: verifier OK (4 datasets, 4 reports, 13 required files); full local discovery 36 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:35:59 — Tiny CUDA smoke mode added

No GPU credits spent.

Added credit-conservation smoke controls:
- `frozen_teacher_distill_eval.py` and `neural_frozen_eval.py` now support `--max-eval-rows` for a tiny CUDA-only mechanical smoke.
- `scripts/run_exp009_next_proof_candidate.sh` now supports `PROOF_SMOKE=1`, which defaults to `TEACHER_STEPS=2`, `STUDENT_STEPS=2`, `BATCH_SIZE=1`, `MAX_EVAL_ROWS=2`.

Usage on Colab/CUDA before the full run:
```bash
PROOF_SMOKE=1 scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-smoke
```

If smoke passes mechanically, run the default full candidate once. Smoke artifacts are not paper evidence; they are only to avoid wasting a full GPU run on setup/script mistakes.

Validation:
```bash
bash -n scripts/run_exp009_next_proof_candidate.sh
python3 scripts/verify_next_proof_package.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: verifier OK; full local discovery 36 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.


---

## 2026-08-20T03:37:28 — GPU worker runbook + env provenance

No GPU credits spent.

Added:
- `docs/next_proof_package_gpu_worker_runbook.md`

Updated:
- `scripts/run_exp009_next_proof_candidate.sh` now writes `$RUN_DIR/env_probe.json` before training, capturing Python/platform/Torch/CUDA/device and git revision if available.
- `scripts/verify_next_proof_package.py` now checks the runbook and env-probe support.

Purpose:
- Give the Colab/GPU worker a minimal runbook: optional smoke, one full primary run, first files to inspect, and when to report back.
- Preserve environment provenance for paper-facing GPU artifacts without launching any run now.

Validation:
```bash
bash -n scripts/run_exp009_next_proof_candidate.sh
python3 scripts/verify_next_proof_package.py
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```
Result: verifier OK (4 datasets, 4 reports, 14 required files); full local discovery 36 tests OK, 11 torch-dependent tests skipped locally; paper asset checks passed.
