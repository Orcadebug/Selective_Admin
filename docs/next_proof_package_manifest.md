# Next Proof Package Manifest

Updated: 2026-08-20T03:20:32

This manifest indexes the local proof-package artifacts, including the decisive EXP-009 4k frozen weak-candidate breakthrough result.

## Claim boundary

Still **not** official RULER, not label-free route discovery, and not a generic LM speedup. The upgrade is a fixed EXP-009 RULER-style heldout protocol plus stronger controls and a completed 4k frozen weak/teacher-distilled route experiment.

## Frozen protocols and datasets

| Dataset | Rows | Outputs | SHA-256 | Report |
|---|---:|---:|---|---|
| `data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl` | 1024 | 1024 | `e791040b77544601ebe456929297e402835a44d83011ce48be68164fd0f7490f` | `docs/paper_assets/exp009_frozen_eval_protocol_report.json` |
| `data/exp009_ruler_style/heldout_hard_4k.jsonl` | 128 | 1024 | `59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec` | `docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json` |
| `data/exp009_ruler_style/heldout_hard_8k_single_query.jsonl` | 512 | 512 | `e0dc2ef89452ccba0f95ddf42080794c9dbc813d73014c50a8991e9ce6dcfd1c` | `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_single_query.json` |
| `data/exp009_ruler_style/heldout_hard_8k.jsonl` | 64 | 512 | `29d4e8a3d25c13425f7c4231a36f21e59a85f1a1f8f63d1243927758a9f5ccd3` | `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json` |

Protocol id: `exp009_ruler_style_frozen_v1`.

## Multi-query heldout controls

| Baseline/control | Accuracy | Exact sequence match |
|---|---:|---:|
| latest_true | 1.0000 | 1.0000 |
| latest_any_key_value | 0.7178 | 0.0156 |
| budget_matched_query_key_last_sparse | 0.6562 | 0.0078 |
| budget_matched_last_candidate_sparse | 0.6162 | 0.0000 |
| latest_true_ignore_key | 0.5576 | 0.0000 |
| chunk_memory_256 | 0.5156 | 0.0000 |
| majority_true | 0.5117 | 0.0000 |
| first_true | 0.5088 | 0.0000 |
| latest_global_value | 0.5078 | 0.0000 |
| chunk_memory_64 | 0.5000 | 0.0000 |
| budget_matched_evenly_spaced_sparse | 0.4160 | 0.0000 |
| budget_matched_random_sparse | 0.3877 | 0.0000 |
| budget_matched_first_candidate_sparse | 0.1738 | 0.0000 |

Interpretation: `latest_true` is a privileged parser upper bound / scorer sanity check. Non-privileged controls top out at `latest_any_key_value` accuracy 0.7178 with exact sequence match 0.0156. Budget-matched sparse heuristics do not solve the heldout: random 0.3877, first-candidate 0.1738, evenly-spaced 0.4160, last-candidate 0.6162, and even the deliberately strong query-key-aware last-candidate controller reaches only 0.6562 accuracy / 0.0078 exact. Cheap chunk-memory controls over the last 64/256 segments also fail (0.5000/0.5156 accuracy, 0 exact), arguing against a local-window attention shortcut.

## New/updated implementation files

- `experiments/exp_009_ruler_mutable_kv/frozen_eval_protocol.py` — fixed scorer, validation, prediction scoring, SHA-256 provenance.
- `experiments/exp_009_ruler_mutable_kv/evaluate_jsonl_baselines.py` — shortcut and budget-matched sparse controls.
- `experiments/exp_009_ruler_mutable_kv/text_tokenizer.py` — maps frozen RULER-style text back to EXP-009 neural token ids.
- `experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py` — train dense/sparse model once and score predictions under frozen protocol, including timing/write-rate and route event-set audit accounting.
- `experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py` — reduced/weak-label teacher, no-parser-route-label student, optional task-write negative control, including timing/write-rate and route event-set audit accounting.
- `docs/next_proof_package_gpu_mission_candidate.md` — exact one-run GPU plan and success criteria.
- `scripts/summarize_exp009_frozen_reports.py` — torch-free post-run comparison against frozen controls with PROMISING/NO_BREAKTHROUGH decision.


## Decisive 4k frozen result

Primary run: `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/` (`docs/exp009_frozen_weak_kaggle_regen_003_note.md`).

| Model | Accuracy | Exact | Best non-privileged control | Route F1 | Route exact | Mean write rate | Parser route target? |
|---|---:|---:|---|---:|---:|---:|---|
| student_teacher_distilled_frozen | 1.0000 | 1.0000 | latest_any_key_value: 0.7178 / 0.0156 exact | 0.9922 | 0.8438 | 0.002814 | false |

Breakthrough gate: `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json` is `ok=true`, status `BREAKTHROUGH_CANDIDATE`. The student used weak-candidate teacher distillation and did not consume parser route targets.

Claim boundary: this is the decisive 4k frozen no-parser-label proof candidate. It is not an optimized sparse-kernel wall-clock speedup, and frozen 8k generalization is not yet run for this exact candidate.

## Tests / local validation

Local validation command:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_paper_assets.py
```

Latest result after integration: 49 tests OK, 11 torch-dependent tests skipped locally because torch is not installed; paper asset sanity checks passed.

## Next decision point

The 4k frozen mission has produced a breakthrough candidate. Next GPU spend, if any, should be a single narrow 8k frozen follow-up or a learned dense baseline only if needed for reviewer-proof.

Breakthrough threshold: student trained without parser route labels beats all non-privileged frozen controls (accuracy > 0.7178) and has meaningful exact sequence match, while task+write control remains poor.


## Discovery campaign

- Campaign id: `dc_df95fe6ac269`
- Documentation: `docs/next_proof_package_discovery_campaign.md`
- Candidates recorded: weak-candidate primary and reduced-parser fallback.
- Jobs submitted so far: 0.


## 8k generalization split

Prepared frozen 8k RULER-style heldout files for a train-4k / evaluate-8k length jump. The strongest non-privileged control on 8k multi-query is `latest_any_key_value` at 0.6875 accuracy / 0.0156 exact; budget-matched sparse heuristics remain below it and at 0 exact.

- Frozen protocol index: `docs/paper_assets/exp009_frozen_protocol_index.md`
- Pre-GPU audit: `docs/next_proof_package_pre_gpu_audit.md`

- Package verifier: `scripts/verify_next_proof_package.py` (current result OK: 4 datasets, 4 reports, 31 required files).

- One-shot primary GPU runner: `scripts/run_exp009_next_proof_candidate.sh` (weak-candidate only plus summarizer).

- Breakthrough gate: `scripts/check_exp009_breakthrough.py` (writes `breakthrough_decision.json` after GPU run).

- CUDA fail-fast: GPU-facing frozen eval scripts default to `--require-cuda`; one-shot runner preflights `torch.cuda.is_available()`.

- Tiny CUDA smoke: `PROOF_SMOKE=1 scripts/run_exp009_next_proof_candidate.sh <out_dir>` uses 2 steps / 2 eval rows for setup validation only.

- GPU worker runbook: `docs/next_proof_package_gpu_worker_runbook.md`; runner writes `env_probe.json` for environment provenance.
