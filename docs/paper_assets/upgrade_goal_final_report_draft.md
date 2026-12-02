# Upgrade Goal Final Report Draft

Status: final after high-capability auditor GO. The auditor approved completion for the current bounded controlled-mechanism / architecture-prototype package, not for official benchmark, label-free routing, or generic long-context LM speedup claims.

## 1. New evidence / artifacts added

### Official / near-official benchmark bridge

- Inspected upstream NVIDIA RULER interface (`scripts/data/synthetic/constants.py`, `niah.py`, `variable_tracking.py`, `synthetic.yaml`).
- Updated EXP-009 exporter to emit RULER-compatible manifest fields: `index`, `input`, `outputs`, `answer_prefix`, `length`, `length_w_model_temp`.
- Added `length_unit='whitespace_tokens'` and `segment_length` to avoid conflating approximate text lengths with EXP-009 segment counts.
- Added `docs/paper_assets/official_ruler_bridge_note.md` documenting the mapping and official-scoring blocker.

### Fairer symbolic shortcut baselines

- Added `majority_true`, `latest_global_value`, and `latest_true_ignore_key` to the existing `latest_true`, `first_true`, and `latest_any_key_value` JSONL baseline evaluator.
- Reran held-out hard 4k and single-query baseline JSONs.
- Single-query 1024-row results: oracle latest_true exact=1.0; shortcuts fail materially (`first_true` 0.5088, `majority_true` 0.5117, `latest_any_key_value` 0.7178, `latest_global_value` 0.5078, `latest_true_ignore_key` 0.5576 exact/accuracy).

### Hard 16k robustness

- Fixed Kaggle runner bundle bloat by excluding `paper_ingredients/` and `papers/`; `qgpu003` smoke passed on Tesla P100.
- `EXP-013-run-001`: hard-decoy calibrated sparse 16k pilot on Kaggle P100. Result: seq_len16619, exact=1.0/query_acc=1.0, 0/8 sequence failures, 0/64 query failures, write_rate=0.000722 matching ideal, gate_on_value=1, gate_on_key/distractor=0.

### Less-privileged routing

- `EXP-013-run-002`: hard-decoy teacher-student route-transfer pilot through 16k on Kaggle P100. Student route loss uses hard teacher gates, not parser route targets; teacher remains parser-calibrated. Teacher and student exact at 4k/8k/16k with 0/4 sequence failures and 0/32 query failures at each span; task_write no-route-label control fails all spans with exact=0/query_acc=0 and 32/32 query failures per span.

### Auditability

- `train_eval.py` now reports explicit `n_sequences`, `sequence_failures`, `n_queries`, `query_failures`, and `ideal_write_rate`.
- Added/updated tests for exporter schema, baseline controls, Kaggle bundle exclusions, and eval failure-count fields.

## 2. Must-have target status

| Target | Status after upgrade |
|---|---|
| Official benchmark path | Improved substantially: RULER-compatible manifest fields, upstream inspection, explicit official-scoring blocker. Not official scoring. |
| Less privileged routing | Improved substantially: teacher-gate student transfer works through hard 16k; task+write no-label control fails. Not label-free. |
| Stronger 16k hard-setting robustness | Improved substantially: calibrated sparse hard 16k exact in 8-sequence/64-query pilot; teacher-student hard 16k exact in 4-sequence/32-query pilot. Still single-seed pilots. |
| Fairer baselines | Improved: stronger symbolic shortcut controls and task_write no-route-label neural/prototype control. Still lacks attention-only/public LM neural baseline. |

## 3. Remaining blockers

- No official RULER scoring run or custom RULER task registration yet.
- Prototype is not a drop-in autoregressive LM served by RULER/vLLM/API wrappers.
- Route transfer is less privileged for the student but not label-free, because the teacher is parser-calibrated.
- Hard 16k evidence is still pilot-sized/single-seed.
- Fair baselines remain mostly symbolic/prototype controls; no public LM/attention-only neural baseline has been run.

## 4. Safe vs unsafe claims

Safe:

- Controlled RULER-style mutable-KV recurrent-memory prototypes now have hard 16k calibrated sparse robustness evidence.
- Teacher-gate route transfer can carry sparse memory-admission behavior through hard 16k in a pilot, while no-route-label task+sparsity training fails.
- EXP-009 exports have a RULER-compatible/auditable JSONL bridge with stronger shortcut controls.
- Dense all-token recurrent mutation remains strongly contrasted by prior EXP-010/011 evidence; sparse write rates track event count.

Unsafe:

- Official RULER/LongBench performance.
- Label-free route discovery.
- Official/chunkwise FG2-GDN/KDA integration.
- Generic LM inference speedup.
- Fully replicated multi-seed hard 16k benchmark closure.

## 5. Validation and compute status

Validation command passed after upgrades:

```bash
python3 scripts/check_paper_assets.py
python3 -m unittest discover -s tests -v
colab sessions
```

Result: paper checks passed; 22 local tests passed with 11 Torch skips; Colab reports no active sessions. New GPU work used Kaggle P100 only, not Colab.

## 6. Bottom line

The package is now stronger as a bounded controlled-mechanism paper: it has an official-shaped bridge, stronger shortcut controls, hard 16k exact sparse robustness, and hard 16k teacher-student route transfer. It remains claim-bounded and should not be framed as official benchmark success or label-free routing.

## 7. Final high-capability audit

The final GPT-5.5-style auditor returned GO after local inspection, with required claim boundaries:

- GO for a stronger controlled mechanism / architecture-prototype paper package.
- NO claim of official RULER/LongBench scoring.
- NO claim of label-free route discovery.
- NO claim of generic full-LLM speedup.
- Keep caveats: synthetic/RULER-style mutable-KV task, calibrated/teacher-derived routing, sequential prototype, pilot-sized/single-seed hard 16k, and mostly symbolic/prototype fair baselines.

Required cleanup from the auditor was completed: the top table in `upgrade_goal_progress.md` now reflects EXP-013, and `paper/full_draft_v1.tex` now includes an EXP-013 hard 16k / route-transfer table.
