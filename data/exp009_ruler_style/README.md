# EXP-009 RULER-style JSONL Export

This folder contains lightweight JSONL exports of the EXP-009 mutable key--value task. The export is intended for auditability and future benchmark integration, not as an official RULER result.

## Sample

- `sample_hard.jsonl`: 3 generated examples with hard decoy templates and short distractor count for inspection.

Each JSONL row has RULER-compatible manifest fields such as `index`, `input`, `outputs`, `length`, `length_w_model_temp`, and `answer_prefix`, plus EXP-009 audit metadata:

```json
{
  "id": 0,
  "index": 0,
  "input": "... long context text ...",
  "outputs": ["V..."],
  "answer_prefix": " Answer:",
  "length": 8440,
  "length_w_model_temp": 8441,
  "length_unit": "whitespace_tokens",
  "segment_length": 4115,
  "query_keys": ["K..."],
  "overwrite_trace": [{"key": "K...", "value": "V..."}],
  "config": {...},
  "claim_boundary": "RULER-style synthetic template export, not official RULER benchmark scoring."
}
```

## Regenerate

```bash
python3 -m experiments.exp_009_ruler_mutable_kv.export_ruler_style \
  --out data/exp009_ruler_style/sample_hard.jsonl \
  --num-examples 3 \
  --seed 1 \
  --distractor-count 32 \
  --hard-decoy-templates \
  --decoy-count 4 \
  --overwrite-count 2
```

For a larger held-out-style export:

```bash
python3 -m experiments.exp_009_ruler_mutable_kv.export_ruler_style \
  --out data/exp009_ruler_style/heldout_hard_4k.jsonl \
  --num-examples 128 \
  --seed 1001 \
  --distractor-count 4079 \
  --hard-decoy-templates \
  --decoy-count 16 \
  --overwrite-count 4 \
  --value-distractor-frac 0.5
```


Length note: `length` is a whitespace-token approximation for RULER-style manifest compatibility, not an official tokenizer count. `segment_length` preserves the EXP-009 segment/part count used to generate the controlled contexts.

## Claim boundary

Safe claim: EXP-009 semantics can be exported as text QA examples in a RULER-style JSONL shape.

Unsafe claim: this is official RULER benchmark performance or official RULER scoring.

## Held-out hard 4k export

Generated artifact:

- `heldout_hard_4k.jsonl`: 128 examples, seed 1001, distractor_count 4079 (EXP-009 segment setting; first row is ~8440 whitespace tokens), hard decoy templates, decoy_count 16, overwrite_count 4, value_distractor_frac 0.5.
- `heldout_hard_4k_baselines.json`: symbolic-reader audit on the export.

Baseline audit:

| Baseline | Accuracy | Exact match | Interpretation |
|---|---:|---:|---|
| latest_true | 1.0000 | 1.0000 | oracle parser for true writes; verifies export semantics |
| first_true | 0.5088 | 0.0000 | fails overwrites |
| majority_true | 0.5117 | 0.0000 | stronger overwrite-insensitive true-fact baseline; still fails mutable latest-write semantics |
| latest_any_key_value | 0.7178 | 0.0156 | shortcut reader confused by decoys |
| latest_global_value | 0.5078 | 0.0000 | key-agnostic last-value recency shortcut fails |
| latest_true_ignore_key | 0.5576 | 0.0000 | parses true writes but ignores key identity; fails many queries |

This strengthens the RULER-style bridge by exposing a larger hard held-out JSONL file plus auditable symbolic and shortcut baselines. It is still not official RULER scoring.

## Single-query bridge export

Generated artifact:

- `heldout_hard_4k_single_query.jsonl`: 1024 rows derived from the 128-example hard heldout split, one row per query, with `context`, `question`, `answers`, and `outputs` fields.
- `heldout_hard_4k_single_query_baselines.json`: symbolic-reader audit using current-query scoring.

Baseline audit:

| Baseline | Accuracy | Exact match | Interpretation |
|---|---:|---:|---|
| latest_true | 1.0000 | 1.0000 | oracle true-write parser verifies row semantics |
| first_true | 0.5088 | 0.5088 | overwrite-insensitive reader fails many query rows |
| majority_true | 0.5117 | 0.5117 | frequency-over-true-facts baseline still fails mutable latest-write rows |
| latest_any_key_value | 0.7178 | 0.7178 | shortcut reader is fooled by decoys |
| latest_global_value | 0.5078 | 0.5078 | key-agnostic last-value recency shortcut fails |
| latest_true_ignore_key | 0.5576 | 0.5576 | true-fact parser without key binding fails many rows |

This is closer to common QA benchmark row shape than the multi-query stream export and now includes stronger shortcut/recency/key-agnostic controls, but it remains a RULER-style bridge rather than official RULER scoring.


## Held-out hard 8k length-generalization split

Generated artifact for the next length-jump evaluation, using the same EXP-009 RULER-style semantics and hard decoy settings rather than a new task:

- `heldout_hard_8k.jsonl`: 64 examples, seed 2001, distractor_count 8175, hard decoy templates, decoy_count 16, overwrite_count 4, value_distractor_frac 0.5.
- `heldout_hard_8k_single_query.jsonl`: 512 single-query rows derived from the 64-example 8k split.
- Frozen protocol reports live in `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json` and `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_single_query.json`.

8k multi-query baseline audit under `exp009_ruler_style_frozen_v1`:

| Baseline | Accuracy | Exact match | Interpretation |
|---|---:|---:|---|
| latest_true | 1.0000 | 1.0000 | privileged parser upper bound / scorer sanity check |
| latest_any_key_value | 0.6875 | 0.0156 | strongest non-privileged shortcut on this split |
| budget_matched_last_candidate_sparse | 0.6113 | 0.0000 | recency-biased sparse heuristic with true write budget |
| latest_true_ignore_key | 0.5645 | 0.0000 | true-fact parser without key binding |
| first_true | 0.5078 | 0.0000 | overwrite-insensitive baseline |
| majority_true | 0.5078 | 0.0000 | frequency-over-true-facts baseline |
| latest_global_value | 0.5078 | 0.0000 | key-agnostic last-value recency shortcut |
| budget_matched_random_sparse | 0.3730 | 0.0000 | random sparse controller with true write budget |
| budget_matched_first_candidate_sparse | 0.1348 | 0.0000 | early-position sparse heuristic with true write budget |

This split prepares a cheap train-4k / evaluate-8k generalization check. It remains RULER-style synthetic evaluation, not official RULER scoring.
