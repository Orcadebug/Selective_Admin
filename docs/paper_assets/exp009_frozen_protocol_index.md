# EXP-009 Frozen Protocol Index

Updated: 2026-08-20T03:28:49

Protocol id: `exp009_ruler_style_frozen_v1`.

Claim boundary: fixed EXP-009 RULER-style JSONL scoring, not official RULER benchmark scoring.

## Frozen heldout splits

| Split | Dataset | Rows | Outputs | SHA-256 | Best non-privileged control | Control accuracy | Control exact |
|---|---|---:|---:|---|---|---:|---:|
| 4k single-query | `data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl` | 1024 | 1024 | `e791040b77544601ebe456929297e402835a44d83011ce48be68164fd0f7490f` | latest_any_key_value | 0.7178 | 0.7178 |
| 4k multi-query | `data/exp009_ruler_style/heldout_hard_4k.jsonl` | 128 | 1024 | `59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec` | latest_any_key_value | 0.7178 | 0.0156 |
| 8k single-query | `data/exp009_ruler_style/heldout_hard_8k_single_query.jsonl` | 512 | 512 | `e0dc2ef89452ccba0f95ddf42080794c9dbc813d73014c50a8991e9ce6dcfd1c` | latest_any_key_value | 0.6875 | 0.6875 |
| 8k multi-query | `data/exp009_ruler_style/heldout_hard_8k.jsonl` | 64 | 512 | `29d4e8a3d25c13425f7c4231a36f21e59a85f1a1f8f63d1243927758a9f5ccd3` | latest_any_key_value | 0.6875 | 0.0156 |

## How to score a model report

After a GPU run writes `*_report.json` files, run:

```bash
python3 scripts/summarize_exp009_frozen_reports.py   gpu/results/<RUN_DIR>/*_report.json   --baseline-report docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json   --out gpu/results/<RUN_DIR>/proof_summary.json   --markdown-out gpu/results/<RUN_DIR>/proof_summary.md
```

For the optional 8k generalization follow-up, use `--baseline-report docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json`.

## Breakthrough readout rule

A student result is promising only if it beats the best non-privileged control on accuracy and exact match, while preserving a low write rate and acceptable route event-set audit (`route_f1`, `route_exact_event_set_match`).
