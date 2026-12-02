# Next Proof Package Objective Audit

Overall status: **BREAKTHROUGH_READY**

## Requirement matrix

| Requirement | Status | Evidence |
|---|---|---|
| weaken/remove privileged parser-style route supervision | met | Frozen weak-candidate student breakthrough decision is present and ok; student_uses_parser_route_target=false. |
| frozen benchmark-style JSONL evaluation protocol | met | verifier ok=True; datasets=4; reports=4; protocol=exp009_ruler_style_frozen_v1 |
| stronger fair baselines | partly_met | 4k best non-privileged control is latest_any_key_value acc=0.7177734375 exact=0.015625; budget-matched random/first/last/even/query-key sparse controls and cheap chunk-memory 64/256 controls are locked. Learned dense runner exists but should only spend GPU after student promise or reviewer need. |
| one clean generalization jump | supporting_only | EXP-013 online synthetic teacher-distilled student reaches exact/query 1.0 through ~16k, but not frozen JSONL. |
| real narrow efficiency / predicted-route accounting | instrumented_not_proven | Breakthrough report includes predicted-route write-rate and route precision/recall/F1/exact-set audit plus dense Python wall-clock including router/write accounting; this is narrow accounting, not an optimized sparse-kernel speed claim. |

## Current control bars

- 4k frozen multi-query: `latest_any_key_value` accuracy `0.7177734375`, exact `0.015625`.
- 8k frozen multi-query: `latest_any_key_value` accuracy `0.6875`, exact `0.015625`.

## Next action

Prepare final paper package; optional next GPU spend should be limited to one 8k frozen generalization follow-up or one learned-dense baseline only if needed for reviewer-proof.
