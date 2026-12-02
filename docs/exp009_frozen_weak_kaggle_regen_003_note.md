# EXP-009 Frozen Weak-Candidate Kaggle Regen-003 Result

Updated: 2026-08-21

## Status

`EXP-009-frozen-weak-kaggle-regen-003` is the current decisive 4k frozen proof candidate.

It regenerated the locked 4k multi-query JSONL inside Kaggle, verified the same dataset SHA-256, trained the weak-candidate teacher and a student with **no parser route-target supervision**, scored predictions with the frozen scorer, and wrote an `ok=true` breakthrough decision.

## Primary artifacts

- Run dir: `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/`
- Student report: `student_teacher_distilled_frozen_report.json`
- Predictions: `student_teacher_distilled_frozen_predictions.jsonl`
- Proof summary: `proof_summary.json` / `proof_summary.md`
- Breakthrough gate: `breakthrough_decision.json`
- Environment probe: `env_probe.json`

## Frozen evaluation result

- Dataset: `data/exp009_ruler_style/heldout_hard_4k.jsonl`
- Dataset SHA-256: `59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec`
- Frozen protocol: `exp009_ruler_style_frozen_v1`
- Best non-privileged control: `latest_any_key_value`, accuracy `0.7177734375`, exact `0.015625`
- Student accuracy: `1.0`
- Student exact sequence match: `1.0`
- Student uses parser route target: `false`
- Teacher label source: `weak_candidates`
- Teacher route supervision: `0.05`
- Route precision/recall/F1: `0.9846153846153847` / `1.0` / `0.9922480620155039`
- Route exact event-set match: `0.84375`
- Mean write rate: `0.0028140151480329223`
- Ideal write rate: `0.002770722696836758`
- Dense Python frozen eval timing: `3358.304948789062` ms/row

## Claim boundary

This is a strong 4k frozen, no-parser-label breakthrough candidate against locked controls. It is **not** yet an optimized sparse-kernel wall-clock speedup claim, and it is not the 8k frozen generalization follow-up. Any further GPU spend should be narrowly limited to one 8k frozen scoring/training follow-up or one learned dense baseline if needed for reviewer-proof.
