# Discovery Campaign — EXP-009 Frozen Weak Routing

Created: 2026-08-20T03:23:42

Campaign id: `dc_df95fe6ac269`

Purpose: bound the next GPU search so credits are not spent on a broad sweep.

## Budget

- Max compute jobs: 2
- Max wall time: 45 minutes total
- Current jobs submitted: 0
- Current estimated GPU hours: 0

## Baseline to beat

Frozen multi-query heldout protocol: `exp009_ruler_style_frozen_v1`

Best non-privileged control:
- `latest_any_key_value`
- accuracy: 0.7177734375
- exact sequence match: 0.015625

Budget-matched sparse controls:
- `budget_matched_last_candidate_sparse`: 0.6162109375 accuracy, 0.0 exact
- `budget_matched_random_sparse`: 0.3876953125 accuracy, 0.0 exact
- `budget_matched_first_candidate_sparse`: 0.173828125 accuracy, 0.0 exact

`latest_true = 1.0` is a privileged parser upper bound and is not a fair learned baseline.

## Candidate 1 — primary, no true route labels

Discovery experience id: `exp_3b554d94c339`

Hypothesis: noisy visible KEY/VALUE candidate labels plus task loss can train a teacher route that disambiguates true writes from decoys; a student distilled from teacher gates can beat non-privileged frozen controls without parser `route_target` loss.

Command:

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl --out-dir gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005 --teacher-steps 600 --student-steps 600 --batch-size 4 --train-distractors 1007 2031 4079 --teacher-label-source weak_candidates --teacher-route-supervision 0.05 --distill-weight 0.2 --hard-decoy-templates --include-task-write
```

This candidate is recorded with `execute=False`; no job was submitted.

## Candidate 2 — fallback, reduced parser labels

Discovery experience id: `exp_c6d50dfcc469`

Hypothesis: if weak-candidate labels are too noisy, reduced parser calibration at `0.05` may still produce a distillable teacher; the student still uses no parser `route_target` loss.

Command:

```bash
python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval --dataset data/exp009_ruler_style/heldout_hard_4k.jsonl --out-dir gpu/results/EXP-009-frozen-teacher-distill-parser-rs005 --teacher-steps 600 --student-steps 600 --batch-size 4 --train-distractors 1007 2031 4079 --teacher-label-source parser --teacher-route-supervision 0.05 --distill-weight 0.2 --hard-decoy-templates --include-task-write
```

This candidate is recorded with `execute=False`; no job was submitted.

## Execution policy

Run candidate 1 only after explicit user/worker approval. Run candidate 2 only if candidate 1 fails mechanically or if a fallback is needed for the paper table.
