# Active Goal Completion Audit

Updated: 2026-08-21

## Decision

Status: **COMPLETE FOR CURRENT NEXT-PROOF PACKAGE**.

The decisive 4k frozen weak-candidate/no-parser-label result now exists and passes the local breakthrough gate. The package is audit-ready with frozen datasets/reports, locked controls, prediction artifacts, environment provenance, objective audit, artifact index, and local test validation.

## Evidence

- Breakthrough decision: `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json`
- Status: `BREAKTHROUGH_CANDIDATE`, `ok=true`
- Dataset SHA-256: `59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec`
- Student: accuracy `1.0`, exact `1.0`
- Best non-privileged control: `latest_any_key_value`, accuracy `0.7177734375`, exact `0.015625`
- Student parser route target: `false`
- Teacher label source: `weak_candidates`
- Route F1: `0.9922480620155039`
- Route exact event-set match: `0.84375`

## Remaining claim boundaries

- Do not claim official RULER benchmark performance.
- Do not claim label-free route discovery; the teacher uses weak candidate labels with small route supervision (`0.05`).
- Do not claim optimized sparse-kernel wall-clock speedup; current timing is dense Python recurrent evaluation plus route/write accounting.
- Frozen 8k generalization for this exact candidate is a useful optional follow-up, not part of the completed 4k breakthrough gate.

## Validation

- `python3 scripts/verify_next_proof_package.py`: OK (`4` datasets, `4` reports, `36` required files)
- `python3 scripts/check_paper_assets.py`: OK
- `python3 -m unittest discover -s tests -v`: OK (`49` tests, `11` skipped due local no-torch environment)
