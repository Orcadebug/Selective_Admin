# Next Proof Package Blocker

Updated: 2026-08-20T03:38:56

Local preparation is complete and verified. No GPU jobs have been submitted in the discovery campaign.

## Verified local state

- `python3 scripts/verify_next_proof_package.py`: OK; 4 datasets, 4 reports, 15 required files.
- `python3 -m unittest discover -s tests -v`: 36 tests OK, 11 torch-dependent tests skipped locally.
- `python3 scripts/check_paper_assets.py`: passed.
- Discovery campaign `dc_df95fe6ac269` usage: jobsSubmitted=0, estimatedGpuHours=0.

## Blocker

A research-grade empirical result now requires CUDA execution of exactly one primary weak-candidate run:

```bash
scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005
```

Optional preflight smoke:

```bash
PROOF_SMOKE=1 scripts/run_exp009_next_proof_candidate.sh gpu/results/EXP-009-frozen-teacher-distill-smoke
```

Do not run fallback or 8k follow-up until the primary `breakthrough_decision.json` is inspected.
