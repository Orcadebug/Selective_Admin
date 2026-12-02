# Current State Summary

This is the concise resume point for the Research_exp recurrent-memory paper package.

## Bottom line

- The paper is now best framed as a **controlled mechanism / architecture-prototype study** with a strong frozen-benchmark evidence package.
- The central safe claim is narrow: in the controlled event-structured delta-memory regime studied here, selective write admission is an important ingredient for reliable retrieval because dense recurrent writes can be actively destructive.
- For the current bounded submission path, only final human taste-level polish remains.
- For any stronger main-track framing, the main remaining limitation is the lack of robust fully learned hard-regime lexicalized transfer under the original harder stress setting.

## Current evidence package

- **8k frozen generalization triple-seed replicated:** seeds 0/101/202 on locked `heldout_hard_8k.jsonl` all beat the bar (`.688/.016`) at `.998/.984`, `1.000/1.000`, and `1.000/1.000` with near-ideal write rates; task-write controls fail every seed.
- **Official RULER NIAH template-surface-family transfer under the documented mapping and locked scorer:** `0.992/.992` at 4k, `1.000/1.000` at 8k, and exact route metrics at 16k with degraded answer accuracy (`.688` full-scan or `.813` events-only pre-adaptation).
- **Readout-only adaptation fails:** fine-tuning only the readout path on a disjoint 48-row split overfits (`.813` pre $\to$ `.625` post on the events-only path) and does not recover the 16k result.
- **Label-free discovery wall measured:** 9 runs across 6 estimator families collapse while weak-candidate distillation succeeds; this is a negative result about the tested methods, not a proof of impossibility.
- **Lexicalized transfer boundary clarified:** heldout-surface transfer exists in simplified/eased post-hoc pilots (easy, mid, and lighter-load 495/1007 settings); the fully learned near-original hard bridge collapses, but a harder 8-decoy identity-retention intervention recovers nontrivial transfer.

## Interpretation

- The paper is in good shape for a bounded controlled-mechanism submission.
- A stronger main-track framing would still need either stronger fully learned hard-regime lexicalized transfer, stronger benchmark realism, or a cleaner official integration/evaluation path.

## Recommended next steps

1. Do any remaining human taste-level polish on the already compiled `paper/full_draft_v1.pdf`.
2. Treat the completed identity-retention intervention as the lexicalized endgame unless a substantially different venue-driven experiment is required.
3. Keep all top-line wording aligned with the bounded lexicalized-transfer ladder and the softened 16k interpretation.
