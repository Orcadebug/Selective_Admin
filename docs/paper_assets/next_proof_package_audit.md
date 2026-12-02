# Next Proof Package Audit

Updated after EXP-010-run-005 and EXP-011-run-002.

## Objective checklist

| Requirement | Current state | Status |
|---|---|---|
| Clean same-window dense-vs-routed memory-policy contrast | EXP-010-run-002 gives 4k/8k; EXP-010-run-005 gives 16k. Dense and routed policies see the same windows. Dense writes ~0.998--0.9995 of tokens and fails exact; routed writes near event-count rate and is exact in pilots. | Partially satisfied / pilot-sized |
| Robust span scaling 4k→8k→16k if feasible | Routed sparse exact at 4k/8k/16k; dense contrast available at all three spans. | Pilot satisfied; needs larger eval/headline seeds |
| Hardest anti-shortcut multi-seed stress | EXP-011-run-001/002 hard decoys across seeds 210--213: routed 0/16 sequence failures and 0/128 query failures; dense 16/16 sequence failures and 87/128 query failures. | Strong pilot satisfied |
| More official / near-official RULER-style bridge | `heldout_hard_4k.jsonl` with 128 hard examples and symbolic shortcut baselines; still not official RULER harness. | Improved, not official |
| Efficiency/reliability scaling figures | `paper/figures/exp010_exp011_policy_contrast.svg` now summarizes exact and write-rate contrast; existing sparse timing and event-count figures remain. | Figure-ready pilot assets |
| Conservative claims and provenance | Results logged in `gpu/results/`, `docs/results_log.md`, `docs/consolidated_claims.md`, `gpu/status/prime_status.md`; paper captions bound claims to calibrated synthetic RULER-style pilots. | Satisfied so far |

## Strongest current claim

In controlled, calibrated, RULER-style mutable key--value pilots, increasing the available context window is not sufficient for reliable retrieval when recurrent memory is mutated by nearly every token. Across 4k/8k/16k same-window comparisons, dense all-token mutation fails exact while routed sparse memory admission remains exact and writes near the true event count. Under hard decoys across four pilot seeds, dense fails all eval sequences while routed sparse has zero sequence/query failures.

## Remaining unsafe claims

- Official RULER/LongBench performance.
- Label-free route discovery.
- Official or chunkwise FG2-GDN/KDA integration.
- Optimized end-to-end inference speedup beyond measured Python prototypes.
- Final headline robustness without larger eval counts and preferably an external/offline official-format scorer.

## Next most valuable experiments

1. Larger-eval headline rerun of EXP-010/011 settings, ideally keeping Kaggle if reliable, otherwise documenting Kaggle blocker before Colab.
2. Convert `heldout_hard_4k.jsonl` closer to official RULER input/output fields and add a scorer adapter if official code/spec is available.
3. Route-learning improvement: teacher-distilled or weak-label route policy on the hard 4k/8k/16k settings.
4. Predicted-route sparse execution with measured exactness/speed on EXP-009/010 settings, preserving false-positive/false-negative accounting.

## Current caveat for paper text

Phrase results as pilot/mechanism evidence: "controlled calibrated RULER-style pilots" and "same-window dense-vs-routed recurrent-memory policies," not as official benchmark superiority or general LM inference speedup.

## Terra verifier critique incorporated

A skeptical verifier reviewed EXP-010/011 and endorsed only the bounded mechanistic claim: in this sequential synthetic mutable-KV prototype, same-window all-token recurrent writes corrupt memory while calibrated routed sparse writes preserve exact retrieval through 4k/8k/16k and hard 4k/8k seeds. Unsafe claims remain: general long-context LLM behavior, official RULER performance, label-free routing, broad robustness, or superiority over all dense/attention baselines.

Key holes to prioritize:

1. Privileged route supervision and calibrated hard threshold.
2. Dense baseline may be intentionally pathological.
3. Eval sizes remain small.
4. Neural models are not yet evaluated on frozen JSONL heldouts.
5. Sparse and dense objectives differ due route loss/write penalty.

Action taken after critique: added a single-query-per-row RULER-style bridge export to make frozen heldout evaluation/scoring easier (`heldout_hard_4k_single_query.jsonl`).

## Update after EXP-010-run-006

EXP-010-run-006 strengthens the span-scaling requirement beyond the earlier two-sequence pilots. It evaluates 8 sequences per span at 4k/8k/16k. Dense all-token mutation fails 24/24 sequences and 101/192 query decisions; calibrated routed sparse fails 0/24 sequences and 0/192 query decisions, with write rates matching the event-count trend. This upgrades the clean span contrast from "pilot-sized" to "larger pilot", but still not final benchmark-scale because routing is calibrated and the task remains synthetic RULER-style.

## Update after EXP-011-run-003

EXP-011-run-003 adds a larger hard-decoy eval. Dense all-token again fails all 16 sequences. Routed sparse is exact at hard 4k but has one 8k sequence/query failure (1/16 sequence failures, 1/128 query failures overall). This strengthens the contrast while also forcing a more conservative hard-stress claim: routed sparse is robust/near-perfect in the larger pilot, not universally failure-free.

## Reproducible table extraction utility

Added `scripts/summarize_kaggle_json_results.py` to recover JSON metric blocks from preserved Kaggle result markdown. The current regenerated summary is stored at `docs/paper_assets/latest_exp010_011_012_summary.md` and covers EXP-010-run-006, EXP-011-run-003, and EXP-012-run-001. This reduces manual transcription risk for the paper-facing tables and figures.
