# Active Goal Completion Audit

Objective: prove/quantify the thesis that bigger windows alone do not guarantee reliable long-context behavior; reliable behavior depends on controlling what enters/mutates recurrent memory.

## Requirement-by-requirement audit

| Objective requirement | Evidence/artifacts | Completion state |
|---|---|---|
| Clean same-window dense-vs-routed memory-policy contrast | EXP-010-run-006 gives same-window 4k/8k/16k dense all-token vs calibrated routed sparse. Dense fails 24/24 sequences and 101/192 queries; routed sparse fails 0/24 sequences and 0/192 queries. | Complete for controlled RULER-style prototype |
| Robust span scaling 4k→8k→16k if feasible | EXP-010-run-006 covers 4k/8k/16k with larger eval; EXP-010-run-005 separately established 16k same-window feasibility. | Complete as larger pilot; not official benchmark scale |
| Hardest anti-shortcut multi-seed stress | EXP-011-run-001/002: seeds 210--213 hard decoys, dense 16/16 seq failures, routed 0/16 failures. EXP-011-run-003 larger eval: dense 16/16 seq failures, routed 1/16 seq failure. | Complete with conservative near-perfect hard-stress wording |
| More official / near-official RULER-style benchmark bridge | Multi-query and single-query JSONL exports under `data/exp009_ruler_style/`; single-query export has `context`, `question`, `answers`, `outputs`, 1024 rows; symbolic baselines document shortcut failures. | Complete as RULER-style bridge; not official RULER scoring |
| Efficiency/reliability scaling figures | `paper/figures/exp010_exp011_policy_contrast.svg`, `paper/figures/reliability_scaling_summary.svg`, existing timing/write-rate figures. | Complete for paper draft assets |
| Preserve provenance | Full Kaggle result files in `gpu/results/`; commands, logs, code hashes, hardware/Python/Torch/CUDA metadata preserved; `scripts/summarize_kaggle_json_results.py` regenerates table summaries. | Complete |
| Update docs/paper assets | Updated `docs/results_log.md`, `docs/consolidated_claims.md`, `gpu/status/prime_status.md`, `paper/full_draft_v1.tex`, `docs/paper_assets/*`, JSONL README. | Complete |
| Conservative claims | Paper/docs explicitly state: calibrated/supervised route, synthetic RULER-style not official, sequential prototype, not label-free, hard 8k has one larger-eval routed failure, predicted-route speed only as previously measured. | Complete |
| Backend preference | All new pilots used Kaggle P100 with `--setup-p100-torch`; no Colab escalation used. | Complete |

## Strongest safe claim

In controlled, calibrated, sequential RULER-style mutable-KV recurrent-memory prototypes, increasing context/window length is not sufficient for reliable long-context retrieval when recurrent memory is mutated by nearly every token. Across same-window 4k/8k/16k comparisons, dense all-token mutation writes approximately every token and fails every eval sequence, while calibrated routed sparse admission writes near the event count and remains exact in the larger span eval. Under harder decoys, routed sparse remains far more reliable than dense, though not failure-free in the larger 8k hard eval.

## Claims explicitly not made

- Official RULER/LongBench performance.
- General LLM long-context benchmark superiority.
- Label-free route discovery.
- Official/chunkwise FG2-GDN or KDA integration.
- Production inference speedup beyond measured prototype timing.

## Remaining future-work items, not blockers for this goal

- Official RULER harness integration if benchmark code/spec is available.
- Larger frozen heldout neural evaluation from JSONL files.
- Stronger fair baselines such as attention-only or learned no-label gates.
- Label-free or weaker-supervision route learning.
- Optimized end-to-end sparse execution.

Conclusion: the active proof-package objective is satisfied for a controlled mechanism/prototype paper with conservative claims.
