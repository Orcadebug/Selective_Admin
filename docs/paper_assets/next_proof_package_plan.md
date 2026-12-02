# Next Proof Package Plan: Memory Admission vs Bigger Windows

User thesis:

> Bigger windows do not automatically produce better long-context behavior. Reliable long-context behavior depends on controlling what enters and mutates memory.

This plan turns that thesis into a concrete experiment package.

## Headline contrast

Clean controlled contrast:

- same sequence;
- same available context/window;
- same base recurrent memory block;
- only memory admission policy changes:
  - dense/all-token mutation;
  - calibrated/teacher routed sparse mutation;
  - beta-only as native-gate control where relevant.

Primary sources: EXP-008 and EXP-009.

## Minimum proof package

| Need | Experiment / artifact | Success criterion | Caveat |
|---|---|---|---|
| Same-window memory-policy contrast | EXP-009 dense vs routed at 4k/8k/16k where feasible | routed exact/high accuracy, dense degrades/interferes, same sequence family | RULER-style synthetic unless official bridge added |
| Span scaling | EXP-010 span sweep 4k→8k→16k | exact/query acc vs span, write rate vs span, dense vs routed | 16k may need A100/L4 if Kaggle P100 too slow |
| Hard anti-shortcut robustness | Multi-seed hard EXP-009 (`hard_decoy_templates`, 16+ decoys, 50% value distractors) | routed robust, dense/beta controls fail | still template distribution |
| Recognizable benchmark bridge | JSONL export + symbolic baselines, then closer official RULER harness if possible | examples shaped like text QA and shortcut baselines exposed | not official score until harness integration |
| Efficiency/reliability figure | Combine span accuracy/write-rate/timing evidence | show write cost tied to event count, reliability tied to admission policy | predicted-route speed remains approximate |

## Experiment numbering

- **EXP-010**: span scaling and same-window memory-policy contrast.
- **EXP-011**: hardest-setting anti-shortcut robustness pass.
- **EXP-012**: official/near-official RULER bridge and scoring path.
- **EXP-013**: predicted-route exactness / speed-error frontier.

## Compute policy

Default to Kaggle P100 with `--setup-p100-torch` for cheap feasibility pilots. Use Colab L4/G4/T4 for stronger pilots. Use A100 only for headline 16k/large-eval runs if cheaper backends are too slow or fail.

## Immediate first step

Run an EXP-010 Kaggle feasibility pilot:

1. dense vs routed at 4k and 8k, small eval;
2. routed sparse at 16k, small eval;
3. capture whether Kaggle P100 runtime is tolerable.

Then decide whether robust span scaling should use Kaggle, L4, or A100.

## Update after EXP-010-run-002

EXP-010-run-002 partially closes the clean contrast/span-scaling requirement. It shows same-window dense vs routed at 4k/8k: dense all-token memory writes nearly every token and fails exact, while routed sparse is exact with ideal event-count write rates. It also gives a 16k routed exact pilot. Remaining before a robust headline figure: larger eval/multi-seed, dense 16k baseline or clear omission rationale, and hardest anti-shortcut span stress.

## Update after EXP-011-run-001

EXP-011-run-001 provides a hard anti-shortcut pilot: with hard decoys, doubled decoys, and high value-distractor pressure, dense all-token mutation fails at 4k/8k while routed sparse remains exact with near-ideal event-count writes. Remaining: repeat hardest settings across multiple seeds/larger eval and fold results into final tables/figures.
