# Figure Set Plan

## Figure 1 — Problem/method diagram

Panels:
1. Dense KDA/GDN-style recurrence updates memory at every token.
2. Event-calibrated sparse route writes only contextual events (`REMEMBER slot IS value`) and skips distractors/decoys.
3. Compute scaling: dense update cost proportional to L; sparse update cost proportional to W events.

Status: can be drawn as a simple vector figure in LaTeX/TikZ or exported from a script.

## Figure 2 — Corrected overwrite task diagram

Show a token stream:

```text
noise ... REMEMBER A IS 7 ... MENTION A IS 2 ... REMEMBER A MAYBE 5 ... WHAT A -> 7 ... REMEMBER A IS 9 ... WHAT A -> 9
```

Annotate true writes, decoys, value distractors, and queries. This explains why token-identity payload routing and random writes fail.

## Figure 3 — Main result plot

Bar/line plot:
- x-axis: seq_len 2127 and 4175.
- y-axis left: write rate.
- bars: oracle vs calibrated sparse vs random/payload controls.
- markers: exact match/failure counts.

Use Tables 1 and 2 in `final_publication_tables.md` as source.

## Figure 4 — Sparse execution timing

Line plot:
- x-axis: seq_len.
- y-axis: milliseconds log scale.
- dense all recurrent vs sparse event/query.
- caption must say: identity alpha and known event/query positions; exact vs dense event-gated, not generic LM speedup.

## Figure 5 optional — Route ablation

Small bar chart: beta_only vs router_only vs router_beta write rate and exact. This supports the conceptual claim that native beta is not enough.

## Figure 6 — EXP-010/011 same-window memory-policy contrast

Source: `paper/figures/exp010_exp011_policy_contrast.svg`, generated after EXP-010-run-002 and EXP-011-run-001.

Panels:
- exact match for dense all-token vs routed sparse policies at EXP-010 4k/8k and EXP-011 hard 4k/8k;
- write rate for the same policy/span/settings.

Use as the clearest visual support for the thesis: same windows are available to both models, but reliability changes with memory mutation policy. Caption must preserve caveats: calibrated route, synthetic RULER-style template task, pilot-sized Kaggle evals.

## Figure 7 — Reliability and write-rate scaling summary

Source: `paper/figures/reliability_scaling_summary.svg`, generated after EXP-010-run-006 and EXP-011-run-003.

Panels:
- sequence failure rate for dense all-token vs routed sparse across 4k/8k/16k normal setting and hard 4k/8k setting;
- write rate on a log scale for the same conditions.

Use this to make the thesis visually explicit: window size is held fixed within each pair, but dense all-token mutation fails while routed sparse reliability tracks controlled/event-rate memory writes. Caption must mention the nonzero hard 8k routed failure from EXP-011-run-003 and keep the RULER-style/calibrated boundary.
