# Main-Track Upgrade Plan: From Controlled Mechanism to Broader Main-Track Claim

User critique: the current package is strong but still synthetic, calibrated, prototype-level, and only partially end-to-end. This document maps each remaining weakness to the shortest experiment that would materially improve the paper.

## Current strongest safe claim

Temporal sparse write routing preserves exact retrieval with near-event-count writes in controlled event-structured streams, including a mini KDA bridge and a closer sequential FG2-style channelwise-beta prototype. The current result is strong enough for a controlled mechanism / architecture-prototype paper, but not yet enough for a broad real-model FG2-GDN/KDA/LLM speedup claim.

## 1. Real-task transfer

Problem: EXP-007/008 are synthetic overwrite/decoy control-language tasks. Reviewers will ask whether this is a benchmark trick.

Best next pilot:

- Build a RULER-style mutable key-value retrieval variant:
  - JSON-ish or natural-language template facts: `The value of key K is V.`
  - decoys: `The value of key K might be V`, `Mentioned key K with value V`, irrelevant JSON fragments.
  - queries: `What is the value of key K?`
  - value words/numbers also appear in distractors.
- Use the same EXP-008 channelwise-beta bridge first; route target writes only true fact value tokens.
- Baselines: dense_fg2, calibrated_sparse, beta_only, random matched-write, payload/no-context.

Minimum useful result: 2k/4k exact or near-exact on RULER-style KV retrieval with sparse writes and failing shortcut baselines.

## 2. Real-model integration

Problem: EXP-008 is closer but still sequential and small.

Best next pilot:

- Extend EXP-008 to an official-ish FG2-GDN+ update variant:
  - channelwise beta for erase/write, optionally separate beta_write/beta_erase;
  - document equations side-by-side with FG2-GDN paper;
  - keep sparse temporal route outside beta.
- Add a second layer or small stack to show composition.
- Keep the current corrected benchmark to avoid confounding.

Minimum useful result: sparse route exact across 2k/4k in stacked/FG2-GDN+-like update; beta-only still fails.

## 3. Learned routing without hand-held supervision

Problem: teacher-student is better than direct labels, but teacher is still calibrated by parser labels.

Best next pilots:

1. Offline teacher pseudo-labels:
   - generate a pseudo-label dataset from calibrated teacher;
   - student training script consumes only tokens/targets/pseudo-gates, not route_target code.
   - mostly a claim-cleanliness improvement.
2. Margin/ranking route objective:
   - encourage true event gate scores to exceed decoy/value-distractor scores by margin;
   - may fix predicted-route false positives.
3. Task+budget+consistency objective:
   - initialize from teacher, then train without route labels with budget/rate constraints.

Minimum useful result: student or margin-trained router recovers exact event set under top-k/threshold on held-out 4k, or a clear negative result defining the limitation.

## 4. End-to-end speedup in a real stack

Problem: known-position timing is an upper-bound; predicted-route timing is ~2x and not exact.

Best next pilot:

- Improve predicted-route selector:
  - validation-calibrated threshold per run;
  - margin loss / stronger route BCE;
  - top-k constrained by predicted event count;
  - vectorized router scan where possible.
- Report three speed numbers:
  - dense all-token recurrent;
  - predicted sparse exact/approx path including router;
  - oracle sparse upper bound.

Minimum useful result: predicted-route exact event set at 4k with nontrivial speedup, or demonstrate approximate sparse path preserves task accuracy despite logit mismatch.

## 5. Stronger scale story

Problem: 4k is good but not platform-scale.

Best next pilot:

- EXP-008 length/event-count grid:
  - L: 4k, 8k, maybe 16k if runtime permits;
  - W: 12, 24, 48 true writes;
  - report write_rate, exact, route FP/FN, speed.

Minimum useful result: write_rate tracks W/L and exact holds at 8k for at least one or three seeds.

## 6. Harder anti-shortcut evaluation

Problem: value distractors and decoys help, but reviewers may still suspect syntax artifacts.

Best next pilot:

- Add paraphrased event forms and decoy forms:
  - true: `store K as V`, `K := V`, `remember that K equals V`;
  - decoy: negation, hypothetical, quoted text, old/corrected values.
- Randomize which local token position carries route target.
- Increase value_distractor_frac to 0.5/0.75.

Minimum useful result: sparse route remains exact and no-context/payload shortcuts fail.

## Recommended next experiment order

1. RULER-style mutable KV benchmark pilot using EXP-008 bridge.
2. Route-margin calibration pilot to fix predicted-route exactness.
3. EXP-008 8k length/event-count scaling pilot.
4. FG2-GDN+ erase/write factorization variant.

If only one more experiment can be run before paper writing, choose the RULER-style mutable KV benchmark because it addresses the most visible reviewer objection: synthetic task isolation.

## Update after EXP-009 4k transfer

EXP-009-run-002 partially closes the real-task/recognizable transfer gap. A RULER-style mutable KV template benchmark at seq_len4275 is solved exactly by calibrated sparse router_only/router_beta with ideal event-count writes, while dense and beta_only fail/over-write. Remaining work for this gap: multi-seed robustness, larger eval samples, 8k scaling, and/or closer official RULER formatting.
