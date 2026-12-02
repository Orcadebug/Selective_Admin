# Scientific Gap Roadmap for Stronger Main-Track Architecture Paper

This document separates what is already paper-ready as a controlled mechanism paper from what is still needed for a stronger FG2-GDN/KDA/GDN architecture claim.

## Current defensible paper

Working claim:

> Temporal sparsification of recurrent memory writes can preserve exact retrieval on controlled event-structured long-context tasks while reducing recurrent memory updates to near event count; a mini KDA-like bridge demonstrates the mechanism with corrected overwrites, decoys, and value-token distractors.

Evidence package:

- EXP-007 corrected 2k three-seed robustness.
- EXP-007 corrected 4k three-seed small-eval robustness plus larger 4k spot checks.
- Route-combine ablation showing native beta-only thresholding is insufficient.
- Weak-supervision probe showing 4x lower route-label weight can still work in one 2k run.
- Sparse execution timing with exact logits under identity-alpha/known-position assumptions.

This can support a workshop, short paper, or mechanism-focused submission if framed conservatively.

## Gap 1 — Faithful FG2-GDN/KDA integration

Current state: mini learned-alpha SparseKDA bridge, not official FG2-GDN/KDA implementation.

Needed:

1. Implement a closer FG2-GDN update with channelwise beta and symmetric key/value beta scaling.
2. Add sparse route `g_t` outside the native beta parameterization.
3. Compare dense FG2-GDN-like, beta-threshold, router-only, router×beta on the same corrected overwrite benchmark.
4. Preserve chunkwise/parallel-friendly form where possible or explicitly note if the prototype is sequential.

Minimal publishable experiment:

- Same EXP-007 task and settings at 2k/4k.
- Show sparse route still works when the underlying memory update is closer to FG2-GDN.
- Show beta-only still over-writes or underperforms, reinforcing need for separate temporal route.

## Gap 2 — Route learning / teacher-student distillation

Current state: calibrated route labels are used directly. Run-030 only lowers route-label BCE weight.

Needed ladder:

1. Teacher route: train calibrated teacher as now.
2. Student route distillation: freeze teacher/pseudo-labels, train a student with no parser-derived target in the main training loop, only teacher soft labels or delayed pseudo-labels.
3. Weak/no-label objective: combine task loss, write budget, entropy/rate regularization, and perhaps teacher warm-start.
4. Report negative results honestly if task+write or pseudo-label-only fails.

Minimal next experiment:

- Add `teacher_distilled_sparse` mode where route target is generated from a saved/frozen calibrated teacher or from offline pseudo-labels, not directly from parser labels at loss time.
- Compare with calibrated_sparse, distilled_sparse(0.05), task_write, random_writer.

## Gap 3 — Robust large-eval statistics

Current state: run-029 gives 128 sequences / 1024 queries at 4k, exact. Good but still spot-check-like.

Needed:

1. At least three 4k larger-eval seeds, ideally each 128 sequences.
2. Aggregate failure counts and rule-of-three bounds.
3. If runtime is high, use 32-seq eval across more seeds as a compromise, plus one 128-seq run.

Minimal next experiment:

- Rerun 4k larger-eval with seeds 111/112/113 using provenance-enabled runner.
- If all exact: aggregate 0/384 sequence failures and 0/3072 query failures for larger-eval seeds.

## Gap 4 — Less synthetic / standard benchmark variant

Current state: synthetic control-language benchmark.

Candidate variants:

1. RULER-style key-value retrieval with decoys and overwrites.
2. Selective-copy / associative recall with natural-language-like filler templates.
3. LongBench-style retrieval subset, but route labels may be hard to define.
4. Needle-in-haystack with mutable facts and decoy mentions.

Minimal next experiment:

- Create a RULER-inspired JSON/key-value retrieval generator using the same recurrent memory block.
- Keep route target visible but contextual: write only true JSON assignments or `The value of key K is V` statements; skip mentions/false statements.

## Gap 5 — End-to-end sparse execution accounting

Current state: sparse timing uses known event/query positions and identity alpha.

Needed:

1. Include router cost in timing.
2. Use predicted event positions from the learned route, not parser-known positions.
3. Address learned-alpha skipping:
   - identity/no-op retention on skipped tokens;
   - composable retention products across skipped spans;
   - or approximate learned-alpha sparse recurrence with error bound.
4. Report total layer time, not only recurrent update microbenchmark, and separate projection/router/update costs.

Minimal next experiment:

- Add a predicted-route sparse forward path for identity-alpha mode: compute router for all tokens, threshold, gather predicted event/query positions, execute sparse recurrence, compare logits and wall-clock.
- Then evaluate learned-alpha approximation separately.

## Suggested paper strategy

Submit/control-paper path:

- Frame as a mechanism and benchmark paper: "temporal sparsification of recurrent memory writes".
- Emphasize rigorous controls, failure counts, exact commands, and caveats.
- Do not overclaim official FG2-GDN improvement.

Main-track architecture path:

- Need at least two of: faithful FG2-GDN integration, true teacher-student route learning, standard benchmark variant, end-to-end predicted-route sparse timing.

## Update after predicted-route timing pilot

EXP-007-run-038 partially addresses Gap 5. It computes router scores over all tokens, thresholds predicted write positions, supports ragged selected events, and includes router scan overhead. The result is useful but not definitive: current Python implementation gives ~2x speedup at 4k including router scan, and threshold 0.1 introduces false-positive writes that cause large logit differences versus dense event-gated reference. Next steps are threshold calibration/sweep, a vectorized router/sparse path, and learned-alpha-compatible skipping.

## Update after predicted-route threshold sweep

EXP-007-run-039 tested thresholds 0.1--0.9 at seq_len4175. It did not find an exact predicted-route sparse setting. Thresholds up to 0.7 preserve true writes but keep false positives; threshold 0.9 misses all writes. This means the current calibrated router is sufficient for task accuracy but not yet cleanly separable for exact event-gated sparse execution. For a stronger paper, the next route/timing work should test top-k by expected event count, validation-calibrated thresholds, stronger route BCE, margin/contrastive route loss, or teacher-student route calibration.

## Update after predicted-route top-k calibration

EXP-007-run-040 tested top-k selection with k around the true event count. Selecting k=12 matches the ideal write rate but still swaps true and false event positions; k=16 avoids false negatives but keeps false positives. This shows the current router has enough signal for task accuracy and approximate sparse speedup, but not enough margin/ranking quality for exact sparse execution. The next timing/route work should prioritize route-margin training, stronger BCE or focal loss, explicit negative decoys, validation-tuned thresholds, or teacher-student calibration.

## Update after teacher-student route distillation

EXP-007-run-041 partially addresses Gap 2. A calibrated teacher was trained with parser route labels, but the student route loss used teacher gate outputs only. The student matched teacher exact accuracy and sparse write rates at 2k and 4k, while task+write-only failed. This is now a credible teacher-student transfer story, but it is not label-free route learning. The next step would be offline pseudo-label datasets, hard teacher labels, lower distillation weights, multi-seed robustness, and eventually teacher generation from weaker/semantic signals rather than parser labels.

## Update after EXP-008 closer FG2-style bridge

EXP-008-run-002 partially addresses Gap 1. A sequential channelwise-beta bridge with FG2-like key scaling was implemented and tested. Calibrated sparse temporal routing remains exact at 2k and 4k, while dense all-token FG2-style writes underperform and write almost every token. This materially strengthens the architecture-facing evidence, but it is still not official FG2-GDN: no chunkwise-parallel kernel, no full architecture stack, and no standard LM benchmark. Next integration steps are beta-only/router_beta ablations in EXP-008, multi-seed robustness, and closer faithful reproduction of FG2-GDN+ erase/write factorization.

## Update after EXP-008 route-combine ablation

EXP-008-run-003 strengthens Gap 1 progress. In the closer channelwise-beta bridge, beta-only thresholding writes about 26% of tokens and underperforms exact match, whereas router_beta remains exact with near-event-count writes. This mirrors EXP-007 and supports the claim that temporal event routing is a distinct architectural ingredient beyond native beta magnitude.
