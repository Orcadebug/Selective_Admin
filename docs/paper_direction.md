# Candidate Paper Direction: Sparse Memory Routing for Delta Recurrent Models

## Working claim

Delta-rule recurrent memory models should not update memory at every token. A learned sparse memory router can identify memory-worthy events and preserve associative recall while reducing memory writes by large factors.

## Current strongest evidence

### Single-query calibrated curriculum

EXP-003 calibrated sparse routing with length/layout curriculum. Synthetic associative recall with 8 facts and random distractor layouts, trained on 64/128/256 lengths. The route-calibrated model writes exactly one event per key/value fact pair and skips distractors.

Aggregate over calibrated seeds 36/37/38:

| Seq len | Baseline acc/write | Routed acc/write | Write reduction |
|---:|---:|---:|---:|
| 64 | 0.9844 / 0.9844 | 1.0000 / 0.1250 | 7.875x |
| 128 | 0.9884 / 0.9922 | 1.0000 / 0.0625 | 15.875x |
| 256 | 0.9881 / 0.9961 | 1.0000 / 0.03125 | 31.875x |

### Multi-query calibrated curriculum

EXP-003-run-019 extends the task to 4 queries per sequence over 8 stored facts.

| Seq len | Baseline exact/write | Routed exact/write | Write reduction |
|---:|---:|---:|---:|
| 67 | 0.9991 / 0.9403 | 1.0000 / 0.1194 | 7.9x |
| 131 | 1.0000 / 0.9695 | 0.9991 / 0.0611 | 15.9x |
| 259 | 0.9974 / 0.9846 | 1.0000 / 0.0309 | 31.9x |

Earlier unsupervised/write-budget-only routing also showed strong but less stable results, proving that sparse routing is learnable without oracle route labels but needs calibration.

## Why this matters

FG2-GDN improves how each memory update is parameterized. Sparse memory routing attacks a different axis: whether a memory update should happen at all. The potential field-level efficiency lever is conditional memory computation, analogous in spirit to conditional parameter computation but applied to recurrent memory operations.

## Honest caveats

1. Current strongest calibration uses synthetic token-type supervision; real LM needs self-supervised route calibration.
2. Current implementation does not yet translate sparse writes into wall-clock speedup.
3. Benchmarks are synthetic retrieval; need selective-copy, RULER-style tasks, and eventually real LM probes.
4. Baseline is simplified FG2/GDN-style memory, not an official FG2-GDN/KDA implementation.

## Evidence still needed

1. Self-supervised routing surrogate: surprise/error/reconstruction-based route calibration.
2. Selective-copy and RULER-style synthetic tasks.
3. Actual sparse execution or a credible FLOP model showing how write-rate reductions translate into compute savings.
4. Comparison against a more faithful FG2-GDN/KDA baseline or integration with a real linear-attention implementation.
5. Longer contexts beyond 256 tokens.

## Sparse execution/FLOP framing

See `docs/sparse_execution_and_flop_model.md`. Current evidence supports an algorithmic memory-update reduction of roughly 8x-32x. The correct near-term claim is reduction in delta-memory update work, not full-model speedup. A future implementation should add a packed-event sparse update path and then benchmark wall-clock latency.

## 512-token scaling result

EXP-003-run-026 extends the calibrated single-query curriculum to 512 tokens. The routed model achieved accuracy 0.998 at seq_len 512 with write rate 0.015625 (8 writes / 512 tokens), while the always-update baseline wrote 0.998 of tokens. This pushes the memory-update reduction claim from 32x to about 64x on the synthetic associative-recall curriculum, with the caveat that route supervision remains synthetic.

## Multi-query 512-token scaling result

EXP-003-run-027 extends the calibrated multi-query benchmark to sequence length 515 (8 facts, 4 queries). The routed model achieved exact match 1.0 at all lengths with write rates 0.1194/0.0611/0.0309/0.0155, corresponding to roughly 8x/16x/32x/64x update-work reductions. This is now the strongest scaling evidence: sparse routing stores multiple associations, answers multiple queries, and preserves exact retrieval while update work scales with fact count rather than context length.

## Selective-copy benchmark result

EXP-004-run-002 adds a selective-copy / visible-marker benchmark. Sequences contain visible `(slot_marker, payload)` events among distractors and four final marker queries. Calibrated sparse routing achieved exact match 1.0 at sequence lengths 67/131/259/515 while writing only 0.1194/0.0611/0.0309/0.0155 of tokens. This broadens the evidence from associative recall to a RULER-style selective-copy family. The caveat remains that the initial run uses payload-position route supervision; a marker-derived or self-supervised route objective would make this benchmark more publishable.

## Marker-derived route calibration

EXP-004-run-003 reduces the route-label caveat for the selective-copy benchmark. Instead of supervising the route from hidden VALUE token types, the route target is derived from visible token IDs: write the token immediately after a visible slot marker. This retains exact match 1.0 through seq_len 515 with write rate 0.0155 at the longest length. The model still uses token-type embeddings internally, so this is not yet a raw LM setup, but it is a step from oracle labels toward observable event-boundary calibration.

## No-type-embedding selective-copy result

EXP-004-run-005 removes learned token-type embeddings from the selective-copy marker-derived route experiment. Exact match remains 1.0 through seq_len 515 with the same 0.0155 longest-length write rate. This narrows the caveat: sparse route supervision is derived from visible tokens and learned model inputs do not include role embeddings, although operational query/update masks are still part of the synthetic recurrent-memory implementation.

## No-route-supervision selective-copy result

EXP-004-run-006 tested selective-copy with no route supervision and no learned token-type embeddings. The routed model still achieved exact match 1.0 through seq_len 515, but write rate was 0.198 at the longest length rather than the near-minimal 0.0155 achieved by marker-derived route calibration. This provides a useful intermediate point: task+write loss can discover moderately sparse useful routing from visible markers, but event-boundary auxiliary calibration is needed for maximal efficiency.

## Unsupervised routing accuracy/sparsity tradeoff

EXP-004-run-008 swept write penalties for no-route-supervision selective-copy without type embeddings. Higher `lambda_write` can dramatically suppress distractor writes: at `lambda_write=0.28`, seq_len515 write rate reached 0.043 (query acc/write 21.56), but exact match dropped to 0.727. Lower penalties retained more writes and also undertrained in the shorter 1200-step sweep. This suggests a real task+write accuracy/sparsity tradeoff. A promising next method is scheduled routing: learn retrieval first, then anneal write penalty or add event-boundary distillation.

## Naive write-penalty annealing negative result

EXP-004-run-009 tested a simple no-route-supervision schedule from `lambda_write=0.035` to `0.28` after 1200 warmup steps. It failed to preserve exact retrieval and did not improve sparsity relative to the direct high-penalty diagnostic. This suggests the paper should not present naive annealing as a solution; event-boundary calibration or distillation remains the stronger route-learning approach.

## Visible-control selective-copy result

EXP-004-run-010 introduces a rawer visible-control selective-copy model. It removes learned type embeddings and derives key/value/query control from visible slot-marker token IDs plus final query positions. With marker-derived route calibration, routed exact match remains 1.0 through seq_len 515 with write rate 0.0155, while the baseline writes 0.9922. This is the cleanest current evidence that observable event-boundary sparse routing can preserve exact long-context retrieval with ~64x memory-update reduction.

## Visible-control no-supervision ablation

EXP-004-run-012 tests the visible-control selective-copy model without route supervision. It reaches only exact match 0.729 at seq_len 515 with write rate 0.356, versus exact match 1.0 and write rate 0.0155 with marker-derived route calibration in EXP-004-run-010. This is an important ablation: in the cleanest current setup, task loss plus write penalty alone is not enough; explicit observable event-boundary calibration is the architectural ingredient that yields near-minimal sparse writes.


## EXP-005 paper-facing benchmark update

EXP-005 replaces hidden type labels with explicit visible control tokens (`STORE slot payload`, `QUERY slot`). The first GPU run (EXP-005-run-002) trains only to ~1039 tokens and evaluates held-out ~2063 tokens. Routed event-calibrated memory reaches exact 1.0 with write rate 0.00388 and ideal split gates (key 0/value 1/distractor 0), while the dense always-update baseline has exact 0.9844 in this seed/sample. This is still synthetic, but it is a cleaner paper-facing selective-copy protocol than hidden-token-type supervision.

EXP-005-run-003 extends the control-token benchmark to held-out ~4096 tokens: trained only to seq_len1039, evaluated seq_len4111 over 64 sequences / 256 queries, routed exact 1.0 with write_rate 0.00195 and ideal value-only gates. This is a stronger paper-facing synthetic benchmark because the event structure is conveyed by explicit input tokens rather than hidden token-type embeddings.
