Also use the Codex sub-agents sparingly. The adversarial tarot one, because I use a lot of usage.# Consolidated Sparse Routing Claims and Evidence

## Candidate contribution

**Event-calibrated sparse delta memory:** add a lightweight router to recurrent delta-memory / GDN-style layers so memory writes occur only at information-bearing events instead of every token.

## Core claim

On synthetic long-context retrieval and selective-copy tasks, sparse routing can make memory-update work scale with the number of stored facts/events rather than sequence length, while preserving exact retrieval.

## Strongest evidence

| Evidence | Task | Length | Quality | Write rate | Efficiency implication |
|---|---|---:|---:|---:|---:|
| EXP-003-run-030 | fixed-offset single-query assoc recall | 512 | acc 1.000 | 0.015625 | ~64x fewer memory updates |
| EXP-003-run-027 | 4-query assoc recall | 515 | exact 1.000 | 0.0155 | ~64x fewer memory updates |
| EXP-004-run-010 | visible-control selective-copy | 515 | exact 1.000 | 0.0155 | ~64x fewer memory updates |
| EXP-004-run-013 | visible-control robustness seeds | 515 | exact 1.000 | 0.0155 | replicated seeds 53/54 |
| EXP-004-run-014 | visible-control selective-copy | 1027 | exact 1.000 | 0.00779 | ~128x fewer memory updates |
| EXP-004-run-015 | visible-control robustness seeds | 1027 | exact 1.000 | 0.00779 | replicated seeds 56/57 |
| EXP-004-run-017 | visible-control selective-copy | 2051 | exact 1.000 | 0.00390 | ~256x fewer memory updates |
| EXP-004-run-020 | visible-control baseline | 2051 | exact 1.000 | 0.9980 | dense reference |
| EXP-004-run-018 | visible-control 2048 robustness | 2051 | exact 1.000 | 0.00390-0.00686 | replicated seeds 59/60; exact robust |
| EXP-004-run-021 | visible-control 2048 larger eval | 2051 | exact 1.000 over 128 seq / 512 queries | 0.00390 | seed 60 larger eval |
| EXP-004-run-024 | headline 2048 baseline+routed | 2051 | both exact 1.000 over 128 seq / 512 queries | baseline 0.9980 vs routed 0.00390 | split metrics: routed key 0/value 1/distractor 0 |
| EXP-004-run-026 | held-out length visible-control | train max 1027, eval 2051 | both exact 1.000 | baseline 0.9980 vs routed 0.00390 | controlled held-out length generalization |
| EXP-004-run-027 | held-out 4096 pilot | train max 1027, eval 4099 | exact 1.000 in tiny sample | routed 0.00195 | route sparsity extrapolates; retrieval needs larger eval |
| EXP-004-run-028 | held-out 4096 larger eval | train max 1027, eval 4099 | exact 1.000 over 64 seq / 256 queries | routed 0.00195 | controlled held-out length generalization to 4096 |
| EXP-005-run-002 | control-token selective-copy | train max 1039, eval 2063 | routed exact 1.000; baseline exact 0.984 | routed 0.00388 vs baseline 0.9981 | visible STORE/QUERY tokens, no type embeddings |
| EXP-005-run-003 | control-token selective-copy | train max 1039, eval 4111 | routed exact 1.000 over 64 seq / 256 queries | routed 0.00195 | held-out 4096 with visible STORE/QUERY controls |
| EXP-005-run-004 | control-token 4096 robustness | train max 1039, eval 4111 | seeds 68/69 exact 1.000 over 64 seq / 256 queries each | routed 0.00195 | 3 total successful 4096 control-token seeds incl. run-003 |
| EXP-005-run-008 | control-token variable-query layout | train max 1039, eval 2063 | baseline+routed exact 1.000 | routed 0.00388 vs baseline 0.9981 | queries not final; 25-75% distractors after query block |
| EXP-003-run-025 | sparse update microbenchmark | 512 | exact equivalent update | selected-event 0.99ms vs dense 70.40ms | ~70.8x update wall-clock speedup |
| EXP-003-run-029 | sparse update microbenchmark | 1024/2048 | exact equivalent update | 0.97ms vs 119.04ms at 1024 | ~122x at 1024, ~244x at 2048 |
| EXP-003-run-033 | per-example sparse update benchmark | 1024/2048 | exact equivalent update | 1.41ms vs 121.31ms at 1024 | ~86x at 1024, ~178x at 2048 |
| EXP-003-run-034 | event-count scaling update benchmark | 2048 | exact equivalent update | W=8/16/32/64 | speedup falls as W grows: ~198x/~101x/~47x/~20x |
| EXP-004-run-023 | split gate metrics smoke | 67/131 | exact 1.000 | key 0.0 / value 1.0 | clarifies `gate_on_fact=0.5` means value-only routing |
| EXP-004-run-022 | visible sparse full-forward benchmark | 2051 | exact logits vs dense event-gated | sparse 7.34ms vs dense 1072.13ms | ~146x task-specific full-forward speedup |
| EXP-005-run-006 | control-token sparse full-forward | 1039/2063/4111 | exact logits vs dense event-gated | 12.69ms vs 2089.76ms at 4111 | ~165x task-specific full-forward speedup with STORE/QUERY controls |
| EXP-006-run-001 | textlike contextual anti-leak pilot | train max 535, eval 1047 | calibrated exact 1.000; task+write exact 0.094 | calibrated write 0.0206 | value tokens also appear as distractors; context helps but route not minimal |
| EXP-006-run-003 | textlike contextual anti-leak stronger calibration | train max 535, eval 1047 | calibrated exact 1.000 | calibrated write 0.00764 | ideal route despite value tokens as distractors; small pilot |

## Key ablations

| Ablation | Result | Interpretation |
|---|---|---|
| EXP-002 hierarchical fast/slow memory | failed length extrapolation | naive hierarchy is not the answer |
| EXP-003 layout diagnostics | append-only OK, random layouts fail | length failure is distribution/layout shift |
| EXP-003 top-k no supervision | failed | gate rankings do not naturally align with facts |
| EXP-004 no route supervision, no type embeddings | exact but write rate 0.198 at 515 in one run | task+write can learn moderate sparsity |
| EXP-004 high write penalty | write rate 0.043 but exact ~0.727 | pure task+write has accuracy/sparsity tradeoff |
| EXP-004 visible-control no supervision | exact ~0.729, write 0.356 | in cleaner setting, auxiliary event calibration is needed |

## Paper-safe wording

Supported:

> Event-calibrated sparse routing enables delta-memory recurrent layers to store long-context retrieval facts with near-minimal writes. In controlled associative-recall and selective-copy benchmarks, it preserves exact multi-query retrieval to ~1024 tokens across multiple seeds, and bounded runs scale to ~2048 tokens with exact retrieval and ~146x-256x fewer writes; held-out 4096 visible-control/control-token runs remain exact with ~512x fewer writes, including three control-token seeds. Sparse selected-event update microbenchmarks show corresponding update-level wall-clock speedups; with per-example variable routes, speedups are ~86x at 1024 tokens and ~178x at 2048 tokens on a T4 GPU; task-specific sparse full-forward benchmarks reach ~146x at ~2048 visible-control length and ~165x at ~4096 control-token length with exact logits vs dense event-gated computation.

Not yet supported:

> A generic/full language model is 64x faster. Task-specific visible-control/control-token sparse forwards are faster, but they are not general LM layer benchmarks.

> The router learns optimal write positions from raw language modeling loss alone.

## Remaining caveats

1. Benchmarks are synthetic; EXP-005 improves the setup by using visible STORE/QUERY control tokens instead of hidden type embeddings and reaches held-out ~4096, but it is still not natural language.
2. Strongest route is calibrated by known/visible event boundaries.
3. Full-model projections/router are still dense; only memory-update component is sparse.
4. Need a closer FG2-GDN/KDA integration or a standard long-context benchmark variant for a stronger paper. Historical EXP-003 associative runs with fixed distractor vocab before EXP-003-run-030 should be treated as superseded where the value-offset bug could matter. Older `gate_on_fact=0.5` tables average key+value gates; new metrics split `gate_on_key` and `gate_on_value`, and ideal value-only routing is key≈0/value≈1.

## Next experiments

1. **Held-out length/layout generalization:** train visible-control marker routing only up to ~1024 tokens, then evaluate at ~2048/4096 and with varied event/query layouts.
2. **Learned route student/distillation:** use marker-derived teacher routes to train a student router, then evaluate without explicit route labels; compare dense, oracle/marker, random-W, task+write, and top-k.
3. **Paper-grade robustness:** 3-5 seeds, >=1k sequences at the headline 2048 length, with split key/value gates and exact failure counts.
4. **Event-count retrieval scaling:** vary number of events W=8/16/32/64 in retrieval tasks, not just update microbenchmarks, to show accuracy and compute scale with event count.
5. **Less synthetic benchmark:** extend EXP-005 toward a standard RULER/selective-copy variant or a closer FG2-GDN/KDA integration.


## Adversarial audit caveat

A verifier flagged that EXP-005 remains a controlled parser-based benchmark. The model receives token IDs but the recurrent implementation uses explicit token-ID-derived masks for STORE/payload/QUERY roles; disjoint payload and distractor token ranges may let the router learn payload-token membership rather than contextual role. Sparse full-forward timing is task-specific and oracle-position based. Future claims should say “after threshold under calibrated supervision” for ideal routes, and should not imply generic LM routing or production full-model acceleration. The next key experiment is contextual-role routing where payload tokens can also appear as distractors and the route must depend on context.


## Current adversarially hardened claim boundary

After verifier-3, the central claim should be narrowed to synthetic explicit-event streams under calibrated visible-route supervision. The phrase “architectural improvement for FG2-GDN/KDA/Transformers” should be treated as a hypothesis/motivation until a minimal faithful KDA/GDN/FG2-style layer or Transformer-hybrid integration is tested. The highest-priority falsification is contextual-role anti-leak: payload values must also appear as distractors, with decoy syntax and interleaved queries, so a router cannot solve the task via token-ID membership.


## EXP-006 anti-leak pilot update

EXP-006-run-001 partially addresses the payload-vocabulary leakage critique by allowing value tokens to appear as distractors and giving the router previous+current embeddings. Calibrated contextual routing remains exact at held-out seq_len1047, but write_rate is 0.0206 rather than the ideal 0.0076 because some value-range distractors still pass threshold. Task+write-only routing fails. This supports contextual event calibration as a real lever, but also shows the harder setting is not yet near-minimal and needs threshold/training/scaling work before it can replace EXP-005 as the headline.


## EXP-006 threshold pilot update

EXP-006-run-002 shows simple threshold tuning is not sufficient in the contextual anti-leak setting. With seed 73, held-out 1047 query accuracy stayed at ~0.953 and exact at 0.8125 across thresholds, while write rate only improved from 0.0263 to 0.0224. This confirms the anti-leak task is a meaningful stress test: contextual calibrated routing can work in one pilot seed (EXP-006-run-001), but robustness/near-minimality is not yet solved.


## EXP-006 stronger calibration update

EXP-006-run-003 is the strongest anti-leak pilot so far. With value tokens also appearing as distractors, a contextual calibrated router using previous+current embeddings and stronger route supervision reaches exact held-out retrieval at seq_len1047 with ideal write_rate 0.00764, gate_on_value 1, gate_on_key 0, and gate_on_distractor 0. This partially closes the payload-vocabulary leakage critique, but only at ~1k length and one seed; multi-seed/larger-eval scaling is needed before making it a headline.


## Breakthrough benchmark suite

See `docs/breakthrough_benchmark_suite.md` for the benchmark ladder needed to turn the current controlled mechanism into a breakthrough-level architectural claim. The suite separates mechanism proof, contextual anti-leak routing, decoys/interleaving, event-count scaling, sparse execution accounting, and minimal FG2-GDN/KDA-style integration.


## EXP-007 SparseKDA Transformer bridge pilot

EXP-007-run-001 is the first positive bridge from standalone delta memory to a Transformer/KDA-style residual token-mixer block. The model includes embeddings, LayerNorm, residual update, KDA-like memory mixer with alpha/beta gates, contextual sparse write gate, MLP, and query head. On anti-leak textlike retrieval with 25% value-token distractors, calibrated_sparse matches dense_kda exact retrieval at seq_len279/535 while reducing write rate at 535 from dense_kda 0.3916 to 0.0150. Task+write-only fails. This materially strengthens architectural relevance, but remains a short pilot; scale/robustness and fair speed accounting are still required.


## EXP-006 noncontextual router baseline

EXP-006-run-006 is an important anti-leak baseline. With the same stronger calibration as the successful contextual seed 74 but no contextual router, held-out seq_len1047 query accuracy collapses to 0.0234, exact 0.0, and write_rate 0.2267 with many value-range distractor writes. This shows current-token identity is not enough when value tokens also appear as distractors; the route must use context.


## EXP-007 held-out 1047 SparseKDA bridge update

EXP-007-run-002 strengthens the Transformer/KDA-style bridge. A one-block residual+MLP KDA-like model trained through seq_len535 was evaluated held-out at seq_len1047 under value/distractor vocabulary overlap. Dense KDA and calibrated sparse both achieve exact 1.0, but dense writes ~0.321 of tokens while calibrated sparse writes the ideal 8/1047=0.00764 with gate_on_value 1 and key/distractor 0. This is the strongest evidence so far that event-calibrated sparse gates can operate inside a Transformer-like KDA token mixer, though longer lengths and robustness remain.


## EXP-007 held-out 2071 SparseKDA bridge update

EXP-007-run-003 scales the Transformer/KDA-style bridge to held-out seq_len2071. Dense_kda and calibrated_sparse both achieve exact 1.0, but dense writes ~0.304 of tokens while calibrated_sparse writes the ideal 8/2071=0.00386 with gate_on_value 1 and key/distractor 0. This is currently the strongest LLM-architecture-relevant evidence: sparse event gates work inside a residual+MLP KDA-like token mixer at ~2k context under value/distractor vocabulary overlap. Still needed: route learning without calibration, multi-seed robustness, decoys/interleaving, 4k scaling, and fair speed accounting.


## Literature positioning update

See `docs/literature_positioning_sparse_kda.md`. The strongest framing is temporal sparsification of recurrent memory writes: unlike MoE, token pruning, or dense selective SSMs, the method decides when to mutate KDA/GDN fast memory while preserving per-token processing and streaming operation.

## EXP-007 corrected 2k SparseKDA bridge claim update

Supported as of EXP-007-run-020/021/022:

> In a minimal learned-alpha KDA-like residual token-mixer block, calibrated contextual sparse write gates can solve a corrected online-overwrite, decoy, value-distractor retrieval task at held-out seq_len2127 across three seeds while writing near the event count. The oracle event route writes 12/2127 = 0.00564; calibrated sparse/router-only writes 0.00739-0.00776 and remains exact. Random count-matched writes and strict payload-no-context baselines fail.

Still not supported:

> The route is learned from raw LM/task loss alone, the method accelerates generic LLM inference, or the result transfers unchanged to an official FG2-GDN implementation.

## EXP-007 sparse-forward timing claim update

Supported as of EXP-007-run-023:

> In the EXP-007 mini SparseKDA bridge with identity retention and known event/query positions, a task-specific sparse event/query execution path exactly matches dense event-gated query logits and gives ~43x, ~77x, and ~145x speedup vs dense all-token recurrent updates at seq_len 567, 1079, and 2103 on A100.

Boundary:

> This is task-specific query-logit sparse execution, not generic Transformer/LLM inference speedup. Learned-alpha exact skipping and learned event-position detection are not yet demonstrated in the timing path.

## EXP-007 corrected 4k pilot claim update

Supported as of EXP-007-run-024:

> A minimal learned-alpha KDA-like bridge with calibrated contextual router-only sparse writes can solve a corrected online-overwrite, decoy, value-distractor retrieval task at held-out seq_len4175 in a first pilot, writing 0.00377 of tokens versus oracle 0.00287. Random count-matched writes and strict payload-no-context baselines fail.

Boundary:

> This is a one-seed small-eval pilot with calibrated supervision. The robust claim remains the three-seed 2k result until 4k is replicated with larger eval/more seeds.

## EXP-007 corrected 4k two-seed update

Supported as of EXP-007-run-024/025:

> In two small-eval seeds at held-out seq_len4175, calibrated contextual router-only sparse writes in the mini learned-alpha SparseKDA bridge solve the corrected online-overwrite/decoy/value-distractor task exactly while writing ~0.0037 of tokens, close to the 12-event oracle rate 0.00287. Random count-matched writes and strict payload-no-context baselines fail.

Boundary:

> This is still small-eval pilot evidence at 4k. Larger eval or another seed is needed before making it a robust headline; the three-seed 2k result is stronger statistically.

## EXP-007 corrected 4k three-seed update

Supported as of EXP-007-run-024/025/026:

> In a minimal learned-alpha KDA-like residual token-mixer block, calibrated contextual router-only sparse writes solve a corrected online-overwrite, decoy, value-distractor retrieval task at held-out seq_len4175 across three small-eval seeds. The oracle event route writes 12/4175 = 0.00287; calibrated sparse writes 0.00368-0.00395 and remains exact. Random count-matched writes and strict payload-no-context baselines fail.

Boundary:

> This is still calibrated-route synthetic/control-language evidence. The result supports temporal sparsification of recurrent memory writes in a mini KDA-like bridge, not raw LM-learned routing, an official FG2-GDN implementation, or generic LLM inference acceleration.

## EXP-007 4k sparse-forward timing update

Supported as of EXP-007-run-027:

> In the EXP-007 mini SparseKDA bridge with identity retention and known event/query positions, task-specific sparse event/query execution exactly matches dense event-gated logits and gives ~264x speedup vs dense all-token recurrent updates at seq_len4151 on A100.

Boundary:

> This timing evidence does not include learned-alpha decay skipping, learned event discovery, full Transformer/LM inference, or official FG2-GDN integration. It demonstrates that once sparse event positions are available, the recurrent-memory update/query component can be executed with latency scaling closer to event count than sequence length.

## EXP-007 corrected 4k larger-eval update

Supported as of EXP-007-run-028:

> A larger 4k held-out spot check (32 eval sequences) preserves exact retrieval for calibrated_sparse/router_only at seq_len4175 with write_rate 0.00396, while random matched-write and strict payload-no-context baselines fail.

Boundary:

> Still synthetic/control-language and calibrated-route evidence. This strengthens but does not eliminate the need for standard benchmark variants, learned-route training, and official/closer FG2-GDN integration.

## EXP-007 corrected 4k 128-sequence update

Supported as of EXP-007-run-029:

> In a 128-sequence held-out evaluation at seq_len4175, calibrated sparse/router-only in the mini learned-alpha SparseKDA bridge remains exact on the corrected online-overwrite/decoy/value-distractor task with write_rate 0.00386, close to the oracle event rate 0.00287. Random matched-write and strict payload-no-context baselines fail.

This is now the strongest single-sample 4k result; it complements the three-seed small-eval 4k robustness evidence.

## Required caveats for any headline EXP-007 claim

- Preserve exact runnable commands and result files for all headline runs; new runs after the runner patch also include code snapshot hashes and remote Python/Torch/CUDA/GPU metadata.
- Report failure counts alongside exact-match means. Current strongest 4k larger eval (`EXP-007-run-029`) has calibrated sparse 0/128 sequence failures and 0/1024 query-decision failures at seq_len4175.
- Make the sparse-execution caveat prominent: exact timing currently uses identity alpha and known event/query positions. Learned-alpha sparse timing is not yet solved.
- Include the beta-only ablation: native beta thresholding over-writes distractors; contextual router-only/router×beta is required for sparse event writes.
- Include weak-supervision/distillation attempts, including failures/timeouts, to avoid implying that raw route learning is solved.

## EXP-007 weak-supervision update

EXP-007-run-030 shows that lowering route supervision from 0.2 to 0.05 (`distilled_sparse`) still reached exact 1.0 at held-out seq_len2127 with write_rate 0.00735, matching calibrated sparse in that run. Safe claim: reduced route-label pressure can still recover the event gate on this synthetic corrected overwrite task. Unsafe claim: full teacher-student distillation or raw LM-loss route learning is solved; it is not.

## EXP-007 teacher-student route distillation update

EXP-007-run-041 supports a new bounded claim: a sparse event route learned by a calibrated teacher can be transferred to a student using teacher gate outputs, without direct parser route labels in the student route loss. The student matches teacher exact retrieval at seq_len2127 and seq_len4175 with near-identical write rates. This does not prove label-free or raw LM-loss route discovery; the teacher remains calibrated by parser labels.

## EXP-008 FG2-style bridge update

EXP-008-run-002 supports a stronger architecture-facing claim than EXP-007 alone: a temporal sparse write route composes with a closer channelwise-beta FG2-style recurrent memory update. In a sequential prototype with `k_hat = k * sqrt(beta)`, calibrated_sparse achieves exact 1.0 at seq_len2127 and 4175 with write rates 0.00749 and 0.00377, while dense_fg2 writes nearly every token and has exact 0.25/0.0625. Boundary: this is not official/chunkwise FG2-GDN and still uses calibrated supervision.

## EXP-008 route-combine ablation update

EXP-008-run-003 shows native channelwise beta alone is not sufficient as a sparse event selector in the closer FG2-style bridge: beta_only writes ~0.26 of tokens and reaches exact 0.625/0.4375 at 2k/4k, while router_beta is exact with write rates 0.00738/0.00383. This supports the claim that a separate contextual temporal route is needed even with FG2-style channelwise beta.

## EXP-008 multi-seed robustness update

EXP-008-run-004 adds seeds 124/125 to EXP-008-run-002 seed121 for the closer channelwise-beta FG2-style sparse bridge. Aggregate at seq_len4175: calibrated_sparse/router_only exact across 3 seeds, 0/48 sequence failures, 0/384 query failures, mean write_rate≈0.00378. Boundary remains: sequential prototype, calibrated route supervision, synthetic benchmark.

## EXP-009 RULER-style transfer pilot

EXP-009-run-001 supports the first recognizable-transfer claim: on a RULER-style mutable key-value template benchmark (`THE VALUE OF KEY K IS V`, decoys, overwrites, value distractors), calibrated sparse achieves exact=1.0 at seq_len2227 with write_rate=0.00539 (ideal 12/2227), while dense writes nearly every token and fails exact. Boundary: this is still a synthetic tokenized template benchmark, not official RULER/LongBench, and routing remains calibrated.

## EXP-009 4k RULER-style mutable KV transfer update

EXP-009-run-002 strengthens real-task/recognizable transfer: on a RULER-style mutable key-value template benchmark at seq_len4275, calibrated sparse/router_only and router_beta achieve exact=1.0 with write_rate=0.00281, matching the ideal 12/4275 event rate. Dense all-token memory fails exact while writing ~0.998 of tokens, and beta_only writes ~0.293 with exact=0.5. Boundary: EXP-009 is still synthetic tokenized templates with calibrated route labels, not official RULER/LongBench or label-free routing.

## EXP-009 4k multi-seed robustness update

EXP-009-run-003 adds seeds 130/131 to EXP-009-run-002 seed127 for the RULER-style mutable KV template benchmark. Aggregate at seq_len4275: calibrated sparse/router_only exact across 3 seeds, 0/48 sequence failures, 0/384 query failures, mean write_rate≈0.00287 near ideal 12/4275=0.00281. Boundary: still synthetic tokenized RULER-style templates and calibrated route supervision.

## EXP-009 8k scale pilot

EXP-009-run-004 extends RULER-style mutable KV transfer to seq_len8371. Calibrated sparse/router_only achieves exact=1.0 and query_acc=1.0 over 8 eval sequences / 64 queries, with write_rate=0.00143 matching ideal 12/8371. Boundary: single-seed/smaller sample, synthetic tokenized templates, calibrated route labels.

## EXP-009 hard anti-shortcut update

EXP-009-run-005 adds hard decoy templates and higher distractor pressure at seq_len4331: `hard_decoy_templates=true`, decoy_count=16, value_distractor_frac=0.5. Calibrated sparse/router_only remains exact=1.0, query_acc=1.0 with write_rate=0.00283 near ideal 12/4331=0.00277; dense fails exact with write_rate≈0.998, and beta_only collapses to no writes. Boundary: synthetic tokenized anti-shortcut templates with calibrated routing.

## EXP-009 teacher-student route transfer pilot

EXP-009-run-006 demonstrates teacher-gate route transfer on the RULER-style mutable KV benchmark using a cheaper L4 GPU: at seq_len2227, calibrated teacher and teacher-distilled student both achieve exact=1.0, query_acc=1.0, write_rate=0.00539, while task_write/no-route-label fails with no writes. Boundary: teacher remains parser-calibrated, sample is small (4 eval sequences / 32 queries), and this is route transfer rather than label-free routing.

## Compute backend claim boundary

Kaggle is now available as an authenticated runner path, but current Kaggle P100 + preinstalled Torch cannot execute CUDA tensor ops (`no kernel image is available for execution on the device`). Colab CLI remains the authoritative GPU environment for paper-facing PyTorch runs until Kaggle Torch compatibility or newer Kaggle GPUs are solved. To conserve credits, do not leave Colab sessions idle and prefer L4/G4/T4 pilots before A100.

## EXP-009 event-count scaling pilot

EXP-009-run-007 tests overwrite/event-count scaling on L4 with W=0/16/32 at ~4k. For W=16 and W=32, calibrated_sparse/router_only achieves exact=1.0 and query_acc=1.0 with write_rate matching true events: 24/4443=0.00540 and 40/4667=0.00857. W=0 has ideal write_rate=8/4219=0.00190 but only exact=0.5/query_acc=0.8125 under the short pilot, so event-count scaling is partially positive but not fully robust. Boundary: small eval, shorter training, synthetic RULER-style templates, calibrated routing.

## EXP-009 RULER-style export bridge

A no-Torch exporter now converts EXP-009 mutable KV examples into JSONL text/QA records (`experiments/exp_009_ruler_mutable_kv/export_ruler_style.py`). This improves auditability and is a bridge toward official/standard benchmark formatting, but it is not an official RULER score. Safe claim: EXP-009 semantics can be exported as RULER-style text QA examples. Unsafe claim: official RULER benchmark solved.

## EXP-010 Kaggle backend and span feasibility

EXP-010-run-001 establishes that Kaggle P100 can run the Research_exp PyTorch span-scaling missions after the runner installs torch==2.5.1+cu121. The tiny 80-step 4k/8k/16k pilot is undertrained and not accuracy evidence; it is backend/runtime feasibility. Safe claim: Kaggle can be used for credit-conservative pilots with `--setup-p100-torch`. Unsafe claim: EXP-010 span scaling is solved.

## EXP-010 same-window dense-vs-routed span pilot

EXP-010-run-002 provides the first clean next-package contrast: on the same EXP-009 RULER-style contexts, dense all-token memory mutation fails exact at 4k/8k while writing ~0.998/0.999 of tokens, whereas calibrated routed sparse is exact at 4k/8k with write_rate matching event-count ideals (12/4275=0.00281; 12/8371=0.00143). A routed 16k pilot is also exact at seq_len16563 with write_rate=0.00072=12/16563. Boundary: small eval (2 sequences/span), calibrated routing, synthetic RULER-style templates, no dense 16k baseline yet.

## EXP-011 hard anti-shortcut pilot

EXP-011-run-001 extends the dense-vs-routed contrast to hard decoys (`hard_decoy_templates`, 16 decoys, value_distractor_frac=0.5). At 4k/8k, dense all-token mutation still fails exact with query_acc=0.1875 and write_rate≈0.998/0.999, while calibrated routed sparse is exact with query_acc=1.0 and write_rate≈0.00277/0.00148. This supports the memory-admission thesis under stronger anti-shortcut pressure. Boundary: small eval, single seed, calibrated, synthetic RULER-style.

## EXP-011 hard anti-shortcut multi-seed aggregate

Combining EXP-011-run-001 seed210 with EXP-011-run-002 seeds211--213 gives a four-seed hard-decoy aggregate. Under `hard_decoy_templates`, 16 decoys, and value_distractor_frac=0.5, dense all-token mutation fails 16/16 eval sequences and 87/128 query decisions while writing ~0.998/0.999 of tokens. Calibrated routed sparse has 0/16 sequence failures and 0/128 query failures, with mean write rates ~0.00280 at 4k and ~0.00154 at 8k. Safe claim: controlled calibrated memory admission is robust across these pilot seeds under hard anti-shortcut pressure. Boundary: small eval, synthetic RULER-style, not label-free.

## EXP-012 RULER-style bridge artifact

A larger held-out hard JSONL bridge now exists at `data/exp009_ruler_style/heldout_hard_4k.jsonl` (128 examples, 4k distractors, hard decoys). Symbolic baselines show that an oracle true-write parser is exact, but overwrite-insensitive and any-key/value shortcut readers fail (first_true exact=0.0; latest_any_key_value exact=0.0156). Safe claim: the task can be exported and audited in a RULER-style QA JSONL shape with shortcut baselines. Unsafe claim: official RULER benchmark performance.

## EXP-010 16k same-window contrast

EXP-010-run-005 closes the pilot 16k same-window contrast after patching the Kaggle runner to exclude local `data/` artifacts from embedded bundles. At seq_len16563, dense all-token mutation fails exact with query_acc=0.3750 and write_rate=0.99952, while calibrated routed sparse is exact with query_acc=1.0 and write_rate=0.00072 (=12/16563). Safe claim: in the controlled RULER-style setting, the memory-admission contrast persists through a 16k pilot. Boundary: small eval, calibrated route, synthetic template benchmark.

## EXP-012 single-query bridge

The RULER-style bridge now includes a single-query-per-row export (`heldout_hard_4k_single_query.jsonl`, 1024 rows) with `context`, `question`, and `answers` fields. The oracle latest-true parser is exact while first-true and any-key/value shortcut baselines remain imperfect. This improves auditability and benchmark-shape compatibility, but does not convert the result into official RULER scoring.

## EXP-012 route-supervision ablation

EXP-012-run-001 confirms a key boundary. In the hard 4k/8k setting, supervised/calibrated routed sparse is exact with event-rate writes, but setting route_supervision=0.0 collapses to exact=0/query_acc=0 while still sparse: write_rate≈0.00358/0.00249 and gate_on_value=0.0. Safe claim: correct memory admission, not sparsity alone, drives reliability here. Unsafe claim: label-free route discovery is solved.

## EXP-010 larger-eval span contrast

EXP-010-run-006 repeats the 4k/8k/16k same-window dense-vs-routed contrast with 8 eval sequences per span. Dense all-token mutation fails 24/24 sequences and 101/192 query decisions while writing ~0.998--0.9995 of tokens. Calibrated routed sparse has 0/24 sequence failures and 0/192 query failures with write rates 0.00281/0.00143/0.00073. Safe claim: the controlled memory-admission contrast persists through 16k in larger pilot evals. Boundary: calibrated, synthetic RULER-style, not official benchmark scale.

## EXP-011 larger hard-eval correction

EXP-011-run-003 increases hard-decoy eval size to 8 sequences per span. Dense all-token still fails 16/16 sequences and 63/128 query decisions. Routed sparse is exact at hard 4k but has one 8k sequence/query failure: aggregate for run-003 is 1/16 sequence failures and 1/128 query failures, with near-event write rates. Therefore the strongest safe hard-decoy claim is near-perfect/robust, not flawless under all larger evals.

### EXP-012 bridge baseline hardening — fairer symbolic controls

Purpose: improve the official/near-official benchmark bridge and fair-baseline package without spending GPU. The JSONL evaluator now reports additional shortcut controls beyond `first_true` and `latest_any_key_value`: `majority_true` (frequency over true facts), `latest_global_value` (key-agnostic latest V-token recency), and `latest_true_ignore_key` (parses true writes but ignores key binding). These are local no-Torch audits of `data/exp009_ruler_style/heldout_hard_4k*.jsonl`.

Updated single-query bridge results over 1024 rows: oracle `latest_true` remains exact=1.0; `first_true` exact=0.5088; `majority_true` exact=0.5117; `latest_any_key_value` exact=0.7178; `latest_global_value` exact=0.5078; `latest_true_ignore_key` exact=0.5576. Multi-query 128-example exact matches remain 0.0 for first/majority/global/ignore-key controls and 0.0156 for any-key/value shortcut.

Interpretation: the RULER-style bridge is now harder to dismiss as solved by trivial recency, key-agnostic parsing, first-write, frequency, or decoy-as-write symbolic heuristics. Boundary remains unchanged: this is still an official-shape/auditable bridge, not official RULER harness scoring or neural benchmark performance.

### EXP-012 bridge hardening — RULER-compatible manifest fields

A read-only inspection of the upstream NVIDIA RULER repository showed that generated JSONL manifests commonly include `index`, `input`, `outputs`, `length`, `length_w_model_temp`, and `answer_prefix`. The EXP-009 JSONL exporter now emits those fields for both multi-query and single-query bridge rows while preserving audit metadata (`context`, `question`, `answers`, `query_key`, overwrite trace/config where applicable). `docs/paper_assets/official_ruler_bridge_note.md` records the upstream files inspected, field mapping, safe/unsafe claims, and the remaining official-scoring blocker. Safe claim: official-shape/RULER-compatible bridge artifact. Unsafe claim: official RULER benchmark score.

### Kaggle runner bundle fix and qgpu003 smoke

Diagnosis: recent quick Kaggle pushes failed with HTTP 400 `SaveKernel` after `paper_ingredients/` accumulated large local JSONL artifacts. The Kaggle runner excluded `data/`, docs, paper, and result directories but not `paper_ingredients/` or `papers/`, causing the embedded bundle to include a 61MB JSONL and a PDF. `scripts/run_gpu_mission_kaggle.py` now excludes `paper_ingredients` and `papers`; `tests/test_scaffold.py` checks these exclusions. Local bundle size dropped to ~107KB. Smoke mission `gpu/results/qgpu003.md` passed on Kaggle and reported `GPU=Tesla P100-PCIE-16GB`, confirming the runner push path works again.

### RULER bridge length-accounting correction

Auditor feedback noted that the prior `length` fields counted EXP-009 segments, not text/model tokens. The exporter now writes `length` as a whitespace-token approximation, `length_w_model_temp=length+1`, `length_unit='whitespace_tokens'`, and `segment_length` for the original EXP-009 part count. This remains not official RULER tokenizer accounting, but avoids conflating segment counts with benchmark token lengths.

### EXP-009 evaluator robustness metrics added

`experiments/exp_009_ruler_mutable_kv/train_eval.py` now reports explicit eval counts in addition to mean exact/query accuracy: `n_sequences`, `sequence_failures`, `n_queries`, `query_failures`, and `ideal_write_rate`. This addresses the next 16k-hard robustness requirement by making future result logs directly auditable rather than requiring failure counts to be inferred from means and eval batch sizes. No GPU was used for this code hardening.

### EXP-013-run-001 — hard-decoy calibrated sparse 16k robustness pilot

Purpose: address the active goal's stronger 16k hard-setting robustness target with a Kaggle-first sparse-only pilot, avoiding Colab. This run uses EXP-009 mutable-KV with `hard_decoy_templates`, `decoy-count 16`, `value_distractor_frac 0.5`, calibrated/router-only sparse admission, train distractors through 8k, and held-out eval at 16k.

Backend/provenance: Kaggle kernel `saipittala/exp013-hard16k-001`, launched with `scripts/run_gpu_mission_kaggle.py EXP-013-run-001 --setup-p100-torch --slug exp013-hard16k-001 --title "EXP013 Hard16k 001" --timeout 7200 --poll-seconds 180`. Runner bundle was fixed before launch to exclude `paper_ingredients/` and `papers/`; `qgpu003` smoke passed. Full result and code hashes are in `gpu/results/EXP-013-run-001.md`. No Colab session was used.

Result: calibrated_sparse at seq_len16619 achieved exact_match=1.0 and query_accuracy=1.0 over n_sequences=8 / n_queries=64 with sequence_failures=0 and query_failures=0. Write rate was 0.0007220651, matching ideal_write_rate 12/16619=0.0007220651; gate_on_value=1.0 and gate_on_key/gate_on_distractor=0.0. Training time on Kaggle P100 after setup was ~6825 ms/step.

Interpretation: this materially improves the hard-setting 16k story: calibrated sparse memory admission remains exact at 16k under hard decoys in a larger pilot eval. Boundary: single seed, sparse-only, calibrated route, synthetic/RULER-style prototype; dense 16k failure is inherited from EXP-010 non-hard and hard 4k/8k EXP-011 rather than rerun in this exact hard-16k setting. Next if spending more compute: sparse-only replication seeds 217/218 or hard teacher-student route transfer.

### EXP-013-run-002 — hard-decoy teacher-student route transfer through 16k

Purpose: address the less-privileged routing target with a Kaggle-first teacher-student route-transfer pilot under the hard decoy setting and 16k evaluation. The student receives route supervision only from teacher gates, not parser `route_target`; the teacher remains parser-calibrated. A task+write sparse negative control receives no parser or teacher route labels.

Backend/provenance: Kaggle kernel `saipittala/exp013-teacher16k-002`, launched with `scripts/run_gpu_mission_kaggle.py EXP-013-run-002 --setup-p100-torch --slug exp013-teacher16k-002 --title "EXP013 Teacher16k 002" --timeout 9000 --poll-seconds 180`. Full result and code hashes are in `gpu/results/EXP-013-run-002.md`. No Colab session was used.

Settings: EXP-009 mutable KV, `hard_decoy_templates`, `decoy-count 16`, `value_distractor_frac 0.5`, train distractors through 8k, eval at seq_len4331/8427/16619, 4 eval sequences / 32 queries per span. Teacher steps=350, student steps=350, hard teacher threshold=0.1, `route_combine=router_only`, `include_task_write`.

Results: teacher_calibrated and student_teacher_distilled were exact at 4k/8k/16k: exact_match=1.0, query_accuracy=1.0, sequence_failures=0/4, query_failures=0/32 at each span, with write_rate exactly matching ideal event rates (0.0027707, 0.0014240, 0.0007221) and gate_on_value=1/key=0/distractor=0. The task_write negative control failed completely at all spans: exact_match=0, query_accuracy=0, sequence_failures=4/4, query_failures=32/32, gate_on_value=0, and tiny distractor-only write rates.

Interpretation: this materially strengthens the routing story. It shows hard-decoy route transfer from a calibrated teacher through 16k, while no-route-label task+sparsity training fails. Boundary: not label-free route discovery; the teacher is still parser-calibrated, eval is single-seed/small, and the task remains controlled/RULER-style synthetic. Safe claim: teacher-gate route transfer works in a hard 16k pilot and is less privileged than direct parser labels for the student. Unsafe claim: label-free routing solved.
