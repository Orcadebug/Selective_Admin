# Manuscript Results Draft: Event-Calibrated Sparse Delta Memory

## Paper claim boundary

We study a controlled but practically important regime for recurrent long-context memory: streams with sparse, observable write-worthy events embedded in long distractor spans. The contribution is not a generic language-model speedup and not an unsupervised router learned from raw LM loss. The supported claim is narrower and stronger:

> In event-structured long-context retrieval tasks, a calibrated sparse write route can make delta-memory updates scale with the number of stored events rather than sequence length, while preserving exact retrieval; when the selected events are executed sparsely, the task-specific recurrent path realizes large wall-clock speedups with identical logits to dense event-gated computation.

## Method summary

Dense delta-memory recurrent models update memory at almost every token. For key/value dimensions `d_k` and `d_v`, this makes the recurrent memory-update component scale as:

```text
O(L d_k d_v)
```

for sequence length `L`. Event-calibrated sparse delta memory adds a write gate `g_t` and performs the delta update only at information-bearing events:

```text
read_t  = k_t^T S_{t-1}
delta_t = v_t - read_t
S_t     = S_{t-1} + g_t k_t delta_t^T
```

When only `W` event payloads are selected, update work scales as:

```text
O(W d_k d_v), where W << L.
```

In the cleanest EXP-005 setup, event structure is represented by explicit input tokens:

```text
STORE slot payload
QUERY slot
```

The model receives token IDs only, with no token-type embeddings. The route target is derived from visible control-token syntax: write payload tokens following `STORE slot`; skip distractors, keys, control tokens, and query tokens.

## Main retrieval evidence

### Control-token held-out length generalization

EXP-005 is the current paper-facing benchmark. Models are trained only through approximately 1k-token contexts (`seq_len=1039`) and evaluated at held-out longer lengths.

| Run | Train max | Eval length | Seeds | Eval sample | Exact match | Query acc | Write rate | Route pattern |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| EXP-005-run-002 | 1039 | 2063 | 66 | 64 seq / 256 queries | 1.000 | 1.000 | 0.00388 | key 0 / value 1 / distractor 0 |
| EXP-005-run-003 | 1039 | 4111 | 67 | 64 seq / 256 queries | 1.000 | 1.000 | 0.00195 | key 0 / value 1 / distractor 0 |
| EXP-005-run-004 | 1039 | 4111 | 68,69 | 64 seq / 256 queries per seed | 1.000 | 1.000 | 0.00195 | key 0 / value 1 / distractor 0 |

Across three held-out 4096-token control-token seeds, routed memory writes only the 8 payload events in a 4111-token sequence. This is roughly a 512x reduction in writes relative to sequence length while preserving exact retrieval.

### Variable-query layout check

EXP-005-run-008 tests whether the result depends on placing all queries at the final time steps. It moves the query block earlier so that 25-75% of distractors appear after the queries.

| Run | Layout | Train max | Eval length | Baseline exact/write | Routed exact/write | Route pattern |
|---|---|---:|---:|---:|---:|---|
| EXP-005-run-008 | queries non-final; post-query distractors | 1039 | 2063 | 1.000 / 0.9981 | 1.000 / 0.00388 | key 0 / value 1 / distractor 0 |

This reduces the concern that the benchmark is solved only because queries are the final tokens. The current implementation still aligns query locations across examples within a batch, so fully interleaved per-example queries remain future work.

## Sparse execution evidence

EXP-005-run-006 implements a task-specific sparse full-forward path for the control-token benchmark. It computes token embeddings for all positions, but runs key/value/query projections and recurrent memory updates only on selected `STORE`/payload/`QUERY` positions. It is compared against dense all-token recurrent execution and dense event-gated execution that scans all tokens but writes only event payloads.

| Seq length | Dense all full | Sparse control full | Speedup vs dense all | Speedup vs dense event | Max logit error vs dense event |
|---:|---:|---:|---:|---:|---:|
| 1039 | 517.46 ms | 10.22 ms | 50.63x | 53.68x | 0.0 |
| 2063 | 1052.52 ms | 10.67 ms | 98.62x | 100.86x | 0.0 |
| 4111 | 2089.76 ms | 12.69 ms | 164.70x | 169.63x | 0.0 |

The sparse path exactly matches dense event-gated logits while increasingly outperforming dense recurrent scanning as context length grows.

## Ablations and negative results

The evidence also identifies what does **not** solve the problem:

- EXP-002: a naive hierarchical fast/slow memory did not solve length extrapolation.
- EXP-003 diagnostics: failures were largely layout/distribution shift rather than simple memory capacity failure.
- EXP-003 top-k no-supervision and straight-through top-k: task loss alone did not learn useful fact ranking.
- EXP-004 no-supervision visible-control: task+write loss produced either moderate sparsity or accuracy loss; near-minimal writes required event calibration.
- Naive write-penalty annealing did not recover the calibrated route.

These ablations support the method framing: the central architectural ingredient is **event-calibrated conditional memory updates**, not merely adding a write penalty.

## Conservative abstract-ready wording

Event-calibrated sparse delta memory reduces unnecessary recurrent memory updates in long event-structured streams. In explicit `STORE`/`QUERY` control-token retrieval tasks, a routed delta-memory model trained only to ~1k tokens generalizes to held-out ~4k-token contexts across three seeds, preserving exact retrieval while writing only 8 payload events in a 4111-token sequence. A task-specific sparse execution path matches dense event-gated logits exactly and achieves a 164.7x wall-clock speedup over dense all-token recurrent execution at 4111 tokens on a T4 GPU. These results show that, for event-structured retrieval, recurrent memory work can scale with stored events rather than context length. The current evidence is synthetic and event-calibrated; learning optimal routes from raw language-modeling loss and demonstrating generic LM acceleration remain open problems.

## Reviewer-risk checklist

Safe claims:

- controlled synthetic/control-token retrieval;
- event-calibrated sparse writes;
- held-out length generalization from ~1k to ~4k in EXP-005;
- exact retrieval across three 4096-token control-token seeds;
- task-specific sparse full-forward speedups with exact logits vs dense event-gated computation.

Unsafe claims:

- generic full-language-model speedup;
- raw LM-loss learning of optimal sparse routes;
- natural-language long-context generalization;
- official FG2-GDN/KDA replacement without integration.

Next experiments most likely to improve publishability:

1. Teacher-student route distillation: train a router from visible event labels, then evaluate without explicit route labels.
2. Fully interleaved/per-example query positions.
3. Standard RULER/selective-copy variant with the same event-calibrated memory mechanism.
4. Minimal FG2-GDN/KDA integration to show the sparse-write idea composes with their memory update parameterization.


## Adversarial audit caveat

A verifier flagged that EXP-005 remains a controlled parser-based benchmark. The model receives token IDs but the recurrent implementation uses explicit token-ID-derived masks for STORE/payload/QUERY roles; disjoint payload and distractor token ranges may let the router learn payload-token membership rather than contextual role. Sparse full-forward timing is task-specific and oracle-position based. Future claims should say “after threshold under calibrated supervision” for ideal routes, and should not imply generic LM routing or production full-model acceleration. The next key experiment is contextual-role routing where payload tokens can also appear as distractors and the route must depend on context.


## FG2-GDN/KDA transfer clarification

See `docs/fg2_transformer_transfer_note.md`. FG2-GDN/KDA/GDN should be treated as Transformer-like token-mixing/memory architectures, not unrelated RNNs. Sparse event routing is relevant because it targets the memory-update site, but current experiments do not yet prove integration into an official FG2-GDN/KDA layer or generic LM acceleration. The next bridge is a contextual-role routing task where payload tokens can also be distractors and the router must use context/residual features rather than token identity.


## Broad adversarial audit outcome

A third adversarial verifier concluded that the current evidence should be framed more narrowly than the original architectural rhetoric. The strongest safe claim is: in synthetic explicit event streams, under calibrated visible-route supervision, sparse selected-event delta updates preserve retrieval while reducing recurrent update work. The evidence does not yet establish a general FG2-GDN/KDA/Transformer architectural improvement, raw LM-learned routing, or generic long-context acceleration. The key loophole is parser/token-identity leakage: EXP-005 uses explicit masks and disjoint payload/distractor ID ranges. The next decisive experiment is a contextual-role anti-leak benchmark where payload tokens can also appear as distractors and route decisions must depend on context, plus eventual integration into a minimal faithful KDA/GDN/FG2-style layer.


## Breakthrough benchmark suite

See `docs/breakthrough_benchmark_suite.md` for the benchmark ladder needed to turn the current controlled mechanism into a breakthrough-level architectural claim. The suite separates mechanism proof, contextual anti-leak routing, decoys/interleaving, event-count scaling, sparse execution accounting, and minimal FG2-GDN/KDA-style integration.


## Literature positioning update

See `docs/literature_positioning_sparse_kda.md`. The strongest framing is temporal sparsification of recurrent memory writes: unlike MoE, token pruning, or dense selective SSMs, the method decides when to mutate KDA/GDN fast memory while preserving per-token processing and streaming operation.

## EXP-007 SparseKDA bridge: corrected mutable-memory evidence

The EXP-007 benchmark is the current strongest architecture-facing bridge from standalone sparse delta-memory tasks toward KDA/GDN-style token mixers. The model is a minimal learned-alpha KDA-like residual block with token embeddings, LayerNorm, recurrent key/value/query memory update, MLP, and query head. The task uses explicit but contextual control-language events with overlapping value/distractor vocabularies:

```text
REMEMBER slot IS value      # true write
MENTION slot IS value       # decoy, no write
REMEMBER slot MAYBE value   # decoy, no write
WHAT slot                   # query
```

The corrected benchmark includes online overwrites: after a later `REMEMBER slot IS new_value`, an immediate query must return the current value for that slot. Thus, the model must support mutable recurrent memory, skip decoys, and avoid writing raw value-token distractors. The sparse gate is calibrated by the visible contextual event pattern; this remains supervised/calibrated routing, not raw LM-loss route learning.

### Corrected 2k robustness

At held-out seq_len2127, with 12 true writes, the oracle write rate is 12/2127 = 0.00564. Across three seeds, calibrated sparse/router-only KDA remains exact with near-event-count writes, while random count-matched writes and strict no-context payload writes fail.

| Run | Seed | Seq len | Model | Exact | Query acc | Write rate |
|---|---:|---:|---|---:|---:|---:|
| EXP-007-run-020 | 100 | 2127 | oracle_event | 1.0000 | 1.0000 | 0.00564 |
| EXP-007-run-020 | 100 | 2127 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0.00744 |
| EXP-007-run-020 | 100 | 2127 | random_writer | 0.0000 | 0.0208 | 0.00627 |
| EXP-007-run-020 | 100 | 2127 | payload_no_context | 0.0000 | 0.5885 | 0.2493 |
| EXP-007-run-021 | 101 | 2127 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0.00739 |
| EXP-007-run-022 | 102 | 2127 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0.00776 |

Mean calibrated sparse write rate across seeds 100/101/102 is approximately 0.00753, about 1.33x the ideal oracle route.

### Corrected 4k evidence

At held-out seq_len4175, with 12 true writes, the oracle write rate is 12/4175 = 0.00287. Three small-eval seeds and one larger-eval spot check are exact for calibrated sparse/router-only.

| Run | Seed | Eval sample | Seq len | Model | Exact | Query acc | Write rate |
|---|---:|---:|---:|---|---:|---:|---:|
| EXP-007-run-024 | 104 | 8 seq | 4175 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0.00377 |
| EXP-007-run-025 | 105 | 8 seq | 4175 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0.00368 |
| EXP-007-run-026 | 106 | 8 seq | 4175 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0.00395 |
| EXP-007-run-028 | 107 | 32 seq | 4175 | calibrated_sparse/router_only | 1.0000 | 1.0000 | 0.00396 |

Random matched-write and strict payload-no-context baselines fail in all reported 4k runs. The mean calibrated sparse write rate over the three seed runs is approximately 0.00380, about 1.32x the ideal event route.

### Route-combine ablation

EXP-007-run-016 compared three ways to threshold learned write signals under the same learned-alpha KDA block on the corrected overwrite task:

| Route combine | Seq len | Exact | Query acc | Write rate |
|---|---:|---:|---:|---:|
| beta_only | 591 | 0.9167 | 0.9896 | 0.3058 |
| router_only | 591 | 1.0000 | 1.0000 | 0.0264 |
| router_beta | 591 | 1.0000 | 1.0000 | 0.0264 |

Beta-only thresholding behaves like a dense write-strength gate and writes many distractors; contextual router-only or router×beta produces sparse, exact routes. The current preferred controlled setting is `router_only`.

### EXP-007 sparse execution timing

EXP-007-run-027 measures task-specific sparse event/query execution inside the bridge. With identity retention and known event/query positions, sparse execution exactly matches dense event-gated logits while avoiding dense recurrent updates at every token.

| Seq len | Dense all recurrent ms | Sparse event/query ms | Speedup vs dense all | Max logit error |
|---:|---:|---:|---:|---:|
| 2103 | 1243.24 | 8.13 | 152.83x | 1.07e-6 |
| 4151 | 2570.54 | 9.75 | 263.55x | 9.54e-7 |

This timing evidence is task-specific and uses known event/query positions; it should not be described as generic LLM inference acceleration. It demonstrates that once event positions are available, the recurrent memory update/query component can scale much closer to event count than context length.

## Updated paper-facing summary

The strongest current claim is no longer just EXP-005 control-token sparse retrieval. EXP-007 shows a minimal KDA-like learned-alpha residual token mixer can use calibrated contextual sparse write gates to solve a corrected mutable-memory retrieval task with decoys and overlapping value/distractor vocabularies at 2k across three seeds and 4k in small-eval robustness, while writing near the 12-event oracle route. This strengthens the architectural relevance of the idea as **temporal sparsification of recurrent memory writes**. The main unresolved problem remains route learning without calibrated supervision.

## Reproducibility/provenance requirements for headline runs

For every headline EXP-007 run, the result markdown under `gpu/results/` preserves the exact runnable command, Colab session name, stdout/stderr, timestamps, and return codes. Starting with the patched runner after EXP-007-run-029, new result files also include local code snapshot hashes for key files and remote environment prints (`PYTHON`, `TORCH`, `CUDA_VERSION`, `GPU`). Earlier headline result files still contain exact commands and hardware/session information from Colab output/status, but not all have code hashes because the runner did not yet emit them.

Headline result files to archive with the paper draft:

- `gpu/results/EXP-007-run-020.md`, `021.md`, `022.md`: corrected 2k three-seed robustness.
- `gpu/results/EXP-007-run-024.md`, `025.md`, `026.md`, `028.md`, `029.md`: corrected 4k robustness/larger eval.
- `gpu/results/EXP-007-run-016.md`: beta-only vs router-only vs router×beta ablation.
- `gpu/results/EXP-007-run-023.md`, `027.md`: sparse-forward timing.

## Confidence intervals / failure counts for current headline tables

For retrieval exact-match tables, report failure counts as the primary uncertainty measure because most calibrated runs have zero failures.

- EXP-007 2k robustness: seeds 100/101/102 each evaluate 24 sequences / 192 query decisions (batch 8 × eval_steps 3 × total_queries 8). Calibrated sparse has 0/72 sequence-level failures and 0/576 query-decision failures across the three seeds.
- EXP-007 4k small-eval robustness: seeds 104/105/106 each evaluate 8 sequences / 64 query decisions (batch 4 × eval_steps 2 × total_queries 8). Calibrated sparse has 0/24 sequence-level failures and 0/192 query-decision failures across the three seeds.
- EXP-007-run-028: 0/32 sequence-level failures and 0/256 query-decision failures at seq_len4175.
- EXP-007-run-029: 0/128 sequence-level failures and 0/1024 query-decision failures at seq_len4175.

A simple conservative “rule of three” upper bound for zero observed failures is approximately 3/N: run-029 implies an upper bound of about 2.3% sequence failure rate over that evaluation distribution, and about 0.29% query-decision failure rate.

## Prominent sparse-execution caveat

The exact sparse-forward timing benchmark is deliberately narrower than the learned-alpha accuracy benchmark. It uses identity retention (`alpha_mode=identity`) and known event/query positions so that skipped non-event timesteps are exactly equivalent to dense event-gated execution. Learned-alpha exact skipping is not yet demonstrated: with learned alpha, dense recurrence decays memory on skipped non-event tokens, so exact sparse skipping would require either identity/no-op retention for skipped tokens, a composable retention product, or an approximate/error-bounded sparse retention model. Therefore sparse-forward timing supports task-specific event/query execution once positions are known; it does not yet prove generic learned-alpha LM inference acceleration.

## Beta-only ablation inclusion

EXP-007-run-016 should remain in the paper. It makes the mechanism more coherent: thresholding the native KDA beta write-strength gate alone (`beta_only`) writes many distractors and is not sparse enough (write_rate 0.3058 at seq_len591), whereas `router_only` and `router_beta` are exact and sparse (write_rate 0.0264). This argues that temporal sparsification needs a contextual event route, not merely hard-thresholding the existing dense write-strength gate.

## Weak-supervision / distillation limitation

EXP-007-run-030 is the first weak-supervision probe: `distilled_sparse` uses a lower route supervision weight (`--distill-supervision 0.05`) than calibrated sparse (`--route-supervision 0.2`). It is intentionally included even if it fails or times out, because it defines the current limitation honestly: the headline results use calibrated event-route supervision, and route learning/distillation remains an open problem.

## Weak-supervision probe result

EXP-007-run-030 completed after a fresh A100 session (`research_worker_a100d`) was created. A reduced-supervision model (`distilled_sparse`, route-label BCE weight 0.05) matched the standard calibrated sparse model (route-label BCE weight 0.2) on the corrected 2k overwrite/decoy task: both achieved exact 1.000 and write_rate 0.00735 at seq_len2127. Task+write-only, random matched-write, and strict payload-no-context baselines failed. This is encouraging because the route objective need not dominate the task loss, but it is not yet true distillation: route labels are still used directly during training. The next step is a teacher-student or pseudo-label experiment where route labels are used only to train/generate a teacher, then a student route is learned under weaker/no explicit labels.
