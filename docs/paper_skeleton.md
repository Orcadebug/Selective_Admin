# Paper Skeleton: Event-Calibrated Sparse Delta Memory for Long-Context Recurrent Models

## Working title

**Event-Calibrated Sparse Delta Memory: Scaling Recurrent Memory Updates with Facts Instead of Context Length**

## Abstract draft

Linear recurrent memory models such as GDN/KDA-style architectures update their state at every token, even though many long-context tasks contain sparse information-bearing events separated by long distractor spans. We propose **event-calibrated sparse delta memory**, a lightweight routing mechanism that writes to recurrent memory only at detected event boundaries. On controlled associative-recall and selective-copy benchmarks, the method preserves exact multi-query retrieval while reducing memory writes in proportion to event count rather than sequence length. In a visible-control selective-copy task with 8 events and 4 queries, the routed model achieves exact match 1.0 through 1027 tokens across three seeds with write rate 0.00779, a ~128x reduction versus always-update memory; a bounded run reaches 2051 tokens with write rate 0.00390 (~256x fewer writes). A sparse selected-event update microbenchmark shows corresponding update-level wall-clock speedups of ~122x at 1024 tokens and ~244x at 2048 tokens on a T4 GPU. Ablations show that naive task-loss-only routing and simple write-penalty annealing do not reliably recover near-minimal routes, motivating explicit observable event-boundary calibration.

## Main contribution

A sparse-write router for delta recurrent memory layers, trained or calibrated to identify information-bearing events, such that recurrent memory update compute scales as:

```text
O(num_events * d_key * d_value)
```

instead of:

```text
O(seq_len * d_key * d_value)
```

for the memory-update component.

## Proposed method section

### Dense delta memory baseline

At each token, compute key/value/query projections. Update memory with a delta rule:

```text
read = k_t^T S_{t-1}
delta = v_t - read
S_t = S_{t-1} + k_t delta^T
```

The baseline writes at almost every non-query token.

### Sparse routed delta memory

Add a lightweight router:

```text
g_t = sigmoid(MLP(h_t))
```

and update only when `g_t` passes a threshold or event-calibrated policy. For event-structured streams, route calibration can be derived from visible markers, e.g. write the payload immediately after a marker.

### Sparse execution

At inference, selected event positions are packed/gathered and only those positions execute the expensive memory update. Dense projections/router can still be computed for all tokens; the claim here is memory-update acceleration, not full-layer acceleration.

## Experimental sections

### 1. Associative recall proof-of-mechanism

- EXP-001: initial sparse write router positive.
- EXP-003: length/layout diagnosis.
- EXP-003-run-026/027: calibrated sparse routing to 512 tokens.

### 2. Visible-control selective-copy benchmark

- EXP-004-run-010: clean visible-control benchmark to 515 tokens.
- EXP-004-run-014/015: scaling and robustness to 1027 tokens.
- EXP-004-run-017: bounded scaling to 2051 tokens.

### 3. Sparse update microbenchmark

- EXP-003-run-025 and EXP-003-run-029 show selected-event update wall-clock speedups.

### 4. Ablations

- naive hierarchy fails;
- no-supervision top-k fails;
- task+write-only routing has accuracy/sparsity tradeoff;
- visible event-boundary calibration is needed for near-minimal writes.

## Main results table

| Task | Seq len | Baseline exact/acc | Baseline write | Routed exact/acc | Routed write | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| Assoc recall single-query | 512 | 0.984 acc | 0.9980 | 0.998 acc | 0.015625 | ~64x |
| Assoc recall 4-query | 515 | 0.996 exact | 0.9922 | 1.000 exact | 0.0155 | ~64x |
| Visible-control selective-copy | 1027 | 1.000 exact | 0.9961 | 1.000 exact | 0.00779 | ~128x |
| Visible-control selective-copy | 2051 | not rerun in bounded mission | — | 1.000 exact | 0.00390 | ~256x |

## Limitations to state clearly

1. Results are synthetic/control-task evidence, not yet natural-language long-context benchmarks.
2. Event calibration is derived from known/visible markers; raw LM self-supervised routing remains open.
3. Full layer speedup requires integrating sparse update into the model path; current timing isolates the recurrent memory update.
4. 2048 result is one bounded routed-only seed; needs robustness/full baseline for a publication table.

## Next action recommendations

1. Run 2048 visible-control robustness seeds and full baseline if runtime permits.
2. Add a full-layer sparse-eval path using packed selected writes.
3. Implement route distillation: marker-derived teacher route trains a student router that does not receive explicit marker-position target at test time.
4. Compare against additional sequence models or a stronger Transformer/linear-attention baseline on a standard long-context synthetic benchmark.


## Result update: control-token held-out 4096 robustness

EXP-005 uses visible `STORE slot payload` and `QUERY slot` tokens with no type embeddings. The routed model is event-calibrated from the visible token pattern. Training is capped at ~1024 tokens (`seq_len=1039`) and evaluation is held out at ~4096 tokens (`seq_len=4111`). Across seeds 67/68/69, each evaluated over 64 sequences / 256 query decisions, routed exact match is 1.000 with write rate 0.00195 and split gates key=0/value=1/distractor=0. This is the cleanest paper-facing retrieval result so far: memory writes scale with the 8 stored events rather than the 4111-token context.


## Result update: variable-query control-token layout

EXP-005-run-008 tests a harder layout where queries are not final: 25-75% of distractors appear after the query block. Training is capped at seq_len1039 and evaluation includes held-out seq_len2063. Baseline and routed models both reach exact 1.000; routed write rate is 0.00388 with split gates key=0/value=1/distractor=0. This indicates the control-token sparse-memory result is not merely an artifact of reading queries at the final time step, although the implementation still aligns query positions across examples within a batch.


## Current manuscript-ready result summary

See `docs/manuscript_results_draft.md` for the current paper-facing results section. The strongest result has moved from the early visible-control 2048 runs to EXP-005 control-token retrieval: explicit `STORE slot payload` / `QUERY slot` tokens, no type embeddings, training capped at seq_len1039, held-out seq_len4111 exact across seeds 67/68/69 with write_rate 0.00195 and split gates key=0/value=1/distractor=0. EXP-005-run-006 adds task-specific sparse full-forward timing: at seq_len4111, dense all-token recurrent execution is 2089.76 ms versus 12.69 ms for sparse control execution, a 164.70x speedup with max_logit_error 0.0 versus dense event-gated logits. Claims remain bounded to synthetic/control-token, event-calibrated routing and task-specific sparse execution.

## EXP-007 addendum: SparseKDA bridge as current strongest architecture-facing result

The paper direction should now foreground EXP-007 as the bridge from standalone sparse delta-memory mechanisms to KDA/GDN-style recurrent-memory token mixers. EXP-007 uses a minimal learned-alpha KDA-like residual block and tests corrected online overwrites, decoys, value-token distractors, and strict no-context/random controls.

Headline controlled result:

- At held-out seq_len2127, calibrated_sparse/router_only is exact across seeds 100/101/102 with write rate around 0.0075 vs oracle 0.00564.
- At held-out seq_len4175, calibrated_sparse/router_only is exact across seeds 104/105/106 with write rate around 0.0038 vs oracle 0.00287; EXP-007-run-028 confirms exact over 32 eval sequences.
- EXP-007-run-027 shows task-specific sparse event/query execution speedup of ~264x at seq_len4151 with exact logits vs dense event-gated reference.

Suggested revised title direction:

**Temporal Sparsification of Recurrent Memory Writes in KDA-like Long-Context Token Mixers**

Core limitation to keep explicit: route supervision is calibrated from visible contextual event syntax; raw task-loss/LM-loss route learning remains unsolved.
