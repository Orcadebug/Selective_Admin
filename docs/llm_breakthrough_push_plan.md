# LLM-Community Breakthrough Push Plan

## Objective

Move from a controlled sparse delta-memory mechanism paper to evidence that the LLM/Transformer/FG2-GDN/KDA community would treat as a serious architectural contribution.

The current bottleneck is clear after EXP-006:

> Sparse execution works when routes are good; event calibration works in clean settings; the hard unsolved problem is robust contextual route learning and integration into a Transformer-like token-mixing layer.

## Immediate strategic shift

Stop optimizing only the clean EXP-005 benchmark. Focus on the evidence that closes the gap to LLM relevance:

1. **Contextual route learning under anti-leak conditions.**
2. **Minimal Transformer/KDA/GDN-style block integration.**
3. **Fair end-to-end FLOP/latency accounting.**
4. **Standard-ish long-context retrieval benchmark framing.**

## Active parallel agents

Four sub-agents have been launched:

| Agent | Mission |
|---|---|
| `fg2-integration-scout` | minimal faithful FG2/KDA/GDN/Transformer-style integration plan |
| `benchmark-strategist` | 48-hour breakthrough benchmark suite and mission specs |
| `route-learning-specialist` | teacher-student/self-supervised route learning plan |
| `speed-accountant` | credible speed/FLOP accounting acceptable to LLM researchers |

## What would make the paper compelling

### Minimum credible LLM-community package

1. **Mechanism result:** EXP-005/006-style sparse memory writes scale with events.
2. **Anti-leak result:** contextual router handles overlapping value/distractor vocab over multiple seeds.
3. **Learned route result:** student router approximates teacher route without explicit labels at eval.
4. **Transformer-like integration:** sparse gate inside a small residual token-mixer block, not standalone memory only.
5. **Fair speed accounting:** include router/projections/MLP and report end-to-end plus component speed.
6. **Standard-ish benchmark:** RULER/selective-copy/needle-like formulation rather than only custom STORE/QUERY tokens.

### Strong headline target

> A sparse event-gated KDA/GDN-style token mixer achieves the same retrieval quality as dense recurrent memory on held-out long-context anti-leak retrieval, while reducing memory-update work by O(L/W), with measured end-to-end speed/FLOP improvements in a Transformer-style block.

## Fast 48-hour execution plan

### Track A — Route learning breakthrough

Implement teacher-student route distillation for EXP-006:

- teacher target: contextual event route (`value after IS` only);
- student input: local contextual hidden features, not labels at eval;
- losses:
  - task cross-entropy;
  - write penalty;
  - distillation BCE/KL to teacher route;
  - optional margin loss separating true values from value-distractors;
- compare:
  - oracle/calibrated route;
  - student distilled route;
  - task+write-only;
  - payload-vocab classifier.

Fast success target:

- held-out 1047 exact >=0.99;
- write rate <=1.25x ideal;
- value-distractor gate <=0.01.

### Track B — Minimal Transformer/KDA-style block

Add a tiny residual block:

```text
x = x + sparse/dense delta-token-mixer(norm(x))
x = x + MLP(norm(x))
```

Compare dense vs sparse memory update inside the token mixer on textlike retrieval.

Report:

- exact match;
- write rate;
- dense vs sparse component FLOPs;
- end-to-end block latency;
- router/projection overhead.

### Track C — Standard-ish benchmark wrapper

Recast EXP-006 into naturalized retrieval strings/tokens:

```text
Remember that Alice's code is 48291. ... What is Alice's code?
```

Even if tokenized synthetically, avoid artificial STORE/QUERY vocabulary in paper-facing benchmark names. Include value-as-distractor and decoys.

### Track D — Speed accounting

Produce tables with three layers:

1. memory-update-only theoretical FLOPs;
2. token-mixer component measured latency;
3. full block measured latency including MLP/router/projections.

Never claim generic LLM speedup until Track B/C demonstrate it.

## Current status after EXP-006-run-005

EXP-006 stronger calibration is not robust enough yet:

- seed 74: exact and ideal write rate;
- seed 75: exact but extra distractor writes;
- seed 76: ideal write rate but retrieval errors.

This is scientifically useful: it identifies contextual route learning as the true bottleneck. A breakthrough paper must solve or honestly characterize this bottleneck.


## Literature positioning update

See `docs/literature_positioning_sparse_kda.md`. The strongest framing is temporal sparsification of recurrent memory writes: unlike MoE, token pruning, or dense selective SSMs, the method decides when to mutate KDA/GDN fast memory while preserving per-token processing and streaming operation.
