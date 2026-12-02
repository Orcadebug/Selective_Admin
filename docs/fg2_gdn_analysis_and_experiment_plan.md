# FG2-GDN Analysis and First Experiment Plan

## Paper mechanism summary

FG2-GDN extends the GDN/KDA delta-rule recurrent memory family. In this family, the recurrent matrix state `S_t` stores key→value associations and is updated by a delta correction:

```text
S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
```

GDN adds scalar forgetting `alpha_t`; KDA makes forgetting channel-wise with `Diag(alpha_t)`. FG2-GDN's main move is to make the delta learning rate `beta_t` channel-wise, while preserving the diagonal-plus-low-rank/chunkwise-parallel structure by scaling key/value symmetrically:

```text
k_hat_t = sqrt(beta_t) * k_t
v_hat_t = sqrt(beta_t) * v_t
S_t = (I - k_hat_t k_hat_t^T) Diag(alpha_t) S_{t-1} + k_hat_t v_hat_t^T
```

FG2-GDN+ decouples erasure and writing with separate key/value beta vectors. Its reported results improve LM, RULER, and LongBench over GDN/KDA with <5% prefill overhead relative to KDA.

## Structural limitations / scaling levers

The paper improves **how** a memory write happens, but it keeps several large assumptions:

1. **Uniform per-token work**: every token still pays the recurrent update path.
2. **Uniform memory interaction**: the model updates compressed state at every step rather than deciding whether a token deserves storage.
3. **Single-resolution state**: no explicit fast/slow memory hierarchy or token-importance-conditioned resolution.
4. **No explicit compute budget objective**: improvements are measured mostly at fixed architecture/compute, not by learned intelligence-per-FLOP.
5. **Finite-state saturation remains**: hybrid MLA layers compensate for finite recurrent memory, but the recurrent memory itself does not learn when to conserve capacity.
6. **No route interpretability**: alpha/beta are fine-grained gates but not explicit sparse decisions over skip/write/read/deep-compute actions.

## Breakthrough-level hypothesis

A field-level improvement for this line may come from moving beyond better gates toward **sparse/hierarchical memory-compute routing**:

> Long-context recurrent models should learn when to skip, write memory, retrieve state, promote information to slower memory, or spend extra computation, instead of applying uniform recurrent memory computation to every token.

This is not a standard MoE proposal. MoE is only the impact benchmark: it improved capability/efficiency by conditionalizing computation. Here the conditional object is the model's internal memory and reasoning actions.

## Candidate architecture directions

### A. Sparse Write-Routed Delta Memory

A learned gate `g_write(t)` controls whether/how strongly the token updates delta memory. Training uses continuous gates plus an L1/budget penalty; inference can threshold/top-k.

Claim: match or improve retrieval while writing only important tokens.

### B. Read/Write/Deep-Compute Action Router

A router emits actions: skip, write, read, deep-compute. Expensive operations are sparse and budgeted.

Claim: improves accuracy-per-FLOP by spending compute near facts and queries.

### C. Hierarchical Fast/Slow Delta Memory

Maintain fast state for recent/local associations and slow state for promoted high-confidence facts. A router chooses whether to write fast only or promote to slow memory.

Claim: improves long-context retention and reduces interference.

### D. Confidence/Surprise-Gated Memory

Write strength depends on prediction error and memory confidence. Predictable tokens are skipped; surprising facts are written.

Claim: improves capacity use and resists overwriting.

## First experiment choice

Start with **A: Sparse Write-Routed Delta Memory** because it is the fastest falsifiable proof-of-mechanism. It directly tests whether learned sparse memory writes can maintain associative recall while reducing writes.

## EXP-001 benchmark: Sparse associative recall with distractors

### Task

Synthetic sequences contain many distractor tokens and sparse key/value fact tokens. At the end, a query key asks for its associated value.

Example conceptual sequence:

```text
noise noise KEY_17 VALUE_3 noise noise KEY_42 VALUE_8 ... QUERY_KEY_17 -> VALUE_3
```

### Models

1. **Always-update FG2-style baseline**: every token updates delta memory.
2. **Routed-write model**: same state/update family, but token writes are multiplied by learned `g_write(t)` with a budget penalty.

### Metrics

- Query accuracy.
- Mean write rate.
- Accuracy per write rate.
- Latency on GPU.
- Peak VRAM on GPU.
- Router behavior: mean gate on fact tokens vs distractors vs query tokens.

### Success criterion

A meaningful first positive result is:

```text
Routed model accuracy >= baseline accuracy - small tolerance
AND routed write rate substantially lower than baseline, ideally <= 50%.
```

An even stronger result is higher accuracy at a matched write budget or better extrapolation to longer contexts.

### Kill criteria

- Router collapses to always-write or always-skip.
- Accuracy drops sharply under reasonable write budgets.
- Gate usage does not distinguish facts from distractors.
- GPU prototype is blocked or numerically unstable after targeted fixes.

## Implementation protocol

1. Codex CLI implements a minimal PyTorch experiment under `experiments/exp_001_sparse_write_router/`.
2. CPU structural tests should run locally but are not authoritative.
3. Colab CLI runs the GPU mission using `scripts/run_gpu_mission_colab.py`.
4. Results go in `gpu/results/` and human analysis goes in `docs/results_log.md`.
