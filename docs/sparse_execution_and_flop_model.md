# Sparse Execution / FLOP Model for Sparse Memory Routing

## Motivation

Current EXP-001/003 prototypes prove that a learned route can reduce **memory writes** dramatically, but the PyTorch reference still loops over every token and computes router/update tensors densely. Therefore wall-clock latency is slower even when write rate is much lower.

For a publishable efficiency claim, we need to separate:

1. **Algorithmic sparse-write evidence**: already strong.
2. **Real sparse execution evidence**: still needed.

## Delta-memory update cost proxy

A simplified delta-memory write does approximately:

```text
read_current = k^T S              O(d_key * d_value)
delta = v - read_current          O(d_value)
update = k outer delta             O(d_key * d_value)
S += update                        O(d_key * d_value)
```

Dominant cost is `O(d_key * d_value)` per write. Always-update models pay this for almost every non-query token.

If a routed model writes `W` tokens out of sequence length `L`, the ideal sparse update compute scales as:

```text
O(W * d_key * d_value)
```

instead of:

```text
O(L * d_key * d_value)
```

So the theoretical update-work reduction is approximately:

```text
always_write_rate / routed_write_rate
```

## Current strongest reductions

### Single-query calibrated curriculum, seeds 36/37/38

| Seq len | Baseline write | Routed write | Theoretical update-work reduction |
|---:|---:|---:|---:|
| 64 | 0.9844 | 0.1250 | 7.875x |
| 128 | 0.9922 | 0.0625 | 15.875x |
| 256 | 0.9961 | 0.03125 | 31.875x |

### Multi-query calibrated curriculum

| Seq len | Baseline write | Routed write | Theoretical update-work reduction |
|---:|---:|---:|---:|
| 67 | 0.9403 | 0.1194 | 7.9x |
| 131 | 0.9695 | 0.0611 | 15.9x |
| 259 | 0.9846 | 0.0309 | 31.9x |

## Interpretation

The sparse router makes update work scale with the number of stored facts rather than total sequence length. In the current synthetic setup, there are 8 facts, and the calibrated policy writes exactly one token per fact. Thus:

```text
absolute writes ≈ 8
normalized write rate ≈ 8 / L
```

This is why update-work reduction grows linearly with sequence length.

## Engineering path to real speedup

### V1: packed event update prototype

For inference/evaluation, after computing route gates:

```python
selected = gate >= threshold
selected_indices = selected.nonzero()
```

Then update memory only at selected positions. This still has overhead from routing all tokens, but skips expensive `k^T S` and outer-product updates for distractors.

### V2: segmented/gathered GPU implementation

Batch selected events by timestep or flatten `(batch, event)` pairs:

```text
selected keys:   [N_events, d_key]
selected values: [N_events, d_value]
```

For recurrent correctness, updates must preserve per-sequence order. In synthetic retrieval, selected events are sparse enough that a small loop over events is acceptable for proof. For production linear attention, this suggests a block-sparse/chunked update kernel.

### V3: Triton kernel

A custom Triton kernel could fuse:

```text
route threshold → gather selected k/v → state update
```

but this should wait until the PyTorch sparse-event reference proves wall-clock benefits.

## Caveat

A full language model still computes embeddings, projections, and router logits for every token. Sparse memory routing reduces the recurrent memory-update component, not necessarily the entire layer cost unless the architecture also conditionally skips expensive projections or deep compute.

Therefore a precise paper claim should initially be:

> Sparse memory routing reduces memory-update work by 8x-32x in synthetic long-context retrieval while preserving accuracy.

not yet:

> Full model inference is 32x faster.

## EXP-003-run-025 measured sparse-update microbenchmark

A T4 GPU microbenchmark compared dense all-token delta-memory updates with sparse selected-event updates for 8 writes per sequence, batch 64, `d_key=d_value=64`.

| Seq len | Dense all-token ms | Sparse selected ms | Measured speedup | Theoretical reduction |
|---:|---:|---:|---:|---:|
| 64 | 7.59 | 1.00 | 7.56x | 8.0x |
| 128 | 14.90 | 0.96 | 15.59x | 16.0x |
| 256 | 28.91 | 1.55 | 18.64x | 32.0x |
| 512 | 70.40 | 0.99 | 70.81x | 64.0x |

The sparse selected update matched dense zero-gated output exactly (`max_error = 0.0`). This supports a memory-update-level wall-clock efficiency claim, while preserving the caveat that full model speedup needs sparse/fused projections or a full layer benchmark.

## EXP-003-run-029 update benchmark to 1024/2048

A second T4 microbenchmark extended the selected-event update timing to longer contexts with batch 32 and 8 selected writes.

| Seq len | Dense all-token ms | Sparse selected ms | Measured speedup | Theoretical reduction |
|---:|---:|---:|---:|---:|
| 512 | 60.16 | 1.02 | 59.09x | 64x |
| 1024 | 119.04 | 0.97 | 122.20x | 128x |
| 2048 | 241.47 | 0.99 | 243.72x | 256x |

The sparse selected update remained exactly equivalent to dense zero-gated updates (`max_error=0.0`) and roughly constant-time in this reference loop. This now matches the 1024-token visible-control retrieval result: 8 selected writes at length 1027 imply ~128x memory-update reduction, and the microbenchmark shows ~122x measured update speedup at length 1024.

## EXP-003-run-033 per-example selected-event update benchmark

The adversarial verifier noted that earlier timing used batch-shared selected positions. EXP-003-run-033 reran the benchmark with different selected write positions per example, sorted to preserve per-sequence causal order.

| Seq len | Dense all-token ms | Sparse per-example ms | Measured speedup | Theoretical reduction |
|---:|---:|---:|---:|---:|
| 512 | 61.11 | 1.39 | 43.99x | 64x |
| 1024 | 121.31 | 1.41 | 85.96x | 128x |
| 2048 | 242.51 | 1.37 | 177.58x | 256x |

The sparse output exactly matched dense zero-gated output (`max_error=0.0`). This is a stronger microbenchmark than batch-shared events because it includes per-example gather overhead while preserving event-order correctness.

## EXP-003-run-034 event-count scaling at fixed 2048 length

The adversarial verifier requested varying event count `W`. At fixed `L=2048`, batch 32, per-example selected positions:

| W | Sparse update ms | Measured speedup | Theoretical L/W |
|---:|---:|---:|---:|
| 8 | 1.37 | 197.57x | 256x |
| 16 | 2.62 | 101.28x | 128x |
| 32 | 4.97 | 47.13x | 64x |
| 64 | 12.06 | 19.68x | 32x |

This confirms sparse update work scales primarily with selected event count. The gap between measured and theoretical speedup grows for larger W due to Python-loop and gather overhead; a fused kernel should improve this.

## EXP-004-run-022 visible sparse full-forward benchmark

A task-specific visible-control sparse forward path was benchmarked against dense all-token and dense event-gated forward passes. It includes token embedding/norm, selected key/value/query projections, recurrent updates, and output heads. At batch 32 on T4:

| Seq len | Dense all full ms | Sparse visible full ms | Speedup vs dense all | Max logit error vs dense event |
|---:|---:|---:|---:|---:|
| 515 | 247.61 | 5.85 | 42.29x | 0.0 |
| 1027 | 528.67 | 6.88 | 76.82x | 0.0 |
| 2051 | 1072.13 | 7.34 | 146.12x | 0.0 |

This is not a generic LM benchmark, but it demonstrates that visible sparse routing can yield large full-forward speedups in the controlled task when projections/updates are skipped for distractors.


## EXP-005 control-token sparse full-forward timing

EXP-005-run-006 extends the task-specific sparse full-forward evidence to explicit `STORE`/`QUERY` control tokens. At batch 32 on a T4, sparse selected-event execution exactly matches dense event-gated logits (`max_logit_error=0.0`) and improves wall-clock full-forward time from 2089.76 ms to 12.69 ms at sequence length 4111, a 164.70x speedup versus dense all-token recurrent updates and 169.63x versus dense event-gated scanning. This remains a task-specific sparse path: embeddings are still computed for all tokens and visible control-token positions are used to skip key/value/query projections and recurrent memory updates on distractors. It should not be described as generic LM acceleration.
