# Literature Positioning: Event-Calibrated Sparse KDA/GDN Writes

## Core framing

Position the work as **temporal sparsification of recurrent memory writes** inside modern linear-attention / gated-delta sequence models.

One-liner:

> Unlike MoE routing, token pruning, and dense gated linear recurrences, we study event-calibrated sparse writes: an online mechanism that preserves per-token processing but commits only informative events to the KDA/GDN recurrent memory, yielding a controllable compute-memory tradeoff for streaming long-context sequence modeling.

## Closest neighboring literatures

### Conditional computation / MoE

MoE sparsifies which parameters process a token. Sparse KDA/GDN writes sparsify whether a recurrent fast-memory state is mutated at a timestep. Borrow useful tools: router regularization, z-loss, entropy/rate penalties, top-k/threshold routing, capacity constraints, and straight-through training.

### Token pruning / adaptive sequence length

Token pruning drops/merges tokens. Sparse writes can still process every token and produce every output; only selected events enter persistent memory. This is selective memory admission rather than sequence shortening.

### Recurrent memory compression

Transformer-XL, Compressive Transformer, Memorizing Transformer, RMT, and Infini-attention compress/cache past context. Sparse KDA/GDN writes decide online at the native recurrent-update equation whether each token modifies the fast-weight state.

### Mamba / SSM selective scan

Mamba makes recurrence parameters input-dependent but still updates every timestep. Event-calibrated sparse writes add a discrete/near-discrete update mask: many timesteps are read-only/decay-only/no-write. Phrase as event-triggered selective scan for linear-attention/delta states.

### RetNet / DeltaNet / Gated DeltaNet / KDA

These already have gates controlling retention/write magnitude. Our differentiator is to make the write gate thresholdable and budget-calibrated so the recurrence can skip update work at non-events.

### Adaptive computation / halting

ACT/SkipRNN/early-exit methods decide computation depth or hidden-state updates. Sparse KDA/GDN writes are specifically memory-write halting: tokens may still be processed, but only selected events modify long-lived associative state.

### Event-triggered control

Strong conceptual anchor: event-triggered controllers update only when innovation/error crosses a threshold. Event-calibrated memory writes can be framed as an event-triggered controller for recurrent memory, with a target write-rate/error tradeoff.

## Differentiators to emphasize

- Temporal sparsity, not expert sparsity.
- Write sparsity, not token pruning.
- Online/streaming, not retrospective block compression.
- Calibrated budget/rate/error tradeoff.
- Native to KDA/GDN fast-weight memory update equations.
- Interpretable event semantics: writes correspond to innovations, regime changes, or salient observations.

## Reviewer-safe related-work paragraph

Conditional computation has been widely explored through sparsely gated experts and adaptive depth, while efficient sequence models have pursued either shorter effective sequences through token pruning or dense recurrent alternatives such as SSMs, RetNet, and gated delta-rule attention. These approaches condition compute on the input, but they do not directly address when a recurrent fast-memory state should be modified. Gated DeltaNet/KDA-style models already contain write/forget gates, yet the recurrence is typically evaluated densely at every token. We introduce an event-calibrated write process that converts dense gated writes into budgeted online memory updates. Inspired by event-triggered control, the write decision is calibrated to a target event rate or innovation criterion, allowing the model to trade memory bandwidth and recurrent-update cost against accuracy while retaining streaming operation.

## Experimental baselines implied by the literature

- Dense KDA/GDN with same parameter count.
- Ordinary sigmoid write gate without calibration/rate objective.
- Random or periodic write masks at matched write rate.
- Payload-vocab classifier / token-identity route.
- Token pruning/downsampling where applicable.
- Mamba/RetNet/RWKV/linear-attention baselines for final paper positioning.
- Event-score ablations: beta magnitude, delta/update norm, surprise/prediction error, uncertainty/entropy, learned router.
