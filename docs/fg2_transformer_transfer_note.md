# FG2-GDN / KDA / Transformer Transfer Note

## Correction to framing

The sparse-routing experiments should not be framed as applying to a completely separate RNN family. FG2-GDN/KDA/GDN-style models are best understood as Transformer-like sequence architectures where the usual attention/token-mixing mechanism is replaced or augmented by a gated/delta/kernelized recurrent memory update. They often retain the broader Transformer-block ecosystem: token embeddings, residual streams, normalization, MLP blocks, and autoregressive training.

So the relevant question is not:

> Can a recurrent trick be inserted into an unrelated Transformer?

The relevant question is:

> Can event-gated sparse writes be inserted into the GDN/KDA/FG2 token-mixing/memory-update component, while preserving the surrounding Transformer-style block and language-model training dynamics?

## What current experiments actually establish

Current EXP-003/004/005 evidence supports the memory-update component claim:

- dense delta memory needlessly updates on distractors;
- event-calibrated routes can write only information-bearing payloads;
- on controlled retrieval tasks, retrieval can stay exact while write count scales with event count `W` rather than sequence length `L`;
- task-specific sparse execution can skip recurrent update/projection work at non-events and match dense event-gated logits.

This is relevant to FG2-GDN/KDA because those architectures have a memory/token-mixing update site where conditional writes could plausibly be applied.

## What current experiments do **not** establish

They do not yet prove:

- integration into an official FG2-GDN/KDA layer;
- compatibility with full Transformer-block training dynamics;
- raw language-modeling loss learns good write routes;
- generic natural-language long-context improvements;
- full production LLM wall-clock acceleration.

## Key transfer risk

The current strongest router is event-calibrated. In EXP-005, visible `STORE`/`QUERY` syntax and parser masks determine key/value/query roles. A real FG2-GDN/KDA language model would need a router that can infer write-worthy events from contextual semantics. If the same token can be either a distractor or a value depending on context, a router that only sees the current token embedding is insufficient; it needs contextual features from the residual stream or prior tokens.

## Minimal next transfer experiment

A small but high-value bridge experiment should use:

1. shared value/distractor token IDs, so payload identity alone cannot reveal write targets;
2. a contextual router that sees at least previous-token/context features;
3. a Transformer-block-like wrapper or FG2/KDA-like token mixer;
4. calibrated teacher route versus task+write-only router;
5. held-out length evaluation.

If contextual calibrated routing remains exact and sparse when value tokens also appear as distractors, the argument becomes much stronger. If it fails, the central blocker is not sparse execution but contextual route learning.
