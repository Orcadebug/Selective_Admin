# Official RULER Bridge Note

This note records the local inspection of the official RULER repository interface and how the EXP-009 export now maps to it.

## Upstream reference inspected

A temporary read-only clone of `https://github.com/NVIDIA/RULER` was inspected. Key files:

- `scripts/data/synthetic/constants.py`
- `scripts/data/synthetic/niah.py`
- `scripts/data/synthetic/variable_tracking.py`
- `scripts/synthetic.yaml`

Observed generated JSONL/manifest fields include:

- `index`
- `input`
- `outputs`
- `length`
- `length_w_model_temp`
- `answer_prefix`
- task-specific fields such as `token_position_answer`

RULER tasks relevant to this paper's bridge include NIAH retrieval (`niah_*`) and multi-hop variable tracking (`vt`). Official RULER is a long-context LM evaluation harness, not a recurrent-memory prototype harness.

## Current EXP-009 compatibility update

The EXP-009 exporter now emits RULER-compatible manifest fields for both multi-query and single-query rows:

- `index`
- `input`
- `outputs`
- `answer_prefix`
- `length`
- `length_w_model_temp`

Length caveat: these `length` fields are whitespace-token approximations for manifest compatibility, not official model-token counts. The exporter also records `length_unit='whitespace_tokens'` and `segment_length` so the EXP-009 generator length and the approximate text length are not conflated.

The single-query export also keeps `context`, `question`, `answers`, `query_key`, `source_example_id`, and `query_index` for auditability.

## Safe claim

EXP-009 now has an official-shape / RULER-compatible JSONL bridge for a mutable key-value task, with hard decoys and symbolic shortcut baselines. This makes the benchmark artifact easier to audit and easier to adapt into a standard RULER-style generation/scoring pipeline.

## Unsafe claim

This is not yet an official RULER score. It does not run through RULER's model prediction scripts, official task registry, or official evaluation command. It also evaluates a custom mutable-KV task rather than a stock RULER task.

## Shortest remaining path to official scoring

1. Add a custom RULER task entry mirroring EXP-009 mutable-KV semantics, or adapt EXP-009 to the closest stock RULER task family (`niah_multiquery` or `variable_tracking`).
2. Generate length-controlled JSONL under RULER's `data/` layout.
3. Run RULER's prediction/evaluation scripts against at least one baseline model or the prototype adapter if compatible.
4. Report official command lines and preserve outputs.

## Current blocker

The recurrent-memory prototype is not a drop-in autoregressive LM served by RULER's vLLM/API wrappers. Therefore, official RULER scoring requires either (a) wrapping the prototype behind a compatible generation interface, or (b) using the official RULER harness only for data/evaluation shape while clearly labeling the prototype evaluation separately.
