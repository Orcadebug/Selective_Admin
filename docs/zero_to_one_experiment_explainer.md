# Zero-to-One Experiment Explainer

## What this document is for

This file is the "tell the whole story" version of the repository.

Its job is to let you explain:

- what problem the project started from;
- why FG2/GDN/KDA mattered as the starting point;
- what hypothesis the project was actually testing;
- what each experiment did;
- what worked;
- what failed;
- why some failures were informative instead of pointless;
- what the current strongest claims are;
- what is still not proven.

This is intentionally broader than a paper abstract and more honest than a hype summary. It is meant to be the document you can use when someone says:

> "Walk me through the whole thing from the beginning."

## Short executive summary

The project started from a simple but important question:

> If FG2/GDN/KDA-style recurrent memory updates are useful, why should the model pay the full write/update cost on every token, including obvious distractors?

The core idea that emerged is:

> Keep the recurrent memory mechanism, but learn or calibrate a sparse write route so that only information-bearing events actually mutate memory.

The project then moved through seven major stages:

1. `EXP-001`: prove the sparse write idea on the smallest synthetic associative recall task.
2. `EXP-002`: test whether a naive fast/slow memory hierarchy fixes length generalization.
3. `EXP-003`: diagnose why length extrapolation failed, add curriculum, calibration, multi-query tests, and sparse update benchmarks.
4. `EXP-004`: move from hidden token-type supervision to visible-control selective-copy tasks.
5. `EXP-005`: build a cleaner paper-facing explicit control-token benchmark at ~2k and ~4k context.
6. `EXP-006`: address the anti-leak critique by making value tokens also appear as distractors, forcing routing to depend on context.
7. `EXP-007`: bridge the idea into a mini KDA-like residual token-mixer block with decoys, overwrites, and sparse execution timing.

The strongest current conclusion is narrow but real:

> In synthetic event-structured retrieval tasks, under calibrated visible/contextual route supervision, sparse recurrent memory writes can preserve exact retrieval while making memory-update work scale with the number of true stored events rather than total sequence length.

The strongest non-claim is equally important:

> This does not yet prove generic language-model routing, official FG2-GDN integration, or production LLM speedup.

That honest boundary is part of the value of the project.

---

## 1. The conceptual starting point

### 1.1 The base family: delta-rule recurrent memory

The mathematical base of the project is the delta-memory / fast-weight / KDA-GDN family.

At a high level, these models maintain a recurrent memory matrix `S_t` that stores key-value associations over time. A token produces something like:

- a key `k_t`
- a value `v_t`
- gating terms like `alpha_t` and `beta_t`

and the memory is updated online instead of recomputing full attention over the whole past.

The baseline delta-rule intuition is:

- read what the memory currently returns for key `k_t`;
- compare that read to the desired value `v_t`;
- write only the correction;
- carry the memory forward to the next token.

That is the heart of the "delta" update.

### 1.2 The FG2/GDN/KDA connection

The key note in [docs/fg2_gdn_analysis_and_experiment_plan.md](./docs/fg2_gdn_analysis_and_experiment_plan.md) is that FG2-GDN extends the GDN/KDA family by making the write learning rate more expressive while preserving the diagonal-plus-low-rank structure that makes the recurrence practical.

The repo’s summary equation is:

```text
S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
```

and the FG2-GDN-style symmetric scaling view is:

```text
k_hat_t = sqrt(beta_t) * k_t
v_hat_t = sqrt(beta_t) * v_t
S_t = (I - k_hat_t k_hat_t^T) Diag(alpha_t) S_{t-1} + k_hat_t v_hat_t^T
```

The important point for this project is not the exact algebraic variant. The point is:

- these models already have a learned memory-update site;
- they already spend compute on recurrent memory mutation;
- they already distinguish reading from writing in a meaningful way.

So the natural next question becomes:

> Can we improve not just how the write is parameterized, but whether it happens at all?

### 1.3 The project’s structural critique of dense writes

The repo repeatedly makes the same critique of FG2/GDN/KDA-style memory:

1. Every token still pays recurrent update work.
2. The memory is mutated even by clearly unimportant distractors.
3. There is no explicit write budget objective.
4. The system does not cleanly express "this token should not enter persistent memory."

That critique is the project’s real launch point.

### 1.4 The central hypothesis

The first major hypothesis, stated in [docs/fg2_gdn_analysis_and_experiment_plan.md](./docs/fg2_gdn_analysis_and_experiment_plan.md), is:

> Long-context recurrent models should learn when to skip, write memory, retrieve state, promote information, or spend extra compute, rather than applying the same memory update logic to every token.

The very first narrow version of that hypothesis was:

> A sparse write-routed delta memory can match dense always-update retrieval while writing to memory far less often.

That is the core mechanism the entire repo is really about.

---

## 2. What the repo is actually built to do

### 2.1 The research loop

The repository is not just model code. It is a research loop scaffold.

From [README.md](./README.md):

- `PrimeAgent` designs experiments and interprets results.
- `Codex CLI` writes the implementation and tests.
- a GPU worker executes missions in a real CUDA environment.

This matters because the project has a strict rule:

> A result does not count until it has run on a real CUDA path.

That standard is written explicitly in [docs/experiment_protocol.md](./docs/experiment_protocol.md).

### 2.2 Why the GPU mission system matters

The scripts in `scripts/` formalize the workflow:

- [scripts/create_gpu_mission.py](./scripts/create_gpu_mission.py) creates a run plan as markdown.
- [scripts/run_gpu_mission_colab.py](./scripts/run_gpu_mission_colab.py) bundles the repo, uploads it to an active Colab session, executes commands remotely, and writes a result file.
- [scripts/colab_cli_wrapper.py](./scripts/colab_cli_wrapper.py) patches a Colab CLI compatibility issue.

This infrastructure matters for two reasons:

1. it keeps exact commands and outputs for provenance;
2. it forces the project to separate "local sketch" from "GPU-validated evidence."

That is why the `gpu/results/` directory is so large and so important.

### 2.3 Result files are part of the experiment, not just bookkeeping

Each `gpu/results/EXP-...md` file records:

- the mission text;
- the exact command line;
- the session used;
- stdout and stderr;
- return codes;
- sometimes environment metadata and code hashes.

This means the repo is not just storing conclusions. It is storing evidence.

---

## 3. The logic of the experimental progression

Before going experiment by experiment, it helps to understand the overall arc.

The project did not jump directly from FG2 math to a publishable claim. It moved through a sequence of increasingly difficult questions:

1. Can sparse memory writing work at all?
2. Does it still work when the task gets harder?
3. Does it generalize to longer contexts?
4. If it fails, is the problem memory capacity or data layout shift?
5. Can we get stable near-minimal routing with calibration?
6. Can the task be made less synthetic and less leaky?
7. Can the idea live inside a KDA-like residual token-mixing block?
8. Can sparse routes translate into measured sparse execution speedups?

That question ladder is the real skeleton of the repo.

---

## 4. EXP-000: infrastructure smoke

`EXP-000` was not a science result. It was a system check.

Its purpose was to verify:

- the GPU mission machinery works;
- Colab upload/execute/report works;
- CUDA/Torch/Triton environment checks work;
- result markdown gets written correctly.

This matters because everything later depends on treating GPU execution as authoritative.

Without this stage, later "results" would have been operationally shaky.

---

## 5. EXP-001: sparse write-routed delta memory

### 5.1 The first real scientific question

`EXP-001` asked:

> On a synthetic associative recall task with distractors, can a learned sparse memory-write router match a dense always-update delta-memory baseline while writing much less?

This is the cleanest proof-of-mechanism question in the project.

### 5.2 The task setup

The synthetic generator in [experiments/exp_001_sparse_write_router/data.py](./experiments/exp_001_sparse_write_router/data.py) creates sequences with:

- `KEY`
- `VALUE`
- distractor tokens
- one final query token asking for the value associated with a key

Conceptually:

```text
noise noise KEY_17 VALUE_3 noise noise KEY_42 VALUE_8 ... QUERY_KEY_17
```

The target is `VALUE_3`.

### 5.3 The model structure

The reference model is in [experiments/exp_001_sparse_write_router/models.py](./experiments/exp_001_sparse_write_router/models.py).

There are two variants:

- `AlwaysUpdateDeltaMemory`
- `RoutedWriteDeltaMemory`

Both share:

- token embeddings;
- optional type embeddings;
- key/value/query projections;
- a recurrent memory matrix;
- an output head.

The routed version adds a small sigmoid router:

```text
hidden -> Linear -> Tanh -> Linear -> sigmoid -> write gate
```

### 5.4 The crucial correction

One of the most important early corrections appears directly in code comments in [models.py](./experiments/exp_001_sparse_write_router/models.py):

> value tokens now write the current value under the previous key.

That correction matters a lot.

Before that fix, the model could degenerate into token self-association rather than true key-to-value binding. After the fix, the benchmark genuinely tests whether the model stores:

```text
KEY -> VALUE
```

rather than:

```text
TOKEN -> TOKEN
```

Scientifically, this was the first major cleanup of benchmark validity.

### 5.5 What worked

From [docs/results_log.md](./docs/results_log.md):

- `EXP-001-run-005` gave a strong easy positive result.
- `EXP-001-run-007` showed that on the harder 8-fact task, routed memory could match or slightly beat baseline accuracy with around `12.5%` to `15.1%` write rate versus baseline near `98.4%`.

This is the first true success of the whole project:

> Sparse routing was not just possible. It learned meaningful fact-vs-distractor separation.

The reported gate behavior made sense:

- distractor gates near zero;
- fact gates around the needed level;
- query writes disabled.

### 5.6 Why this mattered

This stage established three things:

1. learned sparse write selection is feasible;
2. the router can behave interpretably;
3. dense always-update is not obviously necessary even in a recurrent delta memory.

### 5.7 What did not work yet

Two major limitations remained:

1. the routed prototype was slower in wall-clock time because the Python reference still processed every token densely;
2. the task was still a toy single-query synthetic recall benchmark.

So the result proved **algorithmic sparsity**, not yet **true execution speedup** or **general applicability**.

### 5.8 The hard-threshold finding

Later `EXP-001` runs tested whether soft gates could be binarized at evaluation.

This matters because actual sparse execution requires discrete or near-discrete event selection.

`EXP-001-run-009` and the robustness seeds `011/012/013` showed:

- a `0.1` hard threshold could preserve or even beat baseline accuracy;
- binary routed writes could still be sparse;
- the effect was not a one-seed fluke.

This was a key bridge from "continuous gating" to "actual selectable write events."

### 5.9 The first major failure: naive length extrapolation

`EXP-001-run-014` trained at 64 tokens and evaluated on longer lengths.

Both baseline and routed models collapsed to `0.0` accuracy at 128 and 256.

This failure mattered because it killed a naive story:

> "Sparse writes automatically solve long-context generalization."

They do not.

The project then had to ask why.

---

## 6. EXP-002: hierarchical sparse memory

### 6.1 Why this experiment existed

After `EXP-001` failed at length extrapolation, a plausible hypothesis was:

> Maybe sparse writing is not enough; maybe we need a protected slow memory so important facts survive long distractor spans.

That led to `EXP-002`.

### 6.2 The design

In [experiments/exp_002_hierarchical_sparse_memory/models.py](./experiments/exp_002_hierarchical_sparse_memory/models.py) and its README, the model adds:

- a fast/local memory;
- a protected slow memory;
- separate fast and slow write gates;
- a query readout that mixes the two.

This is the repo’s first serious attempt at a hierarchy.

### 6.3 What worked

At train length, the hierarchical model could:

- write sparsely;
- suppress distractors;
- achieve strong accuracy.

So the mechanism itself did not collapse.

### 6.4 What failed

The main result of `EXP-002` is a clean negative:

- no improvement on held-out longer lengths;
- even soft-gate diagnostics did not rescue extrapolation;
- in some cases the single-level routed model was better than the hierarchical one.

### 6.5 Why this failure was useful

This was one of the most informative negative results in the repo.

It suggested:

> The length failure was probably not just "facts get overwritten by distractors."

If even a protected slow memory does not fix the failure, then the true problem may be:

- layout shift;
- insufficient curriculum;
- poor route calibration;
- query/read normalization issues;
- or a mismatch between training distribution and evaluation distribution.

So `EXP-002` shut down one attractive but too-simple explanation.

---

## 7. EXP-003: length diagnostics, curriculum, calibration, multi-query, sparse update benchmarks

`EXP-003` is where the project really became a research program instead of a single benchmark.

It asked not just "does it work?" but "why did it fail, what exactly is the failure mode, and what fixes it?"

### 7.1 The key discovery: append-only works, random longer layouts fail

`EXP-003-run-002` is arguably one of the most conceptually important runs in the entire repo.

It compared:

- random longer sequences;
- append-only longer sequences where extra distractors are inserted before the final query without changing the original fact layout.

Result:

- append-only longer evaluation stayed strong;
- random longer evaluation collapsed.

This changed the interpretation of the earlier failure.

The failure was **not** simply:

> too many distractors destroy memory.

It was much closer to:

> the model trained on one fact-layout distribution and failed when the layout distribution changed.

That is a deep shift in diagnosis.

### 7.2 Curriculum as the next lever

If the problem is layout shift, then curriculum becomes a natural fix.

That is what `EXP-003-run-003` and then `004/005/006` tested:

- train on mixed lengths and layouts;
- evaluate across those lengths.

### 7.3 The strong curriculum result

`EXP-003-run-006` is the first result that really looks paper-like in the early phase.

With 64/128/256 mixed training:

- routed memory matched or beat dense baseline;
- routed write rates scaled roughly like constant fact count divided by sequence length;
- write reduction grew from about `7.7x` at length 64 to about `31.4x` at length 256.

This mattered because it showed:

> Sparse routed memory plus length/layout curriculum can preserve retrieval while drastically reducing writes across trained lengths.

### 7.4 The seed-stability issue

Robustness runs `007/009` showed the write sparsity effect was stable but accuracy was somewhat seed-sensitive.

That revealed the next bottleneck:

> The problem is no longer basic feasibility. The problem is route calibration and stability.

This is exactly the kind of narrowing-down you want in a research loop.

### 7.5 Calibration solved the stability issue in the synthetic setting

`EXP-003-run-010/017/018` added a small route supervision term targeting the minimal sufficient write event: the `VALUE` token.

This had a dramatic effect:

- perfect or near-perfect retrieval;
- exact minimal normalized write rates;
- stable results across multiple seeds.

This is one of the strongest mechanism results in the whole repo.

The calibrated router effectively learned:

- write the value token;
- skip distractors;
- do not waste writes on the key token.

The reported `gate_on_fact ≈ 0.5` became meaningful after split metrics were added: it meant key gate `0`, value gate `1`.

### 7.6 Why calibration both helps and creates a caveat

Calibration is both a strength and a limitation.

It is a strength because it proves:

> if the model has access to the right event boundary signal, sparse memory routing works extremely well.

It is a limitation because:

> in raw language modeling, you do not get free VALUE-token labels.

So calibration established the mechanism, but also exposed the next open problem:

> how do we replace synthetic route labels with something observable or self-supervised?

### 7.7 Multi-query mattered a lot

`EXP-003-run-019` extended the task from one query to four queries per sequence.

This is important because a single-query benchmark can hide weaknesses.

The multi-query result showed:

- the sparse router can store multiple facts;
- retrieval stays exact across multiple questions;
- write rate still scales with event count rather than sequence length.

That makes the mechanism much less trivial.

### 7.8 What failed in the unsupervised budget-only route

Two negative results in `EXP-003` are especially important:

- `run-021`: naive top-k eval without route supervision
- `run-022`: straight-through top-k from task loss only

Both failed badly.

This matters because it killed another tempting but too-optimistic story:

> If we just add a write budget, the model will automatically discover the right write positions.

It usually will not, at least not in the naive forms tested here.

The gate ranking did not naturally align with true information-bearing events.

That is a major scientific lesson from the repo.

### 7.9 Sparse execution begins to become real

`EXP-003` also introduced sparse update microbenchmarks.

These are tracked in:

- [docs/sparse_execution_and_flop_model.md](./docs/sparse_execution_and_flop_model.md)
- benchmark scripts in `experiments/exp_003_length_diagnostics/`

The key idea was to separate:

1. algorithmic write reduction;
2. measured sparse update execution.

The update benchmarks showed that if you execute only selected events, you can get large speedups relative to dense all-token updates while exactly matching the dense zero-gated result.

This did not yet prove full model speedup, but it proved the recurrent update component really can be sparsified in practice.

### 7.10 Why EXP-003 is foundational

`EXP-003` is where the project learned its own rules:

- length failure was not pure capacity failure;
- curriculum matters;
- calibration matters;
- naive top-k is not enough;
- multi-query works;
- sparse update compute can really scale with selected event count.

Without `EXP-003`, later selective-copy and KDA-bridge experiments would have been much less interpretable.

---

## 8. EXP-004: selective-copy and visible-control cleanup

### 8.1 Why EXP-004 happened

By the end of `EXP-003`, the strongest results still relied on synthetic hidden type structure.

So the obvious critique was:

> Maybe the route supervision is too oracle-like. Maybe the benchmark is too artificial.

`EXP-004` exists to clean that up.

### 8.2 The shift in task design

`EXP-004` moves toward a selective-copy style benchmark where there are visible markers and payloads.

The question became:

> If the event structure is visible in the input, can the router still write only the important payloads and preserve exact retrieval?

That is much closer to an observable event-boundary story than hidden token types.

### 8.3 The key improvements

Across the `EXP-004` runs, the project progressively removed crutches:

1. route targets derived from visible markers instead of hidden role labels;
2. no learned type embeddings;
3. visible-control logic instead of more hidden structure.

This is scientifically important because it makes the route target more defensible:

> the router is being calibrated from visible syntax, not from an invisible god-label.

### 8.4 What worked

The visible-control selective-copy setup produced some of the cleanest mechanism results:

- exact retrieval;
- near-minimal write rates;
- large write reductions that scale with length.

This stage also set up held-out length generalization to ~2k and ~4k in later runs.

### 8.5 What did not work without supervision

The no-route-supervision visible-control runs are very important.

They showed:

- task loss plus write penalty can sometimes produce moderate sparsity;
- but it does not reliably produce the near-minimal event route;
- increasing write penalty creates an accuracy-sparsity tradeoff;
- naive write-penalty annealing did not solve the problem.

This supports one of the repo’s strongest recurring conclusions:

> Event-calibrated routing is the real ingredient. Pure task+write pressure is not enough in the tested settings.

### 8.6 Why this stage matters philosophically

`EXP-004` pushed the project away from "oracle labels on a toy task" toward:

> sparse routing driven by visible event structure in the actual input stream.

That is a big step toward a paper-safe mechanism story.

---

## 9. EXP-005: explicit control-token benchmark and held-out ~4k scaling

### 9.1 Why EXP-005 is paper-facing

`EXP-005` is the repo’s first benchmark that really looks like a deliberately designed paper benchmark rather than an internal diagnostic.

It uses explicit visible control tokens:

```text
STORE slot payload
QUERY slot
```

There are no hidden role embeddings needed to define the event structure.

### 9.2 Why this benchmark is cleaner

This task is cleaner for several reasons:

1. event boundaries are in the actual token stream;
2. the route target is derived from visible syntax;
3. the model gets token IDs only;
4. the evaluation can test held-out longer contexts.

It is still synthetic, but it is much easier to explain honestly.

### 9.3 The main result

From [docs/manuscript_results_draft.md](./docs/manuscript_results_draft.md):

- train only to around `1039` tokens;
- evaluate at `2063` and `4111` tokens;
- exact retrieval remains `1.0`;
- write rate drops to `0.00388` at ~2k and `0.00195` at ~4k.

That means the model is writing roughly only the actual payload events.

This is one of the strongest clean mechanism results in the repo.

### 9.4 Why the variable-query layout check mattered

`EXP-005-run-008`, recorded in [gpu/results/EXP-005-run-008.md](./gpu/results/EXP-005-run-008.md), tested whether the result depended on queries always being at the very end.

The queries were moved earlier so that some distractors came after the query block.

Result:

- baseline exact `1.0`;
- routed exact `1.0`;
- sparse route preserved.

This is important because it rules out one simplistic loophole:

> "Maybe it only works because queries are always in one final easy position."

Not fully ruled out, but clearly weakened.

### 9.5 Sparse full-forward timing became stronger here

`EXP-005-run-006` is a major timing milestone.

The sparse task-specific forward path:

- still embeds all tokens;
- but only runs memory projections/updates for selected event positions;
- exactly matches dense event-gated logits;
- gives large wall-clock speedups at long length.

At `4111` tokens, the manuscript draft reports roughly `164.7x` speedup versus dense all-token recurrent execution.

This is not a generic LM speed claim, but it is a real sparse execution result for the task-specific recurrent path.

### 9.6 The main caveat that survived EXP-005

The strongest critique after `EXP-005` was:

> The benchmark still has parser-like visible structure and disjoint payload vs distractor vocabularies. Maybe the router is exploiting token identity or syntax too directly.

This critique is explicitly acknowledged in:

- [docs/manuscript_results_draft.md](./docs/manuscript_results_draft.md)
- [docs/consolidated_claims.md](./docs/consolidated_claims.md)

That critique is what directly motivates `EXP-006`.

---

## 10. EXP-006: anti-leak contextual-role routing

### 10.1 The problem EXP-006 tries to solve

After `EXP-005`, a serious reviewer could say:

> If payload tokens live in a clean separate range, the router may only need token identity, not context.

`EXP-006` was designed to stress exactly that point.

### 10.2 The anti-leak design

In [experiments/exp_003_length_diagnostics/textlike_memory_probe.py](./experiments/exp_003_length_diagnostics/textlike_memory_probe.py), the setup allows:

- value tokens to also appear as distractors;
- the route to depend on context rather than token identity alone.

This is a major benchmark improvement.

Now the router must distinguish:

- value token in a true memory-worthy context;
- the same kind of token appearing as a distractor.

### 10.3 Why the noncontextual baseline was crucial

[gpu/results/EXP-006-run-006.md](./gpu/results/EXP-006-run-006.md) is extremely valuable.

It tests a noncontextual router baseline with the same value-overlap setup.

The result is catastrophic:

- exact match `0.0`;
- query accuracy `0.0234`;
- write rate around `0.2267`.

This proves something important:

> Current-token identity is not enough in the anti-leak setting. Context really matters.

That is a strong result even though it is a negative baseline.

### 10.4 What the contextual calibrated route showed

The stronger contextual calibrated settings, especially the best pilot summarized in the docs, showed:

- exact retrieval can still be achieved;
- near-ideal sparse routing is possible;
- the overlap-vocabulary critique is at least partially addressed.

### 10.5 Why EXP-006 is not yet the headline

Even though `EXP-006` is conceptually important, it is not the final headline result because:

- it was still limited in length and robustness;
- some seeds were mixed;
- it did not yet have the architecture-facing bridge of `EXP-007`.

But its scientific role is essential:

> It shows the project took the leakage critique seriously and built a harder benchmark to test contextual routing.

---

## 11. EXP-007: the SparseKDA bridge

### 11.1 Why EXP-007 is a big deal

`EXP-007` is the project’s strongest bridge from standalone sparse delta memory into something architecturally closer to FG2/GDN/KDA-style token mixing.

The key framing correction in [docs/fg2_transformer_transfer_note.md](./docs/fg2_transformer_transfer_note.md) is:

> GDN/KDA/FG2 models should be treated as Transformer-like architectures with a different token-mixing or memory-update site, not as an unrelated RNN family.

So the real transfer question became:

> Can sparse event routing be inserted into a KDA-like residual token-mixer block while preserving the surrounding Transformer-style structure?

`EXP-007` is the first serious answer to that question.

### 11.2 The mini architecture

The implementation is in [experiments/exp_007_sparse_kda_transformer/train_eval.py](./experiments/exp_007_sparse_kda_transformer/train_eval.py).

Important components:

- token embeddings;
- LayerNorm;
- a recurrent KDA-like block with key/query/value projections;
- learned `alpha` retention;
- learned `beta` write strength;
- an additional contextual router;
- residual update;
- FFN/MLP;
- query head.

So this is not just "the old toy model with new names." It is a mini Transformer-style residual scaffold around a KDA-like memory update.

### 11.3 The corrected task design

The corrected benchmark uses explicit contextual language-like events:

```text
REMEMBER slot IS value
MENTION slot IS value
REMEMBER slot MAYBE value
WHAT slot
```

This is much better than earlier clean parser tasks because:

- there are decoys;
- some syntax looks similar but should not cause writes;
- values overlap with distractor vocabulary;
- there are true overwrites;
- queries can happen after overwrites.

### 11.4 Why overwrites were essential

The corrected overwrite logic forces mutable memory.

The model must answer with the current slot value after a later overwrite, not just memorize the first fact forever.

That is important because many toy retrieval tasks can be solved by simplistic persistence.

This version demands:

- selective writing;
- time-correct updates;
- decoy suppression;
- proper retrieval after mutation.

### 11.5 The route-combine ablation explained

One of the most revealing runs is [gpu/results/EXP-007-run-016.md](./gpu/results/EXP-007-run-016.md).

It compares:

- `beta_only`
- `router_only`
- `router_beta`

Result:

- `beta_only` is much denser and less reliable;
- `router_only` is sparse and exact;
- `router_beta` matches `router_only`.

The scientific meaning is sharp:

> Hard-thresholding the native dense write-strength gate alone is not enough. A contextual event router is the key sparsifying ingredient.

This is probably one of the most important mechanistic results in the entire repo.

### 11.6 The 2k robustness result

The corrected held-out ~2k result across seeds 100/101/102 is one of the repo’s strongest claims.

The oracle route writes `12/2127 = 0.00564`.

Calibrated sparse `router_only` remains exact while writing about `0.0074` to `0.0078`.

Crucially:

- random matched-count writes fail;
- payload-no-context writes fail.

That means exactness is not explained by "just write a few random positions" or "write every value-looking token."

The route has to be contextual and event-aware.

### 11.7 The 4k result

The held-out ~4k results are spread across:

- [gpu/results/EXP-007-run-024.md](./gpu/results/EXP-007-run-024.md)
- related 025/026/028
- [gpu/results/EXP-007-run-029.md](./gpu/results/EXP-007-run-029.md)

The strongest single large-eval spot check is run 029:

- `128` held-out sequences;
- `1024` query decisions;
- exact `1.0`;
- write rate about `0.00386`;
- oracle ideal `12/4175 = 0.00287`;
- random matched-write and payload-no-context baselines fail.

This is currently the strongest architecture-facing result in the repo.

### 11.8 Why this bridge matters

`EXP-007` upgrades the project’s claim from:

> sparse writes work in standalone toy delta memory

to:

> sparse calibrated writes also work inside a mini learned-alpha KDA-like residual token-mixer block on a corrected contextual decoy-and-overwrite task.

That is a huge qualitative step.

It still is not official FG2-GDN integration, but it is much closer to the right architectural object.

### 11.9 The remaining limitation in EXP-007

The big unresolved issue remains:

> route learning without calibrated supervision.

The repo is very honest about this. Even the weak-supervision/distillation probe is treated as an explicit limitation rather than hidden.

That honesty helps rather than hurts, because it shows exactly where the science is strong and where it is still open.

---

## 12. Sparse execution: what was actually proven

One of the most important distinctions in the repo is between:

- sparse write rate;
- sparse execution.

These are related but not identical.

### 12.1 What write-rate reduction means

If dense recurrence writes on almost every token, update cost scales like:

```text
O(L d_k d_v)
```

If sparse recurrence writes only on `W` selected events, ideal update cost scales like:

```text
O(W d_k d_v)
```

When `W << L`, that can be a large algorithmic reduction.

### 12.2 Why early prototypes were still slow

The early models still:

- looped over every token in Python;
- computed routers everywhere;
- often still paid dense projection overhead.

So even when write rate was tiny, wall-clock time was not automatically better.

This is why the repo repeatedly says:

> low write rate is not the same thing as real speedup.

### 12.3 What the microbenchmarks proved

The EXP-003 update benchmarks proved:

- sparse selected-event updates can exactly match dense zero-gated semantics;
- runtime can scale much more with event count than with sequence length;
- per-example variable event positions are still workable;
- speedup degrades as event count grows, which is exactly what you would expect.

That is a legitimate compute result, but it is local to the recurrent update component.

### 12.4 What the task-specific sparse forward benchmarks proved

The `EXP-004`, `EXP-005`, and `EXP-007` sparse-forward benchmarks went further:

- keep embeddings for all tokens;
- skip memory projections/updates on irrelevant positions;
- sometimes skip FFN/head everywhere except query positions;
- exactly match dense event-gated logits;
- show very large speedups on the controlled task.

The strongest `EXP-007` 4k timing result is in [gpu/results/EXP-007-run-027.md](./gpu/results/EXP-007-run-027.md):

- dense all recurrent path at seq_len `4151`: about `2570.54 ms`
- sparse event/query path: about `9.75 ms`
- speedup: about `263.55x`
- max logit error vs dense event-gated: about `9.54e-7`

That is very strong within its scope.

### 12.5 The exact scope boundary

The repo is right to insist on the following boundary:

These sparse-forward results do **not** yet prove:

- generic language-model inference speedup;
- exact skipping under learned alpha decay in the general case;
- end-to-end full Transformer acceleration;
- production routing overhead accounting.

They **do** prove:

> once event positions are available, the recurrent memory-update/query component can be executed with latency scaling much closer to event count than to context length.

That is an important result on its own.

---

## 13. The deepest lessons from the failures

A lot of the value in this project comes from what failed and what those failures taught.

### 13.1 Failure: naive sparse writes did not automatically generalize in length

Why it mattered:

- it showed that "less overwriting" is not enough;
- it forced the project to diagnose distribution shift.

### 13.2 Failure: naive hierarchical fast/slow memory did not fix the issue

Why it mattered:

- it ruled out a too-simple story;
- it suggested the failure was not just about protecting facts from distractors.

### 13.3 Failure: top-k from task loss alone did not learn meaningful routes

Why it mattered:

- it showed route learning is genuinely hard;
- it justified calibration, distillation, or better self-supervised objectives.

### 13.4 Failure: no-supervision visible-control routing did not reach near-minimal writes

Why it mattered:

- it showed observable event structure alone is not enough unless the model is helped to align the route properly.

### 13.5 Failure: payload-only or noncontextual routing fails on anti-leak tasks

Why it mattered:

- it proved the benchmark is not solved by trivial token-ID membership;
- it showed context is necessary in the harder setup.

### 13.6 Failure: beta-only thresholding is too dense in the KDA bridge

Why it mattered:

- it showed that native write magnitude is not the same thing as a sparse event route;
- it motivated the separate contextual router as a real architectural ingredient.

These failures are not side notes. They are what make the surviving positive claims much more credible.

---

## 14. The strongest current claims

This section is the "what can we safely say today?" answer.

### 14.1 Strong safe claim

The strongest current claim is:

> In synthetic event-structured retrieval tasks, under calibrated visible or contextual route supervision, sparse recurrent delta/KDA-like memory updates can preserve exact retrieval while making recurrent memory-update work scale with true stored events rather than total sequence length.

### 14.2 Strong supporting evidence

The strongest evidence behind that claim includes:

- `EXP-003` calibrated curriculum results showing exact multi-length retrieval with write rates scaling like `W/L`;
- `EXP-004/005` visible-control and control-token selective-copy benchmarks at held-out ~2k and ~4k;
- `EXP-006` contextual anti-leak pilots showing routing can depend on context, not just token identity;
- `EXP-007` corrected decoy/overwrite KDA-like bridge at ~2k across three seeds and ~4k with larger held-out evaluation;
- sparse-forward timing runs with exact logit agreement versus dense event-gated references.

### 14.3 Architecture-facing safe claim

A slightly stronger but still careful claim is:

> The sparse write idea is relevant to FG2/GDN/KDA-style token mixers because the memory-update site can be sparsified inside a mini learned-alpha KDA-like residual block, not only in a standalone toy delta-memory module.

That is what `EXP-007` buys you.

---

## 15. What is still not proven

This section is just as important as the positive one.

### 15.1 Not proven: generic LM route learning

The repo does **not** prove that a model trained only with raw next-token prediction loss will discover the right sparse route.

That remains open.

### 15.2 Not proven: official FG2-GDN integration

The repo does **not** contain a faithful official FG2-GDN implementation showing direct drop-in sparse-write gains.

It contains a strong bridge, not the final integration.

### 15.3 Not proven: generic long-context natural language benefit

The benchmarks are still synthetic or controlled control-language tasks.

Even the better ones are not ordinary natural-language corpora.

### 15.4 Not proven: full production LLM speedup

The sparse execution benchmarks are real, but task-specific.

They do not yet show production-grade end-to-end acceleration of a full model with learned routing and full overhead accounting.

### 15.5 Not proven: unsupervised or self-supervised sparse routing is solved

This is probably the biggest remaining scientific gap.

The repo has shown that naive budget-only learning is not enough.

It has not yet shown the final replacement for calibration.

---

## 16. Why the project still matters despite those limits

It would be easy to misread the caveats as weakness. That would be a mistake.

The project matters because it has already done several hard things correctly:

1. It identified a real structural inefficiency in dense recurrent memory updates.
2. It built progressively better benchmarks instead of hiding behind the easiest one.
3. It separated mechanism proof from final broad claim.
4. It included adversarial baselines and negative results.
5. It produced real sparse execution evidence, not only write-rate numbers.
6. It built a plausible architectural bridge toward KDA-like token mixers.

In research terms, that is a strong foundation.

The project may not have solved the whole problem, but it has made the problem precise.

That is a serious contribution.

---

## 17. The clean chronological narrative

If you need to explain the story quickly in order, use this:

1. We started from FG2/GDN/KDA-style delta-memory models and noticed they still update memory on every token.
2. We hypothesized that the real efficiency lever might be sparse memory writes: only important events should mutate recurrent memory.
3. `EXP-001` proved sparse write routing can match dense retrieval on a basic associative recall task with far fewer writes.
4. Length extrapolation then failed, which showed sparse writes alone do not automatically solve longer contexts.
5. `EXP-002` tested a naive slow-memory hierarchy, but that did not fix the failure.
6. `EXP-003` diagnosed the failure and showed it was mostly layout/distribution shift, not just memory overwrite; curriculum and route calibration fixed this in the synthetic setting and extended to multi-query retrieval.
7. The project then moved to less fragile tasks in `EXP-004`, using visible-control selective-copy and reducing dependence on hidden type labels.
8. `EXP-005` made the benchmark more paper-facing with explicit `STORE` and `QUERY` control tokens, showing exact held-out ~2k and ~4k retrieval with near-event-count writes.
9. Review-style criticism then pushed us to harder anti-leak tests in `EXP-006`, where value tokens also appeared as distractors; this showed contextual routing really matters.
10. `EXP-007` bridged the idea into a mini KDA-like residual token-mixer block with decoys, overwrites, and overlapping vocabularies, giving the strongest current architecture-facing result.
11. In parallel, sparse update and sparse forward benchmarks showed that once event positions are available, recurrent memory compute can truly scale with event count rather than full context length.
12. The final honest conclusion is that event-calibrated sparse recurrent writes work strongly in controlled settings and look promising for KDA-like architectures, but route learning without calibration and full LM integration remain open.

---

## 18. "Why did this work?" summary

When the method worked, it worked for a few recurring reasons:

### 18.1 The task really had sparse write-worthy events

The successful benchmarks all had a real distinction between:

- information-bearing events that should enter memory;
- long distractor spans that should not.

That is exactly the regime where sparse writes help.

### 18.2 The route target matched the true minimal sufficient write event

In the best setups, the model needed to write only the payload or value token, not everything around it.

That clean route target is why write rates could become near-minimal.

### 18.3 Calibration aligned the router with the benchmark’s true event semantics

The router succeeded when its target matched the task’s real structure.

Without that alignment, the gate often learned an arbitrary or too-dense ranking.

### 18.4 Curriculum fixed layout-distribution shift

Training on multiple lengths/layouts taught the model not to overfit one specific arrangement of facts and distractors.

### 18.5 Contextual routing solved the anti-leak problem

When value tokens also appeared as distractors, the route needed context.

That is why contextual routers succeeded where noncontextual ones failed.

### 18.6 Separate contextual routing was more useful than thresholding beta alone

In the KDA bridge, the router gave a clean event-selection signal that native dense write-strength gating did not provide.

---

## 19. "Why did this not work?" summary

When things failed, they usually failed for understandable reasons:

### 19.1 Sparse writes alone did not fix unseen layout shift

The model was not just fighting memory overwrite. It was also overfitting training layout statistics.

### 19.2 Naive hierarchy added structure without solving the real bottleneck

A fast/slow split is not automatically useful if the main issue is route semantics or distribution shift.

### 19.3 Task loss alone did not teach a good event ranking

The model often had no reason to discover the precise minimal write event unless guided toward it.

### 19.4 Visible markers alone did not guarantee near-minimal routing

The model still needed help aligning the route with the event semantics.

### 19.5 Token identity was insufficient in the harder anti-leak tasks

Once the same token family could be either useful or distracting, context became mandatory.

### 19.6 Sparse write statistics do not automatically produce sparse wall-clock execution

Engineering matters. If you still run dense logic everywhere, you do not collect the real execution win.

---

## 20. Best files to cite when explaining the project

If someone asks for the most important files, these are the ones to point to first.

### 20.1 Core conceptual docs

- [docs/fg2_gdn_analysis_and_experiment_plan.md](./docs/fg2_gdn_analysis_and_experiment_plan.md)
- [docs/results_log.md](./docs/results_log.md)
- [docs/manuscript_results_draft.md](./docs/manuscript_results_draft.md)
- [docs/consolidated_claims.md](./docs/consolidated_claims.md)
- [docs/fg2_transformer_transfer_note.md](./docs/fg2_transformer_transfer_note.md)
- [docs/sparse_execution_and_flop_model.md](./docs/sparse_execution_and_flop_model.md)
- [docs/breakthrough_benchmark_suite.md](./docs/breakthrough_benchmark_suite.md)

### 20.2 Core experiment code

- [experiments/exp_001_sparse_write_router/models.py](./experiments/exp_001_sparse_write_router/models.py)
- [experiments/exp_001_sparse_write_router/data.py](./experiments/exp_001_sparse_write_router/data.py)
- [experiments/exp_007_sparse_kda_transformer/train_eval.py](./experiments/exp_007_sparse_kda_transformer/train_eval.py)
- [experiments/exp_007_sparse_kda_transformer/sparse_forward_benchmark.py](./experiments/exp_007_sparse_kda_transformer/sparse_forward_benchmark.py)

### 20.3 Representative GPU evidence files

- [gpu/results/EXP-005-run-008.md](./gpu/results/EXP-005-run-008.md)
- [gpu/results/EXP-006-run-006.md](./gpu/results/EXP-006-run-006.md)
- [gpu/results/EXP-007-run-016.md](./gpu/results/EXP-007-run-016.md)
- [gpu/results/EXP-007-run-020.md](./gpu/results/EXP-007-run-020.md)
- [gpu/results/EXP-007-run-024.md](./gpu/results/EXP-007-run-024.md)
- [gpu/results/EXP-007-run-027.md](./gpu/results/EXP-007-run-027.md)
- [gpu/results/EXP-007-run-029.md](./gpu/results/EXP-007-run-029.md)

---

## 21. If someone asks "So what is the real contribution?"

A good answer is:

> The real contribution is not "we made FG2 better" in the final broad sense, and not "we sped up all LLMs." The real contribution so far is that we showed, with progressively stronger benchmarks and real GPU evidence, that recurrent delta/KDA-like memory updates do not need to happen on every token. In controlled event-structured tasks, if you calibrate a sparse event route correctly, the memory-update workload can scale with the number of true events rather than full context length, while preserving exact retrieval. We also showed that this survives decoys, overwrites, overlapping value/distractor vocabularies, and a mini KDA-like residual bridge. The remaining open problem is how to learn those routes without calibrated supervision and how to carry the same idea into a faithful FG2/KDA language-model setting.

That is the cleanest one-paragraph truth.

---

## 22. Final assessment

From zero to one, this repo achieved something real:

- it moved from an architectural intuition to a falsifiable sparse-write hypothesis;
- it built a chain of experiments that repeatedly refined the benchmark instead of hiding behind the weakest one;
- it found both positive mechanism results and real boundary conditions;
- it produced a plausible KDA-like bridge and measured sparse execution wins in the controlled setting.

The project is not "done," but it is no longer vague.

It now has:

- a clear mechanism;
- a clear strongest claim;
- a clear list of unsupported claims;
- a clear next bottleneck.

That is exactly what a good research experiment program is supposed to produce.
