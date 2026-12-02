# Breakthrough-Level Benchmark Suite for Event-Calibrated Sparse Delta Memory

## Purpose

The current evidence is strong for controlled sparse delta-memory retrieval, but not yet sufficient for a broad FG2-GDN/KDA/Transformer architectural claim. This suite defines the benchmark ladder needed to turn the mechanism into a publishable, adversarially robust contribution.

The target claim is:

> Event-calibrated sparse memory updates can make long-context recurrent/token-mixing layers scale with information-bearing events rather than raw context length, preserving retrieval while reducing write/update compute.

The benchmark suite is designed to show not just that the method works in easy settings, but **where it breaks**, what assumptions are necessary, and how much speed/accuracy improvement survives harder tests.

## Benchmark ladder

### Level 0 — Mechanism proof: disjoint explicit events

Status: mostly complete via EXP-004/005.

Question: If event locations are visible and unambiguous, can sparse delta memory skip distractors and preserve retrieval?

Evidence:

| Evidence | Task | Result |
|---|---|---|
| EXP-005-run-003/004 | explicit `STORE slot payload` / `QUERY slot`, held-out 4111 | exact 1.0 across seeds 67/68/69, write_rate 0.00195 |
| EXP-005-run-006 | task-specific sparse full-forward | 164.7x speedup at seq_len 4111, exact logits vs dense event-gated |

Safe conclusion: in explicit event streams, calibrated sparse writes can scale with event count.

Remaining caveat: disjoint payload/distractor ranges and parser masks make the task too clean.

### Level 1 — Contextual-role anti-leak

Status: promising pilot via EXP-006, needs scaling.

Question: Does routing depend on context, or merely token identity?

Design:

- syntax: `REMEMBER slot IS value`, `WHAT slot`;
- value tokens also appear as distractors;
- router sees contextual features, e.g. previous+current embeddings or a causal local encoder;
- route target: write only value tokens in `REMEMBER slot IS value` context;
- value-token distractors must be skipped.

Current evidence:

| Evidence | Length | Result |
|---|---:|---|
| EXP-006-run-001 | held-out 1047 | exact 1.0 but write_rate 0.0206, above ideal |
| EXP-006-run-002 | held-out 1047 | mixed/negative seed, exact 0.8125 |
| EXP-006-run-003 | held-out 1047 | exact 1.0, ideal write_rate 0.00764, no distractor writes |

Next benchmark requirement:

- 3-5 seeds;
- eval >=1k sequences;
- lengths 1k/2k/4k;
- value-distractor fraction 0.25/0.5;
- confidence intervals and failure counts.

Success threshold:

- exact match >=0.99;
- write rate within 1.25x of ideal `W/L`;
- gate_on_value >=0.99;
- gate_on_value_distractor <=0.01.

### Level 2 — Decoys, overwrites, and interleaving

Status: not yet complete.

Question: Does the method handle realistic event ambiguity and temporal updates?

Required variants:

1. **Decoy controls:** sequences like `MENTION slot IS value` or `REMEMBER slot MAYBE value` should not write.
2. **Overwrites:** later `REMEMBER same_slot IS new_value` should replace or update prior memory.
3. **Interleaved queries:** queries occur before and after later stores, requiring time-correct memory reads.
4. **Per-example query positions:** no batch-aligned query workaround.

Baselines:

- dense always-update;
- oracle event route;
- calibrated contextual router;
- task+write-only router;
- random-W writer;
- payload-vocab classifier route.

Success threshold:

- calibrated router approaches oracle route accuracy/write rate;
- payload-vocab classifier fails when value tokens appear as distractors;
- task+write-only result documents whether raw routing is solved or remains open.

### Level 3 — Event-count scaling

Status: update-only W-scaling exists; retrieval W-scaling still needed.

Question: Does accuracy and compute scale with number of events `W`, not length `L`?

Grid:

```text
L ∈ {1024, 2048, 4096, 8192}
W ∈ {8, 16, 32, 64}
queries ∈ {4, 8, 16}
```

Report:

- exact match;
- write rate;
- query accuracy per write;
- update FLOPs;
- sparse forward latency;
- failure count.

Expected result if mechanism holds:

```text
write_rate ≈ W / L
sparse update latency grows with W, weakly with L
accuracy degrades mainly with W/capacity, not L
```

### Level 4 — Sparse execution benchmark

Status: EXP-005-run-006 task-specific path exists.

Question: Do sparse route decisions translate into actual compute savings under fair accounting?

Needed improvements:

- include router-selection overhead;
- use learned/calibrated router predictions, not only oracle masks;
- benchmark dense all-token, dense event-gated, sparse oracle, sparse learned-route;
- include batch-size sweep;
- separate Python prototype timing from kernel/FLOP estimates.

Report:

| Metric | Meaning |
|---|---|
| speedup vs dense event-gated | sparse implementation efficiency |
| speedup vs dense all-token | upper-level task compute saving |
| max logit error | correctness vs dense event-gated semantics |
| router overhead | cost of selecting events |
| selected-event count | compute driver |

### Level 5 — FG2-GDN/KDA-style integration

Status: not yet complete; required for strong architectural claim.

Question: Does sparse event routing compose with a Transformer-like FG2/KDA/GDN token mixer?

Minimal bridge:

- implement a small Transformer-block scaffold:
  - residual stream;
  - norm;
  - MLP;
  - token-mixing layer using delta/KDA-like memory update;
  - sparse write gate in memory update;
- compare dense memory update vs sparse calibrated update;
- train on textlike retrieval / RULER selective-copy;
- report end-to-end latency including router/projections/MLP.

Success threshold:

- same exact retrieval as dense token mixer;
- sparse write/update count scales with events;
- nontrivial end-to-end speedup or clear FLOP reduction after accounting for router and projections.

This level is necessary before claiming a real FG2-GDN/KDA architectural improvement.

## Headline result targets

A breakthrough-level result package would look like:

| Claim | Minimum evidence needed |
|---|---|
| Sparse memory updates scale with events | Level 1 + Level 3 multi-seed exact retrieval and write_rate≈W/L |
| Routing is contextual, not token-ID leakage | Level 1 overlap vocab + payload-vocab classifier fails |
| Robust to realistic event layouts | Level 2 decoys/overwrites/interleaving |
| Compute savings are real | Level 4 sparse learned-route timing with overhead |
| Relevant to FG2-GDN/KDA | Level 5 minimal faithful token-mixer integration |

## Current readiness assessment

| Area | Status | Readiness |
|---|---|---:|
| Mechanism proof | EXP-004/005 strong | 85% |
| Anti-leak contextual routing | EXP-006 promising but not robust | 45% |
| Sparse execution | task-specific prototype strong | 60% |
| Standard benchmark / RULER-style | partial | 35% |
| FG2-GDN/KDA integration | not yet | 15% |
| Main-conference architectural claim | needs Levels 1-5 | 35-45% |
| Workshop/arXiv mechanism paper | enough to draft now | 75-80% |

## Immediate next experiments

Use fast pilot-first mode.

1. **EXP-006 robust anti-leak validation**
   - run seeds 74/75/76 or 75/76/77;
   - train max ~535, eval 1047;
   - stronger calibration config from EXP-006-run-003;
   - eval >=256 sequences if runtime permits.

2. **EXP-006 scale pilot**
   - train max ~535/1047, eval 2063;
   - one seed first;
   - only scale if write rate remains near ideal.

3. **Payload-vocab classifier baseline**
   - route any value-range token regardless of context;
   - should fail sparsity in anti-leak setting;
   - proves contextual route is doing more than token-ID membership.

4. **Minimal FG2/KDA-style layer scaffold**
   - not necessarily official full model;
   - enough to show sparse gate composes with Transformer-style residual/token-mixer block.
