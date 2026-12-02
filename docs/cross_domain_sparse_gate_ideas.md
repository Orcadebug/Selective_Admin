# Cross-Domain Sparse Gate Ideas for GDN/KDA Memory

A cross-disciplinary scout proposed mechanisms to make sparse KDA/GDN gates more robust than simple instantaneous event labels.

## 1. Synaptic tagging / delayed consolidation

Idea: compute cheap provisional tags for candidate writes, then commit only if a delayed signal confirms utility.

```text
tag_t = sigmoid(W_tag[h_{t-1}, h_t])
commit_t = tag_t * max_{h<=H} confirmation_{t+h}
```

Use for decoy syntax where a local event is later cancelled or confirmed, e.g. `REMEMBER slot IS value UNLESS ...`.

## 2. Event-triggered control / innovation budget

Idea: write only when the dense update would significantly change future reads.

```text
innovation_t = ||v_t - read(k_t, M)|| * ||k_t||
write iff innovation_t > adaptive_threshold
```

This can become an unsupervised auxiliary gate or teacher signal. It is attractive because it is closer to model-internal utility than token labels.

## 3. Compressive-sensing leverage detector

Idea: keep a tiny sketch of background token features; trigger writes for high-leverage, poorly reconstructable observations.

```text
residual_t = ||phi_t - Projection_sketch(phi_t)||
g_t = residual_t * role_score_t > threshold
```

Could help suppress common value-token distractors while retaining rare compositional facts.

## 4. Cache admission / TinyLFU-style memory utility

Idea: treat KDA memory updates as cache admissions. Promote facts based on predicted future query utility, recency/frequency, overwrite age, and memory pressure.

Benchmark with Zipfian hot/cold slots, cache pollution, and overwrites.

## 5. Coincidence + refractory detector

Idea: require several detectors to agree before writing, then impose slot-specific refractory periods to reduce burst false positives.

```text
g_t fires if role_detector AND slot_binding AND value_detector AND surprise agree
```

This directly targets decoys and bursty value-token distractors.

## Immediate implementation candidates

1. Add innovation magnitude as an auxiliary score in EXP-006/007 and test whether it improves anti-leak robustness or teacher-student pseudo-labels.
2. Add decoy/coincidence benchmarks: `MENTION slot IS value`, `REMEMBER slot MAYBE value`, bursty value distractors, and same-slot overwrites.
