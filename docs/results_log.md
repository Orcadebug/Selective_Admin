# Results Log

## EXP-001 Sparse Write-Routed Delta Memory

### Objective

Test the proof-of-mechanism hypothesis that a learned sparse memory-write router can match an always-update FG2/GDN-style delta-memory baseline on synthetic associative recall while using substantially fewer memory writes.

### Implementation

Files:

- `experiments/exp_001_sparse_write_router/data.py`
- `experiments/exp_001_sparse_write_router/models.py`
- `experiments/exp_001_sparse_write_router/train_eval.py`
- `experiments/exp_001_sparse_write_router/smoke.py`
- `tests/test_exp_001_sparse_write_router.py`

Model family:

- **Baseline**: always-update delta memory; every non-query token writes.
- **Routed**: same simplified delta-memory core, but writes are scaled by a learned sigmoid gate with a write-budget penalty.

Important correction made during EXP-001: value tokens now write the current value under the previous key, so the model tests actual KEY→VALUE associative binding rather than token self-association.

### GPU environment

Validated through Colab CLI on `research_worker` T4 GPU sessions. Example smoke result from earlier Colab CLI validation:

- GPU: Tesla T4
- CUDA available: true
- Torch: 2.11.0+cu128
- CUDA: 12.8
- Triton: 3.6.0

### Key runs

#### EXP-001-run-005 — corrected easy setting

Task: 4 facts, 23 distractors, 16 key tokens, 16 value tokens, seq_len 32, 500 training steps.

| Model | Accuracy | Write rate | Gate on distractor | Gate on fact | Latency ms/step | Peak MB |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | 0.9688 | 1.0000 | 1.0000 | 52.47 | 29.02 |
| Routed | 1.0000 | 0.1257 | 0.00031 | 0.5018 | 68.91 | 37.34 |

Interpretation: strong positive proof-of-mechanism on easy associative recall. The router learned to suppress distractors almost completely and matched baseline accuracy with ~13% write rate.

#### EXP-001-run-006 — corrected harder setting, lambda_write=0.05

Task: 8 facts, 47 distractors, 64 key/value tokens, seq_len 64, 800 steps.

| Model | Accuracy | Write rate | Gate on distractor | Gate on fact | Latency ms/step | Peak MB |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.9937 | 0.9844 | 1.0000 | 1.0000 | 79.97 | 40.06 |
| Routed | 0.9512 | 0.2441 | 0.00002 | 0.9764 | 106.14 | 56.41 |

Interpretation: high sparsity and strong fact/distractor separation, but 0.05 write penalty was too strict for baseline-level accuracy on the harder task.

#### EXP-001-run-007 — harder setting write-budget sweep

Task: same harder setting, 800 steps.

| Setting | Model | Accuracy | Write rate | Gate on distractor | Gate on fact | Latency ms/step | Peak MB |
|---|---|---:|---:|---:|---:|---:|---:|
| lambda=0.02 seed=5 | Baseline | 0.9971 | 0.9844 | 1.0000 | 1.0000 | 79.78 | 40.06 |
| lambda=0.02 seed=5 | Routed | 0.9980 | 0.1512 | 0.00003 | 0.6046 | 106.74 | 56.41 |
| lambda=0.01 seed=6 | Baseline | 0.9937 | 0.9844 | 1.0000 | 1.0000 | 80.15 | 40.06 |
| lambda=0.01 seed=6 | Routed | 0.9976 | 0.1252 | 0.00001 | 0.5008 | 105.91 | 56.41 |

### First milestone assessment

Milestone criterion: GPU-validated evidence that a routed/sparse memory-compute idea can match or beat the FG2-style always-update baseline on synthetic long-context retrieval while using substantially fewer memory writes.

Status: **achieved for the simplified EXP-001 synthetic associative-recall setting**.

Evidence:

- On the harder 8-fact task, routed memory matched/slightly exceeded baseline accuracy:
  - `0.9980` routed vs `0.9971` baseline at lambda=0.02.
  - `0.9976` routed vs `0.9937` baseline at lambda=0.01.
- Routed write rate was ~12.5–15.1% versus baseline ~98.4%.
- The router learned meaningful behavior:
  - distractor gates ≈ `1e-5` to `3e-5`.
  - fact gates ≈ `0.50` to `0.60`.
  - query writes disabled as intended for this task.

Caveats:

- The prototype's wall-clock latency is slower than baseline because the Python loop still computes the routed path for every token and includes router overhead. The current result proves **write sparsity and learned selection**, not yet end-to-end speedup.
- The task is synthetic and simplified. It does not yet prove gains on RULER/LongBench or language modeling.
- Baseline is a simplified FG2/GDN-style always-update memory, not an official FG2-GDN implementation.

### Next recommended experiments

1. **Masked-compute version**: make the routed model actually skip expensive update computation for low-gate tokens, or at least estimate theoretical FLOP savings separately from prototype latency.
2. **Longer-context extrapolation**: evaluate 16/32 facts and 128/256 sequence lengths after training on shorter contexts.
3. **Multi-query retrieval**: query multiple keys per sequence and measure whether sparse writes still preserve all facts.
4. **Hierarchical fast/slow memory**: promote high-gate facts to slow memory and compare retention under longer distractor spans.
5. **Route budget curves**: sweep lambda and plot accuracy vs write rate.

#### EXP-001-run-009 — hard-routed inference threshold

Purpose: test whether the learned continuous router can be binarized during evaluation, which is a prerequisite for actual inference-time update skipping.

Task: harder 8-fact setting, 64-token sequences, 800 steps, lambda_write=0.02.

| Eval threshold | Model | Accuracy | Write rate | Gate on distractor | Gate on fact | Latency ms/step | Peak MB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.1 | Baseline | 0.9946 | 0.9844 | 1.0000 | 1.0000 | 79.55 | 40.06 |
| 0.1 | Routed | 0.9990 | 0.1250 | 0.0000 | 0.5000 | 106.96 | 56.41 |
| 0.5 | Baseline | 0.9976 | 0.9844 | 1.0000 | 1.0000 | 79.37 | 40.06 |
| 0.5 | Routed | 0.9766 | 0.2459 | 0.0000 | 0.9837 | 109.70 | 56.41 |

Interpretation:

- Threshold 0.1 is a strong result: binary routed writes achieve `0.9990` accuracy with exactly `0.1250` write rate, beating the always-update baseline in this seed while writing only value/fact-carrying positions.
- Threshold 0.5 is too strict/unstable in this seed despite writing most fact tokens, suggesting the magnitude of learned soft gates is not yet well-calibrated for arbitrary hard thresholds.
- This strengthens the compute-savings story: the router can support discrete update skipping at inference, though the current Python prototype does not exploit it for wall-clock speed.

### Updated next recommended experiments after hard-threshold result

1. Implement a grouped/compacted update path that actually skips delta-update math for tokens below threshold, then benchmark latency vs baseline.
2. Add route-calibration losses or straight-through hard-concrete gates so thresholds are robust rather than manually selected.
3. Run extrapolation tests: train on 64 tokens / 8 facts, evaluate on 128-256 tokens / 16-32 facts.
4. Extend the generator to multi-query retrieval and selective-copy variants.

#### EXP-001-run-011/012/013 — hard-threshold robustness seeds 9-11

Purpose: check whether the binary hard-threshold result at `eval_hard_threshold=0.1` is robust across seeds on the harder 8-fact task.

Task: 8 facts, 47 distractors, 64 key/value tokens, seq_len 64, 800 steps, lambda_write=0.02, hard threshold=0.1.

| Seed | Model | Accuracy | Write rate | Gate on distractor | Gate on fact | Latency ms/step | Peak MB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 9 | Baseline | 0.9951 | 0.9844 | 1.0000 | 1.0000 | 86.23 | 40.06 |
| 9 | Routed | 0.9976 | 0.2479 | 0.0000 | 0.9916 | 111.46 | 56.41 |
| 10 | Baseline | 0.9917 | 0.9844 | 1.0000 | 1.0000 | 82.04 | 40.06 |
| 10 | Routed | 0.9966 | 0.2479 | 0.0000 | 0.9917 | 109.11 | 56.41 |
| 11 | Baseline | 0.9946 | 0.9844 | 1.0000 | 1.0000 | 81.63 | 40.06 |
| 11 | Routed | 1.0000 | 0.1250 | 0.0000 | 0.5000 | 109.99 | 56.41 |

Aggregate over these three seeds:

| Model | Mean accuracy | Mean write rate |
|---|---:|---:|
| Baseline | 0.9938 | 0.9844 |
| Routed hard-threshold | 0.9980 | 0.2069 |

Interpretation:

- The hard-threshold router beat the always-update baseline on all three robustness seeds.
- Mean accuracy improved by roughly `+0.0042` while mean write rate dropped from `0.9844` to `0.2069`, about a `4.76x` reduction in writes.
- Two seeds wrote nearly all value/fact positions (`~0.248` total write rate, corresponding to roughly 16/64 positions), while one seed reached the more efficient 8/64 pattern (`0.125` write rate). This suggests the router reliably suppresses distractors but still needs calibration/regularization to choose the minimal sufficient subset of fact tokens.

Scientific takeaway:

The sparse write-routing hypothesis has now passed a stronger robustness check on synthetic associative recall: binary sparse routing is not just a single-seed accident. The next bottleneck is engineering and architecture, not basic learnability: convert discrete route decisions into actual sparse execution and improve calibration so the model consistently writes the minimal useful event type.

#### EXP-001-run-014 — length extrapolation probe

Purpose: train on 64-token sequences (8 facts, 47 distractors) and evaluate on longer sequences by increasing distractor count while holding vocabulary fixed. This tests whether sparse write routing improves robustness to long distractor spans.

Command used `experiments.exp_001_sparse_write_router.extrapolate` with hard threshold 0.1, lambda_write=0.02, seed=12.

| Eval seq len | Model | Accuracy | Write rate | Gate on distractor | Gate on fact |
|---:|---|---:|---:|---:|---:|
| 64 | Baseline | 0.9888 | 0.9844 | 1.0000 | 1.0000 |
| 64 | Routed | 0.8057 | 0.2247 | 0.0000 | 0.8988 |
| 128 | Baseline | 0.0000 | 0.9922 | 1.0000 | 1.0000 |
| 128 | Routed | 0.0000 | 0.1121 | 0.0000 | 0.8972 |
| 256 | Baseline | 0.0000 | 0.9961 | 1.0000 | 1.0000 |
| 256 | Routed | 0.0000 | 0.0620 | 0.0000 | 0.9925 |

Interpretation:

- This run is a useful negative/fragility result for length extrapolation. Both simplified baseline and routed model fail when distractor span increases from 47 to 111/239 without training on those lengths.
- The routed model still suppresses distractors and writes sparsely, but sparse writing alone did not solve longer-span generalization in this setup.
- The seed-12 hard-threshold train-length routed accuracy was also low (`0.8057`), suggesting that hard-threshold calibration and/or seed sensitivity remains a real issue for extrapolation studies.

Implications for next phase:

1. Length extrapolation likely needs hierarchical/slow memory, route calibration, or training on a length curriculum rather than just sparse writes.
2. Future extrapolation runs should separate soft-gate evaluation from hard-threshold evaluation and include multiple seeds.
3. The next architectural step should probably be **hierarchical sparse memory routing**: write high-confidence facts into a protected slow state while using fast state for local/noisy associations.

## EXP-002 Hierarchical Sparse Memory Routing

### Objective

EXP-002 tested whether adding a protected slow/long-term memory to the EXP-001 sparse router could preserve sparse writes while improving the main EXP-001 weakness: longer distractor-span extrapolation.

### Implementation

Files:

- `experiments/exp_002_hierarchical_sparse_memory/models.py`
- `experiments/exp_002_hierarchical_sparse_memory/train_eval.py`
- `experiments/exp_002_hierarchical_sparse_memory/README.md`

Model:

- **Baseline**: EXP-001 always-update simplified delta memory.
- **Routed**: EXP-001 single-level sparse write router.
- **Hierarchical**: two-level memory with a decaying fast/local state and protected slow state. Router emits fast and slow write gates; query reads a learned mix of fast and slow memory.

### EXP-002-run-001 — train at 64 tokens, hard-threshold eval

Train: 8 facts, 47 distractors, seq_len 64. Eval: seq_len 64, 128, 256 by increasing distractors. Hard threshold=0.1.

| Eval seq len | Model | Accuracy | Write rate | Fast write | Slow write | Gate distractor | Gate fact |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | Baseline | 0.9912 | 0.9844 | 0.9844 | 0.0000 | 1.0000 | 1.0000 |
| 64 | Routed | 0.9985 | 0.1250 | 0.1250 | 0.0000 | 0.0000 | 0.5000 |
| 64 | Hierarchical | 0.9937 | 0.1407 | 0.0000 | 0.1407 | 0.0000 | 0.5626 |
| 128 | Baseline | 0.0000 | 0.9922 | 0.9922 | 0.0000 | 1.0000 | 1.0000 |
| 128 | Routed | 0.0000 | 0.0458 | 0.0458 | 0.0000 | 0.0000 | 0.3663 |
| 128 | Hierarchical | 0.0000 | 0.0704 | 0.0000 | 0.0704 | 0.0000 | 0.5631 |
| 256 | Baseline | 0.0000 | 0.9961 | 0.9961 | 0.0000 | 1.0000 | 1.0000 |
| 256 | Routed | 0.0000 | 0.0308 | 0.0308 | 0.0000 | 0.0000 | 0.4927 |
| 256 | Hierarchical | 0.0000 | 0.0351 | 0.0000 | 0.0351 | 0.0000 | 0.5615 |

### EXP-002-run-002 — train at 128 tokens, hard-threshold eval

Train: 8 facts, 111 distractors, seq_len 128. Eval: seq_len 128 and 256. Hard threshold=0.1.

| Eval seq len | Model | Accuracy | Write rate | Fast write | Slow write | Gate distractor | Gate fact |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | Baseline | 0.9878 | 0.9922 | 0.9922 | 0.0000 | 1.0000 | 1.0000 |
| 128 | Routed | 0.9948 | 0.0633 | 0.0633 | 0.0000 | 0.0000 | 0.5065 |
| 128 | Hierarchical | 0.9783 | 0.1231 | 0.0000 | 0.1231 | 0.0000 | 0.9845 |
| 256 | Baseline | 0.0000 | 0.9961 | 0.9961 | 0.0000 | 1.0000 | 1.0000 |
| 256 | Routed | 0.0000 | 0.0317 | 0.0317 | 0.0000 | 0.0000 | 0.5078 |
| 256 | Hierarchical | 0.0000 | 0.0625 | 0.0005 | 0.0625 | 0.0000 | 1.0000 |

### EXP-002-run-003 — train at 64 tokens, soft-gate diagnostic

Purpose: check whether hard-threshold calibration caused extrapolation failure. Result: no; even soft-gate eval failed at 128/256.

| Eval seq len | Model | Accuracy | Write rate | Fast write | Slow write | Gate distractor | Gate fact |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | Baseline | 0.9909 | 0.9844 | 0.9844 | 0.0000 | 1.0000 | 1.0000 |
| 64 | Routed | 1.0000 | 0.1333 | 0.1333 | 0.0000 | 0.0110 | 0.5010 |
| 64 | Hierarchical | 0.9987 | 0.1272 | 0.0024 | 0.1261 | 0.0005 | 0.5073 |
| 128 | Baseline | 0.0000 | 0.9922 | 0.9922 | 0.0000 | 1.0000 | 1.0000 |
| 128 | Routed | 0.0000 | 0.0612 | 0.0612 | 0.0000 | 0.0110 | 0.4130 |
| 128 | Hierarchical | 0.0000 | 0.0637 | 0.0081 | 0.0629 | 0.0005 | 0.5062 |
| 256 | Baseline | 0.0000 | 0.9961 | 0.9961 | 0.0000 | 1.0000 | 1.0000 |
| 256 | Routed | 0.0000 | 0.0416 | 0.0416 | 0.0000 | 0.0110 | 0.5009 |
| 256 | Hierarchical | 0.0000 | 0.0313 | 0.0019 | 0.0306 | 0.0005 | 0.4926 |

### EXP-002 conclusion

Status: **clear negative result for the first minimal hierarchical design**.

What worked:

- Hierarchical routing learned sparse slow-memory writes and suppressed distractors.
- At train length, hierarchical achieved high accuracy with sparse writes, e.g. `0.9987` accuracy and `0.1272` write rate in the soft-gate diagnostic.

What failed:

- The protected slow memory did **not** improve length extrapolation beyond EXP-001. At 128/256-token eval after 64-token training, all models reached `0.0` accuracy.
- Training at 128 tokens also failed to extrapolate to 256 tokens.
- The single-level routed model was often stronger than the hierarchical model at the training length, so this naive two-level design is not yet an improvement.

Scientific interpretation:

The EXP-002 negative result suggests that EXP-001's length failure is probably not just caused by memory overwrite from distractors. Even when distractors are suppressed and facts are stored in a protected slow state, the simplified model does not extrapolate across large changes in sequence length. Likely missing ingredients include route calibration, explicit length curriculum, positional/query normalization, multi-query supervision, or a better slow-memory read/write objective.

Recommended next direction:

- Do not scale this exact hierarchical design as-is.
- Next attempt should diagnose why longer distractor spans produce zero accuracy despite sparse fact writes. Add key-vs-value gate metrics, query/read similarity diagnostics, and possibly train with a length curriculum.
- If continuing architecture work, try a **curriculum-trained hierarchical router** or a **retrieval-normalized slow memory** rather than simply adding a second un-decayed state.

## EXP-003 Length Extrapolation Diagnostics

### EXP-003-run-002 — append-only versus random longer sequences

Purpose: diagnose why EXP-001/002 failed when evaluating longer sequences. The diagnostic trained at 64 tokens, then compared two 128/256-token evaluations:

1. **Random longer**: regenerate sequences with more distractor blocks randomly mixed with fact blocks.
2. **Append-only**: sample a normal 64-token sequence, then insert extra distractors immediately before the final query while preserving the original fact layout.

Key result:

| Eval style | Seq len | Baseline acc | Routed acc | Routed write rate |
|---|---:|---:|---:|---:|
| random longer | 64 | 0.9902 | 0.9980 | 0.1250 |
| random longer | 128 | 0.0000 | 0.0000 | 0.0625 |
| random longer | 256 | 0.0000 | 0.0000 | 0.0313 |
| append-only | 64 | 0.9902 | 0.9961 | 0.1250 |
| append-only | 128 | 0.9915 | 0.9987 | 0.0625 |
| append-only | 256 | 0.9915 | 0.9967 | 0.0313 |

Interpretation:

- The models do **not** fail simply because there are more distractors before the query. Append-only extra distractors preserve high accuracy up to 256 tokens.
- The failure is tied to the random longer distribution: facts appear in positions/layouts not seen during fixed-length training. This is more like a fact-position/layout distribution shift than pure memory overwrite.
- Sparse routing remains useful: routed append-only eval keeps high accuracy while normalized write rate falls with length (`0.125` → `0.0313`) because the absolute number of fact writes stays roughly constant.

### EXP-003-run-003 — mixed-length curriculum

Purpose: train on mixed 64/128-token layouts (`47` and `111` distractors) and evaluate on 64/128/256.

| Seq len | Baseline acc | Baseline write | Routed acc | Routed write |
|---:|---:|---:|---:|---:|
| 64 | 0.9928 | 0.9844 | 0.9655 | 0.1230 |
| 128 | 0.9902 | 0.9922 | 0.9987 | 0.0635 |
| 256 | 0.0000 | 0.9961 | 0.0000 | 0.0317 |

Interpretation:

- Curriculum over 64/128 lengths fixes the 128-token random-layout failure for the routed model and baseline.
- It does not extrapolate to 256 without including 256-like layouts in training.
- The routed model is extremely efficient at 128: `0.9987` accuracy with `0.0635` write rate, about `15.7x` accuracy-per-write versus baseline's ~1.0.
- The lower routed 64-token accuracy in this seed (`0.9655`) suggests curriculum/threshold calibration needs tuning, but the 128-token result is strong.

Scientific takeaway:

EXP-003 changes the interpretation of the length failure. Sparse routed memory can handle arbitrarily many distractors after facts, and mixed-length training can handle longer random layouts. The collapse is not basic memory capacity; it is distribution shift in fact layout/position under fixed-length training. This makes a publishable direction more plausible: **sparse memory routing plus length/layout curriculum** can achieve high retrieval accuracy with orders-of-magnitude fewer writes at trained lengths. The next key question is whether a broader curriculum can cover longer contexts and whether this transfers to multi-query/selective-copy tasks.

### EXP-003-run-004/005/006 — broad 64/128/256 length curriculum

Purpose: test whether a broader length/layout curriculum can maintain retrieval accuracy across 64/128/256-token random layouts while preserving sparse routed writes.

#### Run summary

| Run | Lambda | Steps | Seq len | Baseline acc | Baseline write | Routed acc | Routed write | Routed acc/write |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| run-004 | 0.020 | 1600 | 64 | 0.9844 | 0.9844 | 0.9861 | 0.3543 | 2.78 |
| run-004 | 0.020 | 1600 | 128 | 0.9870 | 0.9922 | 0.9696 | 0.3353 | 2.89 |
| run-004 | 0.020 | 1600 | 256 | 0.9948 | 0.9961 | 0.9306 | 0.3248 | 2.87 |
| run-005 | 0.050 | 1600 | 64 | 0.9583 | 0.9844 | 0.8021 | 0.1020 | 7.86 |
| run-005 | 0.050 | 1600 | 128 | 0.9661 | 0.9922 | 0.9375 | 0.0603 | 15.56 |
| run-005 | 0.050 | 1600 | 256 | 0.9696 | 0.9961 | 0.8707 | 0.0282 | 30.84 |
| run-006 | 0.035 | 2400 | 64 | 0.9948 | 0.9844 | 0.9991 | 0.1273 | 7.85 |
| run-006 | 0.035 | 2400 | 128 | 0.9957 | 0.9922 | 0.9931 | 0.0624 | 15.93 |
| run-006 | 0.035 | 2400 | 256 | 0.9974 | 0.9961 | 0.9991 | 0.0317 | 31.53 |

#### Interpretation

Run-006 is the strongest result so far. With mixed 64/128/256 training, an intermediate write penalty, and longer training, the routed model achieved baseline-level or better retrieval across all trained lengths while writing dramatically fewer tokens:

- 64 tokens: routed `0.9991` acc with `0.1273` write rate vs baseline `0.9948` acc with `0.9844` write rate.
- 128 tokens: routed `0.9931` acc with `0.0624` write rate vs baseline `0.9957` acc with `0.9922` write rate.
- 256 tokens: routed `0.9991` acc with `0.0317` write rate vs baseline `0.9974` acc with `0.9961` write rate.

This gives approximately:

- `7.7x` fewer writes at 64 tokens.
- `15.9x` fewer writes at 128 tokens.
- `31.4x` fewer writes at 256 tokens.

The router fully suppressed distractors in run-006 (`gate_on_distractor = 0.0`) and wrote about half of fact positions (`gate_on_fact ≈ 0.50`), matching the intended sparse-memory behavior.

#### Scientific status after EXP-003-run-006

This is the first result that looks potentially paper-relevant as a proof-of-mechanism:

> A sparse memory router trained with a length/layout curriculum can match always-update associative recall across 64/128/256-token synthetic long-context tasks while reducing memory writes by 8x-31x.

Caveats:

- The current implementation still does not convert sparse route decisions into wall-clock speedups; routed Python-loop training remains slower.
- The result is still synthetic and single-query associative recall.
- Need multi-seed confirmation for run-006 settings.
- Need multi-query/selective-copy tasks and possibly a more faithful FG2-GDN/KDA-style baseline.

Next experiments:

1. Robustness seeds for the run-006 setting (`lambda_write=0.035`, 2400 steps, 64/128/256 curriculum).
2. Multi-query retrieval with the same curriculum.
3. Estimate theoretical update-FLOP savings and/or implement a sparse execution path.

### EXP-003-run-007/009 — robustness seeds for strongest curriculum setting

Purpose: test robustness of the strongest EXP-003-run-006 setting: 64/128/256 curriculum, `lambda_write=0.035`, 2400 steps, hard threshold 0.1. Seed 35 succeeded in run-007; seed 36 initially lost the Colab session in run-008 and was rerun successfully as run-009.

| Seed | Seq len | Baseline acc | Baseline write | Routed acc | Routed write | Routed acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 34 | 64 | 0.9991 | 0.9844 | 0.9991 | 0.1273 | 7.85 |
| 34 | 128 | 0.9957 | 0.9922 | 0.9931 | 0.0624 | 15.93 |
| 34 | 256 | 0.9974 | 0.9961 | 0.9991 | 0.0317 | 31.53 |
| 35 | 64 | 0.9861 | 0.9844 | 0.9983 | 0.1271 | 7.85 |
| 35 | 128 | 0.9931 | 0.9922 | 1.0000 | 0.0635 | 15.74 |
| 35 | 256 | 0.9913 | 0.9961 | 0.9896 | 0.0313 | 31.62 |
| 36 | 64 | 0.9974 | 0.9844 | 0.9514 | 0.1211 | 7.85 |
| 36 | 128 | 0.9974 | 0.9922 | 0.9401 | 0.0596 | 15.78 |
| 36 | 256 | 0.9957 | 0.9961 | 0.9835 | 0.0313 | 31.39 |

Aggregate over seeds 34/35/36:

| Seq len | Baseline acc mean | Routed acc mean | Routed acc std | Baseline write | Routed write mean | Write reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.9928 | 0.9829 | 0.0223 | 0.9844 | 0.1252 | 7.86x |
| 128 | 0.9954 | 0.9777 | 0.0267 | 0.9922 | 0.0618 | 16.05x |
| 256 | 0.9948 | 0.9907 | 0.0064 | 0.9961 | 0.0314 | 31.68x |

Interpretation:

- The write-sparsity effect is highly robust: routed write rates are stable across seeds and scale inversely with sequence length because the model writes a roughly fixed number of fact positions while skipping distractors.
- Accuracy robustness is mixed. Seeds 34 and 35 are strong, but seed 36 underperforms at 64/128 despite maintaining high accuracy at 256. This means the result is promising but not yet publication-ready as a final benchmark claim.
- The current training/threshold recipe creates a real accuracy-sparsity frontier. We need route calibration or a better training objective to reduce seed variance while preserving 8x-32x write reductions.

Updated conclusion:

Sparse memory routing with length curriculum remains a strong publishable candidate, but the next technical problem is **route calibration/stability**, not basic feasibility. A good next experiment is to replace the simple sigmoid+threshold gate with a calibrated hard-concrete/straight-through gate or threshold annealing, and evaluate the same 64/128/256 curriculum across seeds.

### EXP-003-run-010/017 — calibrated route supervision

Purpose: reduce seed sensitivity of the hard-threshold router by adding a small synthetic route-calibration loss. On this synthetic task the minimal sufficient write event is the VALUE token, because the implementation writes the current value under the pending previous KEY. The calibration term is BCE from the write gate to VALUE-token indicators, in addition to the task loss and write budget.

Settings: 64/128/256 curriculum, `lambda_write=0.035`, `route_supervision=0.05`, hard threshold `0.1`, 2400 steps.

| Seed | Seq len | Baseline acc | Baseline write | Routed acc | Routed write | Routed acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 36 | 64 | 0.9974 | 0.9844 | 1.0000 | 0.1250 | 8.00 |
| 36 | 128 | 0.9957 | 0.9922 | 1.0000 | 0.0625 | 16.00 |
| 36 | 256 | 0.9991 | 0.9961 | 1.0000 | 0.03125 | 32.00 |
| 37 | 64 | 0.9635 | 0.9844 | 1.0000 | 0.1250 | 8.00 |
| 37 | 128 | 0.9748 | 0.9922 | 1.0000 | 0.0625 | 16.00 |
| 37 | 256 | 0.9679 | 0.9961 | 1.0000 | 0.03125 | 32.00 |

Interpretation:

- Calibration fixes the previously weak seed-36 failure mode completely: routed accuracy becomes perfect at 64/128/256 with the theoretically minimal normalized write rates.
- Seed 37 also obtains perfect routed accuracy at all three lengths and minimal write rates. Baseline underperformed in this seed but still wrote almost all tokens.
- The routed policy is exactly interpretable: `gate_on_distractor=0.0`, `gate_on_fact=0.5`, meaning it writes one token per key/value pair (the VALUE token) and ignores distractors.
- This is the cleanest evidence so far for the core mechanism: with route calibration and length curriculum, memory writes scale with the number of facts rather than sequence length.

Caveat:

- The route-supervision signal uses synthetic token-type labels and is not directly available in ordinary language modeling. For paper framing this is acceptable as a diagnostic/proof-of-mechanism, but the next architectural challenge is to replace explicit route labels with self-supervised surrogates such as prediction surprise, reconstruction error, or learned budgeted gates.

### EXP-003-run-018 — calibrated route supervision seed 38

A third calibrated robustness seed reproduces the clean result:

| Seed | Seq len | Baseline acc | Baseline write | Routed acc | Routed write | Routed acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 38 | 64 | 0.9922 | 0.9844 | 1.0000 | 0.1250 | 8.00 |
| 38 | 128 | 0.9948 | 0.9922 | 1.0000 | 0.0625 | 16.00 |
| 38 | 256 | 0.9974 | 0.9961 | 1.0000 | 0.03125 | 32.00 |

Aggregate calibrated routed result over seeds 36/37/38:

| Seq len | Baseline acc mean | Baseline write | Routed acc mean | Routed write | Write reduction |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.9844 | 0.9844 | 1.0000 | 0.1250 | 7.875x |
| 128 | 0.9884 | 0.9922 | 1.0000 | 0.0625 | 15.875x |
| 256 | 0.9881 | 0.9961 | 1.0000 | 0.03125 | 31.875x |

This is now robust enough to be treated as a core proof-of-mechanism result for the synthetic single-query setting. The model learns a perfectly sparse policy under route calibration: write exactly one event per key/value fact pair, skip all distractors, and maintain perfect retrieval over the trained 64/128/256 length-layout curriculum.

Updated caveat:

The calibration target is synthetic/oracular. For a publishable architecture contribution, the next step is not to claim supervised routing solves language modeling, but to use this as evidence for the mechanism and then replace the route label with a self-supervised surrogate or test on tasks where event boundaries are naturally observable.

### EXP-003-run-019 — multi-query retrieval benchmark

Purpose: test whether the calibrated sparse-memory router can store and retrieve multiple facts per sequence, not just answer one final query. Each sequence contains 8 key/value facts and 4 query tokens. Training uses the 64/128/256 curriculum and calibrated routing (`route_supervision=0.05`, `lambda_write=0.035`, hard threshold 0.1).

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 0.9998 | 0.9991 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 0.9998 | 0.9991 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 0.9993 | 0.9974 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.37 |

Interpretation:

- The sparse router transfers cleanly from single-query to 4-query retrieval.
- Routed exact-match is ~1.0 at all lengths while write rate scales as a fixed number of fact writes divided by sequence length.
- Baseline also solves the task, but writes almost every token. Routed achieves similar/better exact match with roughly 7.9x, 15.9x, and 31.9x fewer writes.
- This significantly strengthens the publishability story: the mechanism is not limited to one queried association; it can preserve multiple associations and answer multiple queries.

Remaining caveat:

As before, route calibration uses synthetic VALUE-token labels. The next step should test self-supervised calibration or tasks where event boundaries are observable without oracle labels.

### EXP-003-run-021 — non-oracle top-k eval diagnostic

Purpose: test whether the write-budget-only router (no route supervision) learns a useful ranking of write-worthy tokens if we simply select the top 8 gates at evaluation.

Result: **negative**. With `route_supervision=0`, `eval_topk=8`, seed 36:

| Seq len | Routed acc | Write rate | Gate distractor | Gate fact |
|---:|---:|---:|---:|---:|
| 64 | 0.0964 | 0.1250 | 0.1287 | 0.1219 |
| 128 | 0.0660 | 0.0625 | 0.0627 | 0.0650 |
| 256 | 0.0399 | 0.03125 | 0.0314 | 0.0316 |

Interpretation: budget-only training can learn useful thresholded gates in some settings, but the raw gate ranking is not reliably aligned with fact/value positions. Naive top-k budgeted inference without route calibration is not enough. This motivates either straight-through top-k training or self-supervised route targets.

### EXP-003-run-022 — straight-through top-k self-supervised routing

Purpose: test a non-oracular budgeted routing mechanism. Instead of supervising VALUE-token writes, train the routed model with a straight-through top-k mask (`train_topk=8`) from task loss only, then evaluate with top-k 8 writes per sequence.

Result: **negative**.

| Seq len | Baseline acc | Baseline write | Routed acc | Routed write | Gate distractor | Gate fact |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.9931 | 0.9844 | 0.0920 | 0.1250 | 0.1287 | 0.1219 |
| 128 | 0.9948 | 0.9922 | 0.0616 | 0.0625 | 0.0627 | 0.0650 |
| 256 | 0.9965 | 0.9961 | 0.0365 | 0.03125 | 0.0314 | 0.0316 |

Interpretation:

- Naive straight-through top-k routing did not learn a useful fact/distractor ranking from query task loss alone.
- Gate mass was nearly uniform over facts and distractors, so top-k selected mostly arbitrary positions.
- This reinforces the main caveat: the strong calibrated results are real proof-of-mechanism, but replacing oracle route labels requires a better self-supervised signal than naive budgeted top-k. Candidate signals: local reconstruction error, contrastive key/value event detection, surprise under a token predictor, or differentiable credit assignment over candidate write events.

### EXP-003-run-023 — multi-query robustness seed 41

Purpose: robustness seed for the calibrated 4-query retrieval benchmark.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 0.9998 | 0.9991 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 1.0000 | 1.0000 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.37 |

Interpretation: the calibrated sparse-memory route is robust on this additional multi-query seed. It preserves perfect exact match at all lengths with ~8x/16x/32x fewer writes, strengthening the claim that sparse routing stores multiple associations, not just a single final query.

### EXP-003-run-025 — sparse update microbenchmark

Purpose: test whether the write-rate reductions can translate into wall-clock memory-update speedups when the implementation actually skips non-selected updates. This is a microbenchmark of the recurrent delta-memory update, not a full model benchmark.

Setup: T4 GPU, batch 64, `d_key=d_value=64`, 8 selected write events. Compare:

- dense all-token updates,
- dense zero-gated updates, and
- sparse selected-event updates that only loop over the 8 selected positions.

| Seq len | Selected write rate | Dense all-token ms | Sparse selected ms | Measured speedup | Theoretical update reduction |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.1250 | 7.59 | 1.00 | 7.56x | 8.0x |
| 128 | 0.0625 | 14.90 | 0.96 | 15.59x | 16.0x |
| 256 | 0.03125 | 28.91 | 1.55 | 18.64x | 32.0x |
| 512 | 0.015625 | 70.40 | 0.99 | 70.81x | 64.0x |

`max_error_sparse_vs_zero_gated = 0.0`, so the sparse selected update is numerically equivalent to dense zero-gated updates for the same selected positions.

Interpretation:

- This validates the central efficiency mechanism at the memory-update level: if sparse routing selects 8 events, update time becomes roughly constant while dense time grows with sequence length.
- The measured speedups broadly track the theoretical reductions, though Python/GPU overhead makes 256 noisy.
- This still is not a full model speedup, because embeddings/projections/router scores are dense. But it supports a precise claim: **sparse routing can reduce delta-memory update wall-clock time by approximately 8x-70x in a reference update microbenchmark when selected writes are packed/skipped.**

### EXP-003-run-026 — calibrated curriculum extended to 512 tokens

Purpose: test whether the calibrated sparse memory router scales beyond the previous 64/128/256 curriculum to 512-token sequences. Training/eval curriculum included distractor counts 47/111/239/495, corresponding to seq_len 64/128/256/512. Batch and eval steps were reduced for bounded T4 runtime.

| Seq len | Model | Accuracy | Write rate | Gate distractor | Gate fact | Acc/write |
|---:|---|---:|---:|---:|---:|---:|
| 64 | Baseline | 0.9609 | 0.9844 | 1.0000 | 1.0000 | 0.98 |
| 64 | Routed | 1.0000 | 0.1250 | 0.0000 | 0.5000 | 8.00 |
| 128 | Baseline | 0.9551 | 0.9922 | 1.0000 | 1.0000 | 0.96 |
| 128 | Routed | 0.9980 | 0.0625 | 0.0000 | 0.5000 | 15.97 |
| 256 | Baseline | 0.9609 | 0.9961 | 1.0000 | 1.0000 | 0.96 |
| 256 | Routed | 0.9980 | 0.03125 | 0.0000 | 0.5000 | 31.94 |
| 512 | Baseline | 0.9844 | 0.9980 | 1.0000 | 1.0000 | 0.99 |
| 512 | Routed | 0.9980 | 0.015625 | 0.0000 | 0.5000 | 63.88 |

Interpretation:

- The calibrated sparse router extends cleanly to 512-token sequences.
- Routed accuracy remains ~0.998-1.0 while write rate halves at each length: 0.125 / 0.0625 / 0.03125 / 0.015625.
- The update-work reduction now reaches roughly 64x at 512 tokens with no observed retrieval collapse.
- Baseline accuracy was slightly lower than routed in this bounded run and still writes nearly every token.

Caveat: this is still calibrated with synthetic VALUE-token route supervision. The result strengthens the scaling story but does not solve the self-supervised routing caveat.

### EXP-003-run-027 — calibrated multi-query curriculum extended to 512 tokens

Purpose: test whether the calibrated sparse memory router scales to 512 tokens while storing multiple associations and answering multiple queries. Curriculum included 8 facts, 4 queries, and distractor counts 47/111/239/495, corresponding to sequence lengths 67/131/259/515.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 0.9995 | 0.9980 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 0.9995 | 0.9980 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | Baseline | 0.9990 | 0.9961 | 0.9922 | 1.0000 | 1.0000 | 1.01 |
| 515 | Routed | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |

Interpretation:

- The calibrated sparse router scales cleanly to ~512 tokens in the harder 4-query setting.
- Exact match remains 1.0 at every tested length while write rate falls from 0.1194 to 0.0155.
- This strengthens the claim that the mechanism stores multiple associations and that memory-update work scales with number of facts, not total sequence length.
- The always-update baseline also solves the benchmark but writes nearly every token.

Caveat: as before, this relies on synthetic route supervision to write VALUE-token events. It is strong proof-of-mechanism and scaling evidence, but not yet a self-supervised language-model route learner.

### EXP-004-run-002 — selective-copy / visible-marker benchmark to 512 tokens

Purpose: add a selective-copy/RULER-style benchmark. Each sequence contains visible `(slot_marker, payload)` events interleaved with distractors, followed by multiple slot-marker queries. The natural sparse write event is the payload immediately following a visible marker. This is closer to an observable event-boundary benchmark than random key/value recall, although the current calibrated run still uses VALUE-position route supervision.

Setup: 8 slots/events, 4 queries, curriculum distractors 47/111/239/495, sequence lengths 67/131/259/515, T4 GPU, seed 43.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 1.0000 | 1.0000 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 1.0000 | 1.0000 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | Baseline | 1.0000 | 1.0000 | 0.9922 | 1.0000 | 1.0000 | 1.01 |
| 515 | Routed | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |

Interpretation:

- Sparse routed memory transfers cleanly to a selective-copy style benchmark with visible marker/payload events.
- The routed model achieves exact match 1.0 across all tested lengths while writing only the 8 payload events, giving ~8x/16x/32x/64x update-work reductions.
- The always-update baseline also solves the task, but writes nearly every token.
- This broadens the evidence beyond random associative recall toward a RULER/selective-copy family task.

Caveat: this first selective-copy run still uses route supervision to target payload positions. A stronger next variant should make the route target derive from visible marker tokens or train a self-supervised marker-conditioned event detector rather than using hidden token-type labels.

### EXP-004-run-003 — selective-copy marker-derived route calibration

Purpose: reduce the route-label caveat on the selective-copy benchmark by deriving the calibration target from **visible token IDs** rather than hidden token-type labels. The target is: write a token if the previous token ID is a slot marker and the current token is not a query. This corresponds to the payload-after-marker event boundary in the visible sequence.

Setup: 8 visible slot-marker/payload events, 4 queries, curriculum distractors 47/111/239/495, sequence lengths 67/131/259/515, T4 GPU, seed 44, `route_target=marker_payload`.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 1.0000 | 1.0000 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 1.0000 | 1.0000 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | Baseline | 1.0000 | 1.0000 | 0.9922 | 1.0000 | 1.0000 | 1.01 |
| 515 | Routed | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |

Interpretation:

- The selective-copy sparse router does not need an oracle token-type route target; the route calibration can be computed from visible marker tokens.
- Accuracy/exact-match and write rates match the hidden VALUE-label calibration, preserving 8x/16x/32x/64x update-work reductions up to ~512 tokens.
- This is a cleaner benchmark story: event boundaries are explicitly present in the sequence, as in many structured long-context settings.

Caveat:

- The model implementation still receives token-type embeddings for key/value/query roles, so this is not a fully raw-token-only language-model experiment. However, the route supervision itself is no longer a hidden VALUE label; it is derived from visible marker IDs.
- Next step: remove/reduce token-type reliance in the selective-copy model path or test whether task loss plus marker-derived auxiliary objective generalizes across marker vocab/lengths.

### EXP-004-run-005 — selective-copy marker-derived route with no learned type embeddings

Purpose: further reduce the synthetic-role caveat by removing learned token-type embeddings from the model inputs (`--no-use-type-embeddings`). The route target remains derived from visible token IDs: write the payload immediately after a visible slot marker. Operational masks still identify synthetic query/update roles, so this is not fully raw-token-only, but the learned router/projections no longer receive role embeddings.

Setup: 8 visible slot-marker/payload events, 4 queries, curriculum distractors 47/111/239/495, sequence lengths 67/131/259/515, T4 GPU, seed 45, `route_target=marker_payload`, `use_type_embeddings=false`.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 1.0000 | 1.0000 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 1.0000 | 1.0000 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | Baseline | 1.0000 | 1.0000 | 0.9922 | 1.0000 | 1.0000 | 1.01 |
| 515 | Routed | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |

Interpretation:

- The selective-copy sparse router does not require learned token-type embeddings to achieve the calibrated marker-derived sparse route.
- This strengthens the observable-event story: visible slot markers are sufficient to define the sparse route target, and the learned input representations can omit role embeddings while preserving exact retrieval.
- Remaining caveat: the recurrent memory implementation still uses token-type masks operationally to decide when to use a pending key and when to read query outputs. A fully raw-token model would need to infer these operations from sequence tokens or use explicit control tokens processed by the architecture.

### EXP-004-run-006 — selective-copy without route supervision or type embeddings

Purpose: test whether visible markers plus downstream task loss and write penalty are sufficient to learn routing, without any route supervision and without learned token-type embeddings. Operational token-type masks still control the synthetic memory read/update mechanics, but the learned model inputs omit type embeddings.

Setup: 8 marker/payload events, 4 queries, curriculum distractors 47/111/239/495, sequence lengths 67/131/259/515, T4 GPU, seed 46, `route_supervision=0.0`, `use_type_embeddings=false`, `lambda_write=0.035`, hard threshold 0.1.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 1.0000 | 1.0000 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.3006 | 0.1763 | 0.7408 | 3.33 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.2437 | 0.1805 | 0.7429 | 4.10 |
| 259 | Baseline | 1.0000 | 1.0000 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.2139 | 0.1820 | 0.7434 | 4.67 |
| 515 | Baseline | 1.0000 | 1.0000 | 0.9922 | 1.0000 | 1.0000 | 1.01 |
| 515 | Routed | 1.0000 | 1.0000 | 0.1980 | 0.1821 | 0.7411 | 5.05 |

Interpretation:

- Unlike the earlier associative-recall top-k attempts, task loss plus write penalty alone can learn a **partially sparse** useful route on the selective-copy visible-marker benchmark.
- Exact match stays 1.0 through seq_len 515 without route labels or type embeddings in learned inputs.
- However, the unsupervised route is much less sparse than marker-derived calibration: write rate is ~0.20 at length 515 instead of 0.0155. It writes many distractors (`gate_on_distractor≈0.18`) and most fact tokens (`gate_on_fact≈0.74`).
- This suggests visible event structure gives enough signal to solve the task sparsely-ish, but strong publishable efficiency still benefits from an event-boundary auxiliary objective.

Research implication:

A plausible paper path is to present a spectrum:

1. always-update baseline: exact but writes almost everything;
2. task+write penalty: exact with moderate sparsity (~5x at 515);
3. visible marker-derived event calibration: exact with near-minimal writes (~64x at 515).

### EXP-004-run-008 — unsupervised selective-copy write-penalty sweep

Purpose: sweep the write penalty for no-route-supervision selective-copy with no learned type embeddings, to see whether task+write loss can approach marker-derived sparsity. This run used routed-only models, 1200 steps, and 8 eval steps per length for speed, so it is a diagnostic sweep rather than a definitive robustness result. Seeds differ across penalty values.

Setup: 8 marker/payload events, 4 queries, lengths 67/131/259/515, no route supervision, no type embeddings, hard threshold 0.1.

#### `lambda_write=0.07`, seed 47

| Seq len | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 0.8594 | 0.5469 | 0.2848 | 0.1569 | 0.7317 | 3.02 |
| 131 | 0.8418 | 0.4961 | 0.2223 | 0.1579 | 0.7241 | 3.79 |
| 259 | 0.8535 | 0.5234 | 0.1932 | 0.1604 | 0.7305 | 4.42 |
| 515 | 0.8223 | 0.4531 | 0.1775 | 0.1614 | 0.7188 | 4.63 |

#### `lambda_write=0.14`, seed 48

| Seq len | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 0.8223 | 0.4492 | 0.3075 | 0.2187 | 0.6455 | 2.67 |
| 131 | 0.7949 | 0.3828 | 0.2674 | 0.2232 | 0.6411 | 2.97 |
| 259 | 0.8105 | 0.4023 | 0.2459 | 0.2232 | 0.6460 | 3.30 |
| 515 | 0.8252 | 0.4492 | 0.2362 | 0.2246 | 0.6543 | 3.49 |

#### `lambda_write=0.28`, seed 49

| Seq len | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 0.9141 | 0.6953 | 0.2089 | 0.0174 | 0.8237 | 4.38 |
| 131 | 0.9268 | 0.7227 | 0.1157 | 0.0163 | 0.8337 | 8.01 |
| 259 | 0.9209 | 0.7070 | 0.0674 | 0.0176 | 0.8279 | 13.67 |
| 515 | 0.9277 | 0.7266 | 0.0430 | 0.0179 | 0.8303 | 21.56 |

Interpretation:

- Increasing the write penalty can sharply reduce distractor writes and improve sparsity: at `lambda_write=0.28`, longest-length write rate falls to 0.043, far below the previous unsupervised 0.198 and much closer to near-minimal 0.0155.
- But with 1200 steps, exact match degrades to ~0.70 rather than 1.0. This exposes an accuracy/sparsity tradeoff for pure task+write routing.
- The most interesting next hypothesis is a schedule: start with low/no write penalty to learn retrieval, then anneal to a high write penalty to prune distractor writes, or distill marker-derived routing into the unsupervised router.
- Because seeds and training budgets differ, this sweep should not be overclaimed. It is a diagnostic showing that the loss can control sparsity, but stable high-accuracy near-minimal routing still needs auxiliary event calibration or curriculum scheduling.

### EXP-004-run-009 — unsupervised selective-copy annealed write penalty

Purpose: test a simple scheduled-routing hypothesis after EXP-004-run-008 exposed an accuracy/sparsity tradeoff. The model trains without route supervision and without learned type embeddings. It uses a mild write penalty first, then linearly anneals to a high write penalty: `lambda_write=0.035`, `lambda_write_final=0.28`, `lambda_warmup_steps=1200`, total steps 2400.

| Seq len | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 0.8252 | 0.4473 | 0.2627 | 0.2151 | 0.4683 | 3.14 |
| 131 | 0.8076 | 0.3809 | 0.2374 | 0.2137 | 0.4607 | 3.40 |
| 259 | 0.8105 | 0.4238 | 0.2262 | 0.2142 | 0.4618 | 3.58 |
| 515 | 0.8047 | 0.4043 | 0.2210 | 0.2154 | 0.4510 | 3.64 |

Interpretation: **negative diagnostic**. This naive annealing schedule did not preserve the high accuracy of `lambda=0.035` nor achieve the high sparsity of the direct high-penalty run. It likely changed the route after the retrieval solution had formed without a stabilizing mechanism. A better method would need either:

- explicit marker/event-boundary auxiliary calibration,
- distillation from marker-derived routing,
- a constrained target write budget/top-k after a supervised warm start,
- or a different optimization method for discrete write selection.

### EXP-004-run-010 — visible-control selective-copy model

Purpose: reduce the remaining synthetic-role caveat by replacing learned type embeddings and most operational token-type dependence with visible-token control logic. This new script (`selective_copy_visible_control.py`) derives:

- marker/key positions from visible slot-marker token ID ranges,
- payload/write-candidate positions from the token immediately after a visible marker,
- query positions from the final query segment,
- route calibration from the same visible marker→payload rule.

Token-type IDs are still produced only for metrics; the model input does not use type embeddings.

Setup: 8 marker/payload events, 4 queries, curriculum distractors 47/111/239/495, sequence lengths 67/131/259/515, T4 GPU, seed 51, marker-derived route supervision 0.05.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 1.0000 | 1.0000 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 1.0000 | 1.0000 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | Baseline | 1.0000 | 1.0000 | 0.9922 | 1.0000 | 1.0000 | 1.01 |
| 515 | Routed | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |

Interpretation:

- The sparse-memory routing result survives in a rawer visible-control implementation: learned inputs use token embeddings only, and control decisions are derived from explicit marker token IDs/final query segment rather than hidden role embeddings.
- This is the cleanest selective-copy result so far for a paper: exact multi-query retrieval to ~512 tokens with near-minimal writes and ~64x memory-update reduction, using visible event-boundary calibration.
- Remaining caveat: still a synthetic benchmark with architectural control rules; not a full natural-language LM integration.

### EXP-004-run-012 — visible-control selective-copy without route supervision

Purpose: compare the clean visible-control selective-copy model against pure task+write routing. This uses no learned type embeddings and derives key/value/query control from visible marker IDs/final query segment, but **does not** use marker-derived route supervision (`route_supervision=0.0`).

Setup: routed-only, 8 marker/payload events, 4 queries, curriculum distractors 47/111/239/495, sequence lengths 67/131/259/515, T4 GPU, seed 52, `lambda_write=0.035`, hard threshold 0.1.

| Seq len | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 0.9165 | 0.6992 | 0.3961 | 0.3468 | 0.6399 | 2.31 |
| 131 | 0.9087 | 0.6777 | 0.3779 | 0.3540 | 0.6377 | 2.40 |
| 259 | 0.9194 | 0.7051 | 0.3634 | 0.3509 | 0.6405 | 2.53 |
| 515 | 0.9243 | 0.7285 | 0.3561 | 0.3498 | 0.6403 | 2.60 |

Interpretation:

- In the rawer visible-control model, pure task+write routing does not recover the clean route: exact match stays around 0.68-0.73 and write rate remains high (~0.36 at length 515).
- This is worse than the earlier type-mask implementation's unsupervised `lambda=0.035` run, suggesting that hidden operational/type signals helped task-only routing find a good solution.
- The comparison strengthens the case for explicit visible event-boundary calibration: with the same visible-control architecture, marker-derived route supervision achieved exact match 1.0 and write rate 0.0155 at length 515.
- For a paper, this can be framed as an ablation: task-only sparse routing is insufficient in the cleaner setting; observable event calibration is what unlocks near-minimal sparse memory writes.

### EXP-004-run-013 — visible-control marker-route robustness seeds

Purpose: robustness check for the clean visible-control selective-copy result. This reran routed-only marker-derived route calibration for seeds 53 and 54 with full 2400 training steps, no type embeddings, visible control rules, and evaluation to ~512 tokens.

Setup: 8 marker/payload events, 4 queries, curriculum distractors 47/111/239/495, sequence lengths 67/131/259/515, T4 GPU, `route_supervision=0.05`, hard threshold 0.1.

Both seeds produced identical sparse-evaluation metrics:

| Seq len | Routed query accuracy | Routed exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |

Interpretation:

- The clean visible-control marker-derived routing result is robust across at least seeds 51/53/54.
- The router consistently writes exactly the payload half of marker/payload fact tokens and no distractors.
- This gives a concise publishable result: **observable event-boundary routing preserves exact multi-query retrieval through ~512 tokens while reducing memory updates by ~64x**.

### EXP-004-run-014 — visible-control marker-route scaling to ~1024 tokens

Purpose: extend the clean visible-control selective-copy benchmark beyond ~512 tokens to ~1024 tokens. This uses marker-derived event calibration, no type embeddings, and visible control rules. Batch/eval were reduced for bounded T4 runtime.

Setup: 8 marker/payload events, 4 queries, curriculum distractors 47/111/239/495/1007, sequence lengths 67/131/259/515/1027, T4 GPU, seed 55, `route_supervision=0.05`, hard threshold 0.1.

| Seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | Baseline | 1.0000 | 1.0000 | 0.9403 | 1.0000 | 1.0000 | 1.06 |
| 67 | Routed | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | Baseline | 1.0000 | 1.0000 | 0.9695 | 1.0000 | 1.0000 | 1.03 |
| 131 | Routed | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | Baseline | 1.0000 | 1.0000 | 0.9846 | 1.0000 | 1.0000 | 1.02 |
| 259 | Routed | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | Baseline | 1.0000 | 1.0000 | 0.9922 | 1.0000 | 1.0000 | 1.00 |
| 515 | Routed | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |
| 1027 | Baseline | 1.0000 | 1.0000 | 0.9961 | 1.0000 | 1.0000 | 1.00 |
| 1027 | Routed | 1.0000 | 1.0000 | 0.00779 | 0.0000 | 0.5000 | 128.37 |

Interpretation:

- The clean visible-control sparse routing result scales to ~1024 tokens without loss of exact retrieval.
- Routed memory writes remain exactly 8 payload events while sequence length doubles, so write rate falls to 0.00779 and update-work reduction reaches ~128x relative to writing every token.
- Baseline also solves the task, but writes ~99.6% of tokens at 1027 length.
- This is now the strongest length-scaling result and substantially strengthens the paper direction.

Caveat: this remains a synthetic visible-event benchmark with calibrated event routing. It supports event-calibrated sparse recurrent memory, not raw-LM learned routing.

### EXP-003-run-029 — sparse update microbenchmark extended to 1024/2048

Purpose: align the update-level efficiency evidence with the new EXP-004 1024-token scaling result, and test whether selected-event updates remain roughly constant-time when context grows. This is a delta-memory update microbenchmark, not a full model benchmark.

Setup: T4 GPU, batch 32, `d_key=d_value=64`, 8 selected writes per sequence, sequence lengths 512/1024/2048.

| Seq len | Selected write rate | Dense all-token ms | Sparse selected ms | Measured speedup | Theoretical update reduction | Max error vs zero-gated |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.015625 | 60.16 | 1.02 | 59.09x | 64x | 0.0 |
| 1024 | 0.0078125 | 119.04 | 0.97 | 122.20x | 128x | 0.0 |
| 2048 | 0.00390625 | 241.47 | 0.99 | 243.72x | 256x | 0.0 |

Interpretation:

- The sparse selected-event update remains roughly constant at ~1 ms while dense all-token update time grows linearly with context length.
- At 1024 tokens, measured update-level speedup is ~122x, matching the ~128x write-count reduction seen in EXP-004-run-014.
- At 2048 tokens, the update microbenchmark reaches ~244x speedup, suggesting that if the retrieval benchmark scales further, the memory-update efficiency claim should scale correspondingly.
- The sparse output exactly matches dense zero-gated updates for the same selected events (`max_error=0.0`).

Caveat: full model speedup is still not measured; projections/router and non-memory work remain dense.

### EXP-004-run-015 — visible-control 1024 robustness seeds

Purpose: robustness check for the 1024-token visible-control marker-derived routing result. This ran routed-only seeds 56 and 57 with the same setup as EXP-004-run-014: no type embeddings, visible-control rules, marker-derived route calibration, 8 marker/payload events, 4 queries, curriculum to 1027 tokens.

Both seeds produced identical sparse-evaluation metrics:

| Seq len | Routed query accuracy | Routed exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |
| 1027 | 1.0000 | 1.0000 | 0.00779 | 0.0000 | 0.5000 | 128.37 |

Interpretation:

- The 1024-token visible-control result is robust across at least seeds 55/56/57.
- The routed model consistently writes exactly the 8 payload events and zero distractors at all lengths.
- This gives the strongest current reproducibility statement: **event-calibrated sparse recurrent memory achieves exact 4-query selective-copy retrieval to ~1024 tokens with ~128x fewer writes across three seeds**.

### EXP-004-run-017 — visible-control marker-route scaling to ~2048 tokens

Purpose: push the clean visible-control selective-copy benchmark beyond 1024 to ~2048 tokens. This uses routed-only evaluation for bounded runtime, marker-derived event calibration, no type embeddings, and visible control rules. Batch/eval were reduced because the recurrent reference loop is slow at 2k tokens.

Setup: 8 marker/payload events, 4 queries, curriculum distractors 47/111/239/495/1007/2031, sequence lengths 67/131/259/515/1027/2051, T4 GPU, seed 58, 2000 steps, batch 8, eval_steps 4, `route_supervision=0.05`, hard threshold 0.1.

| Seq len | Routed query accuracy | Routed exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |
| 1027 | 1.0000 | 1.0000 | 0.00779 | 0.0000 | 0.5000 | 128.37 |
| 2051 | 1.0000 | 1.0000 | 0.00390 | 0.0000 | 0.5000 | 256.37 |

Interpretation:

- The visible-control event-calibrated sparse router scales to ~2048 tokens in this bounded T4 run.
- It still writes exactly the 8 payload events and zero distractors, so write rate reaches 0.0039 and query accuracy per write reaches ~256.
- This aligns with the EXP-003-run-029 update microbenchmark, where 8 selected writes at 2048 tokens yielded ~244x measured update-level speedup.
- This is the strongest length-scaling proof of mechanism so far: exact 4-query selective-copy retrieval to ~2k tokens with ~256x fewer memory writes.

Caveat: this was a smaller-batch/smaller-eval routed-only run and remains synthetic event-calibrated; run robustness seeds and/or a full baseline at 2048 if needed for publication tables.

### EXP-004-run-018 — visible-control 2048 robustness seeds

Purpose: robustness check for the ~2048-token visible-control marker-derived sparse routing result. Routed-only seeds 59 and 60; no type embeddings; visible control rules; marker-derived route calibration; 8 marker/payload events; 4 queries; curriculum/eval through sequence length 2051.

Seed 59:

| Seq len | Routed query accuracy | Routed exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 1.0000 | 1.0000 | 0.1502 | 0.0013 | 0.6250 | 6.66 |
| 131 | 1.0000 | 1.0000 | 0.0775 | 0.0014 | 0.6250 | 12.90 |
| 259 | 1.0000 | 1.0000 | 0.0409 | 0.0025 | 0.6250 | 24.45 |
| 515 | 1.0000 | 1.0000 | 0.0217 | 0.0023 | 0.6250 | 46.16 |
| 1027 | 1.0000 | 1.0000 | 0.0114 | 0.0017 | 0.6250 | 87.87 |
| 2051 | 1.0000 | 1.0000 | 0.00686 | 0.0020 | 0.6250 | 145.85 |

Seed 60:

| Seq len | Routed query accuracy | Routed exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 1.0000 | 1.0000 | 0.1194 | 0.0000 | 0.5000 | 8.38 |
| 131 | 1.0000 | 1.0000 | 0.0611 | 0.0000 | 0.5000 | 16.37 |
| 259 | 1.0000 | 1.0000 | 0.0309 | 0.0000 | 0.5000 | 32.38 |
| 515 | 1.0000 | 1.0000 | 0.0155 | 0.0000 | 0.5000 | 64.37 |
| 1027 | 1.0000 | 1.0000 | 0.00779 | 0.0000 | 0.5000 | 128.37 |
| 2051 | 1.0000 | 1.0000 | 0.00390 | 0.0000 | 0.5000 | 256.37 |

Interpretation:

- Exact retrieval at ~2048 tokens replicated on seeds 58/59/60.
- Seed 60 matches the minimal 8-payload write pattern; seed 59 remains exact but writes some extra sparse events, reducing the effective write reduction from ~256x to ~146x at 2051.
- Long-context retrieval is therefore being tested directly in the synthetic/visible-control setting: retrieval remains perfect when the same 8 facts are embedded among up to 2031 distractors and queried after the full context.
- This is not yet a natural-language long-context-window benchmark; it is a controlled stress test of whether recurrent memory can preserve sparse facts across long distractor contexts.

### Adversarial audit response — offset bug and claim boundaries

An adversarial verifier reviewed the sparse-routing evidence and identified several important risks:

1. `SyntheticRecallConfig.value_offset` used `num_distractors + num_key_tokens` instead of `distractor_vocab_size + num_key_tokens`. This could overlap value IDs with distractor IDs when using fixed distractor vocabularies larger than the number of distractor positions.
2. Strongest routing results depend on event calibration; task-only routing is not solved.
3. Sparse-update timings are update-component microbenchmarks, not full-model speedups.
4. Benchmarks are synthetic and trained/evaluated over explicit curricula, not natural-language length extrapolation.
5. 2048-token retrieval evidence used smaller eval/batch and should be treated as a bounded pilot unless replicated with larger samples.

Actions taken:

- Fixed `SyntheticRecallConfig.value_offset` to use `distractor_vocab_size + num_key_tokens`.
- Added a regression test checking that distractor/key/value ID ranges are disjoint when `num_distractor_tokens != num_distractors`.
- Revalidated the most relevant fixed-vocab associative-recall result in EXP-003-run-030.

### EXP-003-run-030 — fixed value-offset calibrated single-query 512 revalidation

Purpose: revalidate EXP-003 associative-recall scaling after fixing the `value_offset` bug found by adversarial audit.

Setup: calibrated single-query associative recall, distractor vocab 512, train/eval lengths 64/128/256/512, T4 GPU, seed 61.

| Seq len | Model | Accuracy | Write rate | Gate distractor | Gate fact | Acc/write |
|---:|---|---:|---:|---:|---:|---:|
| 64 | Baseline | 1.0000 | 0.9844 | 1.0000 | 1.0000 | 1.02 |
| 64 | Routed | 1.0000 | 0.1250 | 0.0000 | 0.5000 | 8.00 |
| 128 | Baseline | 0.9941 | 0.9922 | 1.0000 | 1.0000 | 1.00 |
| 128 | Routed | 0.9961 | 0.0625 | 0.0000 | 0.5000 | 15.94 |
| 256 | Baseline | 0.9922 | 0.9961 | 1.0000 | 1.0000 | 1.00 |
| 256 | Routed | 1.0000 | 0.03125 | 0.0000 | 0.5000 | 32.00 |
| 512 | Baseline | 0.9961 | 0.9980 | 1.0000 | 1.0000 | 1.00 |
| 512 | Routed | 1.0000 | 0.015625 | 0.0000 | 0.5000 | 64.00 |

Interpretation:

- The key single-query calibrated associative-recall scaling result survives the ID-range bug fix.
- Prior EXP-003 fixed-distractor-vocab associative results before this fix should be treated as superseded by this revalidation where applicable.
- Multiquery/selective-copy implementations already used correct offsets, so their main results were not affected by this bug.

### EXP-004-run-020 — visible-control 2048 always-update baseline reference

Purpose: add a full always-update baseline reference for the 2048-token visible-control table. Routed 2048 results were already positive in EXP-004-run-017/018.

Setup: visible-control selective-copy, baseline only, 8 marker/payload events, 4 queries, curriculum/eval through seq_len 2051, T4 GPU, seed 58, 1600 steps, batch 8, eval_steps 4.

| Seq len | Baseline query accuracy | Baseline exact match | Baseline write rate | Query acc/write |
|---:|---:|---:|---:|---:|
| 67 | 1.0000 | 1.0000 | 0.9403 | 1.06 |
| 131 | 1.0000 | 1.0000 | 0.9695 | 1.03 |
| 259 | 1.0000 | 1.0000 | 0.9846 | 1.02 |
| 515 | 1.0000 | 1.0000 | 0.9922 | 1.01 |
| 1027 | 1.0000 | 1.0000 | 0.9961 | 1.00 |
| 2051 | 1.0000 | 1.0000 | 0.9980 | 1.00 |

Interpretation:

- The baseline solves the visible-control task at 2051 tokens but writes essentially every token.
- This supports a clean comparison: both dense and routed memories can solve the task, but routed memory uses ~0.00390-0.00686 write rate at 2051 while baseline uses 0.9980.

### EXP-003-run-033 — per-example sparse update microbenchmark

Purpose: address adversarial-verifier concern that previous sparse-update benchmarks used batch-shared selected positions. This run uses different selected write positions per batch element, sorted by event order, and compares the sparse per-example update against dense zero-gated updates. A metric bug in EXP-003-run-032 was fixed before this rerun: selected write rate now uses `sparse_gate.mean()` rather than `selected.numel()/seq_len`.

Setup: T4 GPU, batch 32, `d_key=d_value=64`, 8 selected writes per sequence, sequence lengths 512/1024/2048, per-example selected positions.

| Seq len | Selected write rate | Dense all-token ms | Sparse per-example ms | Measured speedup | Theoretical update reduction | Max error vs zero-gated |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.015625 | 61.11 | 1.39 | 43.99x | 64x | 0.0 |
| 1024 | 0.0078125 | 121.31 | 1.41 | 85.96x | 128x | 0.0 |
| 2048 | 0.00390625 | 242.51 | 1.37 | 177.58x | 256x | 0.0 |

Interpretation:

- Per-example variable selected positions still produce large update-level speedups while exactly matching dense zero-gated outputs.
- The speedup is lower than the batch-shared selected-position benchmark because per-example gathers add overhead, but scaling remains strong and roughly proportional to context length.
- This directly addresses one verifier criticism and makes the sparse-update evidence more realistic.

### EXP-003-run-034 — sparse update event-count scaling at 2048

Purpose: address adversarial-verifier request to vary the number of selected events `W`, not just context length `L`. This uses per-example variable selected positions at fixed `L=2048`, batch 32, `d_key=d_value=64`, and compares sparse per-example event updates against dense all-token updates.

| Selected writes W | Write rate | Dense all-token ms | Sparse per-example ms | Measured speedup | Theoretical reduction | Max error vs zero-gated |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.003906 | 269.97 | 1.37 | 197.57x | 256x | 0.0 |
| 16 | 0.007812 | 264.84 | 2.62 | 101.28x | 128x | 0.0 |
| 32 | 0.015625 | 234.44 | 4.97 | 47.13x | 64x | 0.0 |
| 64 | 0.031250 | 237.39 | 12.06 | 19.68x | 32x | 0.0 |

Interpretation:

- Sparse update time increases with number of selected events, not context length, as expected.
- Measured speedups degrade as W grows, broadly tracking the theoretical `L/W` reduction but with Python/gather overhead.
- This strengthens the efficiency story beyond fixed-W=8: the implementation exhibits the expected scaling axis, while still remaining an update-only microbenchmark.

### EXP-004-run-021 — 2048-token larger eval sample

Purpose: address the adversarial verifier concern that 2048-token evidence used small evaluation samples. This reruns the clean visible-control marker-derived routed model at only the hardest length (`seq_len=2051`) with `eval_steps=16`, batch 8, i.e. 128 evaluated sequences / 512 query decisions after training.

Setup: visible-control selective-copy, routed-only, no type embeddings, marker-derived route calibration, 8 marker/payload events, 4 queries, train curriculum through 2051, eval only at 2051, T4 GPU, seed 60, 2000 steps.

| Seq len | Evaluated sequences | Query decisions | Routed query accuracy | Routed exact match | Write rate | Gate distractor | Gate fact | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2051 | 128 | 512 | 1.0000 | 1.0000 | 0.00390 | 0.0000 | 0.5000 | 256.37 |

Interpretation:

- The ideal 2048-token routed result survives a larger evaluation sample for seed 60.
- The model writes exactly the 8 payload events and no distractors across the evaluated examples.
- This strengthens, but does not completely settle, the 2048-token robustness claim; further seeds and larger samples would still be useful for a final publication table.

### EXP-004-run-022 — visible sparse full-forward benchmark

Purpose: move beyond isolated update microbenchmarks toward an end-to-end-ish sparse visible-control forward path. This benchmark includes token embedding/norm, selected key/value/query projections, recurrent memory updates, and output heads. It compares:

- dense all-token forward: projects/updates every non-query token;
- dense event-gated forward: loops over all tokens but gates only marker-derived payload events;
- sparse visible forward: derives per-example marker/payload/query positions from visible tokens, projects only selected marker/payload/query tokens, and updates only selected events.

Setup: T4 GPU, batch 32, `d_model=64`, `d_key=d_value=32`, 8 marker/payload events, 4 final queries, per-example event positions.

| Seq len | Write rate | Dense all full ms | Dense event-gated ms | Sparse visible full ms | Speedup vs dense all | Max logit error vs dense event |
|---:|---:|---:|---:|---:|---:|---:|
| 515 | 0.01553 | 247.61 | 277.39 | 5.85 | 42.29x | 0.0 |
| 1027 | 0.00779 | 528.67 | 540.47 | 6.88 | 76.82x | 0.0 |
| 2051 | 0.00390 | 1072.13 | 1093.60 | 7.34 | 146.12x | 0.0 |

Interpretation:

- The sparse visible-control path exactly matches dense event-gated logits while being far faster than the dense all-token recurrent path.
- This is stronger than the isolated update benchmark because it includes embeddings, selected projections, query reads, and output heads.
- It is still task-specific and uses visible event structure to skip distractors; it is not a generic LM layer benchmark. But it directly demonstrates that sparse routing decisions can translate into substantial forward-pass speedups in this controlled setting.

### EXP-004-run-023 — split key/value gate metric smoke

Purpose: address adversarial-verifier concern that `gate_on_fact` averaged key and value gates, making value-only routing appear as 0.5. The metric utility now also reports `gate_on_key` and `gate_on_value` separately, and the EXP-003/004 evaluation scripts include those fields in future outputs. This was a short smoke run, not a headline result.

Setup: visible-control selective-copy, routed-only, short 400-step run, lengths 67/131, T4 GPU.

Observed metrics include:

| Seq len | Exact match | Write rate | Gate key | Gate value | Gate fact | Gate distractor |
|---:|---:|---:|---:|---:|---:|---:|
| 67 | 1.0000 | 0.1213 | 0.0000 | 1.0000 | 0.5000 | 0.0027 |
| 131 | 1.0000 | 0.0658 | 0.0000 | 1.0000 | 0.5000 | 0.0056 |

Interpretation: the split metrics clarify that the intended calibrated policy writes VALUE/payload tokens only, not half of both key/value indiscriminately. `gate_on_fact=0.5` in older tables means `gate_on_key≈0` and `gate_on_value≈1` for ideal value-only routing.

### EXP-004-run-024 — headline 2048 table with split key/value gates

Purpose: rerun the hardest visible-control 2048 condition with both baseline and routed models after adding split gate metrics (`gate_on_key`, `gate_on_value`). This produces a cleaner headline table with a larger eval sample: 128 sequences / 512 query decisions at seq_len 2051.

Setup: visible-control selective-copy, no type embeddings, marker-derived route calibration, 8 marker/payload events, 4 final queries, train curriculum through 2051, eval only at 2051, T4 GPU, seed 60, 2000 steps, batch 8, eval_steps 16.

| Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Gate fact | Query acc/write |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | 1.0000 | 0.9980 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| Routed | 1.0000 | 1.0000 | 0.00390 | 0.0000 | 0.0000 | 1.0000 | 0.5000 | 256.37 |

Interpretation:

- Both models solve the 2051-token retrieval task exactly on the larger eval sample.
- The baseline writes every distractor, marker/key, and payload/value token.
- The routed model writes all payload/value tokens, no marker/key tokens, and no distractors, giving a clean near-minimal 8-write policy.
- This is the clearest headline comparison to date: equal exact retrieval, but ~256x fewer memory writes at 2051 tokens.

### Adversarial verifier re-audit response

The adversarial verifier re-audited the updated evidence and agreed the prior fixes materially strengthened the package: fixed offset/revalidation, split key/value gates, 2048 baseline+routed headline table, per-example sparse update, W-scaling, and task-specific sparse full-forward timing.

Remaining claim boundaries to enforce:

- Describe the method as **event-calibrated** or **visible-event calibrated**, not as raw self-supervised/LM-learned routing.
- Keep speed claims separated: write-count reduction, update-only speedup, and task-specific visible sparse forward speedup are different quantities.
- Avoid calling curriculum-trained/evaluated lengths true length extrapolation.
- Treat 2048 as strong controlled evidence but still improve paper-grade robustness with more samples/seeds.

Next experiment selected from the critique: held-out length generalization. Train visible-control marker routing only through ~1024 tokens, then evaluate at ~2048 tokens without including that length in the curriculum.

### EXP-004-run-026 — held-out 2048 length after training only to 1024

Purpose: address adversarial-verifier concern that the visible-control scaling results trained on the same lengths they evaluated. This mission trains baseline and routed models only up to `seq_len=1027` (`train_distractors=47/111/239/495/1007`) and evaluates both at the trained maximum length 1027 and a held-out longer length 2051 (`eval_distractors=2031`).

Setup: visible-control selective-copy, no type embeddings, marker-derived route calibration for routed, 8 marker/payload events, 4 final queries, T4 GPU, seed 63, 1600 steps, batch 8, eval_steps 8.

| Seq len | Split | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1027 | trained length | Baseline | 1.0000 | 1.0000 | 0.9961 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| 1027 | trained length | Routed | 1.0000 | 1.0000 | 0.00779 | 0.0000 | 0.0000 | 1.0000 | 128.37 |
| 2051 | held-out length | Baseline | 1.0000 | 1.0000 | 0.9980 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| 2051 | held-out length | Routed | 1.0000 | 1.0000 | 0.00390 | 0.0000 | 0.0000 | 1.0000 | 256.37 |

Interpretation:

- The visible-control marker-derived sparse route generalizes from a maximum trained length of ~1024 to a held-out ~2048 length.
- This is a stronger result than the previous curriculum-scaling runs: the longest context was not included during training.
- The route remains the ideal value-only policy at the held-out length: no key writes, no distractor writes, all payload/value writes.
- Caveat: the task is still synthetic and the visible-control/event rule is length-invariant, so this should be described as held-out length generalization in a controlled visible-event task, not natural-language extrapolation.

### EXP-004-run-027 — held-out 4096 visible-control pilot

Purpose: push held-out length generalization further. The routed visible-control model was trained only up to `seq_len=1027` and evaluated at trained length 1027 plus held-out lengths 2051 and 4099. This is a small routed-only pilot with batch 4 and eval_steps 4, so it should not be overclaimed.

Setup: visible-control selective-copy, no type embeddings, marker-derived route calibration, 8 marker/payload events, 4 final queries, train distractors 47/111/239/495/1007, eval distractors 1007/2031/4079, T4 GPU, seed 64, 1600 steps.

| Seq len | Split | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1027 | trained length | 1.0000 | 1.0000 | 0.00779 | 0.0000 | 0.0000 | 1.0000 | 128.37 |
| 2051 | held-out | 0.9844 | 0.9375 | 0.00390 | 0.0000 | 0.0000 | 1.0000 | 252.37 |
| 4099 | held-out | 1.0000 | 1.0000 | 0.00195 | 0.0000 | 0.0000 | 1.0000 | 512.37 |

Interpretation:

- The visible marker-derived route itself generalizes cleanly to 4099 tokens: it still writes all payload/value tokens and no key/distractor tokens.
- Retrieval is perfect at 1027 and 4099 in this small pilot, and slightly imperfect at 2051 (one sequence-level error out of 16, judging exact=0.9375), suggesting the memory/value mapping can still have occasional finite-sample/model-training failures even when routing is ideal.
- Because sample size is tiny and the 2051 result is not perfectly monotonic, this should be treated as a pilot. The safe conclusion is that **route sparsity extrapolates to 4096**, while retrieval accuracy needs larger-sample robustness before making a headline 4096 claim.

### EXP-004-run-028 — held-out 4096 larger eval sample

Purpose: strengthen the held-out 4096 pilot by increasing evaluation at the hardest length. The routed visible-control model was trained only up to `seq_len=1027` and evaluated at held-out `seq_len=4099` with 64 sequences / 256 query decisions.

Setup: visible-control selective-copy, no type embeddings, marker-derived route calibration, 8 marker/payload events, 4 final queries, train distractors 47/111/239/495/1007, eval distractors 4079, T4 GPU, seed 65, 1600 steps, batch 4, eval_steps 16.

| Seq len | Split | Evaluated sequences | Query decisions | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4099 | held-out | 64 | 256 | 1.0000 | 1.0000 | 0.00195 | 0.0000 | 0.0000 | 1.0000 | 512.37 |

Interpretation:

- The held-out 4096 result survives a larger evaluation sample for a new seed.
- The route remains exactly value-only: no key writes, no distractor writes, all payload/value writes.
- This strengthens the controlled length-generalization story: training only through ~1024 still yields exact retrieval and ideal sparse writes at ~4096 in this visible-event task.
- Caveat remains synthetic visible-event calibration; this is not evidence that raw LM objectives learn sparse write positions unaided.

### EXP-005-run-002 — control-token selective-copy, held-out 2048

Purpose: reduce the synthetic/oracle caveat of EXP-004 visible-control tasks by using explicit `STORE slot payload` and `QUERY slot` control-token syntax. The model receives only token IDs, no type embeddings; key/value/query roles and route labels are derived from visible control tokens. This is closer to standard selective-copy / instruction-style event structure than hidden token-type labels.

Implementation: added `experiments/exp_003_length_diagnostics/control_token_selective_copy.py`. Sequence format contains shuffled store triples plus distractors, followed by query pairs. The routed model is calibrated to write payload tokens following `STORE slot`, and the recurrent memory writes payload values under the previous slot key. Training uses lengths up to `seq_len=1039`; evaluation includes held-out `seq_len=2063`.

Setup: 8 slots/events, 4 final queries, train distractors 47/111/239/495/1007, eval distractors 1007/2031, T4 GPU, seed 66, 1600 steps, batch 8, eval_steps 8.

| Seq len | Split | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1039 | trained length | Baseline | 1.0000 | 1.0000 | 0.9962 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| 1039 | trained length | Routed | 1.0000 | 1.0000 | 0.00770 | 0.0000 | 0.0000 | 1.0000 | 129.88 |
| 2063 | held-out length | Baseline | 0.9961 | 0.9844 | 0.9981 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| 2063 | held-out length | Routed | 1.0000 | 1.0000 | 0.00388 | 0.0000 | 0.0000 | 1.0000 | 257.88 |

Interpretation:

- Sparse event-calibrated routing works in a more explicit control-token benchmark: `STORE` and `QUERY` tokens are visible in the input, and no token-type embeddings are supplied.
- The routed model keeps exact retrieval at the held-out ~2048 length with ~258x fewer writes than sequence length, while the always-update baseline has a small error in this seed/sample.
- The ideal value-only route is recovered from visible-token calibration: no key writes, no distractor writes, all payload writes.
- This is still synthetic/control-token retrieval, but is a better paper-facing benchmark than hidden type-label selective copy.

### EXP-005-run-003 — control-token selective-copy, held-out 4096

Purpose: test whether the more paper-facing control-token benchmark also generalizes to ~4096 tokens. Training remains capped at `seq_len=1039`; evaluation is held-out `seq_len=4111` with 64 sequences / 256 query decisions.

Setup: explicit `STORE slot payload` and `QUERY slot` tokens, no type embeddings, route labels derived from visible control-token pattern, 8 slots/events, 4 final queries, train distractors 47/111/239/495/1007, eval distractors 4079, T4 GPU, seed 67, 1600 steps, batch 4, eval_steps 16.

| Seq len | Split | Evaluated sequences | Query decisions | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4111 | held-out | 64 | 256 | 1.0000 | 1.0000 | 0.00195 | 0.0000 | 0.0000 | 1.0000 | 513.88 |

Interpretation:

- The control-token benchmark reproduces the ~4096 held-out result from EXP-004 without hidden type embeddings.
- The model writes only the 8 payload events in a 4111-token sequence, giving ~514x query-accuracy-per-write and exact retrieval in this sample.
- This strengthens the paper-facing claim: an event-calibrated recurrent memory can use visible `STORE`/`QUERY` structure to make memory writes scale with events rather than context length through held-out 4096-token contexts.
- Caveat remains: routing is still supervised/calibrated from the visible event pattern, not learned from raw LM loss alone.

### EXP-005-run-004 — control-token held-out 4096 robustness seeds

Purpose: strengthen the EXP-005 control-token held-out 4096 claim with additional seeds. Each seed trains only up to `seq_len=1039` and evaluates held-out `seq_len=4111` over 64 sequences / 256 query decisions.

Setup: explicit `STORE slot payload` and `QUERY slot` tokens, no type embeddings, route labels from visible control-token pattern, 8 slots/events, 4 queries, train distractors 47/111/239/495/1007, eval distractors 4079, T4 GPU, seeds 68 and 69, 1600 steps, batch 4, eval_steps 16.

| Seed | Seq len | Split | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 68 | 4111 | held-out | 1.0000 | 1.0000 | 0.00195 | 0.0000 | 0.0000 | 1.0000 | 513.88 |
| 69 | 4111 | held-out | 1.0000 | 1.0000 | 0.00195 | 0.0000 | 0.0000 | 1.0000 | 513.88 |

Combined with EXP-005-run-003 (seed 67), the control-token held-out 4096 result now has three successful routed seeds, each exact over 64 sequences / 256 query decisions, with value-only sparse writes.

Interpretation:

- The paper-facing control-token benchmark is robust across seeds 67/68/69 at held-out ~4096 after training only to ~1024.
- Sparse writes remain exactly aligned with payload events in all seeds: no distractor/key writes and all payload writes.
- This is now strong controlled evidence that event-calibrated recurrent memory can decouple memory writes from sequence length on explicit STORE/QUERY retrieval tasks.
- Caveat remains: the route is calibrated/supervised from visible event structure; raw task-loss-only routing is still not solved.

### EXP-005-run-006 — control-token sparse full-forward benchmark

Purpose: convert EXP-005 control-token sparse route decisions into task-specific wall-clock compute savings, analogous to EXP-004-run-022 but using explicit `STORE`/`QUERY` tokens and no hidden type embeddings.

Implementation: added `experiments/exp_003_length_diagnostics/control_token_sparse_forward_benchmark.py`. The benchmark compares:

- `dense_all_full`: recurrent loop projects and updates at every non-query token;
- `dense_event_full`: recurrent loop scans all tokens but writes only visible payload events;
- `sparse_control_full`: computes embeddings for all tokens, but runs key/value/query projections and memory updates only at selected visible `STORE slot payload` / `QUERY slot` positions.

Setup: T4 GPU, batch 32, 8 slots/events, 4 queries, distractors 1007/2031/4079, sequence lengths 1039/2063/4111, warmup 5, iters 20, seed 70.

| Seq len | Dense all full ms | Dense event full ms | Sparse control full ms | Speedup vs dense all | Speedup vs dense event | Write rate | Logit error vs dense event |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1039 | 517.46 | 548.59 | 10.22 | 50.63x | 53.68x | 0.00770 | 0.0 |
| 2063 | 1052.52 | 1076.35 | 10.67 | 98.62x | 100.86x | 0.00388 | 0.0 |
| 4111 | 2089.76 | 2152.37 | 12.69 | 164.70x | 169.63x | 0.00195 | 0.0 |

Interpretation:

- For the control-token benchmark, sparse selected-event execution exactly matches dense event-gated logits (`max_logit_error=0.0`) while giving large task-specific full-forward speedups.
- Speedup increases with context length because selected event/query count is fixed while dense recurrent scanning scales with sequence length.
- This is stronger compute evidence than update-only microbenchmarks, but still task-specific: it exploits visible STORE/QUERY positions and does not prove a generic LM layer speedup.

### EXP-005-run-008 — control-token variable-query held-out 2048

Purpose: harden the EXP-005 layout assumption that all queries appear at the end. This variant keeps explicit `STORE slot payload` and `QUERY slot` tokens with no type embeddings, but places 25-75% of distractors after the query block. Query positions are therefore not fixed at the final tokens. The first attempt (EXP-005-run-007) exposed a batching bug: variable per-example query time steps caused a mismatch between collected query logits and targets. The generator was patched to use one post-query distractor count per batch so query steps remain aligned in the current batched recurrent implementation.

Implementation: added `experiments/exp_003_length_diagnostics/control_token_variable_query.py`.

Setup: train max `seq_len=1039`, evaluate held-out `seq_len=2063`, 8 STORE events, 4 QUERY pairs, 25-75% post-query distractors, T4 GPU, seed 71, 1600 steps, batch 8, eval_steps 8.

| Seq len | Split | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1039 | trained length | Baseline | 1.0000 | 1.0000 | 0.9962 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| 1039 | trained length | Routed | 1.0000 | 1.0000 | 0.00770 | 0.0000 | 0.0000 | 1.0000 | 129.88 |
| 2063 | held-out length | Baseline | 1.0000 | 1.0000 | 0.9981 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| 2063 | held-out length | Routed | 1.0000 | 1.0000 | 0.00388 | 0.0000 | 0.0000 | 1.0000 | 257.88 |

Interpretation:

- The control-token sparse memory result is not dependent on queries being the final tokens: it remains exact when substantial distractor mass follows the query block.
- The route remains ideal value-only despite changed query position: no distractor/key writes and all payload writes.
- This strengthens the layout robustness story, but the current implementation still aligns query positions across the batch. A future benchmark should support fully per-example variable query locations and/or interleaved queries.

### Adversarial verifier audit after EXP-005 manuscript draft

A second adversarial verifier audited the latest EXP-005 evidence and manuscript framing. Summary:

Paper-safe claims:

- EXP-005 STORE/QUERY results are safe only as synthetic/control-token evidence with explicit syntax, disjoint token ranges, calibrated route supervision, and hard-thresholded gates.
- The reported exact retrieval and value-only writes are safe for the stated eval samples: held-out 2063 (EXP-005-run-002), held-out 4111 seeds 67/68/69 (EXP-005-run-003/004), and variable-query-block nonfinal 2063 (EXP-005-run-008).
- EXP-005-run-006 supports a task-specific sparse execution path versus dense event-gated implementation, not generic LM acceleration.

Unsafe or overstated wording to avoid:

- “Token IDs only” can mislead because the recurrent implementation still hard-codes a visible parser (`masks`) for STORE/payload/QUERY roles.
- Disjoint payload/distractor ID ranges mean the router may learn payload-vocabulary membership rather than contextual role.
- EXP-005-run-008 does not prove fully per-example/interleaved query robustness.
- Sparse-forward speedups use oracle visible positions, omit learned-router overhead in the sparse path, compare Python loops, and are correctness-equivalent only to dense event-gated logits, not dense-all logits.

Bugs/loopholes:

- `ControlTokenMemory.forward` assumes batch-aligned query positions; unaligned per-example query times misalign logits and targets. EXP-005-run-008 worked around this rather than fixing the base model.
- `sparse_control_forward` assumes all writes precede all queries and equal event/query counts across examples; it is not valid for interleaved store/query layouts.
- “Recovered ideal route” should be phrased as “after threshold under calibrated supervision.”

Verifier's highest-value next experiment:

- Remove the disjoint-vocabulary shortcut by allowing payload/value tokens to appear as distractors, require the route to be determined by context, and support per-example/interleaved query times. Compare oracle/dense-event, calibrated router, and task+write-only router. This directly tests whether the route is learning contextual event role rather than token-ID membership.

### Adversarial verifier-3 broad audit: architectural transfer risks

A third adversarial verifier performed a broader critique of the sparse-routing argument, especially transfer to FG2-GDN/KDA/Transformer-like architectures.

Main critique:

- Current evidence is narrower than the architectural rhetoric. EXP-005 shows a simplified delta associative memory works on explicit synthetic STORE/QUERY streams under calibrated route supervision, not an official FG2-GDN/KDA or Transformer-block implementation.
- The route remains parser/oracle-like: `masks()` derives key/value/query roles from token IDs and local syntax; `target_from_visible()` supervises payload writes; sparse execution uses visible positions. Disjoint payload/distractor ID ranges may let the router solve token-vocabulary membership rather than contextual write-worthiness.
- Sparse speedups are task-specific: Python-loop dense scans versus an oracle-position sparse path. They omit router selection overhead, production kernels, MLP/attention/LM-head costs, and official layer integration. Correctness equivalence is only versus dense event-gated computation.
- Evaluation remains small and clean: 8 events, fixed query count, unique slots, no overwrites, no payload-as-distractor ambiguity, no noisy controls, mostly final query blocks, and limited sample sizes.
- Baselines are incomplete: no official FG2-GDN/KDA baseline, no Transformer/linear-attention baseline, no random-W/payload-vocab classifier ablation in EXP-005, and no matched-FLOP learned-router baseline.

Safe falsifiable claim after audit:

> In synthetic explicit event streams, under calibrated visible-route supervision, sparse selected-event delta updates can preserve retrieval while reducing recurrent update work.

Claims not yet supported:

> A general architectural improvement for full FG2-GDN/KDA/Transformers; generic long-context LM acceleration; raw learned sparse routing from task/LM loss alone.

Top next experiments from the verifier:

1. Contextual-role anti-leak benchmark: overlapping payload/distractor vocabulary, decoy control contexts, overwrites, fully per-example/interleaved queries, and baselines including oracle parser, calibrated router, student router, task+write-only, random-W, and payload-vocab classifier.
2. Real transfer/integration: sparse gate inside a minimal faithful KDA/GDN/FG2-GDN-style layer or Transformer/linear-attention hybrid toy model, with end-to-end accuracy and latency/FLOPs including router/projections.
3. Paper-grade scaling/falsification: sweep length, event count, layouts, batch sizes, and vocab overlap with confidence intervals and failure counts.

### EXP-006-run-001 — textlike contextual anti-leak pilot

Purpose: directly respond to adversarial critiques that EXP-005 may exploit disjoint payload/distractor token ranges. EXP-006 introduces a textlike syntax `REMEMBER slot IS value` and `WHAT slot`, with value tokens also appearing as distractors. The router is contextual (`prev_h + current_h`) so it can distinguish a value token after `IS` from the same token used as filler. This is a fast pilot, not paper-grade robustness.

Implementation: extended `experiments/exp_003_length_diagnostics/textlike_memory_probe.py` with `--value-distractor-frac` and `--contextual-router`.

Setup: calibrated vs task+write-only routed models; 25% of distractors drawn from value-token range; train distractors 47/111/239/495 (max seq_len 535); eval train-max 535 and held-out 1047; 8 facts, 4 queries; T4 GPU; seed 72; 600 steps; batch 8; eval_steps 4.

| Eval seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 535 | Calibrated contextual | 1.0000 | 1.0000 | 0.03995 | 0.02597 | 0.0000 | 1.0000 | 25.03 |
| 1047 | Calibrated contextual | 1.0000 | 1.0000 | 0.02059 | 0.01321 | 0.0000 | 1.0000 | 48.56 |
| 535 | Task+write only | 0.6328 | 0.1875 | 0.06121 | 0.03859 | 1.0000 | 0.6094 | 10.34 |
| 1047 | Task+write only | 0.5625 | 0.09375 | 0.03107 | 0.01938 | 1.0000 | 0.5781 | 18.10 |

Interpretation:

- Positive: contextual calibrated routing still achieves exact retrieval when value tokens also appear as distractors, so the result is not solely payload-vocabulary membership.
- The route is less clean than EXP-005: nonzero distractor writes remain because some value-range distractors pass the contextual threshold. At held-out 1047 the write rate is 0.02059 vs the ideal 8/1047=0.00764, roughly 2.7x above minimal but still ~49x query-accuracy-per-write.
- Task+write-only routing fails badly in the anti-leak setting, reinforcing that calibration/teacher routing is still doing the key work.
- Caveat: this is a short pilot with small eval sample and only held-out ~1k length, but it directly attacks the biggest leakage concern. Next should tune threshold/calibration or train longer, then scale to 2k/4k and add decoy/interleaved layouts.

### EXP-006-run-002 — contextual anti-leak threshold pilot

Purpose: test whether the non-minimal write rate in EXP-006-run-001 can be improved by a simple hard-threshold sweep in the contextual anti-leak setting. This is a fast pilot: value tokens appear as 25% of distractors, contextual router sees previous+current embedding, trained only to max seq_len 535, evaluated held-out seq_len 1047.

Setup: calibrated routed model only; seed 73; 600 steps; batch 8; eval_steps 4; eval thresholds 0.1/0.2/0.3/0.4/0.5.

Held-out 1047 threshold sweep:

| Threshold | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.9531 | 0.8125 | 0.02627 | 0.01899 | 0.0000 | 1.0000 | 36.29 |
| 0.2 | 0.9531 | 0.8125 | 0.02397 | 0.01664 | 0.0000 | 1.0000 | 39.77 |
| 0.3 | 0.9531 | 0.8125 | 0.02274 | 0.01540 | 0.0000 | 1.0000 | 41.91 |
| 0.4 | 0.9531 | 0.8125 | 0.02265 | 0.01531 | 0.0000 | 1.0000 | 42.07 |
| 0.5 | 0.9531 | 0.8125 | 0.02245 | 0.01509 | 0.0000 | 1.0000 | 42.46 |

Interpretation:

- Simple threshold tuning reduces distractor writes only slightly and does not recover exact retrieval for this seed.
- Unlike EXP-006-run-001, this seed undertrained or converged less well: query accuracy is ~0.953 at held-out 1047 even while gate_on_value remains 1.0.
- The harder anti-leak setting is sensitive under 600-step pilots. It likely needs either longer training, stronger route supervision, better contextual features, or a cleaner teacher/student setup before scaling.
- This is a useful negative/mixed result: the anti-leak benchmark is doing its job by exposing a real weakness hidden by EXP-005.

### EXP-006-run-003 — contextual anti-leak stronger calibration pilot

Purpose: test whether the contextual anti-leak setting can recover near-minimal routing with stronger calibration rather than simple threshold tuning. This directly addresses the verifier critique that EXP-005 could exploit disjoint payload/distractor token ranges.

Setup: textlike `REMEMBER slot IS value` / `WHAT slot` probe; 25% of distractors sampled from the value-token range; contextual router sees previous+current embeddings; calibrated routed model only; train distractors 47/111/239/495 (max seq_len 535); held-out eval distractors 1007 (seq_len 1047); T4 GPU; seed 74; 900 steps; batch 8; eval_steps 4; lambda_write 0.08; route_supervision 0.2; thresholds 0.1/0.2/0.3/0.4/0.5/0.7.

| Threshold | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |
| 0.2 | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |
| 0.3 | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |
| 0.4 | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |
| 0.5 | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |
| 0.7 | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |

Interpretation:

- Strong positive anti-leak pilot: with value tokens also present as distractors, the contextual calibrated router recovers the ideal value-only route and exact held-out retrieval.
- The write rate equals the ideal 8/1047 ≈ 0.00764: no key writes, no distractor writes, all value writes.
- The result is threshold-stable from 0.1 to 0.7, suggesting a clean separation between contextual value events and distractor appearances for this seed/config.
- This partially closes the EXP-005 payload-vocabulary leakage critique at ~1k context, but it remains a small pilot. To become the new headline, it needs multi-seed/larger-eval validation and scaling to ~2k/~4k with decoys/interleaved queries.

### EXP-006-run-005 — anti-leak stronger calibration robustness retry

Purpose: robustness check for the stronger EXP-006 anti-leak calibration from run-003. EXP-006-run-004 failed due to Colab session loss; run-005 retried two additional seeds.

Setup: textlike `REMEMBER slot IS value` / `WHAT slot`; 25% value-token distractors; contextual router (previous+current embeddings); calibrated routed model only; train distractors 47/111/239/495; held-out eval seq_len 1047; T4 GPU; seeds 75 and 76; 900 steps; batch 8; eval_steps 8; lambda_write 0.08; route_supervision 0.2; threshold 0.1.

| Seed | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 75 | 1.0000 | 1.0000 | 0.01497 | 0.00747 | 0.0000 | 1.0000 | 66.81 |
| 76 | 0.9609 | 0.8438 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 125.76 |

Interpretation:

- Mixed robustness: seed 75 preserves exact retrieval but writes extra value-range distractors; seed 76 recovers ideal write rate but has retrieval errors.
- Combined with seed 74 (EXP-006-run-003 exact and ideal), the anti-leak stronger calibration is promising but not robust enough for a headline.
- This is a crucial result for LLM-community credibility: the harder contextual-role benchmark exposes the real bottleneck, which is not sparse execution but stable contextual route learning and memory training under overlapping vocabularies.
- Next should prioritize route-learning improvements (teacher-student/contextual encoder/better training objective) and a minimal Transformer/KDA-style integration, not just more same-config seeds.

### EXP-007-run-001 — mini SparseKDA Transformer bridge pilot

Purpose: first bridge from standalone delta memory to a Transformer/KDA-style block. EXP-007 uses token embeddings, LayerNorm, residual stream, KDA-like recurrent memory mixer with alpha/beta gates, contextual sparse write gate, MLP block, and query head. The task is anti-leak textlike retrieval with 25% value-token distractors.

Implementation: added `experiments/exp_007_sparse_kda_transformer/train_eval.py`.

Setup: one KDA-style residual block, d_model 128, d_key/d_value 64, train distractors 47/111/239, eval distractors 239/495, value_distractor_frac 0.25, T4 GPU, seed 82, 500 steps, batch 8, eval_steps 4. Models: dense_kda, calibrated_sparse, task_write.

| Eval seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 279 | dense_kda | 1.0000 | 1.0000 | 0.3709 | 0.3640 | 0.1964 | 0.9544 | 2.70 |
| 279 | calibrated_sparse | 1.0000 | 1.0000 | 0.02867 | 0.0000 | 0.0000 | 1.0000 | 34.88 |
| 279 | task_write | 0.0156 | 0.0000 | 0.00370 | 0.0040 | 0.0000 | 0.0000 | 4.23 |
| 535 | dense_kda | 1.0000 | 1.0000 | 0.3916 | 0.3890 | 0.1964 | 0.9509 | 2.55 |
| 535 | calibrated_sparse | 1.0000 | 1.0000 | 0.01501 | 0.00006 | 0.0000 | 1.0000 | 66.61 |
| 535 | task_write | 0.0156 | 0.0000 | 0.00438 | 0.0046 | 0.0000 | 0.0000 | 3.57 |

Interpretation:

- This is the first positive Transformer/KDA-style bridge result: calibrated sparse gating works inside a residual+MLP KDA-like token-mixer block, not just the standalone delta-memory model.
- The calibrated sparse block matches dense KDA retrieval at both evaluated lengths while reducing write rate from ~0.39 to ~0.015 at seq_len535.
- Task+write-only again fails, reinforcing that the key unsolved problem is route learning/calibration rather than sparse execution feasibility.
- Caveat: this is a short, small-length pilot (held-out 535 only), not yet the LLM-community headline. Next needed: held-out 1047/2063, multiple seeds, richer decoys/interleaving, and fair speed accounting.

### EXP-006-run-006 — anti-leak noncontextual router baseline

Purpose: test whether EXP-006 contextual anti-leak success can be reproduced by a router that sees only the current token embedding. This checks whether context is necessary when value tokens also appear as distractors.

Setup: same stronger calibration as EXP-006-run-003, but without `--contextual-router`; 25% value-token distractors; train distractors 47/111/239/495; held-out eval seq_len 1047; T4 GPU; seed 74; 900 steps; batch 8; eval_steps 8; lambda_write 0.08; route_supervision 0.2; threshold 0.1.

| Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calibrated noncontextual | 0.0234 | 0.0000 | 0.2267 | 0.2240 | 0.0000 | 0.9082 | 0.10 |

Interpretation:

- Strong negative baseline: current-token-only routing fails catastrophically in the anti-leak setting.
- It writes many value-range distractors and still misses some true values, showing that payload-token identity is insufficient once value tokens also appear as distractors.
- This supports the key anti-leak claim from EXP-006-run-003: contextual features are necessary for sparse event routing under overlapping value/distractor vocabularies.
- This is a useful LLM-community argument: a sparse write gate should be derived from contextual residual-stream features, not only token identity.

### EXP-007-run-002 — SparseKDA bridge held-out 1047 scale pilot

Purpose: scale the first Transformer/KDA-style bridge beyond the short EXP-007-run-001 pilot. This keeps the residual+norm+KDA-like alpha/beta memory mixer+MLP block and evaluates held-out seq_len1047 after training only through seq_len535.

Setup: one KDA-style residual block, d_model 128, d_key/d_value 64, train distractors 47/111/239/495, eval distractors 495/1007, value_distractor_frac 0.25, T4 GPU, seed 83, 900 steps, batch 8, eval_steps 8. Models: dense_kda and calibrated_sparse.

| Eval seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 535 | dense_kda | 1.0000 | 1.0000 | 0.3160 | 0.3132 | 0.0047 | 0.9643 | 3.16 |
| 535 | calibrated_sparse | 1.0000 | 1.0000 | 0.01495 | 0.0000 | 0.0000 | 1.0000 | 66.87 |
| 1047 | dense_kda | 1.0000 | 1.0000 | 0.3210 | 0.3197 | 0.0047 | 0.9634 | 3.12 |
| 1047 | calibrated_sparse | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |

Interpretation:

- Stronger bridge result: calibrated sparse KDA-style block matches dense KDA exact retrieval at held-out seq_len1047 while writing only the 8 true values.
- The sparse block reaches the ideal write rate 8/1047 = 0.00764 with no key or distractor writes, despite 25% value-token distractors.
- Dense KDA solves retrieval but continues writing a large fraction of distractors (~0.32 write rate), supporting the conditional-memory-compute claim inside a Transformer-like residual token mixer.
- Still needed for LLM-community headline: 2k/4k scaling, multiple seeds, decoys/interleaving, fair sparse execution timing including router/projection overhead, and external-style benchmarks.

### EXP-007-run-003 — SparseKDA bridge held-out 2071 pilot

Purpose: scale the Transformer/KDA-style bridge to ~2k context. This trains the one-block residual+MLP KDA-like model through seq_len1047 and evaluates held-out seq_len2071 under the anti-leak condition where 25% of distractors are value-token IDs.

Setup: one KDA-style residual block, d_model 128, d_key/d_value 64, train distractors 47/111/239/495/1007, eval distractors 1007/2031, value_distractor_frac 0.25, T4 GPU, seed 84, 1200 steps, batch 8, eval_steps 6. Models: dense_kda and calibrated_sparse.

| Eval seq len | Model | Query accuracy | Exact match | Write rate | Gate distractor | Gate key | Gate value | Query acc/write |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1047 | dense_kda | 1.0000 | 1.0000 | 0.3043 | 0.3021 | 0.0754 | 0.9713 | 3.29 |
| 1047 | calibrated_sparse | 1.0000 | 1.0000 | 0.00764 | 0.0000 | 0.0000 | 1.0000 | 130.88 |
| 2071 | dense_kda | 1.0000 | 1.0000 | 0.3037 | 0.3025 | 0.0754 | 0.9724 | 3.29 |
| 2071 | calibrated_sparse | 1.0000 | 1.0000 | 0.00386 | 0.0000 | 0.0000 | 1.0000 | 258.87 |

Interpretation:

- This is now a strong bridge result at ~2k: the calibrated sparse KDA-style residual token mixer matches dense KDA exact retrieval while writing only the 8 true values.
- The write rate equals the ideal 8/2071 ≈ 0.00386; dense KDA writes ~30% of tokens.
- This supports the LLM-community framing: sparse event gating can be expressed as a thresholdable learned gate inside a Transformer-like KDA/GDN token mixer, not only as an external standalone router.
- Remaining caveats: route supervision is still calibrated; task+write-only failed in the shorter pilot; this is one seed and still lacks decoys/interleaving/fair learned-route sparse timing.

### EXP-007 implementation update — decoys, payload-classifier baseline, alpha ablation, sparse-forward benchmark scaffold

While Colab GPU allocation was blocked by `TooManyAssignmentsError / Precondition Failed`, EXP-007 was hardened for the next GPU missions:

- Added `payload_classifier` baseline to `experiments/exp_007_sparse_kda_transformer/train_eval.py`: writes every value-vocabulary token regardless of context. This tests whether sparse routing is just payload-token membership rather than contextual event recognition.
- Added `--decoy-count` with decoy forms `MENTION slot IS value` and `REMEMBER slot MAYBE value`; these should not be treated as true writes. True route supervision still requires full `REMEMBER slot IS value`.
- Added `--alpha-mode learned|identity` to isolate sparse write gating from retention/forgetting effects.
- Added `experiments/exp_007_sparse_kda_transformer/sparse_forward_benchmark.py`, a task-specific EXP-007 sparse query-logit benchmark comparing dense all-token updates, dense event-gated updates, and a sparse event path. It is explicitly not a generic LM speed claim.
- Added `tests/test_exp007_decoys.py` for the full-pattern value mask and generator decoy sequence length. Local validation passes (`py_compile`, unit discovery), though most torch tests are skipped in the local non-torch environment.

Pending GPU validation: EXP-007-run-008 decoy anti-leak mission is created but failed only because the Colab session was unavailable.

### EXP-007 pending mission — sparse-forward timing with decoys

Created `EXP-007-run-009` to measure the new EXP-007 sparse-forward benchmark once Colab GPU access returns. The mission runs `experiments.exp_007_sparse_kda_transformer.sparse_forward_benchmark` with decoys and value-token distractors, comparing dense all-token updates, dense event-gated updates, and sparse event/query execution. It uses `--alpha-mode identity` so the sparse path can exactly match dense event-gated semantics without approximating retention decay on skipped non-event timesteps.

This will provide architecture-bridge speed evidence closer to the SparseKDA block than the earlier EXP-005 control-token benchmark, but the intended claim remains task-specific query-logit speedup, not generic LM inference acceleration.

### EXP-007 sparse-forward scaffold review fix

Codex review found a correctness issue in the EXP-007 sparse-forward benchmark before GPU execution: the sparse path originally gathered key positions from the broad `is_key` mask, which also includes `REMEMBER slot MAYBE value` decoy slots. With decoys enabled, that could misalign `key_pos` and `val_pos` and break exactness. Fixed `sparse_forward_benchmark.py` so sparse true-write keys are derived from the full true value event positions (`key_pos = val_pos - 2`). The benchmark now rejects learned-alpha mode for exact comparisons; `--alpha-mode identity` is required because learned alpha would decay memory on skipped non-event timesteps in the dense reference.

Codex also noted that `payload_classifier` is best described as a payload-only **gate** baseline, not a fully no-context model, because the memory update parser still uses contextual `is_value`/pending-key semantics. Documentation/claims should use that wording.

### EXP-007 implementation update — overwrite events

Added `--overwrite-count` to `experiments/exp_007_sparse_kda_transformer/train_eval.py`. Overwrites are true `REMEMBER slot IS value` events inserted after the shuffled prefix and before queries, and query targets use the latest value per slot. This moves EXP-007 beyond static retrieval toward mutable recurrent memory semantics, closer to the intended KDA/GDN memory-update story. Added a torch-gated unit test for sequence length and route-target counts with overwrites.

Created queued mission `EXP-007-run-011` for decoys plus overwrites once Colab GPU access returns.

### EXP-007 overwrite review and interleaved-query fix

Codex review of the overwrite extension found that `EXP-007-run-011` is scientifically valid only as a final-state overwrite pilot: all queries occur after all overwrites, so it does not test time-correct mutable memory. It also noted that true writes are `num_slots + overwrite_count` (12 for run-011), so ideal write rates must be reported with that numerator.

Implemented `--query-after-overwrites` in `train_eval.py`: each overwrite can now be immediately followed by a query to the overwritten slot, then the usual final random-slot queries are appended. The model query head now uses `Config.total_queries` rather than `num_queries` for reshape/targets. Created `EXP-007-run-012` as the improved interleaved overwrite-query anti-leak mission. This is the preferred overwrite benchmark over run-011 once GPU access returns.

### EXP-007-run-012 — blocked before execution

Attempted to execute the preferred interleaved overwrite-query anti-leak mission after retrying `colab new -s research_worker --gpu T4`. Colab still returned `TooManyAssignmentsError / Precondition Failed`; `scripts/run_gpu_mission_colab.py` then failed because session `research_worker` was not found. This is an external allocation blocker only; no GPU computation or scientific result was produced.

### EXP-007 implementation update — oracle and random-writer controls

Added two EXP-007 control modes to `train_eval.py`:

- `oracle_event`: writes exactly true `REMEMBER slot IS value` events, including true overwrites. This is the upper-bound sparse route/control.
- `random_writer`: writes a random non-query subset with the same expected count as the ideal event route (`num_slots + overwrite_count`). This is a capacity-matched negative control.

Created `EXP-007-run-013`, the preferred interleaved overwrite-query anti-leak mission with dense, oracle, calibrated sparse, random writer, payload-only gate, payload-no-context, and task+write baselines. This addresses the Codex review critique that run-011/012 lacked oracle and random-W controls.

### EXP-007-run-013 — interleaved overwrite-query anti-leak controls, first GPU run after L4 recovery

Status: executed successfully on Colab L4 after fixing the runner to use file-based Colab exec. This confirms the Colab GPU path is healthy again for L4 (`research_worker_l4`).

Setup: dense_kda, oracle_event, calibrated_sparse, random_writer, payload_classifier, payload_no_context, task_write; decoy_count 8; overwrite_count 4; query_after_overwrites; value_distractor_frac 0.25; train distractors 47/111/239; eval distractors 239/495; seed 91; 1000 steps; batch 8; eval_steps 4.

Result summary:

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 335 | dense_kda | 0.9258 | 0.4375 | 0.2829 | 0.2737 | 0.0001 | 0.9871 |
| 335 | oracle_event | 0.9258 | 0.4375 | 0.03582 | 0.0000 | 0.0000 | 1.0000 |
| 335 | calibrated_sparse | 0.9258 | 0.4375 | 0.04860 | 0.0141 | 0.0000 | 1.0000 |
| 335 | random_writer | 0.0273 | 0.0000 | 0.01800 | 0.0178 | 0.0234 | 0.0286 |
| 335 | payload_classifier | 0.9258 | 0.4375 | 0.2412 | 0.2271 | 0.0000 | 1.0000 |
| 335 | payload_no_context | 0.4922 | 0.0000 | 0.2412 | 0.2271 | 0.0000 | 1.0000 |
| 335 | task_write | 0.0273 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 591 | dense_kda | 0.9258 | 0.5312 | 0.2913 | 0.2868 | 0.0001 | 0.9871 |
| 591 | oracle_event | 0.9258 | 0.5312 | 0.02030 | 0.0000 | 0.0000 | 1.0000 |
| 591 | calibrated_sparse | 0.9258 | 0.5312 | 0.02623 | 0.0063 | 0.0000 | 1.0000 |
| 591 | random_writer | 0.0430 | 0.0000 | 0.02184 | 0.0217 | 0.0260 | 0.0391 |
| 591 | payload_classifier | 0.9258 | 0.5312 | 0.2438 | 0.2363 | 0.0000 | 1.0000 |
| 591 | payload_no_context | 0.4961 | 0.0000 | 0.2438 | 0.2363 | 0.0000 | 1.0000 |
| 591 | task_write | 0.0117 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Interpretation:

- Positive compute/routing evidence: oracle_event and calibrated_sparse match dense_kda query accuracy/exact match while using far fewer writes. At seq_len591, oracle writes the ideal 12/591 = 0.0203 and calibrated_sparse writes 0.0262, versus dense 0.2913 and payload classifier 0.2438.
- Strong negative controls: random_writer and task_write fail; strict payload_no_context fails exact match and only reaches ~0.49 query accuracy despite many writes. This supports the need for contextual memory-key binding, not just value-token membership.
- Important caveat: exact match is only 0.44/0.53 for all context-aware successful variants, so this is not a solved benchmark. It indicates the interleaved overwrite setting is substantially harder than previous EXP-007 static retrieval.
- Important code caveat discovered after run: immediate overwrite-query labels were generated from final overwrite state before sequence construction, so if the same slot was overwritten multiple times, earlier immediate queries could receive a future value. This only affects repeated-slot overwrite cases, but makes run-013 unsuitable as the final interleaved-overwrite claim. The target generator was fixed to update labels online during sequence construction, and `EXP-007-run-014` was created as the preferred rerun.

### EXP-007-run-016 — route-combine ablation on corrected interleaved overwrite task

Purpose: compare beta-only thresholding, router-only thresholding, and router×beta under the same learned-alpha KDA-style block on the corrected decoy/overwrite/interleaved-query task. This directly tests whether sparse execution should threshold the native KDA beta write-strength gate alone, an added contextual router alone, or their product.

Setup: Colab A100, calibrated_sparse only, seed 94, 300 steps, batch 8, eval_steps 3, train distractors 47/111/239, eval distractors 239/495, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, learned alpha, hard_threshold 0.1.

| Route combine | Eval seq len | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|
| beta_only | 335 | 1.0000 | 1.0000 | 0.2863 | 0.2770 | 0.0000 | 1.0000 |
| beta_only | 591 | 0.9896 | 0.9167 | 0.3058 | 0.3019 | 0.0000 | 1.0000 |
| router_only | 335 | 1.0000 | 1.0000 | 0.0461 | 0.0114 | 0.0000 | 1.0000 |
| router_only | 591 | 1.0000 | 1.0000 | 0.0264 | 0.0064 | 0.0000 | 1.0000 |
| router_beta | 335 | 1.0000 | 1.0000 | 0.0461 | 0.0114 | 0.0000 | 1.0000 |
| router_beta | 591 | 1.0000 | 1.0000 | 0.0264 | 0.0064 | 0.0000 | 1.0000 |

Interpretation:

- Beta-only thresholding is not enough: it writes roughly dense-like fractions of distractors (~0.28-0.31 write rate) and slightly degrades held-out exact match at seq_len591.
- Router-only and router×beta are tied in this short run: both solve the corrected interleaved overwrite task exactly at seq_len335/591 while writing ~0.0264 at 591, close to the ideal 12/591 = 0.0203.
- This supports using a contextual route score for thresholdable sparse execution; native beta alone behaves more like a dense write-strength gate than a sparse event detector in this setting.
- Caveat: this is a short seed-94 ablation with calibrated supervision. It should be followed by controls using the now-preferred router_only mode and, if promising, multi-seed robustness.

### EXP-007-run-017 — corrected interleaved overwrite controls with preferred router-only gate

Purpose: rerun the corrected online-target interleaved overwrite-query benchmark with a compact but complete control table, using the preferred `router_only` sparse gate found in EXP-007-run-016.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 95, 300 steps, batch 8, eval_steps 3, train distractors 47/111/239, eval distractors 239/495, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, so ideal write rates are 12/335 = 0.03582 and 12/591 = 0.02030.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 335 | dense_kda | 1.0000 | 1.0000 | 0.3727 | 0.3751 | 0.0005 | 0.9336 |
| 335 | oracle_event | 1.0000 | 1.0000 | 0.03582 | 0.0000 | 0.0000 | 1.0000 |
| 335 | calibrated_sparse | 1.0000 | 1.0000 | 0.04888 | 0.0144 | 0.0000 | 1.0000 |
| 335 | random_writer | 0.0208 | 0.0000 | 0.02102 | 0.0219 | 0.0243 | 0.0104 |
| 335 | payload_classifier | 1.0000 | 1.0000 | 0.2404 | 0.2262 | 0.0000 | 1.0000 |
| 335 | payload_no_context | 0.5625 | 0.0000 | 0.2404 | 0.2262 | 0.0000 | 1.0000 |
| 335 | task_write | 0.0260 | 0.0000 | 0.00037 | 0.0004 | 0.0000 | 0.0000 |
| 591 | dense_kda | 0.9792 | 0.8333 | 0.4053 | 0.4084 | 0.0005 | 0.9378 |
| 591 | oracle_event | 1.0000 | 1.0000 | 0.02030 | 0.0000 | 0.0000 | 1.0000 |
| 591 | calibrated_sparse | 1.0000 | 1.0000 | 0.02658 | 0.0066 | 0.0000 | 1.0000 |
| 591 | random_writer | 0.0104 | 0.0000 | 0.02164 | 0.0216 | 0.0208 | 0.0382 |
| 591 | payload_classifier | 1.0000 | 1.0000 | 0.2432 | 0.2356 | 0.0000 | 1.0000 |
| 591 | payload_no_context | 0.5677 | 0.0000 | 0.2432 | 0.2356 | 0.0000 | 1.0000 |
| 591 | task_write | 0.0104 | 0.0000 | 0.00120 | 0.0013 | 0.0000 | 0.0000 |

Interpretation:

- This is the strongest corrected overwrite/decoy bridge result so far. Calibrated sparse with router-only gating exactly matches or exceeds dense KDA and oracle_event on query accuracy/exact match while using far fewer writes.
- At seq_len591, calibrated_sparse exact=1.0 with write_rate 0.0266, close to ideal 0.0203, while dense_kda writes 0.4053 and is only exact=0.8333 in this short run.
- Random_writer, task_write, and payload_no_context fail, supporting that sparse success is not random capacity or raw value-token membership. Payload_classifier solves but overwrites value-token distractors heavily (~0.243 write rate), so it is not sparse enough.
- Caveats: this is one seed/short 300-step run with calibrated route supervision; next evidence needed is multi-seed robustness and larger held-out lengths.

### EXP-007-run-018 — corrected overwrite router-only multi-seed robustness

Purpose: test robustness of the corrected online-target interleaved overwrite-query benchmark at held-out seq_len591 using the preferred router-only sparse gate. This follows EXP-007-run-017's single-seed control table.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seeds 96/97/98, 300 steps each, batch 8, eval_steps 3, train distractors 47/111/239, held-out eval distractors 495, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/591 = 0.02030.

| Seed | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 96 | oracle_event | 1.0000 | 1.0000 | 0.02030 | 0.0000 | 0.0000 | 1.0000 |
| 96 | calibrated_sparse | 1.0000 | 1.0000 | 0.02778 | 0.0079 | 0.0000 | 1.0000 |
| 96 | random_writer | 0.0260 | 0.0000 | 0.02122 | 0.0217 | 0.0174 | 0.0174 |
| 96 | payload_no_context | 0.5833 | 0.0000 | 0.24182 | 0.2342 | 0.0000 | 1.0000 |
| 97 | oracle_event | 1.0000 | 1.0000 | 0.02030 | 0.0000 | 0.0000 | 1.0000 |
| 97 | calibrated_sparse | 1.0000 | 1.0000 | 0.02721 | 0.0073 | 0.0000 | 1.0000 |
| 97 | random_writer | 0.0052 | 0.0000 | 0.02193 | 0.0227 | 0.0174 | 0.0069 |
| 97 | payload_no_context | 0.5469 | 0.0000 | 0.24232 | 0.2347 | 0.0000 | 1.0000 |
| 98 | oracle_event | 1.0000 | 1.0000 | 0.02030 | 0.0000 | 0.0000 | 1.0000 |
| 98 | calibrated_sparse | 1.0000 | 1.0000 | 0.02679 | 0.0069 | 0.0000 | 1.0000 |
| 98 | random_writer | 0.0260 | 0.0000 | 0.02115 | 0.0215 | 0.0278 | 0.0139 |
| 98 | payload_no_context | 0.5312 | 0.0000 | 0.24598 | 0.2386 | 0.0000 | 1.0000 |

Aggregate: calibrated_sparse exact 1.0 across all three seeds at seq_len591, with mean write rate ≈0.02726 (about 1.34× ideal, about 36.7× query-accuracy-per-write). Random writer and payload_no_context fail every seed.

Interpretation:

- This is strong robustness evidence for the corrected interleaved overwrite/decoy benchmark at ~600 tokens: calibrated router-only sparse KDA is exact across seeds 96/97/98 while writing near the event count.
- The negative controls remain decisive: random capacity-matched writes fail, and no-context payload writes fail despite writing ~24% of tokens.
- Caveats: still calibrated route supervision; eval sample is small (3 eval steps × batch 8); next should scale length and/or increase eval size for a paper-grade table.

### EXP-007-run-019 — corrected overwrite router-only held-out 1k scale

Purpose: scale the corrected online-target interleaved overwrite-query benchmark beyond ~600 tokens to held-out ~1k context, using the preferred router-only sparse gate and key negative controls.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 99, 450 steps, batch 8, eval_steps 4, train distractors 47/111/239/495, held-out eval distractors 1007, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/1103 = 0.01088.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1103 | oracle_event | 1.0000 | 1.0000 | 0.01088 | 0.0000 | 0.0000 | 1.0000 |
| 1103 | calibrated_sparse | 1.0000 | 1.0000 | 0.01456 | 0.00379 | 0.0000 | 1.0000 |
| 1103 | random_writer | 0.0078 | 0.0000 | 0.01048 | 0.0105 | 0.0104 | 0.0130 |
| 1103 | payload_no_context | 0.5547 | 0.0000 | 0.24833 | 0.2445 | 0.0000 | 1.0000 |

Interpretation:

- Strongest corrected overwrite-scale result so far: calibrated_sparse/router_only remains exact at held-out seq_len1103 with write_rate 0.01456, only ~1.34× the ideal event route and far below payload_no_context's ~0.248 write rate.
- Random capacity-matched writes fail almost completely, and strict payload-no-context fails exact match despite writing ~25% of tokens.
- This supports the core architectural claim in the mini KDA/Transformer bridge: contextual sparse write gates can keep recurrent memory updates near event count under decoys, value-token distractors, and online overwrites.
- Caveats: still calibrated route supervision, one seed, small eval. Next: multi-seed 1k or held-out ~2k scaling, plus task-specific sparse-forward timing for EXP-007.

### EXP-007-run-020 — corrected overwrite router-only held-out 2k scale

Purpose: scale the corrected online-target interleaved overwrite-query benchmark to held-out ~2k context, using the preferred router-only sparse gate and key negative controls.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 100, 600 steps, batch 8, eval_steps 3, train distractors 47/111/239/495/1007, held-out eval distractors 2031, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/2127 = 0.00564.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2127 | oracle_event | 1.0000 | 1.0000 | 0.00564 | 0.0000 | 0.0000 | 1.0000 |
| 2127 | calibrated_sparse | 1.0000 | 1.0000 | 0.00744 | 0.00183 | 0.0000 | 1.0000 |
| 2127 | random_writer | 0.0208 | 0.0000 | 0.00627 | 0.0063 | 0.0000 | 0.0069 |
| 2127 | payload_no_context | 0.5885 | 0.0000 | 0.24929 | 0.2474 | 0.0000 | 1.0000 |

Interpretation:

- This is now the strongest corrected mutable-memory SparseKDA bridge evidence. Calibrated sparse/router-only achieves exact retrieval at held-out seq_len2127 while writing 0.00744 of tokens, only ~1.32× the ideal oracle-event rate and ~33.5× fewer writes than payload_no_context.
- The random writer fails despite similar write count, and payload_no_context fails despite writing ~25% of tokens, supporting contextual slot-binding/event routing rather than raw payload-token identity or random sparse capacity.
- This materially strengthens the architectural story: a KDA-like learned-alpha recurrent memory block can be made thresholdably sparse in time on a decoy/overwrite/interleaved-query task, with writes scaling with event count rather than sequence length.
- Caveats remain: route is calibrated/supervised, task is synthetic/control-language, one seed and small eval. Do not claim generic LM acceleration or raw task-loss route learning.

A sparse skeptical verifier was spawned after this result using GPT-5.6 Terra (`terra-exp007-run020-verifier`) per breakthrough-verification policy; wait for/record its critique before escalating claims further.

### EXP-007-run-021 — corrected overwrite router-only held-out 2k robustness seed 101

Purpose: second seed for the corrected online-target interleaved overwrite-query benchmark at held-out ~2k context, following positive EXP-007-run-020.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 101, 600 steps, batch 8, eval_steps 3, train distractors 47/111/239/495/1007, held-out eval distractors 2031, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/2127 = 0.00564.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2127 | oracle_event | 1.0000 | 1.0000 | 0.00564 | 0.0000 | 0.0000 | 1.0000 |
| 2127 | calibrated_sparse | 1.0000 | 1.0000 | 0.00739 | 0.00177 | 0.0000 | 1.0000 |
| 2127 | random_writer | 0.0104 | 0.0000 | 0.00631 | 0.0063 | 0.0069 | 0.0035 |
| 2127 | payload_no_context | 0.5729 | 0.0000 | 0.24965 | 0.2477 | 0.0000 | 1.0000 |

Interpretation: the positive 2k corrected-overwrite result replicated on seed 101. Calibrated sparse/router-only remains exact with write_rate 0.00739 (~1.31× ideal), while random_writer and payload_no_context fail. This gives two positive 2k seeds so far (100 and 101).

### EXP-007-run-022 — corrected overwrite router-only held-out 2k robustness seed 102

Purpose: third seed for the corrected online-target interleaved overwrite-query benchmark at held-out ~2k context, following positive EXP-007-run-020/021.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 102, 600 steps, batch 8, eval_steps 3, train distractors 47/111/239/495/1007, held-out eval distractors 2031, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/2127 = 0.00564.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2127 | oracle_event | 1.0000 | 1.0000 | 0.00564 | 0.0000 | 0.0000 | 1.0000 |
| 2127 | calibrated_sparse | 1.0000 | 1.0000 | 0.00776 | 0.00215 | 0.0000 | 1.0000 |
| 2127 | random_writer | 0.0208 | 0.0000 | 0.00558 | 0.0055 | 0.0139 | 0.0139 |
| 2127 | payload_no_context | 0.5625 | 0.0000 | 0.24884 | 0.2469 | 0.0000 | 1.0000 |

#### EXP-007 corrected 2k robustness aggregate — runs 020/021/022

At held-out seq_len2127 across seeds 100/101/102:

| Model | Exact match | Query acc | Write rate |
|---|---:|---:|---:|
| oracle_event | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.00564 / 0.00564 / 0.00564 |
| calibrated_sparse/router_only | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.00744 / 0.00739 / 0.00776 |
| random_writer | 0.0000 / 0.0000 / 0.0000 | 0.0208 / 0.0104 / 0.0208 | 0.00627 / 0.00631 / 0.00558 |
| payload_no_context | 0.0000 / 0.0000 / 0.0000 | 0.5885 / 0.5729 / 0.5625 | 0.2493 / 0.2496 / 0.2488 |

Mean calibrated_sparse write rate ≈0.00753, about 1.33× the ideal oracle rate and about 132.9 query-accuracy-per-write. This is currently the strongest corrected mutable-memory SparseKDA bridge evidence: three positive 2k seeds, exact retrieval, near-event-count writes, and decisive random/no-context controls.

Caveats: route is still calibrated/supervised; task is synthetic/control-language; eval sample remains small (3 eval steps × batch 8 per seed); this supports conditional recurrent-memory writes in a mini KDA-like block, not generic LLM speedup or raw LM-learned routing.

### EXP-007-run-023 — SparseKDA bridge sparse-forward timing with decoys

Purpose: measure task-specific sparse query-logit execution inside the EXP-007 KDA-like bridge. This compares a dense all-token update reference, dense event-gated reference, and sparse event/query execution path. It uses `alpha_mode=identity` so skipping non-event timesteps is exactly equivalent to the dense event-gated reference. Decoys and value-token distractors are included, but overwrites are not included in this timing benchmark. This is not a generic LM inference speed claim.

Setup: Colab A100, batch 16, d_model 128, d_key/d_value 64, num_slots 8, num_queries 4, decoy_count 8, value_distractor_frac 0.25, warmup 5, iters 20, seed 103.

| Seq len | Dense all ms | Dense event ms | Sparse event/query ms | Speedup vs dense all | Speedup vs dense event | Max logit error |
|---:|---:|---:|---:|---:|---:|---:|
| 567 | 337.62 | 350.23 | 7.80 | 43.30x | 44.92x | 5.96e-7 |
| 1079 | 656.37 | 671.91 | 8.51 | 77.10x | 78.92x | 4.77e-7 |
| 2103 | 1323.35 | 1357.76 | 9.13 | 144.96x | 148.73x | 5.07e-7 |

Interpretation:

- The sparse EXP-007 bridge path exactly matches dense event-gated query logits up to numerical precision while reducing task-specific query-logit latency by ~43x at 567 tokens and ~145-149x at ~2k tokens on A100.
- This provides the first EXP-007 architecture-bridge speed evidence, complementing the corrected overwrite accuracy results. It remains task-specific: embeddings/norm are still dense and the path exploits known event/query positions; it does not imply generic full-LM acceleration.
- The speedup grows with sequence length because event count stays fixed while dense recurrent updates scale with all tokens.

### EXP-007-run-024 — corrected overwrite router-only held-out 4k pilot

Purpose: first corrected online-target interleaved overwrite-query pilot at held-out ~4k context, using the preferred router-only sparse gate and key negative controls.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 104, 600 steps, batch 4, eval_steps 2, train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/4175 = 0.00287.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4175 | oracle_event | 1.0000 | 1.0000 | 0.00287 | 0.0000 | 0.0000 | 1.0000 |
| 4175 | calibrated_sparse | 1.0000 | 1.0000 | 0.00377 | 0.00091 | 0.0000 | 1.0000 |
| 4175 | random_writer | 0.0156 | 0.0000 | 0.00284 | 0.0029 | 0.0000 | 0.0000 |
| 4175 | payload_no_context | 0.5625 | 0.0000 | 0.24620 | 0.2452 | 0.0000 | 1.0000 |

Interpretation:

- This is the first corrected mutable-memory SparseKDA bridge result at ~4k context. Calibrated sparse/router-only remains exact while writing 0.00377 of tokens, only ~1.31× the ideal event route and ~65× fewer writes than payload_no_context.
- The random writer fails at a matched write budget, and strict payload-no-context fails despite writing ~25% of tokens.
- This strengthens the event-count scaling story: with 12 true writes fixed, write rate falls from ~0.0075 at 2k to ~0.0038 at 4k while exact retrieval is preserved in this pilot.
- Caveats: one seed, small eval (batch 4 × eval_steps 2), calibrated route supervision, synthetic/control-language task, and no generic LLM speedup claim.

### EXP-007-run-025 — corrected overwrite router-only held-out 4k pilot seed 105

Purpose: second seed for the corrected online-target interleaved overwrite-query benchmark at held-out ~4k context, following positive EXP-007-run-024.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 105, 600 steps, batch 4, eval_steps 2, train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/4175 = 0.00287.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4175 | oracle_event | 1.0000 | 1.0000 | 0.00287 | 0.0000 | 0.0000 | 1.0000 |
| 4175 | calibrated_sparse | 1.0000 | 1.0000 | 0.00368 | 0.00081 | 0.0000 | 1.0000 |
| 4175 | random_writer | 0.0000 | 0.0000 | 0.00293 | 0.0029 | 0.0000 | 0.0104 |
| 4175 | payload_no_context | 0.5312 | 0.0000 | 0.25051 | 0.2495 | 0.0000 | 1.0000 |

#### EXP-007 corrected 4k aggregate — runs 024/025

At held-out seq_len4175 across seeds 104/105:

| Model | Exact match | Query acc | Write rate |
|---|---:|---:|---:|
| oracle_event | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.00287 / 0.00287 |
| calibrated_sparse/router_only | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.00377 / 0.00368 |
| random_writer | 0.0000 / 0.0000 | 0.0156 / 0.0000 | 0.00284 / 0.00293 |
| payload_no_context | 0.0000 / 0.0000 | 0.5625 / 0.5312 | 0.2462 / 0.2505 |

Mean calibrated_sparse write rate ≈0.00373, about 1.30× the ideal oracle rate. This upgrades the 4k evidence from one pilot to two positive seeds, though eval remains small.

Interpretation:

- Second 4k seed confirms the scale trend: calibrated sparse/router-only remains exact with near-event-count writes, while random matched-write and strict no-context payload baselines fail.
- This is now strong pilot evidence at ~4k, but because each seed uses only batch 4 × eval_steps 2, the conservative robust headline should still distinguish this from the stronger 2k three-seed robustness table.

### EXP-007-run-026 — corrected overwrite router-only held-out 4k pilot seed 106

Purpose: third seed for the corrected online-target interleaved overwrite-query benchmark at held-out ~4k context, following positive EXP-007-run-024/025.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 106, 600 steps, batch 4, eval_steps 2, train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. True writes: 12, ideal write rate 12/4175 = 0.00287.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4175 | oracle_event | 1.0000 | 1.0000 | 0.00287 | 0.0000 | 0.0000 | 1.0000 |
| 4175 | calibrated_sparse | 1.0000 | 1.0000 | 0.00395 | 0.00109 | 0.0000 | 1.0000 |
| 4175 | random_writer | 0.0000 | 0.0000 | 0.00269 | 0.0027 | 0.0000 | 0.0000 |
| 4175 | payload_no_context | 0.5625 | 0.0000 | 0.25254 | 0.2516 | 0.0000 | 1.0000 |

#### EXP-007 corrected 4k aggregate — runs 024/025/026

At held-out seq_len4175 across seeds 104/105/106:

| Model | Exact match | Query acc | Write rate |
|---|---:|---:|---:|
| oracle_event | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.00287 / 0.00287 / 0.00287 |
| calibrated_sparse/router_only | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.00377 / 0.00368 / 0.00395 |
| random_writer | 0.0000 / 0.0000 / 0.0000 | 0.0156 / 0.0000 / 0.0000 | 0.00284 / 0.00293 / 0.00269 |
| payload_no_context | 0.0000 / 0.0000 / 0.0000 | 0.5625 / 0.5312 / 0.5625 | 0.2462 / 0.2505 / 0.2525 |

Mean calibrated_sparse write rate ≈0.00380, about 1.32× the ideal oracle event route and about 263× query-accuracy-per-write. This upgrades 4k from pilot to three-seed small-eval robustness evidence.

Interpretation:

- The corrected mutable-memory SparseKDA bridge now has three positive 4k seeds: exact retrieval with near-event-count writes under online overwrites, decoys, and value-token distractors.
- Random matched-write and strict payload-no-context controls fail all three seeds, reinforcing that success requires contextual event/key binding rather than random sparse capacity or raw value-token identity.
- Remaining caveats are important: route is calibrated/supervised, eval sample is small (batch 4 × eval_steps 2 per seed), task is synthetic/control-language, and the timing path still uses identity alpha/known event positions.

### EXP-007-run-027 — SparseKDA bridge sparse-forward timing at ~4k with decoys

Purpose: extend EXP-007 sparse-forward timing to ~4k context. This benchmark compares dense all-token recurrent updates, dense event-gated updates, and sparse event/query execution inside the EXP-007 KDA-like bridge. It uses `alpha_mode=identity` for exact dense-event vs sparse equivalence, includes decoys and value-token distractors, but does not include overwrites. This remains task-specific query-logit sparse execution, not a generic LM speedup claim.

Setup: Colab A100, batch 16, d_model 128, d_key/d_value 64, num_slots 8, num_queries 4, decoy_count 8, value_distractor_frac 0.25, warmup 3, iters 10, seed 107.

| Seq len | Dense all ms | Dense event ms | Sparse event/query ms | Speedup vs dense all | Speedup vs dense event | Max logit error |
|---:|---:|---:|---:|---:|---:|---:|
| 2103 | 1243.24 | 1274.78 | 8.13 | 152.83x | 156.70x | 1.07e-6 |
| 4151 | 2570.54 | 2640.18 | 9.75 | 263.55x | 270.69x | 9.54e-7 |

Interpretation:

- The sparse event/query path exactly matches dense event-gated logits within numerical precision while reaching ~264x speedup vs dense all-token recurrent updates at ~4k.
- This pairs with the 4k corrected-overwrite accuracy table: the method has both near-event-count writes in a learned-alpha SparseKDA bridge and a task-specific sparse execution path showing the expected length-scaling benefit.
- Claim boundary remains strict: this is not generic LM acceleration; the timing path uses known event/query positions and identity retention for exactness.

### EXP-007-run-028 — corrected overwrite 4k larger-eval spot check

Purpose: larger held-out eval for the corrected online-target interleaved overwrite-query benchmark at ~4k context. This checks whether the three-seed 4k pilot result survives a larger eval sample. Oracle was omitted to save runtime; ideal write rate is known: 12/4175 = 0.00287.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 107, 600 steps, batch 4, eval_steps 8 (32 eval sequences), train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only.

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4175 | calibrated_sparse | 1.0000 | 1.0000 | 0.00396 | 0.00109 | 0.0000 | 1.0000 |
| 4175 | random_writer | 0.0156 | 0.0000 | 0.00303 | 0.00302 | 0.0000 | 0.0104 |
| 4175 | payload_no_context | 0.5508 | 0.0000 | 0.24799 | 0.2470 | 0.0000 | 1.0000 |

Interpretation:

- The larger-eval 4k spot check preserves exact retrieval for calibrated sparse/router-only over 32 held-out sequences, with write_rate 0.00396 (~1.38× ideal).
- Random matched-write and strict payload-no-context controls continue to fail.
- This strengthens the 4k evidence beyond the small-eval three-seed pilots, though a full paper-grade table would still benefit from larger samples and/or multiple larger-eval seeds.

### EXP-007-run-029 — corrected overwrite 4k larger-eval 128-sequence check

Purpose: paper-grade larger-eval spot check for the corrected online-target interleaved overwrite-query benchmark at held-out ~4k context. This increases the held-out sample from 32 sequences (run-028) to 128 sequences / 1024 query decisions. Oracle was omitted to save runtime; ideal write rate is known: 12/4175 = 0.00287.

Setup: Colab A100, learned-alpha one-block SparseKDA bridge, seed 108, 600 steps, batch 4, eval_steps 32, train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only.

| Eval seq len | Eval sequences | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4175 | 128 | calibrated_sparse | 1.0000 | 1.0000 | 0.00386 | 0.00099 | 0.0000 | 1.0000 |
| 4175 | 128 | random_writer | 0.0195 | 0.0000 | 0.00284 | 0.00284 | 0.0026 | 0.0033 |
| 4175 | 128 | payload_no_context | 0.5527 | 0.0000 | 0.24909 | 0.2481 | 0.0000 | 1.0000 |

Interpretation:

- This is the strongest 4k evaluation sample so far: calibrated sparse/router-only remains exact across 128 held-out sequences / 1024 query decisions at seq_len4175.
- The write rate is 0.00386, about 1.34× the oracle event rate, with negligible distractor writes (~0.001 gate mean on distractors).
- Random matched-write and strict payload-no-context baselines remain decisive failures.
- This makes the 4k result much more paper-facing, while retaining the important caveat that the route is calibrated/supervised and the benchmark is synthetic/control-language.

### EXP-007-run-030 — weak route distillation vs calibrated sparse at 2k

Purpose: first weak-supervision probe on the corrected online-overwrite/decoy SparseKDA bridge. `distilled_sparse` uses the same route target as calibrated sparse but with lower supervision weight (`--distill-supervision 0.05` vs calibrated `--route-supervision 0.2`). This is not yet full teacher-student distillation; it tests whether reduced route-label pressure still recovers the event route.

Setup: Colab A100 (`research_worker_a100d`), learned-alpha one-block SparseKDA bridge, seed 109, 600 steps, batch 8, eval_steps 3 (24 eval sequences / 192 query decisions if 8 total queries per sequence), train distractors 47/111/239/495/1007, held-out eval distractors 2031, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only.

Exact command preserved in `gpu/results/EXP-007-run-030.md`:

```bash
python -m experiments.exp_007_sparse_kda_transformer.train_eval --device cuda --models calibrated_sparse distilled_sparse task_write random_writer payload_no_context --steps 600 --batch-size 8 --eval-steps 3 --num-layers 1 --d-model 128 --d-key 64 --d-value 64 --num-slots 8 --num-queries 4 --decoy-count 8 --overwrite-count 4 --query-after-overwrites --train-distractors 47 111 239 495 1007 --eval-distractors 2031 --filler-vocab 4096 --value-vocab 64 --value-distractor-frac 0.25 --lambda-write 0.08 --route-supervision 0.2 --distill-supervision 0.05 --hard-threshold 0.1 --route-combine router_only --seed 109
```

| Eval seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2127 | calibrated_sparse | 1.0000 | 1.0000 | 0.00735 | 0.00173 | 0.0000 | 1.0000 |
| 2127 | distilled_sparse | 1.0000 | 1.0000 | 0.00735 | 0.00173 | 0.0000 | 1.0000 |
| 2127 | task_write | 0.0000 | 0.0000 | 0.00004 | 0.00004 | 0.0000 | 0.0000 |
| 2127 | random_writer | 0.0104 | 0.0000 | 0.00580 | 0.00585 | 0.0069 | 0.0000 |
| 2127 | payload_no_context | 0.5625 | 0.0000 | 0.24555 | 0.2436 | 0.0000 | 1.0000 |

Interpretation:

- A 4x weaker route-supervision weight is enough to recover the same sparse event gate in this seed/task setting.
- This is positive but should be framed conservatively: it still uses direct route labels during training, not teacher-student route distillation without labels and not raw LM-loss route learning.
- Task+write-only, random matched-write, and strict payload-no-context controls fail, continuing to show that event structure/contextual role information is necessary.
- Result file preserves command, session, stdout/stderr, and return codes. Because this job launched before the runner metadata patch took effect, it does not include the new code-hash/Torch/CUDA metadata block; future runs will.

### EXP-007-run-032 — runner provenance metadata validation

Purpose: non-scientific smoke mission to verify that future Colab GPU result files preserve full provenance metadata required for headline runs.

Result: pass on A100 (`research_worker_a100e`). `gpu/results/EXP-007-run-032.md` includes exact command, local code snapshot hashes, remote Python/Torch/CUDA/GPU metadata, stdout/stderr, and return codes.

Recorded environment:

```text
PYTHON=3.12.13
TORCH=2.11.0+cu128
CUDA_VERSION=12.8
GPU=NVIDIA A100-SXM4-40GB
```

Recorded code hashes:

```json
{
  "experiments/exp_007_sparse_kda_transformer/sparse_forward_benchmark.py": "8a2b716f3decb8bd",
  "experiments/exp_007_sparse_kda_transformer/train_eval.py": "aaf5def871d7bb0c",
  "scripts/run_gpu_mission_colab.py": "69519dd4cf1d16f5"
}
```

This run is not a scientific accuracy/timing result; it validates the reproducibility wrapper for future headline runs.

### EXP-007-run-033 — corrected overwrite 4k provenance rerun

Purpose: headline-style 4k corrected overwrite rerun using the validated provenance-enabled Colab runner. This run preserves exact command, code hashes, remote Python/Torch/CUDA/GPU versions, stdout/stderr, and return codes in `gpu/results/EXP-007-run-033.md`.

Setup: Colab A100 (`research_worker_a100e`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. Learned-alpha one-block SparseKDA bridge, seed 111, 600 steps, batch 4, eval_steps 8 (32 eval sequences / 256 query decisions), train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. Ideal event write rate: 12/4175 = 0.00287.

Code snapshot hashes:

```json
{
  "experiments/exp_007_sparse_kda_transformer/sparse_forward_benchmark.py": "8a2b716f3decb8bd",
  "experiments/exp_007_sparse_kda_transformer/train_eval.py": "aaf5def871d7bb0c",
  "scripts/run_gpu_mission_colab.py": "69519dd4cf1d16f5"
}
```

| Eval seq len | Eval sequences | Model | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4175 | 32 | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00379 | 0.00093 | 0.0000 | 1.0000 |
| 4175 | 32 | random_writer | 0.0039 | 0.0000 | 32/32 | 255/256 | 0.00296 | 0.00297 | 0.0026 | 0.0000 |
| 4175 | 32 | payload_no_context | 0.5547 | 0.0000 | 32/32 | 114/256 | 0.24971 | 0.2487 | 0.0000 | 1.0000 |

Interpretation:

- This provenance-enabled headline rerun reproduces the key 4k result: calibrated sparse/router-only is exact at seq_len4175 with near-event-count writes, while random matched-write and payload-no-context controls fail.
- Write rate 0.00379 is ~1.32x the oracle event rate 0.00287.
- This run is especially useful for paper archival because it includes code hashes and hardware/library metadata.

### EXP-007-run-034 — corrected overwrite 4k provenance rerun seed112

Purpose: second provenance-enabled 4k corrected overwrite rerun, improving the seed count for archival 4k results with code hashes and remote hardware/library metadata.

Setup: Colab A100 (`research_worker_a100f` after stale `a100e` failure), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. Learned-alpha one-block SparseKDA bridge, seed 112, 600 steps, batch 4, eval_steps 8 (32 eval sequences / 256 query decisions), train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. Ideal event write rate: 12/4175 = 0.00287.

Code snapshot hashes preserved in `gpu/results/EXP-007-run-034.md`:

```json
{
  "experiments/exp_007_sparse_kda_transformer/sparse_forward_benchmark.py": "8a2b716f3decb8bd",
  "experiments/exp_007_sparse_kda_transformer/train_eval.py": "aaf5def871d7bb0c",
  "scripts/run_gpu_mission_colab.py": "69519dd4cf1d16f5"
}
```

| Eval seq len | Eval sequences | Model | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4175 | 32 | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00402 | 0.00115 | 0.0000 | 1.0000 |
| 4175 | 32 | random_writer | 0.0195 | 0.0000 | 32/32 | 251/256 | 0.00295 | 0.00296 | 0.0000 | 0.0052 |
| 4175 | 32 | payload_no_context | 0.5625 | 0.0000 | 32/32 | 112/256 | 0.24976 | 0.2488 | 0.0000 | 1.0000 |

Interpretation: seed112 reproduces exact 4k calibrated_sparse/router_only retrieval with near-event-count writes (~1.40x oracle). Controls fail. Combined with provenance-enabled run-033, archival 4k provenance reruns now have 0/64 sequence failures and 0/512 query failures across seeds 111/112.

### EXP-007-run-035 — corrected overwrite 4k provenance rerun seed113

Purpose: third provenance-enabled 4k corrected overwrite rerun, completing a 3-seed archival 4k aggregate with code hashes and remote hardware/library metadata.

Setup: Colab A100 (`research_worker_a100f`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. Learned-alpha one-block SparseKDA bridge, seed 113, 600 steps, batch 4, eval_steps 8 (32 eval sequences / 256 query decisions), train distractors 47/111/239/495/1007/2031, held-out eval distractors 4079, decoy_count 8, overwrite_count 4, query_after_overwrites, value_distractor_frac 0.25, route_combine router_only. Ideal event write rate: 12/4175 = 0.00287.

| Eval seq len | Eval sequences | Model | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4175 | 32 | calibrated_sparse | 1.0000 | 1.0000 | 0/32 | 0/256 | 0.00388 | 0.00101 | 0.0000 | 1.0000 |
| 4175 | 32 | random_writer | 0.0156 | 0.0000 | 32/32 | 252/256 | 0.00262 | 0.00263 | 0.0000 | 0.0026 |
| 4175 | 32 | payload_no_context | 0.5586 | 0.0000 | 32/32 | 113/256 | 0.24899 | 0.2480 | 0.0000 | 1.0000 |

Interpretation: seed113 reproduces exact 4k calibrated_sparse/router_only retrieval with near-event-count writes (~1.35x oracle). Controls fail. Combined provenance-enabled 4k reruns 033/034/035 now have 0/96 sequence failures and 0/768 query failures across seeds 111/112/113, mean write_rate ≈0.00390.

### EXP-007-run-038 — predicted-route sparse timing ragged pilot

Purpose: first successful predicted-write-route sparse timing benchmark. Unlike EXP-007-run-027, write positions are selected by the trained router rather than parser/oracle event masks. Query positions remain task-known, and the benchmark uses `alpha_mode=identity`; learned-alpha exact sparse skipping remains unsolved.

Setup: Colab A100 (`research_worker_a100g`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `predicted_route_benchmark.py`, seed 116, train_steps 600, batch 4, train distractors 47/111/239/495/1007/2031, eval distractors 2031/4079, corrected overwrite + decoys, route_combine router_only, threshold 0.1. Code hashes are preserved in `gpu/results/EXP-007-run-038.md`.

| Seq len | Dense all ms | Dense event ms | Predicted sparse total ms | Router scan ms | Speedup vs dense all | True write | Pred write | FP rate | FN rate | Max logit err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2127 | 1242.37 | 1276.19 | 642.06 | 605.15 | 1.93x | 0.00564 | 0.00752 | 0.00188 | 0.00000 | 26.37 |
| 4175 | 2482.17 | 2537.04 | 1249.79 | 1232.48 | 1.99x | 0.00287 | 0.00347 | 0.00060 | 0.00000 | 20.79 |

Interpretation:

- This closes part of the oracle-timing gap: write positions are predicted by the model route and ragged predicted event counts are handled.
- End-to-end predicted sparse timing including the Python router scan is only ~2x faster than dense recurrent scanning at 4k, not ~264x. The previous ~264x number remains valid only for known-position/identity-alpha sparse event-query execution.
- The predicted route has no false negatives but some false positives at threshold 0.1. Those false-positive writes produce large logit differences vs dense event-gated reference, so threshold calibration is needed before claiming exact predicted-route sparse execution.
- This is an honest intermediate result: predicted routing provides real speedup under task-specific assumptions, but exactness and learned-alpha/general-LM timing are not solved.

### EXP-007-run-039 — predicted-route threshold sweep timing

Purpose: threshold sweep for the predicted-write-route sparse timing path at ~4k. This tests whether a stricter router threshold can remove false positives and recover exact dense-event-gated logits while preserving sparse speedup. Query positions remain task-known; `alpha_mode=identity` only.

Setup: Colab A100 (`research_worker_a100h`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `predicted_route_benchmark.py`, seed 117, train_steps 600, batch 4, eval distractors 4079 (`seq_len=4175`), corrected overwrite + decoys, route_combine router_only, thresholds 0.1/0.2/0.3/0.5/0.7/0.9. Code hashes are preserved in `gpu/results/EXP-007-run-039.md`.

| Threshold | Dense all ms | Pred sparse total ms | Speedup incl router | True write | Pred write | FP rate | FN rate | Max logit err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 2444.80 | 1230.80 | 1.99x | 0.00287 | 0.00401 | 0.00114 | 0.00000 | 23.01 |
| 0.2 | 2444.80 | 1210.55 | 2.02x | 0.00287 | 0.00389 | 0.00102 | 0.00000 | 23.08 |
| 0.3 | 2444.80 | 1206.14 | 2.03x | 0.00287 | 0.00389 | 0.00102 | 0.00000 | 23.08 |
| 0.5 | 2444.80 | 1234.86 | 1.98x | 0.00287 | 0.00389 | 0.00102 | 0.00000 | 23.08 |
| 0.7 | 2444.80 | 1254.13 | 1.95x | 0.00287 | 0.00389 | 0.00102 | 0.00000 | 23.08 |
| 0.9 | 2444.80 | 1190.67 | 2.05x | 0.00287 | 0.00000 | 0.00000 | 0.00287 | 20.63 |

Router scan alone: 1217.26 ms. Dense event-gated reference: 2482.04 ms.

Interpretation:

- Threshold sweep did not find an exact predicted-route setting in this seed. Thresholds 0.1--0.7 keep all true writes but also include false positives; threshold 0.9 removes all writes, causing false negatives.
- Predicted-route sparse timing consistently gives ~2x speedup including the current Python router scan, but exact dense-event-gated logits are not recovered because of route mistakes.
- This clarifies the gap: the router is accurate enough for retrieval under the learned model, but not calibrated tightly enough to exactly match an oracle dense-event-gated reference in the sparse-timing path.
- Next needed work: improve route calibration/separation, tune route loss/threshold on validation, or use top-k/event-count constrained predicted routing; separately vectorize router/sparse execution.

### EXP-007-run-040 — predicted-route top-k timing

Purpose: top-k predicted-route calibration test at ~4k. Instead of absolute thresholding, select the top-k router-scored positions per sequence, with k around the known true event count (12 writes). This tests whether the router ranks true write events cleanly even when threshold calibration is poor. Query positions remain task-known; `alpha_mode=identity` only.

Setup: Colab A100 (`research_worker_a100h`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `predicted_route_benchmark.py`, seed 118, train_steps 600, batch 4, eval distractors 4079 (`seq_len=4175`), corrected overwrite + decoys, route_combine router_only, topk_writes 12/13/14/15/16. Code hashes are preserved in `gpu/results/EXP-007-run-040.md`.

Dense all-token recurrent: 2406.14 ms. Dense event-gated reference: 2458.17 ms. Router scan alone: 1167.68 ms.

| Selection | Pred write | FP rate | FN rate | Pred sparse total ms | Speedup incl router | Max logit err |
|---|---:|---:|---:|---:|---:|---:|
| threshold 0.1 | 0.00389 | 0.00102 | 0.00000 | 1217.25 | 1.98x | 25.04 |
| top-k 12 | 0.00287 | 0.00060 | 0.00060 | 1191.33 | 2.02x | 25.99 |
| top-k 13 | 0.00311 | 0.00072 | 0.00048 | 1186.28 | 2.03x | 25.77 |
| top-k 14 | 0.00335 | 0.00072 | 0.00024 | 1183.57 | 2.03x | 25.71 |
| top-k 15 | 0.00359 | 0.00078 | 0.00006 | 1232.41 | 1.95x | 25.17 |
| top-k 16 | 0.00383 | 0.00096 | 0.00000 | 1224.58 | 1.96x | 25.37 |

Interpretation:

- Top-k by expected event count did not recover an exact predicted route. Top-k 12 matches the oracle write rate but swaps some true/false positions; larger k reduces false negatives but increases false positives.
- The router rank is useful but not clean enough for exact event-gated sparse execution.
- Predicted-route sparse timing remains ~2x faster than dense recurrent scanning in the current Python/task-specific implementation, but exact sparse logits require better route calibration or a stronger route-learning objective.
- This result strengthens the honest limitation: current calibrated router solves retrieval but is not yet a clean exact sparse execution selector.

### EXP-007-run-041 — teacher-student route distillation pilot

Purpose: first teacher-student route-distillation experiment. A calibrated teacher is trained with parser route labels, then a student is trained with route loss against teacher gate outputs only, not direct parser `route_target`. This does not remove supervision completely—the teacher still depends on calibrated labels—but it moves the student training loop away from parser-derived route targets.

Setup: Colab A100 (`research_worker_a100h`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `teacher_distill.py`, seed 119, learned alpha, router_only, teacher_steps 600, student_steps 600, batch 4, eval_steps 4, corrected overwrite + decoys + value distractors, eval seq_len2127 and 4175. Code hashes are preserved in `gpu/results/EXP-007-run-041.md`.

| Seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2127 | teacher_calibrated | 1.0000 | 1.0000 | 0.00776 | 0.00215 | 0.0000 | 1.0000 |
| 2127 | student_teacher_distilled | 1.0000 | 1.0000 | 0.00776 | 0.00215 | 0.0000 | 1.0000 |
| 2127 | task_write | 0.0156 | 0.0000 | 0.01023 | 0.01038 | 0.0000 | 0.0000 |
| 4175 | teacher_calibrated | 1.0000 | 1.0000 | 0.00385 | 0.00098 | 0.0000 | 1.0000 |
| 4175 | student_teacher_distilled | 1.0000 | 1.0000 | 0.00386 | 0.00100 | 0.0000 | 1.0000 |
| 4175 | task_write | 0.0078 | 0.0000 | 0.00963 | 0.00970 | 0.0000 | 0.0000 |

Interpretation:

- The student exactly matches the calibrated teacher at 2k and 4k using teacher gate outputs as its route target, with no direct parser labels in the student route loss.
- This is a meaningful step toward a teacher-student story, but not label-free route learning: the teacher is still calibrated from parser-derived event labels.
- Task+write-only still fails, reinforcing that route structure cannot be recovered from the current task/write objective alone.
- Paper-safe claim: teacher-distilled route supervision can transfer sparse event routing to a student in the corrected overwrite benchmark. Unsafe claim: raw LM/task loss learns the route without calibrated supervision.

### EXP-008-run-002 — FG2-style sparse bridge 2k/4k pilot after head fix

Purpose: first successful closer FG2-style integration pilot. EXP-008 uses a sequential channelwise-beta bridge inspired by FG2/GDN: beta is vector-valued over key channels and scales the write key as `k_hat = k * sqrt(beta)`. A separate temporal sparse route `g_t` gates whether memory is mutated. This is closer to FG2-GDN than the EXP-007 scalar-beta mini bridge, but it is still a sequential prototype, not the official/chunkwise FG2-GDN implementation.

Setup: Colab A100 (`research_worker_a100i`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_008_fg2_sparse_bridge.train_eval`, seed 121, learned alpha, router_only, 600 steps, batch 4, eval_steps 4, corrected overwrite + decoys + value distractors, eval seq_len2127 and 4175. Code hashes are preserved in `gpu/results/EXP-008-run-002.md`.

| Seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2127 | dense_fg2 | 0.8438 | 0.2500 | 0.99624 | 1.0000 | 1.0000 | 1.0000 |
| 2127 | calibrated_sparse | 1.0000 | 1.0000 | 0.00749 | 0.00188 | 0.0000 | 1.0000 |
| 4175 | dense_fg2 | 0.8125 | 0.0625 | 0.99808 | 1.0000 | 1.0000 | 1.0000 |
| 4175 | calibrated_sparse | 1.0000 | 1.0000 | 0.00377 | 0.00091 | 0.0000 | 1.0000 |

Interpretation:

- The sparse temporal route transfers to a closer FG2-style channelwise-beta bridge: calibrated_sparse remains exact at 2k and 4k with near-event-count writes.
- Dense_fg2 with all-token recurrent writes underperforms on exact match while writing essentially every token, suggesting dense channelwise-beta memory suffers interference on the corrected overwrite/decoy task.
- This materially improves the architecture-facing story versus EXP-007: the sparse route composes with a channelwise-beta update, not just the scalar-beta mini KDA bridge.
- Claim boundary remains important: this is a sequential prototype, not official FG2-GDN, not chunkwise/parallel, and still uses calibrated route supervision.

### EXP-008-run-003 — FG2-style route-combine ablation

Purpose: route-combine ablation in the closer channelwise-beta FG2-style bridge. Complements EXP-008-run-002 (`router_only`) by testing whether native channelwise beta alone is a sparse event selector (`beta_only`) and whether router×beta behaves like the separate route (`router_beta`).

Setup: Colab A100 (`research_worker_a100i`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_008_fg2_sparse_bridge.train_eval`, learned alpha, 600 steps, batch 4, eval_steps 4, corrected overwrite + decoys + value distractors, eval seq_len2127 and 4175. Code hashes are preserved in `gpu/results/EXP-008-run-003.md`.

| Route combine | Seq len | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|
| beta_only | 2127 | 0.9219 | 0.6250 | 0.26434 | 0.26265 | 0.0000 | 1.0000 |
| beta_only | 4175 | 0.9219 | 0.4375 | 0.25988 | 0.25899 | 0.0000 | 1.0000 |
| router_beta | 2127 | 1.0000 | 1.0000 | 0.00738 | 0.00176 | 0.0000 | 1.0000 |
| router_beta | 4175 | 1.0000 | 1.0000 | 0.00383 | 0.00097 | 0.0000 | 1.0000 |

Interpretation:

- Native channelwise beta thresholding alone is not a clean temporal event selector: it writes ~26% of tokens and underperforms exact match.
- Router×beta recovers exact retrieval and near-event-count writes, matching the router_only story from EXP-008-run-002.
- This strengthens the architectural argument: even inside a closer FG2-style channelwise-beta memory, sparse temporal routing is a distinct mechanism from native beta magnitude.

### EXP-008-run-004 — FG2-style sparse bridge multi-seed robustness

Purpose: add two 4k robustness seeds for the closer channelwise-beta FG2-style sparse bridge, complementing EXP-008-run-002 seed121. Calibrated sparse only, to save runtime.

Setup: Colab A100 (`research_worker_a100j`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_008_fg2_sparse_bridge.train_eval`, learned alpha, router_only, 600 steps, batch 4, eval_steps 4, corrected overwrite + decoys + value distractors, eval seq_len4175. Code hashes are preserved in `gpu/results/EXP-008-run-004.md`.

| Run | Seed | Seq len | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-008-run-002 | 121 | 4175 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00377 | 0.00091 | 0.0000 | 1.0000 |
| EXP-008-run-004 | 124 | 4175 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00380 | 0.00094 | 0.0000 | 1.0000 |
| EXP-008-run-004 | 125 | 4175 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00377 | 0.00091 | 0.0000 | 1.0000 |

Interpretation:

- EXP-008 closer FG2-style sparse bridge now has three 4k seeds exact, aggregate 0/48 sequence failures and 0/384 query failures.
- Mean write rate across seeds 121/124/125 is ~0.00378, about 1.32x the oracle event rate 12/4175=0.00287.
- This materially strengthens the architecture-prototype paper story: channelwise-beta sparse temporal routing is robust across seeds in the corrected 4k benchmark.

### EXP-009-run-001 — RULER-style mutable KV 2k transfer pilot

Purpose: first recognizable-transfer pilot beyond the EXP-007/008 custom overwrite grammar. EXP-009 uses RULER-style/naturalized key-value templates with decoys, overwrites, value distractors, and immediate post-overwrite queries:

```text
THE VALUE OF KEY K IS V        # true write
THE VALUE OF KEY K MIGHT V     # decoy
MENTIONED KEY K WITH VALUE V   # decoy
WHAT IS VALUE OF KEY K ?       # query
```

Setup: Colab A100 (`research_worker_a100k`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_009_ruler_mutable_kv.train_eval`, seed 126, learned-alpha channelwise-beta sparse bridge, 600 steps, batch 4, eval_steps 4, train distractors 47/111/239/495/1007, eval distractors 2031 (`seq_len=2227`), 8 keys, 4 initial queries, 4 overwrites, query_after_overwrites, 8 decoys, value_distractor_frac 0.25, router_only.

| Seq len | Model | Query acc | Exact | Write rate | Gate distractor | Gate key | Gate value |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2227 | dense | 0.5078 | 0.0000 | 0.99641 | 1.0000 | 1.0000 | 1.0000 |
| 2227 | calibrated_sparse | 1.0000 | 1.0000 | 0.00539 | 0.0000 | 0.0000 | 1.0000 |

Interpretation:

- First RULER-style mutable KV transfer pilot is strongly positive at ~2k: calibrated sparse is exact with near-event-count writes, while dense all-token memory fails and writes nearly every token.
- Ideal event rate is 12/2227≈0.00539, exactly matching the calibrated sparse write rate; gate_on_distractor/key are zero in this pilot.
- This directly addresses the “custom synthetic grammar only” critique, though the benchmark is still synthetic/tokenized templates rather than an official RULER implementation.
- Next step: scale EXP-009 to ~4k and add controls/ablations (beta_only/router_beta, random/payload/no-context if implemented) plus multi-seed robustness.

### EXP-009-run-002 — RULER-style mutable KV 4k transfer and route ablation

Purpose: scale the recognizable-transfer EXP-009 RULER-style mutable KV benchmark to ~4k and test whether the native beta gate is sufficient. EXP-009 uses naturalized/key-value templates with decoys, overwrites, value distractors, and immediate post-overwrite queries:

```text
THE VALUE OF KEY K IS V        # true write
THE VALUE OF KEY K MIGHT V     # decoy
MENTIONED KEY K WITH VALUE V   # decoy
WHAT IS VALUE OF KEY K ?       # query
```

Setup: Colab A100 (`research_worker_a100k`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_009_ruler_mutable_kv.train_eval`, 600 steps, batch 4, eval_steps 4 (16 sequences / 128 query decisions per command), train distractors 47/111/239/495/1007/2031, eval distractors 4079 (`seq_len=4275`), 8 keys, 4 initial queries, 4 overwrites, query_after_overwrites, 8 decoys, value_distractor_frac 0.25.

| Route/model | Seed | Seq len | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 127 | 4275 | 0.7109 | 0.0000 | 16/16 | 37/128 | 0.99813 | 1.0000 | 1.0000 | 1.0000 |
| calibrated_sparse / router_only | 127 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00281 | 0.0000 | 0.0000 | 1.0000 |
| calibrated_sparse / beta_only | 128 | 4275 | 0.9062 | 0.5000 | 8/16 | 12/128 | 0.29336 | 0.2907 | 0.4583 | 0.9792 |
| calibrated_sparse / router_beta | 129 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00281 | 0.0000 | 0.0000 | 1.0000 |

Ideal event rate: 12/4275 = 0.00281.

Interpretation:

- EXP-009 transfers the sparse temporal route to a RULER-style mutable KV template at ~4k: router_only and router_beta are exact with ideal event-count write rate.
- Dense all-token memory writes essentially every token and fails exact retrieval.
- beta_only again over-writes and underperforms, now on the RULER-style transfer benchmark: native beta is not a clean temporal event selector.
- This materially improves the “real-task/recognizable benchmark” story, but the claim remains bounded: the benchmark is still synthetic tokenized templates, not official RULER/LongBench, and routing is calibrated.

### EXP-009-run-003 — RULER-style mutable KV 4k multi-seed robustness

Purpose: add two 4k robustness seeds for the RULER-style mutable KV transfer benchmark, complementing EXP-009-run-002 seed127. Calibrated sparse/router_only only, to save runtime.

Setup: Colab A100 (`research_worker_a100l`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_009_ruler_mutable_kv.train_eval`, 600 steps, batch 4, eval_steps 4 (16 sequences / 128 query decisions per seed), train distractors 47/111/239/495/1007/2031, eval distractors 4079 (`seq_len=4275`), 8 keys, 4 initial queries, 4 overwrites, query_after_overwrites, 8 decoys, value_distractor_frac 0.25, router_only.

| Run | Seed | Seq len | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-009-run-002 | 127 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00281 | 0.00000 | 0.0000 | 1.0000 |
| EXP-009-run-003 | 130 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00282 | 0.00001 | 0.0000 | 1.0000 |
| EXP-009-run-003 | 131 | 4275 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00297 | 0.00016 | 0.0000 | 1.0000 |

Interpretation:

- EXP-009 RULER-style mutable KV transfer now has 3-seed 4k robustness: 0/48 sequence failures and 0/384 query failures.
- Mean write rate ≈0.00287, essentially matching the ideal event rate 12/4275=0.00281.
- This substantially improves the recognizable-transfer story, while still bounded to synthetic tokenized templates with calibrated routing.

### EXP-009-run-004 — RULER-style mutable KV 8k scale pilot

Purpose: test whether the RULER-style mutable KV transfer result scales beyond 4k to an 8k held-out context. Calibrated sparse/router_only only, batch size reduced to 2.

Setup: Colab A100 (`research_worker_a100l`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_009_ruler_mutable_kv.train_eval`, seed 132, 600 steps, batch 2, eval_steps 4 (8 sequences / 64 query decisions), train distractors 47/111/239/495/1007/2031/4079, eval distractors 8175 (`seq_len=8371`), 8 keys, 4 initial queries, 4 overwrites, query_after_overwrites, 8 decoys, value_distractor_frac 0.25, router_only.

| Run | Seed | Seq len | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-009-run-004 | 132 | 8371 | 1.0000 | 1.0000 | 0/8 | 0/64 | 0.00143 | 0.0000 | 0.0000 | 1.0000 |

Ideal event rate: 12/8371 = 0.00143.

Interpretation:

- EXP-009 has an 8k scale pilot: exact retrieval with write rate matching ideal event count.
- This strengthens the scale/effective-event-count story, though it is a single seed and smaller eval sample because 8k is slower.
- Claim boundary remains RULER-style synthetic template transfer with calibrated route labels.

### EXP-009-run-005 — hard anti-shortcut RULER-style decoys at 4k

Purpose: stress EXP-009 with harder anti-shortcut decoys: extra same-length negated/hypothetical templates (`THE VALUE OF KEY K NOT V`, `THE VALUE OF KEY K SAYS V`), doubled decoy_count=16, and value_distractor_frac=0.5 at ~4k. This tests whether the sparse route keys off the exact true-write syntax rather than merely seeing key/value-like tokens.

Setup: Colab A100 (`research_worker_a100m`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA A100-SXM4-40GB. `experiments.exp_009_ruler_mutable_kv.train_eval` code hash `db144eb35b5a9951`, 600 steps, batch 4, eval_steps 4 (16 sequences / 128 query decisions per command), train distractors 47/111/239/495/1007/2031, eval distractors 4079 (`seq_len=4331`), hard_decoy_templates=true.

| Route/model | Seed | Seq len | Query acc | Exact | Seq failures | Query failures | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 133 | 4331 | 0.5000 | 0.0000 | 16/16 | 64/128 | 0.99815 | 1.0000 | 1.0000 | 1.0000 |
| calibrated_sparse / router_only | 133 | 4331 | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00283 | 0.00006 | 0.0000 | 1.0000 |
| calibrated_sparse / beta_only | 134 | 4331 | 0.0156 | 0.0000 | 16/16 | 126/128 | 0.00000 | 0.0000 | 0.0000 | 0.0000 |

Ideal event rate: 12/4331 = 0.00277.

Interpretation:

- Hard anti-shortcut EXP-009 remains exact for calibrated sparse/router_only at ~4k with doubled decoys and 50% value distractors.
- Dense fails while writing essentially every token.
- beta_only collapses to no writes in this harder setup, reinforcing that native beta is not a reliable temporal event selector.
- Boundary: still synthetic tokenized templates and calibrated route supervision; this is an anti-shortcut stress test, not official RULER/LongBench.

### EXP-009-run-006 — RULER-style teacher-student route distillation pilot on cheaper GPU

Purpose: test learned routing beyond direct calibrated supervision on EXP-009 while conserving credits by using an L4 session. Teacher is calibrated with parser route labels; student receives teacher gate outputs only, not parser route targets. A task+write no-route-label model is included as a negative control.

Setup: Colab L4 (`research_worker_l4ae`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA L4. `experiments.exp_009_ruler_mutable_kv.teacher_distill` code hash `fc7ba22ab5646bd7`, runner hash `797ae62bda5c8e56`. 400 teacher steps, 400 student steps, batch 2, eval_steps 2 (4 sequences / 32 query decisions), train distractors 47/111/239/495/1007, eval distractors 2031 (`seq_len=2227`), seed 135.

| Model | Seq len | Exact | Query acc | Write rate | Gate distractor | Gate key | Gate value |
|---|---:|---:|---:|---:|---:|---:|---:|
| teacher calibrated | 2227 | 1.0000 | 1.0000 | 0.00539 | 0.0000 | 0.0000 | 1.0000 |
| student teacher-distilled | 2227 | 1.0000 | 1.0000 | 0.00539 | 0.0000 | 0.0000 | 1.0000 |
| task_write no-route-label | 2227 | 0.0000 | 0.0000 | 0.00000 | 0.0000 | 0.0000 | 0.0000 |

Interpretation:

- EXP-009 now has a credit-conservative learned-routing pilot: student route loss uses teacher gates rather than parser labels and matches the teacher on the 2k RULER-style benchmark.
- The no-route-label task+write control collapses to no writes and fails, reinforcing that task loss plus sparsity is insufficient in this setup.
- Boundary: teacher itself remains calibrated; sample is small and 2k only. This is route transfer, not label-free discovery.
- The L4 session was stopped immediately after result capture to conserve credits.

### EXP-009-run-007 — RULER-style event-count W scaling pilot on cheaper GPU

Purpose: address the event-count scaling gap flagged by the skeptical auditor. Varies overwrite count W at ~4k held-out distractors to test whether sparse write rate tracks true event count while preserving retrieval. This was run credit-conservatively on L4 with shorter training/eval.

Setup: Colab L4 (`research_worker_l4af`), Python 3.12.13, Torch 2.11.0+cu128, CUDA 12.8, NVIDIA L4. `experiments.exp_009_ruler_mutable_kv.train_eval`, 400 steps, batch 2, eval_steps 2 (4 sequences per setting), train distractors 47/111/239/495/1007/2031, eval distractors 4079, num_keys=8, num_queries=4, decoy_count=8, router_only.

| W / overwrite_count | Expected true writes | Seq len | Ideal write rate | Exact | Query acc | Write rate | Notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 8 | 4219 | 0.00190 | 0.5000 | 0.8125 | 0.00190 | write rate ideal, retrieval undertrained/fails half sequences |
| 16 | 24 | 4443 | 0.00540 | 1.0000 | 1.0000 | 0.00540 | exact, ideal write rate |
| 32 | 40 | 4667 | 0.00857 | 1.0000 | 1.0000 | 0.00857 | exact, ideal write rate |

Interpretation:

- For W=16 and W=32, retrieval remains exact and write rate matches the true event count almost exactly.
- W=0 also matches ideal write rate but is not retrieval-robust under this short 400-step L4 pilot. This is likely an optimization/sample issue rather than a route-count issue, but it should be treated as a negative/partial result until rerun.
- This partially closes event-count scaling: W=16/32 positive, W=0 unresolved. The experiment is small (4 eval sequences per setting) and should not be overclaimed.
- The L4 session was stopped immediately after result capture to conserve credits.

### EXP-010-run-001 — Kaggle span scaling feasibility pilot

Purpose: verify whether Kaggle P100 with `--setup-p100-torch` can run EXP-009/EXP-010 span-scaling style PyTorch missions, and obtain a tiny undertrained same-window dense-vs-routed feasibility readout at 4k/8k plus routed 16k feasibility.

Backend/provenance: Kaggle kernel `saipittala/exp010-span-kaggle-001`; initial image Python 3.12.13, Torch 2.10.0+cu128, CUDA 12.8, Tesla P100-PCIE-16GB; runner prepended `torch==2.5.1` install with cu121 extra index. The compatible Torch install completed successfully and subsequent PyTorch commands ran on CUDA. Code hashes are in `gpu/results/EXP-010-run-001.md`.

This run intentionally used only 80 training steps, batch 1, eval_steps 1 and is **not headline accuracy evidence**.

| Setting | Seq len | Model | Exact | Query acc | Write rate | Train ms/step | Interpretation |
|---|---:|---|---:|---:|---:|---:|---|
| 4k | 4275 | dense | 0.0000 | 0.0000 | 0.99813 | 3027.6 | dense all-token mutation fails under tiny training |
| 4k | 4275 | calibrated_sparse | 0.0000 | 0.5000 | 0.01146 | 3620.8 | undertrained; route fires on values plus some distractors |
| 8k | 8371 | dense | 0.0000 | 0.0000 | 0.99904 | 3027.6 | dense all-token mutation fails under tiny training |
| 8k | 8371 | calibrated_sparse | 0.0000 | 0.2500 | 0.01207 | 3620.8 | undertrained |
| 16k | 16563 | calibrated_sparse | 0.0000 | 0.0000 | 0.02759 | 7145.0 | Kaggle can run 16k but 80 steps is far too little |

Interpretation:

- Kaggle is now usable as a PyTorch GPU backend for these experiments when `--setup-p100-torch` is used.
- P100 is substantially slower than Colab A100/L4; 16k sparse training step time was ~7.1s/step.
- Accuracy is undertrained and should not be used as scientific evidence; it only informs backend feasibility and runtime sizing.
- Next: run a stronger Kaggle span pilot with more steps, then decide whether a headline 16k run requires Colab as last resort.

### EXP-010-run-002 — Kaggle stronger span scaling pilot

Purpose: stronger Kaggle-first span-scaling pilot for the thesis that memory admission, not window size alone, controls reliability. This run uses the same EXP-009 RULER-style mutable KV task family and compares dense all-token memory mutation vs calibrated sparse/routed mutation at 4k and 8k, plus a routed 16k feasibility check.

Backend/provenance: Kaggle kernel `saipittala/exp010-span-kaggle-002`; P100-compatible setup via `scripts/run_gpu_mission_kaggle.py --setup-p100-torch`, which prepended `torch==2.5.1+cu121`. Initial image reports Python 3.12.13, Torch 2.10.0+cu128, CUDA 12.8, Tesla P100; mission commands ran after the compatible Torch install. Code hashes are in `gpu/results/EXP-010-run-002.md`.

Settings: command 1 used 300 steps, batch 1, eval_steps 2, train distractors through 4079, eval distractors 4079/8175. Command 2 used 400 steps, batch 1, eval_steps 2, train distractors through 8175, eval distractors 16367. Each eval has 2 sequences; each sequence has 8 query decisions.

| Span | Seq len | Model/policy | Exact | Query acc | Write rate | Train ms/step | Interpretation |
|---|---:|---|---:|---:|---:|---:|---|
| 4k | 4275 | dense all-token mutation | 0.0000 | 0.5000 | 0.99813 | 2713.1 | same window, dense memory interferes |
| 4k | 4275 | routed sparse mutation | 1.0000 | 1.0000 | 0.00281 | 3572.7 | exact, event-count writes |
| 8k | 8371 | dense all-token mutation | 0.0000 | 0.5000 | 0.99904 | 2713.1 | same window, dense memory interferes |
| 8k | 8371 | routed sparse mutation | 1.0000 | 1.0000 | 0.00143 | 3572.7 | exact, event-count writes |
| 16k | 16563 | routed sparse mutation | 1.0000 | 1.0000 | 0.00072 | 5979.6 | 16k routed feasibility exact, small eval |

Ideal event rates: 12/4275=0.00281, 12/8371=0.00143, 12/16563=0.00072.

Interpretation:

- This is the cleanest current same-window memory-policy contrast: dense and routed sparse see the same 4k/8k contexts, but dense writes almost every token and fails exact, while routed sparse writes at the event-count rate and is exact.
- 16k routed sparse is feasible and exact in this small Kaggle pilot, with write rate equal to the 12-event ideal.
- Caveats: eval sample is small (2 sequences/span), dense 16k baseline is not included, routing is calibrated, and this remains RULER-style synthetic templates. Treat as a strong pilot supporting the thesis, not the final robust span-scaling figure.

### EXP-011-run-001 — Kaggle hard anti-shortcut span pilot

Purpose: Kaggle-first hard anti-shortcut pilot testing whether the EXP-010 dense-vs-routed memory-policy contrast survives harder RULER-style decoys. This run uses same-window 4k/8k dense vs calibrated sparse/routed policies with `hard_decoy_templates`, doubled decoys, and high value-distractor pressure.

Backend/provenance: Kaggle kernel `saipittala/exp011-hard-span-001`; launched with `scripts/run_gpu_mission_kaggle.py EXP-011-run-001 --setup-p100-torch --slug exp011-hard-span-001 --title "EXP011 Hard Span 001" --timeout 9000 --poll-seconds 180`. Initial image reports Python 3.12.13, Torch 2.10.0+cu128, CUDA 12.8, Tesla P100; mission commands ran after compatible `torch==2.5.1+cu121` install. Code hashes are in `gpu/results/EXP-011-run-001.md`.

Settings: 350 steps, batch 1, eval_steps 2, `--hard-decoy-templates`, `--decoy-count 16`, `--value-distractor-frac 0.5`, `--num-keys 8`, `--num-queries 4`, `--overwrite-count 4`, `--query-after-overwrites`, route supervision 0.2, hard threshold 0.1, router_only, seed 210. Eval sample: 2 sequences/span.

| Span | Seq len | Model/policy | Exact | Query acc | Write rate | Gate on distractor | Train ms/step | Interpretation |
|---|---:|---|---:|---:|---:|---:|---:|---|
| 4k | 4331 | dense all-token mutation | 0.0000 | 0.1875 | 0.99815 | 1.00000 | 3118.6 | hard decoys strongly expose dense interference |
| 4k | 4331 | routed sparse mutation | 1.0000 | 1.0000 | 0.00277 | 0.00000 | 3865.0 | exact, event-count writes |
| 8k | 8427 | dense all-token mutation | 0.0000 | 0.1875 | 0.99905 | 1.00000 | 3118.6 | hard decoys strongly expose dense interference |
| 8k | 8427 | routed sparse mutation | 1.0000 | 1.0000 | 0.00148 | 0.00006 | 3865.0 | exact, near event-count writes |

Ideal event rates: 12/4331=0.00277; 12/8427=0.00142. The routed 8k write rate is slightly above the ideal because a very small fraction of distractor positions are gated (`gate_on_distractor≈5.96e-05`).

Interpretation:

- This strengthens EXP-010: under hard decoy templates and high value-distractor pressure, bigger/same windows alone do not rescue dense all-token memory mutation.
- Routed sparse remains exact in this pilot and keeps writes near true-event rates.
- Caveats: calibrated routing, small eval sample, synthetic RULER-style templates, single seed. Next required step is multi-seed hard robustness and/or larger eval on the hardest settings.

### EXP-011-run-002 — Kaggle hard anti-shortcut multi-seed pilot

Purpose: repeat the EXP-011 hard same-window dense-vs-routed setting across seeds 211, 212, and 213. Combined with EXP-011-run-001 seed 210, this gives a four-seed pilot aggregate under hard decoy templates, doubled decoys, and 50% value-distractor pressure.

Backend/provenance: Kaggle kernel `saipittala/exp011-hard-span-002`; launched with `scripts/run_gpu_mission_kaggle.py EXP-011-run-002 --setup-p100-torch --slug exp011-hard-span-002 --title "EXP011 Hard Span 002" --timeout 18000 --poll-seconds 180`. P100-compatible Torch setup succeeded; complete logs and code hashes are in `gpu/results/EXP-011-run-002.md`.

Settings: seeds 211/212/213, each 350 steps, batch 1, eval_steps 2, `hard_decoy_templates`, `decoy-count 16`, `value_distractor_frac 0.5`, 4k/8k eval distractors. Combined with seed 210 from EXP-011-run-001, aggregate totals are 4 seeds x 2 spans x 2 eval sequences = 16 sequences and 128 query decisions per policy.

| Policy | Aggregate exact | Aggregate query acc | Seq failures | Query failures | Mean 4k write rate | Mean 8k write rate |
|---|---:|---:|---:|---:|---:|---:|
| dense all-token mutation | 0.0000 | 0.3203 | 16/16 | 87/128 | 0.99815 | 0.99905 |
| calibrated routed sparse | 1.0000 | 1.0000 | 0/16 | 0/128 | 0.00280 | 0.00154 |

Per-seed dense query accuracy varied (0.125--0.5), but every dense eval row had exact_match=0.0. Every routed sparse eval row had exact_match=1.0 and query_accuracy=1.0. Routed sparse write rates stay close to the 12-event ideals (12/4331=0.00277; 12/8427=0.00142), with tiny extra distractor gating in some 8k runs.

Interpretation:

- This partially closes the hardest anti-shortcut multi-seed stress requirement for the controlled RULER-style setting: dense all-token memory mutation consistently fails, while calibrated routed sparse is robust across four seeds in the small eval aggregate.
- Caveats: eval size is still pilot-level, routing is calibrated, and the benchmark remains synthetic RULER-style rather than official scoring.

### EXP-012 bridge artifact — held-out hard 4k JSONL and symbolic baselines

Purpose: improve the RULER-style bridge without claiming official benchmark status. Generated `data/exp009_ruler_style/heldout_hard_4k.jsonl` with 128 examples, seed 1001, distractor_count 4079, hard decoy templates, 16 decoys, overwrite_count 4, and value_distractor_frac 0.5. Evaluated symbolic baselines with `experiments.exp_009_ruler_mutable_kv.evaluate_jsonl_baselines`.

| Baseline | Accuracy | Exact match | Meaning |
|---|---:|---:|---|
| latest_true | 1.0000 | 1.0000 | oracle parser for true-write semantics |
| first_true | 0.5088 | 0.0000 | overwrite-insensitive reader fails |
| latest_any_key_value | 0.7178 | 0.0156 | key/value shortcut reader is fooled by decoys |

Interpretation: the hard export is auditable in a standard text/JSONL QA shape and includes shortcut-failure baselines. Boundary: RULER-style only, not official RULER harness/scoring.

### EXP-010-run-003/004 — 16k dense-vs-routed Kaggle launch attempts failed before execution

Purpose: close the remaining 16k same-window dense-vs-routed gap on Kaggle P100 by training dense and calibrated routed sparse at seq_len≈16k. Both attempts failed at Kaggle `SaveKernel` before any scientific command ran:

- EXP-010-run-003, kernel `saipittala/exp010-span-kaggle-003`: HTTP 400 Bad Request on `SaveKernel`, followed by 404 status/log polling.
- EXP-010-run-004 retry with new slug `saipittala/exp010-span-kaggle-004`: same HTTP 400 Bad Request on `SaveKernel`.

Interpretation: no scientific result. Current 16k evidence remains EXP-010-run-002 routed-sparse-only exact pilot. Do not treat 16k dense comparison as closed. Next action: inspect Kaggle API/runner metadata or reduce bundle/mission complexity before retry; use Colab only if Kaggle remains blocked and the 16k dense baseline becomes a headline requirement.

### EXP-010 runner fix and EXP-010-run-005 — 16k same-window dense-vs-routed pilot

After generating the held-out JSONL bridge, EXP-010-run-003/004 failed at Kaggle `SaveKernel` with HTTP 400 before execution. Diagnosis: the Kaggle runner bundle had grown after adding local `data/` artifacts; `scripts/run_gpu_mission_kaggle.py` was patched to exclude `data` alongside docs/paper/codex outputs. A local bundle check after the patch produced a 414,249-byte zip and confirmed no `data/` entries.

EXP-010-run-005 then passed on Kaggle kernel `saipittala/exp010-span-kaggle-005` using `--setup-p100-torch`. Complete logs and code hashes are in `gpu/results/EXP-010-run-005.md`.

Settings: 250 steps, batch 1, eval_steps 2, seed 204, eval_distractors 16367, seq_len 16563, dense and calibrated_sparse trained/evaluated on the same 16k RULER-style context.

| Span | Seq len | Model/policy | Exact | Query acc | Write rate | Train ms/step | Interpretation |
|---|---:|---|---:|---:|---:|---:|---|
| 16k | 16563 | dense all-token mutation | 0.0000 | 0.3750 | 0.99952 | 5116.7 | same 16k window, dense recurrent interference in this setup |
| 16k | 16563 | routed sparse mutation | 1.0000 | 1.0000 | 0.00072 | 6286.4 | exact, event-count writes |

Ideal routed event rate: 12/16563=0.00072.

Interpretation:

- This closes the missing 16k same-window pilot contrast: both policies receive the 16k context; dense all-token memory mutation fails exact while routed sparse remains exact with event-rate writes.
- Caveats: small eval sample (2 sequences), calibrated route, synthetic RULER-style templates, and P100 timing is training-loop timing rather than optimized inference speed.

### EXP-012 bridge update — single-query RULER-style JSONL

Purpose: address the bridge gap by converting the EXP-009 stream export into a more common long-context QA row shape: one query per JSONL row with `context`, `question`, `answers`, and `outputs` fields. Added `--one-query-per-row` to `experiments.exp_009_ruler_mutable_kv.export_ruler_style` and updated the symbolic evaluator to score the current/final query for single-query rows.

Generated `data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl`: 1024 rows from 128 hard heldout examples (8 queries/example), seed 1001, distractor_count 4079, hard decoys, decoy_count 16, overwrite_count 4, value_distractor_frac 0.5.

| Baseline | Accuracy | Exact match | Meaning |
|---|---:|---:|---|
| latest_true | 1.0000 | 1.0000 | oracle true-write parser verifies semantics |
| first_true | 0.5088 | 0.5088 | fails overwrite tracking |
| latest_any_key_value | 0.7178 | 0.7178 | shortcut reader is confused by decoys |

Boundary: still RULER-style and synthetic, not official RULER harness/scoring.

### EXP-012-run-001 — Route-supervision ablation pilot

Purpose: directly address the Terra/skeptical-verifier confound that routed sparse success uses privileged route supervision. This Kaggle P100 pilot compares the same hard 4k/8k setting with route supervision (`--route-supervision 0.2`) versus no route supervision (`--route-supervision 0.0`), keeping the write penalty and hard threshold fixed.

Backend/provenance: Kaggle kernel `saipittala/exp012-route-ablation-001`, launched with `scripts/run_gpu_mission_kaggle.py EXP-012-run-001 --setup-p100-torch --slug exp012-route-ablation-001 --title "EXP012 Route Ablation 001" --timeout 12000 --poll-seconds 180`. Complete logs and code hashes in `gpu/results/EXP-012-run-001.md`.

Settings: hard_decoy_templates, decoy_count 16, overwrite_count 4, value_distractor_frac 0.5, seed 214, 350 steps, batch 1, eval_steps 2, eval_distractors 4079/8175, router_only, hard_threshold 0.1.

| Route supervision | Seq len | Exact | Query acc | Write rate | Gate on value | Gate on distractor | Interpretation |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.2 | 4331 | 1.0000 | 1.0000 | 0.00277 | 1.0000 | 0.0000 | supervised/calibrated route exact |
| 0.2 | 8427 | 1.0000 | 1.0000 | 0.00142 | 1.0000 | 0.0000 | supervised/calibrated route exact |
| 0.0 | 4331 | 0.0000 | 0.0000 | 0.00358 | 0.0000 | 0.00361 | route selects sparse distractors, not values |
| 0.0 | 8427 | 0.0000 | 0.0000 | 0.00249 | 0.0000 | 0.00250 | route selects sparse distractors, not values |

Interpretation:

- This supports the claim boundary: current success is not label-free route discovery. With the same task, write penalty, threshold, and windows, removing route supervision collapses retrieval and gates no true value tokens.
- It also separates "sparse budget" from "correct sparse admission": the no-supervision model remains sparse but writes the wrong positions.
- Caveats: single-seed pilot, small eval, and still synthetic RULER-style.

### EXP-010-run-006 — Larger-eval 4k/8k/16k same-window contrast

Purpose: respond to the skeptical critique that EXP-010 16k and span pilots used only `eval_steps=2`. This Kaggle-first run repeats the same-window dense-vs-routed contrast at 4k/8k/16k with `eval_steps=8`, batch 1, i.e. 8 eval sequences and 64 query decisions per span per policy.

Backend/provenance: Kaggle kernel `saipittala/exp010-span-kaggle-006`, launched with `scripts/run_gpu_mission_kaggle.py EXP-010-run-006 --setup-p100-torch --slug exp010-span-kaggle-006 --title "EXP010 Span Kaggle 006" --timeout 18000 --poll-seconds 180`. Complete logs and code hashes in `gpu/results/EXP-010-run-006.md`.

Settings: 300 train steps, batch 1, seed 205, train_distractors through 8175, eval_distractors 4079/8175/16367, decoy_count 8, overwrite_count 4, value_distractor_frac 0.25, router_only, route_supervision 0.2, hard_threshold 0.1.

| Span | Seq len | Policy | Exact | Query acc | Seq failures | Query failures | Write rate | Train ms/step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 4k | 4275 | dense all-token | 0.0000 | 0.46875 | 8/8 | 34/64 | 0.99813 | 5154.0 |
| 4k | 4275 | routed sparse | 1.0000 | 1.00000 | 0/8 | 0/64 | 0.00281 | 6500.5 |
| 8k | 8371 | dense all-token | 0.0000 | 0.484375 | 8/8 | 33/64 | 0.99904 | 5154.0 |
| 8k | 8371 | routed sparse | 1.0000 | 1.00000 | 0/8 | 0/64 | 0.00143 | 6500.5 |
| 16k | 16563 | dense all-token | 0.0000 | 0.46875 | 8/8 | 34/64 | 0.99952 | 5154.0 |
| 16k | 16563 | routed sparse | 1.0000 | 1.00000 | 0/8 | 0/64 | 0.00073 | 6500.5 |

Aggregate across 4k/8k/16k: dense all-token fails 24/24 sequences and 101/192 query decisions while routed sparse has 0/24 sequence failures and 0/192 query failures. Routed write rates match/near event-count ideals (12/L), with a tiny 16k distractor gate rate `7.56e-06`.

Interpretation:

- This materially strengthens EXP-010 span scaling: the same-window memory-policy contrast survives larger eval at all three spans.
- Caveats remain: calibrated route, synthetic RULER-style templates, limited eval size compared with final benchmark standards, and sequential prototype.

### EXP-011-run-003 — Larger-eval hard anti-shortcut contrast

Purpose: respond to the critique that EXP-011 hard anti-shortcut robustness used small evals. This Kaggle-first run repeats the hard 4k/8k same-window dense-vs-routed setting with `eval_steps=8`, batch 1: 8 eval sequences and 64 query decisions per span per policy.

Backend/provenance: Kaggle kernel `saipittala/exp011-hard-span-003`, launched with `scripts/run_gpu_mission_kaggle.py EXP-011-run-003 --setup-p100-torch --slug exp011-hard-span-003 --title "EXP011 Hard Span 003" --timeout 12000 --poll-seconds 180`. Complete logs and code hashes in `gpu/results/EXP-011-run-003.md`.

Settings: 350 train steps, seed 215, hard_decoy_templates, decoy_count 16, value_distractor_frac 0.5, train_distractors through 4079, eval_distractors 4079/8175, router_only, route_supervision 0.2, hard_threshold 0.1.

| Span | Seq len | Policy | Exact | Query acc | Seq failures | Query failures | Write rate | Gate on distractor |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| hard 4k | 4331 | dense all-token | 0.0000 | 0.515625 | 8/8 | 31/64 | 0.99815 | 1.00000 |
| hard 4k | 4331 | routed sparse | 1.0000 | 1.000000 | 0/8 | 0/64 | 0.00280 | 0.000029 |
| hard 8k | 8427 | dense all-token | 0.0000 | 0.500000 | 8/8 | 32/64 | 0.99905 | 1.00000 |
| hard 8k | 8427 | routed sparse | 0.8750 | 0.984375 | 1/8 | 1/64 | 0.00147 | 0.000045 |

Interpretation:

- Dense all-token mutation again fails every hard-decoy sequence while writing nearly every token.
- Routed sparse remains very strong but not flawless under the larger hard 8k eval: one sequence/query failure appears despite gate_on_value=1.0 and near-event write rate.
- Combined with EXP-011-run-001/002, the hard-decoy evidence should be phrased as robust/near-perfect rather than absolute at larger eval scale. This is a useful conservative correction.

### EXP-012 bridge baseline hardening — fairer symbolic controls

Purpose: improve the official/near-official benchmark bridge and fair-baseline package without spending GPU. The JSONL evaluator now reports additional shortcut controls beyond `first_true` and `latest_any_key_value`: `majority_true` (frequency over true facts), `latest_global_value` (key-agnostic latest V-token recency), and `latest_true_ignore_key` (parses true writes but ignores key binding). These are local no-Torch audits of `data/exp009_ruler_style/heldout_hard_4k*.jsonl`.

Updated single-query bridge results over 1024 rows: oracle `latest_true` remains exact=1.0; `first_true` exact=0.5088; `majority_true` exact=0.5117; `latest_any_key_value` exact=0.7178; `latest_global_value` exact=0.5078; `latest_true_ignore_key` exact=0.5576. Multi-query 128-example exact matches remain 0.0 for first/majority/global/ignore-key controls and 0.0156 for any-key/value shortcut.

Interpretation: the RULER-style bridge is now harder to dismiss as solved by trivial recency, key-agnostic parsing, first-write, frequency, or decoy-as-write symbolic heuristics. Boundary remains unchanged: this is still an official-shape/auditable bridge, not official RULER harness scoring or neural benchmark performance.

### EXP-012 bridge hardening — RULER-compatible manifest fields

A read-only inspection of the upstream NVIDIA RULER repository showed that generated JSONL manifests commonly include `index`, `input`, `outputs`, `length`, `length_w_model_temp`, and `answer_prefix`. The EXP-009 JSONL exporter now emits those fields for both multi-query and single-query bridge rows while preserving audit metadata (`context`, `question`, `answers`, `query_key`, overwrite trace/config where applicable). `docs/paper_assets/official_ruler_bridge_note.md` records the upstream files inspected, field mapping, safe/unsafe claims, and the remaining official-scoring blocker. Safe claim: official-shape/RULER-compatible bridge artifact. Unsafe claim: official RULER benchmark score.

### Kaggle runner bundle fix and qgpu003 smoke

Diagnosis: recent quick Kaggle pushes failed with HTTP 400 `SaveKernel` after `paper_ingredients/` accumulated large local JSONL artifacts. The Kaggle runner excluded `data/`, docs, paper, and result directories but not `paper_ingredients/` or `papers/`, causing the embedded bundle to include a 61MB JSONL and a PDF. `scripts/run_gpu_mission_kaggle.py` now excludes `paper_ingredients` and `papers`; `tests/test_scaffold.py` checks these exclusions. Local bundle size dropped to ~107KB. Smoke mission `gpu/results/qgpu003.md` passed on Kaggle and reported `GPU=Tesla P100-PCIE-16GB`, confirming the runner push path works again.

### RULER bridge length-accounting correction

Auditor feedback noted that the prior `length` fields counted EXP-009 segments, not text/model tokens. The exporter now writes `length` as a whitespace-token approximation, `length_w_model_temp=length+1`, `length_unit='whitespace_tokens'`, and `segment_length` for the original EXP-009 part count. This remains not official RULER tokenizer accounting, but avoids conflating segment counts with benchmark token lengths.

### EXP-009 evaluator robustness metrics added

`experiments/exp_009_ruler_mutable_kv/train_eval.py` now reports explicit eval counts in addition to mean exact/query accuracy: `n_sequences`, `sequence_failures`, `n_queries`, `query_failures`, and `ideal_write_rate`. This addresses the next 16k-hard robustness requirement by making future result logs directly auditable rather than requiring failure counts to be inferred from means and eval batch sizes. No GPU was used for this code hardening.

### EXP-013-run-001 — hard-decoy calibrated sparse 16k robustness pilot

Purpose: address the active goal's stronger 16k hard-setting robustness target with a Kaggle-first sparse-only pilot, avoiding Colab. This run uses EXP-009 mutable-KV with `hard_decoy_templates`, `decoy-count 16`, `value_distractor_frac 0.5`, calibrated/router-only sparse admission, train distractors through 8k, and held-out eval at 16k.

Backend/provenance: Kaggle kernel `saipittala/exp013-hard16k-001`, launched with `scripts/run_gpu_mission_kaggle.py EXP-013-run-001 --setup-p100-torch --slug exp013-hard16k-001 --title "EXP013 Hard16k 001" --timeout 7200 --poll-seconds 180`. Runner bundle was fixed before launch to exclude `paper_ingredients/` and `papers/`; `qgpu003` smoke passed. Full result and code hashes are in `gpu/results/EXP-013-run-001.md`. No Colab session was used.

Result: calibrated_sparse at seq_len16619 achieved exact_match=1.0 and query_accuracy=1.0 over n_sequences=8 / n_queries=64 with sequence_failures=0 and query_failures=0. Write rate was 0.0007220651, matching ideal_write_rate 12/16619=0.0007220651; gate_on_value=1.0 and gate_on_key/gate_on_distractor=0.0. Training time on Kaggle P100 after setup was ~6825 ms/step.

Interpretation: this materially improves the hard-setting 16k story: calibrated sparse memory admission remains exact at 16k under hard decoys in a larger pilot eval. Boundary: single seed, sparse-only, calibrated route, synthetic/RULER-style prototype; dense 16k failure is inherited from EXP-010 non-hard and hard 4k/8k EXP-011 rather than rerun in this exact hard-16k setting. Next if spending more compute: sparse-only replication seeds 217/218 or hard teacher-student route transfer.

### EXP-013-run-002 — hard-decoy teacher-student route transfer through 16k

Purpose: address the less-privileged routing target with a Kaggle-first teacher-student route-transfer pilot under the hard decoy setting and 16k evaluation. The student receives route supervision only from teacher gates, not parser `route_target`; the teacher remains parser-calibrated. A task+write sparse negative control receives no parser or teacher route labels.

Backend/provenance: Kaggle kernel `saipittala/exp013-teacher16k-002`, launched with `scripts/run_gpu_mission_kaggle.py EXP-013-run-002 --setup-p100-torch --slug exp013-teacher16k-002 --title "EXP013 Teacher16k 002" --timeout 9000 --poll-seconds 180`. Full result and code hashes are in `gpu/results/EXP-013-run-002.md`. No Colab session was used.

Settings: EXP-009 mutable KV, `hard_decoy_templates`, `decoy-count 16`, `value_distractor_frac 0.5`, train distractors through 8k, eval at seq_len4331/8427/16619, 4 eval sequences / 32 queries per span. Teacher steps=350, student steps=350, hard teacher threshold=0.1, `route_combine=router_only`, `include_task_write`.

Results: teacher_calibrated and student_teacher_distilled were exact at 4k/8k/16k: exact_match=1.0, query_accuracy=1.0, sequence_failures=0/4, query_failures=0/32 at each span, with write_rate exactly matching ideal event rates (0.0027707, 0.0014240, 0.0007221) and gate_on_value=1/key=0/distractor=0. The task_write negative control failed completely at all spans: exact_match=0, query_accuracy=0, sequence_failures=4/4, query_failures=32/32, gate_on_value=0, and tiny distractor-only write rates.

Interpretation: this materially strengthens the routing story. It shows hard-decoy route transfer from a calibrated teacher through 16k, while no-route-label task+sparsity training fails. Boundary: not label-free route discovery; the teacher is still parser-calibrated, eval is single-seed/small, and the task remains controlled/RULER-style synthetic. Safe claim: teacher-gate route transfer works in a hard 16k pilot and is less privileged than direct parser labels for the student. Unsafe claim: label-free routing solved.


### EXP-014-frozen-weak-8k-001 — frozen 8k no-parser-label generalization follow-up (Vast.ai)

Purpose: close the audit's top open gap (one clean generalization jump on the frozen JSONL protocol). The EXP-009-frozen-weak-kaggle-regen-003 recipe (weak-candidate teacher, 350 steps; no-parser-route-target student distillation, 350 steps; batch 1) was retrained with a <=4079-distractor curriculum and scored on the locked heldout_hard_8k.jsonl split (SHA-256 29d4e8a3...; 64 rows / 512 outputs), against the locked 8k control bar latest_any_key_value acc=0.6875 exact=0.015625. INCLUDE_TASK_WRITE=1 adds the no-route-label negative control. First Vast.ai-backed mission: RTX 3090 at $0.1412/hr (<=15c/hr policy), runner scripts/run_gpu_mission_vast.py.

Backend/provenance: Kaggle-free; vast.ai instance 48400846, image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime, torch 2.6.0+cu124, CUDA available. Full result and code hashes in gpu/results/EXP-014-frozen-weak-8k-001.md; artifacts under gpu/results/EXP-014-frozen-weak-8k-001_artifacts/gpu_results/.

Results: student_teacher_distilled_frozen accuracy=0.9980 (511/512), exact_match=0.9844 (63/64 sequences), mean_write_rate=0.0014629 vs ideal_write_rate=0.0014240 (event-count tracking), route precision/recall/F1 = 0.9734/1.0000/0.9865, route_exact_event_set_match=0.75, invalid_predictions=0, student_uses_parser_route_target=false, teacher_label_source=weak_candidates. The task_write_frozen negative control failed completely: accuracy=0.0156, exact_match=0.0. Breakthrough gate: ok=true ("Student beats frozen controls and passes configured route-quality").

Interpretation: the frozen weak-candidate result is not a 4k-only artifact. With training capped at <=4k lengths and evaluation at the locked frozen 8k span, the no-parser-label student beats the strongest non-privileged shortcut control by +0.31 accuracy and ~63x exact-match, while writing at the true event rate. This upgrades the paper claim from "works on one locked split" to "the admission-control principle survives a 2x length jump under identical protocol and controls." Boundary: still synthetic RULER-style templates; single seed; teacher remains weak-candidate calibrated (not label-free route discovery).


### EXP-014-dense-baseline-001 — learned dense frozen baseline at locked 4k (Vast.ai)

Purpose: add one reviewer-grade learned baseline under the identical frozen protocol, killing the "a normal learned dense model does this too" objection. Dense mode trains with CE loss only (all-token writes, no route), and was given MORE compute than the sparse student (600 steps x batch 4 = 2400 sequences vs 350).

Backend/provenance: Vast.ai RTX 4070 Ti SUPER at $0.1268/hr (<=15c/hr policy), image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime. The mission completed its locked-4k arm (train + full frozen eval); the 8k arm was spun off to EXP-014-dense-baseline-8k-001 after per-step timing showed the combined mission would exceed its wall clock. Artifacts: gpu/results/dense_run2_fetch/learned_dense_4k_report.json (+predictions/checkpoint); runner log codex_outputs/exp014_dense_baseline_001_run2.log.

Results (locked heldout_hard_4k.jsonl, SHA-pinned, external fixed scoring): learned_dense accuracy=0.5078 (520/1024), exact_match=0.0000, mean_write_rate=0.9982, invalid_predictions=0. Comparison: frozen no-parser-label student acc=1.000 exact=1.000 write=0.0028; strongest non-privileged shortcut control latest_any_key_value acc=0.7178 exact=0.0156.

Interpretation: a learned dense model with 6.9x the student's sequence budget fails catastrophically under hard decoys and overwrites - below even the trivial shortcut control - because writing at every token lets decoys corrupt persistent memory. Admission control, not parameterization capacity or compute, is the load-bearing ingredient. Boundary: single seed; synthetic RULER-style scope; dense uses the same d_model/d_key/d_value family as the routed model.


### EXP-014-dense-baseline-8k-001 — learned dense frozen baseline at locked 8k (completion arm)

Completes the dense pair after the combined mission hit its wall clock post-4k-arm. Identical protocol: CE-only dense training, 600 steps x batch 4 (<=4079-distractor curriculum), scored on locked heldout_ruler... heldout_hard_8k.jsonl (SHA 29d4e8a3...) under the frozen scorer.

Results: learned_dense accuracy=0.5059 (259/512), exact_match=0.0000, mean_write_rate=0.9991, invalid_predictions=0. Comparison at 8k: no-parser-label student acc=0.9980 exact=0.9844 write=0.00146.

Interpretation: dense failure is length-invariant (4k: 0.5078/0.000; 8k: 0.5059/0.000) while routed sparse stays near-exact at both spans. The admission-control gap does not close with longer training or longer contexts.

### EXP-015-self-routing-4k-001 — label-free route discovery attempt (honest negative)

First supervision-free routing attempt: task CE + annealed symmetric write-budget pressure only (no parser, teacher, or weak-candidate labels anywhere). Budget annealing mechanically works (gate_mean tracked 0.62 -> 0.158 as target annealed to 0.0042), but gates stall at uniform partial writes ~34x the ideal event rate; frozen eval on locked 4k split: accuracy=0.5068, exact_match=0.0, write_rate=0.0959, route_f1=0.0561 - dense-level accuracy with partial writes.

Interpretation: task-loss gradient plus global budget pressure cannot solve admission credit assignment in this setting; without an information source identifying candidate events, the router cannot separate true writes from hard decoys. This quantifies why the weak-candidate teacher -> gate distillation path is necessary and upgrades the paper motivation from assertion to measured negative control. Boundary: single attempt/seed; other label-free objectives (e.g., reconstruction or contrastive auxiliaries) remain untested.


### EXP-016-ruler-official-4k/8k-001 — zero-shot transfer to the official RULER NIAH template surface family

Closes most of the official-surface blocker. New locked splits render the official NVIDIA/RULER NIAH
template surface family through the documented deterministic surface-to-id mapping
(`text_tokenizer.py` official regexes; documented deviations include `K<i>` key names, values from
the 64-value vocabulary as digits, and synthetic filler instead of Paul Graham essays). Splits are
SHA-pinned: 4k `699731bf...` (128 rows), 8k `b72d9038...` (64 rows); protocol reports are recomputed
on that surface family under the locked scorer, and grammar-bound shortcut controls score `0.0`
there by construction.

Results (score-only, zero-shot; no retraining): 4k official surface `0.9922/0.9922` with write
rate `0.0029`; 8k official surface `1.0000/1.0000` with write rate `0.0014` (= ideal oracle);
route F1 is `1.0` at both spans.

Interpretation: the frozen no-parser-label students transfer strongly to the official template
surface family under the documented mapping and locked scorer. Boundary: this is still not the
official RULER harness end-to-end generative evaluation; value vocabulary, filler corpus, and key
names deviate as documented, and LongBench remains out of scope for classifier heads.


### EXP-017-fla-official-bridge-4k-001 — official FLA kernel integration + honest timing baseline

Achieves mechanical integration with the OFFICIAL flash-linear-attention chunkwise gated-delta-rule kernel (the production Gated DeltaNet kernel): both a dense arm (full 4096-token sequence) and a routed arm (event subsequence) execute on fla triton kernels on vast.ai RTX 4080S. API friction resolved and documented (keyword-only args, output_final_state=True, C compiler required for triton JIT - image needs build-essential).

Measurement iteration 3 (warm kernels, oracle-rate event selection at 12/4096 = 0.32%):
- wall_clock dense=0.0218s vs routed=0.0368s -> naive event-GATHER is 0.59x (slower) than chunked dense despite 300x fewer fed tokens;
- state-exactness criterion (routed vs UNGATED dense final state) is invalid by construction: with random untrained projections, filler tokens legitimately write in the dense arm, so states must differ; a valid criterion requires comparing against gated-dense (dense kernel + suppressed filler writes) or trained models;
- earlier 1477x "speedup" from iteration 1 was a triton-JIT-warmup artifact inside the timed region and is retracted.

Interpretation: this is the measured systems boundary of the project. Production chunkwise kernels amortize per-token cost so effectively that Python-level event gathering cannot beat them at realistic event rates; a genuine end-to-end sparse-systems proof requires a fused/batched-event kernel (events packed into short chunks, single launch) plus a trained router - now precisely scoped as future engineering work rather than hand-waved. Integration code ships at experiments/exp_017_fla_official_bridge/bridge.py.


### EXP-018-fla-real-integration-001 — pure-admission validated at scale; official-kernel parity blocked by low-precision internals

Three findings on vast.ai RTX 4080S (fla 0.5.2):

1. PURE ADMISSION VALIDATED AT SCALE: with alpha forced to identity (bias->+20), the frozen 4k breakthrough checkpoint scores 16/16 gold through the full model forward on locked heldout_hard_4k.jsonl. The learned decay is unnecessary; admission is the operative control. This simplifies both theory (persistence is default; admission is the only mechanism) and deployment (events-only execution is semantically exact).

2. EVENTS-ONLY PYTHON LOOP NEAR-PARITY: the O(events) sparse scan in fla write-convention (unit-norm keys, v/||k||, beta=g*||k||^2/d_key, pending-key resolved via last-key lookup) reproduces 13/16 gold predictions; the 3-row gap co-occurs with beta clamp saturation and fp32 accumulation differences. Corrected algebra vs earlier draft: beta'=g*||k||^2/d_key (not g*||k||/d_key); derivation documented here.

3. OFFICIAL KERNEL PARITY BLOCKED BY PRECISION: fla chunk_gated_delta_rule diverges from the fp32 python reference (mean state maxdiff 0.172; gold agreement 1/16) while being 24.6s/16 calls (per-shape triton respecialization). Root cause hypothesis: fla kernels are precision-first-low (bfloat16-class internals; upstream examples feed bf16), so bit-comparable fp32 parity is unattainable without kernel modification or running BOTH sides in bf16. Next concrete step: evaluate both python-reference and fla arms in bfloat16 on GPU and re-measure parity; if parity holds at bf16 tolerance, the integration-exactness claim lands at matched precision.

Boundary: events-only execution changes semantics relative to decay-everywhere training; the fact that gold accuracy holds (13-16/16) under events-only suggests inter-event decay is not load-bearing for retrieval in this regime.


### EXP-015 label-free routing ladder — attempts 2-4 (all negative, mechanism mapped)

Systematic label-free routing attempts on locked heldout_hard_4k.jsonl, identical frozen scorer. All zero route supervision.

| Attempt | Mechanism | Accuracy | Exact | Write rate | Route F1 |
|---|---|---:|---:|---:|---:|
| v1 (EXP-015-001) | soft gates + symmetric budget anneal | 0.5068 | 0.0000 | 0.096 | 0.056 |
| v2 (-002) | counterfactual forced-gate probes, regression always-on | 0.4287 | 0.0000 | 0.961 | 0.006 |
| v3 (-003) | same, regression significance-gated (\|adv\|>1e-3) | 0.0254 | 0.0000 | 0.907 | 0.006 |
| v4 (-004) | gradient-rank self-distillation (dCE/dgate rank targets after 25% warm) | 0.5039 | 0.0000 | 1.000 | 0.006 |
| reference: weak-candidate student | teacher-gate distillation | 1.0000 | 1.0000 | 0.0028 | 0.992 |

Measured diagnosis: (a) counterfactual advantage is exactly zero until the model uses memory (bootstrap problem - confirmed empirically, adv stayed < 1e-4 through step 350); (b) always-on regression toward sigmoid(0)=0.5 actively recreates the uniformity trap (v2 worst); (c) gradient ranks remain unstructured while gates are uniform (rank_loss flat ~0.75). Five families now span budget pressure, local counterfactuals, and global sensitivity ranking.

Interpretation: admission credit-assignment in this architecture has a non-trivial information requirement - task loss alone, however probed or reweighted, does not identify events before the reader is competent, and the reader cannot become competent on corrupted memory. This measured wall strengthens the paper's central claim (admission is THE bottleneck - it cannot be discovered for free) and justifies the supervision hierarchy: visible-candidate structure (weak candidates) suffices, nothing weaker tried here does.


### EXP-015-self-routing-4k-005 — STAB (attempt 5, closes the label-free ladder)

Straight-through binary admission with annealed budget cap: hard binary writes throughout (eval-matched), budget cap annealed from dense to oracle rate (write_rate tracked target exactly through training: 0.29 -> 0.004), task CE fell 7.0 -> 2.2 under tightening sparsity - the model DID learn to answer under an externally scheduled admission budget.

Frozen eval: accuracy=0.4990, exact=0.0, write_rate=0.6968, route_precision=0.0040, route_recall=1.0. Diagnosis: the CAP selected positions during training, not the router - at eval (no cap, plain threshold) 70% of gates fire and route precision is at chance (event base rate ~0.3%). The router never encoded event identity.

LADDER CONCLUSION (5 mechanisms, one consistent wall): budget-only, counterfactual probes (always-on / significance-gated), gradient-rank distillation, straight-through binary + cap. All land at accuracy 0.43-0.51 and route F1 <= 0.056 while weak-candidate distillation achieves 1.0/1.0/F1 .992. Conclusion upgraded from single-attempt failure to robust measured finding: in this architecture/task regime, admission credit-assignment cannot be self-discovered from task loss plus budget constraints by any local-probe, rank-distillation, or policy-pressure mechanism tried; it requires an event-structure prior. Visible candidate structure (weak candidates) supplies exactly that prior and suffices. Paper impact: the central claim (selective admission is THE bottleneck) is STRENGTHENED - admission is both necessary and not free to discover.


### EXP-015-self-routing-4k-006 — attempt 6: language-signal priors + STAB (negative; yields architectural diagnosis)

Operator-word embedding priors (true-op direction vs shared decoy-op direction vs frame direction for control words — word-kind separability only, no write-policy information) injected before STAB label-free training. Result: accuracy=0.4912, write_rate=0.4899, route_f1=0.0112 — same dense-level wall.

Diagnosis advanced: the failure is ARCHITECTURAL, not loss-related. The router observes only [prev_u, u] dense embeddings, which are random at init — value tokens are statistically indistinguishable from fillers by construction, so no label-free loss can carve events out of zero information. The parser-grade masks() read raw token ids; the router never did. Any real-LM router observes actual tokens with pretrained identity. Fix for attempt 7: token-aware router observation (token-type features + id information in router input), then retry label-free discovery. Prediction: with token identity visible, budget+task pressure suffices.


### EXP-015-self-routing-4k-007 — attempt 7: token-aware router + priors + STAB (closes the search)

Root-cause fix attempt: router given token-type observation (filler/key/value/control one-hot concatenated to [prev_u,u]; Config.router_token_features), plus operator-word embedding priors, plus STAB binary budget pressure. Rationale: attempts 1-6 used a router blind to token identity (random-init embeddings make value tokens indistinguishable from fillers by construction).

Result: accuracy=0.5078, exact=0.0, write_rate=0.4651, route_f1=0.0118 - identical dense-level wall.

SEARCH CONCLUSION (7 attempts, 2 observation regimes, 4 loss families, +/- language priors): label-free admission discovery consistently lands at accuracy 0.43-0.51 / route F1 <= 0.056 while weak-candidate distillation reaches 1.0/1.0/F1 .992. The task-loss landscape in this regime provides no exploitable selectivity gradient for any tested mechanism: with teacher-forced queries and 8 keys, partial-write dilution achieves moderate loss regardless of WHICH positions write, so per-position credit never sharpens. An event-structure prior is necessary; visible candidate structure is the minimal sufficient prior found. This converts the supervision hierarchy (parser > weak-candidate > none) from assertion into a measured ablation wall, and strengthens the central thesis: selective memory admission is the load-bearing ingredient precisely because it cannot be recovered for free once lost.


### EXP-018 addendum — bfloat16-matched parity attempt (structural mismatch confirmed)

Reran bridge_final integration with BOTH arms cast to bfloat16 (production GDN trains in bf16-class precision, so parity must hold at matched precision if the mapping is right). Result: mean state maxdiff 0.1728 - statistically identical to the fp32 run (0.1724) - while fla gold agreement stayed 1/16. Conclusion: the divergence is NOT precision-class; it is a structural semantic difference between fla's chunked WY-representation pipeline and the sequential reference recurrence as mapped. Since the convention mapping itself is verified exact to 1.5e-08 between our two python loops, the mismatch lives inside fla's chunked processing path (chunked WY/cumsum reordering with beta-varying rows, or an undocumented state/layout convention). Closing the fla-parity sub-front as: integration achieved (official kernels execute our routed events), exactness NOT achieved (structural, documented, reproducible harness shipped at experiments/exp_017_fla_official_bridge/bridge_final.py + eval_topk.py). Path to exactness = fla-side investigation or a custom sparse kernel, explicitly out of scope.


### EXP-015-self-routing-4k-008 — attempt 8: gradrank x token-aware combo (closes the systematic search)

Combined both post-hoc validated fixes (gradient-rank credit + token-type-aware router features). Result: accuracy=0.0352, exact=0.0, write_rate=1.0, route_f1=0.0055 - the dense-level wall again.

FINAL LADDER STATUS (8 mechanisms): budget-only (.5068), counterfactual always-on (.4287), counterfactual gated (.0254), gradrank blind (.5039), STAB binary (.4990), priors+STAB (.4912), token-aware+priors+STAB (.5078), gradrank+token-aware (.0352). All at or below dense-level reliability; all route F1 <= .056 vs weak-candidate distillation F1 .992.

The systematic search is CLOSED with a robust, mechanistically-mapped negative result across 8 mechanisms spanning 2 observation regimes, 4 credit families, and +/- language priors. Documented conclusion for the paper: admission selectivity cannot be recovered from task loss alone by any tested mechanism; an event-structure prior is necessary and visible candidate structure is minimal-sufficient. This is itself a load-bearing ablation for the central claim.


### EXP-015-self-routing-4k-009 — attempt 9: REINFORCE global-reward (final untried family; negative)

Sequence-level policy gradient: Bernoulli write-sets sampled from the router, reward R=-task CE with EMA baseline, straight-through execution, annealed budget prior. Training reward improved (-9.0 -> -4.2, policy learning SOMETHING) but frozen eval: accuracy=0.0264, exact=0.0, write_rate=0.9023, route_f1=0.0061 - dense-level with near-full writes.

MECHANISM MAP NOW COMPLETE (6 families): local counterfactual probes (v2/v3), gradient-rank distillation (v4), binary pressure via ST (v5/v7), budget anneal on soft gates (v1), language priors (+v6/v7), global-reward REINFORCE (v9). Every family lands at accuracy 0.03-0.51 / route F1 <= 0.056; weak-candidate distillation: 1.0/1.0/F1 .992. Conclusion robust: admission selectivity is not discoverable from task CE by any tested credit-assignment or pressure mechanism; an event-structure prior is necessary information.


### EXP-020-seed-replication-8k-101 — seed replication of the frozen 8k breakthrough: PASSES

Seed-101 rerun of the EXP-014 recipe (weak-candidate teacher 350 steps, no-parser-route-target student distillation 350 steps, task_write control included) on the locked heldout_hard_8k.jsonl split. Vast.ai RTX 4080S, <=$0.15/hr.

Results: student_teacher_distilled_frozen accuracy=1.0000 (512/512), exact_match=1.0000, mean_write_rate=0.0014425 vs ideal 0.0014240, route precision/recall/F1 = 0.9871/1.0000/0.9935, route_exact_event_set_match=0.8594, student_uses_parser_route_target=false. task_write negative control fails: accuracy=0.0859, exact=0.0. Breakthrough gate (run locally post-hoc, same script): ok=true, status=BREAKTHROUGH_CANDIDATE.

REPLICATION STATUS: seed-0 (.998/.984) and seed-101 (1.000/1.000) both beat the locked bar by wide margins with oracle write rates. The 8k frozen generalization result is seed-robust. Combined with the official-surface transfer (EXP-016) the headline no longer rests on a single training run.


### EXP-015 addendum — reader-first curriculum probe (local CPU, small scale)

Tested the ordering hypothesis directly: Stage A trains full model under forced-dense writes (gate_override=ones, alpha=1) for 150 steps (CE 4.4->3.0); Stage B freezes everything except the router and trains it via straight-through binary writes with annealed budget cap for 200 steps against the frozen reader. Sparse-eval accuracy showed no improvement across stage B (0.00 in reduced 150-step CPU setting). Consistent with the GPU-scale ladder: even with a reader warmed first and only the router learning, binary admission pressure does not yield selectivity at this scale without an event-structure prior. Not conclusive at full scale (reduced steps/eval), but adds no evidence that ordering alone solves the bootstrap.


### EXP-021-ruler-official-16k-001 — zero-shot official-surface transfer extends to 16k: routing exact, readout degrades

Scored the frozen 8k breakthrough checkpoint zero-shot on a newly locked official-template 16k split (heldout_ruler_official_16k.jsonl, SHA 13e6ea37..., 32 rows/32 outputs, verbatim NVIDIA niah templates via the documented surface mapping). Vast.ai RTX 4080S, ~$0.01.

Results: mean_write_rate=0.00073 vs ideal_write_rate=0.00071 (oracle), route_f1=1.000, invalid_predictions=0 - the ADMISSION mechanism transfers to 16k on official surfaces perfectly. Readout: accuracy=0.6875 (22/32), exact_match=0.6875 - graceful degradation from 1.0@8k, localizing the zero-shot limitation to value-readout generalization at longer lengths, NOT to admission.

Interpretation: the routing/admission component of the frozen policy is length-robust on official template surfaces (F1 1.0 through 16k); the residual error is in answer readout under distribution shift. This separates the two components empirically on an official benchmark surface and scopes future work precisely: improve readout generalization (e.g., trained readout or larger value vocab), keep the validated router.


### EXP-022-readout-adapt-16k-001 — readout-only adaptation refutes the readout hypothesis

Tested EXP-021's diagnosis directly: froze router+write semantics (pure admission), fine-tuned ONLY the readout path (read_out+ffn+head, 1.2M params) on a DISJOINT official-template train split (seed 2004, 48 rows @16k), evaluated on the locked 16k split (seed 2003).

Results: pre-adaptation zero-shot acc=0.8125 (events-only execution path); post-readout-adaptation acc=0.625 (overfit the 48-row train set). Readout-only tuning does NOT recover 16k accuracy.

Findings: (1) zero-shot 16k accuracy is execution-path sensitive (0.688 via model.forward full-scan vs 0.813 via events-only loop - float-order divergence at 16k depth, consistent with bf16-class fla comparisons); (2) readout adaptation overfits rather than generalizes, so the 16k limitation is not fixed by readout-only calibration. The current evidence is consistent with a residual memory interference/capacity limit at length, which remains an architecture-level future-work question rather than a cleanly isolated diagnosis. Router remains perfect throughout (route F1 1.0).


### EXP-020b-seed-replication-8k-202 — third-seed replication: PASSES perfectly

Seed-202 rerun of the EXP-014 recipe on the locked heldout_hard_8k.jsonl split (Vast.ai RTX 4080S). Results: student accuracy=1.0000 (512/512), exact_match=1.0000, mean_write_rate=0.0014 (=ideal), route_f1=0.9942, route_exact_event_set_match=0.8594.

SEED SET COMPLETE {0, 101, 202}: all three seeds beat the locked 8k bar (.688/.016) at or near perfection with oracle write rates; task_write controls fail in every run. The frozen 8k no-parser-label generalization result is now triple-replicated across training seeds.


### EXP-015 addendum — ANSWER-CONSISTENCY SEARCH (ACS): first positive label-free signal

Breakthrough in the label-free search after 6 failed gradient/probe families. Mechanism (inspired by abduction + greedy set cover + AlphaZero-style expert iteration): freeze a reader trained under fixed value-mask gating; enumerate candidate positions by value-id range only; greedily add the candidate write that most reduces task CE on the stream's queries (answer-consistency); stop at budget or zero gain. Uses ONLY task answers - no parser, teacher, weak-candidate, operator semantics, or candidate regex.

Validation (4 streams, frozen value-gate reader): greedy sets achieve precision .57/.57/.57/.71, recall .67/.67/.67/.83 vs chance precision .43 among value-candidates. Above-chance structure discovered WITHOUT any labels in any run of the search.

Why previous mechanisms failed and ACS does not: gradient methods require per-position credit through a recurrent memory (diffuse before competence - measured bootstrap); REINFORCE requires reward variance across random masks (measured flat). ACS replaces credit assignment with DISCRETE SEARCH using cheap O(events) replay - each trial evaluation costs ~13 writes instead of a 4331-step scan.

NEXT (designed, not yet run): EM loop - distill token-feature router on ACS pseudo-gates; re-run ACS with sharper reader; iterate; evaluate on locked heldout_hard_4k protocol with thresholded router. Generalization to held-out streams is the open question the frozen protocol answers directly.


### EXP-015-self-routing-4k-011 — ACS-EM (attempt 11): EM loop collapses; ladder closed at 10

Full ACS-EM implementation (greedy answer-consistency search -> BCE gate distillation -> iterate, 3 rounds x 8 streams x 80 distill steps on RTX 4070S Ti). Round-1 distillation converged (BCE .026->.0003, CE 3.3->2.3), but final frozen eval: accuracy=0.0127, exact=0.0, write_rate=0.0006, route_f1=0.0 - the router collapsed to writing ~nothing.

Diagnosis: EM instability - pseudo-gates discovered against the pre-distillation model become stale as weights move; BCE toward mostly-zero targets crushes gates globally; the loop has no fixed point near selective solutions in this regime. Combined with the type-prior-only variant (attempt 10, F1 .066), both orderings of search+distill fail.

LADDER FINAL: 11 runs / 10 configurations / 6 estimator families / 3 architectural variants - all at or below dense-level reliability (acc .03-.51, route F1 <= .066) while weak-candidate distillation achieves 1.0/F1 .992 under identical conditions.
