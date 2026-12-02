# CONTEXT — Research Experiment Loop

> **Mission (one sentence):** Prove that recurrent-memory token mixers (GDN/KDA/FG2-style delta-rule models) waste compute by mutating associative memory at every token, and that a **separate, calibrated/learned temporal write route** can preserve exact retrieval while making memory-update work scale with the number of true information-bearing events rather than total sequence length.

This is a **controlled mechanism / architecture-prototype paper** project. It is deliberately framed as a bounded scientific investigation, not a production-LLM or generic-speedup claim.

---

## 0. At-a-glance

| Dimension | Summary |
|---|---|
| **Repo** | `.` — a self-contained research loop scaffold |
| **Core question** | Can a contextual/visible write route sparsify recurrent memory writes to event-count levels without losing retrieval, across KDA-like / FG2-style / RULER-style benchmarks? |
| **Architecture role** | GDN/KDA/FG2 = Transformer-like token mixers whose memory-update site can be sparsified |
| **Compute backend** | Colab CLI (A100 primary, L4/T4/G4 for pilots) is authoritative. Kaggle P100 usable only with `--setup-p100-torch`. Local CPU = scaffolding/structure checks only (torch-free tests run; torch-dependent tests skip). |
| **Orchestration** | PrimeAgent (design/interpret) → Codex CLI (implement) → GPU worker (execute → `gpu/results/`) |
| **Current paper tier** | Controlled mechanism / architecture-prototype: **ready to write** |
| **Next-bar goal (FG1/main-track)** | Faithful FG2-GDN integration, official RULER scoring, label-free routing, or exact predicted-route sparse execution |

---

## 1. The research loop architecture

The repository is intentionally a **loop**, not a library.

```
PrimeAgent (docs + prime_status.md narrative)
   │  1. designs hypothesis + exact command line
   │  2. writes mission to gpu/missions/pending/
   │
   ▼
Codex CLI (scripts/run_codex_task.py)
   │  implements/revise code in experiments/ + tests/
   ├  (Codex CLI is "the canonical code implementation worker")
   ▼
GPU worker (Colab or Kaggle via runner scripts)
   │  1. sha256 snapshot of source files (provenance)
   │  2. bundle repo → upload to runtime
   │  3. env probe (Python/Torch/CUDA/GPU)
   │  4. execute commands (with 60s heartbeat)
   │  3. capture stdout/stderr/return codes
   ▼
gpu/results/<ID>.md   ← evidence file (status + env + commands + metrics JSON)
   │  closed by
   ▼
gpu/missions/done/    +  gpu/status/gpu_worker_status.md reset to "waiting"
   │
   ▼  (PrimeAgent reads metrics → feeds docs/paper_assets/ → paper/main.tex)
next iteration
```

**Three agent roles** (`docs/agent_contract.md`):

1. **PrimeAgent** — defines hypotheses, success criteria, writes mission files, waits for results, interprets, decides next iteration, keeps `gpu/status/prime_status.md` updated.
2. **Codex CLI** — canonical implementation of PyTorch / `torch.compile` / Triton / tests / benchmarks. **Preserves PyTorch reference implementations as the source of mathematical truth.** Adds tests/benchmarks alongside experiments. Catches the CPU-vs-GPU validation distinction.
3. **GPU Computer-Use Worker** — operates VS Code with a Colab-backed runtime, watches `gpu/missions/pending/`, syncs repo, executes on GPU, writes `gpu/results/`. Does **not** make architecture edits unless instructed.

**Golden rule** (`docs/experiment_protocol.md`): *No architecture or custom-kernel experiment is considered tested until it has executed on the Colab GPU or another real CUDA GPU under the actual PyTorch/Triton path.* This is why the `gpu/results/` tree (169 files) is part of the evidence, not just logs.

---

## 2. Repository structure

```
Research_exp/
├── AGENTS.md                          # scaffold conventions (repo is still nominally "empty")
├── README.md                          # mission overview, commands, evidence-package summary
├── CONTEXT.md                         # ← this file
├── .gitignore
├── .commandcode/                      # agent tooling (taste, etc.)
├── experiments/                       # ✅ real code: research experiment packages
│   ├── exp_001_sparse_write_router/   # foundational data + models (dependency root)
│   ├── exp_002_hierarchical_sparse_memory/
│   ├── exp_003_length_diagnostics/    # 12 diagnostic scripts (no __init__ exports)
│   ├── exp_007_sparse_kda_transformer/
│   ├── exp_008_fg2_sparse_bridge/
│   ├── exp_009_ruler_mutable_kv/      # includes torch-free export + baseline audit
│   └── .gitkeep
├── scripts/                           # ✅ orchestration & audit tooling (torch-free)
│   ├── create_gpu_mission.py          # writes a mission .md to gpu/missions/pending/
│   ├── run_gpu_mission_colab.py       # Colab CLI runner + result writer
│   ├── run_gpu_mission_kaggle.py      # Kaggle kernel runner (--setup-p100-torch)
│   ├── colab_cli_wrapper.py           # Colab CLI 0.6.0 compat shim
│   ├── run_codex_task.py              # Codex exec delegate wrapper
│   ├── check_paper_assets.py          # LaTeX/figure/result provenance sanity (torch-free)
│   └── summarize_kaggle_json_results.py   # recover JSON metrics from Kaggle log md
├── gpu/
│   ├── missions/{pending,running,done}/   # mission lifecycle (running/ just .gitkeep)
│   ├── runner/
│   │   ├── smoke_cuda.py                # canonical CUDA/Triton env probe
│   │   └── GPU_WORKER_README.md
│   ├── results/                        # 169 result files (the evidence tree)
│   └── status/
│       ├── gpu_worker_status.md        # machine state (waiting/running_colab_cli)
│       └── prime_status.md             # PrimeAgent narrative log (the "story")
├── colab/
│   ├── .gitkeep
│   └── GPU_RUNNER_SETUP.md             # 3-line Colab/VS Code connect + smoke
├── docs/
│   ├── experiment_protocol.md           # validation order, GPU reporting requirements
│   ├── agent_contract.md                # PrimeAgent / Codex / GPU-worker roles
│   ├── paper_direction.md               # candidate claim + caveats
│   ├── llm_breakthrough_push_plan.md    # 48h push plan: route learning, integration, speed
│   ├── breakthrough_benchmark_suite.md  # 5-level benchmark ladder (0=mechanism … 5=integration)
│   ├── sparse_execution_and_flop_model.md  # FLOP/speed model, microbenchmark evidence
│   ├── fg2_gdn_analysis_and_experiment_plan.md  # structural limitations of FG2-GDN
│   ├── fg2_transformer_transfer_note.md   # reframing FG2 as Transformer-like token mixer
│   ├── zero_to_one_experiment_explainer.md # the full narrative arc (EXP-000→EXP-007+)
│   ├── cross_domain_sparse_gate_ideas.md
│   ├── manuscript_results_draft.md
│   ├── paper_skeleton.md
│   ├── consolidated_claims.md           # chronological claims log EXP-001→EXP-013 (safe caveats)
│   ├── results_log.md                   # full timestamped evidence log (1700+ lines)
│   └── paper_assets/                    # 22 paper-writing assets (see §6)
├── paper/
│   ├── main.tex                         # active LaTeX draft (7-section outline)
│   ├── references.bib                   # 18 entries incl. FG2-GDN
│   ├── figures/                         # 7 SVGs (method/task/scaling/timing/etc.)
│   └── tables/                          # empty — tables inlined in main.tex
├── paper_ingredients/                   # writing package (draft + strategy + assets + key results)
│   ├── 00_START_HERE.md
│   ├── 01_draft/main.tex + references.bib
│   ├── 02_strategy_and_claims/          # audits, gap matrix, claim hierarchy
│   ├── 03_tables/                       # final tables, artifact index, reproducibility appendix
│   ├── 04_figures/                      # 8 SVGs + figure_plan
│   ├── 05_key_results/                  # raw per-run logs for EXP-007/008/009/010_011_012
│   └── 06_bridge_and_tests/             # JSONL export, baselines, no-torch tests
├── papers/                              # reference corpus
│   └── 2604.19021.{pdf,txt}             # FG2-GDN: Enhancing Long-Context Gated Delta Networks (May 2026)
├── data/
│   └── exp009_ruler_style/              # JSONL exports of the RULER-style mutable KV task
│       ├── README.md
│       ├── sample_hard.jsonl            # 3 examples
│       ├── heldout_hard_4k.jsonl        # 128 examples, seed 1001
│       ├── heldout_hard_4k_single_query.jsonl  # 1024 rows (128×8)
│       ├── heldout_hard_4k_baselines.json
│       └── heldout_hard_4k_single_query_baselines.json
├── src/                                 # ⚠️ empty scaffold — only .gitkeep placeholders
│   ├── architectures/.gitkeep
│   ├── kernels/.gitkeep
│   └── utils/.gitkeep
└── tests/                               # 7 unittest files (see §8)
    ├── test_scaffold.py
    ├── test_exp001_sparse_write_router.py   # torch-dep → skipped locally
    ├── test_exp007_decoys.py               # torch-dep → skipped locally
    ├── test_exp009_ruler_mutable_kv.py     # torch-dep → skipped locally
    ├── test_exp009_jsonl_baselines.py      # torch-free, runs locally
    ├── test_exp009_ruler_style_export.py   # torch-free, runs locally
    └── test_summarize_kaggle_json_results.py  # torch-free, runs locally
```

> **Note on `src/`:** Per `AGENTS.md`, the repo was scaffolded with an intended `src/` layout, but the **real** code lives in `experiments/`, `scripts/`, `gpu/`, `docs/`. `src/` holds only `.gitkeep` placeholders. All `tests/` imports target `experiments.*` / `scripts.*`. The `AGENTS.md` "empty repo" guidance is stale relative to the actual working tree.

---

## 3. The mathematical base

The project builds on the **delta-rule / fast-weight / KDA-GDN family** of recurrent memory models.

The baseline delta rule (per `docs/zero_to_one_experiment_explainer.md`):

```
S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
```

The sparisfied version the whole repo tests:

```
S_t = alpha_t S_{t-1} + g_t · beta_t k_t (v_t - k_t^T S_{t-1})^T
```

where `g_t` is the temporal write route (0 = skip the recurrent memory update this step, 1 = write). The FG2-GDN-style symmetric scaling view used in EXP-008:

```
k_hat = sqrt(beta) · k ;  v_hat = sqrt(beta) · v
S_t = (I - k_hat k_hat^T) · Diag(alpha) · S_{t-1} + k_hat v_hat^T
```

**Structural critique of dense writes** (the project's real launch point, from `docs/fg2_gdn_analysis_and_experiment_plan.md`):

1. Every token pays recurrent update work `O(L · d_k · d_v)`.
2. Memory is mutated even by clearly unimportant distractors.
3. There is no explicit write-budget objective.
4. The system cannot cleanly express "this token should not enter persistent memory."

**Central hypothesis:** long-context recurrent models should learn *when* to write memory (event-conditioned admission), not just parameterize *how* the write happens. FG2-GDN improves the "how"; this project attacks the "whether."

---

## 4. The experimental progression (EXP-000 → EXP-013)

Experiments are numbered sequentially but non-contiguously. Source code exists for **001, 002, 003, 007, 008, 009**; the rest (000, 004–006, 010–013) exist only as GPU result files (the source was either never committed or was absorbed into later experiments). The narrative arc lives in `docs/zero_to_one_experiment_explainer.md`.

### EXP-000 — Infrastructure smoke (no science)
Validates the GPU mission machinery: Colab upload/execute/report, CUDA/Torch/Triton probes, result-markdown writing. Establishes that **GPU execution is authoritative** before any science counts.

### EXP-001 — Sparse write-routed delta memory (foundational scaffolding)
**First real science.** Core shared package (imported by nearly every later experiment):

- `data.py`: `TokenType` enum, `SyntheticRecallConfig`, `SyntheticAssociativeRecallGenerator`, `token_type_gate_means()`.
- `models.py`: `ModelConfig`, `_DeltaMemoryBase`, `AlwaysUpdateDeltaMemory` (baseline, gate=1), `RoutedWriteDeltaMemory` (learned sigmoid MLP router → straight-through top-k hard mask).
- `train_eval.py`, `extrapolate.py`, `smoke.py`.

**Results:** Routed model achieves high accuracy on the basic 8-fact task with ~12–15% write rate vs ~98% baseline, and gates are interpretable (distractors≈0, fact≈needed, queries=0). Hard-threshold (0.1) binarization works. Length extrapolation to 128/256 collapses for both (0% accuracy) — the model had overfit one layout distribution, not one fact count.

**Key correction (in code comments):** *"value tokens now write the current value under the previous key"* — shifted the benchmark from token→token self-association to genuine KEY→VALUE binding.

### EXP-002 — Hierarchical sparse memory (clean negative)
Tests whether a two-level (fast decaying + slow protected) memory fixes the EXP-001 length-extrapolation failure. Result: **no improvement** on held-out longer lengths; the single-level routed model is sometimes better.

**Why it mattered:** ruled out a too-simple story ("just add a protected slow memory"). The failure was **not** merely facts being overwritten by distractors — it pointed at layout-distribution shift, insufficient curriculum, or route calibration.

### EXP-003 — Length diagnostics (the research program is born)
12 diagnostic scripts. Turns the loop into a genuine research program: *"why did it fail, what's the failure mode, and what fixes it?"*

**Key discoveries:**
1. **Append-only > random layouts** (`EXP-003-run-002`): inserting distractors before the query without changing fact layout preserves accuracy; random longer layouts collapse. → The failure was **layout/distribution shift**, not pure capacity.
2. **Curriculum fixes it in-distribution** (`run-006`): mixed-length training (64/128/256) gives exact retrieval with write rates scaling as `W/L` (≈31× reduction at 256).
3. **Calibration is the stability lever** (`run-010/017/018`): a small BCE term targeting the VALUE token yields perfect/exact retrieval with ideal write rates, stable across seeds. Strongest mechanism result of the early phase.
4. **Naive top-k from task loss fails** (`run-021/022`): pure write-budget pressure does not discover the right write positions — gate ranking does not align with true events. Kills the "just add a budget" story.
5. **Multi-query works** (`run-019`): 4 queries/sequence, exact across all, write rate still scales with event count.
6. **Sparse update microbenchmarks**: zero-gated sparse updates exactly match dense and scale runtime with event count, not sequence length.

**Caveat established:** calibration proves the mechanism but also exposes the open problem — *in real LM you don't get free VALUE-token labels.* The route target must come from something observable or self-supervised.

### EXP-004 — Visible-control selective-copy (cleaning up oracle labels)
Moves from hidden token-type supervision toward a benchmark where **event structure is visible in the input** (`STORE slot payload` / `QUERY slot`). Progressively removes crutches:

1. Route targets from visible markers (not hidden role labels) — still exact.
2. No learned type embeddings — still exact at ~4k, write rate 0.00195 at 4k.
3. Visible-control logic instead of hidden structure.
4. **No-route-supervision runs**: task+write penalty gives moderate sparsity but not near-minimal writes; write-penalty annealing fails. → Reinforces "event-calibrated routing is the real ingredient; pure task+write pressure is not enough."
5. **Sparse full-forward timing** (`run-006`): skips memory projections/updates on irrelevant positions, exactly matches dense event-gated logits, ~165× speedup at seq_len 4111 (task-specific, known-position, identity-alpha).

**Biggest critique exposed:** the benchmark still has parser-like visible structure and disjoint payload/distractor vocabularies — the router may exploit token identity/syntax too directly.

### EXP-005 — Explicit control-token benchmark (first paper-facing artifact)
Explicit visible control tokens (`STORE slot payload`, `QUERY slot`), no hidden role embeddings. Held-out scaling to ~2k (write rate 0.00388) and ~4k (write rate 0.00195), exact retrieval. Variable-query-position layout check (`run-008`) rules out the "queries always at the end" loophole.

### EXP-006 — Anti-leak contextual-role routing
Makes **value tokens also appear as distractors**, forcing routing to depend on context, not token identity. The noncontextual baseline (`EXP-006-run-006`) collapses catastrophically (exact 0.0, query acc 0.0234). Contextual calibrated routing preserves exact retrieval.

**Why EXP-006 is conceptually essential but not the headline:** it shows the project took the leakage critique seriously, but it lacks the architecture-facing bridge of EXP-007 and has limited robustness/seed coverage. Its source is absorbed into EXP-003's `textlike_memory_probe.py` and EXP-007's `train_eval.py`.

### EXP-007 — SparseKDA bridge (strongest architecture-facing result)
The bridge from standalone sparse delta-memory into a **mini learned-alpha KDA-like residual token-mixer block**. Key design from `docs/fg2_transformer_transfer_note.md`: *"GDN/KDA/FG2 should be treated as Transformer-like token mixers with a different token-mixing site, not an unrelated RNN family."*

**Architecture** (`experiments/exp_007_sparse_kda_transformer/train_eval.py`):
- token embeddings → LayerNorm → recurrent KDA block (key/value/query projections, learned alpha, learned beta, contextual router, residual update) → FFN/MLP → query head
- Route-combine modes: `router_only`, `router_beta` (router × native beta), `beta_only`
- Model modes: `dense_kda`, `calibrated_sparse`, `distilled_sparse`, `task_write`, `payload_classifier`, `payload_no_context`, `oracle_event`, `random_writer`
- Alpha modes: `learned` (sigmoid-gated decay) / `identity` (no decay, for exact sparse-path comparison)

**Corrected task:** `REMEMBER slot IS value`, `MENTION slot IS value`, `REMEMBER slot MAYBE value`, `WHAT slot` — with decoys, overwrites, overlapping value/distractor vocab, interleaved queries after overwrites.

**Headline results** (from `gpu/results/` + `prime_status.md`):
| Run | What | Result |
|---|---|---|
| `-016` route-combine ablation | beta_only vs router_only vs router_beta | beta_only is dense/less reliable; router_only & router_beta are sparse + exact → **contextual route is the key ingredient, not native beta magnitude** |
| `-019` held-out seq_len1103 | calibrated_sparse, 3 seeds | exact 1.0, write_rate 0.01456 vs oracle 0.01088 |
| `-020/021/022` held-out 2k, seeds 100/101/102 | 3 seeds | exact 1.0, mean write_rate ≈0.00753 (oracle 0.00564); random_writer + payload_no_context **fail** |
| `-024/025/026` 4k first seeds | 3 seeds | exact 1.0, write_rate ≈0.0037–0.0040 (oracle 0.00287) |
| `-028/029` 4k larger eval | 128 sequences / 1024 queries | exact 1.0 (0/128 seq, 0/1024 query failures) |
| `-033/034/035` 3-seed 4k provenance reruns | env captured | exact 1.0 at 4175, write_rate ≈0.00390 (oracle 0.00287); 0/96 seq, 0/768 query failures |
| `-038/039/040` predicted-route sparse timing | predicted route (not oracle) | ~2× total speedup incl. router scan at 4k; **not exact** — false-positive route errors (FP≈0.0006–0.0019, max logit error ≈20–26); threshold/top-k calibration remains an open bottleneck |
| `-041` teacher-student distillation | student uses teacher gates (no parser labels at loss time) | student matches teacher exact 1.0 at 2k & 4k; `task_write` fails |
| `-027` sparse forward timing (known-position) | dense all vs sparse event/query | **263.6× speedup** at seq_len 4151, max logit error ~9.5e-7 |

**Dependency role:** exp_007 is the dependency hub for exp_008 (imports `Config`, `Gen`, `masks`, `route_target`, `ce`, `dev`).

### EXP-008 — FG2 sparse bridge (Gap 1: faithful FG2-GDN/KDA integration)
A **closer FG2-style channelwise-beta** bridge: `beta` is a per-channel vector, `k_hat = uk * sqrt(beta)` (FG2-like key scaling), separate temporal sparse route on top.

| Run | Result |
|---|---|
| `-002` (2k/4k) | calibrated_sparse exact 1.0 at 2127 & 4175; dense_fg2 fails (0.25 / 0.0625) writing ~every token |
| `-003` route-combine ablation | beta_only: exact 0.625@2k / 0.4375@4k, write_rate ≈0.26; route_beta exact 1.0 both |
| `-004` multi-seed 4k (seeds 124/125 + seed 121 from -002) | exact 1.0, 0/48 seq, 0/384 query failures, mean write_rate ≈0.00378 |

**Conclusion:** temporal sparse routing composes with channelwise-beta FG2-style updates; but still a sequential prototype with calibrated route supervision — not official/chunkwise FG2-GDN/KDA.

### EXP-009 — RULER-style mutable KV (Gap 4 / Level 4 benchmark)
Naturalizes the synthetic template toward recognizable long-context QA. Grammar: `THE VALUE OF KEY K IS V` (true), `K MIGHT V` / `MENTIONED K WITH VALUE V` / `THE VALUE OF K NOT V` (decoys), `WHAT IS VALUE OF KEY K ?` (query). Overwrites + hard decoys + 50% value-token distractors.

**Headline results:**
| Run | Len | Seeds/eval | Result |
|---|---|---|---|
| `-001` 2k pilot | 2227 | 1 | exact 1.0, write_rate 0.00539; dense exact 0.0 |
| `-002/003/004` 4k 3-seed | 4275 | 3 | exact 1.0 all seeds, write_rate ≈0.00287 (oracle) |
| `-004`/run-005 | 8k pilot | 1 | exact 1.0, write_rate 0.00143 |
| `-005` hard decoys 4k | 4331 | 1 | exact 1.0, write_rate 0.00283; dense 0.0 |
| `-006` L4 teacher-student | 2227 | 1 | teacher+student exact 1.0; task_write 0.0 |
| `-007` W-scaling | 4k | 1 | W=0 fails (exact 0.5); W=16 & W=32 exact with ideal write rates scaling |
| teacher_distill | 2k/4k | — | student matches teacher, task_write fails |

**Torch-free bridge artifacts** (`experiments/exp_009_ruler_mutable_kv/`): `export_ruler_style.py` (JSONL export, RULER-compatible manifest), `evaluate_jsonl_baselines.py` (6 symbolic baselines + shortcut audit). Both pass locally without torch. Data in `data/exp009_ruler_style/`.

### EXP-010 / EXP-011 / EXP-012 / EXP-013 — Kaggle-based scale & ablations
After EXP-009, the loop pivoted to **Kaggle P100** (with `--setup-p100-torch`) to conserve Colab A100 credits for headlines. Source code lives in EXP-009's package (these experiments reuse the corrected RULER-style grammar); they exist as result files only.

| Exp | Setting | Key result |
|---|---|---|
| **EXP-010** span-scaling (same-window dense-vs-routed) | 4k/8k/16k, Kaggle P100 | dense exact 0.0 / routed exact 1.0 at all spans; 16k write_rate 0.00072 (EXP-010-run-002/005/006); dense 16k baseline added in run-005/006 |
| **EXP-011** hard anti-shortcut multi-seed | 4k/8k, 4 seeds, hard decoys | routed 0/16 seq + 0/128 query failures (run-002); run-003 larger eval: 1/16 seq, 1/128 query — near-perfect, not literally failure-free |
| **EXP-012** route-supervision ablation | 4k/8k, Kaggle P100 | route_supervision=0.2 → exact 1.0; route_supervision=0.0 → exact 0.0, write_rate collapses toward 0 — **sparsity alone (no supervision) does not learn the route** |
| **EXP-013** 16k hard + teacher-student | 16k, hard decoys | run-001: exact 1.0, write_rate 0.000722 matching ideal 12/16619; run-002: teacher & student both exact at 4k/8k/16k from teacher gates only, task_write fails all spans |

**Kaggle runner learning:** `run_gpu_mission_kaggle.py` embeds the repo as a base64 zip in a private GPU kernel, optionally prepends `pip install torch==2.5.1+cu121`. Result files include env probe + stdout + parsed JSON logs. Caveat: P100 (~3s/step dense 4k) is slower than Colab A100/L4; Colab remains authoritative for headline timing/scale.

---

## 5. The safe vs. unsafe claim boundary (the project's defining discipline)

**Safe (supported, bounded):**
- Temporal write sparsification preserves exact retrieval on controlled event-structured long-context tasks (KDA-like, FG2-style, RULER-style) under calibrated/teacher routing.
- Memory-update work scales with true event count `W`, not sequence length `L` (write rates approach oracle `W/L`).
- Native channelwise beta magnitude is **not** a reliable sparse event selector by itself (beta-only fails/overwrites); a separate contextual temporal route is empirically decisive.
- Sparse temporal routing composes with a sequential FG2-style/channelwise-beta bridge.
- RULER-style mutable-KV templates improve recognizability beyond the original synthetic grammar.
- Teacher-gate route transfer works in pilot (student matches teacher using teacher gate outputs only); sparsity without labels fails.
- Predicted-route sparse execution is feasible and ~2× faster in the current Python path (incl. router scan), but is **not exact** (FP/FN route errors).
- Known-position sparse forward gives large speedups (264× at 4k) with exact logit agreement vs dense event-gated.
- Hard anti-shortcut (decoys + value distractors + overwrites) exact at 4k–16k across pilots/seeds.

**Unsafe / explicitly NOT claimed:**
- Official RULER/LongBench benchmark performance or scoring.
- Official/chunkwise FG2-GDN/KDA integration (EXP-008 is a sequential prototype, not a full architecture stack).
- Label-free route discovery from raw LM/task loss (route supervision = 0.0 collapses, EXP-012).
- Generic LM / production LLM inference speedup.
- Exact end-to-end predicted-route sparse execution (thresholds/top-k leave FP/FN).
- Fully closed event-count W-scaling (W=0 fails retrieval; W=64 and 16k scale not fully tested for scaling).

---

## 6. Paper assets & current writing state

The active paper draft is in **two** near-identical locations (the canonical one is `paper/ingredients/01_draft/main.tex`, but `paper/main.tex` is the working draft cited in README):

- `paper/main.tex` — 7-section working draft (Abstract, Intro, Method, Benchmark, Results, Related Work, Limitations, Appendix reproducibility).
- `paper_figures/` — 7 SVGs (method_diagram, task_diagram, write_rate_summary, sparse_timing_summary, event_count_scaling, exp010_exp011_policy_contrast, reliability_scaling_summary).
- `paper/tables/` is empty (tables are inline in `main.tex`).

`docs/paper_assets/` (22 files) is the full writing package:

| Category | Files |
|---|---|
| **Entry / index** | `README.md` |
| **Audits / goals** | `active_goal_completion_audit.md`, `final_goal_audit.md`, `final_goal_completion_audit.md`, `next_proof_package_audit.md`, `paper_readiness_checklist.md`, `upgrade_goal_final_report.md` (+ draft), `upgrade_goal_progress.md`, `current_state_summary.md` |
| **Gap / roadmap** | `remaining_gap_closure_matrix.md`, `scientific_gap_roadmap.md`, `main_track_upgrade_plan.md`, `next_proof_package_plan.md` |
| **Writing strategy** | `paper_writing_transition_plan.md` (title, thesis, claim hierarchy, reviewer objections, pre-submission checklist), `related_work_polished.md`, `figure_plan.md` |
| **Tables / figures** | `final_publication_tables.md`, `reproducibility_appendix.md`, `artifact_index.md` |
| **Bridges** | `official_ruler_bridge_note.md` |

**Paper-readiness auditor verdict** (`paper_readiness_checklist.md`): the controlled mechanism/architecture-prototype paper is **ready with caveats**. FG1-quality/main-track is **not** fully ready without at least one of: official/chunkwise FG2-GDN/KDA integration, official benchmark scoring, label-free routing, exact predicted-route sparse execution, or robust event-count/16k scaling.

**Minimum pre-submission polish checklist** (remaining):
- [x] Main LaTeX draft includes EXP-007/008/009 tables.
- [x] Paper asset sanity checker passes (`scripts/check_paper_assets.py`).
- [x] Reproducibility appendix maps claims → result files.
- [x] Skeptical audit recorded.
- [ ] Full LaTeX compile with SVG handling or converted figures.
- [ ] Replace stylized placeholder SVGs with publication-quality plots.
- [ ] Verify BibTeX metadata for FG2-GDN/KDA/GDN references.
- [ ] Decide venue: workshop/prototype vs main-track.

---

## 7. GPU compute system

**Backends:**
- **Colab CLI** (`research_worker` sessions) — authoritative for paper-facing PyTorch runs. A100-SXM4-40GB for headlines/scale; L4/G4/T4 for pilots. Sessions named like `research_worker_a100[a..j]`, `research_worker_l4[a..f]`.
- **Kaggle** (`run_gpu_mission_kaggle.py`) — credit-conservative pilots on Tesla P100-PCIE-16GB. Requires `--setup-p100-torch` (installs `torch==2.5.1+cu121`) for CUDA tensor compute. ~3s/step dense 4k (P100 slower than A100/L4).
- **Prime Pods** — explored as fallback; blocked by `Payment required` (billing not enabled). Not usable.
- **Local CPU** — torch-free structural checks only. Torch-dependent experiments skipped (`@unittest.skipIf(torch is None, ...)`).

**Mission lifecycle:** `create_gpu_mission.py` → `gpu/missions/pending/<ID>.md` → `run_gpu_mission_colab.py` / `run_gpu_mission_kaggle.py` → bundles repo (sha256 provenance) → executes with 60s heartbeat → `gpu/results/<ID>.md` → moves to `missions/done/`, resets `gpu_worker_status.md` → `State: waiting`.

**Result file format** (`gpu/results/<ID>.md`): Status / Runner / Session / Timestamp → Mission text → Local code snapshot (sha256 hashes) → Upload/Execution stdout+stderr → Return codes → (Kaggle: Kaggle logs JSON array) → JSON metrics block. Pass = upload/exec rc 0 and no non-zero remote command return codes.

**Current GPU state** (`gpu/status/`): State = **waiting**, no active Colab sessions. Recent blocker: Colab `research_worker` sessions repeatedly go stale (`404/401`) after A100j/K runs; retry on fresh session.

**Credit-conservation policy** (README + `remaining_gap_closure_matrix.md`): no idle sessions; L4/G4/T4 for pilots; A100 only for short headline/scale runs; Kaggle for cheaper pilots where P100 torch is acceptable.

---

## 8. Tests

Seven `unittest.TestCase` files (no pytest config — `python -m unittest` is canonical; pytest can collect but is non-idiomatic):

| Test | Covers | Torch? | Runs locally? |
|---|---|---|---|
| `test_scaffold.py` | repo dirs/files exist; Kaggle runner excludes large artifacts; EXP-009 failure-count report fields present | No | Always |
| `test_exp001_sparse_write_router.py` | exp_001 data/models/smoke/train_eval (metric keys, finite grads) | Yes | Skipped if torch absent |
| `test_exp007_decoys.py` | exp_007 Config/masks/Gen — decoy mask excludes MIGHT/MENTIONED, seq_len formula, value-gate count == num_slots | Yes | Skipped |
| `test_exp009_ruler_mutable_kv.py` | exp_009 Config/masks/Gen — decoy semantics, seq_len formula, value-gate count == keys + overwrite_count | Yes | Skipped |
| `test_exp009_ruler_style_export.py` | exp_009 export_ruler_style — TextConfig, make_example, overwrite_trace, single-query export | No | Always |
| `test_exp009_jsonl_baselines.py` | exp_009 evaluate_jsonl_baselines — 6 symbolic readers, shortcut baselines <1.0 | No | Always |
| `test_summarize_kaggle_json_results.py` | scripts/summarize_kaggle_json_results — metric-block extraction from Kaggle log md | No | Always |

**Run locally:**
```bash
python -m unittest discover -s tests
# Paper-facing (torch-free) tests, verbose:
python3 -m unittest tests/test_exp009_ruler_style_export.py tests/test_exp009_jsonl_baselines.py -v
```

---

## 9. Key reference

- **Anchor reference paper:** FG2-GDN: *Enhancing Long-Context Gated Delta Networks with Doubly Fine-Grained Control* (Sun et al., arXiv:2604.19021, May 2026). Tracks `papers/2604.19021.{pdf,txt}`. The project's thesis is **orthogonal** to FG2-GDN: FG2-GDN improves *how* a write is parameterized (channelwise beta); this project asks *whether/when* a write should happen at all. Cited as the citation target once bibliographic metadata is verified.

---

## 10. Where to go next (from `remaining_gap_closure_matrix.md`)

1. **Official/standard benchmark path** — adapt EXP-009 to official RULER-compatible JSON/scoring via the `data/exp009_ruler_style/` bridge. Goal: remove "RULER-style only" caveat.
2. **Faithful integration path** — implement a chunkwise/parallel FG2-GDN/KDA block with temporal write admission as a separate gate. Goal: remove "sequential prototype only" caveat.
3. **Learned routing path** — 4k hard-decoy teacher-student on EXP-009 with larger eval; then reduced route supervision / pseudo-labels / held-out templates.
4. **Predicted-route execution path** — tune threshold/top-k/margin to exact event-set selection on held-out batches, or characterize the speed/error frontier explicitly (current state: ~2× but not exact).
5. **Event-count path** — rerun W=0 with more steps; add W=8/16/32/64 with larger eval.

**Decision rule:** if the goal is a controlled mechanism/prototype paper, **transition to writing now**. If FG1-quality is the goal, spend GPU only on the five blocker-closing experiments above — avoid incremental small synthetic repeats.

---

## 11. Quickstart cheat sheet

```bash
# Create a GPU mission
python scripts/create_gpu_mission.py EXP-007-run-014 --title "..." --commands "python gpu/runner/smoke_cuda.py"

# Run a pending mission via Colab CLI direct runner
python3 scripts/run_gpu_mission_colab.py EXP-009-run-007 --session research_worker --timeout 300

# Colab setup (3-line)
python3 colab/GPU_RUNNER_SETUP.md   # see file

# Run local structural smoke tests
python -m unittest discover -s tests

# Torch-free paper checks
python3 scripts/check_paper_assets.py
python3 -m unittest tests/test_exp009_ruler_style_export.py tests/test_exp009_jsonl_baselines.py -v

# Kaggle P100 torch-compatible run
python3 scripts/run_gpu_mission_kaggle.py <MISSION_ID> --setup-p100-torch --timeout <SECONDS>

# Colab CLI 0.6.0 compat shim note
# scripts/colab_cli_wrapper.py aliases JupyterKernelClient -> KernelClient
```

---

*Generated from a full exploration of `.` covering all directories, 7 test files, 6 source packages, 6 scripts, 169 result files, and 22 paper-asset documents. Source-of-truth references throughout point to the canonical experiment, protocol, or result files.*
