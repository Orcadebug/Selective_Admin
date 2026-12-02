# Research Experiment Loop

> **Public showcase:** This repository presents an AI-assisted research
> artifact. Read [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) for the contribution
> disclosure and [`PUBLIC_ARTIFACTS.md`](PUBLIC_ARTIFACTS.md) for the curation
> policy.

This repo is scaffolded for a PrimeAgent-orchestrated architecture research loop:

- **PrimeAgent** designs experiments, delegates coding to Codex CLI, writes GPU missions, and interprets results.
- **Codex CLI** is the canonical code implementation worker for PyTorch, `torch.compile`, Triton, tests, and benchmarks.
- **GPU Computer-Use Worker** operates VS Code with a Colab-backed runtime, executes mission files, and writes result files.

GPU execution is the authoritative validation environment.

## Key commands

Create a GPU mission:

```bash
python scripts/create_gpu_mission.py EXP-000-run-001 --title "GPU loop smoke test" --commands "python gpu/runner/smoke_cuda.py"
```

Run a Codex task manually:

```bash
python scripts/run_codex_task.py --model gpt-5.4-mini "Inspect the repo and summarize next implementation steps."
```


Run a pending GPU mission directly through the active Colab CLI session:

```bash
python3 scripts/run_gpu_mission_colab.py EXP-000-run-003 --session research_worker --timeout 300
```

Run local structural smoke tests:

```bash
python -m unittest discover -s tests
```


## Current research package snapshot

The strongest current evidence package is a controlled mechanism / architecture-prototype paper on temporal sparsification of recurrent memory writes in KDA-like / FG2-style recurrent-memory token mixers.

Paper assets:

- `paper/main.tex` — current draft.
- `docs/paper_assets/artifact_index.md` — map of draft, figures, result logs, tests, and utilities.
- `docs/paper_assets/final_goal_audit.md` — goal-to-evidence/blocker audit.
- `docs/paper_assets/paper_writing_transition_plan.md` — claim hierarchy, non-claims, outline, and reviewer-objection responses.
- `docs/paper_assets/remaining_gap_closure_matrix.md` — safe/unsafe claims and next blocker-closing experiments.

Key experiment lines:

- EXP-007: corrected overwrite/decoy SparseKDA benchmark with robust 4k retrieval, controls, teacher-student route transfer, and predicted-route timing.
- EXP-008: closer sequential FG2-style channelwise-beta bridge, 4k 3-seed robustness, beta-only failure/router-beta success.
- EXP-009: RULER-style mutable KV template transfer with 2k/4k/8k evidence, hard anti-shortcut decoys, teacher-gate route transfer, and partial event-count W scaling.

Conservative claim boundary:

- Safe: controlled KDA-like / FG2-style prototype evidence for temporal sparse memory writes.
- Unsafe: official FG2-GDN/KDA integration, official RULER/LongBench result, label-free routing, exact predicted-route sparse execution, or generic LM speedup.

## Paper asset checks

Run local no-GPU paper checks:

```bash
python3 scripts/check_paper_assets.py
python3 -m unittest tests/test_exp009_ruler_style_export.py tests/test_exp009_jsonl_baselines.py -v
```

Local Python may lack Torch, so Torch-dependent tests are skipped locally and should be treated as GPU/Colab-environment tests.

## GPU and cost policy

Colab CLI is the authoritative GPU environment for paper-facing PyTorch runs. To conserve credits:

- keep no idle sessions;
- use L4/G4/T4 for pilots where feasible;
- reserve A100 for short headline/scale runs;
- stop sessions immediately after result capture;
- prefer local/no-GPU docs and tests when possible.

Kaggle CLI credentials and a runner scaffold exist, but current Kaggle P100 allocation cannot execute PyTorch CUDA tensor ops with the preinstalled Torch build (`no kernel image is available for execution on the device`). Kaggle is not paper-facing until that compatibility issue is fixed or a newer GPU is allocated.

### Kaggle P100 Torch compatibility update

Kaggle can run PyTorch CUDA missions if the runner is invoked with:

```bash
python3 scripts/run_gpu_mission_kaggle.py <MISSION_ID> --setup-p100-torch --timeout <SECONDS>
```

This prepends:

```bash
python -m pip install --quiet --force-reinstall torch==2.5.1 --extra-index-url https://download.pytorch.org/whl/cu121
```

`gpu/results/KAGGLE-smoke-006.md` validated that this enables tensor compute on `Tesla P100-PCIE-16GB` with `torch==2.5.1+cu121`. Startup cost is several minutes, and P100 is slower than Colab A100/L4, so use Kaggle for cheaper/background pilots and keep Colab for headline timing/scale runs unless Kaggle is explicitly chosen.
