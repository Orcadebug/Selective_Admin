# Reproducibility Appendix Checklist

## Code and command provenance

Each headline experiment is stored under `gpu/results/EXP-007-run-XXX.md` with exact command, stdout/stderr, return codes, and Colab session name. Starting with the validated runner after EXP-007-run-032, result files also include local code hashes and remote Python/Torch/CUDA/GPU metadata.

## Mapping from paper sections to result files

| Paper section | Evidence | Result files |
|---|---|---|
| Corrected 2k robustness | three seeds, calibrated sparse exact | `EXP-007-run-020.md`, `021.md`, `022.md` |
| Corrected 4k robustness | three small-eval seeds | `EXP-007-run-024.md`, `025.md`, `026.md` |
| Corrected 4k larger eval | 32-seq and 128-seq spot checks | `EXP-007-run-028.md`, `029.md` |
| Route-combine ablation | beta_only vs router_only vs router_beta | `EXP-007-run-016.md` |
| Sparse execution timing | identity-alpha known-position timing | `EXP-007-run-023.md`, `027.md` |
| Weak supervision | lower route BCE weight | `EXP-007-run-030.md` |
| Runner provenance validation | code hashes + hardware/library metadata | `EXP-007-run-032.md` |

## Hardware/library metadata

Validated Colab A100 environment from run-032:

```text
PYTHON=3.12.13
TORCH=2.11.0+cu128
CUDA_AVAILABLE=True
CUDA_VERSION=12.8
GPU=NVIDIA A100-SXM4-40GB
```

Code hashes from run-032:

```json
{
  "experiments/exp_007_sparse_kda_transformer/sparse_forward_benchmark.py": "8a2b716f3decb8bd",
  "experiments/exp_007_sparse_kda_transformer/train_eval.py": "aaf5def871d7bb0c",
  "scripts/run_gpu_mission_colab.py": "69519dd4cf1d16f5"
}
```

## Determinism and randomness

Report seeds in every table. Current headline EXP-007 seeds: 100/101/102 for 2k, 104/105/106 for 4k small eval, 107/108 for larger 4k spot checks, 109 for weak supervision.

## Known limitations to reproduce exactly

- `EXP-007-run-013` is diagnostic only and superseded because of the fixed online-overwrite target bug.
- Sparse execution timing uses identity alpha and known event/query positions.
- Headline accuracy uses calibrated route supervision; route learning without labels is not solved.
- EXP-007 is a mini KDA-like bridge, not an official FG2-GDN implementation.

## Provenance-enabled headline rerun

`gpu/results/EXP-007-run-033.md` is the first full 4k accuracy rerun with the validated provenance block. It records:

- exact command;
- local code hashes;
- `PYTHON=3.12.13`;
- `TORCH=2.11.0+cu128`;
- `CUDA_VERSION=12.8`;
- `GPU=NVIDIA A100-SXM4-40GB`;
- stdout/stderr and return codes.

Scientific result: calibrated sparse exact=1.0 over 32 held-out seq_len4175 sequences / 256 query decisions, write_rate=0.00379; random_writer and payload_no_context fail.

## Second provenance-enabled 4k rerun

`gpu/results/EXP-007-run-034.md` records the second provenance-enabled 4k accuracy rerun (seed 112). It includes the same code hashes/environment format as run-033 and reproduces exact calibrated sparse retrieval: 0/32 sequence failures and 0/256 query failures, write_rate=0.00402. The first attempt on `research_worker_a100e` failed due to stale session; the successful rerun used `research_worker_a100f`.

## Third provenance-enabled 4k rerun

`gpu/results/EXP-007-run-035.md` records the third provenance-enabled 4k accuracy rerun (seed 113). It reproduces exact calibrated sparse retrieval: 0/32 sequence failures and 0/256 query failures, write_rate=0.00388. The provenance-enabled 4k aggregate over runs 033/034/035 is now 0/96 sequence failures and 0/768 query failures.

## EXP-008 and EXP-009 paper-facing provenance updates

### EXP-008 closer FG2-style bridge

| Paper claim | Evidence | Result files |
|---|---|---|
| Sequential channelwise-beta FG2-style sparse bridge exact at 2k/4k | sparse route exact while dense_fg2 underperforms | `gpu/results/EXP-008-run-002.md` |
| beta magnitude alone is not a sparse event selector | beta_only over-writes/fails, router_beta exact | `gpu/results/EXP-008-run-003.md` |
| 4k robustness for closer FG2-style bridge | 3 seeds, 0/48 sequence failures, 0/384 query failures | `gpu/results/EXP-008-run-004.md` |

Boundary: EXP-008 is a sequential FG2-style/channelwise-beta bridge, not the official chunkwise FG2-GDN implementation.

### EXP-009 RULER-style mutable KV transfer

| Paper claim | Evidence | Result files |
|---|---|---|
| First recognizable-transfer pilot at ~2k | calibrated_sparse exact=1.0, dense fails, write rate ideal | `gpu/results/EXP-009-run-001.md` |
| 4k RULER-style transfer + route ablations | router_only/router_beta exact at seq_len4275; dense and beta_only fail/over-write | `gpu/results/EXP-009-run-002.md` |
| 4k multi-seed robustness | seeds 127/130/131 aggregate 0/48 sequence failures, 0/384 query failures | `gpu/results/EXP-009-run-002.md`, `gpu/results/EXP-009-run-003.md` |
| 8k scale pilot | seq_len8371 exact over 8 eval sequences / 64 queries, write_rate=0.00143 | `gpu/results/EXP-009-run-004.md` |
| Hard anti-shortcut stress | hard_decoy_templates, 16 decoys, 50% value distractors; router_only exact, dense/beta_only fail | `gpu/results/EXP-009-run-005.md` |
| RULER-style teacher-student route transfer | student trained on teacher gates exact at seq_len2227; task_write control fails | `gpu/results/EXP-009-run-006.md` |

Boundary: EXP-009 is a synthetic tokenized RULER-style template benchmark, not an official RULER/LongBench result. Headline routing remains calibrated; EXP-009-run-006 shows teacher-gate transfer, not label-free discovery.

## Additional hardware/library metadata

EXP-009 Colab A100 headline environment from `EXP-009-run-002`:

```text
PYTHON=3.12.13
TORCH=2.11.0+cu128
CUDA_AVAILABLE=True
CUDA_VERSION=12.8
GPU=NVIDIA A100-SXM4-40GB
```

EXP-009 cheaper-GPU teacher-student pilot environment from `EXP-009-run-006`:

```text
PYTHON=3.12.13
TORCH=2.11.0+cu128
CUDA_AVAILABLE=True
CUDA_VERSION=12.8
GPU=NVIDIA L4
```

## Kaggle GPU runner status

A Kaggle runner exists at `scripts/run_gpu_mission_kaggle.py` and is validated for packaging/status/log capture with `gpu/results/KAGGLE-smoke-003.md`. However, Kaggle currently allocates `Tesla P100-PCIE-16GB` with preinstalled Torch `2.10.0+cu128`, and `gpu/results/KAGGLE-smoke-004.md` shows actual CUDA tensor compute fails with `CUDA error: no kernel image is available for execution on the device` because the installed Torch build does not support sm_60. Therefore, Kaggle should not be used for PyTorch headline experiments until either a compatible Torch build is installed or a newer Kaggle GPU is allocated.

## GPU credit policy

After the user's cost warning, all runs should avoid idle GPU sessions. Prefer local/code-only work and Kaggle/cheaper GPU smoke tests where possible; for Colab, prefer L4/G4/T4 pilots and reserve A100 for short headline/scale runs. Stop sessions immediately after result capture and record the stop state in `gpu/status/prime_status.md`.

## RULER-style JSONL export bridge

To make the EXP-009 benchmark more auditable in a standard text/QA format, the repository now includes:

- `experiments/exp_009_ruler_mutable_kv/export_ruler_style.py`
- `tests/test_exp009_ruler_style_export.py`
- sample output: `data/exp009_ruler_style/sample_hard.jsonl`

The exporter writes JSONL examples with fields:

```json
{
  "input": "... long context ...",
  "outputs": ["V..."],
  "query_keys": ["K..."],
  "overwrite_trace": [{"key": "K...", "value": "V..."}],
  "config": {...},
  "claim_boundary": "RULER-style synthetic template export, not official RULER benchmark scoring."
}
```

This does not close the official RULER/LongBench gap by itself; it is a bridge artifact for converting EXP-009 semantics into a recognizable text/JSON QA shape and for future official-harness integration.

Validation commands run locally:

```bash
python3 -m py_compile experiments/exp_009_ruler_mutable_kv/export_ruler_style.py
python3 -m unittest tests/test_exp009_ruler_style_export.py -v
```

Both passed in the local lightweight environment.

## RULER-style JSONL symbolic baseline evaluator

Added `experiments/exp_009_ruler_mutable_kv/evaluate_jsonl_baselines.py` and `tests/test_exp009_jsonl_baselines.py` to audit exported JSONL examples. The evaluator compares:

- `latest_true`: exact symbolic parser for true-write templates;
- `first_true`: ignores overwrites;
- `latest_any_key_value`: shortcut parser that treats key/value decoys as writes.

On `data/exp009_ruler_style/sample_hard.jsonl`, `latest_true` is exact, while overwrite/decoy shortcut baselines are imperfect. This supports auditability of the JSONL bridge but is still not official RULER scoring.
