# Experiment Protocol

## Core rule

No architecture or custom-kernel experiment is considered tested until it has executed on the Colab GPU or another real CUDA GPU under the actual PyTorch/Triton path.

## Implementation stages

For each important architecture primitive, prefer three versions:

1. `reference.py` — clear PyTorch mathematical reference; correctness over speed.
2. `compiled.py` — `torch.compile`-compatible implementation.
3. `kernel.py` — optional custom Triton kernel when profiling or expressivity requires it.

## Validation order

1. PyTorch reference output correctness.
2. GPU eager execution.
3. `torch.compile` correctness.
4. Triton correctness, if present.
5. Gradient agreement, where training matters.
6. Speed and peak VRAM benchmarking.
7. Training/evaluation metrics.

## Every GPU result must report

- Experiment/run ID.
- Git/status or file snapshot note.
- Torch version.
- CUDA version.
- Triton version, if installed.
- GPU name.
- Compute capability.
- Exact commands run.
- Correctness outcome.
- Full tracebacks on failure.
- Timings and memory metrics when available.
- Recommended next action.
