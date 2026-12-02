# Agent Contract

## PrimeAgent responsibilities

- Define hypotheses and success criteria.
- Use Codex CLI for canonical code edits when practical.
- Write mission files to `gpu/missions/pending/`.
- Wait for matching result files in `gpu/results/`.
- Interpret errors/metrics and decide the next iteration.
- Keep `gpu/status/prime_status.md` updated.

## Codex CLI responsibilities

- Implement and revise local repository code.
- Preserve PyTorch reference implementations as the source of mathematical truth.
- Add tests and benchmarks alongside experiments.
- Avoid relying on CPU-only checks for final validation.

## GPU Computer-Use Worker responsibilities

- Operate VS Code with a Colab-backed kernel/runtime.
- Watch `gpu/missions/pending/`.
- Sync the latest local files into the Colab runtime before every run.
- Execute mission commands on the GPU.
- Write complete markdown results to `gpu/results/`.
- Keep `gpu/status/gpu_worker_status.md` updated.
- Do not make canonical architecture edits unless explicitly instructed.

## Colab CLI direct runner

The repo can bypass VS Code/computer-use when Colab CLI is authenticated and an active session exists.

Validated session name: `research_worker`.

Use:

```bash
python3 scripts/run_gpu_mission_colab.py <MISSION_ID> --session research_worker --timeout 300
```

This packages the local repo, uploads it to `/content/research_worker_bundle.tar.gz`, extracts it to `/content/research_worker`, runs mission commands there, writes `gpu/results/<MISSION_ID>.md`, updates `gpu/status/gpu_worker_status.md`, and moves the mission to `gpu/missions/done/`.

Known local workaround: `scripts/colab_cli_wrapper.py` patches a Colab CLI 0.6.0 dependency mismatch where `jupyter_kernel_client.KernelClient` is expected but the installed package exposes `JupyterKernelClient`.
