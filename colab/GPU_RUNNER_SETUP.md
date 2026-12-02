# GPU Runner Setup

Open VS Code, connect a notebook to a Colab GPU runtime, sync this repository to `/content/research_worker`, then run mission commands from that synced directory.

Quick smoke command:

```python
!cd /content/research_worker && python gpu/runner/smoke_cuda.py
```

Expected success: JSON output with `cuda_available: true` and a GPU name.
