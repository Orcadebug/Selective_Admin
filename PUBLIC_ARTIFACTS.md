# Public showcase contents

This repository intentionally keeps the reproducibility-facing material and
omits local execution noise.

## Included

- `experiments/`: experiment implementations, baselines, ablations, and
  benchmark scripts.
- `tests/`: structural and correctness tests.
- `scripts/`: local audits, mission generation, and GPU runner utilities.
- `docs/`: research framing, protocol, claim boundaries, and result summaries.
- `paper/`: the current LaTeX manuscript source and bibliography.
- `data/exp009_ruler_style/`: small sample/export files and dataset notes.
- `AI_DISCLOSURE.md`: authorship and AI-use disclosure.

## Omitted

- Raw orchestration logs under `codex_outputs/`.
- GPU session state, mission history, and raw result directories.
- Checkpoints and large generated JSONL datasets.
- Local caches, temporary files, and PDFs generated from source.

The omitted files are reproducibility aids for the private working directory,
but are not necessary to understand or review the showcased method. The
committed result summaries and manuscript state the commands, hardware
conditions, and caveats for the headline claims.
