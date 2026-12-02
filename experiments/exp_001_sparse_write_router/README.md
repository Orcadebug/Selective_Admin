# EXP-001 Sparse Write-Routed Delta Memory

This experiment tests whether a learned sparse write gate can preserve associative recall while reducing memory writes on a synthetic key/value task with distractors.

## Files

- `data.py` - synthetic associative-recall generator and token-type helpers
- `models.py` - always-update baseline and routed-write delta-memory models
- `train_eval.py` - small training/evaluation loop that emits JSON metrics
- `smoke.py` - forward/backward correctness smoke test

## Run the smoke check

```bash
python -m experiments.exp_001_sparse_write_router.smoke
```

Or run the file directly:

```bash
python experiments/exp_001_sparse_write_router/smoke.py
```

## Train and evaluate both models

```bash
python -m experiments.exp_001_sparse_write_router.train_eval \
  --steps 120 \
  --batch-size 48 \
  --seq-len 64 \
  --num-facts 8 \
  --num-distractors 47 \
  --lambda-write 0.05
```

The script prints JSON with metrics for both models, including:

- `accuracy`
- `loss`
- `write_rate`
- `gate_on_fact`
- `gate_on_distractor`
- `gate_on_query`
- `latency_ms_per_step`
- `peak_cuda_memory_mb` when CUDA is available

## Suggested small settings for quick checks

```bash
python -m experiments.exp_001_sparse_write_router.train_eval --steps 10 --batch-size 8 --eval-steps 4
python -m experiments.exp_001_sparse_write_router.smoke
```
