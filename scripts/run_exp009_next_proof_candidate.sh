#!/usr/bin/env bash
set -euo pipefail

# One-shot EXP-009 next-proof GPU runner.
# Intended for a Colab/CUDA runtime from the repository root.
# This script intentionally runs only the primary weak-candidate experiment and
# then summarizes it against the locked 4k frozen controls.

RUN_DIR="${1:-gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005}"
DATASET="${DATASET:-data/exp009_ruler_style/heldout_hard_4k.jsonl}"
BASELINE_REPORT="${BASELINE_REPORT:-docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json}"
export RUN_DIR

mkdir -p "$RUN_DIR"

if [[ "${PROOF_SMOKE:-0}" == "1" ]]; then
  export TEACHER_STEPS="${TEACHER_STEPS:-2}"
  export STUDENT_STEPS="${STUDENT_STEPS:-2}"
  export BATCH_SIZE="${BATCH_SIZE:-1}"
  export MAX_EVAL_ROWS="${MAX_EVAL_ROWS:-2}"
  echo "PROOF_SMOKE=1: using TEACHER_STEPS=$TEACHER_STEPS STUDENT_STEPS=$STUDENT_STEPS BATCH_SIZE=$BATCH_SIZE MAX_EVAL_ROWS=$MAX_EVAL_ROWS"
fi

python3 - <<'PY'
import json, platform, subprocess, sys, time
from pathlib import Path
import os
try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit('PyTorch is not installed in this runtime; cannot run EXP-009 CUDA proof candidate.') from exc
if not torch.cuda.is_available():
    raise SystemExit('CUDA is not available; refusing to run EXP-009 proof candidate on CPU.')
probe = {
    'created_unix_s': time.time(),
    'python': sys.version,
    'platform': platform.platform(),
    'torch': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'cuda_version': torch.version.cuda,
    'device_count': torch.cuda.device_count(),
    'device_name': torch.cuda.get_device_name(0),
}
try:
    probe['git_rev_parse_head'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
except Exception as exc:
    probe['git_rev_parse_head_error'] = str(exc)
run_dir = Path(os.environ['RUN_DIR'])
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / 'env_probe.json').write_text(json.dumps(probe, indent=2, sort_keys=True) + '\n')
print('CUDA preflight OK:', probe['device_name'])
print('Wrote', run_dir / 'env_probe.json')
PY

python -m experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval \
  --dataset "$DATASET" \
  --out-dir "$RUN_DIR" \
  ${MAX_EVAL_ROWS:+--max-eval-rows "$MAX_EVAL_ROWS"} \
  --teacher-steps "${TEACHER_STEPS:-600}" \
  --student-steps "${STUDENT_STEPS:-600}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --train-distractors ${TRAIN_DISTRACTORS:-1007 2031 4079} \
  --teacher-label-source weak_candidates \
  --teacher-route-supervision "${TEACHER_ROUTE_SUPERVISION:-0.05}" \
  --distill-weight "${DISTILL_WEIGHT:-0.2}" \
  --hard-decoy-templates \
  ${SKIP_TEACHER_SCORE:+--no-include-teacher-score} \
  ${ONLY_TASK_WRITE:+--only-task-write} \
  ${SOFT_EVAL:+--soft-eval} \
  ${INCLUDE_TASK_WRITE:+--include-task-write}

python3 scripts/summarize_exp009_frozen_reports.py \
  "$RUN_DIR"/*_report.json \
  --baseline-report "$BASELINE_REPORT" \
  --out "$RUN_DIR/proof_summary.json" \
  --markdown-out "$RUN_DIR/proof_summary.md"

# Non-fatal: writes BREAKTHROUGH_CANDIDATE or NO_BREAKTHROUGH so the worker can
# report back without masking successful experiment execution.
python3 scripts/check_exp009_breakthrough.py \
  "$RUN_DIR/proof_summary.json" \
  --min-route-f1 "${MIN_ROUTE_F1:-0.90}" \
  --out "$RUN_DIR/breakthrough_decision.json" || true

echo "Wrote $RUN_DIR/proof_summary.md and $RUN_DIR/breakthrough_decision.json"
