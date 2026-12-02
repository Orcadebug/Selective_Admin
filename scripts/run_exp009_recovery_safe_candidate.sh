#!/usr/bin/env bash
set -euo pipefail

# Recovery-safe wrapper for the EXP-009 frozen weak-candidate proof run.
# It refuses to spend GPU on a duplicate run when local artifacts indicate that
# summarization, breakthrough gating, or checkpoint scoring should be attempted
# first. Use from a CUDA runtime after syncing the repository.

RUN_DIR="${1:-gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005}"
INSPECT_JSON="${INSPECT_JSON:-$RUN_DIR/prelaunch_inspection.json}"
INSPECT_MD="${INSPECT_MD:-$RUN_DIR/prelaunch_inspection.md}"

mkdir -p "$RUN_DIR"
python3 scripts/inspect_exp009_run_dir.py "$RUN_DIR" --out-json "$INSPECT_JSON" --out-md "$INSPECT_MD" >/tmp/exp009_prelaunch_inspection.json

RECOMMENDATION=$(python3 - <<'PY'
import json
from pathlib import Path
payload = json.loads(Path('/tmp/exp009_prelaunch_inspection.json').read_text())
print(payload['recommendation'])
PY
)

echo "EXP-009 prelaunch recommendation: $RECOMMENDATION"
echo "Inspection written to $INSPECT_JSON and $INSPECT_MD"

case "$RECOMMENDATION" in
  NO_RECOVERABLE_ARTIFACTS:*)
    echo "No recoverable artifacts found; launching one-shot candidate."
    exec bash scripts/run_exp009_next_proof_candidate.sh "$RUN_DIR"
    ;;
  PARTIAL_PREDICTIONS_ONLY:*)
    echo "Refusing duplicate GPU training: inspect partial predictions and rerun scoring if complete." >&2
    exit 2
    ;;
  RECOVERY_POSSIBLE:*)
    echo "Refusing duplicate GPU training: checkpoint recovery may be possible. Use --score-checkpoint path documented in the runbook." >&2
    exit 2
    ;;
  RUN_SUMMARIZER_ONLY:*|RUN_BREAKTHROUGH_GATE_ONLY:*|STOP_*)
    echo "Refusing duplicate GPU training: local artifacts should be summarized/audited first." >&2
    exit 2
    ;;
  *)
    echo "Unknown inspection recommendation; refusing to launch to conserve GPU credits." >&2
    exit 2
    ;;
esac
