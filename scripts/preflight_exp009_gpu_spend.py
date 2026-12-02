#!/usr/bin/env python3
from __future__ import annotations

"""Torch-free preflight before spending GPU on EXP-009.

Combines the objective audit and run-directory inspection into one conservative
GO/NO-GO decision. This is meant to be run locally immediately before launching
Colab/Kaggle work.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_next_proof_package import audit
from scripts.inspect_exp009_run_dir import inspect_run_dir


def colab_sessions() -> dict[str, Any]:
    if shutil.which('colab') is None:
        return {'checked': False, 'reason': 'colab CLI not found'}
    proc = subprocess.run(['colab', 'sessions'], cwd=ROOT, text=True, capture_output=True, timeout=120)
    text = (proc.stdout + proc.stderr).strip()
    return {
        'checked': True,
        'returncode': proc.returncode,
        'output': text,
        'active_sessions': proc.returncode == 0 and 'No active sessions found' not in text,
    }


def decide(audit_status: str, inspection_recommendation: str, colab: dict[str, Any] | None = None) -> dict[str, Any]:
    reasons: list[str] = []
    if audit_status == 'BREAKTHROUGH_READY':
        return {'decision': 'STOP_AUDIT_EXISTING_BREAKTHROUGH', 'allow_fresh_gpu': False, 'reasons': ['objective audit already reports a breakthrough-ready artifact']}
    if audit_status != 'BLOCKED_ON_DECISIVE_FROZEN_GPU_RESULT':
        reasons.append(f'unexpected objective audit status: {audit_status}')
    if not inspection_recommendation.startswith('NO_RECOVERABLE_ARTIFACTS'):
        reasons.append(f'run directory recommendation is {inspection_recommendation}; recover/summarize/gate before relaunch')
    if colab and colab.get('checked') and colab.get('active_sessions'):
        reasons.append('an active Colab session may already exist; inspect/stop/reuse it before launching another')
    if reasons:
        return {'decision': 'DO_NOT_START_FRESH_GPU', 'allow_fresh_gpu': False, 'reasons': reasons}
    return {
        'decision': 'ALLOW_ONE_FRESH_RECOVERY_SAFE_GPU_RUN',
        'allow_fresh_gpu': True,
        'reasons': ['objective remains blocked only on decisive frozen GPU result', 'no recoverable artifacts found in target run directory'],
    }


def preflight(run_dir: Path, *, check_colab: bool = False) -> dict[str, Any]:
    audit_result = audit()
    inspection = inspect_run_dir(run_dir)
    colab = colab_sessions() if check_colab else {'checked': False, 'reason': 'not requested'}
    decision = decide(audit_result['overall_status'], inspection['recommendation'], colab)
    return {
        'run_dir': str(run_dir),
        'objective_status': audit_result['overall_status'],
        'inspection_recommendation': inspection['recommendation'],
        'colab': colab,
        **decision,
        'next_command_if_allowed': f'SKIP_TEACHER_SCORE=1 INCLUDE_TASK_WRITE=1 bash scripts/run_exp009_recovery_safe_candidate.sh {run_dir}' if decision['allow_fresh_gpu'] else None,
    }


def emit_markdown(result: dict[str, Any]) -> str:
    lines = [
        '# EXP-009 GPU Spend Preflight',
        '',
        f"Decision: **{result['decision']}**",
        f"Allow fresh GPU: `{result['allow_fresh_gpu']}`",
        '',
        f"Objective status: `{result['objective_status']}`",
        f"Run-dir inspection: `{result['inspection_recommendation']}`",
        f"Colab checked: `{result['colab'].get('checked')}`",
        '',
        '## Reasons',
        '',
    ]
    lines += [f'- {reason}' for reason in result['reasons']]
    if result.get('next_command_if_allowed'):
        lines += ['', '## Next command if GPU backend is available', '', '```bash', result['next_command_if_allowed'], '```']
    return '\n'.join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', nargs='?', default='gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005', type=Path)
    p.add_argument('--check-colab', action='store_true', help='Also run `colab sessions` and block fresh launch if an active session is reported.')
    p.add_argument('--out-json', type=Path, default=Path('docs/paper_assets/exp009_gpu_spend_preflight.json'))
    p.add_argument('--out-md', type=Path, default=Path('docs/exp009_gpu_spend_preflight.md'))
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    result = preflight(args.run_dir, check_colab=args.check_colab)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(emit_markdown(result) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result['allow_fresh_gpu'] else 2)


if __name__ == '__main__':
    main()
