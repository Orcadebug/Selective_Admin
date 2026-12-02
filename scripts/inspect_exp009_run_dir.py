#!/usr/bin/env python3
from __future__ import annotations

"""Inspect an EXP-009 GPU run directory before relaunching.

This torch-free recovery tool prevents duplicate GPU spend after Colab/Kaggle
interruptions. It summarizes env probes, run-state breadcrumbs, checkpoints,
predictions, reports, proof summaries, and breakthrough decisions, then emits a
conservative next-action recommendation.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable


def load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def file_info(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {'path': str(path), 'exists': path.is_file()}
    if path.is_file():
        data = path.read_bytes()
        info.update({'size_bytes': len(data), 'sha256': sha256(data).hexdigest()})
    return info


def count_jsonl_rows(path: Path) -> int | None:
    if not path.is_file():
        return None
    return sum(1 for line in path.read_text(errors='replace').splitlines() if line.strip())


def inspect_run_dir(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    reports = sorted(run_dir.glob('*_report.json'))
    predictions = sorted(run_dir.glob('*_predictions.jsonl'))
    checkpoints = sorted(run_dir.glob('*_checkpoint.pt')) + sorted(run_dir.glob('*.checkpoint.pt'))
    decision_path = run_dir / 'breakthrough_decision.json'
    summary_path = run_dir / 'summary.json'
    proof_summary_path = run_dir / 'proof_summary.json'
    state_path = run_dir / 'run_state.json'
    env_path = run_dir / 'env_probe.json'

    report_payloads = []
    for path in reports:
        payload = load_json(path)
        score = payload.get('model_score', {}) if isinstance(payload, dict) else {}
        neural = payload.get('neural_run', {}) if isinstance(payload, dict) else {}
        metrics = neural.get('frozen_eval_metrics', {}) if isinstance(neural, dict) else {}
        report_payloads.append({
            **file_info(path),
            'name': neural.get('name') or neural.get('mode') or path.stem,
            'accuracy': score.get('accuracy'),
            'exact_match': score.get('exact_match'),
            'student_uses_parser_route_target': neural.get('student_uses_parser_route_target'),
            'teacher_label_source': neural.get('teacher_label_source'),
            'mean_write_rate': metrics.get('mean_write_rate'),
            'route_f1': metrics.get('route_f1'),
            'route_exact_event_set_match': metrics.get('route_exact_event_set_match'),
            'invalid_prediction_rate': metrics.get('invalid_prediction_rate'),
        })

    decision = load_json(decision_path) if decision_path.exists() else None
    proof_summary = load_json(proof_summary_path) if proof_summary_path.exists() else None
    state = load_json(state_path) if state_path.exists() else None
    env = load_json(env_path) if env_path.exists() else None

    if isinstance(decision, dict) and decision.get('ok'):
        recommendation = 'STOP_AND_AUDIT_BREAKTHROUGH: breakthrough_decision.json is ok; do not relaunch.'
    elif decision_path.exists() and isinstance(decision, dict):
        recommendation = 'STOP_NO_BREAKTHROUGH_RECORDED: decision exists but is not ok; inspect before spending more GPU.'
    elif reports and proof_summary_path.exists():
        recommendation = 'RUN_BREAKTHROUGH_GATE_ONLY: reports and proof_summary exist; run check_exp009_breakthrough.py locally before any relaunch.'
    elif reports:
        recommendation = 'RUN_SUMMARIZER_ONLY: model reports exist; run summarize_exp009_frozen_reports.py and the breakthrough gate locally before any relaunch.'
    elif checkpoints:
        recommendation = 'RECOVERY_POSSIBLE: checkpoints exist but reports are missing; prefer a resume/scoring-only path or inspect run_state before full relaunch.'
    elif predictions:
        recommendation = 'PARTIAL_PREDICTIONS_ONLY: prediction JSONL exists without reports; inspect row counts and rerun scoring if complete.'
    elif state:
        recommendation = 'PARTIAL_STATE_ONLY: run_state exists but no reports/checkpoints; likely interrupted early.'
    else:
        recommendation = 'NO_RECOVERABLE_ARTIFACTS: if GPU is available, a fresh small run may be needed.'

    return {
        'run_dir': str(run_dir),
        'exists': run_dir.is_dir(),
        'env_probe': env,
        'run_state': state,
        'summary': load_json(summary_path) if summary_path.exists() else None,
        'proof_summary': proof_summary,
        'breakthrough_decision': decision,
        'reports': report_payloads,
        'predictions': [{**file_info(path), 'jsonl_rows': count_jsonl_rows(path)} for path in predictions],
        'checkpoints': [file_info(path) for path in checkpoints],
        'recommendation': recommendation,
    }


def emit_markdown(result: dict[str, Any]) -> str:
    lines = [
        '# EXP-009 Run Directory Inspection',
        '',
        f"Run dir: `{result['run_dir']}`",
        f"Exists: `{result['exists']}`",
        '',
        f"Recommendation: **{result['recommendation']}**",
        '',
        '## Reports',
        '',
        '| Name | Accuracy | Exact | Route F1 | Route exact | Invalid pred rate | Path |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    for r in result['reports']:
        def fmt(x: Any) -> str:
            return '' if x is None else (f'{x:.6g}' if isinstance(x, float) else str(x))
        lines.append(f"| {r['name']} | {fmt(r['accuracy'])} | {fmt(r['exact_match'])} | {fmt(r['route_f1'])} | {fmt(r['route_exact_event_set_match'])} | {fmt(r['invalid_prediction_rate'])} | `{r['path']}` |")
    if not result['reports']:
        lines.append('|  |  |  |  |  |  |  |')
    lines += ['', '## Predictions', '', '| Rows | Size bytes | Path |', '|---:|---:|---|']
    for p in result['predictions']:
        lines.append(f"| {p['jsonl_rows']} | {p.get('size_bytes')} | `{p['path']}` |")
    if not result['predictions']:
        lines.append('|  |  |  |')
    lines += ['', '## Checkpoints', '', '| Size bytes | Path |', '|---:|---|']
    for c in result['checkpoints']:
        lines.append(f"| {c.get('size_bytes')} | `{c['path']}` |")
    if not result['checkpoints']:
        lines.append('|  |  |')
    return '\n'.join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', type=Path)
    p.add_argument('--out-json', type=Path)
    p.add_argument('--out-md', type=Path)
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    result = inspect_run_dir(args.run_dir)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(emit_markdown(result) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
