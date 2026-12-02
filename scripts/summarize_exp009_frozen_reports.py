#!/usr/bin/env python3
from __future__ import annotations

"""Summarize EXP-009 frozen neural reports against locked controls.

This torch-free utility is meant to run after a GPU mission such as
``frozen_teacher_distill_eval.py``. It reads one or more report JSON files,
compares model accuracy/exact match to the frozen non-privileged controls, and
emits a compact decision table for the next-proof package.
"""

import argparse
import json
from pathlib import Path
from typing import Iterable


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def best_non_privileged_control(baselines: dict) -> tuple[str, dict]:
    controls = {name: metrics for name, metrics in baselines.items() if name != 'latest_true'}
    if not controls:
        raise ValueError('no non-privileged controls found')
    return max(controls.items(), key=lambda item: (item[1].get('accuracy', 0.0), item[1].get('exact_match', 0.0)))


def report_row(path: Path, baseline_report: dict) -> dict:
    report = load_json(path)
    control_name, control = best_non_privileged_control(baseline_report['baselines'])
    score = report.get('model_score', {})
    neural = report.get('neural_run', {})
    frozen_metrics = neural.get('frozen_eval_metrics', {})
    accuracy = float(score.get('accuracy', 0.0))
    exact = float(score.get('exact_match', 0.0))
    control_accuracy = float(control.get('accuracy', 0.0))
    control_exact = float(control.get('exact_match', 0.0))
    return {
        'path': str(path),
        'name': neural.get('name', neural.get('mode', path.stem)),
        'accuracy': accuracy,
        'exact_match': exact,
        'beats_best_control_accuracy': accuracy > control_accuracy,
        'beats_best_control_exact': exact > control_exact,
        'best_control': control_name,
        'best_control_accuracy': control_accuracy,
        'best_control_exact_match': control_exact,
        'mean_write_rate': frozen_metrics.get('mean_write_rate'),
        'ideal_write_rate': frozen_metrics.get('ideal_write_rate'),
        'route_precision': frozen_metrics.get('route_precision'),
        'route_recall': frozen_metrics.get('route_recall'),
        'route_f1': frozen_metrics.get('route_f1'),
        'route_exact_event_set_match': frozen_metrics.get('route_exact_event_set_match'),
        'frozen_eval_ms_per_row': frozen_metrics.get('frozen_eval_ms_per_row'),
        'student_uses_parser_route_target': neural.get('student_uses_parser_route_target'),
        'teacher_label_source': neural.get('teacher_label_source'),
        'teacher_route_supervision': neural.get('teacher_route_supervision'),
    }


def summarize(report_paths: list[Path], baseline_path: Path) -> dict:
    baseline_report = load_json(baseline_path)
    rows = [report_row(path, baseline_report) for path in report_paths]
    breakthrough_rows = [
        row for row in rows
        if row['beats_best_control_accuracy'] and row['beats_best_control_exact']
    ]
    student_rows = [row for row in rows if str(row['name']).startswith('student')]
    return {
        'baseline_path': str(baseline_path),
        'best_non_privileged_control': best_non_privileged_control(baseline_report['baselines'])[0],
        'rows': rows,
        'breakthrough_candidate_count': len(breakthrough_rows),
        'student_breakthrough': any(row in breakthrough_rows for row in student_rows),
        'decision': decision(rows),
    }


def decision(rows: list[dict]) -> str:
    students = [row for row in rows if str(row['name']).startswith('student')]
    if not students:
        return 'NO_STUDENT_REPORT: run frozen_teacher_distill_eval or include student report.'
    best_student = max(students, key=lambda row: (row['accuracy'], row['exact_match']))
    if best_student['beats_best_control_accuracy'] and best_student['beats_best_control_exact']:
        route_f1 = best_student.get('route_f1')
        route_note = '' if route_f1 is None else f" route_f1={route_f1:.4f}."
        return f"PROMISING: best student beats frozen non-privileged controls.{route_note} Audit before claiming breakthrough."
    return 'NO_BREAKTHROUGH: best student does not beat frozen non-privileged controls; inspect teacher/task_write and consider fallback candidate only if budget allows.'


def markdown_table(rows: list[dict]) -> str:
    headers = ['name', 'acc', 'exact', 'beats_acc', 'beats_exact', 'write_rate', 'route_f1', 'route_exact', 'ms/row']
    lines = ['| ' + ' | '.join(headers) + ' |', '|---|---:|---:|---|---|---:|---:|---:|---:|']
    for row in rows:
        def fmt(value):
            return '' if value is None else (f'{value:.4f}' if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join([
            str(row['name']),
            fmt(row['accuracy']),
            fmt(row['exact_match']),
            str(row['beats_best_control_accuracy']),
            str(row['beats_best_control_exact']),
            fmt(row.get('mean_write_rate')),
            fmt(row.get('route_f1')),
            fmt(row.get('route_exact_event_set_match')),
            fmt(row.get('frozen_eval_ms_per_row')),
        ]) + ' |')
    return '\n'.join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('reports', nargs='+', help='Frozen neural report JSON files.')
    p.add_argument('--baseline-report', default='docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json')
    p.add_argument('--out', help='Optional JSON summary output path.')
    p.add_argument('--markdown-out', help='Optional markdown table output path.')
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    summary = summarize([Path(x) for x in args.reports], Path(args.baseline_report))
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n')
    if args.markdown_out:
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown_table(summary['rows']) + '\n\n' + summary['decision'] + '\n')
    print(text)


if __name__ == '__main__':
    main()
