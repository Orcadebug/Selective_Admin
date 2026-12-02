#!/usr/bin/env python3
from __future__ import annotations

"""Gate EXP-009 frozen proof summaries into breakthrough / no-go status.

Use this after ``scripts/summarize_exp009_frozen_reports.py`` writes a
``proof_summary.json``. It is intentionally conservative: a student must beat
locked non-privileged controls on both accuracy and exact match, and optional
route-quality thresholds can be enforced before calling the result a candidate
breakthrough.
"""

import argparse
import json
from pathlib import Path
from typing import Iterable


def best_student_row(summary: dict) -> dict | None:
    students = [row for row in summary.get('rows', []) if str(row.get('name', '')).startswith('student')]
    if not students:
        return None
    return max(students, key=lambda row: (float(row.get('accuracy', 0.0)), float(row.get('exact_match', 0.0))))


def evaluate(summary: dict, min_route_f1: float | None = None, min_route_exact: float | None = None) -> dict:
    row = best_student_row(summary)
    if row is None:
        return {'status': 'NO_STUDENT_REPORT', 'ok': False, 'reason': 'No student row found in proof summary.'}

    reasons: list[str] = []
    if not row.get('beats_best_control_accuracy'):
        reasons.append('student does not beat best non-privileged control accuracy')
    if not row.get('beats_best_control_exact'):
        reasons.append('student does not beat best non-privileged control exact match')
    if row.get('student_uses_parser_route_target') is True:
        reasons.append('student used parser route_target')
    if min_route_f1 is not None:
        route_f1 = row.get('route_f1')
        if route_f1 is None or float(route_f1) < min_route_f1:
            reasons.append(f'route_f1 below threshold {min_route_f1}')
    if min_route_exact is not None:
        route_exact = row.get('route_exact_event_set_match')
        if route_exact is None or float(route_exact) < min_route_exact:
            reasons.append(f'route_exact_event_set_match below threshold {min_route_exact}')

    if reasons:
        return {'status': 'NO_BREAKTHROUGH', 'ok': False, 'reason': '; '.join(reasons), 'best_student': row}
    return {'status': 'BREAKTHROUGH_CANDIDATE', 'ok': True, 'reason': 'Student beats frozen controls and passes configured route-quality gates.', 'best_student': row}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('proof_summary_json')
    p.add_argument('--min-route-f1', type=float, default=None)
    p.add_argument('--min-route-exact', type=float, default=None)
    p.add_argument('--out', help='Optional JSON decision output path.')
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    summary = json.loads(Path(args.proof_summary_json).read_text())
    decision = evaluate(summary, min_route_f1=args.min_route_f1, min_route_exact=args.min_route_exact)
    text = json.dumps(decision, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n')
    print(text)
    if not decision['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
