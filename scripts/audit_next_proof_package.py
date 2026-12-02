#!/usr/bin/env python3
from __future__ import annotations

"""Torch-free objective audit for the Research_exp next proof package.

This is an honesty/readiness layer, not an experiment. It checks the local
artifacts against the user-facing objective and explicitly separates completed
package pieces from the decisive empirical blocker.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_next_proof_package import verify
PRIMARY_4K_REPORT = ROOT / 'docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json'
GENERALIZATION_8K_REPORT = ROOT / 'docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json'
EXP013_ROWS = ROOT / 'docs/paper_assets/exp013_teacher16k_kaggle_summary_rows.json'
PRIMARY_DECISION_CANDIDATES = [
    ROOT / 'gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json',
    ROOT / 'gpu/results/EXP-009-frozen-teacher-distill-weak-candidates-rs005/breakthrough_decision.json',
    ROOT / 'gpu/results/EXP-009-frozen-weak-studentonly-4k-s600-b4-rs005/breakthrough_decision.json',
]


def load_json(path: Path) -> dict[str, Any] | list[Any]:
    return json.loads(path.read_text())


def best_non_privileged(report: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    controls = {k: v for k, v in report['baselines'].items() if k != 'latest_true'}
    return max(controls.items(), key=lambda item: (item[1].get('accuracy', 0.0), item[1].get('exact_match', 0.0)))


def exp013_support() -> dict[str, Any]:
    if not EXP013_ROWS.exists():
        return {'present': False}
    rows = load_json(EXP013_ROWS)
    assert isinstance(rows, list)
    student = [r for r in rows if r.get('model') == 'student_teacher_distilled']
    task = [r for r in rows if r.get('model') == 'task_write']
    return {
        'present': True,
        'student_seq_lens': [r.get('seq_len') for r in student],
        'student_min_exact': min((float(r.get('exact_match', 0.0)) for r in student), default=0.0),
        'student_min_query_accuracy': min((float(r.get('query_accuracy', 0.0)) for r in student), default=0.0),
        'student_min_write_rate': min((float(r.get('write_rate', 0.0)) for r in student), default=0.0),
        'task_write_max_query_accuracy': max((float(r.get('query_accuracy', 0.0)) for r in task), default=None),
        'claim_boundary': 'supporting online synthetic teacher-distillation/generalization evidence only; not frozen JSONL breakthrough',
    }


def breakthrough_state() -> dict[str, Any]:
    found = []
    for path in PRIMARY_DECISION_CANDIDATES:
        if path.exists():
            try:
                payload = load_json(path)
            except json.JSONDecodeError as exc:
                payload = {'parse_error': str(exc)}
            found.append({'path': str(path.relative_to(ROOT)), 'payload': payload})
    ok = any(bool(item.get('payload', {}).get('ok')) for item in found if isinstance(item.get('payload'), dict))
    return {
        'present': bool(found),
        'ok': ok,
        'decisions': found,
        'blocker': None if ok else 'No frozen no-parser/weak-candidate student breakthrough_decision.json currently proves a win over locked controls.',
    }


def audit() -> dict[str, Any]:
    package = verify()
    report4 = load_json(PRIMARY_4K_REPORT)
    report8 = load_json(GENERALIZATION_8K_REPORT)
    assert isinstance(report4, dict) and isinstance(report8, dict)
    best4_name, best4 = best_non_privileged(report4)
    best8_name, best8 = best_non_privileged(report8)
    bstate = breakthrough_state()
    exp013 = exp013_support()
    requirements = [
        {
            'requirement': 'weaken/remove privileged parser-style route supervision',
            'status': 'blocked' if not bstate['ok'] else 'met',
            'evidence': 'Student code path uses teacher gates rather than parser route_target; weak-candidate teacher labels exist. Decisive frozen success is still missing.' if not bstate['ok'] else 'Frozen weak-candidate student breakthrough decision is present and ok; student_uses_parser_route_target=false.',
        },
        {
            'requirement': 'frozen benchmark-style JSONL evaluation protocol',
            'status': 'met' if package['ok'] and package['datasets_checked'] >= 4 and package['reports_checked'] >= 4 else 'blocked',
            'evidence': f"verifier ok={package['ok']}; datasets={package['datasets_checked']}; reports={package['reports_checked']}; protocol={report4.get('protocol')}",
        },
        {
            'requirement': 'stronger fair baselines',
            'status': 'partly_met',
            'evidence': f"4k best non-privileged control is {best4_name} acc={best4['accuracy']} exact={best4['exact_match']}; budget-matched random/first/last/even/query-key sparse controls and cheap chunk-memory 64/256 controls are locked. Learned dense runner exists but should only spend GPU after student promise or reviewer need.",
        },
        {
            'requirement': 'one clean generalization jump',
            'status': 'supporting_only' if exp013.get('present') else 'prepared_not_run',
            'evidence': 'EXP-013 online synthetic teacher-distilled student reaches exact/query 1.0 through ~16k, but not frozen JSONL.' if exp013.get('present') else f"8k frozen report prepared; best non-privileged {best8_name} acc={best8['accuracy']} exact={best8['exact_match']}",
        },
        {
            'requirement': 'real narrow efficiency / predicted-route accounting',
            'status': 'instrumented_not_proven',
            'evidence': 'Frozen neural reports include write-rate, route precision/recall/F1/exact-set audit, and dense Python wall-clock including router/write accounting; optimized sparse-kernel speed claim still not made.' if not bstate['ok'] else 'Breakthrough report includes predicted-route write-rate and route precision/recall/F1/exact-set audit plus dense Python wall-clock including router/write accounting; this is narrow accounting, not an optimized sparse-kernel speed claim.',
        },
    ]
    return {
        'overall_status': 'BREAKTHROUGH_READY' if bstate['ok'] else 'BLOCKED_ON_DECISIVE_FROZEN_GPU_RESULT',
        'package_verifier': package,
        'primary_4k_control_bar': {'name': best4_name, **best4},
        'generalization_8k_control_bar': {'name': best8_name, **best8},
        'exp013_support': exp013,
        'breakthrough_state': bstate,
        'requirements': requirements,
        'next_action': 'Run exactly one result-safe frozen weak-candidate/no-parser-label GPU candidate; inspect breakthrough_decision.json before any follow-up.' if not bstate['ok'] else 'Prepare final paper package; optional next GPU spend should be limited to one 8k frozen generalization follow-up or one learned-dense baseline only if needed for reviewer-proof.',
    }


def emit_markdown(result: dict[str, Any]) -> str:
    lines = [
        '# Next Proof Package Objective Audit',
        '',
        f"Overall status: **{result['overall_status']}**",
        '',
        '## Requirement matrix',
        '',
        '| Requirement | Status | Evidence |',
        '|---|---|---|',
    ]
    for row in result['requirements']:
        evidence = str(row['evidence']).replace('|', '\\|').replace('\n', ' ')
        lines.append(f"| {row['requirement']} | {row['status']} | {evidence} |")
    lines.extend([
        '',
        '## Current control bars',
        '',
        f"- 4k frozen multi-query: `{result['primary_4k_control_bar']['name']}` accuracy `{result['primary_4k_control_bar']['accuracy']}`, exact `{result['primary_4k_control_bar']['exact_match']}`.",
        f"- 8k frozen multi-query: `{result['generalization_8k_control_bar']['name']}` accuracy `{result['generalization_8k_control_bar']['accuracy']}`, exact `{result['generalization_8k_control_bar']['exact_match']}`.",
        '',
        '## Next action',
        '',
        result['next_action'],
        '',
    ])
    blocker = result.get('breakthrough_state', {}).get('blocker')
    if blocker:
        lines.extend(['## Active blocker', '', blocker, ''])
    return '\n'.join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--out-json', type=Path, default=None)
    p.add_argument('--out-md', type=Path, default=None)
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    result = audit()
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    md = emit_markdown(result)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
