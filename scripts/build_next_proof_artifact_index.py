#!/usr/bin/env python3
from __future__ import annotations

"""Build a reproducible artifact index for the EXP-009 next-proof package.

The index is torch-free and read-only. It records file sizes, SHA-256 hashes,
and claim roles so paper/reviewer evidence can be audited without re-running GPU
jobs. It intentionally marks supporting and negative GPU results separately from
the still-missing decisive frozen breakthrough.
"""

import argparse
import json
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ArtifactSpec:
    path: str
    role: str
    required: bool = True
    claim_boundary: str = ""


ARTIFACTS = [
    ArtifactSpec('data/exp009_ruler_style/heldout_hard_4k.jsonl', 'frozen_4k_multiquery_dataset'),
    ArtifactSpec('data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl', 'frozen_4k_singlequery_dataset'),
    ArtifactSpec('data/exp009_ruler_style/heldout_hard_8k.jsonl', 'frozen_8k_multiquery_dataset'),
    ArtifactSpec('data/exp009_ruler_style/heldout_hard_8k_single_query.jsonl', 'frozen_8k_singlequery_dataset'),
    ArtifactSpec('docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json', 'locked_4k_multiquery_scorer_and_controls'),
    ArtifactSpec('docs/paper_assets/exp009_frozen_eval_protocol_report.json', 'locked_4k_singlequery_scorer_and_controls'),
    ArtifactSpec('docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json', 'locked_8k_multiquery_scorer_and_controls'),
    ArtifactSpec('docs/paper_assets/exp009_frozen_eval_protocol_report_8k_single_query.json', 'locked_8k_singlequery_scorer_and_controls'),
    ArtifactSpec('experiments/exp_009_ruler_mutable_kv/frozen_eval_protocol.py', 'external_fixed_scoring_code'),
    ArtifactSpec('experiments/exp_009_ruler_mutable_kv/evaluate_jsonl_baselines.py', 'torch_free_symbolic_and_sparse_controls'),
    ArtifactSpec('experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py', 'no_parser_student_frozen_gpu_runner'),
    ArtifactSpec('experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py', 'learned_dense_and_sparse_baseline_gpu_runner'),
    ArtifactSpec('scripts/run_exp009_next_proof_candidate.sh', 'one_shot_gpu_candidate_runner'),
    ArtifactSpec('scripts/run_exp009_recovery_safe_candidate.sh', 'recovery_safe_gpu_candidate_wrapper'),
    ArtifactSpec('gpu/missions/pending/EXP-009-frozen-weak-recovery-safe-001.md', 'pending_primary_recovery_safe_gpu_mission', required=False, claim_boundary='pending mission; may move to done after execution'),
    ArtifactSpec('gpu/results/EXP-009-frozen-weak-kaggle-studentonly-001.md', 'failed_kaggle_backend_attempt', required=False, claim_boundary='backend failure before CUDA/frozen evidence; not empirical proof'),
    ArtifactSpec('docs/exp009_current_gpu_backend_blocker.md', 'current_gpu_backend_blocker_note'),
    ArtifactSpec('scripts/summarize_exp009_frozen_reports.py', 'post_gpu_frozen_report_summarizer'),
    ArtifactSpec('scripts/check_exp009_breakthrough.py', 'breakthrough_gate'),
    ArtifactSpec('scripts/audit_next_proof_package.py', 'objective_audit'),
    ArtifactSpec('scripts/inspect_exp009_run_dir.py', 'pre_relaunch_run_directory_inspector'),
    ArtifactSpec('scripts/preflight_exp009_gpu_spend.py', 'gpu_spend_preflight_gate'),
    ArtifactSpec('docs/exp009_gpu_spend_preflight.md', 'current_gpu_spend_preflight'),
    ArtifactSpec('docs/paper_assets/exp009_gpu_spend_preflight.json', 'current_gpu_spend_preflight_json'),
    ArtifactSpec('docs/exp009_primary_run_dir_inspection.md', 'current_primary_run_directory_inspection'),
    ArtifactSpec('docs/paper_assets/exp009_primary_run_dir_inspection.json', 'current_primary_run_directory_inspection_json'),
    ArtifactSpec('docs/next_proof_package_objective_audit.md', 'objective_status_matrix'),
    ArtifactSpec('docs/next_proof_package_manifest.md', 'human_manifest'),
    ArtifactSpec('docs/next_proof_package_gpu_worker_runbook.md', 'gpu_worker_runbook'),
    ArtifactSpec('docs/exp013_teacher16k_kaggle_note.md', 'supporting_16k_generalization_note', claim_boundary='online synthetic teacher-distill evidence, not frozen JSONL proof'),
    ArtifactSpec('docs/paper_assets/exp013_teacher16k_kaggle_summary_rows.json', 'supporting_16k_generalization_rows', claim_boundary='online synthetic teacher-distill evidence, not frozen JSONL proof'),
    ArtifactSpec('gpu/results/EXP-013-run-002.md', 'supporting_kaggle_teacher_distill_16k_result', claim_boundary='teacher still parser-calibrated; not decisive frozen JSONL proof'),
    ArtifactSpec('gpu/results/EXP-009-frozen-taskwrite-4k-a100-001.md', 'negative_no_teacher_task_write_frozen_result', required=False, claim_boundary='negative control: task/write pressure alone collapsed'),
    ArtifactSpec('gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json', 'decisive_4k_frozen_weak_candidate_breakthrough_gate', claim_boundary='primary frozen no-parser-label candidate gate; ok=true means breakthrough candidate, still distinguish from 8k follow-up'),
    ArtifactSpec('gpu/results/EXP-009-frozen-weak-kaggle-regen-003/student_teacher_distilled_frozen_report.json', 'decisive_4k_frozen_weak_candidate_student_report', claim_boundary='primary frozen JSONL no-parser-label student report'),
    ArtifactSpec('gpu/results/EXP-009-frozen-weak-kaggle-regen-003/student_teacher_distilled_frozen_predictions.jsonl', 'decisive_4k_frozen_weak_candidate_predictions', claim_boundary='external/fixed scorer prediction input/output audit trail'),
    ArtifactSpec('gpu/results/EXP-009-frozen-weak-kaggle-regen-003/proof_summary.json', 'decisive_4k_frozen_weak_candidate_proof_summary', claim_boundary='summary versus locked non-privileged controls'),
    ArtifactSpec('gpu/results/EXP-009-frozen-weak-kaggle-regen-003/env_probe.json', 'decisive_4k_frozen_weak_candidate_environment_probe', claim_boundary='Kaggle runtime/CUDA audit metadata'),
    ArtifactSpec('docs/active_goal_completion_audit.md', 'completion_audit', claim_boundary='final goal completion decision with explicit claim boundaries'),
]


def file_record(spec: ArtifactSpec) -> dict:
    path = ROOT / spec.path
    rec = asdict(spec)
    rec['exists'] = path.is_file()
    if path.is_file():
        data = path.read_bytes()
        rec['size_bytes'] = len(data)
        rec['sha256'] = sha256(data).hexdigest()
    else:
        rec['size_bytes'] = None
        rec['sha256'] = None
    return rec


def build_index() -> dict:
    artifacts = [file_record(spec) for spec in ARTIFACTS]
    missing_required = [a['path'] for a in artifacts if a['required'] and not a['exists']]
    decisive_candidates = sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'gpu/results').glob('EXP-009*/breakthrough_decision.json'))
    decisive_ok = []
    for rel in decisive_candidates:
        try:
            payload = json.loads((ROOT / rel).read_text())
        except json.JSONDecodeError:
            continue
        if payload.get('ok'):
            decisive_ok.append(rel)
    return {
        'index_kind': 'research_exp_next_proof_artifact_index',
        'claim_boundary': 'Reproducibility index only. A decisive frozen no-parser-label breakthrough requires an ok breakthrough_decision.json; supporting/negative artifacts are labeled separately.',
        'artifact_count': len(artifacts),
        'missing_required': missing_required,
        'decisive_breakthrough_decisions': decisive_candidates,
        'decisive_ok_decisions': decisive_ok,
        'overall_status': 'BREAKTHROUGH_ARTIFACT_PRESENT' if decisive_ok else 'NO_DECISIVE_FROZEN_BREAKTHROUGH_ARTIFACT',
        'artifacts': artifacts,
    }


def emit_markdown(index: dict) -> str:
    lines = [
        '# Next Proof Package Artifact Index',
        '',
        f"Overall status: **{index['overall_status']}**",
        '',
        index['claim_boundary'],
        '',
        f"Artifacts indexed: {index['artifact_count']}",
        f"Missing required artifacts: {len(index['missing_required'])}",
        '',
        '| Role | Path | Required | Exists | SHA-256 | Boundary |',
        '|---|---|---:|---:|---|---|',
    ]
    for a in index['artifacts']:
        boundary = str(a.get('claim_boundary') or '').replace('|', '\\|')
        sha = a.get('sha256') or ''
        lines.append(f"| {a['role']} | `{a['path']}` | {a['required']} | {a['exists']} | `{sha}` | {boundary} |")
    if index['decisive_breakthrough_decisions']:
        lines += ['', '## Breakthrough decision files found', '']
        for rel in index['decisive_breakthrough_decisions']:
            lines.append(f'- `{rel}`')
    else:
        lines += ['', '## Breakthrough decision files found', '', 'None.']
    return '\n'.join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--out-json', type=Path, default=Path('docs/paper_assets/next_proof_artifact_index.json'))
    p.add_argument('--out-md', type=Path, default=Path('docs/next_proof_artifact_index.md'))
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    index = build_index()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(index, indent=2, sort_keys=True) + '\n')
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(emit_markdown(index) + '\n')
    print(json.dumps({'ok': not index['missing_required'], 'overall_status': index['overall_status'], 'artifact_count': index['artifact_count'], 'missing_required': index['missing_required']}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
