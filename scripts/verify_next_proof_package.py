#!/usr/bin/env python3
from __future__ import annotations

"""Torch-free verifier for the EXP-009 next proof package.

This checks the local artifacts prepared before spending GPU: frozen heldout
files, protocol reports, candidate mission docs, discovery doc, and key scripts.
It intentionally does not validate neural performance; GPU reports are required
for that.
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_DATASETS = {
    'data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl': 'e791040b77544601ebe456929297e402835a44d83011ce48be68164fd0f7490f',
    'data/exp009_ruler_style/heldout_hard_4k.jsonl': '59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec',
    'data/exp009_ruler_style/heldout_hard_8k_single_query.jsonl': 'e0dc2ef89452ccba0f95ddf42080794c9dbc813d73014c50a8991e9ce6dcfd1c',
    'data/exp009_ruler_style/heldout_hard_8k.jsonl': '29d4e8a3d25c13425f7c4231a36f21e59a85f1a1f8f63d1243927758a9f5ccd3',
}

EXPECTED_REPORTS = {
    'docs/paper_assets/exp009_frozen_eval_protocol_report.json': 'data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl',
    'docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json': 'data/exp009_ruler_style/heldout_hard_4k.jsonl',
    'docs/paper_assets/exp009_frozen_eval_protocol_report_8k_single_query.json': 'data/exp009_ruler_style/heldout_hard_8k_single_query.jsonl',
    'docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json': 'data/exp009_ruler_style/heldout_hard_8k.jsonl',
}

REQUIRED_FILES = [
    'experiments/exp_009_ruler_mutable_kv/frozen_eval_protocol.py',
    'experiments/exp_009_ruler_mutable_kv/evaluate_jsonl_baselines.py',
    'experiments/exp_009_ruler_mutable_kv/text_tokenizer.py',
    'experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py',
    'experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py',
    'scripts/summarize_exp009_frozen_reports.py',
    'scripts/check_exp009_breakthrough.py',
    'scripts/run_exp009_next_proof_candidate.sh',
    'docs/next_proof_package_gpu_mission_candidate.md',
    'docs/next_proof_package_gpu_worker_runbook.md',
    'docs/next_proof_package_final_local_handoff.md',
    'docs/next_proof_package_discovery_campaign.md',
    'docs/next_proof_package_pre_gpu_audit.md',
    'docs/next_proof_package_manifest.md',
    'docs/paper_assets/exp009_frozen_protocol_index.md',
    'docs/exp013_teacher16k_kaggle_note.md',
    'docs/paper_assets/exp013_teacher16k_kaggle_summary_rows.json',
    'scripts/audit_next_proof_package.py',
    'docs/next_proof_package_objective_audit.md',
    'docs/paper_assets/next_proof_package_objective_audit.json',
    'scripts/build_next_proof_artifact_index.py',
    'docs/next_proof_artifact_index.md',
    'docs/paper_assets/next_proof_artifact_index.json',
    'scripts/inspect_exp009_run_dir.py',
    'docs/exp009_primary_run_dir_inspection.md',
    'docs/paper_assets/exp009_primary_run_dir_inspection.json',
    'scripts/run_exp009_recovery_safe_candidate.sh',
    'scripts/preflight_exp009_gpu_spend.py',
    'docs/exp009_gpu_spend_preflight.md',
    'docs/paper_assets/exp009_gpu_spend_preflight.json',
    'docs/exp009_current_gpu_backend_blocker.md',
    'docs/exp009_frozen_weak_kaggle_regen_003_note.md',
    'gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json',
    'gpu/results/EXP-009-frozen-weak-kaggle-regen-003/student_teacher_distilled_frozen_report.json',
    'gpu/results/EXP-009-frozen-weak-kaggle-regen-003/student_teacher_distilled_frozen_predictions.jsonl',
    'gpu/results/EXP-009-frozen-weak-kaggle-regen-003/proof_summary.json',
    'docs/active_goal_completion_audit.md',
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fail(errors: list[str], msg: str) -> None:
    errors.append(msg)


def verify() -> dict:
    errors: list[str] = []
    for rel in REQUIRED_FILES:
        if not (ROOT / rel).is_file():
            fail(errors, f'missing required file: {rel}')

    for rel, expected_hash in EXPECTED_DATASETS.items():
        path = ROOT / rel
        if not path.is_file():
            fail(errors, f'missing dataset: {rel}')
            continue
        actual = sha256_file(path)
        if actual != expected_hash:
            fail(errors, f'dataset hash mismatch: {rel}: {actual} != {expected_hash}')

    for report_rel, dataset_rel in EXPECTED_REPORTS.items():
        path = ROOT / report_rel
        if not path.is_file():
            fail(errors, f'missing protocol report: {report_rel}')
            continue
        report = json.loads(path.read_text())
        if report.get('protocol') != 'exp009_ruler_style_frozen_v1':
            fail(errors, f'wrong protocol in {report_rel}: {report.get("protocol")}')
        if report.get('dataset') != dataset_rel:
            fail(errors, f'wrong dataset in {report_rel}: {report.get("dataset")} != {dataset_rel}')
        if report.get('dataset_sha256') != EXPECTED_DATASETS[dataset_rel]:
            fail(errors, f'report hash mismatch in {report_rel}')
        if not report.get('validation', {}).get('valid'):
            fail(errors, f'invalid validation in {report_rel}')
        baselines = report.get('baselines', {})
        for required in ['latest_true', 'latest_any_key_value', 'budget_matched_random_sparse', 'budget_matched_first_candidate_sparse', 'budget_matched_last_candidate_sparse', 'budget_matched_evenly_spaced_sparse', 'budget_matched_query_key_last_sparse', 'chunk_memory_64', 'chunk_memory_256']:
            if required not in baselines:
                fail(errors, f'missing baseline {required} in {report_rel}')

    mission = (ROOT / 'docs/next_proof_package_gpu_mission_candidate.md').read_text()
    for snippet in ['--teacher-label-source weak_candidates', 'INCLUDE_TASK_WRITE', 'SKIP_TEACHER_SCORE', 'ONLY_TASK_WRITE', 'SOFT_EVAL', 'scripts/summarize_exp009_frozen_reports.py']:
        if snippet not in mission:
            fail(errors, f'mission doc missing snippet: {snippet}')

    runner = (ROOT / 'scripts/run_exp009_next_proof_candidate.sh').read_text()
    for snippet in ['--teacher-label-source weak_candidates', 'INCLUDE_TASK_WRITE', 'SKIP_TEACHER_SCORE', 'ONLY_TASK_WRITE', 'SOFT_EVAL', 'summarize_exp009_frozen_reports.py', 'check_exp009_breakthrough.py', 'PyTorch is not installed', 'torch.cuda.is_available()', 'env_probe.json', 'PROOF_SMOKE', '--max-eval-rows']:
        if snippet not in runner:
            fail(errors, f'one-shot runner missing snippet: {snippet}')
    if '--teacher-label-source parser' in runner:
        fail(errors, 'one-shot runner should not run parser-label fallback')
    if 'Status: candidate only' not in mission:
        fail(errors, 'mission doc should remain candidate-only unless user approves GPU spend')


    decision_path = ROOT / 'gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json'
    if decision_path.is_file():
        decision = json.loads(decision_path.read_text())
        if decision.get('status') != 'BREAKTHROUGH_CANDIDATE' or not decision.get('ok'):
            fail(errors, 'regen-003 breakthrough decision is not ok')
        student = decision.get('best_student', {})
        if student.get('student_uses_parser_route_target') is not False:
            fail(errors, 'regen-003 student should not use parser route target')
        if student.get('teacher_label_source') != 'weak_candidates':
            fail(errors, 'regen-003 teacher label source should be weak_candidates')
        if float(student.get('accuracy', 0.0)) <= 0.7177734375 or float(student.get('exact_match', 0.0)) <= 0.015625:
            fail(errors, 'regen-003 student does not beat locked non-privileged control bar')

    discovery = (ROOT / 'docs/next_proof_package_discovery_campaign.md').read_text()
    for snippet in ['jobs submitted: 0', 'execute=False', 'Candidate 1']:
        if snippet not in discovery:
            fail(errors, f'discovery doc missing credit-conservation snippet: {snippet}')

    return {
        'ok': not errors,
        'errors': errors,
        'datasets_checked': len(EXPECTED_DATASETS),
        'reports_checked': len(EXPECTED_REPORTS),
        'required_files_checked': len(REQUIRED_FILES),
    }


def main() -> None:
    result = verify()
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
