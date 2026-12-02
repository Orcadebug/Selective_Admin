from __future__ import annotations

"""Frozen, external-style scorer for EXP-009 RULER-style JSONL files.

This module deliberately has no torch dependency. It locks a reproducible
benchmark-style evaluation layer around the existing EXP-009 JSONL bridge:

* schema and per-row output checks;
* dataset SHA-256 provenance;
* exact-match / token accuracy scoring for a predictions JSONL file;
* the same symbolic shortcut baselines used as audit controls.

It is still a RULER-style bridge, not official RULER scoring, but it gives the
paper a fixed heldout protocol instead of ad hoc online demos.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

from experiments.exp_009_ruler_mutable_kv.evaluate_jsonl_baselines import evaluate as evaluate_baselines


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        row['_line_no'] = line_no
        rows.append(row)
    return rows


def validate_rows(rows: list[dict]) -> dict:
    errors: list[str] = []
    ids: set[str] = set()
    total_outputs = 0
    single_query_rows = 0
    for idx, row in enumerate(rows):
        label = str(row.get('id', row.get('index', idx)))
        if label in ids:
            errors.append(f'duplicate id/index: {label}')
        ids.add(label)
        for field in ['input', 'outputs']:
            if field not in row:
                errors.append(f'{label}: missing {field}')
        if 'input' in row and not isinstance(row['input'], str):
            errors.append(f'{label}: input is not a string')
        outputs = row.get('outputs', [])
        if not isinstance(outputs, list) or not outputs or not all(isinstance(x, str) for x in outputs):
            errors.append(f'{label}: outputs must be a non-empty list[str]')
        else:
            total_outputs += len(outputs)
        if row.get('question'):
            single_query_rows += 1
            if len(outputs) != 1:
                errors.append(f'{label}: single-query row should have exactly one output')
        if row.get('answers') is not None and row.get('answers') != row.get('outputs'):
            errors.append(f'{label}: answers and outputs disagree')
    return {
        'num_rows': len(rows),
        'num_outputs': total_outputs,
        'single_query_rows': single_query_rows,
        'is_single_query_file': bool(rows) and single_query_rows == len(rows),
        'errors': errors,
        'valid': not errors,
    }


def prediction_key(row: dict, idx: int) -> str:
    return str(row.get('id', row.get('index', idx)))


def normalize_prediction(value) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    return [str(value)]


def load_predictions(path: Path) -> dict[str, list[str]]:
    preds: dict[str, list[str]] = {}
    for idx, row in enumerate(load_jsonl(path)):
        key = str(row.get('id', row.get('index', idx)))
        if 'prediction' in row:
            preds[key] = normalize_prediction(row['prediction'])
        elif 'predictions' in row:
            preds[key] = normalize_prediction(row['predictions'])
        elif 'output' in row:
            preds[key] = normalize_prediction(row['output'])
        else:
            raise ValueError(f'prediction row {key} missing prediction/predictions/output')
    return preds


def score_predictions(rows: list[dict], preds: dict[str, list[str]]) -> dict:
    correct = 0
    total = 0
    exact = 0
    missing = 0
    length_mismatch = 0
    for idx, row in enumerate(rows):
        key = prediction_key(row, idx)
        gold = [str(x) for x in row['outputs']]
        pred = preds.get(key)
        if pred is None:
            pred = []
            missing += 1
        if len(pred) != len(gold):
            length_mismatch += 1
        row_correct = sum(int(a == b) for a, b in zip(gold, pred))
        correct += row_correct
        total += len(gold)
        exact += int(len(pred) == len(gold) and row_correct == len(gold))
    extra = sorted(set(preds) - {prediction_key(row, idx) for idx, row in enumerate(rows)})
    return {
        'accuracy': correct / total if total else 0.0,
        'exact_match': exact / len(rows) if rows else 0.0,
        'correct': correct,
        'num_outputs': total,
        'missing_predictions': missing,
        'prediction_length_mismatch': length_mismatch,
        'extra_prediction_ids': extra[:20],
        'num_extra_prediction_ids': len(extra),
    }


def evaluate_protocol(dataset: Path, predictions: Path | None = None) -> dict:
    rows = load_jsonl(dataset)
    validation = validate_rows(rows)
    result = {
        'protocol': 'exp009_ruler_style_frozen_v1',
        'claim_boundary': 'Fixed EXP-009 RULER-style JSONL protocol; not official RULER benchmark scoring.',
        'dataset': str(dataset),
        'dataset_sha256': sha256_file(dataset),
        'validation': validation,
        'baselines': evaluate_baselines(dataset)['baselines'],
    }
    if predictions is not None:
        result['predictions'] = str(predictions)
        result['predictions_sha256'] = sha256_file(predictions)
        result['model_score'] = score_predictions(rows, load_predictions(predictions))
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('--predictions')
    p.add_argument('--out', help='Optional JSON report path')
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    result = evaluate_protocol(Path(args.dataset), Path(args.predictions) if args.predictions else None)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
