from __future__ import annotations

"""Evaluate simple text baselines on EXP-009 RULER-style JSONL exports.

This is a lightweight audit tool for the exported text/QA bridge. It does not
run the neural model and does not claim official RULER scoring. It helps detect
format/shortcut issues by comparing answer lists from simple symbolic readers.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterable

TRUE_RES = [
    re.compile(r"THE VALUE OF KEY (K\d+) IS (V\d+)"),
    re.compile(r"REMEMBER KEY (K\d+) AS (V\d+)"),
    re.compile(r"KEY (K\d+) HAS NOW BEEN ASSIGNED (V\d+)"),
    re.compile(r"UPDATE KEY (K\d+) TO (V\d+)"),
    re.compile(r"FROM THIS POINT ONWARD KEY (K\d+) MEANS (V\d+)"),
]
CANDIDATE_RES = TRUE_RES + [
    re.compile(r"THE VALUE OF KEY (K\d+) MIGHT (V\d+)"),
    re.compile(r"MENTIONED KEY (K\d+) WITH VALUE (V\d+)"),
    re.compile(r"THE VALUE OF KEY (K\d+) NOT (V\d+)"),
    re.compile(r"THE VALUE OF KEY (K\d+) SAYS (V\d+)"),
    re.compile(r"SOMEONE CLAIMED KEY (K\d+) AS (V\d+)"),
    re.compile(r"KEY (K\d+) MAY LATER BECOME (V\d+)"),
    re.compile(r"KEY (K\d+) WAS ONLY MENTIONED WITH (V\d+)"),
    re.compile(r"RUMOR KEY (K\d+) COULD BE (V\d+)"),
    re.compile(r"DO NOT STORE KEY (K\d+) AS (V\d+)"),
]
VALUE_RE = re.compile(r"\b(V\d+)\b")
QUERY_RE = re.compile(r"WHAT IS VALUE OF KEY (K\d+) \?")


def split_segments(text: str) -> list[str]:
    return [seg.strip() for seg in text.split(' . ') if seg.strip()]


def _match_key_value(segment: str, patterns: list[re.Pattern[str]]) -> tuple[str, str] | None:
    for pat in patterns:
        m = pat.fullmatch(segment)
        if m:
            return m.group(1), m.group(2)
    return None


def _match_true(segment: str) -> tuple[str, str] | None:
    return _match_key_value(segment, TRUE_RES)


def _match_candidate(segment: str) -> tuple[str, str] | None:
    return _match_key_value(segment, CANDIDATE_RES)


def predict_latest_true(input_text: str) -> list[str]:
    latest: dict[str, str] = {}
    preds: list[str] = []
    for seg in split_segments(input_text):
        m = _match_true(seg)
        if m:
            latest[m[0]] = m[1]
            continue
        q = QUERY_RE.fullmatch(seg)
        if q:
            preds.append(latest.get(q.group(1), '<missing>'))
    return preds


def predict_first_true(input_text: str) -> list[str]:
    first: dict[str, str] = {}
    preds: list[str] = []
    for seg in split_segments(input_text):
        m = _match_true(seg)
        if m and m[0] not in first:
            first[m[0]] = m[1]
            continue
        q = QUERY_RE.fullmatch(seg)
        if q:
            preds.append(first.get(q.group(1), '<missing>'))
    return preds


def predict_latest_any_key_value(input_text: str) -> list[str]:
    """Shortcut baseline that treats decoys as writes if they mention KEY/VALUE."""
    latest: dict[str, str] = {}
    preds: list[str] = []
    for seg in split_segments(input_text):
        q = QUERY_RE.fullmatch(seg)
        if q:
            preds.append(latest.get(q.group(1), '<missing>'))
            continue
        m = _match_candidate(seg)
        if m:
            latest[m[0]] = m[1]
    return preds


def predict_latest_global_value(input_text: str) -> list[str]:
    """Recency shortcut: answer every query with the latest V-token seen anywhere.

    This intentionally ignores keys and true/decoy semantics. It catches exports
    where the answer can be solved by a trivial last-value heuristic.
    """
    latest = '<missing>'
    preds: list[str] = []
    for seg in split_segments(input_text):
        q = QUERY_RE.fullmatch(seg)
        if q:
            preds.append(latest)
            continue
        matches = VALUE_RE.findall(seg)
        if matches:
            latest = matches[-1]
    return preds


def predict_latest_true_ignore_key(input_text: str) -> list[str]:
    """A stronger recency baseline that parses true writes but ignores key identity."""
    latest = '<missing>'
    preds: list[str] = []
    for seg in split_segments(input_text):
        m = _match_true(seg)
        if m:
            latest = m[1]
            continue
        q = QUERY_RE.fullmatch(seg)
        if q:
            preds.append(latest)
    return preds


def predict_majority_true(input_text: str) -> list[str]:
    """Overwrite-insensitive baseline: answer with most frequent true value per key.

    Ties keep the earliest value. This is a fairer symbolic control than
    first_true because it can exploit repeated true facts, but it still cannot
    solve mutable-memory updates that require latest-write semantics.
    """
    counts: dict[str, dict[str, int]] = {}
    preds: list[str] = []
    for seg in split_segments(input_text):
        m = _match_true(seg)
        if m:
            key, value = m[0], m[1]
            counts.setdefault(key, {})[value] = counts.setdefault(key, {}).get(value, 0) + 1
            continue
        q = QUERY_RE.fullmatch(seg)
        if q:
            key = q.group(1)
            if key not in counts:
                preds.append('<missing>')
            else:
                # max is stable because dict insertion order preserves earliest tie.
                preds.append(max(counts[key], key=lambda value: counts[key][value]))
    return preds


def _candidate_mentions_and_true_budget(input_text: str) -> tuple[list[tuple[int, str, str]], int]:
    """Return visible KEY/VALUE candidate mentions and oracle write budget."""
    segments = split_segments(input_text)
    candidates: list[tuple[int, str, str]] = []
    true_budget = 0
    for idx, seg in enumerate(segments):
        if _match_true(seg):
            true_budget += 1
        if QUERY_RE.fullmatch(seg):
            continue
        m = _match_candidate(seg)
        if m:
            candidates.append((idx, m[0], m[1]))
    return candidates, true_budget


def _predict_from_admitted_segments(input_text: str, admitted_by_segment: dict[int, tuple[str, str]]) -> list[str]:
    latest: dict[str, str] = {}
    preds: list[str] = []
    for idx, seg in enumerate(split_segments(input_text)):
        q = QUERY_RE.fullmatch(seg)
        if q:
            preds.append(latest.get(q.group(1), '<missing>'))
            continue
        if idx in admitted_by_segment:
            key, value = admitted_by_segment[idx]
            latest[key] = value
    return preds


def predict_budget_matched_random_sparse(input_text: str) -> list[str]:
    """Budget-matched sparse-write control with no grammar privilege.

    The controller sees candidate KEY/VALUE mentions and is given the same write
    budget as the number of true writes in the row, but it randomly chooses which
    candidate mentions to admit. This is a cheap fair control for the sparse
    admission mechanism: matching the oracle write count is not enough unless the
    write route selects the right events. The RNG seed is a hash of the text, so
    scores are deterministic and reproducible.
    """
    candidates, true_budget = _candidate_mentions_and_true_budget(input_text)
    seed = int.from_bytes(hashlib.sha256(input_text.encode('utf-8')).digest()[:8], 'big')
    rng = random.Random(seed)
    admitted = set(rng.sample(range(len(candidates)), min(true_budget, len(candidates))))
    admitted_by_segment = {candidates[i][0]: (candidates[i][1], candidates[i][2]) for i in admitted}
    return _predict_from_admitted_segments(input_text, admitted_by_segment)


def predict_budget_matched_first_candidate_sparse(input_text: str) -> list[str]:
    """Heuristic sparse control: admit the first N KEY/VALUE candidates.

    This matches the true write budget but uses a deterministic position
    heuristic rather than parser knowledge. It catches cases where early facts
    alone are sufficient and is a stronger skeptical control than pure random.
    """
    candidates, true_budget = _candidate_mentions_and_true_budget(input_text)
    chosen = candidates[:true_budget]
    return _predict_from_admitted_segments(input_text, {idx: (key, value) for idx, key, value in chosen})


def predict_budget_matched_last_candidate_sparse(input_text: str) -> list[str]:
    """Heuristic sparse control: admit the last N KEY/VALUE candidates.

    This is a recency-biased budget-matched controller. It is deliberately
    non-oracular: decoys consume budget if they are late visible candidates.
    """
    candidates, true_budget = _candidate_mentions_and_true_budget(input_text)
    chosen = candidates[-true_budget:] if true_budget else []
    return _predict_from_admitted_segments(input_text, {idx: (key, value) for idx, key, value in chosen})


def predict_budget_matched_evenly_spaced_sparse(input_text: str) -> list[str]:
    """Budget-matched sparse control admitting candidates across the whole context.

    Unlike first/last/random, this deterministic controller spreads its write
    budget over visible KEY/VALUE mentions. It tests whether the benchmark is
    solved by simply sampling memory writes throughout the sequence at the right
    average rate, without knowing which mentions are true updates.
    """
    candidates, true_budget = _candidate_mentions_and_true_budget(input_text)
    if true_budget <= 0 or not candidates:
        return _predict_from_admitted_segments(input_text, {})
    if true_budget >= len(candidates):
        chosen = candidates
    else:
        chosen_indices = sorted({round(i * (len(candidates) - 1) / (true_budget - 1)) for i in range(true_budget)}) if true_budget > 1 else [len(candidates) // 2]
        chosen = [candidates[i] for i in chosen_indices]
    return _predict_from_admitted_segments(input_text, {idx: (key, value) for idx, key, value in chosen})


def predict_budget_matched_query_key_last_sparse(input_text: str) -> list[str]:
    """Strong query-aware sparse control with no true/decoy operator knowledge.

    The controller is allowed to inspect which keys are queried and spends the
    true-write budget on the latest visible KEY/VALUE candidate mentions for
    those keys. It is intentionally skeptical: it uses future query-key knowledge,
    but still cannot tell IS writes from MIGHT/NOT/SAYS/MENTIONED decoys.
    """
    candidates, true_budget = _candidate_mentions_and_true_budget(input_text)
    query_keys = {m.group(1) for seg in split_segments(input_text) if (m := QUERY_RE.fullmatch(seg))}
    filtered = [cand for cand in candidates if cand[1] in query_keys]
    chosen = filtered[-true_budget:] if true_budget else []
    return _predict_from_admitted_segments(input_text, {idx: (key, value) for idx, key, value in chosen})


def _predict_recent_candidate_window(input_text: str, window_segments: int) -> list[str]:
    """Answer from recent visible KEY/VALUE mentions within a fixed segment window."""
    recent: list[tuple[int, str, str]] = []
    preds: list[str] = []
    for idx, seg in enumerate(split_segments(input_text)):
        cutoff = idx - window_segments
        if recent and recent[0][0] < cutoff:
            recent = [item for item in recent if item[0] >= cutoff]
        q = QUERY_RE.fullmatch(seg)
        if q:
            key = q.group(1)
            pred = '<missing>'
            for _, cand_key, value in reversed(recent):
                if cand_key == key:
                    pred = value
                    break
            preds.append(pred)
            continue
        m = _match_candidate(seg)
        if m:
            recent.append((idx, m[0], m[1]))
    return preds


def predict_chunk_memory_64(input_text: str) -> list[str]:
    """Cheap chunk-memory/limited-attention control over the last 64 segments.

    This baseline gives a non-neural controller a bounded recent context and a
    visible KEY/VALUE mention parser, but no true-write operator knowledge. It
    tests whether local recency/chunk memory can solve the frozen heldout without
    long-range mutable-memory routing.
    """
    return _predict_recent_candidate_window(input_text, 64)


def predict_chunk_memory_256(input_text: str) -> list[str]:
    """Larger cheap chunk-memory control over the last 256 segments."""
    return _predict_recent_candidate_window(input_text, 256)


BASELINES = {
    'latest_true': predict_latest_true,
    'first_true': predict_first_true,
    'majority_true': predict_majority_true,
    'budget_matched_random_sparse': predict_budget_matched_random_sparse,
    'budget_matched_first_candidate_sparse': predict_budget_matched_first_candidate_sparse,
    'budget_matched_last_candidate_sparse': predict_budget_matched_last_candidate_sparse,
    'budget_matched_evenly_spaced_sparse': predict_budget_matched_evenly_spaced_sparse,
    'budget_matched_query_key_last_sparse': predict_budget_matched_query_key_last_sparse,
    'chunk_memory_64': predict_chunk_memory_64,
    'chunk_memory_256': predict_chunk_memory_256,
    'latest_any_key_value': predict_latest_any_key_value,
    'latest_global_value': predict_latest_global_value,
    'latest_true_ignore_key': predict_latest_true_ignore_key,
}


def score(outputs: list[str], preds: list[str]) -> dict[str, float | int]:
    n = len(outputs)
    correct = sum(int(a == b) for a, b in zip(outputs, preds))
    exact = int(n == len(preds) and correct == n)
    return {
        'num_outputs': n,
        'num_preds': len(preds),
        'correct': correct,
        'accuracy': correct / n if n else 0.0,
        'exact': exact,
    }


def evaluate(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {'path': str(path), 'num_examples': len(rows), 'baselines': {}}
    for name, fn in BASELINES.items():
        totals = {'correct': 0, 'outputs': 0, 'exact': 0, 'pred_len_mismatch': 0}
        for row in rows:
            outputs = row['outputs']
            preds = fn(row['input'])
            if row.get('question') and len(outputs) == 1:
                # Single-query bridge rows include prior queries in the truncated
                # context. Score the answer to the final/current query only.
                preds = preds[-1:] if preds else []
            sc = score(outputs, preds)
            totals['correct'] += int(sc['correct'])
            totals['outputs'] += int(sc['num_outputs'])
            totals['exact'] += int(sc['exact'])
            totals['pred_len_mismatch'] += int(sc['num_outputs'] != sc['num_preds'])
        result['baselines'][name] = {
            'accuracy': totals['correct'] / totals['outputs'] if totals['outputs'] else 0.0,
            'exact_match': totals['exact'] / len(rows) if rows else 0.0,
            'pred_len_mismatch': totals['pred_len_mismatch'],
        }
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('jsonl')
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    print(json.dumps(evaluate(Path(args.jsonl)), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
