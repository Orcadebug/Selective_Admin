#!/usr/bin/env python3
from __future__ import annotations

"""Extract JSON metric blocks from Kaggle GPU mission result markdown.

Kaggle runner stores notebook logs as a JSON array inside `## Kaggle logs`.
The experiment commands print JSON objects to stdout; this tool recovers those
objects and emits compact tables. It is intentionally generic and read-only so
paper tables can be regenerated from preserved provenance files.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Any


def _log_payload(markdown: str) -> str:
    m = re.search(r"## Kaggle logs\n\n```text\n(.*?)\n```", markdown, re.S)
    if not m:
        return ""
    payload = m.group(1).strip()
    try:
        rows = json.loads(payload)
    except json.JSONDecodeError:
        return payload
    return "".join(row.get("data", "") for row in rows if row.get("stream_name") == "stdout")


def _json_objects_from_text(text: str) -> list[dict[str, Any]]:
    starts = [m.start() for m in re.finditer(r"\{\n  \"", text)]
    objects: list[dict[str, Any]] = []
    for start in starts:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = text[start : i + 1]
                    try:
                        obj = json.loads(blob)
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        objects.append(obj)
                    break
    return objects


def extract_metric_blocks(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    payload = _log_payload(text)
    return [obj for obj in _json_objects_from_text(payload) if any(isinstance(v, dict) and "evals" in v for v in obj.values())]


def rows_for_block(path: Path, block_index: int, block: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, payload in block.items():
        if not isinstance(payload, dict) or "evals" not in payload:
            continue
        for ev in payload["evals"]:
            rows.append(
                {
                    "file": path.name,
                    "block": block_index,
                    "model": model,
                    "seq_len": ev.get("seq_len"),
                    "exact_match": ev.get("exact_match"),
                    "query_accuracy": ev.get("query_accuracy"),
                    "write_rate": ev.get("write_rate"),
                    "gate_on_value": ev.get("gate_on_value"),
                    "gate_on_distractor": ev.get("gate_on_distractor"),
                    "train_ms_per_step": payload.get("train_ms_per_step"),
                }
            )
    return rows


def summarize(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        for i, block in enumerate(extract_metric_blocks(path)):
            rows.extend(rows_for_block(path, i, block))
    return rows


def emit_markdown(rows: list[dict[str, Any]]) -> str:
    headers = ["file", "block", "model", "seq_len", "exact", "query_acc", "write_rate", "gate_value", "gate_distr", "ms/step"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        vals = [
            r["file"],
            r["block"],
            r["model"],
            r["seq_len"],
            _fmt(r["exact_match"]),
            _fmt(r["query_accuracy"]),
            _fmt(r["write_rate"]),
            _fmt(r["gate_on_value"]),
            _fmt(r["gate_on_distractor"]),
            _fmt(r["train_ms_per_step"]),
        ]
        lines.append("| " + " | ".join(str(v) for v in vals) + " |")
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        if abs(x) >= 100:
            return f"{x:.1f}"
        return f"{x:.5f}".rstrip("0").rstrip(".")
    return "" if x is None else str(x)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--json", action="store_true", help="Emit JSON rows instead of markdown")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    rows = summarize(args.paths)
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
    else:
        print(emit_markdown(rows))


if __name__ == "__main__":
    main()
