#!/usr/bin/env python3
"""Create a markdown GPU mission file in gpu/missions/pending/."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PENDING = ROOT / "gpu" / "missions" / "pending"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", help="Example: EXP-000-run-001")
    parser.add_argument("--title", default="GPU mission")
    parser.add_argument(
        "--commands",
        action="append",
        default=[],
        help="Command to run on the GPU runtime. Repeat for multiple commands.",
    )
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    PENDING.mkdir(parents=True, exist_ok=True)
    path = PENDING / f"{args.run_id}.md"
    if path.exists():
        raise SystemExit(f"Mission already exists: {path}")

    commands = args.commands or ["python gpu/runner/smoke_cuda.py"]
    command_block = "\n".join(f"{idx}. `{cmd}`" for idx, cmd in enumerate(commands, 1))
    created = datetime.now(timezone.utc).isoformat()

    content = f"""# GPU Mission {args.run_id}

Title: {args.title}
Created UTC: {created}

## Goal

Execute this mission on the Colab-backed GPU runtime from VS Code and write a result file.

## Required setup

1. Sync the latest local repository files into the Colab runtime.
2. Confirm the runtime has a CUDA GPU.
3. Run all commands from the repository root in the synced runtime.

## Commands

{command_block}

## Report destination

Write the complete result to `gpu/results/{args.run_id}.md`.

## Result requirements

Include environment information, exact commands, stdout/stderr, tracebacks, pass/fail status, and recommended next action.

## Notes

{args.notes}
"""
    path.write_text(content)
    print(path)


if __name__ == "__main__":
    main()
