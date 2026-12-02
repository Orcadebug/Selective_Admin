#!/usr/bin/env python3
"""Small wrapper for running Codex CLI as an implementation worker."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", help="Task prompt for Codex CLI")
    parser.add_argument("--model", default="gpt-5.4-mini", help="Codex model selector")
    parser.add_argument("--sandbox", default="workspace-write")
    parser.add_argument("--output", default="", help="Optional file for Codex final message")
    args = parser.parse_args()

    cmd = [
        "codex",
        "exec",
        "--skip-git-repo-check",
        "-C",
        str(ROOT),
        "-m",
        args.model,
        "--sandbox",
        args.sandbox,
    ]
    if args.output:
        cmd.extend(["--output-last-message", args.output])
    cmd.append(args.prompt)
    raise SystemExit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
