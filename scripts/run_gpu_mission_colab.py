#!/usr/bin/env python3
"""Run a pending GPU mission directly through Colab CLI.

This bypasses VS Code/computer-use: it packages the local repo, uploads it to an
active Colab session, extracts it to `/content/research_worker`, runs the mission
commands there, and writes a local result markdown file.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "colab_cli_wrapper.py"
# Override this when the Colab CLI is installed in a dedicated environment.
COLAB_TOOL_PYTHON = Path(os.environ.get("COLAB_TOOL_PYTHON", "python3"))
REMOTE_ROOT = "/content/research_worker"

EXCLUDES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "codex_outputs",
}


def run(cmd: list[str], *, input_text: str | None = None, timeout: float = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=ROOT,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def parse_commands(mission_text: str) -> list[str]:
    in_commands = False
    commands: list[str] = []
    for line in mission_text.splitlines():
        if line.strip() == "## Commands":
            in_commands = True
            continue
        if in_commands and line.startswith("## "):
            break
        if in_commands:
            match = re.match(r"\s*\d+\.\s+`(.+)`\s*$", line)
            if match:
                commands.append(match.group(1))
    if not commands:
        raise ValueError("No commands found in mission markdown")
    return commands


def make_bundle(path: Path) -> None:
    def include(tar: tarfile.TarFile, src: Path, arc: Path) -> None:
        if src.name in EXCLUDES:
            return
        if src.is_dir():
            for child in src.iterdir():
                include(tar, child, arc / child.name)
        else:
            tar.add(src, arcname=str(arc))

    with tarfile.open(path, "w:gz") as tar:
        include(tar, ROOT, Path("."))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mission", help="Mission id or path, e.g. EXP-000-run-002")
    parser.add_argument("--session", default="research_worker")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    mission_path = Path(args.mission)
    if not mission_path.exists():
        mission_path = ROOT / "gpu" / "missions" / "pending" / f"{args.mission}.md"
    mission_path = mission_path.resolve()
    run_id = mission_path.stem
    result_path = ROOT / "gpu" / "results" / f"{run_id}.md"
    done_path = ROOT / "gpu" / "missions" / "done" / mission_path.name

    mission_text = mission_path.read_text()
    commands = parse_commands(mission_text)
    hash_files = [
        ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'train_eval.py',
        ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'sparse_forward_benchmark.py',
        ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'predicted_route_benchmark.py',
        ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'teacher_distill.py',
        ROOT / 'experiments' / 'exp_008_fg2_sparse_bridge' / 'train_eval.py',
        ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'train_eval.py',
        ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'teacher_distill.py',
        ROOT / 'scripts' / 'run_gpu_mission_colab.py',
    ]
    code_hashes = {}
    for hf in hash_files:
        if hf.exists():
            code_hashes[str(hf.relative_to(ROOT))] = hashlib.sha256(hf.read_bytes()).hexdigest()[:16]

    status_path = ROOT / "gpu" / "status" / "gpu_worker_status.md"
    status_path.write_text(
        f"# GPU Worker Status\n\nState: running_colab_cli\nCurrent mission: {run_id}\nLast result: pending\n"
    )

    with tempfile.TemporaryDirectory() as td:
        bundle = Path(td) / "research_worker_bundle.tar.gz"
        make_bundle(bundle)
        upload = run([
            "colab", "upload", "-s", args.session, str(bundle), "/content/research_worker_bundle.tar.gz"
        ], timeout=args.timeout)

        remote_code = f'''
import os, tarfile, subprocess, sys, json, platform, time, threading
os.makedirs({REMOTE_ROOT!r}, exist_ok=True)
with tarfile.open('/content/research_worker_bundle.tar.gz', 'r:gz') as tar:
    tar.extractall({REMOTE_ROOT!r})
os.chdir({REMOTE_ROOT!r})
print('REMOTE_CWD=' + os.getcwd(), flush=True)
print('PYTHON=' + platform.python_version(), flush=True)
try:
    import torch
    print('TORCH=' + getattr(torch, '__version__', 'unknown'), flush=True)
    print('CUDA_AVAILABLE=' + str(torch.cuda.is_available()), flush=True)
    print('CUDA_VERSION=' + str(getattr(torch.version, 'cuda', None)), flush=True)
    print('GPU=' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'), flush=True)
except Exception as e:
    print('TORCH_INFO_ERROR=' + repr(e), flush=True)
commands = {commands!r}
for idx, cmd in enumerate(commands, 1):
    print(f'\\n===== COMMAND {{idx}}: {{cmd}} =====', flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(os.environ, PYTHONUNBUFFERED='1'),
        bufsize=1,
    )
    stop = False
    out_parts = []
    err_parts = []
    def pump(stream, sink, label):
        for line in iter(stream.readline, ''):
            sink.append(line)
            print(f'[{{label}}] ' + line, end='', flush=True)
        stream.close()
    out_thread = threading.Thread(target=pump, args=(proc.stdout, out_parts, 'stdout'), daemon=True)
    err_thread = threading.Thread(target=pump, args=(proc.stderr, err_parts, 'stderr'), daemon=True)
    out_thread.start(); err_thread.start()
    def heartbeat():
        while not stop and proc.poll() is None:
            print(f'[heartbeat] command {{idx}} still running...', flush=True)
            time.sleep(60)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    proc.wait()
    stop = True
    out_thread.join(timeout=5); err_thread.join(timeout=5)
    out = ''.join(out_parts); err = ''.join(err_parts)
    print('----- stdout captured -----', flush=True)
    print(out or '', flush=True)
    print('----- stderr captured -----', flush=True)
    print(err or '', flush=True)
    print(f'----- returncode: {{proc.returncode}} -----', flush=True)
    if proc.returncode != 0:
        sys.exit(proc.returncode)
'''
        remote_script = Path(td) / "remote_mission.py"
        remote_script.write_text(remote_code)
        execute = run([
            str(COLAB_TOOL_PYTHON), str(WRAPPER), "exec", "-s", args.session, "-f", str(remote_script), "--timeout", str(args.timeout)
        ], timeout=args.timeout + 30)

    remote_command_failed = "----- returncode: 0 -----" not in execute.stdout or "----- returncode: 1 -----" in execute.stdout or "----- returncode: 2 -----" in execute.stdout
    status = "pass" if upload.returncode == 0 and execute.returncode == 0 and not remote_command_failed else "fail"
    result_path.write_text(
        f"# GPU Mission {run_id} Result\n\n"
        f"Status: {status}\n"
        f"Runner: Colab CLI direct\n"
        f"Session: {args.session}\n"
        f"Timestamp UTC: {datetime.now(timezone.utc).isoformat()}\n\n"
        f"## Mission\n\n{mission_text}\n\n"
        f"## Local code snapshot\n\n```json\n{json.dumps(code_hashes, indent=2, sort_keys=True)}\n```\n\n"
        f"## Upload stdout\n\n```text\n{upload.stdout}\n```\n\n"
        f"## Upload stderr\n\n```text\n{upload.stderr}\n```\n\n"
        f"## Execution stdout\n\n```text\n{execute.stdout}\n```\n\n"
        f"## Execution stderr\n\n```text\n{execute.stderr}\n```\n\n"
        f"## Return codes\n\n- upload: {upload.returncode}\n- execute: {execute.returncode}\n"
    )

    status_path.write_text(
        f"# GPU Worker Status\n\nState: waiting\nCurrent mission: none\nLast result: gpu/results/{run_id}.md\n"
    )
    if mission_path.exists():
        done_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(mission_path), str(done_path))
    print(result_path)
    raise SystemExit(0 if status == "pass" else 1)


if __name__ == "__main__":
    main()
