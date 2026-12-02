#!/usr/bin/env python3
"""Run a GPU mission as a Kaggle kernel and capture logs/output locally.

This is a credit-conservative alternative to Colab for small/long experiments.
It packages the repository into a zip embedded in a Kaggle script, runs mission
commands on Kaggle with GPU enabled, and writes gpu/results/<mission>.md.

Credentials are read from normal Kaggle env vars or ~/.kaggle/kaggle.env.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDES = {'.git','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','.venv','codex_outputs','docs','paper','paper_ingredients','papers','assets','data','tmp'}
EXCLUDE_PREFIXES = [Path('gpu/results'), Path('gpu/missions/done'), Path('gpu/status')]
HASH_FILES = [
    ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'train_eval.py',
    ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'sparse_forward_benchmark.py',
    ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'predicted_route_benchmark.py',
    ROOT / 'experiments' / 'exp_007_sparse_kda_transformer' / 'teacher_distill.py',
    ROOT / 'experiments' / 'exp_008_fg2_sparse_bridge' / 'train_eval.py',
    ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'train_eval.py',
    ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'teacher_distill.py',
    ROOT / 'scripts' / 'run_gpu_mission_colab.py',
    ROOT / 'scripts' / 'run_gpu_mission_kaggle.py',
]


def load_kaggle_env() -> dict[str,str]:
    env = os.environ.copy()
    env['PATH'] = str(Path.home()/'.local/bin') + os.pathsep + env.get('PATH','')
    env_path = Path.home()/'.kaggle'/'kaggle.env'
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line=line.strip()
            if not line or line.startswith('#') or '=' not in line: continue
            k,v=line.split('=',1)
            env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


def run(cmd: list[str], *, cwd: Path = ROOT, env: dict[str,str] | None = None, timeout: float = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)


def latest_kernel_for_title(env: dict[str, str], title: str) -> str | None:
    res = run(['kaggle', 'kernels', 'list', '--mine', '--sort-by', 'dateRun', '--page-size', '50', '--format', 'json'], env=env, timeout=120)
    if res.returncode != 0:
        return None
    try:
        rows = json.loads(res.stdout)
    except json.JSONDecodeError:
        return None
    norm = title.casefold()
    for row in rows:
        row_title = str(row.get('title', '')).casefold()
        if row_title == norm:
            return str(row.get('ref') or row.get('id') or '') or None
    return None


def parse_commands(mission_text: str) -> list[str]:
    in_commands=False; commands=[]
    for line in mission_text.splitlines():
        if line.strip()=='## Commands': in_commands=True; continue
        if in_commands and line.startswith('## '): break
        if in_commands:
            m=re.match(r"\s*\d+\.\s+`(.+)`\s*$", line)
            if m: commands.append(m.group(1))
    if not commands: raise ValueError('No commands found in mission markdown')
    return commands


EXP009_PRIMARY_ASSETS = {
    Path('data/exp009_ruler_style/heldout_hard_4k.jsonl'),
    Path('docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json'),
}


def is_exp009_frozen_asset(rel: Path) -> bool:
    return (
        len(rel.parts) >= 2 and rel.parts[0] == 'data' and rel.parts[1] == 'exp009_ruler_style'
    ) or (
        len(rel.parts) >= 2 and rel.parts[0] == 'docs' and rel.parts[1] == 'paper_assets'
    )


def is_exp009_primary_asset(rel: Path) -> bool:
    return rel in EXP009_PRIMARY_ASSETS


def iter_files(root: Path, *, include_exp009_frozen_assets: bool = False, include_exp009_primary_assets: bool = False):
    for path in root.rglob('*'):
        rel=path.relative_to(root)
        if any(rel == pref or pref in rel.parents for pref in EXCLUDE_PREFIXES): continue
        if any(part in EXCLUDES for part in rel.parts):
            if not (
                (include_exp009_frozen_assets and is_exp009_frozen_asset(rel))
                or (include_exp009_primary_assets and is_exp009_primary_asset(rel))
            ):
                continue
        if path.is_file(): yield path, rel


def make_zip(path: Path, *, include_exp009_frozen_assets: bool = False, include_exp009_primary_assets: bool = False) -> None:
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for src, rel in iter_files(ROOT, include_exp009_frozen_assets=include_exp009_frozen_assets, include_exp009_primary_assets=include_exp009_primary_assets):
            z.write(src, rel.as_posix())


def make_kernel_script(zip_b64: str, commands: list[str]) -> str:
    return f'''from __future__ import annotations
import base64, os, zipfile, subprocess, sys, platform, time, threading
from pathlib import Path
ROOT=Path('/kaggle/working/research_worker')
ROOT.mkdir(parents=True, exist_ok=True)
zip_path=Path('/kaggle/working/research_worker_bundle.zip')
zip_path.write_bytes(base64.b64decode({zip_b64!r}))
with zipfile.ZipFile(zip_path, 'r') as z: z.extractall(ROOT)
(ROOT / 'gpu' / 'results').mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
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
commands={commands!r}
for idx, cmd in enumerate(commands, 1):
    print(f'\\n===== COMMAND {{idx}}: {{cmd}} =====', flush=True)
    proc=subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ, PYTHONUNBUFFERED='1'), bufsize=1)
    stop=False; out_parts=[]; err_parts=[]
    def pump(stream, sink, label):
        for line in iter(stream.readline, ''):
            sink.append(line); print(f'[{{label}}] ' + line, end='', flush=True)
        stream.close()
    out_thread=threading.Thread(target=pump, args=(proc.stdout,out_parts,'stdout'), daemon=True)
    err_thread=threading.Thread(target=pump, args=(proc.stderr,err_parts,'stderr'), daemon=True)
    out_thread.start(); err_thread.start()
    def heartbeat():
        while not stop and proc.poll() is None:
            print(f'[heartbeat] command {{idx}} still running...', flush=True); time.sleep(60)
    thread=threading.Thread(target=heartbeat, daemon=True); thread.start()
    proc.wait(); stop=True; out_thread.join(timeout=5); err_thread.join(timeout=5)
    out=''.join(out_parts); err=''.join(err_parts)
    print('----- stdout captured -----', flush=True); print(out or '', flush=True)
    print('----- stderr captured -----', flush=True); print(err or '', flush=True)
    print(f'----- returncode: {{proc.returncode}} -----', flush=True)
    if proc.returncode != 0: sys.exit(proc.returncode)
'''


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('mission')
    ap.add_argument('--slug', default=None, help='Kaggle kernel slug suffix; default mission id lowercased')
    ap.add_argument('--title', default=None)
    ap.add_argument('--accelerator', default='gpu')
    ap.add_argument('--timeout', type=int, default=5400)
    ap.add_argument('--poll-seconds', type=int, default=30)
    ap.add_argument('--setup-p100-torch', action='store_true', help='Prepend a Kaggle P100-compatible Torch install: torch==2.5.1 with cu121 extra index. Adds several minutes but enables CUDA tensor compute on current Kaggle P100 images.')
    ap.add_argument('--include-exp009-frozen-assets', action='store_true', help='Bundle all data/exp009_ruler_style and docs/paper_assets in addition to code. Larger than most missions need.')
    ap.add_argument('--include-exp009-primary-assets', action='store_true', help='Bundle only heldout_hard_4k.jsonl and its multi-query baseline report; keeps Kaggle kernel.py small for primary frozen missions.')
    args=ap.parse_args()

    mission_path=Path(args.mission)
    if not mission_path.exists(): mission_path=ROOT/'gpu'/'missions'/'pending'/f'{args.mission}.md'
    mission_path=mission_path.resolve(); run_id=mission_path.stem
    result_path=ROOT/'gpu'/'results'/f'{run_id}.md'; done_path=ROOT/'gpu'/'missions'/'done'/mission_path.name
    mission_text=mission_path.read_text(); commands=parse_commands(mission_text)
    if args.setup_p100_torch:
        setup_cmd = "python -m pip install --quiet --force-reinstall torch==2.5.1 --extra-index-url https://download.pytorch.org/whl/cu121"
        commands = [setup_cmd] + commands
    code_hashes={str(h.relative_to(ROOT)): hashlib.sha256(h.read_bytes()).hexdigest()[:16] for h in HASH_FILES if h.exists()}
    env=load_kaggle_env()
    if not (env.get('KAGGLE_USERNAME') and env.get('KAGGLE_API_TOKEN')):
        raise SystemExit('Missing KAGGLE_USERNAME/KAGGLE_API_TOKEN; add ~/.kaggle/kaggle.env or env vars')
    username=env['KAGGLE_USERNAME'].lower().replace('_','-')
    slug=(args.slug or run_id.lower().replace('_','-')).lower()
    slug=re.sub(r'[^a-z0-9-]+','-',slug).strip('-')[:45]
    kernel_id=f'{username}/{slug}'
    # Kaggle derives notebook slugs from titles. Keep default title equal to
    # slug so the requested id and actual URL slug match; otherwise private
    # kernels can become inaccessible via the CLI status/log commands.
    title=args.title or slug
    with tempfile.TemporaryDirectory() as td:
        td=Path(td); bundle=td/'repo.zip'; make_zip(bundle, include_exp009_frozen_assets=args.include_exp009_frozen_assets, include_exp009_primary_assets=args.include_exp009_primary_assets)
        script=td/'kernel.py'; script.write_text(make_kernel_script(base64.b64encode(bundle.read_bytes()).decode('ascii'), commands))
        meta={
            'id': kernel_id, 'title': title, 'code_file': 'kernel.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
            'enable_internet': True, 'machine_shape': '', 'dataset_sources': [],
            'competition_sources': [], 'kernel_sources': [], 'model_sources': []
        }
        (td/'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
        push=run(['kaggle','kernels','push','-p',str(td),'--accelerator',args.accelerator,'--timeout',str(args.timeout)], env=env, timeout=300)
        # Kaggle may canonicalize the slug from the title. Prefer the URL slug from push output,
        # then fall back to the newest owned kernel whose title matches the metadata title.
        actual_kernel_id = kernel_id
        m = re.search(r'https://www\.kaggle\.com/code/([^\s]+)', push.stdout + push.stderr)
        if m:
            actual_kernel_id = m.group(1).strip().rstrip('/')
        elif push.returncode != 0:
            listed = latest_kernel_for_title(env, title)
            if listed:
                actual_kernel_id = listed
        logs_text=''; status_text=''; final_status='unknown'
        start=time.time()
        while time.time()-start < args.timeout + 600:
            st=run(['kaggle','kernels','status',actual_kernel_id], env=env, timeout=120)
            status_text += f'\n--- status poll {datetime.now(timezone.utc).isoformat()} rc={st.returncode} ---\n{st.stdout}{st.stderr}'
            low=(st.stdout+st.stderr).lower()
            if any(x in low for x in ['complete','error','failed','cancelled']):
                final_status=low; break
            time.sleep(args.poll_seconds)
        logs=run(['kaggle','kernels','logs',actual_kernel_id], env=env, timeout=300)
        logs_text=logs.stdout+logs.stderr
    remote_failed = ('----- returncode: 0 -----' not in logs_text) or any(x in final_status for x in ['error','failed','cancelled'])
    status='pass' if push.returncode==0 and not remote_failed else 'fail'
    result_path.write_text(
        f'# GPU Mission {run_id} Result\n\nStatus: {status}\nRunner: Kaggle kernels\nKernel: {kernel_id}\nTimestamp UTC: {datetime.now(timezone.utc).isoformat()}\n\n'
        f'Actual Kernel: {actual_kernel_id}\n\n## Mission\n\n{mission_text}\n\n## Local code snapshot\n\n```json\n{json.dumps(code_hashes, indent=2, sort_keys=True)}\n```\n\n'
        f'## Kaggle push stdout\n\n```text\n{push.stdout}\n```\n\n## Kaggle push stderr\n\n```text\n{push.stderr}\n```\n\n'
        f'## Kaggle status\n\n```text\n{status_text}\n```\n\n## Kaggle logs\n\n```text\n{logs_text}\n```\n\n## Return codes\n\n- push: {push.returncode}\n- logs: captured\n'
    )
    if mission_path.exists():
        done_path.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(mission_path), str(done_path))
    print(result_path)
    raise SystemExit(0 if status=='pass' else 1)

if __name__ == '__main__': main()
