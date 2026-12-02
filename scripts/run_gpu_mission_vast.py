#!/usr/bin/env python3
"""Run a GPU mission on a Vast.ai instance and capture logs/output locally.

Credit-conservative cloud-GPU alternative to Colab/Kaggle. Picks the cheapest
qualifying offer by default, provisions a PyTorch+CUDA container, uploads the
repo bundle, runs the mission commands, fetches logs, writes
gpu/results/<mission>.md, and always destroys the instance unless --keep.

Requires the vastai CLI (pip install vastai) authenticated via
`vastai set api-key`, and an SSH key pair registered via `vastai create
ssh-key` whose private half defaults to ~/.ssh/vast_research_exp.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import shlex
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAST_BIN = os.environ.get('VASTAI_BIN', shutil.which('vastai') or 'vastai')


def _load_kaggle_runner():
    spec = importlib.util.spec_from_file_location(
        'run_gpu_mission_kaggle', ROOT / 'scripts' / 'run_gpu_mission_kaggle.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KRUN = _load_kaggle_runner()
parse_commands = KRUN.parse_commands
make_zip = KRUN.make_zip
HASH_FILES = KRUN.HASH_FILES

DEFAULT_IMAGE = 'pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime'
DONE_MARKER = 'MISSION_DONE rc='


def run(cmd: list[str], *, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)


def vast(*args: str, timeout: float = 600, raw: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = [VAST_BIN]
    if raw:
        cmd.append('--raw')
    cmd += list(args)
    return run(cmd, timeout=timeout)


def build_offer_query(*, min_gpu_ram: int, disk_gb: int, max_dph: float, min_dlperf: float) -> str:
    """Cheapest-first offer query: smallest VRAM/disk/uptime floor that fits a mission."""
    return (f'rentable=true num_gpus=1 verified=true '
            f'gpu_ram>={min_gpu_ram} disk_space>={max(disk_gb + 5, 25)} '
            f'dph_total<={max_dph} dlperf>={min_dlperf} compute_cap<=890 '
            f'inet_down>=50 reliability2>=0.98 order=dph_total')


def _driver_ok(driver: str | None, floor: float = 550.0) -> bool:
    try:
        return float(str(driver).split('.')[0]) >= floor
    except (TypeError, ValueError):
        return False


def pick_offer(query: str) -> dict:
    res = vast('search', 'offers', query, raw=True)
    if res.returncode != 0:
        raise RuntimeError(f'Offer search failed: {res.stdout}\n{res.stderr}')
    offers = json.loads(res.stdout)
    # cu124 wheels need driver r550+; filter client-side (not a search field).
    offers = [o for o in offers if _driver_ok(o.get('driver_version'))]
    if not offers:
        raise RuntimeError(f'No offers matched query: {query}')
    return offers[0]


def _search_all(query: str) -> list[dict]:
    res = vast('search', 'offers', query, raw=True)
    if res.returncode != 0:
        return []
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return []


def parse_payload(text: str) -> dict | None:
    """Parse a dict payload from CLI output; vastai mixes JSON and Python repr."""
    import ast
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    candidate = m.group(0)
    for loader in (json.loads, ast.literal_eval):
        try:
            payload = loader(candidate)
            if isinstance(payload, dict):
                return payload
        except Exception:  # noqa: BLE001
            continue
    return None


def create_instance(offer_id: int, image: str, disk_gb: int, label: str, pubkey: str | None = None) -> int:
    cmd = ['create', 'instance', str(offer_id),
           '--image', image, '--disk', str(disk_gb),
           '--ssh', '--direct', '--label', label]
    if pubkey:
        # Deterministic key injection + permission repair. vast's container
        # init can write /root/.ssh/authorized_keys with modes sshd
        # StrictModes refuses ("bad ownership or modes"); run a short root
        # fixer loop so the repair lands after init finishes. sshd re-reads
        # authorized_keys on every connection attempt.
        key = shlex.quote(pubkey)
        onstart = (
            'mkdir -p /root/.ssh; '
            f'grep -qxF {key} /root/.ssh/authorized_keys 2>/dev/null || echo {key} >> /root/.ssh/authorized_keys; '
            'nohup bash -c \'for i in $(seq 1 90); do '
            'chmod 700 /root /root/.ssh 2>/dev/null; '
            'chmod 600 /root/.ssh/authorized_keys 2>/dev/null; '
            'chown root:root /root/.ssh/authorized_keys 2>/dev/null; '
            'sleep 5; done\' >/dev/null 2>&1 &'
        )
        cmd += ['--onstart-cmd', onstart]
    res = vast(*cmd)
    payload = parse_payload(res.stdout) or {}
    contract = payload.get('new_contract') or payload.get('new_contract_id')
    if contract is None:
        m = re.search(r"new_contract\D{0,4}(\d+)", res.stdout + res.stderr)
        contract = m.group(1) if m else None
    if not contract:
        raise RuntimeError(f'Instance creation failed (no new_contract): {res.stdout!r}\n{res.stderr!r}')
    return int(contract)


BAD_STATES = {'exited', 'unknown', 'offline'}


def poll_instance(instance_id: int) -> dict:
    res = vast('show', 'instance', str(instance_id), raw=True)
    if res.returncode != 0:
        raise RuntimeError(f'show instance failed: {(res.stderr or res.stdout)[:300]}')
    return json.loads(res.stdout)


def instance_state(info: dict) -> str:
    return info.get('cur_status') or info.get('actual_status') or 'unknown'


def wait_running(instance_id: int, boot_timeout: float, poll_seconds: float, boot_log: list[str]) -> dict:
    start = time.time()
    bad_streak = 0
    while time.time() - start < boot_timeout:
        info = poll_instance(instance_id)
        state = instance_state(info)
        msg = f'[boot poll {int(time.time() - start)}s] state={state}'
        boot_log.append(msg)
        print(msg, flush=True)
        if state == 'running':
            return info
        # Fresh instances can transiently report unknown/created before the
        # first heartbeat; only fail after repeated bad polls.
        bad_streak = bad_streak + 1 if state in BAD_STATES else 0
        if bad_streak >= 3:
            raise RuntimeError(f'Instance stuck in unrecoverable state {state!r} x{bad_streak}; retry with another offer')
        time.sleep(poll_seconds)
    raise RuntimeError(f'Timed out waiting for instance {instance_id} to run after {boot_timeout}s')


def instance_ssh_target(instance_id: int) -> tuple[str, int]:
    try:
        info = poll_instance(instance_id)
        host, port = info.get('ssh_host'), info.get('ssh_port')
        if host and port:
            return str(host), int(port)
    except Exception:  # noqa: BLE001
        pass
    res = vast('ssh-url', str(instance_id), raw=True)
    text = res.stdout.strip()
    url = text
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            url = payload.get('ssh_url') or next(iter(payload.values()))
    except json.JSONDecodeError:
        pass
    m = re.search(r'ssh://root@([^/:]+):(\d+)', str(url))
    if not m:
        raise RuntimeError(f'Could not parse ssh target from: {str(text)[:300]}')
    return m.group(1), int(m.group(2))


def ssh_cmd(host: str, port: int, key_path: Path, remote: str, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    cmd = ['ssh', '-i', str(key_path), '-p', str(port),
           '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
           '-o', 'ConnectTimeout=20', '-o', 'LogLevel=ERROR',
           f'root@{host}', remote]
    return run(cmd, timeout=timeout)

REMOTE_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Extract the bundled repo, run mission commands, emit MISSION_DONE marker."""
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

MISSION_DIR = Path('/workspace/mission')
WORKER = Path('/workspace/research_worker')
DONE_MARKER = 'MISSION_DONE rc='


def main() -> None:
    # Official conda-based images ship python3 only; repo scripts call `python`.
    py3 = shutil.which('python3') or sys.executable
    pydir = os.path.dirname(py3)
    try:
        if not os.path.exists(os.path.join(pydir, 'python')):
            os.symlink(py3, os.path.join(pydir, 'python'))
    except OSError:
        pass
    commands = json.loads(Path(sys.argv[1]).read_text())
    WORKER.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(MISSION_DIR / 'bundle.zip') as z:
        z.extractall(WORKER)
    print('REMOTE_CWD=' + str(WORKER), flush=True)
    print('PYTHON=' + platform.python_version(), flush=True)
    try:
        import torch
        print('TORCH=' + getattr(torch, '__version__', 'unknown'), flush=True)
        print('CUDA_AVAILABLE=' + str(torch.cuda.is_available()), flush=True)
        print('CUDA_VERSION=' + str(getattr(torch.version, 'cuda', None)), flush=True)
        print('GPU=' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'), flush=True)
    except Exception as exc:  # noqa: BLE001
        print('TORCH_INFO_ERROR=' + repr(exc), flush=True)
    os_env = {'PYTHONUNBUFFERED': '1', 'PATH': pydir + ':/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin'}
    final_rc = 0
    for idx, cmd in enumerate(commands, 1):
        print(f'\n===== COMMAND {idx}: {cmd} =====', flush=True)
        proc = subprocess.Popen(cmd, shell=True, cwd=str(WORKER), text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=os_env, bufsize=1)
        stop = False

        def pump(stream, label):
            for line in iter(stream.readline, ''):
                print(f'[{label}] ' + line, end='', flush=True)
            stream.close()

        threads = [threading.Thread(target=pump, args=(proc.stdout, 'stdout'), daemon=True),
                   threading.Thread(target=pump, args=(proc.stderr, 'stderr'), daemon=True)]
        for t in threads:
            t.start()

        def heartbeat():
            while not stop and proc.poll() is None:
                print(f'[heartbeat] command {idx} still running...', flush=True)
                time.sleep(60)

        threading.Thread(target=heartbeat, daemon=True).start()
        proc.wait()
        stop = True
        for t in threads:
            t.join(timeout=5)
        print(f'----- returncode: {proc.returncode} -----', flush=True)
        if proc.returncode != 0:
            final_rc = proc.returncode
            break

    artifacts = MISSION_DIR / 'artifacts'
    worker_results = WORKER / 'gpu' / 'results'
    if worker_results.exists():
        try:
            shutil.copytree(worker_results, artifacts / 'gpu_results', dirs_exist_ok=True)
            print('ARTIFACTS_COLLECTED=' + str(worker_results), flush=True)
        except Exception as exc:  # noqa: BLE001
            print('ARTIFACTS_ERROR=' + repr(exc), flush=True)
    (MISSION_DIR / 'done_rc.txt').write_text(str(final_rc))
    print(DONE_MARKER + str(final_rc), flush=True)


if __name__ == '__main__':
    main()
'''


def scp_to(host: str, port: int, key_path: Path, local_paths: list[Path], remote_dir: str, timeout: float = 1800) -> subprocess.CompletedProcess[str]:
    cmd = ['scp', '-i', str(key_path), '-P', str(port),
           '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
           '-o', 'ConnectTimeout=20', '-o', 'LogLevel=ERROR',
           *[str(lp) for lp in local_paths], f'root@{host}:{remote_dir}/']
    return run(cmd, timeout=timeout)


def scp_from(host: str, port: int, key_path: Path, remote_path: str, local_dir: Path, timeout: float = 1800) -> subprocess.CompletedProcess[str]:
    cmd = ['scp', '-r', '-i', str(key_path), '-P', str(port),
           '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
           '-o', 'ConnectTimeout=20', '-o', 'LogLevel=ERROR',
           f'root@{host}:{remote_path}', str(local_dir)]
    return run(cmd, timeout=timeout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('mission')
    ap.add_argument('--slug', default=None, help='Instance label suffix; default mission id lowercased')
    ap.add_argument('--timeout', type=int, default=7200, help='Max seconds for the remote mission run')
    ap.add_argument('--boot-timeout', type=int, default=1500, help='Max seconds to wait for provisioning/image pull')
    ap.add_argument('--poll-seconds', type=int, default=30)
    ap.add_argument('--image', default=DEFAULT_IMAGE)
    ap.add_argument('--disk', type=int, default=20, help='Instance disk GB (storage billed while created)')
    ap.add_argument('--offer-id', type=int, default=None, help='Use this offer instead of auto-picking the cheapest')
    ap.add_argument('--max-dph', type=float, default=0.15, help='Auto-pick cap: $/hr total')
    ap.add_argument('--min-dlperf', type=float, default=10.0, help='Auto-pick floor: DLPerf throughput proxy')
    ap.add_argument('--min-gpu-ram', type=int, default=12, help='Auto-pick floor: VRAM GB')
    ap.add_argument('--ssh-key', default=str(Path.home() / '.ssh' / 'vast_research_exp'))
    ap.add_argument('--include-exp009-frozen-assets', action='store_true',
                    help='Bundle all data/exp009_ruler_style and docs/paper_assets in addition to code.')
    ap.add_argument('--include-exp009-primary-assets', action='store_true',
                    help='Bundle only heldout_hard_4k.jsonl and its multi-query baseline report.')
    ap.add_argument('--exclude-machines', default=os.environ.get('VAST_EXCLUDE_MACHINES', ''),
                    help='Comma-separated machine_ids to skip when auto-picking (flaky hosts)')
    ap.add_argument('--keep', action='store_true', help='Do not destroy the instance when done (bills continue!)')
    args = ap.parse_args()

    mission_path = Path(args.mission)
    if not mission_path.exists():
        mission_path = ROOT / 'gpu' / 'missions' / 'pending' / f'{args.mission}.md'
    mission_path = mission_path.resolve()
    run_id = mission_path.stem
    result_path = ROOT / 'gpu' / 'results' / f'{run_id}.md'
    done_path = ROOT / 'gpu' / 'missions' / 'done' / mission_path.name
    mission_text = mission_path.read_text()
    commands = parse_commands(mission_text)
    label = (args.slug or run_id.lower().replace('_', '-')).lower()[:60]

    key_path = Path(args.ssh_key).expanduser()
    if not key_path.exists():
        raise SystemExit(f'SSH private key not found: {key_path}; register its public half via vastai create ssh-key')

    if args.offer_id:
        offer_desc = {'id': args.offer_id}
    else:
        query = build_offer_query(min_gpu_ram=args.min_gpu_ram, disk_gb=args.disk,
                                  max_dph=args.max_dph, min_dlperf=args.min_dlperf)
        exclude = {m.strip() for m in args.exclude_machines.split(',') if m.strip()}
        offer = pick_offer(query)
        tries = 0
        while str(offer.get('machine_id')) in exclude and tries < 10:
            rest = [o for o in _search_all(query) if str(o.get('machine_id')) not in exclude]
            if not rest:
                break
            offer = rest[0]
            tries += 1
        args.offer_id = int(offer['id'])
        offer_desc = {
            'id': offer['id'], 'gpu_name': offer.get('gpu_name'), 'gpu_ram_MB': offer.get('gpu_ram'),
            'dph_total': round(float(offer.get('dph_total', 0)), 4), 'machine_id': offer.get('machine_id'),
            'geolocation': offer.get('geolocation'), 'driver_version': offer.get('driver_version'),
            'reliability2': offer.get('reliability2'), 'query': query,
        }
        worst_hrs = (args.timeout + args.boot_timeout) / 3600
        est = float(offer.get('dph_total', 0)) * worst_hrs
        print(f"Selected offer {args.offer_id}: {offer.get('gpu_name')} "
              f"{offer.get('gpu_ram', 0)/1024:.0f}GB @ ${float(offer.get('dph_total', 0)):.4f}/hr "
              f"(worst-case ~${est:.2f})")

    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    code_hashes = {str(h.relative_to(ROOT)): hashlib.sha256(h.read_bytes()).hexdigest()[:16]
                   for h in HASH_FILES if h.exists()}
    instance_id = None
    boot_log: list[str] = []
    fallback_log: list[str] = []
    log_text = ''
    artifacts_note = ''
    final_rc = None
    error_note = ''
    dph = float((offer_desc or {}).get('dph_total') or 0)

    try:
        pubkey_file = key_path.with_suffix('.pub')
        pubkey = pubkey_file.read_text().strip() if pubkey_file.exists() else None
        instance_id = create_instance(args.offer_id, args.image, args.disk, label, pubkey=pubkey)
        boot_log.append(f'created instance {instance_id} with pubkey injection={bool(pubkey)}')
        print(f'Created instance {instance_id}', flush=True)

        if pubkey:
            att = vast('attach', 'ssh', str(instance_id), pubkey)
            print(f'attach ssh rc={att.returncode}', flush=True)

        wait_running(instance_id, args.boot_timeout, args.poll_seconds, boot_log)
        host, port = instance_ssh_target(instance_id)
        print(f'SSH target {host}:{port}', flush=True)

        ssh_up = False
        for _ in range(30):
            probe = ssh_cmd(host, port, key_path, 'echo SSH_UP', timeout=60)
            if 'SSH_UP' in probe.stdout:
                ssh_up = True
                break
            time.sleep(args.poll_seconds)
        if not ssh_up:
            raise RuntimeError('SSH did not come up inside the instance')

        with tempfile.TemporaryDirectory() as td_name:
            td = Path(td_name)
            bundle = td / 'bundle.zip'
            make_zip(bundle,
                     include_exp009_frozen_assets=args.include_exp009_frozen_assets,
                     include_exp009_primary_assets=args.include_exp009_primary_assets)
            print(f'bundle size: {bundle.stat().st_size/1e6:.1f} MB', flush=True)
            (td / 'remote_run.py').write_text(REMOTE_RUNNER_SRC)
            (td / 'commands.json').write_text(json.dumps(commands))
            mk = ssh_cmd(host, port, key_path, 'mkdir -p /workspace/mission/artifacts', timeout=60)
            if mk.returncode != 0:
                raise RuntimeError(f'remote mkdir failed: {mk.stderr[:200]}')
            up = scp_to(host, port, key_path, [td / 'bundle.zip', td / 'remote_run.py', td / 'commands.json'],
                        '/workspace/mission')
            if up.returncode != 0:
                raise RuntimeError(f'Upload failed: {up.stderr[:300]}')
            print('upload done', flush=True)

        launch = ssh_cmd(host, port, key_path,
                         'cd /workspace/mission && rm -f nohup.out done_rc.txt && '
                         '(nohup python3 remote_run.py commands.json >> nohup.out 2>&1 &) && '
                         'sleep 3 && test -s nohup.out && echo LAUNCHED || echo LAUNCH_FAILED',
                         timeout=120)
        print(f'launch probe: {(launch.stdout or "").strip()[-60:]!r}', flush=True)
        if 'LAUNCHED' not in launch.stdout:
            raise RuntimeError(f'Remote launch failed: {launch.stdout}\n{launch.stderr}')
        print('Mission launched remotely; polling log...', flush=True)

        run_start = time.time()
        ssh_failures = 0
        while time.time() - run_start < args.timeout:
            time.sleep(args.poll_seconds)
            try:
                tail = ssh_cmd(host, port, key_path,
                               'tail -c 6000 /workspace/mission/nohup.out 2>/dev/null; echo; cat /workspace/mission/done_rc.txt 2>/dev/null',
                               timeout=90)
                ssh_failures = 0
            except (subprocess.TimeoutExpired, RuntimeError):
                ssh_failures += 1
                if ssh_failures >= 5:
                    raise RuntimeError('ssh polling failed 5x consecutively (gateway unreachable)')
                print(f'  [poll] ssh transient failure x{ssh_failures}, retrying', flush=True)
                continue
            chunk = tail.stdout or ''
            if chunk.strip():
                fallback_log.append(chunk)
                last_line = chunk.strip().splitlines()[-1]
                print(f'  [poll {int(time.time()-run_start)}s] {last_line[:160]}', flush=True)
            else:
                print(f'  [poll {int(time.time()-run_start)}s] (no output yet)', flush=True)
            m = re.search(r'MISSION_DONE rc=(-?\d+)', chunk)
            if m:
                final_rc = int(m.group(1))
                break
            if re.fullmatch(r'-?\d+', chunk.strip().splitlines()[-1].strip() if chunk.strip() else '') \
                    and 'MISSION_DONE' not in chunk:
                # done_rc.txt written but marker line lost in tail window; refetch bigger tail
                big = ssh_cmd(host, port, key_path, 'tail -c 200000 /workspace/mission/nohup.out', timeout=120)
                m = re.search(r'MISSION_DONE rc=(-?\d+)', big.stdout or '')
                fallback_log.append(big.stdout or '')
                if m:
                    final_rc = int(m.group(1))
                    break

        if final_rc is None:
            error_note = f'Timed out after {args.timeout}s waiting for MISSION_DONE'
            print(error_note)
            final_rc = -1

        fetch_dir = tempfile.mkdtemp(prefix=f'{run_id}_fetch_')
        fetch = scp_from(host, port, key_path, '/workspace/mission/*', Path(fetch_dir))
        if fetch.returncode == 0:
            nout = Path(fetch_dir) / 'nohup.out'
            if nout.exists():
                log_text = nout.read_text(errors='replace')
            art_src = Path(fetch_dir) / 'artifacts'
            if art_src.exists() and any(art_src.iterdir()):
                art_dst = ROOT / 'gpu' / 'results' / f'{run_id}_artifacts'
                if art_dst.exists():
                    shutil.rmtree(art_dst)
                shutil.copytree(art_src, art_dst)
                artifacts_note = str(art_dst.relative_to(ROOT))
        else:
            error_note = (error_note + ' | ' if error_note else '') + f'log fetch failed: {(fetch.stderr or fetch.stdout)[:200]}'

        status = 'pass' if final_rc == 0 else 'fail'
    except Exception as exc:  # noqa: BLE001
        status = 'fail'
        error_note = (error_note + ' | ' if error_note else '') + f'{type(exc).__name__}: {exc}'
        print('ERROR:', error_note)
    finally:
        elapsed_hrs = (time.time() - t0) / 3600
        cost_note = f'~${dph * elapsed_hrs:.4f}' if dph else 'n/a'
        if instance_id is not None and not args.keep:
            kill = vast('destroy', 'instance', str(instance_id), '-y')
            print(f'Destroyed instance {instance_id} (rc={kill.returncode}); uptime {elapsed_hrs:.2f}h, est. cost {cost_note}')
        elif instance_id is not None:
            print(f'KEPT instance {instance_id} running - remember to destroy it manually!')

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        f'# GPU Mission {run_id} Result\n\nStatus: {status}\nRunner: Vast.ai\n'
        f'Instance: {instance_id}\nOffer: {json.dumps(offer_desc, sort_keys=True)}\n'
        f'Timestamp UTC: {started_utc}\nImage: {args.image}\n\n'
        f'## Mission\n\n{mission_text}\n\n'
        f'## Local code snapshot\n\n```json\n{json.dumps(code_hashes, indent=2, sort_keys=True)}\n```\n\n'
        f'## Provisioning log\n\n```text\n{chr(10).join(boot_log) or "(none)"}\n```\n\n'
        f'## Remote log\n\n```text\n{log_text or (chr(10).join(fallback_log) or "(none)")}\n```\n\n'
        f'## Return codes\n\n- remote mission: {final_rc}\n- artifacts: {artifacts_note or "none"}\n'
        f'- uptime hours: {elapsed_hrs:.3f}\n- estimated GPU cost: {cost_note}\n'
        + (f'- errors: {error_note}\n' if error_note else '')
    )
    if status == 'pass' and mission_path.exists():
        done_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(mission_path), str(done_path))
    print(result_path)
    raise SystemExit(0 if status == 'pass' else 1)


if __name__ == '__main__':
    main()
