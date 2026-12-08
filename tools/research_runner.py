"""Run a reviewed TRAIN pilot on the existing RTX 4060 and collect its evidence.

The local supervisor owns scientific decisions; this program only stages the exact
local cache/source snapshot, runs once remotely, and retrieves artifacts.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
HOST = "root@90.84.236.149"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", "10533", HOST]
BASE = "/dev/shm/rcr-cooperative"
PYTHON = "/workspace/runs/rcr-v12-rtx4060-20261205/.venv/bin/python"

WORKER = r'''
import fcntl, json, os, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone
folder = Path(sys.argv[1])
def stamp(): return datetime.now(timezone.utc).isoformat()
def save(value):
    p = folder/'remote-receipt.tmp'
    p.write_text(json.dumps(value))
    p.replace(folder/'remote-receipt.json')
with (folder/'remote.lock').open('a') as lock:
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: sys.exit(0)
    if (folder/'remote-receipt.json').exists(): sys.exit(0)
    state = dict(pid=os.getpid(), started_at=stamp())
    save(state)
    env = json.loads((folder/'remote-env.json').read_text())
    with (folder/'remote.log').open('a') as log:
        code = subprocess.call([sys.executable, '-u', str(folder/'pilot.py')],
            cwd=env['RCR_REPO_ROOT'], env={**os.environ, **env},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    save(dict(state, exit_code=code, finished_at=stamp()))
'''


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def remote(command, *, input=None):
    """Retry transport reads only; never retry job execution blindly."""
    result = subprocess.run(SSH + [command], input=input, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1500:])
    return result.stdout


def archive(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=1) as tar:
        for name, path in files.items():
            tar.add(path, arcname=name, recursive=False)
    return buffer.getvalue()


def preregister(folder):
    """Commit only the reviewed protocol and source, preserving other work."""
    paths = [str((folder / name).relative_to(ROOT)) for name in ("protocol.md", "pilot.py")]
    subprocess.run(["git", "add", "-f", "--", *paths], cwd=ROOT, check=True, capture_output=True)
    changed = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=ROOT)
    if changed.returncode not in (0, 1):
        raise RuntimeError("Could not verify preregistration index")
    if changed.returncode:
        subprocess.run(["git", "commit", "--only", "-m", f"research(protocol): {folder.name}", "--", *paths],
                       cwd=ROOT, check=True, capture_output=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def stage_train_inputs():
    """Prepare compatible TRAIN cohorts without launching a scientific job."""
    campaign = ROOT / "runs/rcr-sigir-20261208"
    caches = {
        f"{kind}/train-{seed}.pt": campaign / kind / f"train-{seed}.pt"
        for kind in ("person-slim", "packs-unified") for seed in (0, 21)
    }
    for seed in (0, 21):
        for kind, name in (("packs-unified", f"trainpg3-{seed}.pt"),
                           ("trainfull", f"train-pg3-{seed}.pt")):
            caches[f"{kind}/{name}"] = campaign / kind / name
        caches[f"a4/a4-{seed}.pt"] = campaign / "e014" / f"a4-{seed}.pt"
    caches["train-verified.json"] = ROOT / "runs/rcr-context-binding-20261207/train-verified.json"
    fingerprints = {name: digest(path) for name, path in caches.items()}
    key = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    cache_dir = f"{BASE}/caches/{key}"
    remote(f"mkdir -p {shlex.quote(cache_dir)}")
    existing = remote(f"test -f {cache_dir}/verified.json && cat {cache_dir}/verified.json || true")
    if not existing:
        remote(f"tar -xzf - -C {cache_dir}", input=archive(caches))
    elif json.loads(existing) != fingerprints:
        raise ValueError("Remote cache fingerprints differ")
    check = (
        "import hashlib,json; from pathlib import Path; "
        f"root=Path({cache_dir!r}); expected={fingerprints!r}; "
        "actual={n:hashlib.file_digest((root/n).open('rb'),'sha256').hexdigest() for n in expected}; "
        "assert actual==expected; (root/'verified.json').write_text(json.dumps(actual))"
    )
    remote(f"{PYTHON} -c {shlex.quote(check)}")
    return cache_dir, fingerprints


def run(folder):
    if os.environ.get("RCR_PILOT_SPLIT", "TRAIN") != "TRAIN":
        raise ValueError("This runner only supports TRAIN")
    folder = folder.resolve()
    if not folder.is_relative_to(ROOT / "runs"):
        raise ValueError("Pilot must be in the repository runs directory")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", folder.name):
        raise ValueError("Pilot directory name must be a safe identifier")
    protocol_commit = preregister(folder)
    remote_dir = f"{BASE}/pilots/{folder.name}"
    remote(f"mkdir -p {shlex.quote(remote_dir)}")
    cache_dir, fingerprints = stage_train_inputs()
    files = {"pilot.py": folder / "pilot.py", "protocol.md": folder / "protocol.md"}
    for base in (ROOT / "src", ROOT / "scripts/experiments"):
        for path in base.rglob("*.py"):
            if not path.name.startswith("._"):
                files[f"runtime/{path.relative_to(ROOT)}"] = path
    source = {name: digest(path) for name, path in files.items()}
    (folder / "runner-inputs.json").write_text(json.dumps({
        "split": "TRAIN", "cache_sha256": fingerprints, "source_sha256": source,
        "remote_dir": remote_dir, "python": PYTHON, "protocol_commit": protocol_commit,
    }, indent=2) + "\n")
    remote(f"tar -xzf - -C {remote_dir}", input=archive(files))
    env = {
        "RCR_PILOT_DIR": remote_dir, "RCR_PILOT_SPLIT": "TRAIN",
        "RCR_REPO_ROOT": f"{remote_dir}/runtime",
        "RCR_TRAIN_PERSON_DIR": f"{cache_dir}/person-slim",
        "RCR_TRAIN_PACK_DIR": f"{cache_dir}/packs-unified",
        "RCR_TRAIN_ARCHIVE_DIR": f"{cache_dir}/trainfull",
        "RCR_TRAIN_A4_DIR": f"{cache_dir}/a4",
        "RCR_TRAIN_PAIRS_JSON": f"{cache_dir}/train-verified.json",
        "RCR_SRC": f"{remote_dir}/runtime/src",
        "HF_HOME": "/dev/shm/rcr-siglip2-hf",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": f"{remote_dir}/runtime:{remote_dir}/runtime/src:{remote_dir}/runtime/scripts/experiments/sigir/remote",
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "3",
    }
    setup = (
        "from pathlib import Path; "
        f"root=Path({remote_dir!r}); "
        f"(root/'remote-worker.py').write_text({WORKER!r}); "
        f"(root/'remote-env.json').write_text({json.dumps(env)!r})"
    )
    remote(f"{PYTHON} -c {shlex.quote(setup)}")
    launch = (
        "import subprocess; "
        f"subprocess.Popen([{PYTHON!r}, {remote_dir + '/remote-worker.py'!r}, {remote_dir!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)"
    )
    remote(f"{PYTHON} -c {shlex.quote(launch)}")
    print(f"Watching remote pilot {remote_dir}", flush=True)
    failures = 0
    while True:
        try:
            payload = remote(f"cat {remote_dir}/remote-receipt.json")
            receipt = json.loads(payload)
            failures = 0
        except (RuntimeError, ValueError) as error:
            failures += 1
            if failures >= 6:
                raise RuntimeError("Remote receipt unavailable; reconcile before relaunch") from error
            time.sleep(20)
            continue
        (folder / "remote-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if "exit_code" in receipt:
            break
        time.sleep(20)
    # Collect only pilot artifacts; staged input sources are already on local disk.
    payload = remote(f"tar --exclude=runtime --exclude=pilot.py --exclude=protocol.md -czf - -C {remote_dir} .")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        tar.extractall(folder, filter="data")
    if receipt["exit_code"]:
        raise RuntimeError(f"Pilot exited {receipt['exit_code']}; see {folder / 'remote.log'}")
    result = json.loads((folder / "results.json").read_text())
    if result.get("split") != "TRAIN" or not isinstance(result.get("metrics"), dict) or not result["metrics"]:
        raise ValueError("Pilot did not return TRAIN metrics")
    print("Remote pilot completed and artifacts collected", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path)
    run(parser.parse_args().pilot_dir)
