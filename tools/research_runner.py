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
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
HOST = "root@90.84.236.149"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", "10533", HOST]
BASE = "/dev/shm/rcr-cooperative"
PYTHON = "/workspace/runs/rcr-v12-rtx4060-20261205/.venv/bin/python"

WORKER = r"""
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
    env = json.loads((folder/'remote-env.json').read_text())
    state = dict(pid=os.getpid(), started_at=stamp(), run_id=env['RCR_RUN_ID'])
    save(state)
    with (folder/'remote.log').open('a') as log:
        code = subprocess.call([sys.executable, '-u', str(folder/'pilot.py')],
            cwd=env['RCR_REPO_ROOT'], env={**os.environ, **env},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    save(dict(state, exit_code=code, finished_at=stamp()))
"""


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def remote(command, *, input=None):
    """Bound a transport operation without retrying remote execution."""
    try:
        result = subprocess.run(
            SSH + [command], input=input, capture_output=True, timeout=600
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            "SSH command timed out; reconcile before relaunch"
        ) from error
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
    paths = [
        str((folder / name).relative_to(ROOT)) for name in ("protocol.md", "pilot.py")
    ]
    subprocess.run(
        ["git", "add", "-f", "--", *paths], cwd=ROOT, check=True, capture_output=True
    )
    changed = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", *paths], cwd=ROOT
    )
    if changed.returncode not in (0, 1):
        raise RuntimeError("Could not verify preregistration index")
    if changed.returncode:
        subprocess.run(
            [
                "git",
                "commit",
                "--only",
                "-m",
                f"research(protocol): {folder.name}",
                "--",
                *paths,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def stage_train_inputs():
    """Prepare compatible TRAIN cohorts without launching a scientific job."""
    campaign = ROOT / "runs/rcr-sigir-20261208"
    caches = {
        f"{kind}/train-{seed}.pt": campaign / kind / f"train-{seed}.pt"
        for kind in ("person-slim", "packs-unified")
        for seed in (0, 21)
    }
    for seed in (0, 21):
        for kind, name in (
            ("packs-unified", f"trainpg3-{seed}.pt"),
            ("trainfull", f"train-pg3-{seed}.pt"),
        ):
            caches[f"{kind}/{name}"] = campaign / kind / name
        caches[f"a4/a4-{seed}.pt"] = campaign / "e014" / f"a4-{seed}.pt"
    caches["train-verified.json"] = (
        ROOT / "runs/rcr-context-binding-20261207/train-verified.json"
    )
    fingerprints = {name: digest(path) for name, path in caches.items()}
    key = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    cache_dir = f"{BASE}/caches/{key}"
    remote(f"mkdir -p {shlex.quote(cache_dir)}")
    existing = remote(
        f"test -f {cache_dir}/verified.json && cat {cache_dir}/verified.json || true"
    )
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


def stage_train_visual_inputs():
    """Stage the frozen TRAIN geometry subset with lossless pixels and pair text views."""
    import torch
    from PIL import Image

    sys.path.insert(0, str(ROOT / "src"))
    from rcr.common.detection import DetectionCache
    from rcr.common.geometry import boxes_to_scene, letterbox_geometry

    source = ROOT / "runs/rcr-context-optim-20261207/regions/plan-train-large.json"
    plan = json.loads(source.read_text())
    detections = DetectionCache(ROOT / "cache/detections")
    if plan["detection_cache_id"] != detections.cache_id:
        raise ValueError("TRAIN geometry plan and detection cache differ")
    paths = {}
    for row in plan["rows"]:
        path = Path(row["path"])
        if path.parts != ("train", path.name):
            raise ValueError("TRAIN geometry plan contains a non-TRAIN path")
        if paths.setdefault(row["image_id"], path) != path:
            raise ValueError("TRAIN geometry plan maps an image ID to multiple paths")

    text_root = ROOT / "runs/rcr-sigir-20261208/plan"
    index_path = text_root / "query-text-index.json"
    vectors_path = text_root / "views.pt"
    index = json.loads(index_path.read_text())
    vectors = torch.load(
        str(vectors_path), map_location="cpu", weights_only=True, mmap=True
    )["vectors"]
    pairs = {
        row["sample_id"]: index[row["sample_id"]]["pair"]
        for row in plan["queries"]
        if "pair" in index.get(row["sample_id"], {})
    }
    selected = torch.tensor(list(pairs.values()), dtype=torch.long)
    if not pairs or selected.ndim != 1 or vectors.ndim != 3 or vectors.shape[1] != 3:
        raise ValueError(
            "Frozen TRAIN pair views must contain Subject 1, Subject 2 and caption"
        )
    input_hashes = {
        "plan": digest(source),
        "detections": detections.cache_id,
        "text_index": digest(index_path),
        "text_vectors": digest(vectors_path),
        "letterbox_source": digest(ROOT / "src/rcr/common/geometry.py"),
        "runner_source": digest(Path(__file__)),
        "images": {
            key: digest(ROOT / "dataset/data/raw/images" / path)
            for key, path in sorted(paths.items())
        },
    }
    key = hashlib.sha256(json.dumps(input_hashes, sort_keys=True).encode()).hexdigest()
    remote_dir = f"{BASE}/visual/{key}"
    present = remote(
        f"test -f {remote_dir}/verified.json && cat {remote_dir}/verified.json || true"
    )
    if present:
        return remote_dir, key
    remote(f"mkdir -p {remote_dir}")
    with tempfile.TemporaryDirectory(prefix="rcr-train-visual-") as directory:
        folder = Path(directory)
        (folder / "images").mkdir()
        images = {}
        for i, (image_id, path) in enumerate(sorted(paths.items())):
            j = detections.by_id[image_id]
            size = tuple(detections.image_sizes[j].tolist())
            first, last = detections.offsets[j : j + 2].tolist()
            boxes = boxes_to_scene(detections.boxes[first:last], size, (256, 256)) * 256
            relative = f"images/{i}.webp"
            with Image.open(ROOT / "dataset/data/raw/images" / path) as opened:
                if opened.size != size:
                    raise ValueError(
                        f"Image size differs from frozen detections: {image_id}"
                    )
                resize, offset = letterbox_geometry(size, (256, 256))
                canvas = Image.new("RGB", (256, 256))
                canvas.paste(
                    opened.convert("RGB").resize(resize, Image.Resampling.BICUBIC),
                    offset,
                )
                canvas.save(folder / relative, "WEBP", lossless=True, method=0)
            images[image_id] = {"path": relative, "boxes": boxes.tolist()}
        (folder / "images.json").write_text(json.dumps(images))
        torch.save(
            {"sample_ids": list(pairs), "vectors": vectors[selected]},
            folder / "text.pt",
        )
        (folder / "source.json").write_text(
            json.dumps({"run_id": key, "inputs": input_hashes})
        )
        bundle = {
            str(path.relative_to(folder)): path
            for path in folder.rglob("*")
            if path.is_file()
        }
        checks = {name: digest(path) for name, path in bundle.items()}
        remote(f"tar -xzf - -C {remote_dir}", input=archive(bundle))
        verify = (
            "import hashlib,json,sys; from pathlib import Path; "
            f"root=Path({remote_dir!r}); expected=json.load(sys.stdin); "
            "actual={n:hashlib.file_digest((root/n).open('rb'),'sha256').hexdigest() for n in expected}; "
            "assert actual==expected; (root/'verified.json').write_text(json.dumps(actual))"
        )
        remote(f"{PYTHON} -c {shlex.quote(verify)}", input=json.dumps(checks).encode())
    return remote_dir, key


def run(folder):
    if os.environ.get("RCR_PILOT_SPLIT", "TRAIN") != "TRAIN":
        raise ValueError("This runner only supports TRAIN")
    folder = folder.resolve()
    if not folder.is_relative_to(ROOT / "runs"):
        raise ValueError("Pilot must be in the repository runs directory")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", folder.name):
        raise ValueError("Pilot directory name must be a safe identifier")
    protocol_commit = preregister(folder)
    cache_dir, fingerprints = stage_train_inputs()
    visual_dir = None
    if (
        "TRAIN_VISUAL_INPUTS=geometry-plan"
        in (folder / "protocol.md").read_text().splitlines()
    ):
        visual_dir, visual_id = stage_train_visual_inputs()
        fingerprints["train_visual_bundle"] = visual_id
    files = {"pilot.py": folder / "pilot.py", "protocol.md": folder / "protocol.md"}
    for base in (ROOT / "src", ROOT / "scripts/experiments"):
        for path in base.rglob("*.py"):
            if not path.name.startswith("._"):
                files[f"runtime/{path.relative_to(ROOT)}"] = path
    source = {name: digest(path) for name, path in files.items()}
    identity = {"cache": fingerprints, "source": source, "python": PYTHON}
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    remote_dir = f"{BASE}/pilots/{folder.name}-{run_id[:24]}"
    inputs_path = folder / "runner-inputs.json"
    if (
        inputs_path.exists()
        and json.loads(inputs_path.read_text()).get("run_id") != run_id
    ):
        raise ValueError("Pilot directory already records different or unbound inputs")
    inputs_path.write_text(
        json.dumps(
            {
                "split": "TRAIN",
                "cache_sha256": fingerprints,
                "source_sha256": source,
                "remote_dir": remote_dir,
                "run_id": run_id,
                "python": PYTHON,
                "protocol_commit": protocol_commit,
            },
            indent=2,
        )
        + "\n"
    )
    remote(f"mkdir -p {shlex.quote(remote_dir)}")
    remote(f"tar -xzf - -C {remote_dir}", input=archive(files))
    env = {
        "RCR_PILOT_DIR": remote_dir,
        "RCR_PILOT_SPLIT": "TRAIN",
        "RCR_RUN_ID": run_id,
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
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "3",
    }
    if visual_dir:
        env["RCR_TRAIN_VISUAL_DIR"] = visual_dir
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
    read_receipt = (
        "import fcntl, sys\n"
        "from pathlib import Path\n"
        "folder = Path(sys.argv[1])\n"
        "receipt = folder / 'remote-receipt.json'\n"
        "with (folder / 'remote.lock').open('a') as lock:\n"
        "    try:\n"
        "        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        owned = False\n"
        "    except BlockingIOError:\n"
        "        owned = True\n"
        "    print('running' if owned else 'unowned')\n"
        "    print(receipt.read_text())\n"
    )
    failures = 0
    while True:
        try:
            payload = remote(f"{PYTHON} -c {shlex.quote(read_receipt)} {remote_dir}")
            owned, _, body = payload.partition(b"\n")
            receipt = json.loads(body)
            failures = 0
        except (RuntimeError, ValueError) as error:
            failures += 1
            if failures >= 6:
                raise RuntimeError(
                    "Remote receipt unavailable; reconcile before relaunch"
                ) from error
            time.sleep(20)
            continue
        if receipt.get("run_id") != run_id:
            raise ValueError("Remote receipt does not belong to the staged pilot")
        (folder / "remote-receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        if "exit_code" in receipt:
            break
        if owned == b"unowned":
            raise RuntimeError("Remote pilot exited without a terminal receipt")
        time.sleep(20)
    # Collect only pilot artifacts; staged input sources are already on local disk.
    payload = remote(
        f"tar --exclude=runtime --exclude=pilot.py --exclude=protocol.md -czf - -C {remote_dir} ."
    )
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        tar.extractall(folder, filter="data")
    if receipt["exit_code"]:
        raise RuntimeError(
            f"Pilot exited {receipt['exit_code']}; see {folder / 'remote.log'}"
        )
    result = json.loads((folder / "results.json").read_text())
    if (
        result.get("split") != "TRAIN"
        or not isinstance(result.get("metrics"), dict)
        or not result["metrics"]
    ):
        raise ValueError("Pilot did not return TRAIN metrics")
    print("Remote pilot completed and artifacts collected", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path)
    run(parser.parse_args().pilot_dir)
