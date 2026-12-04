"""Run the v12 context experiment on the existing user Modal workspace."""

import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
PRIOR = Path(
    os.environ.get(
        "RCR_PRIOR_PILOT", "/Volumes/T9/best_repo/outputs/rcr_l4_context_pilot"
    )
)
LOCAL_RESULTS = REPO / "runs/context-v12-l4"
V11_TUNING = REPO / "runs/context-v11-log-tuning"
FOLLOWUP_RESULTS = REPO / "runs/context-followup-l4"
GEOMETRY_RESULTS = REPO / "runs/context-geometry-l4"
LATEST_RESULTS = REPO / "runs/context-7b44-analysis"
FOLLOWUP_FOLDER = "readout-followup"
REMOTE = Path("/opt/pilot")
RUNS = Path("/pilot-runs")
TARGET_WORKSPACE = "vu181205"


def verify_workspace():
    cli = Path(sys.executable).parent / "modal"
    profiles = json.loads(subprocess.check_output([cli, "profile", "list", "--json"]))
    active = {p["workspace"] for p in profiles if p["active"]}
    if active != {TARGET_WORKSPACE}:
        raise RuntimeError(
            f"Select a Modal profile for {TARGET_WORKSPACE} before launch"
        )
    if any(
        os.environ.get(key)
        for key in (
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "MODAL_OAUTH_REFRESH_TOKEN",
            "MODAL_OAUTH_CLIENT_ID",
            "MODAL_OAUTH_CLIENT_SECRET",
            "MODAL_OAUTH_JWT_KEY",
        )
    ):
        raise RuntimeError("Select the verified profile without credential overrides")


if modal.is_local():
    verify_workspace()

app = modal.App("rcr-context-v12-aligned-l4")
runs = modal.Volume.from_name(
    "rcr-context-v12-runs", environment_name="main", create_if_missing=True
)
base = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install(
        "numpy==1.26.4",
        "scipy==1.15.2",
        "pillow==11.3.0",
        "tqdm==4.67.1",
        "pyyaml==6.0.2",
    )
    .env({"PYTHONPATH": "/opt/pilot/src:/opt/pilot", "PYTHONUNBUFFERED": "1"})
)


def source(image):
    return image.add_local_dir(
        REPO / "src/rcr", str(REMOTE / "src/rcr"), ignore=["**/.*", "**/__pycache__/**"]
    )


image = (
    (
        source(base)
        .add_local_dir(
            PRIOR / "source/legacy", str(REMOTE / "legacy"), ignore=["**/.*"]
        )
        .add_local_file(PRIOR / "train_pilot.py", str(REMOTE / "train_pilot.py"))
        .add_local_file(HERE / "objectives.py", str(REMOTE / "objectives.py"))
        .add_local_file(HERE / "pilot.py", str(REMOTE / "pilot.py"))
        .add_local_file(HERE / "tune_v11.py", str(REMOTE / "tune_v11.py"))
        .add_local_file(HERE / "followup.py", str(REMOTE / "followup.py"))
        .add_local_file(
            HERE / "geometry_followup.py", str(REMOTE / "geometry_followup.py")
        )
        .add_local_file(HERE / "latest_pilot.py", str(REMOTE / "latest_pilot.py"))
    )
    if modal.is_local()
    else base
)


def tuning_folder(lock):
    digest = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
    return f"v11-log-tuning-{digest[:12]}"


@app.function(
    image=image,
    gpu="L4",
    cpu=6,
    memory=24576,
    timeout=3000,
    retries=0,
    max_containers=1,
    volumes={str(RUNS): runs},
)
def fit_on_l4(run_id: str, phase: str, tuning: dict | None = None):
    sys.path.insert(0, str(REMOTE))
    root = RUNS / "_pilots" / run_id
    if phase == "latest-val":
        from latest_pilot import full_validation

        latest_root = root / tuning["folder"]
        return full_validation(
            root / "inputs",
            latest_root,
            latest_root / "val/results",
            REMOTE / "legacy",
            runs.commit,
        )
    if phase in ("latest-pilot", "latest-guard"):
        from latest_pilot import run

        latest_root = root / tuning["folder"]
        output = latest_root / "guard" if phase == "latest-guard" else latest_root
        return run(
            root / "inputs",
            latest_root / "inputs",
            output / "results",
            REMOTE / "legacy",
            runs.commit,
            guard=phase == "latest-guard",
        )
    if phase.startswith("followup-"):
        from followup import run

        return run(
            root / "inputs",
            root / FOLLOWUP_FOLDER / "results",
            REMOTE / "legacy",
            phase.removeprefix("followup-"),
            runs.commit,
        )
    if phase == "v11-tune":
        from tune_v11 import fit_v11

        return fit_v11(
            root / "inputs",
            root / tuning_folder(tuning) / "results",
            REMOTE / "legacy",
            tuning,
            runs.commit,
        )
    from pilot import run

    return run(root / "inputs", root / "results", REMOTE / "legacy", phase, runs.commit)


def download(remote, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    temp = local.with_suffix(".part")
    for _ in range(2):
        with temp.open("wb") as stream:
            for block in runs.read_file(remote):
                stream.write(block)
        if local.suffix == ".pt":
            try:
                with zipfile.ZipFile(temp) as checkpoint:
                    if checkpoint.testzip() is not None:
                        continue
            except zipfile.BadZipFile:
                continue
        temp.replace(local)
        return
    raise OSError(f"Checkpoint download checksum failed for {local.name}")


def sync_results(root, local, weights):
    for item in runs.iterdir(root + "/results"):
        filename = Path(item.path).name
        if filename in weights or filename.endswith((".json", ".csv")):
            download(item.path, local / filename)


def followup_manifest(root):
    path = FOLLOWUP_RESULTS / "train_contrasts.json"
    remote_path = f"{root}/train_contrasts.json"
    expected = path.read_bytes()
    try:
        saved = b"".join(runs.read_file(remote_path))
    except (FileNotFoundError, modal.exception.NotFoundError):
        with runs.batch_upload(force=False) as batch:
            batch.put_file(path, remote_path)
        return
    if saved != expected:
        raise ValueError("The saved follow-up contrasts differ from the local manifest")


def upload_inputs(root, phase):
    prior = PRIOR / "inputs"
    files = {
        name: prior / name
        for name in (
            "train.pt",
            "dev.pt",
            "confirm.pt",
            "shared.pt",
            "v11.pt",
            "v12.pt",
        )
    }
    files.update({name: LOCAL_RESULTS / name for name in ("scenes.pt", "mining.pt")})
    if phase == "expand":
        files.update(
            {
                f"{kind}_expanded.pt": LOCAL_RESULTS / f"{kind}_expanded.pt"
                for kind in ("train", "shared", "mining", "scenes")
            }
        )
    if phase == "val":
        files.update(
            {
                name: LOCAL_RESULTS / name
                for name in (
                    "val_all.pt",
                    "shared_val.pt",
                    "scenes_val.pt",
                    "val_protocol.pt",
                )
            }
        )
    folder = root + "/inputs"
    try:
        present = {Path(item.path).name: item.size for item in runs.iterdir(folder)}
    except (FileNotFoundError, modal.exception.NotFoundError):
        present = {}
    for name, path in files.items():
        if name in present and path.stat().st_size != present[name]:
            raise ValueError(
                f"Input {name} differs from the saved run. Set a new run ID."
            )
    needed = {name: path for name, path in files.items() if name not in present}
    if needed:
        print(f"Uploading {len(needed)} inputs to {TARGET_WORKSPACE}/main", flush=True)
        with runs.batch_upload(force=False) as batch:
            for name, path in needed.items():
                batch.put_file(path, folder + "/" + name)


@app.local_entrypoint()
def main(
    phase: str = "screen",
    run_id: str = "rcr-v12-context-aligned-20261204",
    latest_checkpoint: str = "",
):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,63}", run_id):
        raise ValueError("Invalid run ID")
    if phase not in (
        "screen",
        "expand",
        "confirm",
        "val",
        "v11-tune",
        "followup-screen",
        "followup-val",
        "followup-geometry",
        "latest-pilot",
        "latest-guard",
        "latest-val",
        "upload-expand",
        "upload-val",
    ):
        raise ValueError("Unknown experiment phase")
    root = f"/_pilots/{run_id}"
    if phase in ("latest-pilot", "latest-guard", "latest-val"):
        if not latest_checkpoint:
            raise ValueError("Provide the completed run checkpoint")
        path = Path(latest_checkpoint)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        folder = f"latest-context-{digest[:12]}"
        latest_root = f"{root}/{folder}"
        files = {"latest.pt": path, "latest_h.pt": LATEST_RESULTS / "latest_h.pt"}
        if phase == "latest-val":
            files["sparse_val.pt"] = LATEST_RESULTS / "sparse_val.pt"
        try:
            present = {
                Path(item.path).name: item.size
                for item in runs.iterdir(latest_root + "/inputs")
            }
        except (FileNotFoundError, modal.exception.NotFoundError):
            present = {}
        needed = {name: path for name, path in files.items() if name not in present}
        for name, path in files.items():
            if name in present and path.stat().st_size != present[name]:
                raise ValueError(f"Audit input changed size: {name}")
        if needed:
            with runs.batch_upload(force=False) as batch:
                for name, path in needed.items():
                    batch.put_file(path, f"{latest_root}/inputs/{name}")
        result = fit_on_l4.remote(run_id, phase, {"folder": folder})
        if phase == "latest-guard":
            sync_results(latest_root + "/guard", LATEST_RESULTS / "l4-guard", set())
        elif phase == "latest-val":
            sync_results(latest_root + "/val", LATEST_RESULTS / "l4-val", set())
        else:
            sync_results(latest_root, LATEST_RESULTS / "l4", set())
        print(json.dumps(result, indent=2), flush=True)
        return
    if phase.startswith("followup-"):
        followup_root = f"{root}/{FOLLOWUP_FOLDER}"
        if phase == "followup-screen":
            followup_manifest(followup_root)
        result = fit_on_l4.remote(run_id, phase)
        weights = {"val_shortlist_orders.pt"}
        destination = FOLLOWUP_RESULTS
        if phase == "followup-geometry":
            followup_root += "/geometry"
            destination = GEOMETRY_RESULTS
        if phase in ("followup-screen", "followup-geometry"):
            download(
                f"{followup_root}/results/selection.json",
                destination / "selection.json",
            )
            lock = json.loads((destination / "selection.json").read_text())
            weights.update(trial["weight_file"] for trial in lock["selected"])
        sync_results(followup_root, destination, weights)
        print(json.dumps(result, indent=2), flush=True)
        return
    if phase == "v11-tune":
        lock = json.loads((V11_TUNING / "locked_recipes.json").read_text())
        result = fit_on_l4.remote(run_id, phase, lock)
        weights = {entry["weight_file"] for entry in result["selected"].values()}
        sync_results(f"{root}/{tuning_folder(lock)}", V11_TUNING, weights)
        print(json.dumps(result["runtime"], indent=2), flush=True)
        return
    if phase.startswith("upload-"):
        upload_inputs(root, phase.removeprefix("upload-"))
        print(f"Inputs are ready in {TARGET_WORKSPACE}/main", flush=True)
        return
    if phase != "confirm":
        upload_inputs(root, phase)
    result = fit_on_l4.remote(run_id, phase)
    if phase in ("screen", "expand"):
        weights = {r["best"]["weight_file"] for r in result["selected"]}
    elif phase == "confirm":
        weights = set()
        for filename in ("screen.json", "confirm.json"):
            download(root + "/results/" + filename, LOCAL_RESULTS / filename)
        locked = json.loads((LOCAL_RESULTS / "confirm.json").read_text())
        weights.update(r["best"]["weight_file"] for r in locked["selected"])
        weights.add(locked["v11_control"]["best"]["weight_file"])
    else:
        weights = {"val_shortlist_orders.pt"}
    sync_results(root, LOCAL_RESULTS, weights)
    print(json.dumps(result.get("runtime", {}), indent=2), flush=True)
