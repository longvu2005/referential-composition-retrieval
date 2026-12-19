"""Run only the registered paper matrix. Execute from a frozen repository root."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rcr.common.config import load_config
from rcr.common.io import sha256_file, write_json
from rcr.common.official import (
    MATRIX,
    campaign_inputs,
    manifest_path,
    official_methods,
    validate_official_roots,
    validate_official_schedule,
    verify_official_manifest,
)
from rcr.common.protocol import pipeline_seeds, require_training
from rcr.common.provenance import extension_digest, source_digest
from rcr.whoweave.grounding.paper import ARMS


def plan(cfg, config, runtime):
    args = ["--config", str(config), "--runtime", str(runtime)]
    seeds = pipeline_seeds(cfg)
    if seeds != [0, 7, 21] or cfg["ablation"] or cfg["pipeline"]["seed"] is not None:
        raise ValueError("expected canonical SIGIR configuration")
    validate_official_roots(cfg)
    validate_official_schedule(cfg)

    def stage(name, *flags):
        return [sys.executable, "tools/run.py", name, *args, *map(str, flags)]

    for seed in seeds:
        for method in official_methods()[1:]:
            flags = ("--seed", seed, "--set", "ablation=" + method)
            yield f"fit-{method}-{seed}", stage("train-reranker", *flags)
            yield f"role-term-{method}-{seed}", stage("train-role-term", *flags)
            yield (
                f"val-{method}-{seed}",
                stage("evaluate-reranker", "--paper", "--split", "val", *flags),
            )
        for arm in ARMS:
            yield (
                f"fit-{arm}-{seed}",
                stage("train-grounding", "--grounding-arm", arm, "--seed", seed),
            )
        yield (
            f"val-grounders-{seed}",
            stage("evaluate-grounders", "--split", "val", "--seed", seed),
        )
        yield (
            f"interim-{seed}",
            [
                sys.executable,
                "tools/sigir_report.py",
                *args,
                "--split",
                "val",
                "--seed",
                str(seed),
            ],
        )
    yield (
        "diagnostics-val",
        [sys.executable, "tools/probes.py", *args, "--kind", "study", "--split", "val"],
    )
    yield (
        "report-val",
        [sys.executable, "tools/sigir_report.py", *args, "--split", "val"],
    )
    yield "lock", stage("lock-official")
    yield "test", ["bash", "scripts/whoweave.bash", "test"]
    yield (
        "report-test",
        [sys.executable, "tools/sigir_report.py", *args, "--split", "test"],
    )


def wait_for_gpu():
    while True:
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not set(active.split()) - {str(os.getpid())}:
            return
        print("Waiting for GPU", active, flush=True)
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/whoweave.yaml")
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--include-locked-test", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.runtime)
    require_training(cfg)
    commands = list(plan(cfg, args.config, args.runtime))
    if not args.include_locked_test:
        commands = commands[:-2]
    if not args.execute:
        print(json.dumps(commands, indent=2))
        return
    if args.include_locked_test and os.getenv("ALLOW_TEST") != "1":
        parser.error("explicit ALLOW_TEST=1 required for the final locked stage")
    from rcr.common.runtime import check_environment

    check_environment(cfg)
    campaign = campaign_inputs(cfg)
    root = Path(cfg["pipeline"]["output_root"]) / "ablation-queue"
    root.mkdir(exist_ok=True, parents=True)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = {
            "source": source_digest(),
            "extension_digest": extension_digest(),
            "main": campaign,
            "matrix": sha256_file(MATRIX),
            "runtime": sha256_file(args.runtime),
            "config": sha256_file(args.config),
        }
        registration = root / "registered.json"
        if not registration.exists():
            write_json(registration, dict(signature=signature, commands=commands))
        if json.loads(registration.read_text())["signature"] != signature:
            raise ValueError("frozen campaign inputs changed")
        env = {
            **os.environ,
            "CONFIG": args.config,
            "RUNTIME_CONFIG": args.runtime,
            "PYTHON": sys.executable,
            "EXTRA": "",
            "PYTHONPATH": "src:.",
            "HF_HUB_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "WHOWEAVE_RAM_SCRATCH": "1",
        }
        env.pop("ALLOW_TEST", None)
        for i, (name, command) in enumerate(commands):
            source_digest.cache_clear()
            if extension_digest() != signature["extension_digest"]:
                raise ValueError("source changed during queue")
            done = root / f"{name}.done"
            if done.is_file():
                if json.loads(done.read_text())["command"] != command:
                    raise ValueError("resume command mismatch")
                continue
            if name in ("test", "report-test"):
                verify_official_manifest(cfg)
            elif manifest_path(cfg).exists() and name != "lock":
                raise PermissionError("official matrix already locked, cannot fit")
            if cfg["runtime"]["device"] == "cuda":
                wait_for_gpu()
            now = datetime.now(UTC).isoformat()
            info = dict(
                extension_digest=signature["extension_digest"],
                stage=name,
                command=command,
                number=i + 1,
                total=len(commands),
                start=now,
            )
            print(now, name, flush=True)
            write_json(root / "status.json", {**info, "status": "running"})
            if name == "test":
                env["ALLOW_TEST"] = "1"
                with (root / "exposure.jsonl").open("a") as f:
                    print(
                        json.dumps(
                            dict(
                                start=now,
                                manifest=sha256_file(manifest_path(cfg)),
                                action="locked driver invoked",
                            )
                        ),
                        file=f,
                    )
            with (root / f"{name}.log").open("a") as log:
                rc = subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT
                ).returncode
            env.pop("ALLOW_TEST", None)
            info.update(
                exit_code=rc,
                end=datetime.now(UTC).isoformat(),
                status="blocked" if rc else "completed",
            )
            write_json(root / "status.json", info)
            if rc:
                raise SystemExit(rc)
            write_json(done, info)
        print("Completed", len(commands), "stages", flush=True)


if __name__ == "__main__":
    main()
