"""Write run.json/metrics.json/rankings.pt and the campaign manifest locally."""

import json
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data, split_samples
from rcr.common.io import save_results, sha256_file, write_json
from rcr.evaluation.evaluate import evaluate_retrieval_output
from rcr.evaluation.provenance import benchmark_metadata, runtime_metadata
from rcr.evaluation.runner import save_evaluation

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/rcr-d-a4-production-20261206"
PILOT = ROOT.parent / "runs/rcr-context-science-20261205/pilot-input"
SOURCE_FILES = sorted(
    p
    for p in (ROOT / "src/rcr").rglob("*.py")
    if "__pycache__" not in p.parts and not p.name.startswith("._")
)


def e2e():
    data = load_rcr_data(PILOT / "dev")
    rows = split_samples(data, "val")
    smoke = json.loads((RUN / "gpu/gpu-smoke.json").read_text())
    command = (
        "PYTHONPATH=src:.:scripts/experiments/d_a4_parity python "
        "scripts/experiments/d_a4_parity/gpu_smoke.py --config configs/proposed.yaml "
        "--set $SETS model.grounding_checkpoint=<current-seed0/best.pt> "
        "--checkpoints <checkpoints/seed-0/best.pt> --train > gpu-smoke.pt"
    )
    for name, run in smoke["runs"].items():
        output = torch.load(RUN / f"gpu/{name}-rankings.pt", weights_only=True)
        directory = RUN / "e2e" / name
        metrics = evaluate_retrieval_output(data, rows, output, split="val")
        assert metrics["overall"] == run["metrics"]["overall"]
        checkpoint = (
            RUN / "checkpoints/seed-0/best.pt"
            if name.startswith("imported")
            else RUN / "gpu/trained-seed-0.pt"
        )
        cfg = {
            "method": "proposed",
            "split": "val",
            "output": {"dir": str(directory)},
            "data": {"final_dir": str(PILOT / "dev")},
            "candidate_ks": [500],
        }
        record = {
            **benchmark_metadata(data, "val", output),
            **runtime_metadata(torch.device("cpu")),
            "method": "proposed",
            "config": cfg,
            "query_subset": True,
            "scope": "Pilot export DEV 128 (canonical VAL subset), gallery 1,899; "
            "full-gallery coarse D, new ownership, no archived shortlist.",
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_fingerprint": run["fingerprint"],
            "checkpoint_seed": 0,
            "gpu_runtime": smoke["runtime"],
            "caches": smoke["caches"],
            "native_prompts_in_memory": smoke["native_prompts"],
            "legacy_modules_loaded": smoke["legacy_modules_loaded"],
            "timings_seconds": run["timings_seconds"],
            "peak_cuda_bytes": run["peak_cuda_bytes"],
            "replay": run["replay"],
            "routes": run["routes"],
            "command": command,
        }
        save_results(directory / "val", output, record)
        save_evaluation(
            {**cfg, "output": {"dir": str(directory)}}, metrics, metadata=record
        )


def manifest():
    files = [
        p
        for p in RUN.rglob("*")
        if p.is_file()
        and not p.name.startswith("._")
        and p.name != "manifest.json"
        and "cli-smoke/workflow" not in str(p)
    ]
    write_json(
        RUN / "manifest.json",
        {
            "campaign": "SigLIP 2 D + A4 production merge, parity and GPU smoke",
            "architecture_version": "siglip2-d-a4",
            "git_base": runtime_metadata(torch.device("cpu"))["git_commit"],
            "worktree_dirty": True,
            "source_files_sha256": {
                str(p.relative_to(ROOT)): sha256_file(p) for p in SOURCE_FILES
            },
            "configs_sha256": {
                "configs/proposed.yaml": sha256_file(ROOT / "configs/proposed.yaml")
            },
            "canonical_export_sha256": {
                name: sha256_file(ROOT / "dataset/data/final" / name)
                for name in (
                    "manifest.json",
                    "samples.jsonl",
                    "images.jsonl",
                    "gallery.jsonl",
                    "head_boxes.jsonl",
                    "context_pairs.jsonl",
                )
            },
            "artifacts_sha256": {
                str(p.relative_to(RUN)): sha256_file(p) for p in sorted(files)
            },
            "official_test_runs": 0,
        },
    )


if __name__ == "__main__":
    e2e()
    manifest()
