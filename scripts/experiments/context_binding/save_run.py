"""Bind the diagnostic candidate and baseline rankings to their inputs and source."""

import subprocess
import tarfile

import torch

from rcr.common.io import sha256_file
from scripts.experiments.context_binding.replay import COHORTS, RUN, SEEDS, write
from scripts.experiments.context_optim.common import PREV, ROOT, load_torch


def main():
    source = ROOT / "scripts/experiments/context_binding"
    ranking = {}
    baseline = {}
    for name in COHORTS:
        original = PREV / "baseline"
        raw = RUN / "phase1" / name / "a4.pt"
        stage = (
            "nuisance-control"
            if name in ("train", "dev")
            else "nuisance-control-diagnostics"
        )
        final = RUN / stage / name / "roles-0+single-orthogonal_veto.pt"
        ranking[name] = {"baseline": load_torch(raw), "candidate": load_torch(final)}
        for seed in SEEDS:
            k = f"{name}-{seed}"
            p = original / f"{k}.pt"
            a, b = (ranking[name][slot][k] for slot in ("baseline", "candidate"))
            for field in ("sample_ids", "gallery_ids", "provenance"):
                assert a[field] == b[field], (k, field)
            baseline[k] = {
                "path": str(p),
                "sha256": sha256_file(p),
                "provenance": a["provenance"],
            }
    path = RUN / "rankings.pt"
    torch.save(ranking, path)
    sha = {}
    root = ROOT / "src/rcr/evaluation"
    for p in (*source.glob("*.py"), *source.glob("*.json"), *root.glob("*.py")):
        if not p.name.startswith("."):
            sha[str(p.relative_to(ROOT))] = sha256_file(p)
    snapshot = RUN / "experiment-source.tgz"
    with tarfile.open(snapshot, "w:gz") as bundle:
        docs = ROOT / "docs/context_binding_report.vi.md"
        for p in (
            *sorted(source.glob("*.py")),
            source / "README.md",
            source / "oracle_dev.json",
            docs,
        ):
            bundle.add(p, arcname=p.relative_to(ROOT), recursive=False)
    archive = [
        RUN / "gpu-inputs" / filename
        for filename in (
            "ownership-verified-0.pt",
            "ownership-semantic-0.pt",
            "text-role.pt",
            "ownership-verified-album-0.pt",
            "train_gpu.py",
            "model.py",
            "encode_role.py",
        )
    ]
    archive += [
        RUN / f
        for f in (
            "locks/diagnostic-protocol.json",
            "leaderboard.csv",
            "metrics.json",
            "train-verified.json",
            "album-holdout.pt",
            "rankings.pt",
        )
    ]
    archive += sorted(
        p
        for p in (RUN / "locks").glob("*-calibration.json")
        if not p.name.startswith(".")
    )
    archive += [
        RUN / "role-evidence/roles-0.pt",
        RUN / "nuisance-control/results.json",
        snapshot,
    ]
    run = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": sha,
        "source_note": (
            "The working tree already contained edits. "
            "Source and file digests identify this experiment."
        ),
        "scope": {
            "fit": "canonical TRAIN",
            "calibration": "TRAIN 480",
            "development": "DEV 128",
            "diagnostic": ["CONFIRM 188", "VAL 325", "TRAIN album fold 487"],
            "canonical_test_calls": 0,
        },
        "baseline_seed": list(SEEDS),
        "head_seeds": [0, 7, 21],
        "ownership_seed": 0,
        "candidate_name": "roles + Single with orthogonal veto; diagnostic only",
        "selected_for_test": None,
        "baseline": baseline,
        "device": "NVIDIA RTX 4060 8188 MiB",
        "gpu_torch": "2.14.1+cu130",
        "gpu_cache_hash_log": "gpu-sha256.log",
        "baseline_locks": str(PREV / "baseline-lock.json"),
        "other_label_and_plan_hashes": "supervision.json",
        "pinned_backbone": (
            "google/siglip2-base-patch16-256@3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
        ),
        "head_fit": {
            "algorithm": "AdamW",
            "lr": 0.026,
            "weight_decay": 0.03,
            "steps": 320,
            "query_batch": 64,
            "precision": "FP32",
            "pca_dim": 24,
            "role_weight": 0.35,
            "rewrite_weight": 0.25,
        },
        "artifact_sha256": {str(p.relative_to(RUN)): sha256_file(p) for p in archive},
    }
    write(RUN / "run.json", run)
    print(len(sha), "source fingerprints and", len(archive), "artifact fingerprints")


if __name__ == "__main__":
    main()
