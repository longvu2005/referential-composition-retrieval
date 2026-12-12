"""Seed-local fitted payloads with recursively verified provenance."""

from pathlib import Path

import torch

from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import pipeline_seed
from rcr.common.provenance import config_digest, source_digest
from rcr.common.torch_io import save_torch, tensor_digest

FORMAT = "whoweave-fitted-phase-1"


def phase_path(cfg, phase):
    root = Path(cfg["grounding"]["predictions_path"]).parent.parent
    if phase.startswith("normalization"):
        return Path(cfg["rerank"]["output_dir"]) / "normalization.pt"
    return root / "fitted" / f"{phase}.pt"


def phase_config_digest(cfg, phase):
    from rcr.common.config import scientific_config

    science = scientific_config(cfg)
    # Ablations share frozen upstream; normalization binds its variant.
    science["ablation"] = None
    if phase != "normalization":
        science.pop("rerank")
    return config_digest(science)


def publish_phase(
    cfg, phase, values, inputs, *, details=None, tracker=None, tracking_metrics=None
):
    """TRAIN publication refuses mismatched existing artifacts."""
    from rcr.common.config import runtime_config

    path = phase_path(cfg, phase)
    provenance = {
        "format": FORMAT,
        "phase": phase,
        "fit_split": "train",
        "seed": pipeline_seed(cfg),
        "scientific_config_digest": config_digest(cfg),
        "phase_config_digest": phase_config_digest(cfg, phase),
        "source_digest": source_digest(),
        "runtime_overrides": runtime_config(cfg),
        "inputs": {str(p): sha256_file(p) for p in inputs},
        "details": details or {},
    }
    if phase == "normalization":
        provenance["ablation"] = cfg["ablation"]
    record = {**provenance, "values": values}
    if path.exists():
        old = load_phase(cfg, phase)
        if tensor_digest(old) != tensor_digest(record):
            raise ValueError(
                f"{phase}: existing fitted artifact differs; use fresh seed output root"
            )
        _track_phase(cfg, phase, path, record, tracker, tracking_metrics)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    save_torch(record, path)
    write_json(path.with_suffix(".json"), {**provenance, "sha256": sha256_file(path)})
    _track_phase(cfg, phase, path, record, tracker, tracking_metrics)
    return path


def _track_phase(cfg, phase, path, record, tracker, metrics):
    from rcr.common.tracking import Tracker, fitted_metrics

    if tracker is None:
        stage = {
            "grounding": "grounding",
            "identity": "coarse",
            "calibration": "coarse",
            "normalization": "rerank",
        }.get(phase, "evidence")
        folder = (
            Path(cfg["rerank"]["output_dir"])
            if stage == "rerank"
            else phase_path(cfg, phase).parent.parent / stage
        )
        with Tracker(cfg, folder, stage) as owned:
            _track_phase(cfg, phase, path, record, owned, metrics)
        return
    tracker.event(
        f"fitted/{phase}",
        {
            **fitted_metrics(record["values"], f"fitted/{phase}"),
            **(metrics or {}),
            "fitted/bytes": path.stat().st_size,
        },
    )
    tracker.provenance(
        {
            f"fitted/{phase}": {k: v for k, v in record.items() if k != "values"},
            f"fitted/{phase}/sha256": sha256_file(path),
        }
    )
    tracker.summary(
        {
            **fitted_metrics(record["values"], f"fitted/{phase}"),
            **(metrics or {}),
            f"fitted/{phase}/path": str(path),
            f"fitted/{phase}/sha256": sha256_file(path),
            f"fitted/{phase}/provenance": {
                k: v for k, v in record.items() if k != "values"
            },
        }
    )


def load_phase(cfg, phase, *, _seen=None):
    import json

    path = phase_path(cfg, phase)
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(
            f"{phase}: missing fitted TRAIN artifact {path}; run train first"
        )
    manifest = json.loads(sidecar.read_text())
    if manifest.get("sha256") != sha256_file(path):
        raise ValueError(f"{phase}: fitted artifact SHA differs")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if any(
        record.get(k) != v
        for k, v in {
            "format": FORMAT,
            "phase": phase,
            "fit_split": "train",
            "seed": pipeline_seed(cfg),
            "phase_config_digest": phase_config_digest(cfg, phase),
            "source_digest": source_digest(),
        }.items()
    ):
        raise ValueError(
            f"{phase}: incompatible fitted artifact format/seed/config/source"
        )
    if {k: v for k, v in manifest.items() if k != "sha256"} != {
        k: v for k, v in record.items() if k != "values"
    }:
        raise ValueError(f"{phase}: manifest provenance differs")
    seen = set() if _seen is None else _seen
    if str(path) in seen:
        raise ValueError("cyclic fitted artifact provenance")
    seen.add(str(path))
    for name, digest in record["inputs"].items():
        upstream = Path(name)
        if not upstream.is_file() or sha256_file(upstream) != digest:
            raise ValueError(
                f"{phase}: upstream artifact missing or SHA changed: {name}"
            )
        if (
            upstream.parent == path.parent
            and upstream.suffix == ".pt"
            and upstream.with_suffix(".json").is_file()
        ):
            load_phase(cfg, upstream.stem, _seen=seen.copy())
    if phase == "normalization" and record.get("ablation") != cfg["ablation"]:
        raise ValueError("normalization ablation differs")
    return record


def export_coarse_phases(cfg):
    """Publish selected TRAIN parameters/statistics as bound files."""
    coarse = Path(cfg["coarse"]["checkpoint"])
    saved = torch.load(coarse, map_location="cpu", weights_only=False)
    root = Path(cfg["grounding"]["predictions_path"]).parent
    ground = publish_phase(
        cfg,
        "grounding",
        {"checkpoint": str(root / "reference-grounder.pt")},
        [
            root / name
            for name in (
                "reference-grounder.pt",
                "reference-memberships.pt",
                "selection.json",
                "folds.json",
            )
        ],
    )
    identity = publish_phase(
        cfg, "identity", saved["identity_projections"], [ground, coarse]
    )
    return publish_phase(cfg, "calibration", saved["calibration"], [identity, coarse])


def verify_evidence_phases(cfg):
    for phase in ("calibration", "ownership", "scene-basis", "pretrained"):
        load_phase(cfg, phase)
