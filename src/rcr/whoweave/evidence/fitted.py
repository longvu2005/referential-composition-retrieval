"""Seed-local fitted payloads with recursively verified provenance."""

from pathlib import Path

import torch

from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import pipeline_seed
from rcr.common.provenance import config_digest, source_digest
from rcr.common.torch_io import save_torch, tensor_digest
from rcr.whoweave import IMAGE_FEATURE_NAMES, PUBLIC_TEXT_POLICY, scorer_schema

FORMAT = "whoweave-fitted-phase-2"
PHASES = frozenset(
    {
        "grounding",
        "identity",
        "pretrained",
        "scene-basis",
        "role-reader",
        "role-reader-refit",
        "position-reader",
        "role-term",
        "normalization",
    }
)


def validate_image_moments(moments):
    pair = moments.get("image_features")
    if (
        not isinstance(pair, (tuple, list))
        or len(pair) != 2
        or any(
            not isinstance(t, torch.Tensor)
            or t.shape != (len(IMAGE_FEATURE_NAMES),)
            or not torch.isfinite(t).all()
            for t in pair
        )
        or (pair[1] <= 0).any()
    ):
        raise ValueError(
            "expected two finite TRAIN image means and positive standard "
            "deviations for [z_caption, log1p(n)]"
        )


def phase_path(cfg, phase):
    root = Path(cfg["grounding"]["predictions_path"]).parent.parent
    if phase not in PHASES:
        raise ValueError(f"unknown fitted phase {phase}")
    if phase == "role-reader-refit":
        return root / "ablation-fitted" / "role-reader-refit.pt"
    if phase == "position-reader" and cfg["ablation"] in (
        "unary-position",
        "sentence-free-position",
    ):
        return Path(cfg["rerank"]["output_dir"]) / "position-reader.pt"
    if phase in ("normalization", "role-term"):
        return Path(cfg["rerank"]["output_dir"]) / f"{phase}.pt"
    return root / "fitted" / f"{phase}.pt"


def phase_config_digest(cfg, phase):
    from rcr.common.config import scientific_config

    science = scientific_config(cfg)
    # Ablations share frozen upstream; normalization binds its variant.
    science["ablation"] = (
        cfg["ablation"]
        if phase in ("normalization", "role-term")
        or (
            phase == "position-reader"
            and cfg["ablation"] in ("unary-position", "sentence-free-position")
        )
        else None
    )
    if phase != "role-term":
        science.pop("role_term")
    if phase not in ("position-reader", "normalization", "role-term"):
        science.pop("position_reader")
    if phase not in ("normalization", "role-term"):
        science.pop("rerank")
    if phase not in (
        "role-reader",
        "role-reader-refit",
        "position-reader",
        "role-term",
        "normalization",
    ):
        science.pop("role_reader")  # Fitted later; cannot affect these phases.
    return config_digest(science)


def local_phase(cfg, phase):
    return phase == "role-reader-refit" or (
        phase == "position-reader"
        and cfg["ablation"] in ("unary-position", "sentence-free-position")
    )


def publish_phase(
    cfg, phase, values, inputs, *, details=None, tracker=None, tracking_metrics=None
):
    """TRAIN publication refuses mismatched existing artifacts."""
    from rcr.common.protocol import require_training

    require_training(cfg)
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
    if local_phase(cfg, phase):
        from rcr.common.provenance import extension_digest

        provenance["extension_digest"] = extension_digest()
    if phase == "scene-basis":
        provenance["text_policy"] = PUBLIC_TEXT_POLICY
    if phase == "normalization":
        validate_image_moments(values["moments"])
        provenance["scorer_schema"] = scorer_schema(cfg)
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
            "normalization": "rerank",
            "role-term": "rerank",
        }.get(phase, "evidence")
        folder = (
            Path(cfg["rerank"]["output_dir"])
            if stage == "rerank"
            else phase_path(cfg, phase).parent.parent / stage
        )
        if local_phase(cfg, phase):
            folder = phase_path(cfg, phase).parent / f"{phase}-publication"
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

    cfg = getattr(cfg, "locked_config", cfg)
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
    if local_phase(cfg, phase):
        from rcr.common.provenance import extension_digest

        if record.get("extension_digest") != extension_digest():
            raise ValueError(f"{phase}: ablation extension changed")
    if phase == "scene-basis" and record.get("text_policy") != PUBLIC_TEXT_POLICY:
        raise ValueError("scene-basis: incompatible text policy; refit U on TRAIN")
    if phase == "normalization":
        if record.get("scorer_schema") != scorer_schema(cfg):
            raise ValueError(
                "incompatible two-column normalization schema; refit on TRAIN"
            )
        validate_image_moments(record["values"]["moments"])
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
            upstream.stem in PHASES
            and upstream == phase_path(cfg, upstream.stem)
            and upstream.suffix == ".pt"
            and upstream.with_suffix(".json").is_file()
        ):
            load_phase(cfg, upstream.stem, _seen=seen.copy())
    if phase == "normalization" and record.get("ablation") != cfg["ablation"]:
        raise ValueError("normalization ablation differs")
    if phase == "normalization":
        from rcr.whoweave.rerank.provenance import evidence_fingerprint

        if record["details"].get("train_evidence") != evidence_fingerprint(
            cfg, ("train",)
        ):
            raise ValueError("normalization: consumed TRAIN evidence content changed")
    return record


def export_coarse_phases(cfg):
    """Publish selected TRAIN parameters/statistics as bound files."""
    from rcr.common.protocol import require_training

    require_training(cfg)
    coarse = Path(cfg["coarse"]["checkpoint"])
    saved = torch.load(coarse, map_location="cpu", weights_only=False)
    from rcr.whoweave.coarse.contracts import validate_checkpoint_contract
    from rcr.whoweave.coarse.membership import ReferenceMembershipPredictions

    validate_checkpoint_contract(saved)
    ReferenceMembershipPredictions.from_config(cfg).check_checkpoint(saved)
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
    return publish_phase(
        cfg, "identity", saved["identity_projections"], [ground, coarse]
    )


def verify_evidence_phases(cfg):
    """Check consumed rows after materialization, including independent replays."""
    cfg = getattr(cfg, "locked_config", cfg)
    phases = {
        phase: load_phase(cfg, phase)
        for phase in ("identity", "scene-basis", "pretrained")
    }
    expected = phases["scene-basis"]["details"].get("train_sentence_digest")
    if expected is not None:
        from rcr.whoweave.evidence.condition_sentences import training_sentence_digest

        if training_sentence_digest(cfg) != expected:
            raise ValueError("scene-basis: consumed TRAIN sentences changed")
    return phases
