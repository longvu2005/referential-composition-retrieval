"""Evaluate saved or in-memory results with the shared benchmark protocol."""

import json

import torch

from rcr.common.data import load_rcr_data, split_fingerprint, split_samples
from rcr.common.io import coarse_output_directory, sha256_file, write_json
from rcr.evaluation.evaluate import evaluate_retrieval_output
from rcr.evaluation.provenance import BENCHMARK_FIELDS


def save_evaluation(cfg, result, *, metadata=None):
    """Bind computed metrics to their saved rankings without evaluating twice."""
    directory = coarse_output_directory(cfg)
    result = dict(result)
    if metadata is not None:
        result["provenance"] = {
            "run_sha256": sha256_file(directory / "run.json"),
            **{key: metadata[key] for key in BENCHMARK_FIELDS if key in metadata},
        }
    write_json(directory / "metrics.json", result)
    print(
        f"{cfg['method']}/{cfg['split']}: {json.dumps(result['overall'])}",
        flush=True,
    )
    return result


def evaluate_run(cfg):
    """Evaluate in-memory or saved rankings through the same official protocol."""
    if cfg["split"] == "test":
        from rcr.common.protocol import require_test_access

        require_test_access(cfg)
    directory = coarse_output_directory(cfg)
    data = load_rcr_data(
        cfg["data"]["final_dir"],
        cfg["data"]["image_root"],
        splits=(cfg["split"],),
        cfg=cfg,
    )
    samples = split_samples(data, cfg["split"])
    metadata_path = directory / "run.json"
    metadata = None
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        fingerprint = metadata.get("split_sha256")
        if fingerprint is not None and fingerprint != split_fingerprint(
            data, cfg["split"]
        ):
            raise ValueError(
                "benchmark text/labels changed since retrieval; "
                "retrieve again before evaluating"
            )
    output = torch.load(
        directory / "rankings.pt", map_location="cpu", weights_only=True
    )
    from rcr.whoweave.coarse.contracts import SCORE_SCHEMA_VERSION

    if output.get("score_schema_version") != SCORE_SCHEMA_VERSION:
        raise ValueError("unsupported score schema; rebuild with the current code")
    result = evaluate_retrieval_output(
        data,
        samples,
        output,
        (cfg["coarse"]["scoring"]["shortlist_size"],),
        split=cfg["split"],
    )
    return save_evaluation(cfg, result, metadata=metadata)
