"""Compare historical and base VAL selection from a signed, inference-only archive.

No fitting or image encoding. Archive manifest must authorize VAL before tensors
are opened. The caller exports same-snapshot epoch outputs with historical code.
"""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.io import sha256_file, write_json
from rcr.evaluation.metrics import masked_average_precision

FORMAT = "whoweave-coarse-val-replay-1"
ROOT = Path(__file__).resolve().parents[2]


def rerank_shortlist(initial, top, scores):
    """Reconstruct the two archived policies for this offline audit only."""
    head = top.gather(1, scores.argsort(dim=1, descending=True, stable=True))
    return torch.cat((head, initial[:, top.shape[1] :]), 1)


def replay(archive, manifest):
    if manifest.get("split") != "val" or manifest.get("format") != FORMAT:
        raise ValueError("replay accepts an explicitly signed VAL archive only")
    if archive.get("split") != "val" or archive.get("seed") != manifest["seed"]:
        raise ValueError("replay seed/split differs")
    rows = []
    for saved in archive["epochs"]:
        initial, top = (
            saved["initial_rankings"].long(),
            saved["shortlist_indices"].long(),
        )
        full = saved["full_gallery_positive_mask"].bool()
        if not torch.equal(top, initial[:, : top.shape[1]]):
            raise ValueError("archive shortlist is not in original S_init order")
        components = saved["correspondence_components"]
        base = components @ components.new_tensor(archive["correspondence_weights"])
        old = saved["historical_coarse_scores"]
        if old.shape != base.shape or not torch.isfinite(old).all():
            raise ValueError("historical score shape/values differ")
        new_rank = rerank_shortlist(initial, top, base)
        old_rank = rerank_shortlist(initial, top, old)
        recall = full.gather(1, initial[:, :500]).sum(1) / full.sum(1).clamp_min(1)
        metrics = []
        for ranking in (old_rank, new_rank):
            hits = full.gather(1, ranking)
            empty = hits[:, :0]
            ap = masked_average_precision(
                torch.ones_like(hits), hits, empty, empty, full.sum(1)
            )
            metrics.append(float(ap.mean()))
        rows.append(
            {
                "epoch": saved["epoch"],
                "candidate_recall_500": float(recall.mean()),
                "historical_full_map": metrics[0],
                "full_map": metrics[1],
                "head_rank_changed_positions": int(
                    (new_rank[:, : top.shape[1]] != old_rank[:, : top.shape[1]]).sum()
                ),
                "top500_set_changes": 0,
                "tail_changes": int(
                    (new_rank[:, top.shape[1] :] != old_rank[:, top.shape[1] :]).sum()
                ),
                "reranker_input_base_equal": bool(
                    torch.equal(base, saved["reranker_base_scores"])
                )
                if "reranker_base_scores" in saved
                else None,
            }
        )
    new = max(
        rows, key=lambda r: (r["candidate_recall_500"], r["full_map"], -r["epoch"])
    )
    old = max(
        rows,
        key=lambda r: (
            r["candidate_recall_500"],
            r["historical_full_map"],
            -r["epoch"],
        ),
    )
    return {
        "format": FORMAT,
        "split": "val",
        "seed": manifest["seed"],
        "snapshot_sha256": manifest["snapshot_sha256"],
        "table": rows,
        "new_selected_epoch": new["epoch"],
        "historical_selected_epoch": old["epoch"],
        "interpretation": (
            "fixed epoch old/new comparisons; no claim of equal trained quality"
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(ROOT):
        raise ValueError("replay outputs must be outside the repository")
    manifest = json.loads(args.input.with_suffix(".json").read_text())
    if manifest.get("split") != "val" or manifest.get("format") != FORMAT:
        raise ValueError("a VAL manifest is required before opening tensor labels")
    if manifest.get("sha256") != sha256_file(args.input):
        raise ValueError("VAL archive SHA differs")
    archive = torch.load(args.input, map_location="cpu", weights_only=True)
    write_json(args.output, replay(archive, manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
