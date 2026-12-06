"""Verify saved rankings, archive controls, feature provenance and review cells."""

import argparse
import csv

import numpy as np
import torch
from audit_ladder import FAMILIES, RUNS, Archive, arguments, first_failure
from audit_review import cells
from cohorts import load_cohort
from inputs import audit_crop_shards, load, read
from ladder_ranking import COHORTS
from prepare_unary import NAMES, SEEDS

from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.evaluation.evaluate import evaluate_retrieval_output, selection_metrics
from rcr.proposed.ranking import rerank_topm


def check_ranking(path, fixed):
    result = load(path)
    for key in ("sample_ids", "gallery_ids", "fingerprint"):
        assert result[key] == fixed[key]
    assert torch.equal(result["coarse_topm"], fixed["coarse_topm"])
    assert torch.equal(result["coarse_tail"], fixed["coarse_rankings"][:, 500:])
    assert torch.equal(result["top500"]["N0"], fixed["context_off_rankings"][:, :500])
    assert torch.equal(result["base"], fixed["base"])
    for key, score in result["scores"].items():
        score_chunks = torch.cat(score.split(83, dim=1), dim=1)
        computed = rerank_topm(
            fixed["coarse_rankings"], fixed["coarse_topm"], score_chunks
        )
        assert torch.equal(result["top500"][key], computed[:, :500])
        assert torch.equal(result["coarse_tail"], computed[:, 500:])
    return {"sha256": sha256_file(path), "reconstructed": len(result["scores"])}


def archive_controls(archive, fixed, family, name, seed, data, rows, split):
    base, top = fixed["base"], fixed["coarse_topm"]
    coverage = torch.stack(
        [fixed["rows"][qid]["coverage"][:500] for qid in fixed["sample_ids"]]
    )
    verified = {}
    for arm in ("E2", "E4"):
        folder = archive.prior / f"{family}-{arm}-{seed}"
        ranks = load(folder / f"{name}-rankings.pt")
        meta = read(folder / f"{name}-metrics.json")
        assert ranks["checkpoint_sha256"] == sha256_file(folder / "checkpoint.pt")
        assert ranks["checkpoint_sha256"] == meta["checkpoint_sha256"]
        assert ranks["frozen_sha256"] == meta["fixed_sha256"]
        assert all(ranks[k] == fixed[k] for k in ("sample_ids", "gallery_ids"))
        assert torch.equal(ranks["base"], base) and torch.equal(
            ranks["coarse_topm"], top
        )
        assert torch.equal(ranks["coverage"], coverage)
        rebuilt = rerank_topm(fixed["coarse_rankings"], top, ranks["final"])
        assert torch.equal(rebuilt, ranks["rankings"])
        scored = evaluate_retrieval_output(
            data, rows, {**fixed, "rankings": rebuilt}, split=split
        )
        assert scored["overall"] == meta["metrics"]["overall"]
        assert scored["by_case"] == meta["metrics"]["by_case"]
        verified[arm] = {
            **selection_metrics(scored),
            "checkpoint_sha256": ranks["checkpoint_sha256"],
            "lambda": meta["weight"],
            "cohort": len(rows),
            "historical_training": True,
        }
    return verified


def review(directory):
    tasks = list(iter_jsonl(directory / "queue.jsonl"))
    with (directory / "review-template.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        csv_rows = list(csv.DictReader(handle))
    fresh = list(cells(tasks))
    assert len(csv_rows) == len(fresh) and len({r["cell_id"] for r in fresh}) == len(
        fresh
    )
    for row, model in zip(csv_rows, fresh, strict=True):
        assert not row["label"] and all(row[k] == str(v) for k, v in model.items())
    page = (directory / "review.html").read_text()
    for task in tasks:
        for view in (task["reference"], *task["targets"]):
            assert (directory / view["preview"]).is_file() and view["preview"] in page
    assert all(f'data-cell="{r["cell_id"]}"' in page for r in fresh)
    return {
        "tasks": len(tasks),
        "pending": len(fresh),
        "queue_sha256": sha256_file(directory / "queue.jsonl"),
    }


def main():
    args = arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    torch.set_num_threads(2)
    archive = Archive(args)
    audit_crop_shards(archive, archive.crop)
    output = args.output
    artifacts, masks, controls = {}, {}, {}
    for name in NAMES:
        data, rows, split = load_cohort(archive.pilot, archive.extra, name)
        for family in FAMILIES:
            for seed in SEEDS:
                key = f"{family}/{name}/{seed}"
                file = output / f"evidence-{family}-{name}-{seed}.npz"
                with np.load(file) as saved:
                    assert np.array_equal(
                        first_failure(torch.from_numpy(saved["flags"])).numpy(),
                        saved["first"],
                    )
                    assert np.isfinite(saved["H"]).all()
                    assert not (saved["correct_complete"] & ~saved["complete"]).any()
                    masks[key] = {
                        "shape": list(saved["first"].shape),
                        "sha256": sha256_file(file),
                    }
                if name not in COHORTS:
                    continue
                fixed, _ = archive.fixed(family, name, seed)
                artifacts[key] = check_ranking(
                    output / "rankings" / f"{family}-{name}-{seed}.pt", fixed
                )
                controls[key] = archive_controls(
                    archive, fixed, family, name, seed, data, rows, split
                )
                if family == "D" and name == "dev":
                    artifacts[f"grounding-trial/{seed}"] = check_ranking(
                        output / "rankings" / f"grounding-trial-dev-{seed}.pt", fixed
                    )
    write_json(output / "historical-E2-E4.json", controls)
    write_json(
        output / "verification.json",
        {
            "rankings": artifacts,
            "masks": masks,
            "review": review(output / "annotations"),
            "validated_crop_shards": len(archive.crop["body_patch_shards"]),
            "frozen_checkpoint_sha256": {
                str(s): sha256_file(archive.siglip / RUNS[s] / "best.pt") for s in SEEDS
            },
            "locked_projections_sha256": archive.hashes["projections.pt"],
        },
    )
    print("Verified frozen backbones, assignment masks, rankings and review cells")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
