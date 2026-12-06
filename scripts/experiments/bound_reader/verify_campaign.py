"""Check published artifact identity, archive replay and stable ranking end to end."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from inputs import load, read
from prepare_unary import NAMES, SEEDS, album, album_components
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.proposed.ranking import rerank_topm

from summarize_unary import ARMS, fused, ranking_inputs


def baseline_identity(root, prior, output):
    identity = root / "runs/rcr-siglip2-identity-pilot-20261205"
    fafa_lock = root / "runs/rcr-siglip2-pilot-20261205/locked-confirmation.json"
    d_lock = identity / "expanded-results/lock.json"
    projection = identity / "results/projections.pt"
    crop = identity / "crop-cache/index.pt"
    cache = prior / "remote/cache-verification.json"
    contract = read(d_lock)
    artifact = read(output / "p0-provenance.json")
    source = {"D_lock": sha256_file(d_lock), "D_projection": sha256_file(projection),
              "crop_index": sha256_file(crop), "FAFA_archive_lock": sha256_file(fafa_lock),
              "prior_cache_verification": sha256_file(cache),
              "published_pairs": artifact["verified_label_ledger"]["published_sha256"]}
    assert source["D_projection"] == contract["sha256"]["projections.pt"]
    assert source["crop_index"] == contract["crop_index_sha256"] == read(cache)["crop_index_sha256"]
    assert source["FAFA_archive_lock"] == "a004f787bb0d81bb15c4d83653d32c526f3c20b317e1a9cb17a518cefdbee3b1"
    frozen = {}
    for name in NAMES:
        for seed in SEEDS:
            path = prior / "remote" / f"D-{seed}-{name}" / "frozen_candidates.pt"
            state = artifact["cohorts"][name]["frozen"][str(seed)]
            assert state["frozen_sha256"] == sha256_file(path)
            p = state["archive_provenance"]
            assert p["lock_sha256"] == source["D_lock"] and p["projection_sha256"] == source["D_projection"]
            assert p["grounding_sha256"] == contract["grounding_checkpoint_sha256"][str(seed)]
            assert p["detection_cache_id"] == contract["detection_cache_id"]
            assert p["scene_cache_id"] == contract["scene_cache_id"]
            assert p["recipe"] == contract["settings"][str(seed)]["D"]
            frozen[f"{name}/{seed}"] = state["frozen_sha256"]
    return {"source_hashes": source, "grounding_hashes": contract["grounding_checkpoint_sha256"], "frozen_hashes": frozen}


def rankings(args):
    result = {}
    selection = read(args.output / "p1-dev-selection.json")
    for name in ("dev", "confirm", "extra"):
        for seed in SEEDS:
            path = args.output / f"ranking-{name}-{seed}.pt"
            saved = load(path)
            fixed, native, coverage = ranking_inputs(args, name, seed)
            assert saved["dev_selection_sha256"] == sha256_file(args.output / "p1-dev-selection.json")
            for key in ("sample_ids", "gallery_ids"):
                assert saved[key] == fixed[key]
            assert torch.equal(saved["coarse_tail"], fixed["coarse_rankings"][:, 500:])
            assert torch.equal(coverage, saved["coverage"]) and torch.equal(native["use"], saved["support"])
            assert torch.equal(saved["base"], fixed["base"])
            assert torch.equal(saved["top500"]["matched/N0"], fixed["context_off_rankings"][:, :500])
            file = args.gpu / f"native-{name}-{seed}.npz"
            with np.load(file) as matrix:
                use, values = matrix["supported"], matrix["matrix"]
                assert (values[~use] == 0).all() and np.isfinite(values).all()
                assert not np.any(matrix["slots"][~use] != -1)
            identical = []
            for key, score in saved["scores_by_mode"].items():
                mode, arm = key.split("/")
                lam = (0.12 if mode == "matched" else selection["weights"][arm]) if arm != "N0" else 0.
                calibration = selection["calibration"][str(seed)]
                actual = fused(fixed, native, coverage, arm, calibration, lam)
                assert torch.equal(actual, score)
                assert torch.equal(actual[~native["use"]], fixed["base"][~native["use"]])
                actual_ranks = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], actual)
                assert torch.equal(saved["top500"][key], actual_ranks[:, :500])
                for chunk_size in (17, 83):
                    parts = [torch.arange(first, min(first + chunk_size, 500)) for first in range(0, 500, chunk_size)]
                    chunks = [fused({"base": fixed["base"][:, pos]}, {"h": native["h"][:, :, pos],
                                    "use": native["use"][:, pos]}, coverage[:, pos], arm, calibration, lam)
                              for pos in parts]
                    reconstructed = rerank_topm(fixed["coarse_rankings"], fixed["coarse_topm"], torch.cat(chunks, 1))
                    assert torch.equal(reconstructed, actual_ranks)
                identical.append(key)
            result[f"{name}/{seed}"] = {"ranking_sha256": sha256_file(path), "exact_replay": identical,
                                        "candidate_chunk_sizes": [17, 83, 500], "queries": len(saved["sample_ids"])}
    return result


def archive(args):
    raw = read(args.gpu / "archive-binding.json")["rows"]
    results = {}
    for name in ("dev", "confirm", "extra"):
        for seed in SEEDS:
            for arm in ("E2", "E4"):
                checkpoint = f"D-{arm}-{seed}"
                expected = read(args.prior / "remote" / checkpoint / f"{name}-metrics.json")["binding"]["per_pair"]
                seen = {r["sample_id"]: r["original"][0] - r["original"][1] for r in raw[f"{name}/{checkpoint}"]}
                maximum = max(abs(seen[r["sample_id"]] - r["margin"]) for r in expected)
                assert maximum <= 1e-6
                results[f"{name}/{checkpoint}"] = {"old_verified_margins": len(expected), "max_abs_delta": maximum}
    return results


def canonical_components(canonical, output):
    ids = {name: set((canonical / f"splits/{name}.txt").read_text().splitlines()) for name in ("train", "val")}
    cohort = read(output / "p0-inputs.json")
    opened = {qid for name in ("dev", "confirm", "extra") for qid in cohort[name]["rows"]}
    rows = [row for row in iter_jsonl(canonical / "samples.jsonl") if row["sample_id"] in ids["train"] | ids["val"]]
    keys = album_components(rows)
    source = {r["sample_id"]: keys[album(r["query_image_id"])] for r in rows}
    val = {source[qid] for qid in ids["val"]}
    used = {source[qid] for qid in opened}
    train = {source[qid] for qid in ids["train"]}
    return {"scope": "Full TRAIN and VAL metadata, for independent provenance sensitivity. No additional scores.",
            "canonical_train_components": len(train), "canonical_val_components": len(val),
            "train_val_overlap_components": len(train & val),
            "opened_val_components": len(used),
            "other_val_queries_in_components_outside_opened_val": sum(source[qid] not in used for qid in ids["val"] - opened),
            "cohort_counts_under_full_graph": {name: len({source[qid] for qid in c["rows"]}) for name, c in cohort.items()},
            "note": "Earlier full-VAL selection prohibits calling these components new independent confirmation."}


def queue(output):
    directory = output / "annotations"
    rows = list(iter_jsonl(directory / "queue.jsonl"))
    pending_cells = 0
    for row in rows:
        assert row["status"] == "pending"
        for x in [row["reference"], *row["targets"]]:
            assert (directory / x["preview"]).is_file()
        pending_cells += sum(value is None for variant in row["outcomes"] for value in variant)
    with (directory / "review-template.csv").open() as handle:
        pending = list(csv.DictReader(handle))
    assert len(pending) == pending_cells and all(not r["label"] for r in pending)
    return {"tasks": len(rows), "pending": pending_cells, "thumbnails_verified": True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "output", "gpu", "canonical"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    baseline = baseline_identity(args.root, args.prior, args.output)
    validation = {"baseline": baseline, "rankings": rankings(args), "archive_binding": archive(args),
                  "canonical_album_graph": canonical_components(args.canonical, args.output),
                  "annotation_queue": queue(args.output)}
    write_json(args.output / "verification.json", validation)
    print("Exact baseline/rankings, archive margins, label queue and provenance checks passed", flush=True)


if __name__ == "__main__":
    main()
