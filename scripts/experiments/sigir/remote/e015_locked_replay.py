"""Reproduce locked E010 scores and replace its padded binding control."""

import argparse
import json
from pathlib import Path

import e010_sets_full as archived
import e011_binding_control as control
import numpy as np
import torch

from rcr.common.config import load_config
from rcr.common.data import load_rcr_data, split_inputs
from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism
from rcr.proposed.cache.build import cache_paths
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.retrieve import load_checkpoint
from scripts.experiments.context_reasoner.diagnose import load_artifact

COLUMNS = (0, 1, 2)
SEEDS = (0, 7, 21)
D_SEEDS = (0, 21)


def identity_metrics(pack, scores):
    order = scores.argsort(dim=1, descending=True, stable=True)
    hit = pack["same"].gather(1, order)
    tail = pack["tail_same"]
    count = hit.sum(1) + tail.sum(1)
    ap = control.evaluation.masked_ap(
        torch.ones_like(hit), hit, torch.ones_like(tail), tail, count
    )
    return {"id_ap": ap, **{f"id_r{k}": hit[:, :k].any(1).numpy() for k in (1, 5, 10)}}


def read_val(args, packs):
    config = load_config(args.config)
    config["split"] = "val"
    config["runtime"] = {"device": "cuda", "deterministic": True}
    for key in (
        "final_dir",
        "detection_cache",
        "crop_cache",
        "scene_cache",
        "native_text_cache",
    ):
        config["data"][key] = str(getattr(args, key))
    cache_paths(config)
    data = load_rcr_data(args.final_dir)
    cache = GalleryCache(**gallery_cache_options(config))
    cache.validate_gallery(data.gallery_ids)
    public = {row["sample_id"]: row for row in split_inputs(data, "val")}
    views = torch.load(args.plan / "views.pt", map_location="cpu", weights_only=True)[
        "vectors"
    ]
    text_index = json.loads((args.plan / "query-text-index.json").read_text())
    for seed, path, pack in zip(D_SEEDS, args.checkpoints, packs, strict=True):
        checkpoint, _ = load_checkpoint(path)
        model = RCRModel.from_checkpoint(checkpoint, archived.DEV)
        reader = archived.Reader(cache, model, views, text_index)
        output, _, _ = load_artifact(args.val_archive / f"val-{seed}.pt", data)
        if not torch.equal(output["base_scores"].float(), pack["base_d"]):
            raise ValueError("The VAL score pack differs from the archived shortlist")
        gallery = torch.tensor([cache.by_id[g] for g in output["gallery_ids"]])
        sample_ids = output["sample_ids"]
        inputs = {key: [] for key in ("pairs", "valid", "reference", "image")}
        for start in range(0, len(sample_ids), 200):
            batch = slice(start, start + 200)
            rows = [public[q] for q in sample_ids[batch]]
            shortlist = {
                k: output[k][batch]
                for k in ("coarse_topm", "components", "membership", "matched_indices")
            }
            for key, value in zip(
                inputs, reader.read(shortlist, rows, gallery), strict=True
            ):
                inputs[key].append(value)
        del reader, model
        print(f"Rebuilt the frozen shortlist inputs for D seed {seed}", flush=True)
        yield (
            {**{k: torch.cat(v) for k, v in inputs.items()}, "base": pack["base_d"]},
            output["provenance"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "final-dir",
        "detection-cache",
        "crop-cache",
        "scene-cache",
        "native-text-cache",
        "plan",
        "packs",
        "val-archive",
        "saved-models",
        "archived-report",
        "output",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    packs = control.evaluation.load(args.packs, "val")
    saved = torch.load(args.saved_models, map_location="cpu", weights_only=True)
    old = json.loads(args.archived_report.read_text())
    locked = next(k for k in old["arms"] if k.startswith("LOCKED:"))
    pair = [s.to(archived.DEV) for s in saved["pair_stats"][str(COLUMNS)]]
    image = [s.to(archived.DEV) for s in saved["image_stats"]]
    measurements, provenance, sham_delta = {}, [], 0.0
    identity = {key: [] for key in ("D+A4+Single cache", "E010")}
    for pack, (run, audit) in zip(packs, read_val(args, packs), strict=True):
        provenance.append(audit)
        identity["D+A4+Single cache"].append(
            identity_metrics(pack, pack["base_locked"])
        )
        for seed in SEEDS:
            model = control.person_fit.SetConjunction(COLUMNS, 5).to(archived.DEV)
            model.load_state_dict(saved["models"][f"{locked} seed {seed}"])
            model.eval()
            scores = control.score_interventions(
                model,
                run,
                torch.ones(len(run["base"]), dtype=torch.bool),
                (pair, image),
                archived.DEV,
            )
            sham_delta = max(
                sham_delta, float((scores["sham"] - scores["bound"]).abs().max())
            )
            identity["E010"].append(identity_metrics(pack, scores["bound"]))
            for name, score in scores.items():
                measurements.setdefault(name, []).append(
                    control.evaluation.metrics(pack, score)
                )

    values = {
        name: {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
        for name, rows in measurements.items()
    }
    rotations = [values.pop(f"valid_{seed}") for seed in control.PERMUTATION_SEEDS]
    values["valid_people_only"] = {
        k: np.mean([r[k] for r in rotations], axis=0) for k in rotations[0]
    }
    cases, albums = packs[0]["cases"], packs[0]["albums"]
    metrics = {
        name: control.evaluation.summarize(rows, cases) for name, rows in values.items()
    }
    for current, previous in (
        ("bound", "val"),
        ("legacy_padding", "val, condition exchanged between people"),
    ):
        for key in ("full_map", "same_id_ap", "id_r1", *control.evaluation.CASES):
            if abs(metrics[current][key] - old["arms"][locked][previous][key]) > 0.0011:
                raise ValueError(f"Failed E010 replay parity for {current} {key}")
    if sham_delta > 1e-5:
        raise ValueError("Whole-person permutation changed the score")

    effects = {}
    for name in ("valid_people_only", "legacy_padding", "sham"):
        effects[name] = {}
        for group, mask in {
            "all": np.ones(len(cases), dtype=bool),
            **{c: cases == c for c in control.evaluation.CASES},
        }.items():
            effects[name][group] = {
                key: control.evaluation.paired_ci(
                    (values["bound"][key] - values[name][key])[mask], albums[mask]
                )
                for key in ("full_ap", "same_id_ap", "id_r1")
            }
    report = {
        "fit_seeds": SEEDS,
        "D_seeds": D_SEEDS,
        "permutation_seeds": control.PERMUTATION_SEEDS,
        "sham_max_abs_score_delta": sham_delta,
        "metrics": metrics,
        "bound_minus_control_pp": effects,
        "E010_model_sha256": sha256_file(args.saved_models),
        "E010_report_sha256": sha256_file(args.archived_report),
        "archives": provenance,
        "identity_retrieval": {
            name: {
                key: round(100 * float(np.mean([r[key] for r in rows])), 3)
                for key in rows[0]
            }
            for name, rows in identity.items()
        },
        "replay_source_sha256": sha256_file(Path(__file__)),
    }
    control.write_report(args.output, report)
    print(json.dumps(effects["valid_people_only"]), flush=True)


if __name__ == "__main__":
    main()
