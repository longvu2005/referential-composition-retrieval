"""Freeze, read and evaluate the cache-compatible D+A4+Single experiment."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from rcr.common.data import load_rcr_data, split_image_ids, split_inputs, split_samples
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.evaluation.provenance import benchmark_metadata
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.cache.scene import SceneCache
from rcr.proposed.nn.encoders import prepare_native_text_cache
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.replay import replay_rankings
from rcr.proposed.scores import final_scores
from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_reasoner.diagnose import label_sets, measure, summarize
from scripts.experiments.research_base.single import (
    NativeReadings,
    query_prompt,
    read_shortlist,
    single_delta,
)

MAIN = "D+A4+Single (cache)"
TEXT_NAMES = ("single-texts.json", "single-text-vectors.pt")
DEPENDENCIES = (
    "src/rcr/common/detection.py",
    "src/rcr/evaluation/metrics.py",
    "src/rcr/evaluation/provenance.py",
    "src/rcr/proposed/cache/crops.py",
    "src/rcr/proposed/cache/scene.py",
    "src/rcr/proposed/nn/encoders.py",
    "src/rcr/proposed/ranking.py",
    "src/rcr/proposed/replay.py",
    "src/rcr/proposed/scores.py",
    "scripts/experiments/context_general/build_plan_all.py",
    "scripts/experiments/context_reasoner/diagnose.py",
)


def freeze(args):
    from scripts.experiments.research_base.replay_single import historical_recipe

    historical = RUN / "unified-lock.json"
    old_lock = json.loads(historical.read_text())
    recipe = historical_recipe()
    head = RUN / "heads" / f"{recipe['single']}.pt"
    head_hash = sha256_file(head)
    if head_hash != old_lock["evidence_sha256"][str(head.relative_to(RUN.parents[1]))]:
        raise ValueError("the archived Single head changed")
    state = torch.load(head, weights_only=True)["head"]
    weights = state["scale"] * state["weights"]
    records = {}
    for path in args.baselines:
        out = torch.load(str(path), weights_only=True, mmap=True, map_location="cpu")[
            "output"
        ]
        provenance = out["provenance"]
        if provenance["split"] != "val":
            raise ValueError("only archived DEV and canonical VAL may enter this run")
        records[path.stem] = {
            "sha256": sha256_file(path),
            "split_sha256": provenance["split_sha256"],
            "query_ids_sha256": provenance["sample_ids_sha256"],
            "ordered_gallery_sha256": provenance["gallery_ids_sha256"],
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "frozen_retrieval_source_sha256": provenance["source_sha256"],
            "cache_sha256": provenance["caches"]["index_sha256"],
            "queries": len(out["sample_ids"]),
            "gallery": len(out["gallery_ids"]),
            "effective_D+A4": out["score_config"],
        }
    result = {
        "research_only": True,
        "primary_arm": MAIN,
        "single": {
            **recipe,
            "body_weight": float(weights[:3].sum()),
            "scene_weight": float(weights[3]),
            "counterfactual_people": "all other valid detections",
        },
        "historical_single_sha256": head_hash,
        "historical_lock_sha256": sha256_file(historical),
        "historical_text_sha256": {p: sha256_file(PLAN / p) for p in TEXT_NAMES},
        "baselines": records,
        "source_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_sha256": {
            p.name: sha256_file(p)
            for p in sorted(Path(__file__).parent.glob("*.py"))
            if not p.name.startswith(".")
        },
        "dependency_sha256": {path: sha256_file(Path(path)) for path in DEPENDENCIES},
        "evaluator_sha256": sha256_file(Path("src/rcr/evaluation/evaluate.py")),
        "test_evaluations": 0,
    }
    write_json(args.output, result)


def load_base(path, data, lock):
    expected = lock["baselines"][path.stem]
    if sha256_file(path) != expected["sha256"]:
        raise ValueError(f"frozen shortlist or D+A4 artifact changed: {path}")
    bundle = torch.load(str(path), weights_only=True, mmap=True, map_location="cpu")
    output = bundle["output"]
    provenance = output["provenance"]
    split = provenance["split"]
    if split != "val" or any(
        provenance[k] != v for k, v in benchmark_metadata(data, split, output).items()
    ):
        raise ValueError("export, query IDs or ordered gallery differ from D+A4")
    return output, bundle["metrics"]


def resolved_prompts(output, public):
    return {
        t
        for query, owner in zip(public, output["membership"], strict=True)
        if (t := query_prompt(query, int(owner[0].gt(0).sum())))
    }


def texts_for(args, requested, lock, device):
    legacy_paths = [args.legacy_text / p for p in TEXT_NAMES]
    if any(
        sha256_file(p) != lock["historical_text_sha256"][p.name] for p in legacy_paths
    ):
        raise ValueError("the historical Single text vectors changed")
    old_texts = json.loads(legacy_paths[0].read_text())
    old_vectors = torch.load(legacy_paths[1], weights_only=True)["vectors"]
    texts = {
        t: v for t, v in zip(old_texts, old_vectors, strict=True) if t in requested
    }
    missing = sorted(requested - texts.keys())
    info = {
        "reused": len(texts),
        "encoded_or_reused_from_supplement": len(missing),
        "historical_file_sha256": lock["historical_text_sha256"],
    }
    if missing:
        root = args.output / "single-text"
        cache = prepare_native_text_cache(missing, root, device)
        texts.update(zip(missing, cache.get(missing), strict=True))
        info["supplement_sha256"] = sha256_file(root / "index.pt")
    if not texts:
        return {}, info
    vectors = F.normalize(torch.stack(list(texts.values())).float().to(device))
    return dict(zip(texts, vectors, strict=True)), info


def read(args):
    lock = json.loads(args.lock.read_text())
    data = load_rcr_data(args.data)
    det, crops, scene = (
        DetectionCache(args.detections),
        CropCache(args.crops),
        SceneCache(args.scene),
    )
    det.validate_gallery(data.gallery_ids)
    crops.validate_detections(det)
    scene.validate_detections(det)
    cache_hashes = {
        name: sha256_file(path / "index.pt")
        for name, path in (
            ("detection_cache", args.detections),
            ("crop_cache", args.crops),
            ("scene_cache", args.scene),
        )
    }
    coverage = {}
    for split in ("train", "val"):
        images = torch.tensor(
            [det.by_id[i] for i in split_image_ids(data, split)], dtype=torch.long
        )
        references = torch.tensor(
            sorted({det.by_id[q["query_image_id"]] for q in split_inputs(data, split)}),
            dtype=torch.long,
        )
        coverage[split] = {
            "queries": len(split_inputs(data, split)),
            "gallery": len(images),
            "crop_covered": int(crops.covered[images].sum()),
            "scene_global_covered": int(scene.available[images].sum()),
            "reference_ROI_declared": int(scene.roi_available[references].sum()),
            "reference_ROI_files": sum(
                (args.scene / "features" / f"{i}.pt").is_file()
                for i in references[scene.roi_available[references]].tolist()
            ),
            "unique_references": len(references),
        }
    scope = {q["sample_id"]: q for q in split_inputs(data, "val")}
    prepared, requested = [], set()
    for path in args.baselines:
        output, _ = load_base(path, data, lock)
        found = output["provenance"]["caches"]["index_sha256"]
        if any(value != found.get(name) for name, value in cache_hashes.items()):
            raise ValueError("Single cache differs from the D+A4 visual bank")
        public = [scope[qid] for qid in output["sample_ids"]]
        gallery = torch.tensor([det.by_id[im] for im in output["gallery_ids"]])
        crops.require(gallery)
        scene.require(gallery)
        requested.update(resolved_prompts(output, public))
        prepared.append((path, output, public, gallery))
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    texts, text_info = texts_for(args, requested, lock, device)
    for path, output, public, gallery in prepared:
        start = perf_counter()
        evidence, count = read_shortlist(
            output,
            public,
            gallery,
            crops.offsets,
            crops.body,
            scene.load_global_features(gallery),
            texts.__getitem__,
            device,
        )
        receipt = {
            "baseline_sha256": lock["baselines"][path.stem]["sha256"],
            "lock_sha256": sha256_file(args.lock),
            "sample_ids": output["sample_ids"],
            "cache_sha256": cache_hashes,
            "cache_coverage": coverage,
            "text": text_info,
            "counts": count,
            "runtime": numerical_runtime(device),
            "read_seconds": perf_counter() - start,
        }
        save_torch(
            {"evidence": evidence._asdict(), "receipt": receipt},
            args.output / f"{path.stem}.pt",
        )
        print(path.stem, count, flush=True)


def evaluate(args):
    lock = json.loads(args.lock.read_text())
    data = load_rcr_data(args.data)
    output, frozen = load_base(args.baseline, data, lock)
    payload = torch.load(args.readings, weights_only=True, map_location="cpu")
    record = payload["receipt"]
    if (
        record["baseline_sha256"] != lock["baselines"][args.baseline.stem]["sha256"]
        or record["lock_sha256"] != sha256_file(args.lock)
        or record["sample_ids"] != output["sample_ids"]
    ):
        raise ValueError("readings belong to a different shortlist or recipe")
    recipe = lock["single"]
    reads = NativeReadings(**payload["evidence"])
    labels = {row["sample_id"]: row for row in split_samples(data, "val")}
    samples = [labels[qid] for qid in output["sample_ids"]]
    pair_queries = torch.tensor([len(q["subjects"]) > 1 for q in samples])
    replay = replay_rankings(output)
    base = output["base_scores"]
    context_off = (
        base
        + output["score_config"]["recipe"]["identity_weight"] * output["confidence"]
    )
    disabled = final_scores(
        base,
        output["confidence"],
        torch.zeros_like(base),
        output["score_config"]["recipe"]["identity_weight"],
        0.0,
    )
    identity_rank = rerank_topm(
        output["coarse_rankings"], output["coarse_topm"], context_off
    )
    if not torch.equal(disabled, context_off):
        raise ValueError("disabled context changed the identity score")
    # FP32 recomputation on CPU can change a GPU tie. Benchmark ranking still
    # requires exact equality below using the original, verified GPU scores.
    if any(
        not 0.0 <= error <= 1e-5 for k, error in replay.items() if k.endswith("_abs")
    ):
        raise ValueError("CPU formula replay differs beyond FP32 tolerance")
    scores = {"D": base, "D+confidence": disabled, "D+A4": output["final_scores"]}
    for name, fallback, affine in (
        (MAIN, True, False),
        ("Cache without fallback", False, False),
        ("Cache body-only proxy", True, True),
    ):
        delta = single_delta(reads, recipe, fallback=fallback, affine_only=affine)
        if not torch.isfinite(delta).all() or delta[pair_queries].count_nonzero():
            raise ValueError("Single score leaked outside its support")
        scores[name] = output["final_scores"] + delta
    metrics, rankings = {}, {}
    relevant = label_sets(data, output, samples)
    for name, value in scores.items():
        order = rerank_topm(output["coarse_rankings"], output["coarse_topm"], value)
        if name == "D+A4" and not torch.equal(order, output["rankings"]):
            raise ValueError("disabling Single changed the D+A4 order")
        if name == "D+confidence" and not torch.equal(order, identity_rank):
            raise ValueError("disabling both readers changed the identity baseline")
        if name in scores.keys() - {"D", "D+confidence"} and not torch.equal(
            order[pair_queries], output["rankings"][pair_queries]
        ):
            raise ValueError("Single reordered a two-Subject query")
        results = measure(data, samples, {**output, "rankings": order}, relevant)
        if name == "D+A4" and {k: results[k] for k in ("overall", "by_case")} != {
            k: frozen[k] for k in ("overall", "by_case")
        }:
            raise ValueError("saved D+A4 evaluator metrics changed")
        metrics[name], rankings[name] = results, order
        print(name, summarize(results), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path, ranks_path = args.output / "metrics.json", args.output / "rankings.pt"
    write_json(metrics_path, metrics)
    save_torch(
        {
            "sample_ids": output["sample_ids"],
            "gallery_ids": output["gallery_ids"],
            "rankings": rankings,
        },
        ranks_path,
    )
    write_json(
        args.output / "run.json",
        {
            **record,
            "readings_sha256": sha256_file(args.readings),
            "rankings_sha256": sha256_file(ranks_path),
            "metrics_sha256": sha256_file(metrics_path),
            "evaluator_sha256": sha256_file(Path("src/rcr/evaluation/evaluate.py")),
            "no_context_baseline": "D+confidence",
            "D+A4_score_source": "frozen GPU scores",
            "D+A4_replay": replay,
            "two_subject_ranking_mismatches": 0,
            "test_evaluations": 0,
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    freeze_args = modes.add_parser("freeze")
    read_args = modes.add_parser("read")
    eval_args = modes.add_parser("evaluate")
    for mode in (freeze_args, read_args):
        mode.add_argument("--baselines", type=Path, required=True, nargs="+")
    for mode in (freeze_args, read_args, eval_args):
        mode.add_argument("--output", type=Path, required=True)
    for mode in (read_args, eval_args):
        for name in ("data", "lock"):
            mode.add_argument(f"--{name}", type=Path, required=True)
    for name in ("detections", "crops", "scene", "legacy-text"):
        read_args.add_argument(f"--{name}", type=Path, required=True)
    read_args.add_argument("--device", default="cuda")
    for name in ("baseline", "readings"):
        eval_args.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    configure_determinism()
    if args.mode != "freeze":
        lock = json.loads(args.lock.read_text())
        for name in ("run.py", "single.py"):
            if (
                sha256_file(Path(__file__).with_name(name))
                != lock["source_sha256"][name]
            ):
                raise ValueError(f"experiment source changed after recipe lock: {name}")
        if (
            sha256_file(Path("src/rcr/evaluation/evaluate.py"))
            != lock["evaluator_sha256"]
        ):
            raise ValueError("repository evaluator changed after recipe lock")
        for path, expected in lock["dependency_sha256"].items():
            if sha256_file(Path(path)) != expected:
                raise ValueError(
                    f"experiment dependency changed after recipe lock: {path}"
                )
    {"freeze": freeze, "read": read, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
