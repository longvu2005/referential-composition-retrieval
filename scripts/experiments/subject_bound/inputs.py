"""Replay the previous matching locks and derive the 4x4 ROI input."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from tqdm import tqdm

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.proposed.cache.scene import PATCH_HW, SceneCache, scene_regions
from rcr.proposed.ranking import rerank_topm


class Paths:
    def __init__(self, root, scratch, output):
        self.root, self.scratch, self.output = root, scratch, output
        self.identity = root / "rcr-siglip2-identity-pilot-20261205"
        self.siglip = root / "rcr-siglip2-pilot-20261205"
        self.science = root / "rcr-context-science-20261205"
        self.pilot = self.science / "pilot-input"
        self.old_scratch = scratch / self.identity.name
        self.raw = self.pilot / "cache/scene-siglip2"
        self.scene = self.siglip / "scene-roi-converted"
        self.detections = self.pilot / "cache/detections"
        self.crops = self.old_scratch / "crops"
        self.roi = scratch / output.name / "roi4.pt"
        self.extra = self.old_scratch / "expanded-input-stage/expanded-input"
        self.legacy = self.siglip / "legacy-source/source/src/rcr/proposed/nn"


def load(path):
    return torch.load(str(path), weights_only=True, map_location="cpu", mmap=True)


def read(path):
    return json.loads(path.read_text())


def import_pilot(paths):
    sys.path[:0] = [str(paths.identity), str(paths.siglip)]
    import pilot
    import expand

    return pilot, expand


def recipe_lock(paths):
    return paths.old_scratch / "expanded/results/lock.json"


def get_cohort(paths, run, exports, name):
    pilot, expand = exports
    blank = torch.full((int(run.cache.person_offsets[-1]),), -1, dtype=torch.long)
    cohort = pilot.Cohort("confirm" if name == "extra" else name, run.cache, blank)
    if name == "train":
        expand.set_rows(cohort, name, cohort.data)
    elif name == "extra":
        expand.set_rows(cohort, name, load_rcr_data(paths.extra / "final"))
    shared_root = paths.old_scratch if name == "confirm" else paths.old_scratch / "expanded"
    return cohort, shared_root


def check_crop(paths, detection, lock):
    path = paths.crops / "index.pt"
    index = load(path)
    if (sha256_file(path) != lock["crop_index_sha256"]
        or index["source_manifest_sha256"] != lock["source_crop_manifest_sha256"]
        or index["encoder"] != lock["model_and_revision"]
        or index["image_ids"] != detection.image_ids
        or index["detection_cache_id"] != detection.cache_id
        or not torch.equal(index["offsets"], detection.offsets)
        or not torch.equal(index["head_valid"], detection.head_valid)):
        raise ValueError("Archive crop index differs from the detection/encoder lock")
    return index


def audit_crop_shards(paths, index):
    intervals = []
    for spec in index["body_patch_shards"]:
        path = paths.crops / spec["path"]
        if sha256_file(path) != spec["sha256"]:
            raise ValueError(f"Changed body patch shard {path}")
        row = load(path)
        start, stop = spec["start"], spec["stop"]
        signature = row["signature"]
        patch = row["patches"]
        if (signature["start"] != start or signature["stop"] != stop
            or signature["detection_cache_id"] != index["detection_cache_id"]
            or signature["encoder"] != index["encoder"]
            or patch.shape != (stop - start, 4, 4, 768)
            or patch.dtype != torch.float16 or not torch.isfinite(patch).all()):
            raise ValueError(f"Invalid body patch shard {path}")
        intervals.append((start, stop))
    if (not intervals or intervals[0][0] != 0 or intervals[-1][1] != len(index["body"])
        or any(a[1] != b[0] for a, b in zip(intervals, intervals[1:]))):
        raise ValueError("Body patch shards do not cover every detection slot once")
    for view in ("body", "head"):
        value = index[view]
        if value.shape != (len(index["head_valid"]), 768) or value.dtype != torch.float16:
            raise ValueError(f"Invalid {view} global layout")
        valid = index["head_valid"] if view == "head" else torch.ones(len(value), dtype=torch.bool)
        if not torch.isfinite(value).all() or not (value[valid].float().norm(dim=-1) > 0).all():
            raise ValueError(f"Invalid {view} globals")
        if view == "head" and torch.count_nonzero(value[~valid]):
            raise ValueError("Absent heads contain nonzero values")


def prepare_roi(paths):
    started = perf_counter()
    lock = read(recipe_lock(paths))
    detection = DetectionCache(paths.detections)
    index = check_crop(paths, detection, lock)
    audit_crop_shards(paths, index)
    source = load(paths.raw / "index.pt")
    scene_cache = SceneCache(paths.scene, mmap_shards=True)
    scene_cache.validate_detections(detection)
    conversion = read(paths.scene / "conversion.json")
    source_sha = sha256_file(paths.raw / "index.pt")
    detection.validate_gallery(source["image_ids"])
    if (source["layout"] != "scene-v2" or source["format_version"] != 3
        or source["image_encoder"] != index["encoder"] or tuple(source["patch_hw"]) != PATCH_HW
        or scene_cache.cache_id != lock["scene_cache_id"]
        or conversion["archive_index_sha256"] != source_sha
        or conversion["archive_cache_id"] != source["cache_id"]
        or not torch.equal(scene_cache.load_global_features(slice(None)), source["global_features"])):
        raise ValueError("The raw and pooled scene caches disagree")
    provenance = {"crop_index_sha256": lock["crop_index_sha256"],
                  "crop_source_manifest_sha256": lock["source_crop_manifest_sha256"],
                  "raw_index_sha256": source_sha, "detection_cache_id": detection.cache_id,
                  "pooled_scene_cache_id": scene_cache.cache_id, "encoder": index["encoder"],
                  "roi_hw": [4, 4], "scene_hw": [8, 8], "sampling_ratio": 2,
                  "source_dtype": source["storage_dtype"], "roi_dtype": "float16"}
    if paths.roi.is_file():
        if load(paths.roi)["provenance"] != provenance:
            raise ValueError("Existing 4x4 ROI cache was derived from different inputs")
        return
    roi = torch.empty((len(index["body"]), 16, 768), dtype=torch.float16)
    mask = torch.zeros(roi.shape[:-1], dtype=torch.bool)
    for i, image in enumerate(tqdm(index["image_ids"], desc="16x16 patches to 4x4 ROI")):
        raw = load(paths.raw / "features" / f"{i}.pt")
        pooled = scene_cache._load_item(i)
        if (raw["image_id"] != image or raw["cache_id"] != source["cache_id"]
            or raw["scene"].shape != (256, 768)
            or not torch.equal(raw["global"], source["global_features"][i])):
            raise ValueError(f"Unexpected raw patch shard for {image}")
        geometry = detection.load_geometry(i)
        region = scene_regions(raw["scene"], geometry, roi_hw=(4, 4))
        for key in ("scene", "scene_mask", "boxes", "heads", "head_valid"):
            if not torch.equal(region[key].to(pooled[key].dtype), pooled[key]):
                raise ValueError(f"Re-derived {key} differs for {image}")
        start, stop = index["offsets"][i:i + 2].tolist()
        roi[start:stop], mask[start:stop] = region["roi"], region["roi_mask"]
    paths.roi.parent.mkdir(parents=True, exist_ok=True)
    save_torch({"provenance": provenance, "roi": roi, "mask": mask}, paths.roi)
    write_json(paths.output / "cache-verification.json", {
        **provenance, "roi_sha256": sha256_file(paths.roi),
        "roi_bytes": paths.roi.stat().st_size, "roi_valid_tokens": int(mask.sum()),
        "crop_shards": len(index["body_patch_shards"]), "body_crops": len(index["body"]),
        "valid_heads": int(index["head_valid"].sum()), "images": len(index["image_ids"]),
        "scene_geometry_comparisons": len(index["image_ids"]),
        "seconds": perf_counter() - started, "runtime": numerical_runtime(torch.device("cpu")),
    })


def make_record(cohort, order, base, coordinates, parts, components):
    rows = {}
    for i, (qid, targets, values) in enumerate(zip(cohort.ids, coordinates, parts, strict=True)):
        assignment, coverage, membership, reference = values
        rows[qid] = {"assignment": assignment.to(torch.int16), "coverage": coverage,
                     "membership": membership, "query_index": reference,
                     "local_indices": targets.to(torch.int32),
                     "targets": cohort.gallery_indices[targets].to(torch.int32),
                     "coarse": base[i].clone()}
    return {**cohort.record, "fingerprint": cohort.fingerprint, "coarse_rankings": order,
            "coarse_topm": order[:, :500].contiguous(), "base": base, "components": components,
            "rows": rows, "context_off_rankings": rerank_topm(order, order[:, :500], base)}


def freeze_d(paths, name, seed):
    started = perf_counter()
    pilot, expand = import_pilot(paths)
    run = pilot.Experiment(paths.old_scratch)
    cohort, source = get_cohort(paths, run, (pilot, expand), name)
    lock_path = recipe_lock(paths)
    lock = read(lock_path)
    recipe = lock["settings"][str(seed)]["D"]
    fingerprint_key = "confirm" if name == "extra" else name
    expected_fingerprint = (
        read(paths.old_scratch / "results/lock.json")["fingerprints"]["confirm"]
        if name == "confirm" else lock["fingerprints"][fingerprint_key]
    )
    if cohort.fingerprint != expected_fingerprint:
        raise ValueError("Unexpected D replay cohort/export")
    projection_path = paths.old_scratch / "results/projections.pt"
    for path in (projection_path, paths.identity / "pilot.py", paths.siglip / "source.tar.gz"):
        if sha256_file(path) != lock["sha256"][path.name]:
            raise ValueError(f"Locked pilot source or weights changed: {path}")
    if sha256_file(paths.siglip / pilot.RUNS[seed] / "best.pt") != lock["grounding_checkpoint_sha256"][str(seed)]:
        raise ValueError("Grounding checkpoint differs from the baseline lock")
    index = check_crop(paths, run.detection, lock)
    shared_path = source / f"base-{name}-{seed}.pt"
    shared = load(shared_path)
    if shared["fingerprint"] != cohort.fingerprint or shared["sample_ids"] != cohort.ids:
        raise ValueError("Frozen grounding rows have a different cohort or order")
    projection = load(projection_path)[f"{seed}/{recipe['round']}"]["weights"]
    features = pilot.crop_representation(index, projection)
    # Only the archived cosine/solver path participates in prediction. The
    # prior Affinity implementation also has an audit, so supply empty IDs.
    labels = torch.full((len(index["body"]),), -1, dtype=torch.long)
    annotated = cohort.rows
    cohort.rows = [{**sample, "subjects": [{"identity_ids": []} for _ in sample["subjects"]]}
                   for sample in cohort.public]
    affinity = pilot.Affinity(run, cohort, shared, features, labels, {})
    cohort.rows = annotated
    order = pilot.coarse_order(affinity, "D", recipe["round"])
    candidates, parts, similarities = [], [], []
    for i, top in enumerate(order[:, :500]):
        seed_image = cohort.positions[annotated[i]["target_image_id"]]
        # The reviewed image is separately addressable for text supervision and
        # intervention. It never enters or changes the retrieval shortlist.
        assignment, coverage, similarity, _ = affinity.solve(i, top, recipe["threshold"])
        values = top
        if seed_image not in top:
            extra = torch.tensor([seed_image])
            extra_assignment, extra_coverage, _, _ = affinity.solve(i, extra, recipe["threshold"])
            assignment = torch.cat((assignment, extra_assignment))
            coverage = torch.cat((coverage, extra_coverage))
            values = torch.cat((top, extra))
        candidates.append(values)
        similarities.append(similarity[:500])
        parts.append((assignment, coverage, shared["memberships"][i], shared["reference_indices"][i]))
    top = order[:, :500]
    prompt = pilot.ROUNDS[recipe["round"]][-2]
    matrix = torch.stack((affinity.coarse.gather(1, top), shared[prompt].gather(1, top),
                          torch.stack([p[1][:500] for p in parts]),
                          pilot.zscore(torch.stack(similarities))), -1)
    base = pilot.scores(matrix, recipe["weights"])
    artifact = make_record(cohort, order, base, candidates, parts, matrix)
    native_path = (paths.old_scratch / "expanded/prompts" if name == "extra" else paths.siglip) / f"prompts-{name}.pt"
    native = load(native_path)
    if sha256_file(native_path) != shared["prompt_sha256"]:
        raise ValueError("Native image/text cosine prompts differ from the archive")
    by_id = {key: i for i, key in enumerate(native["sample_ids"])}
    embeddings = F.normalize(native["vectors"][[by_id[key] for key in cohort.ids], 0].float().cuda(), dim=-1)
    images = F.normalize(run.scene["global_features"][cohort.gallery_indices].float().cuda(), dim=-1)
    artifact["native_cosine"] = (embeddings @ images.T).cpu().gather(1, top)
    artifact["no_cosine_order"] = affinity.coarse.argsort(descending=True, stable=True)[:, :-1]
    artifact["identity_only_same_shortlist"] = pilot.scores(matrix, [recipe["weights"][0], 0., *recipe["weights"][2:]])
    report = cohort.evaluate(order, artifact["context_off_rankings"])
    replay = {"checked": "none (expanded recipe applied to original diagnostic CONFIRM)"}
    if name == "extra":
        expected = load(paths.old_scratch / "expanded/results/rankings.pt")
        original = expected["rankings"][str(seed)]["D"]
        if (expected["sample_ids"] != cohort.ids or expected["gallery_ids"] != cohort.gallery
            or not torch.equal(order, original["coarse"])
            or not torch.equal(artifact["context_off_rankings"], original["ranks"])):
            raise ValueError("Expanded VAL D rankings did not replay exactly")
        replay = {"checked": "every coarse/final rank", "sha256": sha256_file(paths.old_scratch / "expanded/results/rankings.pt")}
    elif name == "dev":
        if pilot.summarize(report) != recipe["retrieval"]:
            raise ValueError("DEV D official evaluator metrics did not replay exactly")
        replay = {"checked": "all locked DEV evaluator selection metrics"}
    artifact["provenance"] = {
        "family": "D", "seed": seed, "cohort": name, "recipe": recipe,
        "lock_sha256": sha256_file(lock_path), "projection_sha256": sha256_file(projection_path),
        "grounding_sha256": lock["grounding_checkpoint_sha256"][str(seed)],
        "shared_sha256": sha256_file(shared_path), "crop_index_sha256": lock["crop_index_sha256"],
        "scene_cache_id": run.cache.scene_cache_id, "detection_cache_id": run.cache.detection_cache_id,
        "evaluator_sha256": sha256_file(Path(__file__).resolve().parents[3] / "src/rcr/evaluation/evaluate.py"),
    }
    out = paths.output / f"D-{seed}-{name}"
    out.mkdir(parents=True, exist_ok=True)
    artifact_path = out / "frozen_candidates.pt"
    save_torch(artifact, artifact_path)
    write_json(out / "base.json", {
        **artifact["provenance"], "replay": replay, "seconds": perf_counter() - started,
        "frozen_candidates_sha256": sha256_file(artifact_path),
        "metrics": {k: value for k, value in report.items() if k != "per_query"},
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["roi", "freeze"])
    ap.add_argument("--root", type=Path, default=Path("/workspace/runs"))
    ap.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cohorts", nargs="+", choices=["train", "dev", "confirm", "extra"], default=["train", "dev"])
    ap.add_argument("--seeds", nargs="+", type=int, choices=[0, 21], default=[0, 21])
    args = ap.parse_args()
    paths = Paths(args.root, args.scratch, args.output.resolve())
    paths.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    configure_determinism()
    if args.stage == "roi":
        prepare_roi(paths)
    else:
        for name in args.cohorts:
            for seed in args.seeds:
                out = paths.output / f"D-{seed}-{name}"
                if not (out / "base.json").is_file():
                    freeze_d(paths, name, seed)


if __name__ == "__main__":
    main()
