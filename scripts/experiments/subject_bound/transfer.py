"""Replay the strongest archived FAFA+Assigned FDA baseline and strict S0."""
import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import selection_metrics
from rcr.proposed import ranking
from rcr.proposed.nn.model import QueryEncoding

from inputs import Paths, get_cohort, import_pilot, load, make_record, read, recipe_lock


@torch.inference_mode()
def extra_fafa_assignment(model, cache, row, target, device):
    ref = row["query_index"]
    reference, reference_mask = cache.load_persons(torch.tensor([ref]))
    persons, target_mask = cache.load_persons(torch.tensor([target]))
    membership = row["membership"][None].to(device)
    subjects = torch.ones(membership.shape[:2], dtype=torch.bool, device=device)
    boxes = row["reference_boxes"][None].to(device)
    query = QueryEncoding(
        membership, model.encode_identity(reference.to(device).float()),
        membership, subjects, boxes, reference_mask.to(device),
    )
    result = model.match_target(query, model.encode_identity(persons.to(device).float()),
                                None, target_mask.to(device))
    return result.indices_cpu, result.coverage.cpu()


def freeze_fafa(paths, name, seed, pilot, expand, assigned):
    started = perf_counter()
    d = pilot.Experiment(paths.old_scratch)
    cohort, root = get_cohort(paths, d, (pilot, expand), name)
    archive_lock_path = paths.siglip / "locked-confirmation.json"
    lock = read(archive_lock_path)
    run_name = pilot.RUNS[seed]
    archive_recipe = lock["seeds"][run_name]
    recipe = archive_recipe["recipe"]
    checkpoint = paths.siglip / run_name / "best.pt"
    if (archive_recipe["checkpoint_sha256"] != sha256_file(checkpoint)
        or lock["script_sha256"] != sha256_file(Path(assigned.__file__))):
        raise ValueError("FAFA checkpoint or Assigned FDA code differs from the archive")
    runner = assigned.Runner(paths.siglip / run_name)
    if name == "extra":
        from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
        from rcr.proposed.nn.encoders import QueryTextCache

        runner.cfg["data"]["fafa_query_cache"] = str(paths.extra / "person-queries")
        runner.cache = GalleryCache(**gallery_cache_options(runner.cfg))
        runner.text = QueryTextCache(root / "text")
    elif name == "train":
        runner.text.validate_samples(cohort.public, conditions=False)
    captured = {}
    prepare = ranking.prepare_shortlists

    def retain(*args, **kwargs):
        fixed = prepare(*args, **kwargs)
        captured.update(fixed["rows"])
        return fixed

    def source_cohort(_):
        return cohort.data, cohort.public, cohort.split

    def prompts_path(_):
        return (root / "prompts" if name == "extra" else paths.siglip) / f"prompts-{name}.pt"

    # The archive expects prompt IDs in exactly the cohort order. Existing
    # 480-query TRAIN and expanded VAL prompt files already satisfy this.
    with patch.object(ranking, "prepare_shortlists", retain), patch.object(assigned, "cohort", source_cohort), patch.object(
        assigned, "ROOT", prompts_path(name).parent
    ):
        _, _, _, ((_, fixed, features),) = runner.collect(name, (recipe["beta"],))
    order = fixed["coarse_rankings"]
    base = assigned.recipe_scores(features, recipe["weights"])
    parts, candidates = [], []
    for i, sample in enumerate(cohort.rows):
        qid = sample["sample_id"]
        row = captured[qid]
        local = row["local_indices"]
        matching, coverage = row["assignment"], row["coverage"]
        selected = cohort.positions[sample["target_image_id"]]
        if selected not in local:
            target = runner.cache.by_id[sample["target_image_id"]]
            extra, extra_coverage = extra_fafa_assignment(runner.model, runner.cache, row, target, runner.device)
            matching, coverage = torch.cat((matching, extra)), torch.cat((coverage, extra_coverage))
            local = torch.cat((local, torch.tensor([selected])))
        candidates.append(local)
        parts.append((matching, coverage, row["membership"], row["query_index"]))
    record = make_record(cohort, order, base, candidates, parts, features)
    scores = cohort.evaluate(order, record["context_off_rankings"])
    if name == "dev":
        expected = {key: recipe[key] for key in selection_metrics(scores)}
        if selection_metrics(scores) != expected:
            raise ValueError("FAFA DEV score did not replay the locked recipe")
    if name == "confirm":
        expected = load(paths.siglip / f"assigned-{run_name}-confirm.pt")
        if cohort.ids != expected["sample_ids"] or cohort.gallery != expected["gallery_ids"]:
            raise ValueError("FAFA CONFIRM archive uses different ordered inputs")
        archived_coarse = expected["coarse_rankings"].long()
        archived_final = expected["rankings"].long()
        if not torch.equal(record["context_off_rankings"], archived_final) or not torch.equal(order, archived_coarse):
            print("FAFA replay drift", name, seed, {
                "coarse_positions": int((order != archived_coarse).sum()),
                "shortlist_order_positions": int((order[:, :500] != archived_coarse[:, :500]).sum()),
                "shortlist_set_positions": int((order[:, :500].sort(1).values != archived_coarse[:, :500].sort(1).values).sum()),
                "final_head_positions": int((record["context_off_rankings"][:, :500] != archived_final[:, :500]).sum()),
                "final_tail_positions": int((record["context_off_rankings"][:, 500:] != archived_final[:, 500:]).sum()),
                "top1": int((record["context_off_rankings"][:, 0] != archived_final[:, 0]).sum()),
                "metrics": selection_metrics(scores),
            }, flush=True)
            raise ValueError("FAFA CONFIRM ranks did not replay exactly")
    if name == "extra":
        expected = read(paths.old_scratch / "expanded/results/archive-reference.json")
        if expected["fingerprint"] != cohort.fingerprint or expected["archive"][str(seed)]["metrics"] != scores:
            raise ValueError("FAFA expanded archive metrics differ")
    d_path = paths.output / f"D-{seed}-{name}" / "frozen_candidates.pt"
    if d_path.exists():
        # A full cosine matrix is needed when FAFA and D shortlists differ.
        import torch.nn.functional as F
        prompt = load(prompts_path(name))
        lang = F.normalize(prompt["vectors"][:, 0].float().to(runner.device))
        vision = F.normalize(runner.scene["global_features"][cohort.gallery_indices].float().to(runner.device))
        record["native_cosine"] = (lang @ vision.T).cpu().gather(1, record["coarse_topm"])
    record["provenance"] = {"family": "FAFA", "cohort": name, "seed": seed, "recipe": recipe,
                            "lock_sha256": sha256_file(archive_lock_path),
                            "checkpoint_sha256": sha256_file(checkpoint),
                            "scene_cache_id": runner.cache.scene_cache_id,
                            "detection_cache_id": runner.cache.detection_cache_id}
    folder = paths.output / f"FAFA-{seed}-{name}"
    folder.mkdir(exist_ok=True)
    artifact = folder / "frozen_candidates.pt"
    save_torch(record, artifact)
    write_json(folder / "base.json", {
        **record["provenance"],
        "replay": {"dev": "selection metrics", "confirm": "all rankings", "extra": "all evaluator results"}.get(name),
        "metrics": {key: value for key, value in scores.items() if key != "per_query"},
        "frozen_candidates_sha256": sha256_file(artifact), "seconds": perf_counter() - started,
    })
    print("Replayed FAFA", name, seed, selection_metrics(scores), flush=True)


def strict_s0(paths, name, seed, pilot, expand):
    run = pilot.Experiment(paths.old_scratch)
    cohort, root = get_cohort(paths, run, (pilot, expand), name)
    recipe = read(recipe_lock(paths))["settings"][str(seed)]["D"]
    index = run.crop_index()
    weights = load(paths.old_scratch / "results/projections.pt")[f"{seed}/{recipe['round']}"]["weights"]
    saved = load(root / f"base-{name}-{seed}.pt")
    if cohort.ids != saved["sample_ids"] or cohort.fingerprint != saved["fingerprint"]:
        raise ValueError("S0 inputs disagree with frozen D")
    features = pilot.crop_representation(index, weights)
    rows = cohort.rows
    labels = torch.full((len(features),), -1, dtype=torch.long)
    cohort.rows = [{**sample, "subjects": [{"identity_ids": []} for _ in sample["subjects"]]}
                   for sample in cohort.public]
    affinity = pilot.Affinity(run, cohort, saved, features, labels, {})
    cohort.rows = rows
    order = affinity.coarse.argsort(descending=True, stable=True)[:, :-1]
    coverage, similarity = [], []
    for i, indices in enumerate(order[:, :500]):
        _, c, s, _ = affinity.solve(i, indices, recipe["threshold"])
        coverage.append(c)
        similarity.append(s)
    x = torch.stack((affinity.coarse.gather(1, order[:, :500]),
                     torch.stack(coverage), pilot.zscore(torch.stack(similarity))), -1)
    base = pilot.scores(x, [recipe["weights"][0], *recipe["weights"][2:]])
    ranks = ranking.rerank_topm(order, order[:, :500], base)
    report = cohort.evaluate(order, ranks)
    output = paths.output / f"D-{seed}-{name}"
    write_json(output / "S0.json", report)
    save_torch({**cohort.record, "rankings": ranks.to(torch.int16), "base": base,
                "coarse_topm": order[:, :500].to(torch.int16), "coverage": torch.stack(coverage),
                "lock_sha256": sha256_file(recipe_lock(paths))}, output / "S0-rankings.pt")
    print("S0", name, seed, selection_metrics(report), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["fafa", "s0"])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cohorts", nargs="+", default=["train", "dev"])
    args = cli.parse_args()
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    torch.set_num_threads(4 if args.stage == "fafa" else 3)
    configure_determinism()
    pilot, expand = import_pilot(paths)
    import assigned_fda
    for name in args.cohorts:
        for seed in pilot.SEEDS:
            if args.stage == "fafa":
                if not (paths.output / f"FAFA-{seed}-{name}" / "base.json").is_file():
                    freeze_fafa(paths, name, seed, pilot, expand, assigned_fda)
            elif not (paths.output / f"D-{seed}-{name}" / "S0.json").is_file():
                strict_s0(paths, name, seed, pilot, expand)


if __name__ == "__main__":
    main()
