"""Replay locked D + A4 through the production scorer on the archived cohorts.

The archived export, query IDs, ordered gallery, Top-500 and coarse D scores
stay fixed. Ownership (selector route), shared assignment, coverage, matched
identity, confidence, A4 H and final scores are rebuilt with production code
from an imported D + A4 checkpoint and compared with the synchronized-arms
fixtures. Only the archived A4 rankings serve as expected output.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch

from rcr.common.data import inference_samples, load_rcr_data, split_fingerprint
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.evaluation.evaluate import evaluate_retrieval_output
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.conditions import condition, selector_route
from rcr.proposed.identity import crop_representation
from rcr.proposed.nn.encoders import NativeTextCache
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.nn.selector import image_positions
from rcr.proposed.ownership import Ownership, route_rows, selector_predictions
from rcr.proposed.ranking import (
    IdentityTable,
    assign_targets,
    candidate_evidence,
    rerank_topm,
)
from rcr.proposed.retrieve import load_checkpoint
from rcr.proposed.scores import (
    base_scores,
    context_readout,
    final_scores,
    matched_identity,
    population_zscore,
)

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
IDENTITY = RUNS / "rcr-siglip2-identity-pilot-20261205"
GROUNDED = RUNS / "rcr-grounded-context-20261206"
SYNC = RUNS / "rcr-synchronized-arms-20261206"
SUBJECT = RUNS / "rcr-subject-bound-20261205/remote"
PILOT = ROOT.parent / "runs/rcr-context-science-20261205/pilot-input"
COHORTS = ("dev", "confirm", "extra")
SEEDS = (0, 21)
EXPECTED_FULL_MAP = {"dev": 0.657243, "confirm": 0.704862, "extra": 0.645517}


def load(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def read(path):
    return json.loads(Path(path).read_text())


def cohort(name):
    folder = (
        IDENTITY / "expanded-input/final"
        if name == "extra"
        else PILOT / ("confirm" if name == "confirm" else "dev")
    )
    data = load_rcr_data(folder)
    from rcr.common.data import split_samples

    return data, split_samples(data, "val")


class PilotCache:
    """Production cache interface over the verified pilot crops and scene bank."""

    def __init__(self, scene):
        self.detections = DetectionCache(PILOT / "cache/detections")
        self.crops = CropCache(IDENTITY / "crop-cache")
        self.crops.validate_detections(self.detections)
        self.by_id = self.detections.by_id
        self.offsets = self.detections.offsets
        self.counts = self.offsets.diff()
        self.head_valid = self.detections.head_valid
        self.scene = scene
        self._positions = {}

    def slots(self, images):
        return torch.cat(
            [torch.arange(*self.offsets[i : i + 2].tolist()) for i in images]
        )

    def crop_views(self, slots):
        return self.crops.body[slots], self.crops.head[slots], self.head_valid[slots]

    def positions(self, image):
        if image not in self._positions:
            self._positions[image] = image_positions(
                self.detections.load_geometry(image)
            )
        return self._positions[image]

    def global_features(self, images):
        return self.scene[images]


def verify_inputs(manifest):
    """SHA-256 of every fixture against the synchronized manifest and locks."""
    artifacts = manifest["artifacts_sha256"]
    checks = {}
    for name in ("selection-lock.json", "arms.csv", "verification.json"):
        checks[name] = sha256_file(SYNC / name) == artifacts[name]
    for seed in SEEDS:
        for name in COHORTS:
            capture = f"capture-D-{name}-{seed}.pt"
            checks[capture] = sha256_file(SYNC / capture) == artifacts[capture]
            for file in ("rankings.pt", "metrics.json", "run.json"):
                relative = f"benchmark/D/{name}/seed-{seed}/A4/val/{file}"
                checks[relative] = sha256_file(SYNC / relative) == artifacts[relative]
            frozen = SUBJECT / f"D-{seed}-{name}"
            checks[f"D-{seed}-{name}/frozen_candidates.pt"] = (
                sha256_file(frozen / "frozen_candidates.pt")
                == read(frozen / "base.json")["frozen_candidates_sha256"]
            )
    for name, digest in manifest["prior_inputs_sha256"].items():
        checks[f"grounded/{name}"] = sha256_file(GROUNDED / name) == digest
    lock = read(IDENTITY / "expanded-results/lock.json")
    checks["crop-cache/index.pt"] = (
        sha256_file(IDENTITY / "crop-cache/index.pt") == lock["crop_index_sha256"]
    )
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"fixture SHA-256 mismatch: {failed}")
    return {"verified_files": len(checks)}


def ownership(samples, fixed, cache, model, prompts, grounding):
    """Selector route through production code; archived fallback otherwise."""
    rows = route_rows(samples, cache)
    keys = list(rows)
    decoded = selector_predictions(
        [rows[i] for i in keys],
        cache,
        prompts,
        model.selector,
        model.selector_null,
        torch.device("cpu"),
        128,
    )
    by_query = dict(zip(keys, decoded, strict=True))
    result, report = [], Counter()
    for i, sample in enumerate(samples):
        qid = sample["sample_id"]
        original = fixed["rows"][qid]["membership"]
        record = grounding.get(qid)
        if i not in by_query:
            report[
                "fallback_unsupported" if original.shape[-1] else "no_detections"
            ] += 1
            assert record is None, qid
            result.append(Ownership(original, "fallback-unsupported", False))
            continue
        slots, confidence, tied = by_query[i]
        report["selector_records"] += 1
        report["confidence_max_abs"] = max(
            report["confidence_max_abs"],
            abs(confidence - record["selector_confidence"]),
        )
        if tied or min(slots) < 0:
            membership, route = original, "fallback-tie" if tied else "fallback-null"
        else:
            membership = torch.zeros_like(original)
            membership[torch.arange(2), torch.tensor(slots)] = 1
            route = "selector"
        report[route] += 1
        report["membership_mismatch"] += int(
            not torch.equal(membership.gt(0), record["membership"].gt(0))
        )
        result.append(
            Ownership(membership, route, True, confidence, tuple(slots), tied)
        )
    return result, dict(report)


def replay(name, seed, cache, table, checkpoint_dir, prompts, manifest):
    data, rows = cohort(name)
    samples = inference_samples(rows)
    frozen_dir = SUBJECT / f"D-{seed}-{name}"
    fixed = load(frozen_dir / "frozen_candidates.pt")
    assert fixed["fingerprint"] == split_fingerprint(data, "val")
    assert fixed["sample_ids"] == [row["sample_id"] for row in rows]
    capture = load(SYNC / f"capture-D-{name}-{seed}.pt")
    grounding = load(GROUNDED / f"grounding-D-{name}-{seed}.pt")["arms"]["residual"]
    expected = load(SYNC / f"benchmark/D/{name}/seed-{seed}/A4/val/rankings.pt")
    expected_metrics = read(
        SYNC / f"benchmark/D/{name}/seed-{seed}/A4/val/metrics.json"
    )
    checkpoint, checkpoint_sha256 = load_checkpoint(
        checkpoint_dir / f"seed-{seed}/best.pt"
    )
    model = RCRModel.from_checkpoint(checkpoint, torch.device("cpu"))
    recipe, calibration = model.recipe, model.calibration
    owners, owner_report = ownership(samples, fixed, cache, model, prompts, grounding)
    top = fixed["coarse_topm"]
    width = top.shape[1]
    queries = len(samples)
    tensors = {
        key: torch.zeros(queries, width)
        for key in ("coverage", "matched", "confidence", "h_bound", "h_unbound")
    }
    support = torch.zeros(queries, width, dtype=torch.bool)
    diffs = Counter()
    for i, (sample, owner) in enumerate(zip(samples, owners, strict=True)):
        qid = sample["sample_id"]
        archived = fixed["rows"][qid]
        targets = archived["targets"][:width].long()
        reference = archived["query_index"]
        first, last = cache.offsets[reference : reference + 2].tolist()
        similarity, valid = table.similarity(table.values[first:last], targets)
        unchanged = torch.equal(owner.membership.gt(0), archived["membership"].gt(0))
        if unchanged:
            # synchronized_prepare keeps the archived membership/assignment/coverage.
            owner = Ownership(
                archived["membership"],
                owner.route,
                owner.eligible,
                owner.selector_confidence,
                owner.selector_slots,
                owner.tied,
            )
            assignment = archived["assignment"][:width].long()
            coverage = archived["coverage"][:width]
            fresh, fresh_cover = assign_targets(
                similarity, valid, archived["membership"], recipe["identity_threshold"]
            )
            diffs["archive_assignment_slot_mismatch"] += int(
                (fresh != assignment).sum()
            )
            diffs["archive_coverage_max_abs"] = max(
                diffs["archive_coverage_max_abs"],
                float((fresh_cover - coverage).abs().max()),
            )
        else:
            assignment, coverage = assign_targets(
                similarity, valid, owner.membership, recipe["identity_threshold"]
            )
            diffs["routed_queries"] += 1
        tensors["coverage"][i] = coverage
        tensors["matched"][i] = matched_identity(
            similarity, assignment, owner.membership
        )
        if qid in capture["rows"]:
            row = capture["rows"][qid]
            diffs["membership_mismatch"] += int(
                not torch.equal(row["membership"], owner.membership)
            )
            diffs["assignment_mismatch"] += int(
                (row["assignment"].long() != assignment).sum()
            )
            diffs["coverage_max_abs"] = max(
                diffs["coverage_max_abs"],
                float((row["coverage"] - coverage).abs().max()),
            )
        out = candidate_evidence(
            sample,
            owner,
            similarity,
            valid,
            assignment,
            targets,
            cache,
            prompts,
            recipe["identity_threshold"],
            calibration,
        )
        for key in ("confidence", "h_bound", "h_unbound"):
            tensors[key][i] = out[key]
        support[i] = out["support"]
    components = torch.stack(
        (
            fixed["components"][..., 0],
            fixed["components"][..., 1],
            tensors["coverage"],
            population_zscore(tensors["matched"]),
        ),
        -1,
    )
    weights = recipe["fine_weights"]
    # (b) Pure production formula: S_D = components @ weights.
    production_base = base_scores(components, weights)
    # (a) synchronized_prepare: archived base plus the assignment-dependent delta.
    routed = torch.tensor(
        [
            not torch.equal(
                o.membership.gt(0), fixed["rows"][s["sample_id"]]["membership"].gt(0)
            )
            for s, o in zip(samples, owners, strict=True)
        ]
    )
    delta = torch.zeros_like(fixed["base"])
    delta[routed] = weights[2] * (
        tensors["coverage"][routed] - fixed["components"][routed, :, 2]
    ) + weights[3] * (components[routed, :, 3] - fixed["components"][routed, :, 3])
    base = fixed["base"] + delta
    a1 = fixed["base"] + capture["d_delta"]
    readout, center = context_readout(
        tensors["h_bound"], tensors["h_unbound"], support, calibration["context_scale"]
    )
    final = final_scores(
        base,
        tensors["confidence"],
        readout,
        recipe["identity_weight"],
        recipe["context_weight"],
    )
    ranks = rerank_topm(fixed["coarse_rankings"], top, final)
    production_final = final_scores(
        production_base,
        tensors["confidence"],
        readout,
        recipe["identity_weight"],
        recipe["context_weight"],
    )
    production_ranks = rerank_topm(fixed["coarse_rankings"], top, production_final)
    production_mismatch = (
        (production_ranks != expected["rankings"].long()).nonzero().tolist()
    )
    production_metrics = evaluate_retrieval_output(
        data, rows, {**fixed, "rankings": production_ranks}, split="val"
    )
    reference_center = (
        capture["h"]["unordered"]
        .masked_fill(~capture["support"], torch.nan)
        .nanmedian(1)
        .values.nan_to_num(0)
    )
    expected_ranks = expected["rankings"].long()
    mismatch = (ranks != expected_ranks).nonzero().tolist()
    metrics = evaluate_retrieval_output(
        data, rows, {**fixed, "rankings": ranks}, split="val"
    )
    summary = {key: value for key, value in metrics.items() if key != "per_query"}
    expected_summary = {k: v for k, v in expected_metrics.items() if k in summary}
    unchanged_components = (capture["d_delta"] == 0).all(1)
    report = {
        "cohort": name,
        "seed": seed,
        "queries": queries,
        "checkpoint_sha256": checkpoint_sha256,
        "ownership": owner_report,
        "assignment": dict(diffs),
        "support_mismatch": int((support != capture["support"]).sum()),
        "confidence_max_abs": float(
            (tensors["confidence"] - capture["confidence"]).abs().max()
        ),
        "h_bound_max_abs": float(
            (tensors["h_bound"] - capture["h"]["ordered"]).abs().max()
        ),
        "h_unbound_max_abs": float(
            (tensors["h_unbound"] - capture["h"]["unordered"]).abs().max()
        ),
        "center_max_abs": float((center - reference_center).abs().max()),
        "coverage_component_max_abs_unrouted": float(
            (
                components[unchanged_components, :, 2]
                - fixed["components"][unchanged_components, :, 2]
            )
            .abs()
            .max()
        )
        if unchanged_components.any()
        else 0.0,
        "normalized_id_max_abs_unrouted": float(
            (
                components[unchanged_components, :, 3]
                - fixed["components"][unchanged_components, :, 3]
            )
            .abs()
            .max()
        )
        if unchanged_components.any()
        else 0.0,
        "d_delta_max_abs": float((delta - capture["d_delta"]).abs().max()),
        "base_vs_archived_A1_max_abs": float((base - a1).abs().max()),
        "production_base_vs_A1_max_abs": float((production_base - a1).abs().max()),
        "production_formula": {
            "final_rank_mismatches": len(production_mismatch),
            "mismatch_positions": production_mismatch[:20],
            "full_map": production_metrics["overall"]["full_map"],
            "metrics_equal": production_metrics["overall"]
            == expected_metrics["overall"],
        },
        "final_score_vs_production_max_abs": float(
            (final - production_final).abs().max()
        ),
        "coarse_rankings_equal": bool(
            torch.equal(fixed["coarse_rankings"], expected["coarse_rankings"].long())
        ),
        "coarse_topm_equal": bool(torch.equal(top, expected["coarse_topm"].long())),
        "final_rank_mismatches": len(mismatch),
        "final_rank_mismatch_positions": mismatch[:50],
        "metrics_equal": summary["overall"] == expected_summary.get("overall")
        and summary["by_case"] == expected_summary.get("by_case"),
        "full_map": summary["overall"]["full_map"],
        "expected_full_map": expected_metrics["overall"]["full_map"],
    }
    return report


def required_prompts():
    texts = []
    for name in COHORTS:
        _, rows = cohort(name)
        for sample in inference_samples(rows):
            parsed = selector_route(sample)
            if parsed is not None:
                texts.extend(p for prompts, _ in parsed for p in prompts)
            parsed = condition(sample)
            if parsed is not None:
                texts.extend(p for p in parsed.prompts if p)
    return list(dict.fromkeys(texts))


def check_context_bank(prompts):
    """Production A4 prompts and parses against the archived context inputs."""
    report = {}
    for inputs, features in (
        ("context-inputs.json", "context-features.pt"),
        ("context-held-inputs.json", "context-held-features.pt"),
    ):
        request = read(GROUNDED / inputs)
        bank = load(GROUNDED / features)["text"]
        texts = request["texts"]
        used = [t for t in texts if t and t in prompts]
        vectors = prompts.get(used)
        archived = bank[[texts.index(t) for t in used]]
        parse = Counter()
        for name, claims in request["cohorts"].items():
            if name not in COHORTS:
                continue
            _, rows = cohort(name)
            parsed = {s["sample_id"]: condition(s) for s in inference_samples(rows)}
            for qid, item in claims.items():
                c = parsed[qid]
                same = (
                    c is not None
                    and [texts[i] for i in item["positive"]["text"]] == list(c.prompts)
                    and [list(x) for x in item["positive"]["spatial"]]
                    == [list(x) for x in c.cues]
                    and [
                        (e["actor"], e["other"], e["kind"], e["sign"])
                        for e in item["positive"]["edges"]
                    ]
                    == [(e.actor, e.other, e.kind, e.sign) for e in c.edges]
                )
                parse["equal" if same else "different"] += 1
            parse["extra_parsed"] += sum(
                1 for qid, c in parsed.items() if c is not None and qid not in claims
            )
        report[features] = {
            "prompts_compared": len(used),
            "vector_max_abs": float((vectors - archived.float()).abs().max())
            if used
            else 0.0,
            "vector_bitwise_equal": bool(torch.equal(vectors, archived.float())),
            "condition_parse": dict(parse),
        }
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prompts", "replay"))
    cli.add_argument("--checkpoints", type=Path, help="dir with seed-<s>/best.pt")
    cli.add_argument("--native-text", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cohorts", nargs="+", default=list(COHORTS))
    cli.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    if args.stage == "prompts":
        write_json(args.output, {"texts": required_prompts()})
        return
    manifest = read(SYNC / "manifest.json")
    provenance = verify_inputs(manifest)
    prompts = NativeTextCache(args.native_text)
    scene = load(GROUNDED / "context-features.pt")["scene"]
    cache = PilotCache(scene)
    reports = {
        "inputs": provenance,
        "context_bank": check_context_bank(prompts),
        "runs": {},
    }
    tables = {}
    for seed in args.seeds:
        checkpoint, _ = load_checkpoint(args.checkpoints / f"seed-{seed}/best.pt")
        weights = (checkpoint["identity"]["body"], checkpoint["identity"]["head"])
        values = crop_representation(
            cache.crops.body, cache.crops.head, cache.head_valid, weights
        )
        tables[seed] = IdentityTable(
            values,
            torch.repeat_interleave(torch.arange(len(cache.counts)), cache.counts),
            cache.offsets[:-1],
            cache.counts,
        )
        for name in args.cohorts:
            report = replay(
                name, seed, cache, tables[seed], args.checkpoints, prompts, manifest
            )
            reports["runs"][f"{name}/{seed}"] = report
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in report.items()
                        if k != "final_rank_mismatch_positions"
                    }
                ),
                flush=True,
            )
    for name in args.cohorts:
        values = [reports["runs"][f"{name}/{s}"]["full_map"] for s in args.seeds]
        reports[f"mean_full_map/{name}"] = fmean(values)
    reports["status"] = (
        "PASS"
        if all(
            r["final_rank_mismatches"] == 0 and r["metrics_equal"]
            for r in reports["runs"].values()
        )
        else "DIFFERENCES"
    )
    write_json(args.output, reports)
    print("status", reports["status"], flush=True)


if __name__ == "__main__":
    main()
