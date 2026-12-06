"""Replay the locked bases and audit reference grounding and identity matching."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from cohorts import load_cohort
from inputs import check_crop, import_pilot, load, read
from prepare_unary import NAMES, SEEDS
from unary import single_slots

from rcr.common.data import split_fingerprint, split_image_ids
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.evaluation.evaluate import evaluate_retrieval_output, selection_metrics
from rcr.proposed import matching
from rcr.proposed.identity import identity_similarity
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.supervision import head_alignment, head_box_iou

ROOT = Path(__file__).resolve().parents[3]
FAMILIES = ("D", "FAFA")
ARMS = ("O0", "O1", "O1b", "O2")
RUNS = {0: "current-seed0", 21: "gate0-seed21"}
FAILURES = (
    "reference_detection_miss",
    "target_detection_miss",
    "duplicate_or_head_body_link",
    "missing_subject",
    "excess_subject_members",
    "wrong_subject_owner",
    "matcher_null",
    "matcher_wrong_id",
    "incomplete_hungarian",
    "unsupported_predicate",
    "fallback_with_some_visual_evidence",
    "wrong_semantics_with_correct_complete_assignment",
)
FAILURE_ORDER = (0, 2, 3, 5, 1, 6, 7, 8, 9, 4, 10, 11)


def arguments(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--pilot",
        type=Path,
        default=ROOT.parent / "runs/rcr-context-science-20261205/pilot-input",
    )
    return parser


class Archive:
    def __init__(self, args):
        runs = args.root / "runs"
        self.identity = runs / "rcr-siglip2-identity-pilot-20261205"
        self.siglip = runs / "rcr-siglip2-pilot-20261205"
        self.prior = runs / "rcr-subject-bound-20261205/remote"
        self.bound = runs / "rcr-bound-reader-20261206"
        self.extra = self.identity / "expanded-input/final"
        self.crops = self.identity / "crop-cache"
        self.pilot = args.pilot
        self.d_path = self.identity / "expanded-results/lock.json"
        self.fafa_path = self.siglip / "locked-confirmation.json"
        self.d, self.fafa = read(self.d_path), read(self.fafa_path)
        self.hashes = {
            "D_lock": sha256_file(self.d_path),
            "FAFA_lock": sha256_file(self.fafa_path),
        }
        self.det = DetectionCache(self.pilot / "cache/detections")
        self.crop = check_crop(self, self.det, self.d)
        self.projection = self.identity / "results/projections.pt"
        for path in (
            self.projection,
            self.identity / "pilot.py",
            self.siglip / "source.tar.gz",
        ):
            digest = sha256_file(path)
            assert self.d["sha256"][path.name] == digest, path
            self.hashes[path.name] = digest
        assert (
            sha256_file(self.siglip / "assigned_fda.py") == self.fafa["script_sha256"]
        )
        self.fafa_index_path = self.pilot / "cache/person-images/index.pt"
        self.fafa_index = load(self.fafa_index_path)
        assert self.fafa_index["detection_cache_id"] == self.det.cache_id
        assert self.fafa_index["image_ids"] == self.det.image_ids
        assert torch.equal(self.fafa_index["person_offsets"], self.det.offsets)
        assert torch.equal(
            self.fafa_index["persons"][:, -1].bool(), self.det.head_valid
        )

    def fixed(self, family, name, seed):
        path = self.prior / f"{family}-{seed}-{name}/frozen_candidates.pt"
        meta = read(path.with_name("base.json"))
        assert sha256_file(path) == meta["frozen_candidates_sha256"], path
        result = load(path)
        provenance = result["provenance"]
        assert provenance["lock_sha256"] == self.hashes[f"{family}_lock"]
        assert provenance["scene_cache_id"] == self.d["scene_cache_id"]
        assert provenance["detection_cache_id"] == self.det.cache_id
        assert (provenance["family"], provenance["cohort"], provenance["seed"]) == (
            family,
            name,
            seed,
        )
        if family == "D":
            assert provenance["recipe"] == self.d["settings"][str(seed)]["D"]
            assert provenance["projection_sha256"] == self.hashes["projections.pt"]
            assert (
                provenance["grounding_sha256"]
                == self.d["grounding_checkpoint_sha256"][str(seed)]
            )
        else:
            recipe = self.fafa["seeds"][RUNS[seed]]
            assert provenance["recipe"] == recipe["recipe"]
            assert provenance["checkpoint_sha256"] == recipe["checkpoint_sha256"]
        return result, meta

    def checkpoint(self, seed):
        path = self.siglip / RUNS[seed] / "best.pt"
        digest = sha256_file(path)
        assert digest == self.d["grounding_checkpoint_sha256"][str(seed)]
        assert digest == self.fafa["seeds"][RUNS[seed]]["checkpoint_sha256"]
        return path


def replay(archive, output):
    expected_d = load(archive.identity / "expanded-results/rankings.pt")
    expected_fafa = read(archive.identity / "expanded-results/archive-reference.json")
    results = {}
    for name in NAMES:
        data, rows, split = load_cohort(archive.pilot, archive.extra, name)
        for family in FAMILIES:
            for seed in SEEDS:
                checkpoint = archive.checkpoint(seed)
                fixed, meta = archive.fixed(family, name, seed)
                assert fixed["fingerprint"] == split_fingerprint(data, split)
                assert fixed["gallery_ids"] == split_image_ids(data, split)
                assert fixed["sample_ids"] == [row["sample_id"] for row in rows]
                coarse, top, base = (
                    fixed[k] for k in ("coarse_rankings", "coarse_topm", "base")
                )
                assert top.shape[1] == 500 and torch.equal(top, coarse[:, :500])
                for i, row in enumerate(rows):
                    frozen_row = fixed["rows"][row["sample_id"]]
                    assert torch.equal(frozen_row["local_indices"][:500].long(), top[i])
                    assert (
                        frozen_row["query_index"]
                        == archive.det.by_id[row["query_image_id"]]
                    )
                    assert all(
                        archive.det.image_ids[j] == fixed["gallery_ids"][k]
                        for j, k in zip(
                            frozen_row["targets"].tolist(),
                            frozen_row["local_indices"].tolist(),
                            strict=True,
                        )
                    )
                ranks = rerank_topm(coarse, top, base)
                assert torch.equal(ranks, fixed["context_off_rankings"])
                if family == "D":
                    rebuilt = (
                        fixed["components"]
                        * base.new_tensor(fixed["provenance"]["recipe"]["weights"])
                    ).sum(-1)
                else:
                    rebuilt = fixed["components"] @ base.new_tensor(
                        fixed["provenance"]["recipe"]["weights"]
                    )
                torch.testing.assert_close(rebuilt, base, atol=2e-6, rtol=2e-6)
                report = evaluate_retrieval_output(
                    data, rows, {**fixed, "rankings": ranks}, split=split
                )
                assert {k: v for k, v in report.items() if k != "per_query"} == meta[
                    "metrics"
                ]
                validation = "frozen archive full ranks and official metrics"
                if family == "D" and name == "extra":
                    other = expected_d["rankings"][str(seed)]["D"]
                    assert (
                        expected_d["sample_ids"] == fixed["sample_ids"]
                        and expected_d["gallery_ids"] == fixed["gallery_ids"]
                    )
                    assert torch.equal(coarse, other["coarse"]) and torch.equal(
                        ranks, other["ranks"]
                    )
                    validation += "; expanded D lock rankings"
                elif family == "D" and name == "dev":
                    assert {
                        **report["overall"],
                        **selection_metrics(report),
                        "by_case": report["by_case"],
                    } == fixed["provenance"]["recipe"]["retrieval"]
                    validation += "; expanded D lock DEV metrics"
                elif family == "FAFA" and name == "confirm":
                    official = load(
                        archive.siglip / f"assigned-{RUNS[seed]}-confirm.pt"
                    )
                    assert all(
                        fixed[k] == official[k] for k in ("sample_ids", "gallery_ids")
                    )
                    assert torch.equal(
                        coarse, official["coarse_rankings"]
                    ) and torch.equal(ranks, official["rankings"])
                    validation += "; strong Assigned FDA archive rankings"
                elif family == "FAFA" and name == "extra":
                    assert expected_fafa["fingerprint"] == fixed["fingerprint"]
                    assert expected_fafa["archive"][str(seed)]["metrics"] == report
                    validation += "; strong Assigned FDA expanded metrics"
                elif family == "FAFA" and name == "dev":
                    assert all(
                        fixed["provenance"]["recipe"][k] == v
                        for k, v in selection_metrics(report).items()
                    )
                results[f"{family}/{name}/{seed}"] = {
                    "validation": validation,
                    "queries": len(rows),
                    "gallery": len(fixed["gallery_ids"]),
                    "fingerprint": fixed["fingerprint"],
                    "checkpoint_sha256": sha256_file(checkpoint),
                    "frozen_sha256": meta["frozen_candidates_sha256"],
                    "reconstructed_base_max_abs": float((rebuilt - base).abs().max()),
                    "reconstructed_rank_mismatches": int(
                        (rerank_topm(coarse, top, rebuilt) != ranks).sum()
                    ),
                    **selection_metrics(report),
                }
                print(
                    "Replay",
                    family,
                    name,
                    seed,
                    results[f"{family}/{name}/{seed}"]["full_map"],
                    flush=True,
                )
    write_json(
        output / "replay.json",
        {
            "status": "PASS",
            "sources": archive.hashes,
            "crop_index_sha256": archive.d["crop_index_sha256"],
            "fafa_index_sha256": sha256_file(archive.fafa_index_path),
            "detection_cache_id": archive.det.cache_id,
            "torch": str(torch.__version__),
            "results": results,
        },
    )


def overlaps(boxes, threshold=0.9):
    if len(boxes) < 2:
        return torch.zeros(len(boxes), dtype=torch.bool)
    iou = head_box_iou(boxes, boxes)
    return (iou > threshold).fill_diagonal_(False).any(1)


class Truth:
    """Independent canonical head alignment for every archived detection slot."""

    def __init__(self, detector, data):
        self.det = detector
        codes = sorted(
            {
                str(box["identity_id"])
                for rows in data.gt_head_boxes_by_image.values()
                for box in rows
            }
        )
        self.codes = {v: i + 1 for i, v in enumerate(codes)}
        self.counts = detector.offsets.diff()
        self.width = int(self.counts.max())
        self.labels = torch.zeros(len(self.counts), self.width, dtype=torch.long)
        self.duplicated = torch.zeros_like(self.labels, dtype=torch.bool)
        self.head_link_conflict = torch.zeros_like(self.duplicated)
        self.overlapping_other_head = torch.zeros_like(self.duplicated)
        for i, image in enumerate(detector.image_ids):
            geometry = detector.load_geometry(i)
            heads = data.gt_head_boxes_by_image.get(image, [])
            selected, labels = head_alignment(geometry, heads)
            n = len(labels)
            self.labels[i, :n] = torch.tensor(
                [self.codes.get(str(v), 0) for v in labels], dtype=torch.long
            )
            boxes = geometry["boxes_pixel"]
            valid = geometry["head_valid"]
            predicted = geometry["head_boxes_pixel"]
            duplicate = overlaps(boxes)
            duplicate[valid] |= overlaps(predicted[valid])
            self.duplicated[i, :n] = duplicate
            if not heads:
                continue
            xy = torch.tensor(
                [
                    [b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]]
                    for b in heads
                ],
                dtype=torch.float32,
            )
            centers = (xy[:, :2] + xy[:, 2:]) * 0.5
            inside = (
                (centers[None] >= boxes[:, None, :2])
                & (centers[None] <= boxes[:, None, 2:])
            ).all(-1)
            claims = (head_box_iou(predicted, xy) >= 0.3) & valid[:, None]
            self.head_link_conflict[i, :n] = (claims & ~inside).any(-1) | (
                claims.any(-1) & torch.tensor(selected).lt(0)
            )
            self.overlapping_other_head[i, :n] = inside.sum(-1).gt(1)

    def query(self, row, reference):
        groups = [
            torch.tensor([self.codes[str(pid)] for pid in subject["identity_ids"]])
            for subject in row["subjects"]
        ]
        labels = self.labels[reference, : self.counts[reference]]
        member = torch.stack([torch.isin(labels, group) for group in groups])
        return groups, labels, member


def identified_matches(reference, selected, target, fallback=None):
    """Link unique, visible identities while leaving reference ownership unchanged."""
    assigned = torch.full((len(target), len(reference)), -1, dtype=torch.long)
    if not selected.any() or not target.shape[1]:
        return assigned
    known = selected & (reference > 0)
    known &= (reference[:, None] == reference).sum(-1) == 1
    identical = (reference[None, :, None] == target[:, None]) & known[None, :, None]
    agrees = identical.sum(-1) == 1
    assigned[agrees] = identical.long().argmax(-1)[agrees]
    if fallback is not None:
        keep = selected[None] & ~known[None] & fallback.ge(0)
        keep &= ~(
            (fallback[:, :, None] == assigned[:, None]) & assigned[:, None].ge(0)
        ).any(-1)
        assigned[keep] = fallback[keep]
    return assigned


class Matcher:
    def __init__(self, archive, family, seed):
        self.archive = archive
        if family == "D":
            pilot, _ = import_pilot(archive)
            recipe = archive.d["settings"][str(seed)]["D"]
            weights = load(archive.projection)[f"{seed}/{recipe['round']}"]["weights"]
            with patch.object(pilot, "DEVICE", torch.device("cpu")):
                self.vectors = pilot.crop_representation(archive.crop, weights)
            self.threshold = recipe["threshold"]
        else:
            state = load(archive.checkpoint(seed))["model"]
            config = yaml.safe_load(
                (archive.siglip / RUNS[seed] / "selected.yaml").read_text()
            )
            model = RCRModel.from_config(
                config["model"],
                input_dim=768,
                text_input_dim=state["grounding.text_proj.weight"].shape[1],
                person_input_dim=archive.fafa_index["persons"].shape[-1],
            ).eval()
            # Load just the modules used in the archive's matcher.
            for key in ("person_proj", "identity_head"):
                model.get_submodule(key).load_state_dict(
                    {
                        k.removeprefix(key + "."): v
                        for k, v in state.items()
                        if k.startswith(key + ".")
                    }
                )
            assert model.fine_matching["duplicate_iou"] == 1.0
            self.threshold = model.fine_matching["identity_threshold"]
            self.vectors = torch.cat(
                [
                    model.encode_identity(batch.float())
                    for batch in archive.fafa_index["persons"].split(2048)
                ]
            )

    def similarity(self, reference, targets):
        offsets = self.archive.det.offsets
        first, last = offsets[reference : reference + 2].tolist()
        counts = offsets.diff()[targets]
        slots = torch.arange(int(counts.max()))
        valid = slots[None] < counts[:, None]
        # Compute against the packed union once to avoid padding the embeddings.
        flat = (offsets[targets, None] + slots).clamp_max(len(self.vectors) - 1)
        unique, inverse = torch.unique(flat, return_inverse=True)
        values = identity_similarity(
            "qd,td->qt", self.vectors[first:last], self.vectors[unique], body_head=True
        )
        return values.T[inverse].transpose(1, 2).contiguous(), valid

    def predict(self, values, valid, membership):
        batch, nref, ntgt = values.shape
        selected = membership.gt(0).any(0).nonzero().flatten()
        packed = values[:, selected]
        with patch.object(matching, "identity_similarity", return_value=packed):
            result = matching.partial_identity_matching(
                torch.zeros(batch, len(selected), 1),
                torch.zeros(batch, ntgt, 1),
                membership[None, :, selected].expand(batch, -1, -1),
                torch.ones(batch, len(membership), dtype=torch.bool),
                valid,
                identity_threshold=self.threshold,
                duplicate_iou=1.0,
                body_head=True,
            )
        indices = torch.full((batch, nref), -1, dtype=torch.long)
        indices[:, selected] = result.indices_cpu
        return indices, result.coverage


def pair_arms(
    predictor,
    reference,
    targets,
    membership,
    archived,
    coverage,
    labels,
    target_labels,
    truth,
):
    similarity, valid = predictor.similarity(reference, targets)
    replayed, replay_cov = predictor.predict(similarity, valid, membership)
    o0 = replayed.clone()
    frozen_cov = replay_cov.clone()
    o0[: len(archived)] = archived
    frozen_cov[: len(coverage)] = coverage
    oracle = torch.where(truth & membership.gt(0), membership, truth.float())
    o1, o1_cov = predictor.predict(similarity, valid, oracle)
    o1b = identified_matches(
        labels, membership.gt(0).any(0), target_labels, fallback=o0
    )
    o2 = identified_matches(labels, truth.any(0), target_labels)
    return (
        {
            "O0": (membership, o0),
            "O1": (oracle, o1),
            "O1b": (membership, o1b),
            "O2": (oracle, o2),
        },
        frozen_cov,
        {
            "recomputed_rows": len(archived),
            "assignment_diff": int(
                (replayed[: len(archived)] != archived).any(1).sum()
            ),
            "coverage_diff_gt_1e-6": int(
                ((replay_cov[: len(coverage)] - coverage).abs() > 1e-6).sum()
            ),
            "O1_matching_coverage_sum_diagnostic_only": float(o1_cov.sum()),
        },
    )


def ratio(num, den):
    return float(num) / int(den) if int(den) else None


def first_failure(bits):
    first = torch.zeros_like(bits, dtype=torch.uint8)
    for k in FAILURE_ORDER:
        first[first.eq(0) & bits.bitwise_and(1 << k).ne(0)] = k + 1
    return first


def reference_counts(membership, groups, labels, truth):
    pred = membership > 0
    correct = pred & truth
    recall = sum(int(torch.isin(group, labels).sum()) for group in groups)
    wrong = pred & truth.any(0)[None] & ~truth
    return Counter(
        queries=1,
        subjects=len(groups),
        required=sum(map(len, groups)),
        detected_ids=recall,
        memberships=int(pred.sum()),
        correct_memberships=int(correct.sum()),
        wrong_subject_owners=int(wrong.sum()),
        known_subject_owners=int((pred & truth.any(0)[None]).sum()),
        missed_correct_subjects=int((~correct.any(1)).sum()),
        empty_subjects=int((~pred.any(1)).sum()),
        exact_membership=int(
            torch.equal(pred, truth) and recall == sum(map(len, groups))
        ),
    )


def audit_pairs(
    membership,
    assigned,
    groups,
    labels,
    target,
    gt,
    duplicate,
    parsed,
    frozen_gate,
    *,
    target_annotation=None,
):
    pred = membership > 0
    present = assigned.ge(0)
    picked = (
        target.gather(1, assigned.clamp_min(0)).masked_fill(~present, 0)
        if target.shape[1]
        else assigned.new_zeros(assigned.shape)
    )
    correct_ref = pred & gt
    possible = (target[:, None] == labels[None, :, None]).any(-1) & gt.any(0)[None]
    links = present & picked.eq(labels) & correct_ref.any(0)[None]
    physical_links = present & picked.eq(labels) & labels.gt(0)[None]
    counts = (pred[None] & present[:, None]).sum(-1)
    assigned_by_subject = present[:, None] & pred[None]
    complete_correct = torch.ones(len(assigned), dtype=torch.bool)
    expected_gt_links = torch.zeros(len(assigned), dtype=torch.long)
    annotated_target_ids = torch.zeros_like(expected_gt_links)
    ref_gap = any(not bool(torch.isin(group, labels).all()) for group in groups)
    target_gap = torch.zeros(len(assigned), dtype=torch.bool)
    target_detection_miss = torch.zeros_like(target_gap)
    for index, group in enumerate(groups):
        available = (target[:, :, None] == group).any(1)
        target_gap |= ~available.all(1)
        annotated = (
            target_annotation[index] if target_annotation is not None else available
        )
        annotated_target_ids += annotated.sum(1)
        target_detection_miss |= (annotated & ~available).any(1)
        expected_gt_links += available.sum(1)
        matches = picked.masked_fill(~assigned_by_subject[:, index], 0)
        ids_correct = (matches[:, :, None] == group).any(1).all(1)
        complete_correct &= (
            ids_correct
            & counts[:, index].eq(len(group))
            & ((links & pred[index]).sum(1) == len(group))
        )
    full_assignment = (
        possible.eq(links).all(1)
        & present.sum(1).eq(expected_gt_links)
        & links.sum(1).eq(expected_gt_links)
    )
    slots, unique = single_slots(membership, assigned)
    at_least_one = slots.ge(0).any(1)
    complete = bool(parsed) & unique & slots.ge(0).all(1)
    use = bool(parsed) & unique & at_least_one
    assignment_gap = (counts == 0).any(1)
    empty = torch.full_like(complete, not bool(correct_ref.any(1).all()))
    flags = [
        torch.full_like(complete, ref_gap),
        target_detection_miss,
        duplicate,
        empty,
        (counts > 1).any(1) & bool(parsed),
        torch.full_like(complete, bool((pred & gt.any(0)[None] & ~gt).any())),
        (possible & correct_ref.any(0)[None] & ~present).any(1),
        (present & labels.gt(0)[None] & ~physical_links).any(1),
        assignment_gap & ~empty & ~target_gap & (not ref_gap),
        torch.full_like(complete, not bool(parsed)),
        ~use & present.any(1),
        torch.zeros_like(complete),
    ]
    # Head alignment and parsing are independently observable. The first lost
    # pipeline stage is ordered by dependencies, not the number in the brief.
    bits = torch.zeros(len(assigned), dtype=torch.int16)
    for k, flag in enumerate(flags):
        assert flag.dtype == torch.bool
        bits |= flag.short() << k
    return {
        "flags": bits,
        "first": first_failure(bits),
        "use": use,
        "gated": use & frozen_gate,
        "complete": complete,
        "correct_complete": complete & complete_correct,
        "structural_complete": ~assignment_gap,
        "structural_correct": complete_correct,
        "right": links.sum(1),
        "physical_right": physical_links.sum(1),
        "linked": present.sum(1),
        "possible": possible.sum(1),
        "exact": full_assignment,
        "available_target_ids": expected_gt_links,
        "annotated_target_ids": annotated_target_ids,
        "slots": slots,
        "counts": counts,
    }


def summarize_scope(s):
    count = s["pairs"]
    return {
        **s,
        "matching_precision": ratio(s["right"], s["linked"]),
        "matching_recall_detectable": ratio(s["right"], s["possible"]),
        "matching_recall_given_target_detected": ratio(
            s["right"], s["available_target_ids"]
        ),
        "matching_recall_end_to_end": ratio(s["right"], s["annotated_target_ids"]),
        "full_assignment_accuracy": ratio(s["full_id_exact"], s["pairs_required_ids"]),
        "full_assignment_accuracy_detectable_including_expected_nulls": ratio(
            s["exact"], count
        ),
        "complete_subject_support_rate": ratio(s["complete"], count),
        "correct_complete_assignment_rate": ratio(s["correct_complete"], count),
        "structural_complete_rate": ratio(s["structural_complete"], count),
        "fallback_rate_H": ratio(count - s["use"], count),
        "fallback_rate_rerank": ratio(count - s["gated"], count),
        "duplicate_or_head_body_link_rate": ratio(s[f"flag/{FAILURES[2]}"], count),
    }


def summarize_ref(s):
    return {
        **s,
        "reference_id_recall": ratio(s["detected_ids"], s["required"]),
        "subject_membership_precision": ratio(
            s["correct_memberships"], s["memberships"]
        ),
        "subject_membership_recall": ratio(s["correct_memberships"], s["required"]),
        "exact_subject_membership_accuracy": ratio(s["exact_membership"], s["queries"]),
        "missing_subject_rate": ratio(s["missed_correct_subjects"], s["subjects"]),
        "empty_subject_rate": ratio(s["empty_subjects"], s["subjects"]),
        "wrong_subject_ownership_rate": ratio(
            s["wrong_subject_owners"], s["known_subject_owners"]
        ),
    }


def main():
    parser = arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("phase", choices=("replay", "ladder"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = Archive(args)
    if args.phase == "replay":
        replay(archive, args.output)
    else:
        from ladder_scores import run

        run(archive, args.output)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
