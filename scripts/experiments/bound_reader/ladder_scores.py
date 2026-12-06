"""Run the fixed-scoring oracle ladder and save per-candidate failure masks."""

import gzip
import json
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from audit_ladder import (
    ARMS,
    FAILURES,
    FAMILIES,
    Matcher,
    Truth,
    audit_pairs,
    pair_arms,
    reference_counts,
    summarize_ref,
    summarize_scope,
)
from cohorts import load_cohort
from inputs import load, read
from prepare_unary import NAMES, SEEDS, album_components
from summarize_unary import Components, correctness
from unary import extract, joint_rename, matrix, reduce_scores

from rcr.common.data import inference_sample
from rcr.common.io import sha256_file, write_json


class NativeScores:
    def __init__(self, archive):
        self.offsets = archive.det.offsets
        self.body = F.normalize(archive.crop["body"].float(), dim=-1)
        path = archive.bound / "gpu/native-text.pt"
        text = load(path)
        assert text["model"] == archive.crop["encoder"]["model"]
        assert text["revision"] == archive.crop["encoder"]["revision"]
        assert (
            sha256_file(path)
            == read(archive.bound / "gpu/gpu-both.json")["native_text_sha256"]
        )
        self.text = dict(zip(text["texts"], text["vectors"], strict=True))

    def score(self, parsed, images, slots):
        valid = slots.ge(0)
        packed = (self.offsets[images, None] + slots.clamp_min(0)).clamp_max(
            len(self.body) - 1
        )
        vision = self.body[packed].masked_fill(~valid[:, :, None], 0)
        text = torch.stack([self.text[p] for p in parsed.captions])
        values = matrix(text[None].expand(len(images), -1, -1), vision, valid)
        return torch.stack(
            [reduce_scores(values, len(text), bound=bound) for bound in (True, False)]
        )


def named_counts(out, mask, scope):
    s = Counter(pairs=int(mask.sum()))
    for key in (
        "use",
        "gated",
        "complete",
        "correct_complete",
        "structural_complete",
        "structural_correct",
        "right",
        "physical_right",
        "linked",
        "possible",
        "exact",
        "available_target_ids",
        "annotated_target_ids",
    ):
        s[key] = int(out[key][mask].sum())
    s["gate_only_fallback"] = int((out["use"] & ~out["gated"] & mask).sum())
    s["zero_subject_match"] = int(((out["counts"] == 0).any(1) & mask).sum())
    s["multiple_matches"] = int(((out["counts"] > 1).any(1) & mask).sum())
    s["pairs_required_ids"] = int(scope[mask].sum())
    s["full_id_exact"] = int((out["structural_correct"] & scope & mask).sum())
    bits, first = out["flags"][mask], out["first"][mask]
    for i, issue in enumerate(FAILURES):
        s[f"flag/{issue}"] = int(((bits & (1 << i)) != 0).sum())
        s[f"first/{issue}"] = int((first == i + 1).sum())
    s["first/clear"] = int((first == 0).sum())
    return s


def same_image(encoder, spec, index, image, out, parsed):
    before, _ = extract(spec["positive"])
    after, _ = extract(spec["paired"]["negative"])
    slots = out["slots"][index : index + 1]
    return {
        "text_supported": before is not None and after is not None,
        "predicates": [
            list(parse.captions) for parse in (before, after) if parse is not None
        ],
        "scores": paired_scores(encoder, before, after, spec, image, slots)
        if parsed and before and after and out["use"][index]
        else None,
    }


def paired_scores(encoder, positive, negative, spec, image, slots):
    texts = (positive, negative)
    images = image.reshape(1)
    raw = torch.cat([encoder.score(parse, images, slots) for parse in texts], dim=1)
    renamed_pos, order = joint_rename(spec["positive"])
    renamed_neg, neg_order = joint_rename(spec["paired"]["negative"])
    assert order == neg_order
    renamed = torch.cat(
        [
            encoder.score(extract(query)[0], images, slots[:, order])
            for query in (renamed_pos, renamed_neg)
        ],
        dim=1,
    )
    assert torch.allclose(raw, renamed, atol=1e-6, rtol=0.0)
    swapped = torch.cat(
        [encoder.score(parse, images, slots.flip(1)) for parse in texts], dim=1
    )
    assert torch.equal(raw[1], swapped[1])
    if spec["primary"] and all(
        parse.captions == texts[j - 1].captions[::-1] for j, parse in enumerate(texts)
    ):
        assert torch.allclose(raw[0], swapped[0].flip(0), atol=1e-6, rtol=0.0)
    return {
        "original": raw.tolist(),
        "rename": renamed.tolist(),
        "appearance_swap": swapped.tolist(),
    }


def arrays(n, width):
    shape = (len(ARMS), n, width)
    buffers = {
        key: torch.zeros(shape, dtype=torch.bool)
        for key in (
            "use",
            "gated",
            "complete",
            "correct_complete",
            "structural_complete",
            "structural_correct",
        )
    }
    buffers.update(
        {
            "first": torch.zeros(shape, dtype=torch.uint8),
            "flags": torch.zeros(shape, dtype=torch.int16),
            "slots": torch.full((*shape, 2), -1, dtype=torch.int16),
            "H": torch.zeros((len(ARMS), 2, n, width)),
            "relax_collapse": torch.zeros(shape, dtype=torch.bool),
            "same_id": torch.zeros((n, width), dtype=torch.bool),
            "full": torch.zeros((n, width), dtype=torch.bool),
            "coverage": torch.zeros((n, width)),
        }
    )
    return buffers


def collect(
    archive, encoder, truth, output, family, seed, name, data, rows, predictor, prior
):
    fixed, _ = archive.fixed(family, name, seed)
    n, width = fixed["base"].shape
    result = arrays(n, width)
    ref = defaultdict(Counter)
    counts = defaultdict(Counter)
    checks = Counter()
    gallery_positions = {im: i for i, im in enumerate(fixed["gallery_ids"])}
    id_images = {
        im: {
            str(head["identity_id"]) for head in data.gt_head_boxes_by_image.get(im, [])
        }
        for im in fixed["gallery_ids"]
    }
    identities = annotation_index(data, archive.det, truth.codes)
    bindings, positives = [], []
    for i, sample in enumerate(rows):
        qid = sample["sample_id"]
        row = fixed["rows"][qid]
        public = inference_sample(sample)
        parsed, reason = extract(public)
        members = row["membership"]
        query = row["query_index"]
        groups, labels, gt = truth.query(sample, query)
        qdupes = truth.duplicated[query, : len(labels)]
        qconflict = truth.head_link_conflict[query, : len(labels)]
        known_target = row["targets"].tolist()
        spec = prior["rows"][qid]
        extra_names = set(sample["positive_image_ids"])
        if spec["paired"]:
            extra_names.add(spec["paired"]["target"])
        more = sorted(
            {archive.det.by_id[image] for image in extra_names} - set(known_target)
        )
        targets = torch.tensor(known_target + more)
        target_names = [archive.det.image_ids[j] for j in targets.tolist()]
        assert all(im in gallery_positions for im in target_names)
        target_labels = truth.labels[targets, : int(truth.counts[targets].max())]
        target_flags = (
            truth.duplicated[targets] | truth.head_link_conflict[targets]
        ).any(1)
        target_annotation = [identities[targets[:, None], group] for group in groups]
        needed = {str(pid) for s in sample["subjects"] for pid in s["identity_ids"]}
        same_id = torch.tensor([needed <= id_images[im] for im in target_names])
        full = torch.tensor([im in sample["positive_image_ids"] for im in target_names])
        result["full"][i] = full[:width]
        result["same_id"][i] = same_id[:width]
        joined = {image: j for j, image in enumerate(target_names)}
        pure = spec["paired"] is not None and spec["primary"]
        binding_index = joined[spec["paired"]["target"]] if spec["paired"] else None
        binding = (
            {
                "sample_id": qid,
                "component": spec["component"],
                "case": sample["case_type"],
                "primary": pure,
                "target": spec["paired"]["target"],
                "arms": {},
            }
            if spec["paired"]
            else None
        )
        arm_data, coverage, replay = pair_arms(
            predictor,
            query,
            targets,
            members,
            row["assignment"].long(),
            row["coverage"],
            labels,
            target_labels,
            gt,
        )
        result["coverage"][i] = coverage[:width]
        checks.update(replay)
        if name == "train" and i == 0:
            assert len(labels) == members.shape[1]
        per_arm = {}
        for a, (arm, (membership, assignment)) in enumerate(arm_data.items()):
            assert arm == ARMS[a]
            for case in ("all", sample["case_type"]):
                ref[arm, case].update(reference_counts(membership, groups, labels, gt))
                ref[arm, case].update(
                    detection_slots=len(labels),
                    duplicate_slots=int(qdupes.sum()),
                    confirmed_or_conflicting_head_links=int(qconflict.sum()),
                )
            selected = membership.gt(0).any(0)
            ref_flags = (selected | gt.any(0)) & (qdupes | qconflict)
            stats = audit_pairs(
                membership,
                assignment,
                groups,
                labels,
                target_labels,
                gt,
                target_flags | bool(ref_flags.any()),
                parsed,
                coverage.gt(0),
                target_annotation=target_annotation,
            )
            if binding is not None:
                score_pair = same_image(
                    encoder, spec, binding_index, targets[binding_index], stats, parsed
                )
                b = binding_index
                values = score_pair["scores"]
                if (
                    values
                    and stats["correct_complete"][b]
                    and values["original"][0][0] < values["original"][0][1] - 1e-6
                ):
                    stats["flags"][b] |= 1 << 11
                    if stats["first"][b] == 0:
                        stats["first"][b] = 12
                binding["arms"][arm] = {
                    **score_pair,
                    "support": bool(values),
                    "complete": bool(stats["complete"][b] and values),
                    "correct_complete": bool(stats["correct_complete"][b] and values),
                    "gated": bool(stats["gated"][b] and values),
                    "counts": stats["counts"][b].tolist(),
                    "slots": stats["slots"][b].tolist(),
                    "flags": int(stats["flags"][b]),
                    "first": int(stats["first"][b]),
                    "archived_coverage": float(coverage[b]),
                }
            for case in ("all", sample["case_type"]):
                in_top = torch.arange(len(targets)).lt(width)
                scopes = {
                    "top500": in_top,
                    "id_top500": same_id & in_top,
                    "full_all": full,
                    "full_top500": full & in_top,
                    "full_parser": full & bool(parsed),
                }
                for scope, mask in scopes.items():
                    counts[arm, case, scope].update(named_counts(stats, mask, same_id))
            for key in (
                "use",
                "gated",
                "complete",
                "correct_complete",
                "structural_complete",
                "structural_correct",
                "first",
                "flags",
            ):
                result[key][a, i] = stats[key][:width]
            result["slots"][a, i, :, : len(groups)] = stats["slots"][:width].short()
            result["relax_collapse"][a, i] = (
                bool(parsed) & stats["structural_complete"][:width]
            )
            if parsed and stats["use"][:width].any():
                use = stats["use"][:width]
                result["H"][a, :, i, use] = encoder.score(
                    parsed, targets[:width][use], stats["slots"][:width][use]
                )
            per_arm[arm] = (stats, membership, assignment)
        if binding:
            bindings.append(binding)
        for image in sample["positive_image_ids"]:
            j = joined[image]
            positives.append(
                {
                    "query": qid,
                    "reference": sample["query_image_id"],
                    "image": image,
                    "case": sample["case_type"],
                    "parser": reason,
                    "top500": j < width,
                    "archived_assignment": j < len(known_target),
                    "coverage": float(coverage[j]),
                    "detector_clean": not any(
                        bool(per_arm["O0"][0]["flags"][j] & (1 << k)) for k in (0, 1)
                    ),
                    "arms": {
                        arm: {
                            "counts": stats["counts"][j].tolist(),
                            "complete": bool(stats["complete"][j]),
                            "correct_complete": bool(stats["correct_complete"][j]),
                            "use": bool(stats["use"][j]),
                            "gated": bool(stats["gated"][j]),
                            "structural_complete": bool(
                                stats["structural_complete"][j]
                            ),
                            "flags": int(stats["flags"][j]),
                            "first": int(stats["first"][j]),
                        }
                        for arm, (stats, _, _) in per_arm.items()
                    },
                }
            )
    output_file = output / f"evidence-{family}-{name}-{seed}.npz"
    if family == "D":
        with np.load(archive.bound / "gpu" / f"native-{name}-{seed}.npz") as previous:
            use = result["gated"][0]
            assert np.array_equal(use.numpy(), previous["supported"])
            assert np.array_equal(
                result["slots"][0][use].numpy(), previous["slots"][use.numpy()]
            )
            delta = result["H"][0][:, use] - torch.from_numpy(
                previous["h"][2:][:, use.numpy()]
            )
            assert not len(delta.flatten()) or float(delta.abs().max()) < 1e-6
            checks["N3_N4_max_abs_diff"] = (
                float(delta.abs().max()) if delta.numel() else 0.0
            )
    np.savez_compressed(output_file, **{k: v.numpy() for k, v in result.items()})
    for suffix, batch in (("full-positives", positives), ("binding", bindings)):
        with gzip.open(
            output / f"{suffix}-{family}-{name}-{seed}.json.gz", "wt"
        ) as stream:
            json.dump(batch, stream, ensure_ascii=False)
    write_json(
        output / f"support-{family}-{name}-{seed}.json",
        {
            "archive_matcher_replay": dict(checks),
            "failure_codes": {str(i + 1): issue for i, issue in enumerate(FAILURES)},
            "reference": {
                arm: {
                    case: summarize_ref(ref[arm, case])
                    for case in {case for _, case in ref}
                }
                for arm in ARMS
            },
            "targets": {
                arm: {
                    case: {
                        scope: summarize_scope(counts[arm, case, scope])
                        for scope in {scope for _, _, scope in counts}
                    }
                    for case in {case for _, case, _ in counts}
                }
                for arm in ARMS
            },
            "candidate_coordinates": (
                f"{family}-{seed}-{name}/frozen_candidates.pt ordered rows and Top-500"
            ),
        },
    )
    print(
        "Ladder",
        family,
        name,
        seed,
        "candidate matcher replay",
        dict(checks),
        flush=True,
    )
    return positives, bindings


def accumulator(rows, common, arm, scorer):
    count = Counter(total=len(rows))
    weighted = {}
    for row in rows:
        record = row["arms"][arm]
        values = record["scores"]
        count["support"] += record["support"]
        count["complete"] += record["complete"]
        count["correct_complete"] += record["correct_complete"]
        count["fallback"] += not record["support"]
        count["gated"] += record["gated"]
        group = row["sample_id"]
        scores = []
        if values:
            for variant in ("original", "rename"):
                p, n = values[variant][scorer]
                scores.append(correctness(p - n))
            count["win"] += sum(x == 1.0 for x in scores) / 2
            count["observed_tie"] += sum(x == 0.5 for x in scores) / 2
            count["loss"] += sum(x == 0.0 for x in scores) / 2
        if group in common:
            weighted[group] = sum(scores) / 2 if scores else 0.5
    den, total = count["support"], count["total"]
    record = dict(count)
    record.update(
        {
            "conditional_accuracy": count["win"] / den if den else None,
            "end_to_end_accuracy": count["win"] / total if total else None,
            "ties_with_fallback": count["observed_tie"] + count["fallback"],
            "tie_half_accuracy": (
                count["win"] + 0.5 * (count["observed_tie"] + count["fallback"])
            )
            / total
            if total
            else None,
        }
    )
    return record, weighted


def binding_report(batches, component):
    report = {}
    contrasts = (("O1", "O0"), ("O2", "O1"), ("O1b", "O0"), ("O2", "O0"))
    for label, fn in (
        ("primary_all", lambda p: p["primary"]),
        (
            "primary_detector_resolved",
            lambda p: p["primary"] and p["arms"]["O2"]["complete"],
        ),
        ("all_verified_text_pairs", lambda p: True),
    ):
        selected = {
            seed: [r for r in batch if fn(r)] for seed, batch in batches.items()
        }
        by_seed = {}
        for seed, rows in selected.items():
            support = {
                r["sample_id"]
                for r in rows
                if all(a["support"] for a in r["arms"].values())
            }
            by_seed[seed] = {"common_support": sorted(support), "metrics": {}}
            for a in ARMS:
                by_seed[seed]["metrics"][a] = {
                    s: accumulator(rows, support, a, j)[0]
                    for j, s in enumerate(("N3", "N4"))
                }
                by_seed[seed]["metrics"][a]["N3_common_support"] = accumulator(
                    [r for r in rows if r["sample_id"] in support], support, a, 0
                )[0]
        pairwise = {}
        qids = sorted({r["sample_id"] for rows in selected.values() for r in rows})
        if qids:
            bootstrap = Components([component[q] for q in qids])
            for a, b in contrasts:
                paired = []
                for seed in SEEDS:
                    aa = accumulator(selected[seed], set(qids), a, 0)[1]
                    bb = accumulator(selected[seed], set(qids), b, 0)[1]
                    paired.append(
                        [aa[q] - bb[q] if q in aa and q in bb else np.nan for q in qids]
                    )
                pairwise[f"{a}-{b}_tie_half"] = bootstrap.estimate(paired)
        report[label] = {"per_seed": by_seed, "paired": pairwise}
    return report


def dual_support(batches):
    results = {}
    names = {
        "dual_full": lambda r: r["case"] == "DUAL",
        "dual_unary_full": lambda r: r["case"] == "DUAL" and r["parser"] == "supported",
        "relational_full": lambda r: r["case"] == "RELATIONAL",
    }
    for key, filt in names.items():
        details = {seed: [r for r in rows if filt(r)] for seed, rows in batches.items()}
        block = {
            "denominator": len(details[0]),
            "parser": dict(Counter(r["parser"] for r in details[0])),
            "detector_clean": sum(r["detector_clean"] for r in details[0]),
            "arms": {},
        }
        for arm in ARMS:
            entry = {"counts": {}, "index_by_seed": {}}
            for seed, rows in details.items():
                fields = (
                    "structural_complete",
                    "complete",
                    "correct_complete",
                    "use",
                    "gated",
                )
                tokens = {
                    field: {
                        (r["query"], r["image"]) for r in rows if r["arms"][arm][field]
                    }
                    for field in fields
                }
                entry["counts"][seed] = {
                    field: len(ids) for field, ids in tokens.items()
                }
                entry["counts"][seed].update(
                    gated_complete=sum(
                        r["arms"][arm]["complete"] and r["arms"][arm]["gated"]
                        for r in rows
                    ),
                    complete_top500=sum(
                        r["top500"] and r["arms"][arm]["complete"] for r in rows
                    ),
                    duplicate_matched_subject=sum(
                        max(r["arms"][arm]["counts"]) > 1 for r in rows
                    ),
                    count_histogram=dict(
                        Counter(str(r["arms"][arm]["counts"]) for r in rows)
                    ),
                )
                entry["index_by_seed"][seed] = tokens
            entry["intersection"] = {
                f: len(entry["index_by_seed"][0][f] & entry["index_by_seed"][21][f])
                for f in fields
            }
            entry["complete_pairs"] = {
                seed: sorted(block["complete"])
                for seed, block in entry.pop("index_by_seed").items()
            }
            block["arms"][arm] = entry
        results[key] = block
    return results


def run(archive, output):
    assert read(output / "replay.json")["status"] == "PASS"
    all_data = {name: load_cohort(archive.pilot, archive.extra, name) for name in NAMES}
    prior = read(archive.bound / "p0-inputs.json")
    truth = Truth(archive.det, all_data["train"][0])
    native = NativeScores(archive)
    components = album_components(
        [row for _, rows, _ in all_data.values() for row in rows]
    )
    component = {
        r["sample_id"]: components[r["query_image_id"].split("_", 1)[0]]
        for _, rows, _ in all_data.values()
        for r in rows
    }
    result = {}
    for family in FAMILIES:
        temp = {name: ({}, {}) for name in NAMES}
        for seed in SEEDS:
            predictor = Matcher(archive, family, seed)
            for name, (data, rows, _) in all_data.items():
                positives, binding = collect(
                    archive,
                    native,
                    truth,
                    output,
                    family,
                    seed,
                    name,
                    data,
                    rows,
                    predictor,
                    prior[name],
                )
                temp[name][0][seed], temp[name][1][seed] = positives, binding
        result[family] = {
            name: {
                "positive_support": dual_support(positives),
                "binding": binding_report(binding, component),
            }
            for name, (positives, binding) in temp.items()
        }
        write_json(output / "ladder-summary.json", result)


def annotation_index(data, detector, codes):
    """Map annotated identity presence independently of detector alignment."""
    index = torch.zeros((len(detector.image_ids), len(codes) + 1), dtype=torch.bool)
    for i, image in enumerate(detector.image_ids):
        ids = [
            codes[str(head["identity_id"])]
            for head in data.gt_head_boxes_by_image.get(image, [])
        ]
        if ids:
            index[i, ids] = True
    return index
