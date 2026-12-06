"""Build small semantic training and evaluation tensors on the locked shortlist."""

import argparse
import json
from pathlib import Path

import torch

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.conditions import condition
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_reasoner.diagnose import label_sets, load_artifact
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_reasoner.scorer import (
    FEATURES,
    INDEX,
    FeatureBank,
    ordered_reads,
)
from scripts.experiments.context_reasoner.supervision import slots_for


def read_pair(bank, row, evidence):
    return torch.stack(
        [
            ordered_reads(row[side], evidence, bank.vectors, bank.atomic)[0]
            for side in ("positive", "negative")
        ]
    )


class Pairs:
    def __init__(self, bank, canonical):
        self.bank = bank
        self.canonical = canonical
        self._labels = {}

    def labels(self, image):
        if image not in self._labels:
            self._labels[image] = align_identities(
                self.bank.detector.load_geometry(self.bank.detector.by_id[image]),
                self.canonical.gt_head_boxes_by_image.get(image, ()),
                settings={"head_iou": 0.50, "match_offset": 0.30},
            )
        return self._labels[image]

    def oracle(self, qid, image):
        if image not in self.bank.detector.by_id:
            return None
        return slots_for(self.canonical.samples_by_id[qid], self.labels(image))

    def evidence(self, image, slots, **kwargs):
        index = torch.tensor([self.bank.detector.by_id[image]])
        return self.bank.gather(index, torch.tensor([slots]), **kwargs)

    def contrasts(self, row, slots, *, use_controls):
        if slots is None:
            return None
        evidence = self.evidence(row["target"], slots)
        matrices = {"visual": read_pair(self.bank, row, evidence)}
        if use_controls:
            for control in ("visual_null", "text_only"):
                matrices[control] = read_pair(
                    self.bank, row, self.bank.controls(evidence, control)
                )
        return matrices


def pack_fit(pairs, rows):
    examples = []
    for row in rows:
        oracle = pairs.oracle(row["sample_id"], row["target"])
        read = pairs.contrasts(row, oracle, use_controls=True)
        if read is not None:
            examples.append(
                {
                    **read,
                    "sample_id": row["sample_id"],
                    "case": row["case"],
                    "target": row["target"],
                    "pure_swap": row["pure_swap"],
                    "directed_predicate": any(
                        edge.directed for edge in relations(row["positive"])
                    ),
                    "album_component": row["album_component"],
                    "review": row["review"],
                }
            )
    return examples


def pack_one(pairs, output, samples, dev):
    bank = pairs.bank
    shape = (*output["coarse_topm"].shape, 2, len(FEATURES))
    features = torch.zeros(shape)
    expanded = torch.zeros(shape[:2], dtype=torch.bool)
    has_union = expanded.clone()
    oracle_support, correct_target = expanded.clone(), expanded.clone()
    true_source = torch.zeros(len(samples), dtype=torch.bool)
    oracle = torch.zeros(shape) if dev else None
    predicted_pairs = []
    _, same_ids = label_sets(pairs.canonical, output, samples)
    frozen = output["complete_support"] & output["confidence"].gt(0)
    for i, row in enumerate(samples):
        qid = row["sample_id"]
        ids = frozen[i].nonzero().flatten()
        review = dev.get(qid)
        parsed, edges = condition(row), relations(row)
        if not len(ids) or (parsed is None and not edges and review is None):
            continue
        target = output["coarse_topm"][i, ids].tolist()
        images = [output["gallery_ids"][j] for j in target]
        image_rows = torch.tensor([bank.detector.by_id[img] for img in images])
        slots = output["target_slots"][i][ids].long()
        evidence = bank.gather(image_rows, slots, union=bool(edges))
        features[i, ids] = ordered_reads(row, evidence, bank.vectors, bank.atomic)
        expanded[i, ids] = parsed is not None or bool(edges)
        has_union[i, ids] = evidence.union_valid
        if not dev:
            continue
        source = pairs.oracle(qid, row["query_image_id"])
        if source is not None:
            membership = output["membership"][i, :2].gt(0)
            true_source[i] = bool(
                membership.sum(1).eq(1).all()
                and membership[torch.arange(2), source].all()
            )
        for j, image, gallery_index, slot in zip(
            ids.tolist(), images, target, slots.tolist(), strict=True
        ):
            if gallery_index not in same_ids[i]:
                continue
            gold = pairs.oracle(qid, image)
            if gold is None:
                continue
            oracle_support[i, j] = True
            correct_target[i, j] = slot == gold
            if slot == gold:
                oracle[i, j] = features[i, j]
            else:
                visual = pairs.evidence(image, gold, union=bool(edges))
                oracle[i, j] = ordered_reads(row, visual, bank.vectors, bank.atomic)[0]
        if review and review["target"] in images:
            j = images.index(review["target"])
            contrast = pairs.contrasts(review, slots[j].tolist(), use_controls=True)
            gold = pairs.oracle(qid, review["target"])
            predicted_pairs.append(
                {
                    **contrast,
                    "sample_id": qid,
                    "case": row["case_type"],
                    "pure_swap": review["pure_swap"],
                    "target": review["target"],
                    "correct_target": gold == slots[j].tolist(),
                    "correct_source": bool(true_source[i]),
                    "review": review["review"],
                    "oracle": pairs.contrasts(review, gold, use_controls=False),
                    "a4_pair_support": all(
                        condition(review[side]) is not None
                        for side in ("positive", "negative")
                    ),
                    "predicate_pair_support": any(
                        relations(review[side]) for side in ("positive", "negative")
                    ),
                }
            )
    base_mask = output["context_support"] & frozen
    new_bound = features[:, :, 0, INDEX["a4"]]
    new_unbound = features[:, :, :, INDEX["a4"]].mean(-1)
    differences = (
        float((new_bound - output["h_bound"]).abs().masked_fill(~base_mask, 0).max()),
        float(
            (new_unbound - output["h_unbound"]).abs().masked_fill(~base_mask, 0).max()
        ),
    )
    if max(differences) > 2e-5 or not bool((expanded | ~base_mask).all()):
        raise ValueError(f"A4 replay of cached features differs: {differences}")
    return {
        "features": features,
        "oracle": oracle,
        "expanded": expanded,
        "base_support": base_mask,
        "has_union": has_union,
        "oracle_support": oracle_support,
        "correct_target": correct_target,
        "true_source": true_source,
        "verified_predicted": predicted_pairs,
        "a4_max_abs": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "canonical",
        "detections",
        "crops",
        "scene",
        "request",
        "gpu",
        "supervision",
        "output",
    ):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--baseline", nargs=3, action="append", required=True)
    parser.add_argument("--atomic-bank", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    request = json.loads(args.request.read_text())
    artifact = torch.load(args.gpu, weights_only=True, map_location="cpu")
    supervision = json.loads(args.supervision.read_text())
    if (
        artifact["request_sha256"] != sha256_file(args.request)
        or request["supervision_sha256"] != sha256_file(args.supervision)
        or artifact["crop_sha256"] != sha256_file(args.crops / "index.pt")
    ):
        raise ValueError("assembled evidence differs from its locked inputs")
    detector = DetectionCache(args.detections)
    crops = CropCache(args.crops)
    crops.validate_detections(detector)
    scene = torch.load(args.scene, weights_only=True, map_location="cpu")["scene"]
    atomic = (
        torch.load(args.atomic_bank, weights_only=True, map_location="cpu")
        if args.atomic_bank
        else None
    )
    bank = FeatureBank(detector, crops, scene, request, artifact, atomic)
    pairs = Pairs(bank, load_rcr_data(args.canonical))
    fit = [] if atomic else pack_fit(pairs, supervision["examples"])
    dev = {row["sample_id"]: row for row in supervision["dev_examples"]}
    verified_oracle = {
        qid: pairs.contrasts(row, pairs.oracle(qid, row["target"]), use_controls=True)
        for qid, row in dev.items()
    }
    packed = {}
    for name, file, directory in args.baseline:
        digest = sha256_file(file)
        if digest not in request["baseline_sha256"].values():
            raise ValueError(
                "candidate or score fingerprint differs from feature capture"
            )
        output, _, samples = load_artifact(file, load_rcr_data(directory))
        packed[name] = pack_one(
            pairs, output, samples, dev if name.startswith("dev-") else {}
        )
        packed[name]["baseline_sha256"] = digest
        print(
            name,
            "A4 abs diff",
            packed[name]["a4_max_abs"],
            "predicted pairs",
            len(packed[name]["verified_predicted"]),
            flush=True,
        )
    torch.save(
        {
            "features": FEATURES,
            "fit": fit,
            "runs": packed,
            "dev_verified_oracle": verified_oracle,
            "dev_verified_total": len(dev),
            "dev_reviews": dev,
            "gpu_sha256": sha256_file(args.gpu),
            "supervision_sha256": sha256_file(args.supervision),
            "scene_sha256": sha256_file(args.scene),
            "atomic_sha256": sha256_file(args.atomic_bank)
            if args.atomic_bank
            else None,
        },
        args.output,
    )
    print("TRAIN verified pairs packed", len(fit), flush=True)


if __name__ == "__main__":
    main()
