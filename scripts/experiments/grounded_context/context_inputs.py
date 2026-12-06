"""Pack public predicates and independently verified TRAIN text-pair targets."""

import argparse
from collections import Counter
from dataclasses import asdict
from functools import cache

import torch
from audit_labels import published_provenance, read_canonical
from audit_ladder import Archive, arguments
from cohorts import load_cohort, vetted_rows
from conditions import condition

from rcr.common.data import inference_sample, split_fingerprint
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.proposed.supervision import align_identities


def condition_record(parsed, texts):
    return {
        "text": [texts.setdefault(p, len(texts)) for p in parsed.prompts],
        "spatial": parsed.cues,
        "edges": [asdict(edge) for edge in parsed.edges],
    }


def pack(args):
    torch.set_num_threads(2)
    archive = Archive(args)
    root = args.root / "dataset/data/final"
    canonical = read_canonical(root)
    training = [canonical.samples_by_id[key] for key in canonical.splits["train"]]
    catalog = [
        row
        for row in iter_jsonl(root / "context_pairs.jsonl")
        if row["split"] != "test"
    ]
    pairs = {
        split: vetted_rows(
            canonical, [canonical.samples_by_id[k] for k in ids], split, catalog
        )
        for split, ids in canonical.splits.items()
    }
    verified, provenance = published_provenance(root, canonical, catalog, pairs)
    texts = {"": 0}
    cohorts, examples, fingerprints = {}, [], {}
    numbers = Counter()

    @cache
    def training_labels(image):
        assert canonical.images_by_id[image]["path"].split("/")[0] == "train"
        return align_identities(
            archive.det.load_geometry(archive.det.by_id[image]),
            canonical.gt_head_boxes_by_image[image],
        )

    if "fit" in args.cohorts:
        for row in training:
            qid = row["sample_id"]
            pair = pairs["train"].get(qid)
            if pair is None or qid not in verified:
                continue
            if row["target_image_id"] not in archive.det.by_id:
                continue
            if len(row["subjects"]) != 2 or any(
                len(s["identity_ids"]) != 1 for s in row["subjects"]
            ):
                continue
            positive, negative = (
                condition(inference_sample(row)),
                condition(pair["negative"]),
            )
            if positive is None or negative is None or positive == negative:
                continue
            image = row["target_image_id"]
            known = training_labels(image)
            owners = [str(s["identity_ids"][0]) for s in row["subjects"]]
            if any(known.count(owner) != 1 for owner in owners):
                continue
            examples.append(
                {
                    "sample_id": qid,
                    "image": archive.det.by_id[image],
                    "slots": [known.index(owner) for owner in owners],
                    "positive": condition_record(positive, texts),
                    "negative": condition_record(negative, texts),
                    "album": image.split("_")[0],
                    "source": verified[qid],
                    "kind": pair["kind"],
                    "case": row["case_type"],
                }
            )
            numbers[f"fit/{row['case_type']}/{pair['kind']}"] += 1
    for name in sorted(set(args.cohorts) - {"fit"}):
        data, rows, split = load_cohort(archive.pilot, archive.extra, name)
        fingerprints[name] = split_fingerprint(data, split)
        cohorts[name] = {}
        for row in rows:
            public = inference_sample(row)
            parsed = condition(public)
            if parsed is None:
                continue
            qid = row["sample_id"]
            item = {"positive": condition_record(parsed, texts)}
            pair = pairs[split].get(qid)
            if pair and qid in verified:
                negative = condition(pair["negative"])
                if (
                    negative
                    and negative != parsed
                    and pair["target"] in archive.det.by_id
                ):
                    item["paired"] = {
                        "negative": condition_record(negative, texts),
                        "image": archive.det.by_id[pair["target"]],
                        "kind": pair["kind"],
                        "source": verified[qid],
                    }
            cohorts[name][qid] = item
            numbers[f"{name}/parsed/{row['case_type']}"] += 1
            numbers[f"{name}/horizontal"] += int(
                any(e.kind == "horizontal" for e in parsed.edges)
            )
            numbers[f"{name}/paired"] += int("paired" in item)
    write_json(
        args.output / args.filename,
        {
            "texts": list(texts),
            "train": examples,
            "cohorts": cohorts,
            "fingerprints": fingerprints,
            "counts": dict(numbers),
            "detection_cache_id": archive.det.cache_id,
            "crop_index_sha256": archive.d["crop_index_sha256"],
            "encoder": archive.crop["encoder"],
            "source": {
                "canonical_export": {
                    key: sha256_file(root / key)
                    for key in (
                        "manifest.json",
                        "samples.jsonl",
                        "gallery.jsonl",
                        "head_boxes.jsonl",
                        "context_pairs.jsonl",
                        "splits/train.txt",
                    )
                },
                "label_audit": provenance,
            },
        },
    )
    print("Context inputs", dict(numbers), "unique prompts", len(texts), flush=True)


if __name__ == "__main__":
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("--cohorts", nargs="+", default=["fit", "train", "dev"])
    cli.add_argument("--filename", default="context-inputs.json")
    pack(cli.parse_args())
