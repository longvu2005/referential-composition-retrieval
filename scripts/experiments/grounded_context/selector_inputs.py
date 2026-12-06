"""Pack TRAIN selector supervision and public-only archived query inputs."""

import argparse
import hashlib
from collections import Counter, defaultdict
from functools import cache

import torch
from audit_labels import read_canonical
from audit_ladder import Archive, arguments
from cohorts import load_cohort
from inputs import read
from selector_model import relative_positions, selectors

from rcr.common.data import inference_sample, split_fingerprint
from rcr.common.io import sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.proposed.supervision import align_identities


def pack(args):
    archive = Archive(args)
    root = args.root / "dataset/data/final"
    policy = read(args.output / "protocol.json")
    canonical = read_canonical(root)
    torch.set_num_threads(2)
    names = args.cohorts
    groups = defaultdict(list)
    if "fit" in names:
        for qid in canonical.splits["train"]:
            row = canonical.samples_by_id[qid]
            if row["query_image_id"] in archive.det.by_id and all(
                len(s["identity_ids"]) == 1 for s in row["subjects"]
            ):
                groups["fit"].append(row)
    fingerprints = {
        "fit": {
            path: sha256_file(root / path)
            for path in (
                "manifest.json",
                "samples.jsonl",
                "gallery.jsonl",
                "images.jsonl",
                "head_boxes.jsonl",
                "splits/train.txt",
            )
        }
    }
    for name in sorted(set(names) - {"fit"}):
        data, groups[name], split = load_cohort(archive.pilot, archive.extra, name)
        fingerprints[name] = split_fingerprint(data, split)

    @cache
    def geometry(image):
        return archive.det.load_geometry(archive.det.by_id[image])

    @cache
    def labels(image):
        if canonical.images_by_id[image]["path"].split("/")[0] != "train":
            raise ValueError("Only TRAIN references may enter selector supervision")
        return align_identities(
            geometry(image), canonical.gt_head_boxes_by_image[image]
        )

    requests = {name: [] for name in names}
    texts = {"": 0}
    counts = Counter()
    for name in names:
        for row in groups[name]:
            public = inference_sample(row)
            parsed = selectors(public)
            image = public["query_image_id"]
            if parsed is None or (name != "fit" and len(parsed) != 2):
                continue
            if not len(geometry(image)["boxes_pixel"]):
                continue
            item = {
                "query_id": public["sample_id"],
                "image": archive.det.by_id[image],
                "texts": [
                    [texts.setdefault(prompt, len(texts)) for prompt in prompts]
                    for prompts, _ in parsed
                ],
                "cues": [cue for _, cue in parsed],
            }
            if name == "fit":
                truth = labels(image)
                gold = [str(s["identity_ids"][0]) for s in row["subjects"]]
                if any(truth.count(person) > 1 for person in gold):
                    continue
                slot = [
                    truth.index(person) if person in truth else -1 for person in gold
                ]
                item.update(
                    gold=slot,
                    known=[value is not None for value in truth],
                    cal=int(
                        hashlib.sha256(image.split("_")[0].encode()).hexdigest(), 16
                    )
                    % policy["grounding"]["holdout_album_modulus"]
                    == 0,
                )
                counts[f"{'calibration' if item['cal'] else 'fit'}/{len(parsed)}"] += 1
                counts["train_rows_with_all_selectors_visible"] += int(min(slot) >= 0)
            requests[name].append(item)
    image_indices = sorted(
        {item["image"] for rows in requests.values() for item in rows}
    )
    positions = {}
    for index in image_indices:
        item = geometry(archive.det.image_ids[index])
        wh = torch.tensor(item["image_size"]).repeat(2)
        first, last = archive.det.offsets[index : index + 2].tolist()
        coords, ranks = relative_positions(
            item["boxes_pixel"].float() / wh,
            item["head_boxes_pixel"].float() / wh,
            item["head_valid"],
        )
        positions[index] = {
            "start": first,
            "stop": last,
            "coords": coords,
            "ranks": ranks,
        }
    dest = args.output / args.filename
    save_torch(
        {
            "groups": requests,
            "texts": list(texts),
            "positions": positions,
            "counts": dict(counts),
            "fingerprints": {k: fingerprints[k] for k in names},
            "detection_cache_id": archive.det.cache_id,
            "crop_index_sha256": archive.d["crop_index_sha256"],
            "encoder": archive.crop["encoder"],
        },
        dest,
    )
    write_json(
        dest.with_suffix(".json"),
        {
            "request_sha256": sha256_file(dest),
            "supervision": dict(counts),
            "queries": {name: len(values) for name, values in requests.items()},
            "unique_prompts": len(texts),
            "fingerprints": {k: fingerprints[k] for k in names},
        },
    )
    print(
        "Packed selector rows",
        {k: len(v) for k, v in requests.items()},
        dict(counts),
        flush=True,
    )


if __name__ == "__main__":
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("--cohorts", nargs="+", default=["fit", "train", "dev"])
    cli.add_argument("--filename", default="selector-inputs.pt")
    pack(cli.parse_args())
