"""Score verified TRAIN binding contrasts that already have frozen body crops."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch
from unary import extract

from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.common.torch_io import save_torch


def usable(output):
    return [
        r
        for r in iter_jsonl(output / "canonical-supported-text-contrasts.jsonl")
        if r["split"] == "train" and r["oracle"] is not None
    ]


def prepare(args):
    from inputs import load

    rows = usable(args.output)
    existing = load(args.root / "runs/rcr-bound-reader-20261206/gpu/native-text.pt")
    texts = {
        caption
        for row in rows
        for key in ("positive", "negative")
        for caption in extract(row[key])[0].captions
    }
    write_json(
        args.output / "canonical-train-prompts.json",
        {
            "missing": sorted(texts - set(existing["texts"])),
            "revision": existing["revision"],
            "archive_text_sha256": sha256_file(
                args.root / "runs/rcr-bound-reader-20261206/gpu/native-text.pt"
            ),
        },
    )


def encode(output):
    import json

    from diagnose import native_text

    from rcr.common.runtime import configure_determinism
    from rcr.proposed.nn.encoders import SIGLIP_REVISION

    path = output / "canonical-train-prompts.json"
    state = json.loads(path.read_text())
    assert state["revision"] == SIGLIP_REVISION
    torch.set_num_threads(2)
    configure_determinism()
    vectors, n_parameters = native_text(state["missing"])
    assert (
        vectors.shape == (len(state["missing"]), 768) and torch.isfinite(vectors).all()
    )
    save_torch(
        {
            "vectors": vectors,
            "texts": state["missing"],
            "parameters": n_parameters,
            "revision": SIGLIP_REVISION,
            "input_sha256": sha256_file(path),
        },
        output / "extra-native-text.pt",
    )
    print(
        "Frozen SigLIP 2 encoded",
        len(vectors),
        "additional TRAIN predicate strings",
        flush=True,
    )


def score(args):
    from audit_labels import read_canonical
    from audit_ladder import Archive
    from inputs import load
    from ladder_scores import NativeScores
    from prepare_unary import album_components
    from summarize_unary import Components, correctness
    from unary import joint_rename

    torch.set_num_threads(2)
    archive = Archive(args)
    native = NativeScores(archive)
    output = args.output
    cache = output / "extra-native-text.pt"
    text = load(cache)
    assert text["input_sha256"] == sha256_file(output / "canonical-train-prompts.json")
    assert text["revision"] == archive.crop["encoder"]["revision"]
    native.text.update(zip(text["texts"], text["vectors"], strict=True))
    data = read_canonical(args.root / "dataset/data/final")
    clusters = album_components([data.samples_by_id[k] for k in data.splits["train"]])

    @lru_cache(None)
    def geometry(image):
        return archive.det.load_geometry(archive.det.by_id[image])

    examples = []
    for g in usable(output):
        sample = data.samples_by_id[g["sample_id"]]
        image = g["target"]
        slot = torch.tensor([g["oracle"]])
        index = torch.tensor([archive.det.by_id[image]])
        raw, changed = [], []
        for q in (g["positive"], g["negative"]):
            raw.append(native.score(extract(q)[0], index, slot)[:, 0])
            variant, permutation = joint_rename(q)
            changed.append(
                native.score(extract(variant)[0], index, slot[:, permutation])[:, 0]
            )
        assert torch.allclose(
            torch.stack(raw), torch.stack(changed), atol=1e-6, rtol=0.0
        )
        n3, n4 = (raw[0] - raw[1]).tolist()
        if g["pure"]:
            assert abs(n4) <= 1e-6
        other_visible = 0
        for person, coordinates in zip(
            sample["subjects"], geometry(image)["boxes_pixel"][slot[0]], strict=True
        ):
            x, y, xx, yy = coordinates.tolist()
            ids = set(map(str, person["identity_ids"]))
            other_visible += any(
                str(b["identity_id"]) not in ids
                and x <= b["x"] + b["width"] / 2 <= xx
                and y <= b["y"] + b["height"] / 2 <= yy
                for b in data.gt_head_boxes_by_image[image]
            )
        examples.append(
            {
                "sample_id": g["sample_id"],
                "target": image,
                "primary_pure": g["pure"],
                "pilot_train_query": g["in_pilot"],
                "component": clusters[sample["query_image_id"].split("_", 1)[0]],
                "other_head_center_in_body_crop": other_visible,
                "N3_margin": n3,
                "N4_margin": n4,
                "margin_after_rename": (changed[0] - changed[1]).tolist(),
            }
        )
    scopes = {
        "all_two_parsed": examples,
        "all_pure": [r for r in examples if r["primary_pure"]],
        "new_train_pure": [
            r for r in examples if r["primary_pure"] and not r["pilot_train_query"]
        ],
        "pure_no_other_head_in_crop": [
            r
            for r in examples
            if r["primary_pure"] and r["other_head_center_in_body_crop"] == 0
        ],
        "pure_other_head_in_crop": [
            r
            for r in examples
            if r["primary_pure"] and r["other_head_center_in_body_crop"] > 0
        ],
    }
    report = {}
    for key, rows in scopes.items():
        bootstrap = Components([r["component"] for r in rows])
        if rows:
            n3 = [correctness(r["N3_margin"]) for r in rows]
            n4 = [correctness(r["N4_margin"]) for r in rows]
            report[key] = {
                "n": len(rows),
                "clusters": bootstrap.count,
                "N3_wins": n3.count(1.0),
                "N3_ties": n3.count(0.5),
                "N3_losses": n3.count(0.0),
                "N4_wins": n4.count(1.0),
                "N4_ties": n4.count(0.5),
                "paired_N3_N4_tie_half": bootstrap.estimate(
                    [a - b for a, b in zip(n3, n4, strict=True)]
                ),
            }
    write_json(
        output / "canonical-native-train.json",
        {
            "scope": "TRAIN oracle diagnostic on existing crops",
            "extra_native_text_sha256": sha256_file(cache),
            "rows": examples,
            "summary": report,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "encode", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    parser.add_argument(
        "--pilot",
        type=Path,
        default=Path("/Volumes/T9/runs/rcr-context-science-20261205/pilot-input"),
    )
    options = parser.parse_args()
    with torch.inference_mode():
        {"prepare": prepare, "encode": lambda a: encode(a.output), "score": score}[
            options.phase
        ](options)
