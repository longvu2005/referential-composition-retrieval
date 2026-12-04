"""Bind the frozen pilot pack to canonical labels and identify missing contrasts."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import torch

from rcr.common.data import (
    inference_sample,
    load_rcr_data,
    split_fingerprint,
    split_image_ids,
    split_samples,
)
from rcr.dataset.audit import negative_exclusions
from rcr.proposed.sampling import annotation_candidate_pools


def read(path):
    return torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sibling_contrasts(samples, excluded):
    """Index original queries sharing a reference and ordered Subject identities."""
    groups = defaultdict(list)
    for row in samples:
        subs = tuple(
            (s["subject_id"], tuple(sorted(map(str, s["identity_ids"]))))
            for s in row["subjects"]
        )
        groups[row["query_image_id"], row["case_type"], subs].append(row)

    pairs, by_query = [], defaultdict(set)
    for group in groups.values():
        for first, second in combinations(group, 2):
            if first["final_change"].casefold() == second["final_change"].casefold():
                continue
            a, b = (row["sample_id"] for row in (first, second))
            apos, bpos = (set(row["positive_image_ids"]) for row in (first, second))
            aneg = bpos - apos - excluded.get(a, set())
            bneg = apos - bpos - excluded.get(b, set())
            if not aneg or not bneg:
                continue
            pairs.append((a, b, first["case_type"]))
            by_query[a].update(aneg)
            by_query[b].update(bneg)
    return pairs, by_query


def train_metadata(rows, names, by_id, same_id, partial_id, excluded, contrast):
    packed = {}
    for item in rows:
        sid = item["sample"]
        row = by_id[sid]
        targets = [names[i] for i in item["target_ids"].tolist()]
        pos = set(row["positive_image_ids"])
        ids = set(same_id[sid])
        full = torch.tensor([t in pos for t in targets], dtype=torch.bool)
        same = torch.tensor([t in ids for t in targets], dtype=torch.bool)
        if not torch.equal(full, item["full"]) or not torch.equal(same, item["same"]):
            raise ValueError(f"Original labels differ from the frozen pack for {sid}")
        if row["query_image_id"] in targets:
            raise ValueError(f"Reference present in the shortlist for {sid}")
        known = torch.tensor(
            [t not in excluded.get(sid, ()) for t in targets], dtype=torch.bool
        )
        natural = torch.tensor(
            [t in contrast.get(sid, ()) for t in targets], dtype=torch.bool
        )
        partial = torch.tensor(
            [t in partial_id.get(sid, ()) for t in targets], dtype=torch.bool
        )
        packed[sid] = dict(
            known=known,
            natural=natural & known & same & ~full,
            partial_id=partial & ~same,
            targets=item["target_ids"],
        )
    return packed


def val_contrasts(rows, names, by_id, pairs, excluded):
    """Both directions of a natural contrast must be present in the frozen Top-M."""
    packed = {row["sample"]: row for row in rows}
    contrasts = []
    for a, b, case in pairs:
        if a not in packed or b not in packed:
            continue
        r, s = packed[a], packed[b]
        rm, sm = (
            {names[t]: i for i, t in enumerate(row["target_ids"].tolist())}
            for row in (r, s)
        )
        common = set(rm) & set(sm)
        active = {
            k
            for k in common
            if r["coverage"][rm[k]] > 0
            and s["coverage"][sm[k]] > 0
            and r["coarse"][rm[k]].isfinite()
            and s["coarse"][sm[k]].isfinite()
        }
        apos = set(by_id[a]["positive_image_ids"])
        bpos = set(by_id[b]["positive_image_ids"])
        u = sorted((apos - bpos) & active - excluded.get(b, set()))
        v = sorted((bpos - apos) & active - excluded.get(a, set()))
        if u and v:
            first = by_id[a]["target_image_id"]
            second = by_id[b]["target_image_id"]
            first = first if first in u else u[0]
            second = second if second in v else v[0]
            contrasts.append((a, rm[first], rm[second], b, sm[second], sm[first], case))
    return contrasts


def main(args):
    torch.set_num_threads(2)
    old = args.prior / "inputs"
    manifest = json.loads((old / "manifest.json").read_text())
    if manifest["synthetic_or_subject_swapped_examples"] != 0:
        raise ValueError("The pilot must contain original queries only")
    data = load_rcr_data(args.repo / "dataset/data/final")
    if split_fingerprint(data, "val") != manifest["dataset_sha256"]:
        raise ValueError("The canonical VAL export changed")
    train, val = (split_samples(data, split) for split in ("train", "val"))
    by_id = {row["sample_id"]: row for row in train + val}
    train_ids = {row["sample_id"] for row in train}
    val_ids = {row["sample_id"] for row in val}
    names = read(args.prior / "_work/cache/index.pt")["image_ids"]
    train_pack, dev, confirm = (
        read(old / f"{name}.pt") for name in ("train", "dev", "confirm")
    )
    if {r["album"] for r in dev} & {r["album"] for r in confirm}:
        raise ValueError("DEV and CONFIRM albums overlap")
    if not {r["sample"] for r in train_pack} <= train_ids:
        raise ValueError("Training pack contains out-of-split queries")
    if not {r["sample"] for r in dev + confirm} <= val_ids:
        raise ValueError("Validation pack contains out-of-split queries")
    public = json.loads((old / "queries.json").read_text())["samples"]
    if any(r != inference_sample(by_id[r["sample_id"]]) for r in public):
        raise ValueError("A frozen query differs from its original public fields")
    train_excluded, val_excluded = map(negative_exclusions, (train, val))
    train_pairs, natural = sibling_contrasts(train, train_excluded)
    val_pairs, _ = sibling_contrasts(val, val_excluded)
    wanted = [by_id[r["sample"]] for r in train_pack]
    same, partial = annotation_candidate_pools(
        data, wanted, split_image_ids(data, "train")
    )
    metadata = train_metadata(
        train_pack, names, by_id, same, partial, train_excluded, natural
    )
    contrasts = {
        key: val_contrasts(rows, names, by_id, val_pairs, val_excluded)
        for key, rows in (("dev", dev), ("confirm", confirm))
    }
    stats = {
        "train_queries": len(train_pack),
        "train_reciprocal_query_pairs": dict(
            Counter(case for _, _, case in train_pairs)
        ),
        "train_pack_usable_sibling_negatives": {
            case: sum(
                int(metadata[r["sample"]]["natural"].sum())
                for r in train_pack
                if r["case"] == case
            )
            for case in sorted({r["case"] for r in train_pack})
        },
        "train_pack_partial_id_negatives": sum(
            int(item["partial_id"].sum()) for item in metadata.values()
        ),
        "train_pack_excluded_disagreements": sum(
            int((~item["known"]).sum()) for item in metadata.values()
        ),
        "val_contrasts": {
            k: dict(Counter(row[-1] for row in values))
            for k, values in contrasts.items()
        },
        "synthetic_or_subject_swapped_examples": 0,
        "train_sha256": split_fingerprint(data, "train"),
        "val_sha256": manifest["dataset_sha256"],
        "source_revisions": manifest["source"],
        "checkpoint_sha256": {
            name: file_hash(old / f"{name}.pt") for name in ("v11", "v12")
        },
        "prior_pack_sha256": {
            name: file_hash(old / f"{name}.pt")
            for name in ("train", "dev", "confirm", "shared")
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(train=metadata, contrasts=contrasts, provenance=stats), args.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "prior", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
