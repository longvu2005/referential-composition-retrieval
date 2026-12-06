"""Bind the annotation catalog and fixed mining to the experiment cohorts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from rcr.common.data import inference_sample, load_rcr_data, split_fingerprint, split_samples
from rcr.common.io import iter_jsonl, sha256_file, write_json
from rcr.dataset.audit import negative_exclusions
from rcr.dataset.context_pairs import normalize_negative_change, pair_inputs
from rcr.proposed.nn.pointers import canonical_subject_ids, condition_pointers
from rcr.proposed.ranking import mine_hard_negatives
from rcr.proposed.sampling import identity_candidate_pools
from rcr.proposed.train import _verified_assignments

from inputs import read


def load_cohort(pilot, extra, name):
    folder = extra if name == "extra" else pilot / ("confirm" if name == "confirm" else "dev")
    split = "train" if name == "train" else "val"
    data = load_rcr_data(folder)
    return data, split_samples(data, split), split


def pair_kind(sample, negative):
    original, original_map = condition_pointers(sample)
    changed, changed_map = condition_pointers(negative)
    slot_count = len(sample["subjects"])
    if (
        slot_count == 2 and original == changed
        and [1 - slot for slot, _, _ in original_map] == [slot for slot, _, _ in changed_map]
    ):
        return "pure"
    return "rewrite"


def vetted_rows(data, rows, split, catalog):
    ids = {row["sample_id"]: row for row in rows}
    expected = {
        row["sample_id"]: row["pair_id"]
        for row in pair_inputs(
            rows, data.images_by_id.values(),
            [head for group in data.gt_head_boxes_by_image.values() for head in group],
            {split: list(ids)},
        )
    }
    pairs = {}
    for row in catalog:
        qid = row.get("sample_id")
        if qid not in ids or row["split"] != split or row["status"] != "verified":
            continue
        source = ids[qid]
        if (
            row["pair_id"] != expected.get(qid)
            or any(row[key] != source[key] for key in ("query_image_id", "target_image_id", "case_type"))
            or row["target_image_id"] not in source["positive_image_ids"]
            or qid in pairs
        ):
            raise ValueError(f"{qid}: stale or duplicate verified annotation")
        change = normalize_negative_change(row["negative_change"], source["final_change"])
        negative = {**inference_sample(source), "final_change": change}
        pairs[qid] = {
            "pair_id": row["pair_id"], "target": row["target_image_id"],
            "negative": negative, "kind": pair_kind(source, negative),
        }
    return pairs


def compositional_groups(rows, pairs):
    """Require two independent review rows with exactly reversed labels."""
    lookup = defaultdict(list)
    for sample in rows:
        qid = sample["sample_id"]
        if qid not in pairs:
            continue
        canonical = canonical_subject_ids(inference_sample(sample))
        positive = condition_pointers(canonical)
        negative = condition_pointers(pairs[qid]["negative"])
        # Keep lexical condition and pointer sequence, including repeated mentions.
        signature = lambda result: (result[0], tuple(slot for slot, _, _ in result[1]))
        key = (
            sample["query_image_id"], canonical["final_desc"].casefold(),
            tuple(tuple(sorted(map(str, subject["identity_ids"]))) for subject in sample["subjects"]),
        )
        lookup[key].append((qid, sample["target_image_id"], signature(positive), signature(negative)))
    groups = []
    for reviewed in lookup.values():
        for i, (a, image_a, q1, q2) in enumerate(reviewed):
            for b, image_b, b1, b2 in reviewed[i + 1:]:
                if image_a != image_b and (q1, q2) == (b2, b1):
                    groups.append([a, b])
    return groups


def load_pairs(path, data, split):
    manifest = read(path)
    if manifest["fingerprint"] != split_fingerprint(data, split):
        raise ValueError("Verified pairs belong to a different export")
    return manifest["pairs"]


def annotations(samples, fixed, data, pairs, cache):
    identities = identity_candidate_pools(data, samples, fixed["gallery_ids"])
    excluded = negative_exclusions(samples)
    pools = mine_hard_negatives(samples, fixed, identities, excluded)
    verified = _verified_assignments(
        samples, cache, fixed, {key: pair["negative"] for key, pair in pairs.items()}, identities
    )
    return identities, excluded, pools, verified


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("--pilot", "--extra", "--catalog", "--output"):
        cli.add_argument(flag, type=Path, required=True)
    cli.add_argument("--cohorts", nargs="+", default=["train", "dev"])
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = list(iter_jsonl(args.catalog))
    for name in args.cohorts:
        data, rows, split = load_cohort(args.pilot, args.extra, name)
        pairs = vetted_rows(data, rows, split, catalog)
        groups = compositional_groups(rows, pairs)
        stats = dict(Counter(pair["kind"] for pair in pairs.values()))
        write_json(args.output / f"catalog-{name}.json", {
            "fingerprint": split_fingerprint(data, split),
            "catalog_sha256": sha256_file(args.catalog),
            "pairs": pairs, "groups": groups, "counts": stats,
        })
        print(name, "verified pairs", stats, "complete reviewed 2x2", len(groups), flush=True)


if __name__ == "__main__":
    main()
