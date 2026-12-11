"""Data plan for single-Subject queries (INDIVIDUAL and GROUP) of the unified reasoner.

A candidate binds the Subject to its member people (one for INDIVIDUAL, several
for GROUP) and keeps up to four other people of the same image as counterfactual
bindings. Cohort members come from the frozen pipeline (reference membership and
the partial Hungarian matches); canonical TRAIN members come from GT head
alignment on reviewed candidates.

Outputs under runs/rcr-context-general-20261207/plan/:
  people-plan.json(.gz)       new 768-px views to encode (people and images)
  single-texts.json           anonymized single-Subject sentences
  single-train.pt             canonical TRAIN groups (fit data)
  single-{cohort}-{seed}.pt   supported candidates of each cohort run
"""

import gzip
import json

import torch

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.dataset.text import CHANGE_PREFIX
from rcr.proposed.supervision import align_identities
from scripts.experiments.context_general.build_plan import MENTION, PLAN
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import ROOT, Cohort, detections
from scripts.experiments.context_optim.plan768 import person_boxes, resized, scale_box

MEMBERS, OTHERS, CAP = 6, 4, 60
COHORTS = ("train", "dev", "confirm", "extra")


def single_text(public, plural):
    """Anonymized single-Subject sentence; None unless exactly one Subject is named."""
    if len(public["subjects"]) != 1:
        return None
    body = " ".join(public["final_change"].split()).casefold()
    body = body.removeprefix(CHANGE_PREFIX).rstrip(" .;!?")
    noun = "a group of people" if plural else "a person"
    text, count = MENTION.subn(noun, body)
    return "a photo where " + text if count else None


class People:
    """Rows of person and image views, existing (768 plan) or newly planned."""

    def __init__(self):
        rows = json.loads((OPTIM / "regions/plan-768.json").read_text())["rows"]
        self.index, self.new = {}, []
        for k, row in enumerate(rows):
            kind = row["key"][0]
            if kind.endswith("person"):
                self.index[(kind.split("-")[0], row["key"][1], row["key"][2])] = k
            elif kind == "image":
                self.index[("image", row["key"][1])] = k
        self.base = len(rows)

    def add(self, key, path, size, views):
        if key not in self.index:
            self.index[key] = self.base + len(self.new)
            self.new.append(
                {"key": list(key), "path": path, "size": list(size), "views": views}
            )
        return self.index[key]

    def person(self, kind, image, slot, box, path, original):
        size, s = resized(original)
        views = [scale_box(b, s, size) for b in person_boxes(box)]
        return self.add((kind, image, slot), path, size, views)

    def image(self, path, original):
        size, _ = resized(original)
        whole = [0.0, 0.0, float(size[0]), float(size[1])]
        return self.add(("image", path), path, size, [whole, whole, whole])


def normalized(box, size):
    w, h = size
    return [box[0] / w, box[1] / h, box[2] / w, box[3] / h]


def others(boxes, members, limit=OTHERS):
    """Largest non-member people of an image."""
    rest = [k for k in range(len(boxes)) if k not in members]
    rest.sort(key=lambda k: -(boxes[k][2] - boxes[k][0]) * (boxes[k][3] - boxes[k][1]))
    return rest[:limit]


def pad(values, size):
    return list(values)[:size] + [-1] * max(0, size - len(values))


def cohort_runs(people, texts):
    det = detections()
    paths = json.loads((PLAN / "pilot-paths.json").read_text())
    for name in COHORTS:
        for seed in (0, 21):
            cohort = Cohort(name, seed)
            out = cohort.output
            ints, geometry = [], []
            for i, public in enumerate(cohort.public):
                if len(public["subjects"]) != 1:
                    continue
                refs = out["membership"][i][0].gt(0).nonzero().flatten()
                text = single_text(public, plural=len(refs) > 1)
                if text is None or not len(refs):
                    continue
                t = texts.setdefault(text, len(texts))
                matched = out["matched_indices"][i][:, refs].long()
                ids = matched.ge(0).any(-1).nonzero().flatten()
                images = cohort.images(i, ids).tolist()
                for m, image in zip(ids.tolist(), images, strict=True):
                    start, stop = int(det.offsets[image]), int(det.offsets[image + 1])
                    original = tuple(det.image_sizes[image].tolist())
                    boxes = det.boxes[start:stop].float().tolist()
                    members = sorted({s for s in matched[m].tolist() if s >= 0})
                    rows = [
                        people.person(
                            "eval", image, s, boxes[s], paths[image], original
                        )
                        for s in members[:MEMBERS]
                    ]
                    rest = [
                        people.person(
                            "eval", image, s, boxes[s], paths[image], original
                        )
                        for s in others(boxes, members)
                    ]
                    ints.append(
                        [
                            i,
                            m,
                            t,
                            people.image(paths[image], original),
                            *pad(rows, MEMBERS),
                            *pad(rest, OTHERS),
                        ]
                    )
                    geometry.append(normalized(boxes[members[0]], original))
            torch.save(
                {
                    "ints": torch.tensor(ints, dtype=torch.long),
                    "geometry": torch.tensor(geometry, dtype=torch.float32),
                    "shape": list(out["base_scores"].shape),
                    "columns": ["query", "m", "text", "image", "members", "others"],
                },
                PLAN / f"single-{name}-{seed}.pt",
            )
            print(name, seed, len(ints), "single-Subject candidates", flush=True)


def canonical_train(people, texts, uploaded):
    data = load_rcr_data(ROOT / "dataset/data/final")
    det = DetectionCache(ROOT / "cache/detections")
    samples = {s["sample_id"]: s for s in data.samples}
    labels_cache = {}

    def labels(image_id):
        if image_id not in labels_cache:
            labels_cache[image_id] = align_identities(
                det.load_geometry(det.by_id[image_id]),
                data.gt_head_boxes_by_image.get(image_id, []),
                settings={"head_iou": 0.5},
            )
        return labels_cache[image_id]

    ints, geometry, groups = [], [], []
    with open(ROOT / "dataset/data/work/positives/positive_set_input.jsonl") as handle:
        for line in handle:
            item = json.loads(line)
            sid = item["sample_id"]
            if not sid.startswith("train__") or item["case_type"] not in (
                "INDIVIDUAL",
                "GROUP",
            ):
                continue
            sample = samples.get(sid)
            if sample is None or len(sample["subjects"]) != 1:
                continue
            identities = sample["subjects"][0]["identity_ids"]
            text = single_text(inference_sample(sample), plural=len(identities) > 1)
            if text is None:
                continue
            positives = set(sample["positive_image_ids"])
            entries = []
            for candidate in item["candidates"][:CAP]:
                image_id = candidate["image_id"]
                path = f"train/{image_id}.jpg"
                if image_id == sample["query_image_id"] or path not in uploaded:
                    continue
                found = labels(image_id)
                members = [k for k, lab in enumerate(found) if lab in identities]
                if not members or len(members) > len(identities):
                    continue
                entries.append((image_id, path, members, image_id in positives))
            if not any(e[3] for e in entries) or all(e[3] for e in entries):
                continue
            t = texts.setdefault(text, len(texts))
            album = sid.split("__")[1].split("_", 1)[0]
            groups.append({"sample_id": sid, "case": item["case_type"], "album": album})
            for image_id, path, members, positive in entries:
                k = det.by_id[image_id]
                start, stop = int(det.offsets[k]), int(det.offsets[k + 1])
                original = tuple(det.image_sizes[k].tolist())
                boxes = det.boxes[start:stop].float().tolist()
                rows = [
                    people.person("train", image_id, s, boxes[s], path, original)
                    for s in members[:MEMBERS]
                ]
                rest = [
                    people.person("train", image_id, s, boxes[s], path, original)
                    for s in others(boxes, members)
                ]
                ints.append(
                    [
                        len(groups) - 1,
                        t,
                        people.image(path, original),
                        *pad(rows, MEMBERS),
                        *pad(rest, OTHERS),
                        int(positive),
                    ]
                )
                geometry.append(normalized(boxes[members[0]], original))
    torch.save(
        {
            "ints": torch.tensor(ints, dtype=torch.long),
            "geometry": torch.tensor(geometry, dtype=torch.float32),
            "groups": groups,
            "columns": ["group", "text", "image", "members", "others", "label"],
        },
        PLAN / "single-train.pt",
    )
    cases = [g["case"] for g in groups]
    print(
        "canonical TRAIN:",
        cases.count("INDIVIDUAL"),
        "INDIVIDUAL and",
        cases.count("GROUP"),
        "GROUP groups;",
        len(ints),
        "candidates",
        flush=True,
    )


def main():
    people, texts = People(), {}
    uploaded = {
        r["path"]
        for r in json.loads((OPTIM / "regions/plan-768.json").read_text())["rows"]
    }
    uploaded |= set((PLAN / "missing-768.txt").read_text().split())
    canonical_train(people, texts, uploaded)
    cohort_runs(people, texts)
    (PLAN / "single-texts.json").write_text(json.dumps(sorted(texts, key=texts.get)))
    (PLAN / "people-plan.json").write_text(
        json.dumps({"base": people.base, "rows": people.new})
    )
    with gzip.open(PLAN / "people-plan.json.gz", "wt") as handle:
        json.dump(
            {
                "rows": [
                    {"path": r["path"], "size": r["size"], "views": r["views"]}
                    for r in people.new
                ]
            },
            handle,
        )
    print(
        len(texts), "texts;", len(people.new), "new view rows (base", people.base, ")"
    )


if __name__ == "__main__":
    main()
