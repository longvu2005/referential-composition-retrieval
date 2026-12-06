"""Shared data plan for the general Context Reasoner arms.

Text: the change sentence with every ``Subject k`` mention replaced by the same
phrase ``a person``; the character span of each mention is kept as a binding
mask. No clause splitting or predicate rules are applied.

Visual: candidates point to rows of the 768-px region plan of
``rcr-context-optim-20261207`` (person crops, pair union crops, full images),
with the two body boxes as continuous geometry.

Outputs under runs/rcr-context-general-20261207/plan/:
  texts.json                      anonymized texts and mention spans
  trainlarge.pt                   TRAIN-large candidate groups (fit data)
  cands-{cohort}-{seed}.pt        context-support candidates of each cohort run
  pairs-{cohort}-{seed}.pt        verified caption pairs on their target candidate
"""

import json
import re

import torch

from rcr.common.data import inference_sample, load_rcr_data
from rcr.dataset.text import CHANGE_PREFIX
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import ROOT, Cohort, detections

RUN = ROOT / "runs/rcr-context-general-20261207"
PLAN = RUN / "plan"
CATALOGS = ROOT / "runs/rcr-subject-bound-20261205"
MENTION = re.compile(r"\b(?:the members of\s+)?subject\s+(\d+)\b", re.IGNORECASE)
COHORTS = ("train", "dev", "confirm", "extra")


def anonymize(public):
    """Anonymized text and mention spans [start, end, slot]; None unless 2 Subjects."""
    ids = {str(s["subject_id"]): i for i, s in enumerate(public["subjects"])}
    if len(ids) != 2:
        return None
    change = " ".join(public["final_change"].split()).casefold()
    body = change.removeprefix(CHANGE_PREFIX).rstrip(" .;!?")
    out, spans, pos = "a photo where ", [], 0
    for match in MENTION.finditer(body):
        if match[1] not in ids:
            return None
        out += body[pos : match.start()]
        start = len(out)
        out += "a person"
        spans.append([start, len(out), ids[match[1]]])
        pos = match.end()
    out += body[pos:]
    return {"text": out, "spans": spans} if spans else None


class Rows:
    """Index of the 768-px region plan rows by person, pair and image key."""

    def __init__(self):
        rows = json.loads((OPTIM / "regions/plan-768.json").read_text())["rows"]
        self.person, self.pair, self.image = {}, {}, {}
        for k, row in enumerate(rows):
            kind = row["key"][0]
            if kind.endswith("pair"):
                a, b = row["key"][2], row["key"][3]
                self.pair[(kind.split("-")[0], row["key"][1], min(a, b), max(a, b))] = k
            elif kind.endswith("person"):
                self.person[(kind.split("-")[0], row["key"][1], row["key"][2])] = k
            else:
                self.image[row["key"][1]] = k
        self.count = len(rows)

    def lookup(self, kind, image, slots, path):
        a, b = slots
        return [
            self.person[(kind, image, a)],
            self.person[(kind, image, b)],
            self.pair[(kind, image, min(a, b), max(a, b))],
            self.image[path],
        ]


class Texts:
    def __init__(self):
        self.items, self.index = [], {}

    def add(self, key, public):
        if key in self.index:
            return self.index[key]
        parsed = anonymize(public)
        if parsed is None:
            return None
        self.index[key] = len(self.items)
        self.items.append({"key": key, **parsed})
        return self.index[key]


def cohort_runs(texts, rows):
    det = detections()
    paths = {
        r["image"]: r["path"]
        for r in json.loads((OPTIM / "regions/plan.json").read_text())["rows"]
    }
    for name in COHORTS:
        catalog = json.loads((CATALOGS / f"catalog-{name}.json").read_text())["pairs"]
        for seed in (0, 21):
            cohort = Cohort(name, seed)
            out = cohort.output
            ints, geometry = [], []
            for i, public in enumerate(cohort.public):
                t = texts.add(f"q:{cohort.samples[i]['sample_id']}", public)
                ids = cohort.context[i].nonzero().flatten()
                if t is None or not len(ids):
                    continue
                images = cohort.images(i, ids).tolist()
                slots = out["target_slots"][i][ids].tolist()
                for m, image, pair in zip(ids.tolist(), images, slots, strict=True):
                    ints.append(
                        [i, m, t, *rows.lookup("eval", image, pair, paths[image])]
                    )
                    geometry.append(box_pair(det, image, pair))
            torch.save(
                {
                    "ints": torch.tensor(ints, dtype=torch.long),
                    "geometry": torch.tensor(geometry, dtype=torch.float32),
                    "shape": list(out["base_scores"].shape),
                    "columns": [
                        "query",
                        "m",
                        "text",
                        "person_a",
                        "person_b",
                        "pair",
                        "image",
                    ],
                },
                PLAN / f"cands-{name}-{seed}.pt",
            )
            pairs = verified_pairs(cohort, catalog, texts, rows, det, paths)
            torch.save(pairs, PLAN / f"pairs-{name}-{seed}.pt")
            print(
                name,
                seed,
                len(ints),
                "candidates;",
                len(pairs["ints"]),
                "verified pairs",
            )


def box_pair(det, image, pair):
    start = int(det.offsets[image])
    w, h = (float(v) for v in det.image_sizes[image])
    boxes = []
    for slot in pair:
        x0, y0, x1, y1 = (float(v) for v in det.boxes[start + slot])
        boxes += [x0 / w, y0 / h, x1 / w, y1 / h]
    return boxes


def verified_pairs(cohort, catalog, texts, rows, det, paths):
    index = {s["sample_id"]: i for i, s in enumerate(cohort.samples)}
    gallery = {g: j for j, g in enumerate(cohort.output["gallery_ids"])}
    ints, geometry = [], []
    for sid, pair in catalog.items():
        i = index.get(sid)
        if i is None:
            continue
        top = cohort.output["coarse_topm"][i].tolist()
        hits = [j for j, g in enumerate(top) if g == gallery.get(pair["target"])]
        if not hits or not bool(cohort.context[i, hits[0]]):
            continue
        m = hits[0]
        positive = texts.add(f"q:{sid}", cohort.public[i])
        negative = texts.add(f"neg:{sid}", pair["negative"])
        if positive is None or negative is None:
            continue
        image = int(cohort.images(i, torch.tensor([m]))[0])
        slots = cohort.output["target_slots"][i][m].tolist()
        kind = 1 if pair["kind"] == "pure" else 0
        refs = rows.lookup("eval", image, slots, paths[image])
        ints.append([i, m, positive, negative, *refs, kind])
        geometry.append(box_pair(det, image, slots))
    return {
        "ints": torch.tensor(ints, dtype=torch.long).reshape(-1, 9),
        "geometry": torch.tensor(geometry, dtype=torch.float32).reshape(-1, 8),
        "columns": [
            "query",
            "m",
            "positive",
            "negative",
            "person_a",
            "person_b",
            "pair",
            "image",
            "pure",
        ],
    }


def train_large(texts, rows):
    plan = json.loads((OPTIM / "regions/plan-train-large.json").read_text())
    data = load_rcr_data(ROOT / "dataset/data/final")
    samples = {s["sample_id"]: s for s in data.samples}
    ints, geometry, groups = [], [], []
    for query in plan["queries"]:
        public = inference_sample(samples[query["sample_id"]])
        t = texts.add(f"q:{query['sample_id']}", public)
        if t is None:
            continue
        album = query["sample_id"].split("__")[1].split("_", 1)[0]
        groups.append(
            {"sample_id": query["sample_id"], "case": query["case"], "album": album}
        )
        for entry in query["entries"]:
            row = plan["rows"][entry["row"]]
            refs = rows.lookup("train", row["image_id"], row["slots"], row["path"])
            w, h = row["size"]
            boxes = [
                v / s
                for body in row["bodies"]
                for v, s in zip(body, (w, h, w, h), strict=True)
            ]
            ints.append([len(groups) - 1, t, *refs, int(entry["positive"])])
            geometry.append(boxes)
    torch.save(
        {
            "ints": torch.tensor(ints, dtype=torch.long),
            "geometry": torch.tensor(geometry, dtype=torch.float32),
            "groups": groups,
            "columns": [
                "group",
                "text",
                "person_a",
                "person_b",
                "pair",
                "image",
                "label",
            ],
        },
        PLAN / "trainlarge.pt",
    )
    print("TRAIN-large", len(groups), "groups", len(ints), "candidates")


def main():
    PLAN.mkdir(parents=True, exist_ok=True)
    rows, texts = Rows(), Texts()
    train_large(texts, rows)
    cohort_runs(texts, rows)
    (PLAN / "texts.json").write_text(json.dumps(texts.items))
    print(len(texts.items), "texts;", rows.count, "visual rows")


if __name__ == "__main__":
    main()
