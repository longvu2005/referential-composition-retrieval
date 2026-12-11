"""Raw person-level evidence of every Top-500 candidate.

For each reference person i owned by a Subject and each person j of the
candidate image (the P people most similar to any reference person):
  identity[i, j]   frozen D identity similarity (body and head projections)
  body[i, j]       cos(view of i's Subject, body crop of j)
  head[i, j]       cos(view of i's Subject, head crop of j; body if no head)
  assigned[i, j]   True if the frozen partial Hungarian linked i to j
Nothing is aggregated: a learned scorer reads these pairs directly.
Stored per cohort run in runs/rcr-sigir-20261208/person/<cohort>-<seed>.pt.

Usage: python -m scripts.experiments.sigir.personread <train|dev|val> ...
"""

import sys

import torch
import torch.nn.functional as F

from rcr.common.data import inference_sample
from rcr.proposed.identity import crop_representation, identity_similarity
from scripts.experiments.sigir.base import (
    BASE,
    OUT,
    canonical_detections,
    pilot_runs,
    val_runs,
)
from scripts.experiments.sigir.setread import Texts

REFS, PEOPLE = 4, 16


class People:
    """Crop vectors of a cohort gallery with row lookup per gallery position."""

    def __init__(self, run):
        ids = run.output["gallery_ids"]
        if run.name == "val":
            det = canonical_detections()
            saved = torch.load(OUT / "crops/val-production.pt", weights_only=True)
            lookup = torch.full((int(det.offsets[-1]),), -1)
            lookup[saved["rows"]] = torch.arange(len(saved["rows"]))
            body, head, valid = saved["body"], saved["head"], saved["head_valid"]
            offsets, self.remap = det.offsets, lookup
        else:
            from scripts.experiments.context_optim.common import crops, detections

            cache, det = crops(), detections()
            body, head, valid = cache.body, cache.head, cache.head_valid
            offsets, self.remap = cache.offsets, None
        self.by_id = det.by_id
        self.offsets = offsets
        index = torch.tensor([det.by_id[g] for g in ids])
        self.start, self.count = offsets[index], offsets[index + 1] - offsets[index]
        weights = torch.load(
            BASE / f"checkpoints/seed-{run.seed}/best.pt",
            map_location="cpu",
            weights_only=False,
        )["identity"]
        valid = valid.bool()
        self.identity = crop_representation(
            body, head, valid, (weights["body"], weights["head"])
        )
        self.body = F.normalize(body.float(), dim=-1)
        head = F.normalize(head.float(), dim=-1)
        self.head = torch.where(valid[:, None], head, self.body)

    def rows(self, raw):
        return raw if self.remap is None else self.remap[raw]


@torch.inference_mode()
def read(run):
    out, texts, people = run.output, Texts(), People(run)
    top = out["coarse_topm"].long()
    q, m = top.shape
    result = {
        k: torch.zeros(q, m, REFS, PEOPLE, dtype=torch.float16)
        for k in ("identity", "body", "head")
    }
    result["assigned"] = torch.zeros(q, m, REFS, PEOPLE, dtype=torch.bool)
    result["valid"] = torch.zeros(q, m, PEOPLE, dtype=torch.bool)
    result["reference"] = torch.zeros(q, REFS, dtype=torch.bool)
    for i, sample in enumerate(run.samples):
        public = inference_sample(sample)
        subjects = len(public["subjects"])
        if subjects not in (1, 2):
            continue
        owner = out["membership"][i, :subjects].gt(0)  # [S,R]
        views = texts.query(public, int(owner[0].sum()))
        pairs = owner.nonzero()[:REFS]  # (Subject, reference slot), Subject order first
        if views is None or not len(pairs):
            continue
        subject_views = views[0]
        first = int(people.offsets[people.by_id[sample["query_image_id"]]])
        ref_rows = people.rows(first + pairs[:, 1])
        if bool((ref_rows < 0).any()):
            continue
        sim = identity_similarity(
            "qd,td->qt", people.identity[ref_rows], people.identity, body_head=True
        )
        cond_body = subject_views[pairs[:, 0]] @ people.body.T  # [r,N]
        cond_head = subject_views[pairs[:, 0]] @ people.head.T
        count = people.count[top[i]]
        slot = torch.arange(max(1, int(count.max())))
        valid = slot[None] < count[:, None]  # [500,Pf]
        rows = people.rows(
            (people.start[top[i], None] + slot).masked_fill(
                ~valid, int(people.start[top[i][0]])
            )
        )
        rows = rows.clamp_min(0)
        a = (
            sim[:, rows].permute(1, 0, 2).masked_fill(~valid[:, None], -2.0)
        )  # [500,r,Pf]
        keep = a.amax(1).topk(min(PEOPLE, a.shape[-1]), dim=-1).indices  # [500,P]
        width, r = keep.shape[1], len(pairs)
        index = keep[:, None].expand(-1, r, -1)
        picked = rows.gather(1, keep)
        result["identity"][i, :, :r, :width] = a.gather(2, index).half()
        result["body"][i, :, :r, :width] = cond_body[:, picked].permute(1, 0, 2).half()
        result["head"][i, :, :r, :width] = cond_head[:, picked].permute(1, 0, 2).half()
        linked = out["matched_indices"][i][
            :, pairs[:, 1]
        ].long()  # [500,r] target slot or -1
        result["assigned"][i, :, :r, :width] = keep[:, None, :] == linked[:, :, None]
        result["valid"][i, :, :width] = valid.gather(1, keep)
        result["reference"][i, :r] = True
    return result


def main():
    (OUT / "person").mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        runs = val_runs(False) if name == "val" else pilot_runs(name, False)
        for run in runs:
            data = read(run)
            torch.save(data, OUT / f"person/{name}-{run.seed}.pt")
            ref = data["reference"]
            assigned = data["assigned"].any(-1)[
                ref[:, None].expand(-1, data["valid"].shape[1], -1)
            ]
            print(
                name,
                run.seed,
                "queries with references",
                int(ref.any(1).sum()),
                "of",
                len(ref),
                "| link kept among the 16 people: %.4f"
                % float(assigned.float().mean()),
                flush=True,
            )


if __name__ == "__main__":
    main()
