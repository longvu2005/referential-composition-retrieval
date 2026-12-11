"""Box readings of two-Subject candidates and the learned text-geometry terms.

For every candidate whose two Subjects are both assigned, the union box of each
Subject's people (normalized by the image size) feeds the frozen light head of
the earlier campaign (heads/rel-mixed, fitted on TRAIN-large, no parser):
  directed    tanh(A delta) . P (view_1 - view_2): flips when the people swap
  undirected  (B s) . (Q sentence): symmetric layout evidence
Only boxes and Subject views enter; no crop vector. Stored next to the set
readings as readings/geo-<cohort>-<seed>.pt.

Usage: python -m scripts.experiments.sigir.georead <val|train|dev>
"""

import sys

import torch

from rcr.common.data import inference_sample
from scripts.experiments.context_general.heads import geometry_features, load_head
from scripts.experiments.research_base.single import target_membership
from scripts.experiments.sigir.base import (
    GENERAL,
    OUT,
    canonical_detections,
    pilot_runs,
    val_runs,
)
from scripts.experiments.sigir.setread import Texts


def detection_table(run):
    if run.name == "val":
        det = canonical_detections()
    else:
        from scripts.experiments.context_optim.common import detections

        det = detections()
    index = torch.tensor([det.by_id[g] for g in run.output["gallery_ids"]])
    return det, index


@torch.inference_mode()
def read(run, texts, head):
    out = run.output
    det, index = detection_table(run)
    top = out["coarse_topm"].long()
    result = {
        "directed": torch.zeros(top.shape),
        "swapped": torch.zeros(top.shape),
        "undirected": torch.zeros(top.shape),
        "both": torch.zeros(top.shape, dtype=torch.bool),
    }
    for i, sample in enumerate(run.samples):
        public = inference_sample(sample)
        if len(public["subjects"]) != 2:
            continue
        views = texts.query(public, 1)
        if views is None:
            continue
        subject_views, full = views
        images = index[top[i]]
        start, count = (
            det.offsets[images],
            det.offsets[images + 1] - det.offsets[images],
        )
        slot = torch.arange(max(1, int(count.max())))
        valid = slot[None] < count[:, None]
        rows = (start[:, None] + slot).masked_fill(~valid, 0)
        size = det.image_sizes[images].float()  # [500,2] width, height
        boxes = det.boxes[rows].float() / torch.cat((size, size), -1)[:, None]
        allocation = target_membership(
            out["membership"][i, :2], out["matched_indices"][i], valid
        )
        both = allocation.any(-1).all(-1)
        low = boxes[:, None, :, :2].masked_fill(~allocation[..., None], 9.0).amin(2)
        high = boxes[:, None, :, 2:].masked_fill(~allocation[..., None], -9.0).amax(2)
        union = torch.cat((low, high), -1)  # [500,2,4]
        anti, sym = geometry_features(union.flatten(1)[both])
        role = (subject_views[0] - subject_views[1]).expand(len(anti), -1)
        sentence = full.expand(len(anti), -1)
        _, gain = head.mix(sentence)
        result["directed"][i, both] = gain * head.directed(role, anti)
        result["swapped"][i, both] = gain * head.directed(role, -anti)
        result["undirected"][i, both] = head.undirected(sentence, sym)
        result["both"][i] = both
    return result


def main():
    name = sys.argv[1]
    runs = val_runs(False) if name == "val" else pilot_runs(name, False)
    texts = Texts()
    state = torch.load(GENERAL / "heads/rel-mixed.pt", weights_only=False)["head"]
    head = load_head(state)
    for run in runs:
        geo = read(run, texts, head)
        torch.save(geo, OUT / f"readings/geo-{name}-{run.seed}.pt")
        use = geo["both"]
        print(
            name,
            run.seed,
            "candidates with both Subjects",
            int(use.sum()),
            "directed std %.3f undirected std %.3f"
            % (float(geo["directed"][use].std()), float(geo["undirected"][use].std())),
            flush=True,
        )


if __name__ == "__main__":
    main()
