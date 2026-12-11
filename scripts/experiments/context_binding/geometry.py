"""Prepare detection-only pair and bystander descriptors on the frozen slots."""

from functools import cache

import torch

from rcr.common.detection import DetectionCache
from scripts.experiments.context_binding.prepare import RUN, pair_train_layout
from scripts.experiments.context_binding.replay import COHORTS, SEEDS
from scripts.experiments.context_general.build_plan import PLAN
from scripts.experiments.context_optim.common import ROOT, Cohort, load_torch

WITNESSES = 6


class Images:
    def __init__(self, detections):
        self.det = detections
        self.boxes = cache(self._boxes)
        self.pair = cache(self._pair)

    def _boxes(self, image):
        det = self.det
        start, end = det.offsets[image : image + 2].tolist()
        w, h = det.image_sizes[image].tolist()
        scale = torch.tensor((w, h, w, h))
        body = det.boxes[start:end] / scale
        head = det.head_boxes[start:end] / scale
        valid = det.head_valid[start:end]
        area = (body[:, 2:] - body[:, :2]).prod(-1)
        order = sorted(
            range(len(body)), key=lambda k: (-float(area[k]), *body[k].tolist())
        )
        return body, head, valid, order

    def _pair(self, image, a, b):
        body, head, valid, order = self.boxes(image)
        slots = [a, b]
        others = [i for i in order if i not in slots][:WITNESSES]
        w = torch.zeros(WITNESSES, 5)
        if others:
            w[: len(others), :4] = body[others]
            w[: len(others), 4] = 1
        return torch.cat((body[slots], head[slots], valid[slots, None].float()), -1), w


def pack(rows, images, lookup):
    pair, other = zip(*(images.pair(*row) for row in rows), strict=True)
    return {
        "people": torch.stack(pair),
        "others": torch.stack(other),
        "detection_cache_id": lookup,
    }


def main():
    torch.set_num_threads(4)
    out = RUN / "geometry"
    out.mkdir(exist_ok=True)
    _, train_regions = pair_train_layout()
    det = DetectionCache(ROOT / "cache/detections")
    train = [(det.by_id[r["image_id"]], *r["slots"]) for r in train_regions]
    torch.save(pack(train, Images(det), det.cache_id), out / "fit.pt")
    pilot = Cohort("train", 0).det
    images = Images(pilot)
    for name in COHORTS:
        for seed in SEEDS:
            c = Cohort(name, seed)
            candidate = load_torch(PLAN / f"cands-{c.key}.pt")
            rows = []
            ints = candidate["ints"]
            for q in ints[:, 0].unique().tolist():
                indices = ints[ints[:, 0] == q, 1]
                gallery = c.images(q, indices).tolist()
                slots = c.output["target_slots"][q][indices].tolist()
                rows.extend(
                    (image, *pair) for image, pair in zip(gallery, slots, strict=True)
                )
            payload = pack(rows, images, pilot.cache_id)
            # Guard against slot/order and normalization drift relative to SGTS.
            torch.testing.assert_close(
                payload["people"][..., :4].flatten(1), candidate["geometry"]
            )
            torch.save(payload, out / f"{c.key}.pt")
            print(c.key, len(rows), flush=True)


if __name__ == "__main__":
    main()
