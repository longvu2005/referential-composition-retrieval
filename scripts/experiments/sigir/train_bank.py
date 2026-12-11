"""Assemble the TRAIN crop bank in canonical detection-row order.

Sources: vectors rebuilt on the RTX 4060 from lossless crops (crops/train-rebuilt.pt)
and the local production pilot crop cache for TRAIN images whose boxes are
identical. Writes crops/train-bank.pt: canonical rows of every TRAIN gallery
detection with FP16 body and head vectors and head validity.
"""

import torch

from rcr.common.detection import DetectionCache
from rcr.proposed.cache.crops import CropCache
from scripts.experiments.sigir.base import OUT, ROOT, canonical_detections


def main():
    det = canonical_detections()
    pack = torch.load(
        ROOT / "runs/rcr-acrr-20261207/inputs/train.pt", weights_only=False
    )
    total = int(det.offsets[-1])
    body = torch.zeros(total, 768, dtype=torch.float16)
    head = torch.zeros(total, 768, dtype=torch.float16)
    have = torch.zeros(total, dtype=torch.bool)
    have_head = torch.zeros(total, dtype=torch.bool)
    rebuilt = torch.load(OUT / "crops/train-rebuilt.pt", weights_only=True)
    body[rebuilt["body_rows"]] = rebuilt["body"]
    head[rebuilt["head_rows"]] = rebuilt["head"]
    have[rebuilt["body_rows"]] = True
    have_head[rebuilt["head_rows"]] = True
    pilot_det = DetectionCache(
        "/Volumes/T9/runs/rcr-context-science-20261205/pilot-input/cache/detections"
    )
    pilot = CropCache(ROOT / "runs/rcr-siglip2-identity-pilot-20261205/crop-cache")
    pilot.validate_detections(pilot_det)
    reused = 0
    for image_id in pack["gallery_ids"]:
        k = pilot_det.by_id.get(image_id)
        if k is None:
            continue
        i = det.by_id[image_id]
        a, b = int(det.offsets[i]), int(det.offsets[i + 1])
        c, d = int(pilot_det.offsets[k]), int(pilot_det.offsets[k + 1])
        if b - a != d - c or not bool((det.boxes[a:b] == pilot_det.boxes[c:d]).all()):
            continue
        if bool(have[a:b].all()):
            continue
        body[a:b], head[a:b] = pilot.body[c:d], pilot.head[c:d]
        have[a:b] = True
        have_head[a:b] = pilot.head_valid[c:d]
        reused += 1
    index = torch.tensor([det.by_id[g] for g in pack["gallery_ids"]])
    rows = torch.cat(
        [
            torch.arange(int(det.offsets[i]), int(det.offsets[i + 1]))
            for i in index.tolist()
        ]
    )
    missing = int((~have[rows]).sum())
    head_gap = int((have_head[rows] != det.head_valid[rows].bool()).sum())
    print(
        "TRAIN rows",
        len(rows),
        "missing body",
        missing,
        "head-validity mismatches",
        head_gap,
        "pilot images reused",
        reused,
    )
    if missing or head_gap:
        raise ValueError("TRAIN crop bank is incomplete")
    torch.save(
        {
            "rows": rows,
            "body": body[rows].clone(),
            "head": head[rows].clone(),
            "head_valid": have_head[rows].clone(),
        },
        OUT / "crops/train-bank.pt",
    )


if __name__ == "__main__":
    main()
