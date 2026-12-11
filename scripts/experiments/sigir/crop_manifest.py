"""Priority manifest of TRAIN detections whose crop vectors must be rebuilt.

Order: candidate images of RELATIONAL, DUAL and GROUP queries, then candidate
images of INDIVIDUAL queries, then the rest of the TRAIN gallery. Images whose
detections already have production vectors in the local pilot crop cache (same
boxes) are skipped. Writes runs/rcr-sigir-20261208/crops/manifest.json with the
ordered image ids, cut into chunks of about CHUNK crops.
"""

import json

import torch

from rcr.common.detection import DetectionCache
from rcr.proposed.cache.crops import CropCache

ROOT = "/Volumes/T9/referential-composition-retrieval"
OUT = f"{ROOT}/runs/rcr-sigir-20261208/crops"
PILOT = f"{ROOT}/runs/rcr-siglip2-identity-pilot-20261205"
CHUNK = 1500


def main():
    det = DetectionCache(f"{ROOT}/cache/detections")
    pilot_det = DetectionCache(
        "/Volumes/T9/runs/rcr-context-science-20261205/pilot-input/cache/detections"
    )
    CropCache(f"{PILOT}/crop-cache").validate_detections(pilot_det)
    pilot_index = {name: i for i, name in enumerate(pilot_det.image_ids)}
    pack = torch.load(
        f"{ROOT}/runs/rcr-acrr-20261207/inputs/train.pt", weights_only=False
    )

    def covered(image_id):
        k = pilot_index.get(image_id)
        if k is None:
            return False
        i = det.by_id[image_id]
        a = det.boxes[int(det.offsets[i]) : int(det.offsets[i + 1])]
        b = pilot_det.boxes[int(pilot_det.offsets[k]) : int(pilot_det.offsets[k + 1])]
        return a.shape == b.shape and bool((a == b).all())

    tiers = [[], [], []]
    seen = set()

    def add(tier, image_id):
        if image_id not in seen:
            seen.add(image_id)
            tiers[tier].append(image_id)

    for query in pack["queries"]:
        tier = 1 if query["case"] == "INDIVIDUAL" else 0
        for record in query["records"]:
            add(tier, record[0])
    for image_id in pack["gallery_ids"]:
        add(2, image_id)
    chunks, stats = [], []
    for tier, images in enumerate(tiers):
        kept = [g for g in images if not covered(g)]
        counts = [
            int(det.offsets[det.by_id[g] + 1] - det.offsets[det.by_id[g]]) for g in kept
        ]
        stats.append(
            {"images": len(images), "to_encode": len(kept), "crops": sum(counts)}
        )
        current, size = [], 0
        for g, n in zip(kept, counts, strict=True):
            if n == 0:
                continue
            current.append(g)
            size += n
            if size >= CHUNK:
                chunks.append({"tier": tier, "images": current})
                current, size = [], 0
        if current:
            chunks.append({"tier": tier, "images": current})
    json.dump({"chunks": chunks, "tiers": stats}, open(f"{OUT}/manifest.json", "w"))
    print(json.dumps(stats), "chunks", len(chunks))


if __name__ == "__main__":
    main()
