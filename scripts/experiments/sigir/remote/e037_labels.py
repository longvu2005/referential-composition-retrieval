"""E037: annotated identity of every detection in TRAIN images, for assignment supervision.

The Bound Assignment Energy (BAE) can be supervised directly on TRAIN: reference person
r should be assigned to the image person carrying the same annotated identity. This
writes one integer identity code per detection row of the bank's common table (-1 when
unknown or outside TRAIN images). Only images of the TRAIN split are labelled; VAL and
TEST images stay -1, so nothing here can reach a VAL or TEST score.

Usage: python e037_labels.py <out.pt>
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from e023_diagnose import FINAL, detection_labels  # noqa: E402

from rcr.common.data import load_rcr_data, split_image_ids  # noqa: E402

BANK = Path("/dev/shm/rcr-sigir-e022")


def main():
    common = torch.load(str(BANK / "common.pt"), map_location="cpu")
    data = load_rcr_data(FINAL)
    train = set(split_image_ids(data, "train"))
    images = [k for k, name in enumerate(common["image_ids"]) if name in train]
    labels = detection_labels(common, data, images)
    codes, out = {}, torch.full((int(common["offsets"][-1]),), -1, dtype=torch.long)
    for row, label in labels.items():
        if label is None:
            continue
        out[row] = codes.setdefault(str(label), len(codes))
    torch.save({"label": out, "train_images": len(images), "identities": len(codes)}, sys.argv[1])
    print(f"TRAIN images {len(images)}, labelled detections {int((out >= 0).sum())}, identities {len(codes)}")


if __name__ == "__main__":
    main()
