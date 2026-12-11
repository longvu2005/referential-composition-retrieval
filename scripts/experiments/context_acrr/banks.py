"""Batch frozen SigLIP evidence in canonical gallery/detection order."""

import torch
import torch.nn.functional as F


def index_rows(values):
    return {value: i for i, value in enumerate(values)}


class Evidence:
    def __init__(self, visual_path, text_path, device, *, extra_text=None):
        visual = torch.load(str(visual_path), weights_only=True, mmap=True)
        text = torch.load(str(text_path), weights_only=True, mmap=True)
        if extra_text is not None:
            extra = torch.load(str(extra_text), weights_only=True, mmap=True)
            if extra["policy"] != text["policy"] or set(text["text"]) & set(
                extra["text"]
            ):
                raise ValueError(
                    "supplemental text must use the same policy and new keys"
                )
            text["text"] = text["text"] + extra["text"]
            text["starts"] = torch.cat(
                (text["starts"], extra["starts"][1:] + text["starts"][-1])
            )
            for field in ("owners", "tokens", "native"):
                text[field] = torch.cat((text[field], extra[field]), dim=0)
        self.device = device
        self.gallery = index_rows(visual["image_ids"])
        self.available = visual["available"]
        self.offsets = visual["offsets"]
        self.counts = self.offsets.diff()
        self.scene = visual["scene"].to(device)
        self.person = visual["person"].to(device)
        self.region_valid = visual["region_valid"].to(device)
        self.coordinates = visual["coordinates"].to(device)
        self.visual_id = visual["cache_id"]
        self.texts = index_rows(text["text"])
        self.starts = text["starts"]
        self.lengths = self.starts.diff()
        self.text_owners = text["owners"].to(device)
        self.tokens = text["tokens"].to(device)
        self.native = text["native"].to(device)

    def text(self, indices, owners):
        size = self.lengths[indices]
        local = torch.arange(int(size.max()))
        mask = local[None] < size[:, None]
        flat = self.starts[indices, None] + local[None]
        flat = flat.masked_fill(~mask, 0).to(self.device)
        mask = mask.to(self.device)
        owners = owners.to(self.device)
        pointers = self.text_owners[flat][:, None, :] == owners[:, :, None]
        pointers &= owners[:, :, None].gt(0) & mask[:, None]
        return self.tokens[flat], mask, pointers

    def world(self, images):
        count = self.counts[images]
        positions = torch.arange(max(1, int(count.max())))
        valid = positions[None] < count[:, None]
        flat = (self.offsets[images, None] + positions).masked_fill(~valid, 0)
        flat = flat.to(self.device)
        valid = valid.to(self.device) & self.region_valid[flat]
        return (
            self.person[flat],
            self.scene[images.to(self.device)],
            self.coordinates[flat],
            valid,
        )

    def native_score(self, scene, texts):
        return (F.normalize(scene.float()) * self.native[texts.to(self.device)]).sum(-1)


def assignment_mask(slots, valid):
    """Map ragged per-role slots to a disjoint set mask, dropping private NULLs."""
    width = valid.shape[1]
    index = slots.to(valid.device)
    result = torch.zeros(
        (*index.shape[:2], width + 1), dtype=torch.bool, device=valid.device
    )
    result.scatter_(2, index.masked_fill(index.lt(0), width).long(), True)
    return result[..., :width] & valid[:, None]


def slot_tensor(rows):
    width = max((len(part) for row in rows for part in row), default=1)
    return torch.tensor(
        [
            [
                part + [-1] * (width - len(part))
                for part in [*row, *([[]] * (2 - len(row)))]
            ]
            for row in rows
        ],
        dtype=torch.int16,
    )


def subject_tensor(rows):
    return torch.tensor([row + [0] * (2 - len(row)) for row in rows])
