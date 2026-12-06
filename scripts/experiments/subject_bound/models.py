"""Experiment adapters for the locked pointer and archived CLS comparisons."""
import importlib.util
import sys
from dataclasses import dataclass

import torch
from torch import nn

from rcr.common.detection import DetectionCache
from rcr.proposed.cache.scene import SceneCache, SceneEvidence
from rcr.proposed.nn.binding import EvidenceBinding
from rcr.proposed.nn.composition import StructuredComposition
from rcr.proposed.nn.reasoning import FineReasoner
from rcr.proposed.nn.subject_bound import SubjectBoundReasoner

from inputs import load


class Evidence:
    """Pack the frozen scene once and gather by canonical detection slot."""

    def __init__(self, paths, modes):
        detections = DetectionCache(paths.detections)
        scene = SceneCache(paths.scene, mmap_shards=True)
        scene.validate_detections(detections)
        self.by_id = {key: i for i, key in enumerate(scene.image_ids)}
        crop = load(paths.crops / "index.pt")
        self.offsets = detections.offsets
        self.counts = self.offsets.diff()
        self.crop_index = crop
        self.scene, self.scene_mask = [], []
        boxes, heads, head_valid, originals = [], [], [], []
        historical_roi, historical_mask = [], []
        for i in range(len(scene.image_ids)):
            item = scene._load_item(i)
            geom = detections.load_geometry(i)
            width, height = geom["image_size"]
            original = geom["boxes_pixel"].float().clamp_min(0)
            limit = original.new_tensor([width, height, width, height])
            originals.append(torch.minimum(original, limit) / limit)
            self.scene.append(item["scene"])
            self.scene_mask.append(item["scene_mask"])
            boxes.append(item["boxes"])
            heads.append(item["heads"])
            head_valid.append(item["head_valid"])
            if "roi2x3" in modes:
                historical_roi.append(item["roi"])
                historical_mask.append(item["roi_mask"])
        self.scene, self.scene_mask = torch.stack(self.scene), torch.stack(self.scene_mask)
        self.boxes, self.heads = torch.cat(boxes), torch.cat(heads)
        self.head_valid, self.originals = torch.cat(head_valid), torch.cat(originals)
        self.regions = {}
        if "roi4" in modes:
            roi = load(paths.roi)
            self.regions["roi4"] = roi["roi"], roi["mask"]
        if "crop4" in modes:
            patches = torch.empty((len(crop["body"]), 16, 768), dtype=torch.float16)
            for shard in crop["body_patch_shards"]:
                patches[shard["start"]:shard["stop"]] = load(paths.crops / shard["path"])["patches"].flatten(1, 2)
            self.regions["crop4"] = patches, torch.ones(patches.shape[:-1], dtype=torch.bool)
        if historical_roi:
            self.regions["roi2x3"] = torch.cat(historical_roi), torch.cat(historical_mask)

    def load_evidence(self, indices, *, slots=None):
        return self.gather(self.mode, indices, slots)

    def gather(self, mode, indices, slots=None):
        indices = indices.long()
        counts = self.counts[indices]
        if slots is None:
            slots = torch.arange(int(counts.max()))[None].expand(len(indices), -1)
            slots = slots.masked_fill(slots >= counts[:, None], -1)
        if (slots >= counts[:, None]).any() or (slots < -1).any():
            raise ValueError("Frozen assignment is outside the BPJDet slot order")
        valid = slots >= 0
        rows = (self.offsets[indices, None] + slots.long().clamp_min(0)).clamp_max(len(self.boxes) - 1)
        patches, mask = self.regions[mode]
        return SceneEvidence(
            self.scene[indices], self.scene_mask[indices],
            patches[rows].masked_fill(~valid[..., None, None], 0),
            mask[rows] & valid[..., None],
            self.boxes[rows].masked_fill(~valid[..., None], 0),
            self.heads[rows].masked_fill(~valid[..., None], 0),
            self.head_valid[rows] & valid,
            self.originals[rows].masked_fill(~valid[..., None], 0),
        )


def archive_module(directory, name):
    spec = importlib.util.spec_from_file_location(f"rcr_v12_{name}", directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class CLSContext:
    reference: torch.Tensor
    mask: torch.Tensor
    bias: torch.Tensor
    relation: torch.Tensor
    membership: torch.Tensor
    subjects: torch.Tensor


class ArchivedCLS(nn.Module):
    """Use v12's composition and readout with SigLIP tokens for both views."""

    def __init__(self, archive, dim, num_heads, dropout):
        super().__init__()
        compose = archive_module(archive, "composition")
        reason = archive_module(archive, "reasoning")
        self.compose = compose
        self.composition = compose.StructuredComposition(dim, num_heads, dropout=dropout)
        self.reasoner = reason.FineReasoner(dim, num_heads, 2, dropout)
        self.project_text = nn.Linear(768, dim)
        self.binding = EvidenceBinding(768, dim, num_heads, dropout)
        self.target_builder = reason.TargetPersonBuilder(dim, dropout=dropout)
        self.null = nn.Parameter(torch.zeros(dim))

    def prepare_context(self, text, reference, membership, reference_rows):
        change_mask = text["change_mask"]
        change = self.project_text(text["change"].float().masked_fill(~change_mask[..., None], 0))
        subjects = text["subject_mask"]
        mentions = text["subject_token_mask"]
        projected = self.binding.project(reference).index_select(reference_rows)
        # Replace the archived reference FAFA person vector with the same
        # SigLIP feature family supplied to the target reader.
        zero = change.new_zeros(len(change), membership.shape[-1], 1, change.shape[-1])
        person = self.binding(zero, projected).squeeze(2)
        reference = self.composition(
            change, person, membership, None, change_mask, subjects, mentions
        )
        mask = self.compose.composed_query_mask(change, membership, change_mask, subjects)
        bias = self.compose.reference_key_bias(change, membership, change_mask, subjects)
        relation = self.reasoner.encode_condition(
            reference[:, 1:1 + change.shape[1]], change_mask, mentions, subjects
        )
        return CLSContext(reference, mask, bias, relation, membership, subjects)

    def score_aligned_context(self, query, target, query_rows, target_rows, assigned):
        membership, subjects = query.membership[query_rows], query.subjects[query_rows]
        count, people = membership.shape[1:]
        reference = query.reference[query_rows]
        if not people:
            return reference[:, 0].float().sum(-1) * 0
        target = target.index_select(target_rows)
        projected = self.binding.project(target)
        subject_people = reference[:, -count * people:].unflatten(1, (count, people))
        owner = membership.argmax(1, keepdim=True)
        bound = subject_people.gather(
            1, owner[..., None].expand(-1, -1, -1, reference.shape[-1])
        ).transpose(1, 2)
        matched = (assigned >= 0) & target.roi_mask.any(-1)
        boxes = target.original_boxes if target.original_boxes is not None else target.boxes
        visual = self.target_builder(self.binding(bound, projected).squeeze(2), boxes)
        targets = torch.where(matched[..., None], visual, self.null)
        targets = targets[:, None].expand(-1, count, -1, -1)
        selected = membership > 0
        return self.reasoner(
            reference, targets, selected, subjects, query.relation[query_rows], self.null,
            query_mask=query.mask[query_rows], query_key_bias=query.bias[query_rows],
            aligned_boxes=boxes[:, None].expand(-1, count, -1, -1).flatten(1, 2),
            matched_mask=matched[:, None] & selected,
        )


class ContextOnly(nn.Module):
    def __init__(self, architecture, archive, dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.architecture = architecture
        if architecture == "v12-cls":
            self.reasoner = ArchivedCLS(archive, dim, num_heads, dropout)
        elif architecture == "subject-bound":
            self.reasoner = SubjectBoundReasoner(768, 768, dim, num_heads, dropout)
        elif architecture == "schema7":
            self.composition = StructuredComposition(768, dim, num_heads, dropout)
            self.reasoner = FineReasoner(768, dim, num_heads, 2, 2, dropout)
        else:
            raise ValueError(f"Unknown architecture {architecture}")

    def prepare_context(self, text, evidence, membership, rows):
        if self.architecture == "v12-cls":
            return self.reasoner.prepare_context(text, evidence, membership, rows)
        if self.architecture == "subject-bound":
            return self.reasoner.prepare_reference(text, evidence, membership, rows)
        condition = self.composition(
            text["change"], text["change_mask"], text["subject_token_mask"], text["subject_mask"]
        )
        return self.reasoner.prepare_reference(condition, evidence, membership, rows)

    def score_aligned_context(self, query, target, query_rows, target_rows, assignment):
        if self.architecture == "v12-cls":
            return self.reasoner.score_aligned_context(query, target, query_rows, target_rows, assignment)
        return self.reasoner(query, target, query_rows, target_rows, assignment >= 0)
