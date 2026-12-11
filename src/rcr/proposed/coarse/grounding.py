"""Fit fallback reference ownership on TRAIN and predict Subject/detection
memberships."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from rcr.common.data import inference_sample
from rcr.proposed.coarse.matching import exclusive_membership, ownership_log_probs
from rcr.proposed.coarse.training_run import FitLoop
from rcr.proposed.features.scene import SCENE_HW, SceneEvidence


class SubjectGrounding(nn.Module):
    """Predict a description-conditioned logit for every Subject/detection pair."""

    def __init__(self, input_dim, text_input_dim, dim, num_heads, dropout):
        super().__init__()
        self.text_proj = nn.Linear(text_input_dim, dim)
        self.binding = EvidenceBinding(input_dim, dim, num_heads, dropout)
        self.score = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )

    def forward(self, evidence, selections, selection_mask):
        description = masked_mean(
            self.text_proj(
                selections.float().masked_fill(~selection_mask[..., None], 0)
            ),
            selection_mask,
            2,
        )
        projected = self.binding.project(evidence)
        seeds = description[:, None].expand(-1, evidence.roi.shape[1], -1, -1)
        bound = self.binding(seeds, projected)
        # Preserve both description and visual support in the ownership classifier.
        return (
            self.score(torch.cat((bound, seeds, bound * seeds), -1))
            .squeeze(-1)
            .transpose(1, 2)
        )


def load_grounding(record, device):
    """Instantiate the frozen fallback module in eval mode."""
    module = SubjectGrounding(**record["config"])
    module.load_state_dict(record["state"])
    return module.to(device).eval().requires_grad_(False)


@torch.no_grad()
def fallback_membership(module, evidence, text, person_mask):
    """Exclusive ownership with background logit 0 and no box suppression."""
    logits = module(evidence, text["selections"], text["selection_mask"])
    valid = person_mask & evidence.roi_mask.any(-1)
    return exclusive_membership(
        logits,
        text["subject_mask"],
        valid,
    )


def grounding_training_settings(settings):
    keys = ("epochs", "batch_size", "lr", "weight_decay")
    if not isinstance(settings, dict) or set(settings) != set(keys):
        raise ValueError(f"train.grounding requires exactly {', '.join(keys)}")
    for key in ("epochs", "batch_size"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"train.grounding.{key} must be a positive integer")
    for key in ("lr", "weight_decay"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"train.grounding.{key} must be finite and nonnegative")
    if settings["lr"] == 0:
        raise ValueError("train.grounding.lr must be positive")
    return dict(settings)


def grounding_examples(samples, cache, labels_for):
    """Use background for known bystanders and ignore unknown or ambiguous slots."""
    examples = []
    for sample in samples:
        image = cache.by_id[sample["query_image_id"]]
        owners = {}
        for role, subject in enumerate(sample["subjects"], start=1):
            for identity in {str(pid) for pid in subject["identity_ids"]}:
                owners[identity] = -1 if identity in owners else role
        targets = torch.tensor(
            [
                -1 if identity is None else owners.get(identity, 0)
                for identity in labels_for(image)
            ],
            dtype=torch.long,
        )
        if targets.ge(0).any():
            examples.append((inference_sample(sample), image, targets))
    return examples


def grounding_loss(logits, subjects, valid, targets):
    """Balance known owner classes within each query, including background."""
    log_probs = ownership_log_probs(logits, subjects, valid)
    classes = torch.arange(log_probs.shape[1], device=logits.device)
    labels = (targets[:, None] == classes[None, :, None]) & valid[:, None]
    counts = labels.sum(dim=-1)
    per_class = -log_probs.masked_fill(~labels, 0).sum(dim=-1) / counts.clamp_min(1)
    per_query = per_class.sum(dim=-1) / counts.gt(0).sum(dim=-1).clamp_min(1)
    return per_query.sum() / labels.any(dim=(1, 2)).sum().clamp_min(1)


def fit_grounding(
    samples, cache, text_cache, labels_for, seed, config, settings, device, *, run
):
    """Initialize a new grounding model and fit it on every supervised TRAIN query."""
    settings = grounding_training_settings(settings)
    examples = grounding_examples(samples, cache, labels_for)
    if not any(targets.gt(0).any() for _, _, targets in examples):
        raise ValueError("grounding fit needs at least one aligned Subject in TRAIN")

    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = SubjectGrounding(**config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    loop = FitLoop("grounding", model, optimizer, device, run=run, generator=shuffle)
    history = list(loop.extra.get("loss", []))

    def batches():
        return torch.randperm(len(examples), generator=shuffle).split(
            settings["batch_size"]
        )

    def compute_loss(indices):
        rows, images, labels = zip(
            *(examples[i] for i in indices.tolist()), strict=True
        )
        evidence = cache.load_evidence(torch.tensor(images)).to(device)
        text = {key: value.to(device) for key, value in text_cache.batch(rows).items()}
        targets = pad_sequence(labels, batch_first=True, padding_value=-1)
        logits = model(evidence, text["selections"], text["selection_mask"])
        return grounding_loss(
            logits,
            text["subject_mask"],
            evidence.roi_mask.any(-1),
            targets.to(device),
        )

    for epoch in range(loop.first_epoch, settings["epochs"] + 1):
        mean_loss = float(loop.optimize_epoch(epoch, batches, compute_loss).mean())
        history.append(mean_loss)
        loop.finish_epoch(epoch, mean_loss, extra={"loss": history})

    return {
        "config": dict(config),
        "state": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
    }, {
        "queries": len(examples),
        "epochs": settings["epochs"],
        "loss": history,
    }


def masked_mean(values, mask, dim):
    count = mask.sum(dim=dim).clamp_min(1)
    return values.masked_fill(~mask[..., None], 0).sum(dim=dim) / count[..., None]


def read_attention(attn, queries, keys, mask, *, bias=None):
    """Mask padded keys and return exact zeros for views with no evidence."""
    if not queries.shape[1] or not keys.shape[1]:
        return torch.zeros_like(queries)
    mask = mask.bool()
    present = mask.any(-1)
    # Preserve a finite row for SDPA, including on CUDA AMP.
    safe = mask | ~present[:, None]
    keys = keys.masked_fill(~mask[..., None], 0)
    if bias is None:
        output, _ = attn(
            queries, keys, keys, key_padding_mask=~safe, need_weights=False
        )
    else:
        bias = bias.to(queries.dtype).masked_fill(~safe[:, None], -torch.inf)
        output, _ = attn(
            queries,
            keys,
            keys,
            attn_mask=bias.repeat_interleave(attn.num_heads, dim=0),
            need_weights=False,
        )
    return output.masked_fill(~present[:, None, None], 0)


def box_center_size(boxes):
    low, high = boxes.split(2, dim=-1)
    return torch.cat(((low + high) * 0.5, high - low), -1)


@dataclass
class ProjectedEvidence:
    scene: Tensor
    scene_mask: Tensor
    roi: Tensor
    roi_mask: Tensor
    geometry: Tensor
    boxes: Tensor


class EvidenceBinding(nn.Module):
    """Read person regions first, then scene context through the same person slot."""

    def __init__(self, input_dim, dim, num_heads, dropout=0.0):
        super().__init__()
        self.scene_proj = nn.Linear(input_dim, dim)
        self.roi_proj = nn.Linear(input_dim, dim)
        self.geometry_proj = nn.Linear(9, dim)
        self.region_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.scene_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.local_norm = nn.LayerNorm(dim)
        self.output_norm = nn.LayerNorm(dim)
        self.scene_gate = nn.Linear(dim, dim)
        height, width = SCENE_HW
        ys, xs = torch.meshgrid(
            (torch.arange(height, dtype=torch.float32) + 0.5) / height,
            (torch.arange(width, dtype=torch.float32) + 0.5) / width,
            indexing="ij",
        )
        self.register_buffer(
            "patch_centers", torch.stack((xs, ys), -1).flatten(0, 1), persistent=False
        )

    def project(self, evidence: SceneEvidence) -> ProjectedEvidence:
        valid = evidence.roi_mask.any(-1)
        head_valid = valid & evidence.head_valid
        body = box_center_size(evidence.boxes.float().masked_fill(~valid[..., None], 0))
        head = box_center_size(
            evidence.heads.float().masked_fill(~head_valid[..., None], 0)
        )
        geometry = torch.cat((body, head, head_valid[..., None].float()), -1)
        return ProjectedEvidence(
            self.scene_proj(
                evidence.scene.float().masked_fill(~evidence.scene_mask[..., None], 0)
            ),
            evidence.scene_mask,
            self.roi_proj(
                evidence.roi.float().masked_fill(~evidence.roi_mask[..., None], 0)
            ),
            evidence.roi_mask,
            self.geometry_proj(geometry),
            body,
        )

    def forward(self, queries, evidence: ProjectedEvidence):
        """Bind [B,K,S,D] queries to the K person slots of one image."""
        batch, people, roles, dim = queries.shape
        if not people:
            return queries
        queries = queries + evidence.geometry[:, :, None]
        region = read_attention(
            self.region_attn,
            queries.flatten(0, 1),
            evidence.roi.flatten(0, 1),
            evidence.roi_mask.flatten(0, 1),
        ).reshape(batch, people, roles, dim)
        local = self.local_norm(queries + region)
        # Soft spatial bias retains all valid scene patches, including outside
        # the body. No unbound scene token reaches the score head.
        centers, sizes = evidence.boxes.split(2, dim=-1)
        offsets = self.patch_centers - centers[..., None, :]
        distance = (offsets / (sizes[..., None, :] + 0.25)).square().sum(-1)
        bias = -distance[:, :, None].expand(-1, -1, roles, -1).flatten(1, 2)
        scene = read_attention(
            self.scene_attn,
            local.flatten(1, 2),
            evidence.scene,
            evidence.scene_mask,
            bias=bias,
        ).reshape_as(local)
        bound = self.output_norm(local + self.scene_gate(region).sigmoid() * scene)
        return bound.masked_fill(~evidence.roi_mask.any(-1)[..., None, None], 0)
