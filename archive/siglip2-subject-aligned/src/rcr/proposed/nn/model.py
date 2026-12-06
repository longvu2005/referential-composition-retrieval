"""RCR grounding, referential identity matching and SigLIP context scoring."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from rcr.proposed.contracts import ARCHITECTURE_VERSION, DEFAULT_TAU_BG
from rcr.proposed.matching import (
    exclusive_membership,
    matching_settings,
    partial_identity_matching,
)
from rcr.proposed.nn.composition import StructuredComposition
from rcr.proposed.nn.encoders import IdentityHead
from rcr.proposed.nn.grounding import SubjectGrounding
from rcr.proposed.nn.reasoning import FineReasoner


@dataclass
class QueryEncoding:
    """Grounding and visual identity metadata, independent of target text."""

    logits: Tensor
    identity: Tensor
    membership: Tensor
    subjects: Tensor
    boxes: Tensor
    person_mask: Tensor

    @property
    def detection_indices(self):
        """Return canonical detection indices, with -1 for invalid regions."""
        slots = torch.arange(self.person_mask.shape[1], device=self.person_mask.device)
        return slots.expand_as(self.person_mask).masked_fill(~self.person_mask, -1)

    def index_select(self, rows):
        return QueryEncoding(*(getattr(self, f.name)[rows] for f in fields(self)))

    def select(self, row):
        return self.index_select(slice(row, row + 1))


class RCRModel(nn.Module):
    """Trainable modules. The pretrained encoders exist only in cache builders."""

    architecture_version = ARCHITECTURE_VERSION
    matching_base_modules = ("grounding", "person_proj", "identity_head")
    context_modules = ("composition", "reasoner")
    body_head = True

    @classmethod
    def from_config(cls, config, *, input_dim, person_input_dim, text_input_dim):
        return cls(
            input_dim=input_dim,
            person_input_dim=person_input_dim,
            text_input_dim=text_input_dim,
            **{key: value for key, value in config.items() if key != "text_model"},
        )

    def __init__(
        self,
        dim,
        identity_dim,
        num_heads,
        *,
        input_dim,
        text_input_dim,
        person_input_dim,
        identity_hidden_dim=384,
        context_blocks=2,
        mlp_ratio=2,
        dropout=0.0,
        fine_matching=None,
    ):
        super().__init__()
        if person_input_dim < 3 or person_input_dim % 2 == 0:
            raise ValueError("expected packed FAFA body, head and head-valid features")
        if type(context_blocks) is not int or context_blocks < 1:
            raise ValueError("model.context_blocks must be a positive integer")
        self.fine_matching = matching_settings(fine_matching)
        self.identity_width = 2 * identity_dim + 1
        self.person_proj = nn.Sequential(
            nn.Linear((person_input_dim - 1) // 2, identity_hidden_dim),
            nn.LayerNorm(identity_hidden_dim),
        )
        self.identity_head = IdentityHead(identity_hidden_dim, identity_dim)
        self.grounding = SubjectGrounding(
            input_dim, text_input_dim, dim, num_heads, dropout
        )
        self.composition = StructuredComposition(
            text_input_dim, dim, num_heads, dropout
        )
        self.reasoner = FineReasoner(
            input_dim, dim, num_heads, context_blocks, mlp_ratio, dropout
        )
        self.context_stage = None

    def set_stage(self, *, context):
        """Select the trainable modules for the requested training stage."""
        self.context_stage = context
        for names, trainable in (
            (self.matching_base_modules, not context),
            (self.context_modules, context),
        ):
            for name in names:
                module = self.get_submodule(name)
                module.requires_grad_(trainable)
                if not trainable:
                    module.zero_grad(set_to_none=True)
        self.train(self.training)

    def freeze_matching_base(self):
        self.set_stage(context=True)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.context_stage is not None:
            names = (
                self.matching_base_modules
                if self.context_stage
                else self.context_modules
            )
            for name in names:
                self.get_submodule(name).eval()
        return self

    def encode_identity(self, persons):
        """Use one projection and identity head for both FAFA views."""
        width = self.person_proj[0].in_features
        body, head, valid = persons.split((width, width, 1), -1)
        head = head.masked_fill(~valid.bool(), 0)
        views = self.person_proj(torch.stack((body, head), -2))
        return torch.cat(
            (
                self.identity_head(views[..., 0, :]),
                self.identity_head(views[..., 1, :]),
                valid,
            ),
            -1,
        )

    def encode_grounded_identity(
        self, evidence, persons, person_mask, selections, selection_mask
    ):
        logits = self.grounding(evidence, selections, selection_mask)
        identity = self.encode_identity(
            persons.float().masked_fill(~person_mask[..., None], 0)
        )
        return logits, identity

    def encode_query(
        self, evidence, persons, person_mask, text, *, tau_bg=DEFAULT_TAU_BG
    ):
        logits, identity = self.encode_grounded_identity(
            evidence,
            persons,
            person_mask,
            text["selections"],
            text["selection_mask"],
        )
        subjects = text["subject_mask"]
        valid = person_mask & evidence.roi_mask.any(-1)
        membership = exclusive_membership(
            logits,
            subjects,
            valid,
            evidence.boxes,
            duplicate_iou=self.fine_matching["duplicate_iou"],
            tau_bg=tau_bg,
        )
        return QueryEncoding(
            logits, identity, membership, subjects, evidence.boxes, valid
        )

    @torch.no_grad()
    def match_target(self, query, identity, boxes, person_mask):
        return partial_identity_matching(
            query.identity,
            identity,
            query.membership,
            query.subjects,
            person_mask,
            boxes,
            body_head=True,
            identity_threshold=self.fine_matching["identity_threshold"],
            duplicate_iou=self.fine_matching["duplicate_iou"],
        )

    def prepare_context(self, text, reference, membership, reference_rows):
        condition = self.composition(
            text["change"],
            text["change_mask"],
            text["subject_token_mask"],
            text["subject_mask"],
        )
        return self.reasoner.prepare_reference(
            condition, reference, membership, reference_rows
        )

    def score_aligned_context(self, query, target, query_rows, target_rows, assigned):
        """Consume only SigLIP context evidence and the frozen assignment mask."""
        return self.reasoner(query, target, query_rows, target_rows, assigned >= 0)

    def forward(self, query, target, query_rows, target_rows, assigned):
        """Score H on assigned semantic evidence."""
        return self.score_aligned_context(
            query, target, query_rows, target_rows, assigned
        )
