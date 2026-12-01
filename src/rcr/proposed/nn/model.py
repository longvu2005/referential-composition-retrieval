"""RCR person identity/semantics over frozen, reference-free feature caches."""

import math
from copy import deepcopy
from dataclasses import dataclass, fields, replace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rcr.proposed.cache.native import MatchedTargetTokens, NativeTargetBatch
from rcr.proposed.contracts import ARCHITECTURE_VERSION
from rcr.proposed.matching import (
    PersonMatching,
    exclusive_membership,
    gather_matched,
    matching_settings,
    partial_identity_matching,
)
from rcr.proposed.nn.binding import EvidenceBinding
from rcr.proposed.nn.composition import (
    StructuredComposition,
    composed_query_mask,
    reference_key_bias,
)
from rcr.proposed.nn.encoders import SUBJECT_MARKERS, IdentityHead
from rcr.proposed.nn.grounding import SubjectGrounding
from rcr.proposed.nn.reasoning import FineReasoner, TargetPersonBuilder, context_flags
from rcr.proposed.scores import (
    DEFAULT_CONTEXT_WEIGHT,
    DEFAULT_COVERAGE_WEIGHT,
    fafa_binding_scores,
    linear_score_components,
)

DEFAULT_COARSE_BETA = 0.4


@dataclass
class QueryEncoding:
    """All query evidence, computed once and reused for target candidates."""

    logits: Tensor
    identity: Tensor
    reference: Tensor
    mask: Tensor
    prior: Tensor
    condition: Tensor
    fafa: Tensor | None
    membership: Tensor
    subjects: Tensor
    subject_condition: Tensor | None = None

    def select(self, index: int) -> "QueryEncoding":
        """Keep one query's batch axis for per-query candidate scoring."""
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            values[field.name] = None if value is None else value[index : index + 1]
        return QueryEncoding(**values)

    def index_select(self, indices: Tensor) -> "QueryEncoding":
        """Gather query rows while preserving autograd."""
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            values[field.name] = (
                None if value is None else value.index_select(0, indices)
            )
        return QueryEncoding(**values)

    def repeat_candidates(self, count: int) -> "QueryEncoding":
        """Expand [B,...] into query-major [B*C,...], preserving autograd."""
        if count < 1:
            raise ValueError("candidate count must be positive")

        def repeat(value):
            if value is None:
                return None
            expanded = value[:, None].expand(-1, count, *value.shape[1:])
            return expanded.reshape(value.shape[0] * count, *value.shape[1:])

        return QueryEncoding(
            **{field.name: repeat(getattr(self, field.name)) for field in fields(self)}
        )


class RCRModel(nn.Module):
    """Shared person features for identity, grounding and semantic composition."""

    architecture_version = ARCHITECTURE_VERSION

    @classmethod
    def from_config(
        cls,
        config: dict,
        *,
        input_dim: int,
        person_input_dim: int,
        native_input_dim: int | None = None,
        global_dim: int | None = None,
        max_subjects: int = len(SUBJECT_MARKERS),
        shared_binding: bool = False,
        body_head: bool = False,
    ) -> "RCRModel":
        """Create the model from the single YAML model section."""
        if config.get("context_person_tokens") is not True:
            raise ValueError(
                "the main architecture requires context_person_tokens=true"
            )
        dim = config.get("dim", input_dim)
        return cls(
            dim=dim,
            input_dim=input_dim,
            person_input_dim=person_input_dim,
            native_input_dim=native_input_dim,
            global_dim=global_dim,
            max_subjects=max_subjects,
            shared_binding=shared_binding,
            body_head=body_head,
            **{
                key: value
                for key, value in config.items()
                if key not in {"text_model", "text_lora", "dim", "representation"}
            },
        )

    def __init__(
        self,
        dim: int,
        identity_dim: int,
        num_heads: int,
        max_subjects: int = 2,
        mlp_ratio: int = 2,
        geo_dim: int = 32,
        state_dim: int | None = None,
        global_dim: int | None = None,
        coarse_beta: float = DEFAULT_COARSE_BETA,
        input_dim: int | None = None,
        person_input_dim: int | None = None,
        dropout: float = 0.0,
        fine_matching: dict | None = None,
        fda_k: int = 6,
        shared_binding: bool = False,
        context_person_tokens: bool = False,
        native_input_dim: int | None = None,
        body_head: bool = False,
    ) -> None:
        super().__init__()
        input_dim = dim if input_dim is None else input_dim
        person_input_dim = input_dim if person_input_dim is None else person_input_dim
        self.body_head = body_head
        if body_head:
            if person_input_dim < 3 or person_input_dim % 2 == 0:
                raise ValueError("expected packed body, head and head-valid feature")
            person_input_dim = (person_input_dim - 1) // 2
        self.identity_width = 2 * identity_dim + 1 if body_head else identity_dim
        self.global_dim = dim if global_dim is None else global_dim
        state_dim = self.global_dim if state_dim is None else state_dim
        if state_dim < 1 or not math.isfinite(coarse_beta) or coarse_beta < 0:
            raise ValueError("invalid state dimension or coarse beta")
        self.coarse_beta = float(coarse_beta)
        self.fine_matching = matching_settings(fine_matching)
        if type(fda_k) is not int or fda_k < 1:
            raise ValueError("fda_k must be a positive integer")
        self.fda_k = fda_k
        if type(context_person_tokens) is not bool:
            raise ValueError("context_person_tokens must be a boolean")
        if context_person_tokens and (
            type(native_input_dim) is not int or native_input_dim < 1
        ):
            raise ValueError(
                "context_person_tokens requires a positive native_input_dim"
            )
        self.context_person_tokens = context_person_tokens
        self.native_input_dim = native_input_dim
        # Scene tokens have their own context projection; globals stay in CLIP space.
        self.visual_proj = (
            nn.Identity() if input_dim == dim else nn.Linear(input_dim, dim)
        )
        self.state_text_proj = nn.Linear(self.global_dim, state_dim)
        self.state_image_proj = nn.Linear(self.global_dim, state_dim)
        for projection in (self.state_text_proj, self.state_image_proj):
            nn.init.eye_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.person_proj = nn.Sequential(
            nn.Linear(person_input_dim, dim), nn.LayerNorm(dim)
        )
        self.identity_head = IdentityHead(dim, identity_dim)
        # Keep a fixed binding scale shared by training and inference.
        self.binding_log_scale = nn.Parameter(
            torch.tensor(math.log(math.expm1(1.0))), requires_grad=False
        )
        binding = EvidenceBinding(dim, num_heads, mlp_ratio, geo_dim, dropout)
        self.grounding = SubjectGrounding(binding, dim)
        self.reasoning_binding = binding if shared_binding else deepcopy(binding)
        self.composition = StructuredComposition(
            dim,
            num_heads,
            max_subjects,
            mlp_ratio,
            dropout,
        )
        self.target_builder = TargetPersonBuilder(dim)
        self.reasoner = FineReasoner(dim, num_heads, mlp_ratio, dropout)
        self.null_person = nn.Parameter(torch.zeros(dim))
        # Keep existing parameter initialization unchanged when enabling this read.
        # FAFA query tokens are semantic tokens, not spatial scene patches.
        self.context_token_query = self.context_token_output = None
        if context_person_tokens:
            self.context_token_query = nn.Linear(dim, native_input_dim, bias=False)
            self.context_token_output = nn.Linear(native_input_dim, dim, bias=False)
            nn.init.zeros_(self.context_token_output.weight)

    @property
    def binding_scale(self) -> Tensor:
        return F.softplus(self.binding_log_scale.float())

    @property
    def binding_shared(self) -> bool:
        return self.reasoning_binding is self.grounding.binding

    def split_reasoning_binding(self) -> bool:
        """Clone warmed parameters and buffers once, preserving the module's mode."""
        if not self.binding_shared:
            return False
        self.reasoning_binding = deepcopy(self.grounding.binding)
        self.reasoning_binding.zero_grad(set_to_none=True)
        return True

    def freeze_matching_base(self):
        """Freeze all parameters that determine grounding, ID and coarse scores."""
        if self.binding_shared:
            raise RuntimeError("split the target binding before freezing the base")
        for module in (
            self.grounding,
            self.person_proj,
            self.visual_proj,
            self.identity_head,
            self.state_text_proj,
            self.state_image_proj,
        ):
            module.requires_grad_(False)

    def encode_persons(self, persons: Tensor):
        """Shared view projection for grounding, context and cross-image identity."""
        if not self.body_head:
            semantic = self.person_proj(persons)
            return semantic, self.identity_head(semantic)
        body, head, valid = self._project_views(persons)
        identity = torch.cat(
            (self.identity_head(body), self.identity_head(head), valid), -1
        )
        return torch.where(valid.bool(), (body + head) * 0.5, body), identity

    def _project_views(self, persons):
        width = self.person_proj[0].in_features
        body, head, valid = persons.split((width, width, 1), -1)
        views = self.person_proj(torch.stack((body, head), -2))
        return views[..., 0, :], views[..., 1, :], valid

    def encode_identity(self, persons: Tensor) -> Tensor:
        """Encode the shared identity metric for coarse retrieval and fine matching."""
        return self.encode_persons(persons)[1]

    def encode_semantic(self, persons: Tensor) -> Tensor:
        # Shared person tokens for grounding/composition/context, not FDA scoring.
        if self.body_head:
            body, head, valid = self._project_views(persons)
            return torch.where(valid.bool(), (body + head) * 0.5, body)
        return self.person_proj(persons)

    def encode_text_state(self, global_features: Tensor) -> Tensor:
        return F.normalize(self.state_text_proj(global_features).float(), dim=-1)

    def encode_image_state(self, global_features: Tensor) -> Tensor:
        return F.normalize(self.state_image_proj(global_features).float(), dim=-1)

    def forward(
        self,
        query_scene: Tensor,
        query_persons: Tensor,
        query_boxes: Tensor,
        selections: Tensor,
        change: Tensor,
        subject_pos: Tensor,
        target_scene: Tensor,
        target_persons: Tensor,
        target_boxes: Tensor,
        patch_hw: tuple[int, int],
        selection_mask: Tensor | None = None,
        change_mask: Tensor | None = None,
        query_person_mask: Tensor | None = None,
        target_mask: Tensor | None = None,
        subject_mask: Tensor | None = None,
        subject_token_mask: Tensor | None = None,
        subject_ids: Tensor | None = None,
        *,
        fafa_query: Tensor,
        fafa_targets: Tensor,
        pooling: str = "subject_mean",
        context_weight: float = DEFAULT_CONTEXT_WEIGHT,
        coverage_weight: float = DEFAULT_COVERAGE_WEIGHT,
    ) -> tuple[Tensor, Tensor]:
        query = self.encode_query(
            query_scene,
            query_persons,
            query_boxes,
            selections,
            change,
            subject_pos,
            patch_hw,
            selection_mask,
            change_mask,
            query_person_mask,
            subject_mask,
            subject_token_mask,
            subject_ids,
            fafa_query=fafa_query,
        )
        return query.logits, self.score_target(
            query,
            target_scene,
            target_persons,
            target_boxes,
            patch_hw,
            target_mask,
            fafa_targets=fafa_targets,
            pooling=pooling,
            context_weight=context_weight,
            coverage_weight=coverage_weight,
        )

    def encode_query(
        self,
        query_scene: Tensor,
        query_persons: Tensor,
        query_boxes: Tensor,
        selections: Tensor,
        change: Tensor,
        subject_pos: Tensor,
        patch_hw: tuple[int, int],
        selection_mask: Tensor | None = None,
        change_mask: Tensor | None = None,
        query_person_mask: Tensor | None = None,
        subject_mask: Tensor | None = None,
        subject_token_mask: Tensor | None = None,
        subject_ids: Tensor | None = None,
        *,
        fafa_query: Tensor | None = None,
    ) -> QueryEncoding:
        if fafa_query is not None and (
            fafa_query.ndim != 4
            or fafa_query.shape[:3]
            != (query_persons.shape[0], selections.shape[1], query_persons.shape[1])
        ):
            raise ValueError("fafa_query must be [B,S,Kq,D_fafa]")
        if query_person_mask is not None:
            query_persons = query_persons.masked_fill(~query_person_mask[..., None], 0)
            query_boxes = query_boxes.masked_fill(~query_person_mask[..., None], 0)
        semantic, identity = self.encode_persons(query_persons)
        logits = self.grounding(
            self.visual_proj(query_scene),
            semantic,
            query_boxes,
            selections,
            patch_hw,
            selection_mask,
        )
        subjects = (
            torch.ones(logits.shape[:2], device=logits.device, dtype=torch.bool)
            if subject_mask is None
            else subject_mask.bool()
        )
        membership = exclusive_membership(
            logits,
            subjects,
            query_person_mask,
            query_boxes,
            background_logit=self.fine_matching["background_logit"],
            selection_threshold=self.fine_matching["selection_threshold"],
            duplicate_iou=self.fine_matching["duplicate_iou"],
            owner_mode=self.fine_matching["owner_mode"],
        )
        reference, mask, prior, condition, subject_condition = self._encode_condition(
            semantic,
            membership,
            subjects,
            change,
            subject_pos,
            change_mask,
            subject_token_mask,
            subject_ids,
        )
        return QueryEncoding(
            logits=logits,
            identity=identity,
            reference=reference,
            mask=mask,
            prior=prior,
            condition=condition,
            fafa=None if fafa_query is None else fafa_query.detach(),
            membership=membership,
            subjects=subjects,
            subject_condition=subject_condition,
        )

    def _encode_condition(
        self,
        semantic,
        membership,
        subjects,
        change,
        subject_pos,
        change_mask,
        subject_token_mask,
        subject_ids,
    ):
        member_logits = torch.logit(membership.clamp(1e-6, 1 - 1e-6)).masked_fill(
            membership == 0, -torch.inf
        )
        reference = self.composition(
            change,
            semantic,
            member_logits,
            subject_pos,
            change_mask,
            subjects,
            subject_token_mask,
            subject_ids,
        )
        mask = composed_query_mask(change, member_logits, change_mask, subjects)
        prior = reference_key_bias(change, member_logits, change_mask, subjects)
        mentions = subject_token_mask
        if mentions is None:
            positions = torch.arange(change.shape[1], device=change.device)
            mentions = subject_pos[..., None] == positions
        text = reference[:, 1 : 1 + change.shape[1]]
        condition = self.reasoner.encode_condition(
            text, change_mask, mentions, subjects
        )
        subject_condition = None
        if self.context_person_tokens:
            mentions = mentions.bool() & subjects[..., None]
            if change_mask is not None:
                mentions = mentions & change_mask[:, None].bool()
                text = text.masked_fill(~change_mask[..., None].bool(), 0)
            weights = mentions.float() / mentions.sum(-1, keepdim=True).clamp_min(1)
            subject_condition = weights.to(text.dtype) @ text
        return reference, mask, prior, condition, subject_condition

    def reassign_query(
        self,
        query,
        query_persons,
        person_mask,
        membership,
        *,
        change,
        subject_pos,
        change_mask,
        subject_token_mask,
        subject_ids,
    ):
        """Rebuild all composed evidence for an explicitly supplied membership.

        Training supplies verified detections here; ordinary retrieval keeps
        predicted ownership. Native query features retain their public Subject
        and reference-crop indexing, so FDA can use the same reassignment.
        """
        if membership.shape != query.membership.shape:
            raise ValueError("replacement membership must match query membership")
        membership = membership.detach().masked_fill(~query.subjects[..., None], 0)
        if person_mask is not None:
            query_persons = query_persons.masked_fill(~person_mask[..., None], 0)
            membership = membership.masked_fill(~person_mask[:, None], 0)
        semantic = self.encode_semantic(query_persons)
        reference, mask, prior, condition, subject_condition = self._encode_condition(
            semantic,
            membership,
            query.subjects,
            change,
            subject_pos,
            change_mask,
            subject_token_mask,
            subject_ids,
        )
        return replace(
            query,
            reference=reference,
            mask=mask,
            prior=prior,
            condition=condition,
            subject_condition=subject_condition,
            membership=membership,
        )

    def encode_grounded_identity(
        self,
        scene: Tensor,
        persons: Tensor,
        boxes: Tensor,
        selections: Tensor,
        patch_hw: tuple[int, int],
        selection_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Encode the coarse identity branch without fine composition."""
        semantic, identity = self.encode_persons(persons)
        logits = self.grounding(
            self.visual_proj(scene),
            semantic,
            boxes,
            selections,
            patch_hw,
            selection_mask,
        )
        return logits, identity

    def score_context(
        self,
        query: QueryEncoding,
        scene: Tensor,
        persons: Tensor,
        boxes: Tensor,
        patch_hw: tuple[int, int],
        person_mask: Tensor | None = None,
        *,
        fafa_targets: Tensor | NativeTargetBatch | None = None,
    ) -> tuple[Tensor, PersonMatching]:
        """Learnable context path shared by training and fine inference.

        Selection/assignment stay prediction-based and detached. The caller
        combines raw context with frozen native FDA using the shared scorer.
        """
        semantic, boxes, matching = self._encode_context_target(
            query, persons, boxes, person_mask
        )
        token_options = {}
        if self.context_person_tokens:
            token_options["aligned_tokens"] = self.load_context_tokens(
                fafa_targets,
                matching.indices,
                semantic.device,
                indices_cpu=matching.indices_cpu,
            )
        return self.score_aligned_context(
            query,
            scene,
            semantic,
            boxes,
            matching.indices,
            patch_hw,
            **token_options,
        ), matching

    def _encode_context_target(self, query, persons, boxes, person_mask):
        if person_mask is not None:
            persons = persons.masked_fill(~person_mask[..., None], 0)
            boxes = boxes.masked_fill(~person_mask[..., None], 0)
        semantic, target_identity = self.encode_persons(persons)
        matching = self.match_target(query, target_identity, boxes, person_mask)
        return semantic, boxes, matching

    @staticmethod
    def load_context_tokens(fafa_targets, indices, device, *, indices_cpu=None):
        """Load only assigned frozen native tokens, reusable by both FDA and H."""
        if isinstance(fafa_targets, NativeTargetBatch):
            if len(fafa_targets.image_indices) != indices.shape[0]:
                raise ValueError("native FAFA targets must match candidate images")
            if indices_cpu is None:
                indices_cpu = indices.detach().cpu()
            fafa_targets = fafa_targets.load_matched(indices_cpu)
            if isinstance(fafa_targets, MatchedTargetTokens):
                return fafa_targets.to_aligned(device).detach()
            return fafa_targets.to(device, non_blocking=True).detach()
        if isinstance(fafa_targets, MatchedTargetTokens):
            return fafa_targets.to_aligned(device).detach()
        if not isinstance(fafa_targets, Tensor) or fafa_targets.ndim != 4:
            raise ValueError(
                "context person pooling requires native FAFA target tokens"
            )
        if fafa_targets.shape[0] != indices.shape[0]:
            raise ValueError("native FAFA targets must match candidate images")
        # Gather on the cache tensor's device before transfer; padded detections
        # (including non-finite placeholders) cannot contaminate the token read.
        aligned = gather_matched(
            fafa_targets.detach().flatten(2), indices.to(fafa_targets.device)
        ).reshape(*indices.shape, *fafa_targets.shape[2:])
        return aligned.to(device, non_blocking=True)

    def _read_person_tokens(self, query, semantic, indices, tokens):
        if query.subject_condition is None:
            raise ValueError(
                "context person pooling requires encoded Subject conditions"
            )
        if (
            tokens.ndim != 4
            or tokens.shape[:2] != indices.shape
            or tokens.shape[2] < 1
            or tokens.shape[-1] != self.native_input_dim
        ):
            raise ValueError("aligned native tokens must be [B,Kq,L,D_fafa]")
        selected = query.subjects[..., None] & (query.membership > 0)
        present = selected.any(1) & (indices >= 0)
        conditions = query.subject_condition.masked_fill(~query.subjects[..., None], 0)
        condition = selected.transpose(1, 2).to(conditions.dtype) @ conditions
        token_query = self.context_token_query(condition)
        with torch.autocast(semantic.device.type, enabled=False):
            values = tokens.detach().float().masked_fill(~present[..., None, None], 0)
            values = F.normalize(values, dim=-1)
            token_query = F.normalize(token_query.float(), dim=-1)
            logits = torch.einsum("bkd,bkld->bkl", token_query, values)
            weights = (logits * math.sqrt(values.shape[-1])).softmax(-1)
            pooled = torch.einsum("bkl,bkld->bkd", weights, values)
        update = self.context_token_output(
            pooled.to(self.context_token_output.weight.dtype)
        ).to(semantic.dtype)
        # No post-residual normalization: zero initialization exactly preserves
        # the old person evidence, while identity and native FDA bypass this read.
        return semantic + update.masked_fill(~present[..., None], 0)

    @torch.no_grad()
    def match_target(
        self, query, target_matching, boxes, person_mask=None, *, capture_context=False
    ):
        """Detached assignment, reusable outside activation checkpointing."""
        return partial_identity_matching(
            query.identity,
            target_matching,
            query.membership,
            query.subjects,
            person_mask,
            boxes,
            body_head=self.body_head,
            identity_threshold=self.fine_matching["identity_threshold"],
            duplicate_iou=self.fine_matching["duplicate_iou"],
            context_flags=context_flags(query) if capture_context else None,
        )

    def score_aligned_context(
        self,
        query,
        scene,
        semantic,
        boxes,
        indices,
        patch_hw,
        *,
        layout=None,
        fafa_targets=None,
        aligned_tokens=None,
    ):
        """Score a condition on a fixed person assignment."""
        selected = query.subjects[..., None] & (query.membership > 0)
        matched = selected & (indices >= 0)[:, None]
        boxes = gather_matched(boxes, indices)
        semantic = gather_matched(semantic, indices)
        if self.context_person_tokens:
            if aligned_tokens is not None and fafa_targets is not None:
                raise ValueError("pass native targets or aligned tokens, not both")
            if aligned_tokens is None:
                aligned_tokens = self.load_context_tokens(
                    fafa_targets, indices, semantic.device
                )
            semantic = self._read_person_tokens(
                query, semantic, indices, aligned_tokens
            )
        scene = self.visual_proj(scene)
        reference, mask, prior = query.reference, query.mask, query.prior
        if layout is not None:
            reference = reference.index_select(1, layout.reference_indices)
            mask = mask.index_select(1, layout.reference_indices)
            prior = prior.index_select(1, layout.reference_indices)
        evidence = self.reasoning_binding(
            scene,
            semantic,
            boxes,
            reference,
            patch_hw,
            mask,
            prior,
        ).masked_fill(~(indices >= 0)[..., None], 0)
        # Binding runs once per reference detection. Roles remain separate slots.
        person = self.target_builder(evidence, boxes)[:, None]
        target = torch.where(matched[..., None], person, self.null_person)
        target = target.masked_fill(~selected[..., None], 0)
        aligned_boxes = boxes[:, None].expand(-1, selected.shape[1], -1, -1)
        aligned_boxes = aligned_boxes.masked_fill(~matched[..., None], 0).flatten(1, 2)
        return self.reasoner(
            query.reference,
            target,
            selected,
            query.subjects,
            query.condition,
            self.null_person,
            query.mask,
            query.prior,
            aligned_boxes=aligned_boxes,
            matched_mask=matched,
            layout=layout,
        )

    def score_target(
        self,
        query: QueryEncoding,
        scene: Tensor,
        persons: Tensor,
        boxes: Tensor,
        patch_hw: tuple[int, int],
        person_mask: Tensor | None = None,
        *,
        fafa_targets: Tensor,
        return_details: bool = False,
        pooling: str = "subject_mean",
        context_weight: float = DEFAULT_CONTEXT_WEIGHT,
        coverage_weight: float = DEFAULT_COVERAGE_WEIGHT,
        compute_context: bool = True,
    ) -> Tensor | dict[str, Tensor]:
        """Match by identity, align the evidence and compute the linear fine score.

        Case labels, GT identities and GT cardinalities never enter this path.
        ``return_details`` is a diagnostic view of this very same forward pass.
        """
        if query.fafa is None:
            raise ValueError("fine retrieval requires native FAFA query features")
        if isinstance(fafa_targets, NativeTargetBatch):
            if len(fafa_targets.image_indices) != len(persons):
                raise ValueError("deferred FAFA targets must match candidate images")
        elif fafa_targets.ndim != 4 or fafa_targets.shape[:2] != persons.shape[:2]:
            raise ValueError("fafa_targets must be [B,Kt,L,D_fafa]")
        aligned_tokens = None
        if compute_context:
            semantic, boxes, matching = self._encode_context_target(
                query, persons, boxes, person_mask
            )
            if self.context_person_tokens:
                aligned_tokens = self.load_context_tokens(
                    fafa_targets,
                    matching.indices,
                    semantic.device,
                    indices_cpu=matching.indices_cpu,
                )
            context = self.score_aligned_context(
                query,
                scene,
                semantic,
                boxes,
                matching.indices,
                patch_hw,
                **(
                    {"aligned_tokens": aligned_tokens}
                    if aligned_tokens is not None
                    else {}
                ),
            )
        else:
            if context_weight != 0:
                raise ValueError("skipping context requires context_weight=0")
            with torch.no_grad():
                if person_mask is not None:
                    persons = persons.masked_fill(~person_mask[..., None], 0)
                target_identity = self.encode_identity(persons)
            matching = self.match_target(query, target_identity, boxes, person_mask)
            context = torch.zeros_like(matching.coverage)
        poolings = fafa_binding_scores(
            query.fafa,
            fafa_targets,
            matching=matching,
            k=self.fda_k,
            missing_penalty=self.fine_matching["missing_penalty"],
            pooling=pooling,
            return_poolings=True,
            **(
                {"aligned_targets": aligned_tokens}
                if aligned_tokens is not None
                else {}
            ),
        )
        binding = poolings[pooling]
        scored = linear_score_components(
            binding,
            context,
            matching.coverage,
            self.binding_scale,
            context_weight,
            coverage_weight,
        )
        score = scored["fine_scores"]
        if return_details:
            return {
                "score": score,
                "context": context,
                **scored,
                "binding": binding,
                "coverage": matching.coverage,
                "subject_coverage": matching.subject_coverage,
                "matched_indices": matching.indices,
                "membership": matching.membership,
                **{f"binding_{key}": value for key, value in poolings.items()},
            }
        return score
