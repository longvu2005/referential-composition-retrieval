"""Direct Top-K scoring from pooled person evidence and TRAIN-normalized d."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn
from torch.nn import Module

from rcr.whoweave import IMAGE_FEATURE_NAMES
from rcr.whoweave.rerank.evidence import (
    validate_condition_sentence_rows,
)

if TYPE_CHECKING:
    from rcr.whoweave.rerank.evidence import RerankerEvidence


def reassign_condition_rows(
    seg: Tensor, position: Tensor, counts: Tensor, seed: int, *, keys=None
) -> Tensor:
    """One nonzero cyclic shift per image, keyed by public query/image IDs.

    No global RNG draws, Python hash, batch offset or chunk-dependent seeds.
    ``keys`` maps segment indices to (sample_id, gallery image_id).
    """
    import hashlib
    import json

    result = torch.arange(len(seg), device=seg.device)
    for segment in seg.unique().tolist():
        use = torch.nonzero(seg == segment).flatten()
        n = int(counts[segment])
        if len(use) != n or sorted(position[use].tolist()) != list(range(n)):
            raise ValueError("reassignment requires complete detection rows per image")
        if n <= 1:
            continue
        key = keys[segment] if keys is not None else segment
        digest = hashlib.sha256(
            json.dumps([int(seed), key], separators=(",", ":")).encode()
        ).digest()
        shift = 1 + int.from_bytes(digest[:8], "big") % (n - 1)
        ordered = use[position[use].long().argsort()]
        result[use] = ordered[(position[use].long() + shift) % n]
    return result


class FrozenCosinePairReader(nn.Module):
    """Frozen pair cosines used by the TRAIN moment probe."""

    def identity(
        self, ev: RerankerEvidence, run: dict, rows: Tensor, ref_rows: Tensor
    ) -> Tensor:
        """Identity representation cosines [N, R] for candidate rows and reference
        rows.
        """
        body_id, head_id = run["identity_vectors"]
        with torch.autocast(
            "cuda", dtype=torch.float16, enabled=str(ev.device).startswith("cuda")
        ):
            sim_b = body_id[rows] @ body_id[ref_rows].T
            sim_h = head_id[rows] @ head_id[ref_rows].T
        both = ev.head_valid[rows][:, None] & ev.head_valid[ref_rows][None]
        return torch.where(
            both, (sim_b.float() + sim_h.float()) / 2, sim_b.float()
        )  # (N, T)

    def reader_parameters(self) -> tuple[Tensor, ...]:
        """Parameters trained at the condition-reader learning rate."""
        return ()

    def condition_rows(
        self, rows: Tensor, run: dict, index: Tensor, reassignment_seed: int
    ) -> Tensor:
        """Candidate row indices [N], optionally moved within each image."""
        if reassignment_seed is None:
            return rows
        return rows[
            reassign_condition_rows(
                run["candidate_segments"][index],
                run["within_candidate_position"][index],
                run["flat_detection_counts"],
                reassignment_seed,
                keys=run.get("candidate_keys"),
            )
        ]

    def conditions(
        self, ev: RerankerEvidence, rows: Tensor, view: Tensor
    ) -> list[Tensor]:
        """Body/head condition evidence, two tensors [N, R]."""
        cos = []
        for crops in (ev.body, ev.head):
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=str(ev.device).startswith("cuda")
            ):
                with torch.no_grad():
                    c = (crops[rows] @ view.T.to(crops.dtype)).float()
            cos.append(c)
        return cos

    def scene_value(self, vt: Tensor, views: Tensor, basis: Tensor) -> Tensor:
        """Project condition-reader values into the frozen scene basis."""
        return vt


class IdentityBoundPairReader(FrozenCosinePairReader):
    """Identity similarity and body/head condition read on the same person."""

    def __init__(self, cfg):
        super().__init__()
        rank = int(cfg["condition_reader_rank"])
        if rank <= 0:
            raise ValueError(
                "condition_reader_rank must be positive; "
                "use ablation=without-bilinear-reader"
            )
        self.text_projection = nn.Parameter(torch.randn(768, rank) / rank**0.5)
        self.crop_projections = nn.Parameter(torch.zeros(2, 768, rank))

    def reader_parameters(self) -> tuple[Tensor, ...]:
        """Parameters trained at the condition-reader learning rate."""
        return (self.text_projection, self.crop_projections)

    def conditions(
        self, ev: RerankerEvidence, rows: Tensor, view: Tensor
    ) -> list[Tensor]:
        """Body/head condition evidence, two tensors [N, R]."""
        cos = []
        for k, crops in enumerate((ev.body, ev.head)):
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=str(ev.device).startswith("cuda")
            ):
                with torch.no_grad():
                    c = (crops[rows] @ view.T.to(crops.dtype)).float()
                c = (
                    c
                    + (
                        (crops[rows] @ self.crop_projections[k].to(crops.dtype))
                        @ (view @ self.text_projection).T.to(crops.dtype)
                    ).float()
                )
            cos.append(c)
        return cos

    def scene_value(self, vt: Tensor, views: Tensor, basis: Tensor) -> Tensor:
        """Project condition-reader values into the frozen scene basis."""
        return (
            vt + (views @ self.text_projection) @ (basis.T @ self.crop_projections[0]).T
        )


class CropConditionContext(nn.Module):
    """Unmixed crop evidence for the frozen-cosine moment probe."""

    mean_crop_share = None

    def forward(
        self,
        cos: Tensor,
        pair: Module,
        ev: RerankerEvidence,
        run: dict,
        pick: Tensor,
        index: Tensor,
        local: Tensor,
        owner: Tensor,
        rows: Tensor,
        text: Tensor,
        sub: Tensor,
    ) -> list[Tensor]:
        """Compute this component from its packed input tensors."""
        return cos

    def reader_parameters(self) -> tuple[Tensor, ...]:
        """Parameters trained at the condition-reader learning rate."""
        return ()

    def diagnostics(self) -> dict[str, float]:
        """Scalar APSI parameters for training diagnostics."""
        return {}


class AdaptivePersonSceneInteraction(CropConditionContext):
    """Text-only APSI selection and convex crop/scene gate."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._init_selection(cfg)
        self.text_scale_weight = nn.Parameter(torch.zeros(768))
        self.text_scale_bias = nn.Parameter(
            torch.tensor(math.log(math.expm1(cfg["initial_text_scale"])))
        )
        self.crop_gate_weight = nn.Parameter(torch.zeros(768))
        share = cfg["initial_crop_share"]
        self.crop_gate_bias = nn.Parameter(torch.tensor(math.log(share / (1 - share))))
        self.partition_gate_weight = nn.Parameter(torch.zeros(()))

    def _init_selection(self, cfg):
        # This reserved draw fixes the subsequent rho and crop-reader RNG stream.
        torch.randn(cfg["basis_rank"], cfg["appearance_rank"])

    def candidate_images(self, run: dict, pick: Tensor) -> Tensor:
        """Candidate gallery indices [B, K] for the selected queries."""
        return run["candidate_image_indices"][pick]

    def condition_views(self, ev, text):
        """Subject condition vectors shared with the crop reader."""
        return ev.subject_views

    def selection(
        self,
        ev: RerankerEvidence,
        views: Tensor,
        Zi: Tensor,
        owner: Tensor,
        rows: Tensor,
    ) -> Callable[..., Tensor]:
        """Leave text selection logits unchanged (appendix arms may replace this)."""
        return lambda logit, local, frow, own, part: logit

    def context(
        self,
        pair: Module,
        ev: RerankerEvidence,
        run: dict,
        pick: Tensor,
        local: Tensor,
        owner: Tensor,
        rows: Tensor,
        text: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """APSI scene values, log-partitions [N, 2] and coverage [N]."""
        cache, T = ev.scene_tokens, ev.scene_logit_scale
        B, m = len(pick), run["candidate_image_indices"].shape[1]
        views = self.condition_views(ev, text)
        vt = views @ cache.basis
        gamma = F.softplus(views @ self.text_scale_weight + self.text_scale_bias)
        value = pair.scene_value(vt, views, cache.basis)
        slot = cache.image_to_row[self.candidate_images(run, pick)]
        covered = (slot >= 0).flatten()[local]
        Zi = cache.coordinates[slot.clamp_min(0)]
        vecs = torch.cat((T * gamma[..., None] * vt, value), 1).to(
            cache.coordinates.dtype
        )
        S = torch.einsum("bkr,bmpr->bmkp", vecs, Zi).reshape(B * m, 4, -1)
        select = self.selection(ev, views, Zi, owner, rows)

        def attend(loc_c, frow_c, own_c, part):
            out = S[loc_c].float()
            logit, val = out[:, :2], out[:, 2:]
            logit = select(logit, loc_c, frow_c, own_c, part)
            weight = torch.softmax(logit, -1)
            return torch.stack(((weight * val).sum(-1), logit.logsumexp(-1)), -1)

        step, parts = 65536, []
        for lo in range(0, len(rows), step):
            args = (
                local[lo : lo + step],
                rows[lo : lo + step],
                owner[lo : lo + step],
                slice(lo, lo + step),
            )
            if torch.is_grad_enabled():
                parts.append(
                    torch.utils.checkpoint.checkpoint(
                        attend, *args, use_reentrant=False
                    )
                )
            else:
                parts.append(attend(*args))
        out = torch.cat(parts)
        return out[..., 0], out[..., 1], covered

    def mix(
        self,
        cos: Tensor,
        ctx: Tensor,
        lse: Tensor,
        covered: Tensor,
        ev: RerankerEvidence,
        text: Tensor,
        owner: Tensor,
        sub: Tensor,
    ) -> list[Tensor]:
        """Mix crop/scene evidence for the same candidate person [N, R]."""
        k = sub.clamp(0, 1)
        views2 = self.condition_views(ev, text)
        l_self = (views2 @ self.crop_gate_weight + self.crop_gate_bias)[owner]
        share = torch.sigmoid(
            l_self
            - self.partition_gate_weight * (lse - math.log(ev.scene_tokens.token_count))
        )[:, k]
        if getattr(self, "collect_pair_diagnostics", False):
            self._gate_pairs = (share.detach(), covered.detach())
        cos[0] = torch.where(
            covered[:, None], share * cos[0] + (1 - share) * ctx[:, k], cos[0]
        )
        with torch.no_grad():
            self.mean_crop_share = (
                float(share[covered].mean()) if covered.any() else float("nan")
            )
        return cos

    def forward(
        self,
        cos: Tensor,
        pair: Module,
        ev: RerankerEvidence,
        run: dict,
        pick: Tensor,
        index: Tensor,
        local: Tensor,
        owner: Tensor,
        rows: Tensor,
        text: Tensor,
        sub: Tensor,
    ) -> list[Tensor]:
        """Compute this component from its packed input tensors."""
        ctx, lse, covered = self.context(pair, ev, run, pick, local, owner, rows, text)
        self.mean_crop_share = None
        return self.mix(cos, ctx, lse, covered, ev, text, owner, sub)

    def diagnostics(self) -> dict[str, float]:
        """Scalar APSI parameters for training diagnostics."""
        return {
            "apsi/kappa": float(self.partition_gate_weight),
            "apsi/text_scale": float(F.softplus(self.text_scale_bias)),
        }


class PersonEvidencePooling(nn.Module):
    """Concatenate sum(e)/(n+1) and max(e), then average reference members."""

    def maximum(self, total: Tensor, local: Tensor, e: Tensor) -> Tensor:
        """Segment maximum of person evidence e [N, R, F]."""
        most = torch.full_like(total, float("-inf")).scatter_reduce_(
            0, local[:, None, None].expand_as(e), e, "amax", include_self=True
        )
        return torch.where(torch.isinf(most), torch.zeros_like(most), most)

    def forward(
        self, e: Tensor, local: Tensor, member: Tensor, B: int, m: int
    ) -> Tensor:
        """Compute this component from its packed input tensors."""
        total = torch.zeros(
            B * m, *e.shape[1:], device=e.device, dtype=e.dtype
        ).index_add_(0, local, e)
        count = torch.bincount(local, minlength=B * m).float()[:, None, None]
        most = self.maximum(total, local, e)
        pooled = torch.cat((total / (count + 1), most), -1).view(
            B, m, e.shape[1], 2 * e.shape[-1]
        )
        weight = member[:, None, :, None].float()
        return (pooled * weight).sum(2) / weight.sum(2).clamp_min(1)


def rho_input_layer(person_dim: int, hidden: int, extra: int) -> nn.Linear:
    """Initialize exactly the retained parameters and preserve the CPU RNG stream.

    Draw three reserved uniforms per hidden unit to fix initialization order
    and scale for the fusion network and subsequent crop reader.
    """
    width = person_dim + len(IMAGE_FEATURE_NAMES) + extra
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(width, hidden)
    stride = width + 3
    bound = 1 / math.sqrt(stride)
    with torch.no_grad():
        draws = layer.weight.new_empty(hidden * stride).uniform_(-bound, bound)
        row = torch.arange(hidden)[:, None] * stride
        columns = torch.arange(width)
        columns[person_dim] += 1  # caption
        columns[person_dim + 1 :] += 3  # count, then optional ablation inputs
        layer.weight.copy_(draws[row + columns])
        layer.bias.uniform_(-bound, bound)
    return layer


class DirectFusion(nn.Module):
    """Direct rho with a zero-initialized output."""

    extra_inputs = 0

    def __init__(self, cfg):
        super().__init__()
        hidden = cfg["fusion_hidden_dim"]
        self.hidden_layers = nn.Sequential(
            rho_input_layer(2 * cfg["person_evidence_dim"], hidden, self.extra_inputs),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.output_layer = nn.Linear(hidden, 1)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def image_features(self, run: dict, pick: Tensor, stats: dict) -> Tensor:
        """TRAIN-standardized caption and log count [B, K, 2]."""
        return (run["image_features"][pick] - stats["image_features"][0]) / stats[
            "image_features"
        ][1]

    def inputs(
        self, z: Tensor, ev: RerankerEvidence, run: dict, pick: Tensor, stats: dict
    ) -> list[Tensor]:
        """Pooled person and image channels consumed by rho."""
        return [z, self.image_features(run, pick, stats)]

    def forward(
        self, z: Tensor, ev: RerankerEvidence, run: dict, pick: Tensor, stats: dict
    ) -> Tensor:
        """Compute this component from its packed input tensors."""
        return self.output_layer(
            self.hidden_layers(torch.cat(self.inputs(z, ev, run, pick, stats), -1))
        )[..., 0]


class Eq8Reranker(nn.Module):
    """The locked APSI architecture, composed through component factories."""

    def __init__(self, cfg):
        super().__init__()
        # Creation order is part of seed reproducibility: phi, APSI, rho/out, reader.
        self.person_encoder = self.make_person_encoder(cfg)
        self.scene_interaction = self.make_scene_interaction(cfg)
        self.fusion = self.make_fusion(cfg)
        self.pair_reader = self.make_pair_reader(cfg)
        self.person_pooling = self.make_person_pooling(cfg)

    def make_person_encoder(self, cfg: dict) -> Module:
        """Construct the person evidence network phi."""
        return nn.Sequential(
            nn.Linear(3, cfg["person_hidden_dim"]),
            nn.GELU(),
            nn.Linear(cfg["person_hidden_dim"], cfg["person_evidence_dim"]),
            nn.GELU(),
        )

    def make_scene_interaction(self, cfg: dict) -> Module:
        """Construct the APSI context component."""
        return AdaptivePersonSceneInteraction(cfg["apsi"])

    def make_fusion(self, cfg: dict) -> Module:
        """Construct the direct fusion network rho."""
        return DirectFusion(cfg)

    def make_pair_reader(self, cfg: dict) -> Module:
        """Construct the identity and condition evidence reader."""
        return IdentityBoundPairReader(cfg)

    def make_person_pooling(self, cfg: dict) -> Module:
        """Construct the candidate-person pooling component."""
        return PersonEvidencePooling()

    def condition_views(self, ev, text, flat_b, sub):
        """Read the condition of each predicted reference member's Subject."""
        return ev.subject_views[flat_b, sub]

    def make_normalization_context(self, cfg: dict) -> Module:
        """Construct the frozen context for TRAIN moment estimation."""
        return CropConditionContext()

    def make_normalization_pair_reader(self, cfg: dict) -> Module:
        """Construct the frozen pair reader for TRAIN moment estimation."""
        return FrozenCosinePairReader()

    @classmethod
    def normalization_probe(cls, cfg: dict) -> Module:
        """Frozen cosines; APSI mixture is excluded from standardization."""

        # Select the frozen factories before construction to preserve RNG order.
        probe = type(
            "NormalizationProbe",
            (cls,),
            {
                "make_pair_reader": cls.make_normalization_pair_reader,
                "make_scene_interaction": cls.make_normalization_context,
            },
        )
        return probe(cfg)

    def parameter_groups(
        self, lr: float, condition_reader_lr: float, weight_decay: float
    ) -> list[dict]:
        """Adam groups for scorer parameters and slower condition readers."""
        slow_ids = {
            id(p)
            for p in (
                *self.pair_reader.reader_parameters(),
                *self.scene_interaction.reader_parameters(),
            )
        }
        slow: list[nn.Parameter] = []
        fast: list[nn.Parameter] = []
        for p in self.parameters():
            if p.requires_grad:
                (slow if id(p) in slow_ids else fast).append(p)
        return [
            {"params": fast, "lr": lr, "weight_decay": weight_decay},
            {"params": slow, "lr": condition_reader_lr, "weight_decay": weight_decay},
        ]

    def features(
        self,
        ev: RerankerEvidence,
        run: dict,
        pick: Tensor,
        reassignment_seed: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return pair evidence, person segments, member mask and person owners."""
        width = (
            3
            if isinstance(self.person_encoder, nn.ModuleDict)
            else self.person_encoder[0].in_features
        )
        return person_features(
            ev,
            run,
            pick,
            self.pair_reader,
            self.scene_interaction,
            self.condition_views,
            width,
            reassignment_seed,
            empty_dtype=next(self.person_encoder.parameters()).dtype,
        )

    def forward(
        self,
        ev: RerankerEvidence,
        run: dict,
        pick: Tensor,
        stats: dict,
        reassignment_seed: int | None = None,
        *,
        swap=False,
    ) -> Tensor:
        """Final score for every Top-K candidate (B, K)."""
        B, m = len(pick), run["candidate_image_indices"].shape[1]
        x, local, member, owner = self.features(ev, run, pick, reassignment_seed)
        x = (x - stats["pair_features"][0]) / stats["pair_features"][1]
        z = self.pool_person_features(x, local, member, owner, B, m, run, pick)
        return self.fusion(z, ev, run, pick, stats)

    def pool_person_features(self, x, local, member, owner, B, m, run, pick):
        """Shared phi and pooling; ablations replace only the specified reduction."""
        e = self.person_encoder(x) * member[owner][..., None]
        return self.person_pooling(e, local, member, B, m)


def person_features(
    ev,
    run,
    pick,
    reader,
    context,
    condition_views,
    width=3,
    reassignment_seed=None,
    *,
    empty_dtype=None,
):
    """Shared packed layout for learned scoring and frozen role evidence."""
    device = ev.device
    evidence = copy.copy(ev)
    evidence.subject_views = ev.condition_views.batch(run, pick)
    ev = evidence
    context.mean_crop_share = None
    context._gate_pairs = None
    context.last_gate_contributions = None
    B, m = len(pick), run["candidate_image_indices"].shape[1]
    lo, hi = (
        run["query_detection_offsets"][pick],
        run["query_detection_offsets"][pick + 1],
    )
    lengths = hi - lo
    within = torch.arange(int(lengths.sum()), device=device) - torch.repeat_interleave(
        torch.cumsum(lengths, 0) - lengths, lengths
    )
    index = torch.repeat_interleave(lo, lengths) + within
    rows = run["candidate_detection_rows"][index].long()
    owner = torch.repeat_interleave(torch.arange(B, device=device), lengths)
    local = owner * m + (run["candidate_segments"][index].long() - pick[owner] * m)
    refs, subject = (
        run["reference_detection_rows"][pick],
        run["reference_subject_indices"][pick],
    )
    if ((refs < -1) | (refs >= len(ev.body))).any():
        raise ValueError("corrupt reference detection row")
    if ((rows < 0) | (rows >= len(ev.body))).any():
        raise ValueError("corrupt candidate detection row")
    if ((refs >= 0) & ((subject < 0) | (subject > 1))).any():
        raise ValueError("corrupt reference Subject slot")
    if refs.shape[1] == 0:
        refs = refs.new_full((B, 1), -1)
        subject = subject.new_full((B, 1), -1)
    R = max(1, int((refs >= 0).sum(1).max())) if B else 1
    order = (refs < 0).float().argsort(dim=1, stable=True)[:, :R]
    refs, subject = refs.gather(1, order), subject.gather(1, order)
    text = run["condition_sentence_rows"][pick]
    validate_condition_sentence_rows(ev.condition_sentences, text)
    member = (refs >= 0) & (text >= 0)[:, None]
    # Queries without a sentence/member do not read another query's text,
    # contribute candidate rows to APSI, or enter its diagnostics.
    usable = member.any(1)[owner]
    if not usable.all():
        rows, local, owner, index = (
            value[usable] for value in (rows, local, owner, index)
        )
    flat_b, flat_r = torch.nonzero(member, as_tuple=True)
    if rows.numel() == 0 or flat_b.numel() == 0:
        # Match empty people in mixed batches. Retain the image features
        # in direct fusion and the feature width of the active reader.
        x = ev.body.new_zeros((rows.numel(), member.shape[1], width), dtype=empty_dtype)
        return x, local, member, owner
    column = torch.zeros((B, R), dtype=torch.long, device=device)
    column[flat_b, flat_r] = torch.arange(len(flat_b), device=device)
    ref_rows = refs[flat_b, flat_r].long()
    sub = subject[flat_b, flat_r]
    view = condition_views(ev, text, flat_b, sub)
    sim = reader.identity(ev, run, rows, ref_rows)
    cond_rows = reader.condition_rows(rows, run, index, reassignment_seed)
    cos = reader.conditions(ev, cond_rows, view)
    cos = context(
        cos,
        reader,
        ev,
        run,
        pick,
        index,
        local,
        owner,
        cond_rows,
        text,
        sub,
    )
    gather = column[owner]
    x = torch.stack([v.gather(1, gather) for v in (sim, *cos)], -1)  # (N, R, F)
    valid = member[owner]
    gate = getattr(context, "_gate_pairs", None)
    if gate is not None:
        shares, covered = gate
        contributing = valid & covered[:, None]
        actual = shares.gather(1, gather)[contributing]
        context.last_gate_contributions = (
            actual,
            int(valid.sum()),
            int(contributing.sum()),
        )
        context._gate_pairs = None
    return x * valid[..., None], local, member, owner


class IdentityBoundReranker(Eq8Reranker):
    """Eq. (8), text-only APSI, and a frozen-position pair branch."""

    def __init__(self, cfg):
        super().__init__(cfg)
        from rcr.whoweave.rerank.position import PositionReader

        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.14)))
        self.absent_similarity = nn.Parameter(torch.tensor(0.0))
        with torch.random.fork_rng(devices=[]):
            # Preserve the validated pair-encoder initialization draw order.
            PositionReader()
            self.pair_encoder = nn.Sequential(
                nn.Linear(3, cfg["person_hidden_dim"]),
                nn.GELU(),
                nn.Linear(cfg["person_hidden_dim"], cfg["person_evidence_dim"]),
                nn.GELU(),
            )
        self.pair_output = nn.Parameter(torch.zeros(cfg["person_evidence_dim"]))

    def absent_logit(self, stats):
        mean, std = (s[0] for s in stats["pair_features"])
        return (mean + std * self.absent_similarity) / self.log_temperature.exp()

    def pair_evidence(self, ev, run, pick, stats, x, local, member, owner):
        from rcr.whoweave.rerank.position import pair_evidence

        return pair_evidence(self, ev, run, pick, stats, x, local, member, owner)

    @staticmethod
    def role_components(ev, run, pick, sigma, reassignment_seed=None):
        from rcr.whoweave.rerank.role_term import role_components

        return role_components(ev, run, pick, sigma, reassignment_seed)

    def forward(self, ev, run, pick, stats, reassignment_seed=None, *, swap=False):
        B, m = len(pick), run["candidate_image_indices"].shape[1]
        x, local, member, owner = self.features(ev, run, pick, reassignment_seed)
        z = self.pool_person_features(
            (x - stats["pair_features"][0]) / stats["pair_features"][1],
            local,
            member,
            owner,
            B,
            m,
            run,
            pick,
        )
        pair = self.pair_evidence(ev, run, pick, stats, x, local, member, owner)
        return self.fusion(z, ev, run, pick, stats) + pair @ self.pair_output
