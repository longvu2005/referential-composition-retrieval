"""Score packed person evidence with APSI: S = S_D + rho([z; d]).

S_D is the D base score; d contains its four image components and log1p(people).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn


def rotation_in_segments(seg, position, counts, seed):
    """Move condition evidence to another person within the same image."""
    n = counts.long()[seg.long()]
    generator = torch.Generator(device=seg.device).manual_seed(seed)
    offset = 1 + (
        torch.rand(len(seg), device=seg.device, generator=generator)
        * (n - 1).clamp_min(1)
    ).long().clamp_max((n - 2).clamp_min(0))
    moved = torch.where(
        n > 1, (position.long() + offset) % n.clamp_min(1), position.long()
    )
    return torch.arange(len(seg), device=seg.device) - position.long() + moved


class CosineEvidence(nn.Module):
    """Frozen pair cosines used by the TRAIN moment probe."""

    def identity(self, ev, run, rows, ref_rows):
        body_id, head_id = run["ident"]
        with torch.autocast(
            "cuda", dtype=torch.float16, enabled=ev.device.startswith("cuda")
        ):
            sim_b = body_id[rows] @ body_id[ref_rows].T
            sim_h = head_id[rows] @ head_id[ref_rows].T
        both = ev.head_valid[rows][:, None] & ev.head_valid[ref_rows][None]
        return torch.where(
            both, (sim_b.float() + sim_h.float()) / 2, sim_b.float()
        )  # (N, T)

    def reader_parameters(self):
        return ()

    def condition_rows(self, rows, run, index, move_seed):
        if move_seed is None:
            return rows
        return rows[
            rotation_in_segments(
                run["seg"][index], run["position"][index], run["seg_count"], move_seed
            )
        ]

    def conditions(self, ev, rows, view):
        cos = []
        for crops in (ev.body, ev.head):
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=ev.device.startswith("cuda")
            ):
                with torch.no_grad():
                    c = (crops[rows] @ view.T.to(crops.dtype)).float()
            cos.append(c)
        return cos

    def scene_value(self, vt, views, basis):
        return vt


class PairEvidence(CosineEvidence):
    """Identity similarity and body/head condition read on the same person."""

    def __init__(self, cfg):
        super().__init__()
        rank = int(cfg["reader_rank"])
        if rank <= 0:
            raise ValueError("reader_rank must be positive; use ablation=reader-rank0")
        self.text = nn.Parameter(torch.randn(768, rank) / rank**0.5)
        self.crop = nn.Parameter(torch.zeros(2, 768, rank))

    def reader_parameters(self):
        return (self.text, self.crop)

    def conditions(self, ev, rows, view):
        cos = []
        for k, crops in enumerate((ev.body, ev.head)):
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=ev.device.startswith("cuda")
            ):
                with torch.no_grad():
                    c = (crops[rows] @ view.T.to(crops.dtype)).float()
                c = (
                    c
                    + (
                        (crops[rows] @ self.crop[k].to(crops.dtype))
                        @ (view @ self.text).T.to(crops.dtype)
                    ).float()
                )
            cos.append(c)
        return cos

    def scene_value(self, vt, views, basis):
        return vt + (views @ self.text) @ (basis.T @ self.crop[0]).T


class CropContext(nn.Module):
    """Unmixed crop evidence for the frozen-cosine moment probe."""

    gate_stats = None

    def forward(self, cos, pair, ev, run, pick, index, local, owner, rows, text, sub):
        return cos

    def reader_parameters(self):
        return ()

    def diagnostics(self):
        return {}


class SceneContext(CropContext):
    """Text/relative-position APSI selection and convex crop/scene gate."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._init_selection(cfg)
        self.a_E = nn.Parameter(torch.zeros(33, 8))
        self.a_D = nn.Parameter(torch.randn(768, 8) / 8**0.5)
        self.a_e0 = nn.Parameter(torch.zeros(33))
        self.a_gamma = nn.Parameter(torch.zeros(768))
        self.a_gamma0 = nn.Parameter(
            torch.tensor(math.log(math.expm1(cfg["text_scale"])))
        )
        self.a_w0 = nn.Parameter(torch.zeros(768))
        share = cfg["initial_crop_share"]
        self.a_b0 = nn.Parameter(torch.tensor(math.log(share / (1 - share))))
        self.a_kappa = nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            ring = (torch.arange(32) // 8).float()
            self.a_e0[1:] = -float(cfg["locality"]) * (ring + 1)

    def _init_selection(self, cfg):
        # Preserve the validated main-model RNG stream, including this unused draw.
        torch.randn(cfg["basis_rank"], cfg["person_rank"])

    def candidate_images(self, run, pick):
        return run["cand"][pick]

    def selection(self, ev, views, Zi, owner, rows):
        beta = self.a_e0 + (views @ self.a_D) @ self.a_E.T

        def add_position(logit, local, frow, own, part):
            bk = ev.patches.bucket[frow].long()
            return logit + beta[own].gather(2, bk[:, None].expand(-1, 2, -1))

        return add_position

    def context(self, pair, ev, run, pick, local, owner, rows, text):
        cache, T = ev.patches, self.cfg["temperature"]
        B, m = len(pick), run["base"].shape[1]
        views = ev.views[text.clamp_min(0)][:, :2].float()
        vt = views @ cache.basis
        gamma = F.softplus(views @ self.a_gamma + self.a_gamma0)
        value = pair.scene_value(vt, views, cache.basis)
        slot = cache.slot[self.candidate_images(run, pick)]
        covered = (slot >= 0).flatten()[local]
        Zi = cache.z[slot.clamp_min(0)]
        vecs = torch.cat((T * gamma[..., None] * vt, value), 1).to(cache.z.dtype)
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

    def mix(self, cos, ctx, lse, covered, ev, text, owner, sub):
        k = sub.clamp(0, 1)
        views2 = ev.views[text.clamp_min(0)][:, :2].float()
        l_self = (views2 @ self.a_w0 + self.a_b0)[owner]
        share = torch.sigmoid(
            l_self - self.a_kappa * (lse - math.log(ev.patches.tokens))
        )[:, k]
        cos[0] = torch.where(
            covered[:, None], share * cos[0] + (1 - share) * ctx[:, k], cos[0]
        )
        with torch.no_grad():
            self.gate_stats = (
                float(share[covered].mean()) if covered.any() else float("nan")
            )
        return cos

    def forward(self, cos, pair, ev, run, pick, index, local, owner, rows, text, sub):
        ctx, lse, covered = self.context(pair, ev, run, pick, local, owner, rows, text)
        self.gate_stats = None
        return self.mix(cos, ctx, lse, covered, ev, text, owner, sub)

    def diagnostics(self):
        return {
            "apsi/kappa": float(self.a_kappa),
            "apsi/text_scale": float(F.softplus(self.a_gamma0)),
        }


class Pooling(nn.Module):
    """Concatenate sum(e)/(n+1) and max(e), then average reference members."""

    def maximum(self, total, local, e):
        most = torch.full_like(total, float("-inf")).scatter_reduce_(
            0, local[:, None, None].expand_as(e), e, "amax", include_self=True
        )
        return torch.where(torch.isinf(most), torch.zeros_like(most), most)

    def forward(self, e, local, member, B, m):
        total = torch.zeros(B * m, *e.shape[1:], device=e.device).index_add_(
            0, local, e
        )
        count = torch.bincount(local, minlength=B * m).float()[:, None, None]
        most = self.maximum(total, local, e)
        pooled = torch.cat((total / (count + 1), most), -1).view(
            B, m, -1, 2 * e.shape[-1]
        )
        weight = member[:, None, :, None].float()
        return (pooled * weight).sum(2) / weight.sum(2).clamp_min(1)


class Fusion(nn.Module):
    """Zero-initialized residual rho over pooled evidence and coarse image scores."""

    extra_inputs = 0

    def __init__(self, cfg):
        super().__init__()
        hidden = cfg["hidden"]
        self.rho = nn.Sequential(
            nn.Linear(2 * cfg["width"] + 5 + self.extra_inputs, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def image_features(self, run, pick, stats):
        return (run["image"][pick] - stats["image"][0]) / stats["image"][1]

    def inputs(self, z, ev, run, pick, stats):
        return [z, self.image_features(run, pick, stats)]

    def forward(self, z, ev, run, pick, stats):
        return self.out(self.rho(torch.cat(self.inputs(z, ev, run, pick, stats), -1)))[
            ..., 0
        ]


class BoundReranker(nn.Module):
    """The locked APSI-np architecture, composed through component factories."""

    def __init__(self, cfg):
        super().__init__()
        # Creation order is part of seed reproducibility: phi, APSI, rho/out, reader.
        self.phi = self.make_phi(cfg)
        self.scene = self.make_scene(cfg)
        self.fusion = self.make_fusion(cfg)
        self.pair = self.make_pair(cfg)
        self.pool = self.make_pool(cfg)
        self.variant = None

    def make_phi(self, cfg):
        return nn.Sequential(
            nn.Linear(3, cfg["phi_hidden"]),
            nn.GELU(),
            nn.Linear(cfg["phi_hidden"], cfg["width"]),
            nn.GELU(),
        )

    def make_scene(self, cfg):
        return SceneContext(cfg["apsi"])

    def make_fusion(self, cfg):
        return Fusion(cfg)

    def make_pair(self, cfg):
        return PairEvidence(cfg)

    def make_pool(self, cfg):
        return Pooling()

    def make_moment_scene(self, cfg):
        return CropContext()

    def make_moment_pair(self, cfg):
        return CosineEvidence()

    @classmethod
    def moment_probe(cls, cfg):
        """Frozen cosines; APSI mixture is excluded from standardization."""

        class Probe(cls):
            def make_pair(self, cfg):
                return self.make_moment_pair(cfg)

            def make_scene(self, cfg):
                return self.make_moment_scene(cfg)

        return Probe(cfg)

    def parameter_groups(self, lr, reader_lr, weight_decay):
        slow_ids = {
            id(p)
            for p in (*self.pair.reader_parameters(), *self.scene.reader_parameters())
        }
        slow, fast = [], []
        for p in self.parameters():
            if p.requires_grad:
                (slow if id(p) in slow_ids else fast).append(p)
        return [
            {"params": fast, "lr": lr, "weight_decay": weight_decay},
            {"params": slow, "lr": reader_lr, "weight_decay": weight_decay},
        ]

    def features(self, ev, run, pick, move_seed=None):
        """Return pair evidence, person segments, member mask and person owners."""
        device = ev.device
        B, m = len(pick), run["base"].shape[1]
        lo, hi = run["q_ptr"][pick], run["q_ptr"][pick + 1]
        lengths = hi - lo
        within = torch.arange(
            int(lengths.sum()), device=device
        ) - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
        index = torch.repeat_interleave(lo, lengths) + within
        rows = run["rows"][index].long()
        owner = torch.repeat_interleave(torch.arange(B, device=device), lengths)
        local = owner * m + (run["seg"][index].long() - pick[owner] * m)
        refs, subject = run["refs"][pick], run["subject"][pick]
        R = max(1, int((refs >= 0).sum(1).max()))
        order = (refs < 0).float().argsort(dim=1, stable=True)[:, :R]
        refs, subject = refs.gather(1, order), subject.gather(1, order)
        text = run["text"][pick]
        member = (refs >= 0) & (text >= 0)[:, None]
        flat_b, flat_r = torch.nonzero(member, as_tuple=True)
        column = torch.zeros((B, R), dtype=torch.long, device=device)
        column[flat_b, flat_r] = torch.arange(len(flat_b), device=device)
        ref_rows = refs[flat_b, flat_r].long()
        sub = subject[flat_b, flat_r]
        if (
            self.variant == "role"
        ):  # diagnostic: each member reads the other Subject's view
            sub = torch.where(run["two"][pick][flat_b] & (sub <= 1), 1 - sub, sub)
        view = ev.views[text[flat_b], sub]  # (T, 768)
        sim = self.pair.identity(ev, run, rows, ref_rows)
        cond_rows = self.pair.condition_rows(rows, run, index, move_seed)
        cos = self.pair.conditions(ev, cond_rows, view)
        cos = self.scene(
            cos, self.pair, ev, run, pick, index, local, owner, cond_rows, text, sub
        )
        gather = column[owner]
        x = torch.stack([v.gather(1, gather) for v in (sim, *cos)], -1)  # (N, R, F)
        valid = member[owner]
        return x * valid[..., None], local, member, owner

    def forward(self, ev, run, pick, stats, move_seed=None):
        """Learned residual for every Top-K candidate (B, K)."""
        B, m = len(pick), run["base"].shape[1]
        x, local, member, owner = self.features(ev, run, pick, move_seed)
        x = (x - stats["pair"][0]) / stats["pair"][1]
        e = self.phi(x) * member[owner][..., None]
        z = self.pool(e, local, member, B, m)
        return self.fusion(z, ev, run, pick, stats)
