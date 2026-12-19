"""Frozen centered role evidence and scalar TRAIN logistic calibration."""

from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.protocol import (
    pipeline_seed,
    pipeline_seeds,
    require_training,
    seed_config,
)
from rcr.common.runtime import isolated_evaluation, resolve_device
from rcr.whoweave.evidence.fitted import load_phase, phase_path, publish_phase
from rcr.whoweave.reader.pairs import swap_memberships
from rcr.whoweave.rerank.model import (
    CropConditionContext,
    FrozenCosinePairReader,
    person_features,
)


def member_assignment(a, local, member, owner, count):
    """Greedy distinct people per member within each (query, candidate) group."""
    M = a.shape[1]
    R = len(local)
    size = torch.bincount(local, minlength=count)
    start = size.cumsum(0) - size
    order = local.argsort(stable=True)
    place = torch.empty_like(local)
    place[order] = torch.arange(R, device=a.device) - start[local[order]]
    P = int(size.max()) if R else 1
    valid = member[owner]
    D = a.new_full((count, P, M), -torch.inf)
    D[local, place] = torch.where(valid, a, -torch.inf)
    taken = torch.zeros(count, P, M, dtype=torch.bool, device=a.device)
    groups = torch.arange(count, device=a.device)
    for _ in range(M):
        best, index = D.view(count, -1).max(1)
        ok = torch.isfinite(best)
        if not ok.any():
            break
        g, p, i = groups[ok], (index // M)[ok], (index % M)[ok]
        taken[g, p, i] = True
        D[g, p, :] = -torch.inf
        D[g, :, i] = -torch.inf
    return (taken[local, place] & valid).float()


def image_contrast(c, local, valid, count):
    """Subtract each image's valid-person mean from frozen [rows, M, F] cosines."""
    w = valid.float()[..., None]
    total = c.new_zeros((count,) + c.shape[1:]).index_add_(0, local, c * w)
    n = w.new_zeros((count,) + w.shape[1:]).index_add_(0, local, w)
    return (c - total[local] / n[local].clamp_min(1)) * w


@torch.no_grad()
def frozen_features(ev, run, pick, reassignment_seed=None):
    return person_features(
        ev,
        run,
        pick,
        FrozenCosinePairReader(),
        CropConditionContext(),
        lambda e, t, b, s: e.subject_views[b, s],
        reassignment_seed=reassignment_seed,
    )


@torch.no_grad()
def role_components(
    ev, run, pick, sigma, reassignment_seed=None, *, antisymmetric=True
):
    """Mean of TRAIN-standardized frozen body/head role channels, [B,K]."""
    B, m = len(pick), run["candidate_image_indices"].shape[1]
    x, local, member, owner = frozen_features(ev, run, pick, reassignment_seed)
    result = x.new_zeros(B * m, 2)
    if len(local):
        valid = member[owner]
        own = image_contrast(x[..., 1:], local, valid, B * m) / sigma.clamp_min(1e-6)
        t = member_assignment(x[..., 0], local, member, owner, B * m)

        def aggregate(d):
            total = d.new_zeros(B * m, 2).index_add(0, local, (t[..., None] * d).sum(1))
            n = d.new_zeros(B * m).index_add_(0, local, member[owner].float().sum(1))
            n = n / torch.bincount(local, minlength=B * m).clamp_min(1)
            return total / n.clamp_min(1)[:, None]

        result = aggregate(own)
        if antisymmetric:
            other, _, _, _ = frozen_features(
                ev, swap_memberships(run), pick, reassignment_seed
            )
            oth = image_contrast(other[..., 1:], local, valid, B * m) / sigma.clamp_min(
                1e-6
            )
            result = 0.5 * (result - aggregate(oth))
            result *= (run["public_subject_counts"][pick] == 2).repeat_interleave(m)[
                :, None
            ]
    return result.view(B, m, 2).mean(-1)


def fit_beta(m0, dr, max_iter=200):
    """Unregularized offset logistic regression, as in the validated H17 fit."""
    if not len(m0) or dr.shape != (len(m0),):
        raise ValueError("role calibration requires verified TRAIN margins")
    m0, dr = m0.detach().double().cpu(), dr.detach().double().cpu()
    if not torch.isfinite(m0).all() or not torch.isfinite(dr).all():
        raise ValueError("nonfinite role calibration inputs")
    beta = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([beta], max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.softplus(-(m0 + dr * beta)).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return beta.detach().float()


@torch.no_grad()
def estimate_sigma(ev, run, batch):
    from rcr.whoweave.rerank.train import StreamingMoments

    moments = StreamingMoments()
    for start in range(0, len(run["sample_ids"]), batch):
        pick = torch.arange(
            start, min(start + batch, len(run["sample_ids"])), device=ev.device
        )
        x, local, member, owner = frozen_features(ev, run, pick)
        moments.update(
            image_contrast(
                x[..., 1:],
                local,
                member[owner],
                len(pick) * run["candidate_image_indices"].shape[1],
            )[member[owner]]
        )
    if not moments.count:
        raise ValueError("role calibration requires valid TRAIN contrast rows")
    return moments.finish(correction=1)[1], moments.count


def train_role_term(cfg):
    from rcr.common.torch_io import tensor_digest
    from rcr.whoweave.ablation import load_reranker_evidence
    from rcr.whoweave.reader.data import inputs_digest
    from rcr.whoweave.reader.pairs import swap_columns
    from rcr.whoweave.rerank.evaluate import _load_model

    require_training(cfg)
    if cfg["pipeline"]["seed"] is None:
        for seed in pipeline_seeds(cfg):
            train_role_term(seed_config(cfg, seed))
        return
    from rcr.common.protocol import pipeline_lock

    if phase_path(cfg, "role-term").exists():
        record = load_phase(cfg, "role-term")
        pipeline_lock(cfg, write=True)
        return record
    ev = load_reranker_evidence(cfg, ("train",), resolve_device(cfg))
    run = ev.banks["train"][0]
    checkpoint = Path(cfg["rerank"]["output_dir"]) / f"seed-{pipeline_seed(cfg)}.pt"
    with isolated_evaluation():
        model, stats = _load_model(checkpoint, cfg, ev, with_role_term=False)
        model.requires_grad_(False)
        mode = getattr(model, "role_fit_mode", "posthoc")
        batch = cfg["rerank"]["evaluate"]["batch_size"]
        sigma, n = estimate_sigma(ev, run, batch)
        sigma = (model.role_sigma if mode == "joint" else sigma).to(ev.device)
        columns, counts = swap_columns(cfg, run, ev.image_ids)
        m0, dr, sample_ids = [], [], []
        with torch.no_grad():
            for start in range(0, len(columns), batch):
                pick = torch.arange(
                    start, min(start + batch, len(columns)), device=ev.device
                )
                valid = columns[pick] >= 0
                if not valid.any():
                    continue
                main = model(ev, run, pick, stats)
                swapped = model(ev, swap_memberships(run), pick, stats)
                role = model.role_components(ev, run, pick, sigma)
                other = model.role_components(ev, swap_memberships(run), pick, sigma)
                q = torch.arange(len(pick), device=ev.device)[valid]
                c = columns[pick][valid]
                m0.append((main - swapped)[q, c].cpu())
                dr.append((role - other)[q, c].cpu())
                sample_ids.extend(run["sample_ids"][i] for i in pick[valid].tolist())
        if not m0:
            raise ValueError("no usable verified TRAIN pairs for role calibration")
        m0, dr = torch.cat(m0), torch.cat(dr)
        with torch.enable_grad():
            beta = (
                torch.zeros(1)
                if mode == "zero"
                else model.role_coefficient.detach().cpu()
                if mode == "joint"
                else fit_beta(m0, dr, cfg["role_term"]["max_iter"])
            )
    inputs = [checkpoint, checkpoint.parent / "selection.json"]
    inputs += [
        phase_path(cfg, p) for p in ("normalization", "role-reader", "position-reader")
    ]
    if cfg["ablation"] in ("refit-views", "without-cross-fitting"):
        inputs.append(phase_path(cfg, "role-reader-refit"))
    inputs += [Path(p) for p in inputs_digest(cfg)]
    artifact = publish_phase(
        cfg,
        "role-term",
        {
            "beta": beta,
            "sigma": sigma.cpu(),
            "contrast_rows": n,
            "pair_counts": counts,
            "sample_ids": sample_ids,
            "margin_digest": tensor_digest({"m0": m0, "dr": dr}),
            "sigma_policy": (
                "sample-std-all-valid-TRAIN-contrast-rows;bank-order;fp64-centered"
            ),
            "role_policy": (
                "mean-body-head-after-separate-TRAIN-sigma;scalar-beta-shape-1"
            ),
            "objective": (
                "mean-softplus(-(M0+beta*dR));"
                "dR=mean-channel-role-margin;scalar;LBFGS-fp64"
            )
            if mode == "posthoc"
            else mode,
        },
        inputs,
    )
    pipeline_lock(cfg, write=True)
    return artifact


def attach_role_term(cfg, model, device):
    values = load_phase(cfg, "role-term")["values"]
    beta, sigma = values["beta"], values["sigma"]
    if (
        beta.shape != (1,)
        or sigma.shape != (2,)
        or not torch.isfinite(beta).all()
        or not torch.isfinite(sigma).all()
        or (sigma <= 0).any()
    ):
        raise ValueError("invalid fitted role coefficients/scales")
    if getattr(model, "role_fit_mode", None) == "joint":
        if not torch.equal(
            beta, model.role_coefficient.detach().cpu()
        ) or not torch.equal(sigma, model.role_sigma.cpu()):
            raise ValueError("joint role artifact differs from selected checkpoint")
        return
    if cfg["ablation"] in ("image-level-fusion", "without-role-term"):
        if beta.any():
            raise ValueError("zero-role replacement requires zero role coefficients")
        return
    model.role_beta, model.role_sigma = beta.to(device), sigma.to(device)
