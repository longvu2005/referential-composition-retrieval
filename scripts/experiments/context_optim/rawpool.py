"""Query-centered raw signals with a pooled TRAIN scale (instead of per-query z)."""

import torch

from scripts.experiments.context_optim.common import OUT, load_torch
from scripts.experiments.context_optim.depth import depth_cues, depth_edges
from scripts.experiments.context_optim.features import cohort_features
from scripts.experiments.context_optim.person_features import NAMES as PERSON_NAMES
from scripts.experiments.context_optim.person_features import person_columns
from scripts.experiments.context_optim.region_features import NAMES as REGION_NAMES
from scripts.experiments.context_optim.region_features import region_columns

SIGNALS = ("union_minus_scene", "witness_semantic", "neg_dx", "upper_minus_body", "wide_minus_body", "depth")
GATES = {"witness_semantic": "witness", "neg_dx": "contact"}


def center(x, mask):
    """x [Q, M, 2]: subtract the bound-order mean over each query's support."""
    m = mask.float()
    mean = (x[..., 0] * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
    few = m.sum(1).lt(3)
    out = (x - mean[..., None]) * mask[..., None]
    out[few] = 0
    return out


def raw_pool(cohort, region_bank, person_bank):
    cache = OUT / f"features/raw-{cohort.key}.pt"
    if cache.is_file():
        return load_torch(cache)
    f = cohort_features(cohort)
    ix = {k: j for j, k in enumerate(f["names"])}
    tix = {k: j for j, k in enumerate(f["type_names"])}
    region = region_columns(cohort, region_bank)
    person = person_columns(cohort, person_bank)
    depth = torch.zeros((*cohort.output["base_scores"].shape, 2))
    for i, public in enumerate(cohort.public):
        ids = cohort.context[i].nonzero().flatten()
        if len(ids) and (edges := depth_edges(public)):
            cues = depth_cues(cohort.det, cohort.images(i, ids), cohort.output["target_slots"][i][ids].long(), edges)
            depth[i, ids] = cues[..., 1] + cues[..., 2] + cues[..., 3]
    values = {
        "union_minus_scene": region[..., REGION_NAMES.index("union_minus_scene")][..., None].expand(-1, -1, 2),
        "witness_semantic": f["x"][..., ix["witness_semantic"]],
        "neg_dx": f["x"][..., ix["neg_dx"]],
        "upper_minus_body": person[..., PERSON_NAMES.index("upper_minus_body")],
        "wide_minus_body": person[..., PERSON_NAMES.index("wide_minus_body")],
        "depth": depth,
    }
    pool = {}
    for name, value in values.items():
        v = center(value.contiguous().float(), cohort.context)
        if name in GATES:
            v = v * f["types"][:, tix[GATES[name]], None, None]
        pool[name] = v
    torch.save(pool, cache)
    return pool


def pooled_scale(pools, masks):
    """Root-mean-square of centered bound values over supported candidates."""
    scale = {}
    for name in SIGNALS:
        num = sum(float(p[name][..., 0][m].square().sum()) for p, m in zip(pools, masks, strict=True))
        cnt = sum(int((p[name][..., 0][m] != 0).sum()) for p, m in zip(pools, masks, strict=True))
        scale[name] = (num / max(cnt, 1)) ** 0.5
    return scale
