"""Signal pool for H_ctx: standardized evidence columns per cohort run."""

import torch

from scripts.experiments.context_optim.common import OUT, load_torch
from scripts.experiments.context_optim.compose import a4_terms
from scripts.experiments.context_optim.features import cohort_features
from scripts.experiments.context_optim.model import standardize
from scripts.experiments.context_optim.region_features import NAMES as REGION_NAMES

GATED = {
    "witness_semantic": "witness",
    "witness_joint": "witness",
    "neg_dx": "contact",
    "neg_head_dist": "contact",
    "iou": "contact",
}
REGION = ("union_minus_scene", "upper_minus_scene", "wide_minus_scene", "union_caption_contrast")


def signal_pool(cohort, seed_index):
    f = cohort_features(cohort)
    ix = {k: j for j, k in enumerate(f["names"])}
    tix = {k: j for j, k in enumerate(f["type_names"])}
    appearance, horizontal, position = a4_terms(f)
    pool = {"appearance": appearance, "horizontal": horizontal, "position": position}
    for name, gate in GATED.items():
        z = standardize(f["x"][..., ix[name]][..., None].contiguous(), cohort.context)[..., 0]
        pool[f"{name}@{gate}"] = z * f["types"][:, tix[gate], None, None]
    region = load_torch(OUT / f"regions/z-{cohort.name}.pt")[seed_index]
    for name in REGION:
        pool[name] = region[..., REGION_NAMES.index(name)][..., None].expand(-1, -1, 2)
    pool["pose"] = load_torch(OUT / f"features/pose-{cohort.name}.pt")[seed_index]
    pool["types"] = f["types"]
    return pool


def h_from(pool, recipe, sigma):
    """recipe: cap, appearance scale, and weights in sigma units for z signals."""
    h = recipe.get("appearance", 1.0) * pool["appearance"]
    horizontal = pool["horizontal"]
    if recipe.get("cap") is not None:
        horizontal = horizontal.clamp_max(recipe["cap"])
    h = h + horizontal + pool["position"]
    for name, weight in recipe.get("weights", {}).items():
        if weight == 0:
            continue
        value = pool[name]
        h = h + (weight * value if name == "pose" else weight * sigma * value)
    return h


def add_person(pool, cohort, seed_index):
    from scripts.experiments.context_optim.person_features import NAMES as PERSON_NAMES

    z = load_torch(OUT / f"features/person-{cohort.name}.pt")[seed_index]
    for k, name in enumerate(PERSON_NAMES):
        pool[name] = z[..., k]
    return pool


def diffuse(h, cohort, scene, tau=0.03, beta=0.5):
    """Smooth H over near-duplicate supported candidates of the same query."""
    out = h.clone()
    for i in range(len(h)):
        ids = cohort.context[i].nonzero().flatten()
        if len(ids) < 3:
            continue
        v = scene[cohort.images(i, ids)]
        w = ((v @ v.T - 1) / tau).exp()
        w = w / w.sum(-1, keepdim=True)
        out[i, ids] = (1 - beta) * h[i, ids] + beta * torch.einsum("jk,kc->jc", w, h[i, ids])
    return out


def add_depth_witness(pool, cohort, bank):
    """Depth cues for parsed front/behind claims and the witness read on the wide view."""
    from scripts.experiments.context_optim.depth import depth_cues, depth_edges
    from scripts.experiments.context_optim.features import encode_texts
    from scripts.experiments.context_repair.witnesses import witnesses

    out = cohort.output
    depth = torch.zeros((*out["base_scores"].shape, 2))
    wide = torch.zeros(out["base_scores"].shape)
    prompts = {i: [w.prompt for w in witnesses(p)] for i, p in enumerate(cohort.public)}
    vectors = encode_texts({t for v in prompts.values() for t in v})
    for i, public in enumerate(cohort.public):
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids):
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        if edges := depth_edges(public):
            cues = depth_cues(cohort.det, images, slots, edges)
            depth[i, ids] = cues[..., 1] + cues[..., 2] + cues[..., 3]
        if prompts[i]:
            rows = bank.rows(images, slots)
            text = torch.stack([vectors[t] for t in prompts[i]])
            views = bank.views[rows]
            wide[i, ids] = (views[:, 2] @ text.T - views[:, 0] @ text.T).mean(-1)
    pool["depth"] = standardize(depth[..., None], cohort.context)[..., 0]
    pool["witness_wide"] = standardize(wide[..., None, None].expand(-1, -1, 2, 1).contiguous(), cohort.context)[..., 0]
    return pool
