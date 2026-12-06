"""A4 appearance re-read with the Context Reasoner's role clauses.

The A4 appearance inputs (per-slot body/head crop cosines with the clause
prompts, the scene contrast and the cross-role margin) are recomputed by the
production ``context_features`` with prompts from ``role_clauses``. Cues and
edges stay those of the production parser, so geometry terms are unchanged.
"""

import torch

from rcr.proposed.conditions import Condition, condition
from rcr.proposed.contracts import HYBRID_WEIGHTS, LOCAL_BODY_WEIGHT, LOCAL_HEAD_WEIGHT
from scripts.experiments.context_optim.clauses import VERSION, role_clauses
from scripts.experiments.context_optim.common import OUT, load_torch
from scripts.experiments.context_optim.features import Bank, a4_parts, encode_texts

NO_CUES = ((0, 0), (0, 0))


def role_condition(public, keep_scene=True, fill=False, new_only=False):
    """Condition with role-clause prompts.

    ``fill`` keeps non-empty production prompts; ``new_only`` keeps only the
    recovered clauses of slots whose production prompt is empty.
    """
    roles = role_clauses(public, keep_scene=keep_scene)
    if roles is None or not any(roles.prompts):
        return None, roles
    parsed = condition(public)
    cues = parsed.cues if parsed else NO_CUES
    edges = parsed.edges if parsed else ()
    prompts = roles.prompts
    if fill and parsed is not None:
        prompts = tuple(
            old or new for old, new in zip(parsed.prompts, roles.prompts, strict=True)
        )
    if new_only and parsed is not None:
        prompts = tuple(
            "" if old else new
            for old, new in zip(parsed.prompts, roles.prompts, strict=True)
        )
        if not any(prompts):
            return None, roles
    return Condition(prompts, cues, edges), roles


def appearance_from(parts):
    local = LOCAL_BODY_WEIGHT * parts[..., 0] + LOCAL_HEAD_WEIGHT * parts[..., 1]
    return (
        HYBRID_WEIGHTS["local"] * local
        + HYBRID_WEIGHTS["local_scene_delta"] * parts[..., 2]
        + HYBRID_WEIGHTS["role_margin"] * parts[..., 3]
    )


def role_appearance(
    cohort, bank=None, keep_scene=True, fill=False, new_only=False, cache=True
):
    """{"parts": [Q,M,2,4], "appearance": [Q,M,2], "scene": [Q,M], "active": [Q]}."""
    tag = (
        ("" if keep_scene else "-noscene")
        + ("-fill" if fill else "")
        + ("-new" if new_only else "")
    )
    path = OUT / f"features/role-v{VERSION}-{cohort.key}{tag}.pt"
    if cache and path.is_file():
        return load_torch(path)
    bank = bank or Bank()
    out = cohort.output
    q, m = out["base_scores"].shape
    parsed_all = [role_condition(p, keep_scene, fill, new_only) for p in cohort.public]
    texts = set()
    for parsed, roles in parsed_all:
        if parsed is not None:
            texts.update(p for p in parsed.prompts if p)
        if roles is not None and roles.scene:
            texts.add("a photo of people " + roles.scene)
    vectors = encode_texts(texts)
    parts = torch.zeros(q, m, 2, 4)
    scene = torch.zeros(q, m)
    active = torch.zeros(q, dtype=torch.bool)
    for i, (parsed, roles) in enumerate(parsed_all):
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids):
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        if parsed is not None:
            active[i] = True
            parts[i, ids] = a4_parts(bank, parsed, vectors, images, slots)[..., :4]
        if roles is not None and roles.scene:
            scene[i, ids] = (
                bank.scene[images] @ vectors["a photo of people " + roles.scene]
            )
    result = {
        "parts": parts,
        "appearance": appearance_from(parts),
        "scene": scene,
        "active": active,
    }
    torch.save(result, path)
    return result
