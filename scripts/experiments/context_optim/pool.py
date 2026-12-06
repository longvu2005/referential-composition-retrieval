"""Evidence pool of the locked recipe for one cohort run.

Adds to the signal pool of ``signals.py``: the mirror head-facing read for
look/facing claims, the reference-body similarity gated to captions that only
describe Subject attributes, and the holder-taller cue for parsed hold claims.
Every term is a function of public query text, the frozen BPJDet/SigLIP 2
caches, the reference image and the frozen assignment.
"""

import torch

from rcr.proposed.conditions import condition
from scripts.experiments.context_optim.common import OUT
from scripts.experiments.context_optim.facing import (
    MirrorBank,
    facing_columns,
    role_facing_edges,
)
from scripts.experiments.context_optim.features import cohort_features
from scripts.experiments.context_optim.geometry import is_contact
from scripts.experiments.context_optim.model import standardize
from scripts.experiments.context_optim.region_features import RegionBank
from scripts.experiments.context_optim.signals import (
    add_depth_witness,
    add_person,
    signal_pool,
)
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_repair.witnesses import witnesses


def attribute_only(public):
    """Caption with Subject clauses and no relation, contact, witness or predicate."""
    parsed = condition(public)
    if parsed is None or not any(parsed.prompts) or parsed.edges:
        return False
    return not (is_contact(public) or witnesses(public) or relations(public))


class Banks:
    def __init__(self):
        self.region = RegionBank()
        self.mirror = MirrorBank()
        self.axes = torch.load(OUT / "facing-axes.pt", weights_only=False)


def facing_z(cohort, banks, view="head"):
    import scripts.experiments.context_optim.facing as facing

    saved = facing.facing_edges
    facing.facing_edges = role_facing_edges
    try:
        x = facing_columns(
            cohort,
            banks.mirror,
            banks.axes["axes"][view],
            banks.axes["signs"][view],
            view,
        )
    finally:
        facing.facing_edges = saved
    return standardize(x[..., None].contiguous(), cohort.context)[..., 0]


def reference_z(cohort, name="ref_body"):
    features = cohort_features(cohort)
    index = {n: k for k, n in enumerate(features["names"])}
    x = features["x"][..., index[name]][..., None].contiguous()
    z = standardize(x, cohort.context)[..., 0]
    gate = torch.tensor([attribute_only(p) for p in cohort.public])
    return z * gate[:, None, None].float()


HOLD_SIGN = {"hold": 1.0, "receive_hold": -1.0}


def hold_z(cohort):
    """Holder-taller cue for parsed hold claims: sign * log(height actor / other).

    The height ratio of the two assigned body boxes is read for both crop
    orders, so the term is one directed function of the ordered pair.
    """
    features = cohort_features(cohort)
    index = {n: k for k, n in enumerate(features["names"])}
    ratio = features["x"][
        ..., index["log_height_ratio"]
    ]  # [Q, M, 2], slot 0 over slot 1
    sign = torch.zeros(len(cohort.public))
    for i, public in enumerate(cohort.public):
        parsed = condition(public)
        for edge in parsed.edges if parsed else ():
            if edge.kind in HOLD_SIGN:
                sign[i] += HOLD_SIGN[edge.kind] * (1.0 if edge.actor == 0 else -1.0)
    x = (sign[:, None, None] * ratio)[..., None].contiguous()
    z = standardize(x, cohort.context)[..., 0]
    return z * sign.ne(0)[:, None, None].float()


def gfpr_pool(cohort, seed_index, banks):
    pool = signal_pool(cohort, seed_index)
    pool = add_person(pool, cohort, seed_index)
    pool = add_depth_witness(pool, cohort, banks.region)
    pool["face_head"] = facing_z(cohort, banks)
    pool["ref_body@attr"] = reference_z(cohort)
    pool["hold"] = hold_z(cohort)
    return pool
