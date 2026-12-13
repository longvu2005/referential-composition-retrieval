"""No learned ownership; refit the joint basis and all dependent reranker artifacts."""

from rcr.whoweave.ablation.frozen_init_ownership import FrozenInitOwnership


class FrozenInitOwnershipEndToEnd(FrozenInitOwnership):
    refit_joint_basis = True
    exploratory = (
        True  # A distinct dependency scope; no shared-bank official TEST flow.
    )
