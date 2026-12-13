"""Ownership control with the main joint basis frozen (an indirect learned path)."""

from rcr.whoweave.ablation.ownership_control import OwnershipControlEvidence
from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation


class FixedTokenOwnership(SharedInitializationAblation):
    ownership_mode = "fixed"
    reranker_evidence_class = OwnershipControlEvidence
