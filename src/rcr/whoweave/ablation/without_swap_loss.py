"""L3: zero swap penalty, retaining every scorer component."""

from rcr.whoweave.rerank.model import IdentityBoundReranker


class WithoutSwapLoss(IdentityBoundReranker):
    swap_weight = 0.0
