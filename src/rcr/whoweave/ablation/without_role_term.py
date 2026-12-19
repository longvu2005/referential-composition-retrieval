"""L1: publish zero coefficients instead of fitting the role term."""

from rcr.whoweave.rerank.model import IdentityBoundReranker


class WithoutRoleTerm(IdentityBoundReranker):
    role_fit_mode = "zero"
