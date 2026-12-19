"""H16: retain the own-view contrast without antisymmetrizing it."""

from rcr.whoweave.rerank.model import IdentityBoundReranker


class NonAntisymmetricRoleTerm(IdentityBoundReranker):
    @staticmethod
    def role_components(ev, run, pick, sigma, reassignment_seed=None):
        from rcr.whoweave.rerank.role_term import role_components

        return role_components(
            ev, run, pick, sigma, reassignment_seed, antisymmetric=False
        )
