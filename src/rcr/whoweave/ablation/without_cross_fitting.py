"""A4: full-refit role views on TRAIN as well as non-TRAIN queries."""

from rcr.whoweave.ablation.refit_views import RefitViews


class WithoutCrossFitting(RefitViews):
    pass
