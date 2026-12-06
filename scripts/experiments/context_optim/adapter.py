"""Low-rank region-text adapter fit on reviewed TRAIN candidates.

score(v, t) = sum_views a_v * cos(v + V(U^T v), t) for frozen SigLIP 2 region
vectors v and the public caption vector t. Training contrasts reviewed Full
Positives with same-identity reviewed negatives of the same query.
"""

import torch
import torch.nn.functional as F

from scripts.experiments.context_optim.features import encode_texts
from scripts.experiments.context_optim.region_text import region_prompts


class Adapter(torch.nn.Module):
    def __init__(self, views=3, rank=16, dim=768):
        super().__init__()
        self.u = torch.nn.Parameter(torch.randn(dim, rank) * 0.01)
        self.v = torch.nn.Parameter(torch.zeros(dim, rank))
        self.mix = torch.nn.Parameter(torch.zeros(views))
        self.views = views

    def forward(self, regions, text, scene=None):
        """regions [n, V, D], text [D] or [n, D] -> scores [n]."""
        adapted = regions + (regions @ self.u) @ self.v.T
        adapted = F.normalize(adapted, dim=-1)
        t = F.normalize(text, dim=-1)
        if t.dim() == 1:
            t = t.expand(len(regions), -1)
        cos = torch.einsum("nvd,nd->nv", adapted, t)
        weights = self.mix.softmax(0)
        score = (cos * weights).sum(-1)
        if scene is not None:
            score = score - F.normalize(scene, dim=-1).mul(t).sum(-1)
        return score


def query_groups(cohort, bank, *, same_only=True, scene=False):
    """Per query: region rows, labels and the caption vector."""
    out = cohort.output
    prompts = [region_prompts(p)["caption"] for p in cohort.public]
    vectors = encode_texts(set(prompts))
    groups = []
    for i in range(len(cohort.samples)):
        use = cohort.context[i] & (cohort.same[i] if same_only else True)
        ids = use.nonzero().flatten()
        if len(ids) < 2:
            continue
        labels = cohort.full[i, ids]
        if not labels.any() or labels.all():
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        try:
            rows = bank.rows(images, slots)
        except KeyError:
            continue
        group = {
            "i": i,
            "ids": ids,
            "regions": bank.views[rows],
            "labels": labels,
            "text": vectors[prompts[i]],
            "album": cohort.albums[i],
        }
        if scene:
            group["scene"] = bank.scene_raw[images] if hasattr(bank, "scene_raw") else None
        groups.append(group)
    return groups


def listwise_loss(model, groups, tau=0.05):
    losses = []
    for g in groups:
        s = model(g["regions"], g["text"]) / tau
        log_p = s.log_softmax(0)
        losses.append(-log_p[g["labels"]].mean())
    return torch.stack(losses).mean()


def fit_adapter(groups, *, rank=16, wd=1e-3, steps=300, lr=3e-3, seed=0, views=3):
    torch.manual_seed(seed)
    model = Adapter(views=views, rank=rank)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        loss = listwise_loss(model, groups)
        reg = wd * (model.u.square().sum() + model.v.square().sum())
        opt.zero_grad()
        (loss + reg).backward()
        opt.step()
    return model


@torch.no_grad()
def adapter_scores(model, cohort, bank):
    """Raw adapter scores on every context-supported candidate: [Q, M]."""
    out = cohort.output
    prompts = [region_prompts(p)["caption"] for p in cohort.public]
    vectors = encode_texts(set(prompts))
    x = torch.zeros(out["base_scores"].shape)
    for i in range(len(cohort.samples)):
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids):
            continue
        images = cohort.images(i, ids)
        slots = out["target_slots"][i][ids].long()
        try:
            rows = bank.rows(images, slots)
        except KeyError:
            continue
        x[i, ids] = model(bank.views[rows], vectors[prompts[i]])
    return x
