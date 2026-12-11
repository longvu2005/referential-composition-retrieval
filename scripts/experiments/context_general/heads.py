"""Light heads over Subject views: bound evidence mixing and role-difference geometry.

Inputs are frozen: per-text Subject views [T,3,768] (Subject 1, Subject 2, full
sentence) from an ownership model, pooled SigLIP 2 crops of the 768-px plan
(three views per person, pair and image) and the two body boxes.

    H(order) = sum_i w_i c_i(order)                     bound / free / pair cosines
             + d(order)^T A (P (view_1 - view_2))       role-difference geometry
             + s^T B (Q sentence)                       symmetric geometry

``d`` holds antisymmetric box features (they flip sign when the two people are
exchanged) and ``s`` symmetric ones, so H is one function of the ordered pair
and renaming both Subjects with their people leaves it unchanged.
"""

import torch
import torch.nn.functional as F
from torch import nn

COMPONENTS = (
    "bound_tight",
    "bound_wide",
    "bound_upper",
    "bound_scene",
    "free_tight",
    "pair_union",
    "pair_upper",
    "pair_wide",
)


def geometry_features(boxes):
    """boxes [N,8] (people of Subject 1, 2) -> antisymmetric [N,5], symmetric [N,5]."""
    a, b = boxes[:, :4], boxes[:, 4:]
    wa, ha = (a[:, 2] - a[:, 0]).clamp_min(1e-3), (a[:, 3] - a[:, 1]).clamp_min(1e-3)
    wb, hb = (b[:, 2] - b[:, 0]).clamp_min(1e-3), (b[:, 3] - b[:, 1]).clamp_min(1e-3)
    cxa, cya = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2
    cxb, cyb = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    size = ((wa + wb) / 2).clamp_min(1e-3)
    height = ((ha + hb) / 2).clamp_min(1e-3)
    anti = torch.stack(
        (
            ((cxa - cxb) / size).clamp(-4, 4),
            ((cya - cyb) / height).clamp(-4, 4),
            (ha / hb).log().clamp(-2, 2),
            ((wa * ha) / (wb * hb)).log().clamp(-3, 3),
            ((a[:, 3] - b[:, 3]) / height).clamp(-4, 4),
        ),
        -1,
    )
    iw = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp_min(
        0
    )
    ih = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp_min(
        0
    )
    inter = iw * ih
    iou = inter / (wa * ha + wb * hb - inter).clamp_min(1e-6)
    sym = torch.stack(
        (
            ((cxa - cxb).abs() / size).clamp(0, 4),
            ((cya - cyb).abs() / height).clamp(0, 4),
            iou,
            (inter / torch.minimum(wa * ha, wb * hb)).clamp(0, 1),
            ((wa * ha + wb * hb) / 2).sqrt(),
        ),
        -1,
    )
    return anti, sym


class Evidence:
    """Cosine components of candidate rows for the bound and the swapped order."""

    def __init__(self, views, bank):
        self.views = F.normalize(views.float(), dim=-1)  # [T,3,768]
        self.bank = bank  # [R,3,768] normalized pooled crops (three views per row)

    def components(self, text, person_a, person_b, pair, image):
        v = self.views[text]
        people = torch.stack(
            (self.bank[person_a], self.bank[person_b]), 1
        )  # [N,2,3,768]
        scene = self.bank[image, 0]
        out = {}
        for order, p in (("bound", people), ("swapped", people.flip(1))):
            cos = torch.einsum("nkd,nkvd->nv", v[:, :2], p)  # sum over Subjects
            out[order] = [cos[:, 0], cos[:, 1], cos[:, 2]]
        scene_k = (v[:, :2] * scene[:, None]).sum(-1).sum(-1)
        free = torch.einsum("nd,nkd->n", v[:, 2], people[:, :, 0])
        pairs = torch.einsum("nd,nvd->nv", v[:, 2], self.bank[pair])
        common = [scene_k, free, pairs[:, 0], pairs[:, 1], pairs[:, 2]]
        bound = torch.stack(out["bound"] + common, -1)
        swapped = torch.stack(out["swapped"] + common, -1)
        return bound, swapped, v[:, 0] - v[:, 1], v[:, 2]


class Head(nn.Module):
    """Mixes bound evidence and couples box geometry with the Subject views.

    With ``pca`` > 0 the role difference and the sentence vector are first
    projected on fixed principal axes (text-only, unsupervised), so the geometry
    couplings have ``pca * rank`` weights instead of ``768 * rank``.
    """

    def __init__(
        self, rank=8, geometry=True, dropout=0.3, gated=False, mixed=False, pca=0
    ):
        super().__init__()
        self.mixed, self.geometry, self.gated, self.pca = mixed, geometry, gated, pca
        width = pca or 768
        self.weights = nn.Parameter(torch.zeros(len(COMPONENTS)))
        self.scale = nn.Parameter(torch.tensor(10.0))
        self.directed_gain = nn.Parameter(torch.tensor(1.0))
        if pca:
            self.register_buffer("role_basis", torch.zeros(768, pca))
            self.register_buffer("sentence_basis", torch.zeros(768, pca))
        if mixed:
            self.mixer = nn.Linear(width, 2)
            nn.init.zeros_(self.mixer.weight)
            nn.init.zeros_(self.mixer.bias)
        if geometry:
            self.anti = nn.Linear(5, rank, bias=False)
            self.role = nn.Linear(width, rank, bias=False)
            self.sym = nn.Linear(5, rank, bias=True)
            self.sentence = nn.Linear(width, rank, bias=False)
            self.drop = nn.Dropout(dropout)
            if gated:
                self.gate = nn.Linear(width, 4, bias=False)
                self.gate_bias = nn.Parameter(torch.tensor(1.0))
                nn.init.normal_(self.gate.weight, std=0.5)
            for layer in (self.role, self.sym, self.sentence):
                nn.init.normal_(layer.weight, std=0.02)
            nn.init.normal_(self.anti.weight, std=1.0)
        with torch.no_grad():
            self.weights[0] = 1.0

    def set_bases(self, roles, sentences):
        """Principal axes of role differences and sentence vectors (unique texts)."""
        if self.pca:
            self.role_basis.copy_(torch.pca_lowrank(roles, self.pca, center=False)[2])
            self.sentence_basis.copy_(torch.pca_lowrank(sentences, self.pca)[2])

    def _role(self, role):
        return role @ self.role_basis * 10 if self.pca else role

    def _sentence(self, sentence):
        return sentence @ self.sentence_basis * 10 if self.pca else sentence

    def appearance(self, components):
        return self.scale * (components * self.weights).sum(-1)

    def directed(self, role, anti):
        """Role-difference geometry: flips sign when the two people are exchanged.

        The box projection saturates (tanh), so candidates that satisfy a
        directed relation by different margins receive the same evidence.
        """
        role = self._role(role)
        value = (torch.tanh(self.anti(anti)) * self.role(self.drop(role))).sum(-1)
        return value * self.gate_value(role, projected=True) if self.gated else value

    def gate_value(self, role, projected=False):
        """Sentence-level gate in [0,1] read from the role difference (sign-free)."""
        role = role if projected else self._role(role)
        return torch.sigmoid(self.gate(role).pow(2).sum(-1) - self.gate_bias)

    def undirected(self, sentence, sym):
        return (self.sym(sym) * self.sentence(self._sentence(sentence))).sum(-1)

    def mix(self, sentence):
        """Sentence-level gains of the appearance and directed-geometry evidence."""
        if not self.mixed:
            return 1.0, self.directed_gain
        gains = torch.sigmoid(self.mixer(self._sentence(sentence)))
        return 2 * gains[:, 0], self.directed_gain * 2 * gains[:, 1]

    def parts(self, components, role, sentence, anti, sym):
        """Appearance, directed geometry and undirected geometry, gains applied."""
        appearance_gain, directed_gain = self.mix(sentence)
        appearance = appearance_gain * self.appearance(components)
        if not self.geometry:
            zero = torch.zeros_like(appearance)
            return appearance, zero, zero
        directed = directed_gain * self.directed(role, anti)
        return appearance, directed, self.undirected(sentence, sym)

    def forward(self, components, role, sentence, anti, sym, gain=1.0):
        appearance, directed, undirected = self.parts(
            components, role, sentence, anti, sym
        )
        return appearance + gain * directed + undirected


def load_head(state):
    """Rebuild a Head from its state dict."""
    head = Head(
        rank=state["anti.weight"].shape[0] if "anti.weight" in state else 8,
        geometry="anti.weight" in state,
        gated="gate.weight" in state,
        mixed="mixer.weight" in state,
        pca=state["role_basis"].shape[1] if "role_basis" in state else 0,
    )
    head.load_state_dict(state)
    return head.eval()


def group_zscore(values, group, groups):
    ones = torch.ones_like(values)
    count = torch.zeros(groups).index_add_(0, group, ones)
    mean = torch.zeros(groups).index_add_(0, group, values) / count
    var = torch.zeros(groups).index_add_(0, group, (values - mean[group]) ** 2) / count
    return (values - mean[group]) / var.sqrt().clamp_min(1e-3)[group]


def listwise(logits, group, labels, groups):
    top = torch.full((groups,), -1e9).scatter_reduce(0, group, logits, "amax")
    lse = (
        torch.zeros(groups).index_add_(0, group, (logits - top[group]).exp()).log()
        + top
    )
    positives = torch.zeros(groups).index_add_(0, group, labels)
    loss = -torch.zeros(groups).index_add_(0, group, (logits - lse[group]) * labels)
    return (loss / positives.clamp_min(1))[positives > 0].mean()


def group_ap(values, group, labels):
    aps = []
    for g in group.unique().tolist():
        use = group == g
        y = labels[use][values[use].argsort(descending=True)]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        ranks = torch.arange(1, len(y) + 1)
        aps.append(float((y.cumsum(0) / ranks)[y > 0].mean()))
    return round(sum(aps) / max(1, len(aps)), 4)
