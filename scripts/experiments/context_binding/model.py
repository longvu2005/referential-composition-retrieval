"""A shared context energy decomposed by a counterfactual assignment marginal."""

import torch
from torch import nn

PAIR_DIM = 3
EVEN_DIM = 11
ODD_DIM = 12
WITNESS_DIM = 8
MIRROR_DIM = 8


def box_features(people, others):
    """Pooled geometric moments. Exchanging the pair flips only `odd`."""
    body, head = people[..., :4], people[..., 4:8]
    head_valid = people[..., 8].bool().all(1)
    center = (body[..., :2] + body[..., 2:]) / 2
    size = (body[..., 2:] - body[..., :2]).clamp_min(1e-3)
    scale = size.mean(1)
    delta = (center[:, 0] - center[:, 1]) / scale
    log_size = (size[:, 0] / size[:, 1]).log()
    foot = (body[:, 0, 3] - body[:, 1, 3]) / scale[:, 1]
    hc = (head[..., :2] + head[..., 2:]) / 2
    hd = (hc[:, 0] - hc[:, 1]) / scale
    shift = ((hc - center) / size).diff(dim=1).squeeze(1)
    hd, shift = [(v * head_valid[:, None]) for v in (hd, shift)]
    directed = torch.cat((delta, log_size, foot[:, None], hd, shift), -1).clamp(-6, 6)
    # A bounded basis and a few linear moments expose both sign and magnitude.
    odd = torch.cat(
        ((2 * directed).tanh(), directed[:, :2] / 3, (0.5 * log_size[:, 1:]).tanh()), -1
    )
    a, b = body.unbind(1)
    intersection = (
        (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2]))
        .clamp_min(0)
        .prod(-1)
    )
    area = size.prod(-1)
    union = area.sum(-1) - intersection
    local = torch.cat(
        (
            delta.abs().tanh(),
            log_size.abs().tanh(),
            foot.abs().tanh()[:, None],
            (intersection / union)[:, None],
            (intersection / area.amin(-1))[:, None],
            hd.abs().tanh(),
            area.mean(-1, keepdim=True).sqrt(),
            head_valid[:, None].float(),
        ),
        -1,
    )
    # Treat every additional detected person alike. Pool continuous spatial cues.
    o = (others[..., :2] + others[..., 2:4]) / 2
    os = (others[..., 2:4] - others[..., :2]).clamp_min(1e-3)
    m = others[..., 4].bool()
    mid = (o - center.mean(1)[:, None, :]) / scale[:, None, :]
    leg = (o[:, :, None, :] - center[:, None, :, :]) / scale[:, None, None, :]
    # Signed coordinates relative to the segment joining the assigned people.
    axis = delta[:, None, :]
    axis_sq = axis.square().sum(-1).clamp_min(1e-3)
    along = (mid * axis).sum(-1).abs() / axis_sq
    perp = (
        mid[..., 0] * axis[..., 1] - mid[..., 1] * axis[..., 0]
    ).abs() / axis_sq.sqrt()
    extent = (mid[..., 0].abs() - delta[:, None, 0].abs() / 2).clamp_min(0)
    dist = leg.square().sum(-1).sqrt()
    proximity = (-(dist[..., 0] + dist[..., 1]) / 2).exp()
    witnesses = torch.stack(
        (
            (-4 * along).exp(),
            (-perp).exp(),
            (-4 * extent).exp(),
            (-mid[..., 1].abs()).exp(),
            proximity,
            (-dist.diff(dim=-1).squeeze(-1).abs()).exp(),
            (-((os[..., 1] / scale[:, None, 1]).log()).abs()).exp(),
            (-4 * extent - mid[..., 1].abs()).exp(),
        ),
        -1,
    )
    # Pool all channels together through the same position-dependent measure.
    weight = (proximity * m).unsqueeze(-1)
    other = (witnesses * weight).sum(1) / weight.sum(1).clamp_min(1)
    return local, odd, other


def query_basis(sentence, width):
    """Orthonormal text basis fitted on unique TRAIN sentences only."""
    mu = sentence.mean(0)
    _, s, v = torch.linalg.svd(sentence - mu, full_matrices=False)
    basis = v[:width].T / (s[:width] / len(sentence) ** 0.5).clamp_min(1e-5)
    return mu, basis


class ContextEnergy(nn.Module):
    """Even and assignment-dependent energies for one or more named Subjects."""

    def __init__(
        self,
        width,
        *,
        learned_geometry=True,
        local_pair=True,
        witnesses=True,
        binding=True,
        mirrored=False,
    ):
        super().__init__()
        self.person = nn.Parameter(torch.tensor((2.0, 8.0, 5.0)))
        self.scene = nn.Parameter(torch.tensor(-1.0))
        self.both = nn.Parameter(torch.tensor(0.0))
        self.pair = nn.Parameter(torch.tensor((3.0, 1.0, 1.0))) if local_pair else None
        self.geo_even = (
            nn.Linear(width + 1, EVEN_DIM, bias=False) if learned_geometry else None
        )
        self.geo_odd = (
            nn.Linear(width, ODD_DIM, bias=False)
            if learned_geometry and binding
            else None
        )
        self.witness = (
            nn.Linear(width + 1, WITNESS_DIM, bias=False) if witnesses else None
        )
        self.binding = binding
        self.mirror_even = (
            nn.Linear(width + 1, MIRROR_DIM, bias=False) if mirrored else None
        )
        self.mirror_odd = nn.Linear(width, MIRROR_DIM, bias=False) if mirrored else None
        for layer in (
            self.geo_even,
            self.geo_odd,
            self.witness,
            self.mirror_even,
            self.mirror_odd,
        ):
            if layer is not None:
                nn.init.normal_(layer.weight, std=0.01)

    def forward(self, x, *, split=False):
        ze, zo = x["z"], x["z_odd"]
        even = (
            x["unary_even"] @ self.person
            + self.scene * x["scene"]
            + self.both * x["intersection_even"]
        )
        odd = (
            x["unary_odd"] @ self.person + self.both * x["intersection_odd"]
            if self.binding
            else torch.zeros_like(even)
        )
        if self.pair is not None:
            even = even + x["pair"] @ self.pair
        if self.geo_even is not None:
            even = even + (self.geo_even(ze) * x["geo_even"]).sum(-1)
        if self.witness is not None:
            even = even + (self.witness(ze) * x["witness"]).sum(-1)
        if self.geo_odd is not None:
            direction = (self.geo_odd(zo) * x["geo_odd"]).sum(-1)
            odd = odd + (direction.detach() if split else direction)
        if self.mirror_even is not None:
            even = even + (self.mirror_even(ze) * x["mirror_even"]).sum(-1)
            odd = odd + (self.mirror_odd(zo) * x["mirror_odd"]).sum(-1)
        return even, odd


class Features:
    def __init__(
        self, views, orientation, bank, mu, basis, text_odd=None, mirrored=None
    ):
        self.views, self.orientation = views, orientation
        self.bank, self.mu, self.basis = bank, mu, basis
        self.text_odd, self.mirrored = text_odd, mirrored

    def commons(self, t, scene):
        z = ((t - self.mu) @ self.basis).clamp(-4, 4)
        return {
            "scene": (self.bank[scene, 0] * t).sum(-1),
            "z": torch.cat((torch.ones_like(z[:, :1]), z), -1),
        }

    def pair(self, text, people, joint, scene, physical, others):
        text_views = self.views[text]
        t = text_views[:, -1]
        x = self.commons(t, scene)
        people_views = self.bank[people]
        vals = []
        for p in (people_views, people_views.flip(1)):
            affinities = torch.einsum("nkd,nkvd->nkv", text_views[:, :2], p)
            vals.append((affinities.mean(1), affinities.mean(-1).amin(1)))
        x["unary_even"], x["unary_odd"] = [
            (vals[0][0] + k * vals[1][0]) / 2 for k in (1, -1)
        ]
        x["intersection_even"], x["intersection_odd"] = [
            (vals[0][1] + k * vals[1][1]) / 2 for k in (1, -1)
        ]
        x["pair"] = (self.bank[joint] * t[:, None]).sum(-1) - x["scene"][:, None]
        x["geo_even"], x["geo_odd"], x["witness"] = box_features(physical, others)
        x["z_odd"] = (
            self.orientation[text, None] * x["z"][:, 1:]
            if self.text_odd is None
            else self.text_odd[text]
        )
        if self.mirrored is not None:
            # The same head descriptor is read toward the other endpoint of each edge.
            sign = (
                physical[:, 1, [0, 2]].sum(-1) - physical[:, 0, [0, 2]].sum(-1)
            ).sign()
            first, second = self.mirrored[people].unbind(1)
            x["mirror_even"] = sign[:, None] * (first - second) / 2
            x["mirror_odd"] = sign[:, None] * (first + second) / 2
        return x

    def single(self, t, scene, people, others):
        x = self.commons(t, scene)
        members = people.ge(0)
        all_people = torch.cat((people, others), -1)
        valid = all_people.ge(0)
        local = torch.einsum("nd,nkvd->nkv", t, self.bank[all_people.clamp_min(0)])
        bound = (local[:, : people.shape[1]] * members[:, :, None]).sum(
            1
        ) / members.sum(1).clamp_min(1)[:, None]
        marginal = (local * valid[:, :, None]).sum(1) / valid.sum(1).clamp_min(1)[
            :, None
        ]
        x.update(unary_even=marginal, unary_odd=bound - marginal)
        for name, dim in (
            ("pair", PAIR_DIM),
            ("geo_even", EVEN_DIM),
            ("geo_odd", ODD_DIM),
            ("witness", WITNESS_DIM),
        ):
            x[name] = t.new_zeros((len(t), dim))
        x["z_odd"] = torch.zeros_like(x["z"][:, 1:])
        if self.mirrored is not None:
            x["mirror_even"] = x["mirror_odd"] = t.new_zeros((len(t), MIRROR_DIM))
        for name in ("intersection_even", "intersection_odd"):
            x[name] = t.new_zeros(len(t))
        return x


def exchange(x):
    """Exchange assigned people, keeping text, scene and bystander set fixed."""
    return {k: -v if k.endswith("_odd") and k != "z_odd" else v for k, v in x.items()}


def listwise(logits, group, labels, nq):
    """Query-balanced likelihood of the submitted positive set."""
    top = torch.full((nq,), -torch.inf, device=logits.device).scatter_reduce_(
        0, group, logits.detach(), reduce="amax"
    )
    centered = logits - top[group]
    mass = torch.zeros_like(top).index_add_(0, group, centered.exp()).clamp_min(1e-9)
    count = torch.zeros_like(top).index_add_(0, group, labels)
    loss = -torch.zeros_like(top).index_add_(
        0, group, labels * (centered - mass[group].log())
    )
    return (loss / count.clamp_min(1))[count > 0].mean()
