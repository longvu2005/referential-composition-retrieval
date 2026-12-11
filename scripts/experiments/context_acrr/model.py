"""Shared ACRR reader with exact first- and second-order assignment marginals."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

TEXT_READERS = ("pointer", "guided", "ownership", "direct", "shared")
VISUAL_READERS = ("light", "set", "attention")


class Readings(NamedTuple):
    bound: torch.Tensor
    selected_mean: torch.Tensor
    unbound: torch.Tensor

    @property
    def residual(self):
        return self.bound - self.unbound

    @property
    def selection(self):
        return self.selected_mean - self.unbound

    @property
    def role(self):
        return self.bound - self.selected_mean


def masked_mean(values, mask):
    return (values * mask[..., None]).sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)


def pair_weights(expected, outside):
    """Normalize over requested role slots, counting NULL as missing evidence."""
    s = expected.shape[1]
    columns = torch.cat((expected, outside[:, None]), dim=1)
    same = torch.eye(s, s + 1, dtype=columns.dtype, device=columns.device)
    cells = expected[:, :, None] * (columns[:, None, :] - same).clamp_min(0)
    return (cells > 0) / cells.clamp_min(1), same


def bound_read(unary, pair, allocation, masks, mass, scale):
    value = (unary * allocation * mass[..., None]).sum((1, 2))
    if pair is not None:
        weights = torch.einsum("bsi,brj,bsr->bsrij", allocation, masks, scale)
        value = value + (pair * weights).sum((1, 2, 3, 4))
    return value


def marginal_read(unary, pair, pool, external, counts, mass, scale, same, *, fixed_union):
    """Expected reader value under uniform assignments without replacement."""
    n = pool.sum(-1)
    first = counts[:, :-1] / n[:, None].clamp_min(1)
    value = (unary * (first * mass)[..., None] * pool[:, None]).sum((1, 2))
    if pair is None:
        return value
    second = counts[:, :-1, None] * (counts[:, None, :] - same).clamp_min(0)
    denom = (n * (n - 1)).clamp_min(1)
    second = second / denom[:, None, None]
    if fixed_union:
        # In the conditional expectation, outsiders are fixed, not permuted.
        outside_rate = first * (external.sum(-1) > 0)[:, None]
        second = torch.cat((second[..., :-1], outside_rate[..., None]), dim=-1)
    partners = torch.cat((pool[:, None].expand(-1, unary.shape[1], -1), external[:, None]), dim=1)
    weights = torch.einsum("bi,brj,bsr->bsrij", pool, partners, second * scale)
    return value + (pair * weights).sum((1, 2, 3, 4))


def assignment_readings(unary, pair, allocation, expected, valid):
    """Use one reader kernel for the bound, fixed-union and unbound readings."""
    subject = allocation.float() * valid[:, None]
    chosen = subject.sum(1)
    outside = valid.float() - chosen
    counts = torch.cat((subject, outside[:, None]), dim=1).sum(-1)
    subject_count = expected.gt(0).sum(-1).clamp_min(1)
    mass = expected.gt(0) / expected.clamp_min(1) / subject_count[:, None]
    scale, same = pair_weights(expected, counts[:, -1])
    scale = scale / subject_count[:, None, None]
    if pair is not None:
        # Distinct persons are required in every pair, including within a group.
        diagonal = torch.eye(pair.shape[-1], device=pair.device, dtype=torch.bool)
        pair = pair.masked_fill(diagonal, 0).float()
    unary = unary.float()
    bound = bound_read(unary, pair, subject, torch.cat((subject, outside[:, None]), dim=1), mass, scale)
    mean = marginal_read(unary, pair, chosen, outside, counts, mass, scale, same, fixed_union=True)
    unbound = marginal_read(unary, pair, valid.float(), valid.float(), counts, mass, scale, same, fixed_union=False)
    one = counts[:, :-1].gt(0).sum(1) <= 1
    mean = torch.where(one, bound, mean)
    # With no unselected person the two uniform distributions coincide.
    unbound = torch.where(outside.sum(-1).eq(0), mean, unbound)
    return Readings(bound, mean, unbound)


class ACRR(nn.Module):
    """Token-to-person compatibility plus a shared directed pair interaction."""

    def __init__(
        self, width=32, text_reader="guided", reader="set", coordinates=True,
        relative_coordinates=False,
    ):
        super().__init__()
        if text_reader not in TEXT_READERS or reader not in VISUAL_READERS:
            raise ValueError("unknown ACRR reader")
        if relative_coordinates and (not coordinates or reader == "light"):
            raise ValueError("relative coordinates require a pair reader and boxes")
        self.width = width
        self.text_reader = text_reader
        self.reader = reader
        self.relative_coordinates = relative_coordinates
        self.text = nn.Linear(768, width, bias=False)
        self.person = nn.Linear(768, width, bias=False)
        self.scene = nn.Linear(768, width, bias=False)
        self.position = nn.Linear(4, width, bias=False) if coordinates else None
        self.text_norm = nn.LayerNorm(width)
        self.person_norm = nn.LayerNorm(width)
        if text_reader in {"guided", "ownership", "direct"}:
            self.pointer_query = nn.Linear(width, width, bias=False)
            self.token_key = nn.Linear(width, width, bias=False)
        if reader != "light":
            self.src = nn.Linear(width, width, bias=False)
            self.dst = nn.Linear(width, width, bias=False)
            self.q_src = nn.Linear(width, width, bias=False)
            self.q_dst = nn.Linear(width, width, bias=False)
        if reader == "attention":
            self.edge_key = nn.Linear(width, width, bias=False)
            self.edge_query = nn.Linear(width, width, bias=False)

    def encode_text(self, tokens, token_mask, pointers, subject_valid):
        h = self.text_norm(self.text(tokens.float()))
        common = masked_mean(h, token_mask)
        pointer = masked_mean(h[:, None], pointers)
        pointer = torch.where(pointers.any(-1)[..., None], pointer, common[:, None])
        if self.text_reader == "shared":
            query = common[:, None].expand_as(pointer)
        elif self.text_reader == "pointer":
            query = (pointer + common[:, None]) * 0.5
        else:
            q = self.pointer_query(pointer)
            k = self.token_key(h)
            attention = torch.einsum("bsd,btd->bst", q, k) / math.sqrt(self.width)
            if self.text_reader == "ownership":
                extra = torch.einsum("bd,btd->bt", self.pointer_query(common), k)
                logits = torch.cat((attention.masked_fill(~subject_valid[..., None], -1e4),
                                    extra[:, None] / math.sqrt(self.width)), dim=1)
                weights = logits.float().softmax(dim=1)[:, :-1] * token_mask[:, None]
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
            else:
                weights = attention.masked_fill(~token_mask[:, None], -1e4).float().softmax(dim=-1)
            query = (torch.einsum("bst,btd->bsd", weights.to(h.dtype), h) + common[:, None]) * 0.5
            if self.text_reader == "direct":
                return query, common, h, weights
        return query, common, None, None

    def kernels(self, encoded, person, scene, coordinates):
        query, common, tokens, ownership = encoded
        p = self.person(person.float())
        position = (
            self.position(coordinates.float() - 0.5)
            if self.position is not None else None
        )
        if position is not None and not self.relative_coordinates:
            p = p + position
        context = self.scene(scene.float())
        p = self.person_norm(p + context[:, None])
        temperature = math.sqrt(self.width)
        if tokens is None:
            unary = torch.einsum("bsd,bpd->bsp", query, p) / temperature
        else:
            # Token--person evidence is read before aggregation by Subject.
            interaction = torch.einsum("btd,bpd->btp", tokens, p) / temperature
            unary = torch.einsum("bst,btp->bsp", ownership.to(p.dtype), F.gelu(interaction))
        if self.reader == "light":
            return unary, None
        edges = self.src(p)[:, :, None] + self.dst(p)[:, None, :]
        if self.relative_coordinates:
            edges = edges + (position[:, None, :] - position[:, :, None])
        edges = F.gelu(edges)
        partners = torch.cat((query, common[:, None]), dim=1)
        text = F.gelu(self.q_src(query)[:, :, None] + self.q_dst(partners)[:, None, :])
        pair = torch.einsum("bsrd,bijd->bsrij", text, edges) / temperature
        if self.reader == "attention":
            compatibility = torch.einsum(
                "bsrd,bijd->bsrij", self.edge_query(text), self.edge_key(edges)
            ) / temperature
            # Assignment masks the edges before aggregation. Normalizing by
            # slot counts keeps the expectation exact for all assignments.
            pair = pair * compatibility.sigmoid() * 2
        return unary, pair

    def forward(self, tokens, token_mask, pointers, person, scene, coordinates,
                allocation, expected, valid):
        text = self.encode_text(tokens, token_mask, pointers, expected.gt(0))
        unary, pair = self.kernels(text, person, scene, coordinates)
        return assignment_readings(unary, pair, allocation, expected, valid)
