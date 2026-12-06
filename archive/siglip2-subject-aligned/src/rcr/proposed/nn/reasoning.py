"""Reason over assigned members and directed Subject pairs in SigLIP space."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rcr.proposed.nn.binding import EvidenceBinding, masked_mean, read_attention
from rcr.proposed.nn.composition import ConditionEncoding


@dataclass
class ContextQuery:
    condition: ConditionEncoding
    people: Tensor
    owners: Tensor
    selected: Tensor
    reference_valid: Tensor


class _ReasoningBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, mask, bias):
        update = read_attention(self.attention, tokens, tokens, mask, bias=bias)
        tokens = self.norm1(tokens + self.dropout(update))
        return self.norm2(tokens + self.dropout(self.ffn(tokens))).masked_fill(
            ~mask[..., None], 0
        )


class FineReasoner(nn.Module):
    """Read aligned people and their scene separately in reference and target."""

    def __init__(self, input_dim, dim, num_heads, blocks, mlp_ratio, dropout):
        super().__init__()
        self.binding = EvidenceBinding(input_dim, dim, num_heads, dropout)
        self.source = nn.Embedding(2, dim)
        self.relation = nn.Sequential(
            nn.Linear(3 * dim + 5, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.blocks = nn.ModuleList(
            _ReasoningBlock(dim, num_heads, mlp_ratio, dropout) for _ in range(blocks)
        )
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    @staticmethod
    def _owner_roles(roles, owners):
        return roles.gather(1, owners[..., None].expand(-1, -1, roles.shape[-1]))

    def _read_people(self, roles, evidence, valid, source):
        seed = roles + self.source.weight[source]
        return (
            self.binding(seed[:, :, None], evidence)
            .squeeze(2)
            .masked_fill(~valid[..., None], 0)
        )

    def prepare_reference(self, condition, reference, membership, rows):
        """Prepare each condition/reference once, before expanding to candidates."""
        confidence, owners = membership.max(1)
        selected = confidence > 0
        roles = self._owner_roles(condition.roles, owners)
        projected = self.binding.project(reference).index_select(rows)
        valid = selected & projected.roi_mask.any(-1)
        people = self._read_people(roles, projected, valid, 0)
        return ContextQuery(condition, people, owners, selected, valid)

    def forward(self, query, target, query_rows, target_rows, matched):
        """Score a batch of fixed assignments. NULL slots stay masked."""
        condition = query.condition
        owners = query.owners[query_rows]
        selected = query.selected[query_rows]
        reference = query.people[query_rows]
        reference_valid = query.reference_valid[query_rows]
        roles = self._owner_roles(condition.roles[query_rows], owners)
        target = self.binding.project(target).index_select(target_rows)
        valid = selected & matched & target.roi_mask.any(-1)
        people = self._read_people(roles, target, valid, 1)

        subjects = condition.subjects[query_rows]
        bound = (
            owners[:, None]
            == torch.arange(subjects.shape[1], device=owners.device)[None, :, None]
        )
        matched_by_subject = bound & subjects[..., None] & valid[:, None]
        pairs, pair_valid = self._relations(
            condition.summary[query_rows],
            condition.order[query_rows],
            people,
            target.boxes,
            matched_by_subject,
        )
        # Reference and target stay in distinct slots. Missing people cannot
        # attend as keys or contribute to the readout.
        tokens = torch.cat((reference, people, pairs), 1)
        mask = torch.cat((reference_valid, valid, pair_valid), 1)
        width = reference.shape[1]
        different = ~torch.eye(width, dtype=torch.bool, device=tokens.device)
        cross_source = tokens.new_zeros(tokens.shape[1], tokens.shape[1])
        cross_source[:width, width : 2 * width].masked_fill_(different, -torch.inf)
        cross_source[width : 2 * width, :width].masked_fill_(different, -torch.inf)
        # For cross-source attention, a member reads only its own aligned view.
        # Pair tokens can still compare both Subjects and their members.
        bias = cross_source[None].masked_fill(~mask[..., None], 0)
        for block in self.blocks:
            tokens = block(tokens, mask, bias)
        evidence = masked_mean(
            tokens[:, reference.shape[1] :], torch.cat((valid, pair_valid), 1), 1
        )
        return self.score(evidence).squeeze(-1).float().masked_fill(~valid.any(-1), 0)

    def _relations(self, summary, order, people, boxes, matched):
        """Combine ordered condition roles and directed target geometry."""
        left, right = torch.triu_indices(
            order.shape[1], order.shape[1], 1, device=order.device
        )
        src, dst = order[:, left], order[:, right]
        rows = torch.arange(len(order), device=order.device)[:, None]
        endpoint = masked_mean(people[:, None], matched, 2)
        geometry = masked_mean(boxes[:, None], matched, 2)
        active = matched.any(-1)
        relative = _directed_geometry(geometry[rows, src], geometry[rows, dst])
        pairs = self.relation(
            torch.cat(
                (
                    summary[:, None].expand(-1, len(left), -1),
                    endpoint[rows, src],
                    endpoint[rows, dst],
                    relative,
                ),
                -1,
            )
        )
        valid = active[rows, src] & active[rows, dst]
        return pairs.masked_fill(~valid[..., None], 0), valid


def _directed_geometry(source, target):
    source_center, source_size = source.float().split(2, -1)
    target_center, target_size = target.float().split(2, -1)
    displacement = (target_center - source_center) / (source_size + 0.05)
    ratio = (target_size + 0.05).log() - (source_size + 0.05).log()
    intersection = (
        (
            torch.minimum(
                source_center + source_size / 2, target_center + target_size / 2
            )
            - torch.maximum(
                source_center - source_size / 2, target_center - target_size / 2
            )
        )
        .clamp_min(0)
        .prod(-1, keepdim=True)
    )
    union = (
        source_size.prod(-1, keepdim=True)
        + target_size.prod(-1, keepdim=True)
        - intersection
    )
    return torch.cat((displacement, ratio, intersection / union.clamp_min(1e-6)), -1)
