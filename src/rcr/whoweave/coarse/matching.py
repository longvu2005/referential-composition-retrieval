"""Identity representation: partial Hungarian correspondence with exclusive targets and
NULLs.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


@torch.no_grad()
def partial_identity_matching(
    similarity: Tensor,
    membership: Tensor,
    target_mask: Tensor,
    assignment_threshold: float,
) -> tuple[Tensor, Tensor]:
    """Return CPU indices and coverage from confidence-weighted Hungarian assignment.

    Each selected reference has a private null column. Targets are unique across
    Subjects; identity-threshold ties choose null. Inputs are batched FP32
    identity cosines, exclusive memberships and target padding masks.
    """
    from scipy.optimize import linear_sum_assignment

    b, s, q = membership.shape
    t = similarity.shape[-1]
    weights = membership.detach().float()
    confidence, owner = weights.max(1)
    weights = weights * F.one_hot(owner, s).permute(0, 2, 1)
    per_subject = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
    importance = per_subject.sum(1)
    valid = target_mask.bool()
    if q and t:
        packed = (
            torch.cat(
                [similarity.float().flatten(1), importance, confidence, valid.float()],
                dim=1,
            )
            .cpu()
            .numpy()
        )
        similarity_cpu, priority_cpu, confidence_cpu, valid_cpu = np.split(
            packed, np.cumsum([q * t, q, q]), axis=1
        )
        similarity_cpu = similarity_cpu.reshape(b, q, t)
        selected_cpu = confidence_cpu > 0
        valid_cpu = valid_cpu.astype(bool)
        assigned = np.full((b, q), -1, dtype=np.int64)
        counts = selected_cpu.sum(1)
        singles = np.flatnonzero((counts == 1) & valid_cpu.any(1))
        if len(singles):
            # One selected crop has no competing assignments. Use the same FP32
            # utility and column order as the one-row solver (including ties).
            row = selected_cpu[singles].argmax(1)
            pair = similarity_cpu[singles, row]
            valid = valid_cpu[singles]
            if not np.isfinite(pair[valid]).all():
                raise ValueError("non-finite identity evidence in fine matching")
            allowed = valid & (pair > assignment_threshold)
            utility = priority_cpu[singles, row, None] * (pair - assignment_threshold)
            column = np.where(allowed, utility, -np.inf).argmax(1)
            assigned[singles, row] = np.where(allowed.any(1), column, -1)
        for n in np.flatnonzero((counts > 1) & valid_cpu.any(1)):
            rows = np.flatnonzero(selected_cpu[n])
            columns = np.flatnonzero(valid_cpu[n])
            pair = similarity_cpu[n][np.ix_(rows, columns)]
            if not np.isfinite(pair).all():
                raise ValueError("non-finite identity evidence in fine matching")
            utility = priority_cpu[n, rows, None] * (pair - assignment_threshold)
            # Forbid nonpositive real edges. Private nulls always remain feasible.
            utility = np.where(pair > assignment_threshold, utility, -np.inf)
            null = np.full((len(rows), len(rows)), -np.inf)
            np.fill_diagonal(null, 0)
            row, column = linear_sum_assignment(
                np.concatenate((utility, null), axis=1), maximize=True
            )
            real = column < len(columns)
            assigned[n, rows[row[real]]] = columns[column[real]]
        indices_cpu = torch.from_numpy(assigned)
    else:
        indices_cpu = torch.full((b, q), -1, dtype=torch.long)
    matched = indices_cpu.to(membership.device, non_blocking=True) >= 0
    subject_coverage = (per_subject * matched[:, None]).sum(-1).clamp(0, 1)
    coverage = (subject_coverage.sum(-1) / max(s, 1)).clamp(0, 1)
    return indices_cpu, coverage
