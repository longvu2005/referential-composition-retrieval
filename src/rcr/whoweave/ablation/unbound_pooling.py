"""All within-image identity/condition combinations, with bounded Cartesian chunks."""

import torch
from torch.utils.checkpoint import checkpoint

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation


def unbound_pool(encoder, x, local, member, B, m, *, chunk_size=256):
    """c=(body after APSI, head) moves as a block; normalize sum by n(n+1).

    Process one candidate and member at a time. Non-reentrant checkpointing
    recomputes phi per chunk during backward instead of retaining n² activations.
    """
    width = encoder[2].out_features
    output = []
    for candidate in range(B * m):
        v = x[local == candidate]
        n = len(v)
        values = []
        for r in range(member.shape[1]):
            if n == 0 or not member[candidate // m, r]:
                values.append(x.new_zeros(2 * width))
                continue
            total, most, maxima_count = x.new_zeros(width), None, None

            def reduce(v, start, stop, r, n):
                pairs = torch.arange(start, stop, device=x.device)
                features = torch.cat((v[pairs // n, r, :1], v[pairs % n, r, 1:]), -1)
                e = encoder(features)
                maximum = e.amax(0)
                return e.sum(0), maximum, (e.detach() == maximum.detach()).sum(0)

            for start in range(0, n * n, chunk_size):
                args = (v, start, min(start + chunk_size, n * n), r, n)
                a, b, count = (
                    checkpoint(reduce, *args, use_reentrant=False)
                    if torch.is_grad_enabled()
                    else reduce(*args)
                )
                total = total + a
                if most is None:
                    most, maxima_count = b, count
                else:
                    old = maxima_count * (most.detach() >= b.detach())
                    new = count * (b.detach() >= most.detach())
                    maxima_count = old + new
                    # Match global amax's equal-share subgradient at ties,
                    # independent of where chunk boundaries split the winners.
                    surrogate = (most * old + b * new) / maxima_count
                    most = torch.maximum(most.detach(), b.detach()) + (
                        surrogate - surrogate.detach()
                    )
            values.append(torch.cat((total / (n * (n + 1)), most)))
        weight = member[candidate // m].to(x.dtype)
        output.append(
            (torch.stack(values) * weight[:, None]).sum(0) / weight.sum().clamp_min(1)
        )
    return (
        torch.stack(output).reshape(B, m, 2 * width)
        if output
        else x.new_zeros(B, m, 2 * width)
    )


def segmented_unbound(encoder, x, local, member, B, m, *, limit=262144):
    """Pack valid (image,member) segments. Never split an amax across chunks."""
    width = encoder[2].out_features
    count = torch.bincount(local, minlength=B * m)
    candidates, refs = torch.where(
        (count > 0)[:, None] & member[torch.arange(B * m, device=x.device) // m]
    )
    if not len(candidates):
        return x.new_zeros(B, m, 2 * width)
    # local is grouped in packed query order, including mixed empty queries.
    n = count[candidates]
    first = (count.cumsum(0) - count)[candidates]
    sizes = n.square()
    totals = sizes.cumsum(0)
    if int(sizes.max()) > limit:
        return unbound_pool(encoder, x, local, member, B, m, chunk_size=limit)
    # Consecutive groups of start offsets bound the working set by 2 * limit.
    cuts = torch.unique_consecutive((totals - sizes) // limit, return_counts=True)[
        1
    ].tolist()

    def reduce(values, starts, r, length):
        size = length.square()
        idx = torch.repeat_interleave(
            torch.arange(len(size), device=values.device), size
        )
        t = torch.arange(len(idx), device=values.device) - (size.cumsum(0) - size)[idx]
        a = starts[idx] + t // length[idx]
        b = starts[idx] + t % length[idx]
        y = encoder(torch.cat((values[a, r[idx], :1], values[b, r[idx], 1:]), -1))
        total = y.new_zeros(len(size), width).index_add_(0, idx, y)
        maximum = torch.full_like(total, -torch.inf).scatter_reduce_(
            0, idx[:, None].expand_as(y), y, "amax", include_self=True
        )
        return torch.cat((total / (size + length)[:, None], maximum), -1)

    chunks = []
    for args in zip(first.split(cuts), refs.split(cuts), n.split(cuts), strict=True):
        chunks.append(
            checkpoint(reduce, x, *args, use_reentrant=False)
            if torch.is_grad_enabled()
            else reduce(x, *args)
        )
    z = x.new_zeros(B * m, 2 * width).index_add_(0, candidates, torch.cat(chunks))
    return z.view(B, m, -1) / member.sum(1).clamp_min(1)[:, None, None]


class UnboundPersonPooling(torch.nn.Module):
    def forward(self, encoder, x, local, member, B, m):
        return segmented_unbound(encoder, x, local, member, B, m)


class UnboundPooling(SharedInitializationAblation):
    def make_person_pooling(self, cfg):
        return UnboundPersonPooling()

    def pool_person_features(self, x, local, member, owner, B, m, run, pick):
        return self.person_pooling(self.person_encoder, x, local, member, B, m)
