"""L5b: frozen unary geometry reading in place of relative pair reading."""

from pathlib import Path

import torch
from torch import nn

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation
from rcr.whoweave.rerank.evidence import RerankerEvidence
from rcr.whoweave.rerank.position import position_vectors, role_tokens


def unary_geometry(cfg):
    """Image-normalized centre, size and left-right rank of every detection [N, 5]."""
    from rcr.common.geometry import relative_detection_geometry
    from rcr.whoweave.evidence import load_evidence_artifact

    g = load_evidence_artifact(
        Path(cfg["evidence"]["candidate_bank_dir"]) / "gallery-geometry.pt"
    )
    rows, offsets = [], g["offsets"].tolist()
    for i, (a, b) in enumerate(zip(offsets, offsets[1:], strict=False)):
        if a == b:
            continue
        wh = g["image_sizes"][i].float().repeat(2)
        table, _ = relative_detection_geometry(
            g["boxes"][a:b].float() / wh,
            g["head_boxes"][a:b].float() / wh,
            g["head_valid"][a:b].bool(),
        )
        rows.append(table[:, [0, 1, 2, 3, 7]])
    return torch.cat(rows) if rows else torch.empty(0, 5)


class UnaryPositionEvidence(RerankerEvidence):
    def __init__(self, cfg, splits, device):
        super().__init__(cfg, splits, device)
        self.scene_tokens.unary = unary_geometry(cfg).to(device)


def segment_softmax(logits, segment, count, absent):
    top = logits.new_full((count, 2), -torch.inf)
    top.scatter_reduce_(
        0, segment[:, None].expand(-1, 2), logits, reduce="amax", include_self=True
    )
    top = torch.maximum(top, absent.expand_as(top))
    weight = (logits - top[segment]).exp()
    total = (absent - top).exp().index_add(0, segment, weight)
    return weight / total[segment]


def unary_training_geometry(ev, rows):
    table = unary_geometry(ev.cfg).to(ev.device)
    return table[rows[:, 0]], table[rows[:, 1]]


class UnaryPosition(SharedInitializationAblation):
    """Pool each person’s unary geometry with its identity evidence."""

    reranker_evidence_class = UnaryPositionEvidence

    def __init__(self, cfg):
        super().__init__(cfg)
        with torch.random.fork_rng(devices=[]):
            self.unary_encoder = nn.Sequential(
                nn.Linear(2, cfg["person_hidden_dim"]),
                nn.GELU(),
                nn.Linear(cfg["person_hidden_dim"], cfg["person_evidence_dim"]),
                nn.GELU(),
            )
        del self.pair_encoder

    def pair_evidence(self, ev, run, pick, stats, x, local, member, owner):
        B, m = len(pick), run["candidate_image_indices"].shape[1]
        views, refs = ev.condition_views, run["reference_detection_rows"][pick]
        zero = x.new_zeros(B, m, self.pair_output.shape[0])
        if not len(local) or not refs.shape[1]:
            return zero
        tokens = role_tokens(views, x.device)
        query = [views.by_id[run["sample_ids"][q]] for q in pick.tolist()]
        row = tokens["row"][query]
        order = (refs < 0).float().argsort(dim=1, stable=True)[:, : member.shape[1]]
        slots = run["reference_subject_indices"][pick].gather(1, order)
        role = torch.stack([member & (slots == s) for s in range(2)], 1)
        usable = (row >= 0) & role.any(-1).all(-1)
        if not usable.any():
            return zero
        fitted = position_vectors(ev, tokens)
        low = run["query_detection_offsets"][pick]
        lengths = run["query_detection_offsets"][pick + 1] - low
        index = torch.arange(int(lengths.sum()), device=x.device)
        index += torch.repeat_interleave(low - lengths.cumsum(0) + lengths, lengths)
        source = torch.repeat_interleave(torch.arange(B, device=x.device), lengths)
        rows = run["candidate_detection_rows"][index[member.any(1)[source]]].long()
        keep = usable[owner]
        rows, seg, own = rows[keep], local[keep], owner[keep]
        a = x[keep][..., 0][:, None].masked_fill(~role[own], float("-inf")).amax(-1)
        position = (fitted[row[own]] * ev.scene_tokens.unary[rows][:, None]).sum(-1)
        mean, std = (s[0] for s in stats["pair_features"])
        e = self.unary_encoder(torch.stack(((a - mean) / std, position), -1))

        w = segment_softmax(
            a / self.log_temperature.exp(), seg, B * m, self.absent_logit(stats)
        )
        pooled = e.new_zeros(B * m, 2, e.shape[-1]).index_add_(0, seg, w[..., None] * e)
        return pooled.mean(1).view(B, m, -1)
