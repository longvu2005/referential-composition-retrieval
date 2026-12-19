"""Frozen position reading and identity-anchored pair evidence."""

import torch
import torch.nn.functional as F
from torch import nn

TOP = 4


@torch.no_grad()
def role_tokens(views, device):
    """Frozen word states and mention distances of queries naming both Subjects."""
    if not hasattr(views, "role_tokens"):
        from rcr.whoweave.reader.model import distance_buckets, reader_tokens

        resources = views.reader.resources
        tokenizer = resources.tokenizer
        ids, masks, content = reader_tokens(
            views.samples, tokenizer, 64, tokenizer.eos_token_id
        )
        named = torch.nonzero(masks.any(-1).all(-1)).flatten()
        table = resources.tower.embeddings.token_embedding
        row = torch.full((len(ids),), -1)
        row[named] = torch.arange(len(named))
        masks = masks[named]
        start = masks.long().argmax(-1)
        views.role_tokens = {
            "row": row.to(device),
            "words": F.normalize(
                table(ids[named].to(table.weight.device)).float(), dim=-1
            ).to(device),
            "content": content[named].to(device),
            "distance": distance_buckets(masks.flatten(0, 1))
            .view(*masks.shape)
            .to(device),
            "reverse": (start[:, 1] < start[:, 0]).to(device),
        }
    return views.role_tokens


def relative_geometry(person, other):
    """The grounder's five relative features of another person."""
    delta = ((other[..., :2] - person[..., :2]) / person[..., 2:]).clamp(-5, 5)
    ratio = (other[..., 2:].log() - person[..., 2:].log()).sum(-1, keepdim=True)
    return torch.cat((delta, delta.abs(), ratio.clamp(-4, 4)), -1)


class PositionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_attention = nn.Linear(768, 2)
        self.geometry_projection = nn.Linear(1536, 5, bias=False)
        nn.init.zeros_(self.geometry_projection.weight)
        self.mention_distance = nn.Parameter(torch.zeros(13, 2))

    def forward(self, tokens, rows, dropout=0.0):
        """Geometry preference of each Subject [Q, 2, 5] from role-conditioned words."""
        words = tokens["words"][rows]
        logits = (
            self.token_attention(words)[:, None]
            + self.mention_distance[tokens["distance"][rows]]
        )
        content = tokens["content"][rows][:, None, :, None]
        weight = logits.masked_fill(~content, -1e4).softmax(2)
        read = torch.einsum("qkth,qtd->qkhd", weight, words).flatten(2)
        return self.geometry_projection(F.dropout(read, dropout, self.training))


@torch.no_grad()
def position_vectors(ev, tokens):
    views = ev.condition_views
    if "fitted" not in tokens:
        named = tokens["row"] >= 0
        if hasattr(views, "fitted_relation"):
            tokens["fitted"] = views.fitted_relation[named]
        else:
            with torch.random.fork_rng(devices=[]):
                reader = (
                    getattr(views, "position_reader_class", PositionReader)()
                    .to(ev.device)
                    .eval()
                )
            reader.load_state_dict(ev.position_state)
            tokens["fitted"] = reader(
                tokens, torch.arange(int(named.sum()), device=ev.device)
            )
    return tokens["fitted"]


def attach_position(cfg, ev):
    from rcr.whoweave.evidence.fitted import load_phase

    record = load_phase(cfg, "position-reader")["values"]
    ev.position_state = record["state"]
    rows = {sid: q for q, sid in enumerate(record["sample_ids"])}
    views = ev.condition_views
    from rcr.whoweave.ablation.position_controls import reader_class

    views.position_reader_class = reader_class(cfg)
    if all(s["sample_id"] in rows for s in views.samples):
        views.fitted_relation = record["vectors"][
            [rows[s["sample_id"]] for s in views.samples]
        ].to(ev.device)
    else:
        # Locked TEST is public inference through the selected full-TRAIN reader.
        tokens = role_tokens(views, ev.device)
        values = position_vectors(ev, tokens)
        views.fitted_relation = values.new_zeros(len(views.samples), 2, 5)
        views.fitted_relation[tokens["row"] >= 0] = values
        for q, sample in enumerate(views.samples):
            if sample["sample_id"] in rows:
                views.fitted_relation[q] = record["vectors"][
                    rows[sample["sample_id"]]
                ].to(ev.device)
        tokens.pop("fitted", None)


def pair_evidence(model, ev, run, pick, stats, x, local, member, owner):
    B, m = len(pick), run["candidate_image_indices"].shape[1]
    result = x.new_zeros(B * m, model.pair_encoder[2].out_features)
    refs = run["reference_detection_rows"][pick]
    if not len(local) or not refs.shape[1]:
        return result.view(B, m, result.shape[-1])
    tokens = role_tokens(ev.condition_views, x.device)
    query = [ev.condition_views.by_id[run["sample_ids"][q]] for q in pick.tolist()]
    token_row = tokens["row"][query]
    order = (refs < 0).float().argsort(dim=1, stable=True)[:, : member.shape[1]]
    slots = run["reference_subject_indices"][pick].gather(1, order)
    role = torch.stack([member & (slots == s) for s in range(2)], 1)
    usable = (token_row >= 0) & role.any(-1).all(-1)
    # Detection rows in the order returned by features().
    low = run["query_detection_offsets"][pick]
    lengths = run["query_detection_offsets"][pick + 1] - low
    index = torch.arange(int(lengths.sum()), device=x.device)
    index += torch.repeat_interleave(low - lengths.cumsum(0) + lengths, lengths)
    source = torch.repeat_interleave(torch.arange(B, device=x.device), lengths)
    rows = run["candidate_detection_rows"][index[member.any(1)[source]]].long()
    # Subject-level identity: the best member match of every detection.
    a = x[..., 0][:, None].masked_fill(~role[owner], float("-inf")).amax(-1)
    count = torch.bincount(local, minlength=B * m)
    place = torch.arange(len(local), device=x.device) - (count.cumsum(0) - count)[local]
    width = max(TOP, int(count.max()))
    dense = x.new_full((B * m, width, 2), float("-inf"))
    dense[local, place] = a
    table = rows.new_zeros(B * m, width)
    table[local, place] = rows
    use = torch.nonzero(usable[:, None].expand(B, m).flatten() & (count >= 2))[:, 0]
    if not len(use):
        return result.view(B, m, result.shape[-1])
    best, where = dense[use].topk(TOP, dim=1)
    people = ev.people[table[use][..., None].expand(-1, -1, 2).gather(1, where)]
    total = best[:, :, None, 0] + best[:, None, :, 1]
    absent = ~total.isfinite() | (where[:, :, None, 0] == where[:, None, :, 1])
    # Mask after dividing: an infinite logit would give the temperature NaN.
    scale = model.log_temperature.exp()
    logits = total.masked_fill(absent, 0) / scale
    logits = logits.masked_fill(absent, float("-inf")).flatten(1)
    # Either Subject, or both, may match nobody; two Subjects never share a person.
    missing = ~best.isfinite()
    nobody = model.absent_logit(stats)
    single = (best.masked_fill(missing, 0) / scale + nobody).masked_fill(
        missing, float("-inf")
    )
    states = torch.cat(
        (logits, single.flatten(1), (2 * nobody).expand(len(logits), 1)), 1
    )
    weight = states.softmax(-1)[:, : logits.shape[1]]
    owners = use // m
    active = torch.nonzero(usable).flatten()
    vectors = x.new_zeros(B, 2, 5).index_copy(
        0, active, position_vectors(ev, tokens)[token_row[active]]
    )[owners][:, :, None, None]
    one, two = people[:, :, None, 0], people[:, None, :, 1]
    relation = (vectors[:, 0] * relative_geometry(one, two)).sum(-1) + (
        vectors[:, 1] * relative_geometry(two, one)
    ).sum(-1)
    mean, std = (s[0] for s in stats["pair_features"])
    identity = (best.clamp_min(-1) - mean) / std
    first = identity[:, :, None, 0].expand_as(relation)
    second = identity[:, None, :, 1].expand_as(relation)
    # Present the pair in mention order, so exchanging labels changes nothing.
    reverse = tokens["reverse"][token_row[owners]][:, None, None]
    pair = torch.stack(
        (
            torch.where(reverse, second, first),
            torch.where(reverse, first, second),
            relation,
        ),
        -1,
    )
    e = model.pair_encoder(pair.flatten(1, 2))
    return result.index_copy(0, use, (weight[..., None] * e).sum(1)).view(
        B, m, result.shape[-1]
    )
