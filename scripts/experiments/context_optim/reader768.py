"""Learned relation reader on 768-px SigLIP 2 views, fit on reviewed canonical TRAIN candidates.

Per candidate: pair views (union, upper, wide), the full image, and three views
of each assigned Subject (tight, wide, upper). Text: the anonymized caption and
the public per-Subject clause prompts. The reader scores both slot orders.
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.data import inference_sample, load_rcr_data
from rcr.proposed.conditions import condition
from scripts.experiments.context_optim.common import OUT, ROOT, load_torch
from scripts.experiments.context_optim.features import encode_texts
from scripts.experiments.context_optim.region_text import region_prompts

FEATURES = (
    "union_cap", "upper_cap", "wide_cap", "full_cap",
    "union_minus_full", "upper_minus_full", "wide_minus_full",
    "tight_clause", "pwide_clause", "pupper_clause",
    "pwide_minus_tight", "pupper_minus_tight",
)


class Bank768:
    def __init__(self, name="views-768.pt"):
        saved = load_torch(OUT / "regions" / name)
        rows = json.loads((OUT / "regions/plan-768.json").read_text())["rows"]
        vectors = F.normalize(saved["vectors"].float(), dim=-1)
        self.pair, self.person, self.image = {}, {}, {}
        for k, r in enumerate(rows):
            kind = r["key"][0]
            if kind.endswith("pair"):
                a, b = r["key"][2], r["key"][3]
                self.pair[(kind, r["key"][1], min(a, b), max(a, b))] = vectors[k]
            elif kind.endswith("person"):
                self.person[tuple(r["key"])] = vectors[k]
            else:
                self.image[r["key"][1]] = vectors[k, 0]
        plan = json.loads((OUT / "regions/plan.json").read_text())["rows"]
        self.eval_path = {r["image"]: r["path"] for r in plan}


def candidate_tensors(bank, kind, images, slot_pairs, paths):
    """pair [n,3,D], person [n,2,3,D] in the given slot order, full [n,D]."""
    pair = torch.stack(
        [bank.pair[(f"{kind}-pair", im, min(a, b), max(a, b))] for im, (a, b) in zip(images, slot_pairs, strict=True)]
    )
    person = torch.stack(
        [
            torch.stack([bank.person[(f"{kind}-person", im, s)] for s in (a, b)])
            for im, (a, b) in zip(images, slot_pairs, strict=True)
        ]
    )
    full = torch.stack([bank.image[p] for p in paths])
    return pair, person, full


class Reader(torch.nn.Module):
    def __init__(self, rank=16, dim=768, adapt=True):
        super().__init__()
        self.adapt = adapt
        self.u = torch.nn.Parameter(torch.randn(dim, rank) * 0.01)
        self.v = torch.nn.Parameter(torch.zeros(dim, rank))
        self.w = torch.nn.Parameter(torch.zeros(len(FEATURES)))
        self.temperature = 0.05

    def project(self, x):
        if not self.adapt:
            return x
        return F.normalize(x + (x @ self.u) @ self.v.T, dim=-1)

    def features(self, pair, person, full, caption, clauses):
        """Returns [n, 2 orders, F]."""
        p = self.project(pair)
        q = self.project(person)
        f = self.project(full)
        cap = F.normalize(caption, dim=-1)
        c = p @ cap  # [n,3]
        cf = f @ cap  # [n]
        active = clauses.norm(dim=-1).gt(0).float()
        count = active.sum().clamp_min(1)
        text = F.normalize(clauses + 1e-8, dim=-1) * active[:, None]
        out = []
        for order in (0, 1):
            qq = q if order == 0 else q.flip(1)
            per = torch.einsum("npvd,pd->nv", qq, text) / count  # [n,3] tight, wide, upper
            cols = torch.stack(
                (
                    c[:, 0], c[:, 1], c[:, 2], cf,
                    c[:, 0] - cf, c[:, 1] - cf, c[:, 2] - cf,
                    per[:, 0], per[:, 1], per[:, 2],
                    per[:, 1] - per[:, 0], per[:, 2] - per[:, 0],
                ),
                -1,
            )
            out.append(cols)
        return torch.stack(out, 1) * 10

    def forward(self, pair, person, full, caption, clauses):
        return self.features(pair, person, full, caption, clauses) @ self.w


def query_texts(public, vectors):
    caption = vectors[region_prompts(public)["caption"]]
    parsed = condition(public)
    prompts = parsed.prompts if parsed else ("", "")
    clauses = torch.stack([vectors[p] if p else torch.zeros(768) for p in prompts])
    return caption, clauses


def train_groups(bank):
    plan = json.loads((OUT / "regions/plan-train-large.json").read_text())
    data = load_rcr_data(ROOT / "dataset/data/final")
    samples = {s["sample_id"]: s for s in data.samples}
    publics = {q["sample_id"]: inference_sample(samples[q["sample_id"]]) for q in plan["queries"]}
    texts = set()
    for p in publics.values():
        texts.add(region_prompts(p)["caption"])
        if c := condition(p):
            texts.update(t for t in c.prompts if t)
    vectors = encode_texts(texts)
    vectors[""] = torch.zeros(768)
    groups = []
    for q in plan["queries"]:
        rows = [plan["rows"][e["row"]] for e in q["entries"]]
        pair, person, full = candidate_tensors(
            bank, "train", [r["image_id"] for r in rows], [tuple(r["slots"]) for r in rows], [r["path"] for r in rows]
        )
        caption, clauses = query_texts(publics[q["sample_id"]], vectors)
        album = q["sample_id"].split("__")[1].split("_", 1)[0]
        groups.append(
            {
                "pair": pair, "person": person, "full": full, "caption": caption, "clauses": clauses,
                "labels": torch.tensor([e["positive"] for e in q["entries"]]),
                "album": album, "case": q["case"],
            }
        )
    return groups


def listwise(model, groups):
    losses = []
    for g in groups:
        s = model(g["pair"], g["person"], g["full"], g["caption"], g["clauses"])[:, 0] / 1.0
        losses.append(-s.log_softmax(0)[g["labels"]].mean())
    return torch.stack(losses).mean()


def fit_reader(groups, *, rank=16, wd=1e-3, steps=200, lr=0.01, adapt=True, seed=0, init_w=None):
    torch.manual_seed(seed)
    model = Reader(rank=rank, adapt=adapt)
    if init_w is not None:
        with torch.no_grad():
            model.w.copy_(torch.as_tensor(init_w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = listwise(model, groups) + wd * (model.u.square().sum() + model.v.square().sum()) + 1e-3 * model.w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def group_ap(model, groups):
    from rcr.evaluation.metrics import average_precision

    aps = []
    for g in groups:
        s = model(g["pair"], g["person"], g["full"], g["caption"], g["clauses"])[:, 0]
        order = s.argsort(descending=True).tolist()
        aps.append(average_precision(order, set(g["labels"].nonzero().flatten().tolist())))
    return float(np.mean(aps))


@torch.no_grad()
def cohort_scores(model, cohort, bank):
    """Reader scores for both slot orders on every supported candidate: [Q, M, 2]."""
    out = cohort.output
    x = torch.zeros((*out["base_scores"].shape, 2))
    texts = set()
    for p in cohort.public:
        texts.add(region_prompts(p)["caption"])
        if c := condition(p):
            texts.update(t for t in c.prompts if t)
    vectors = encode_texts(texts)
    vectors[""] = torch.zeros(768)
    for i, public in enumerate(cohort.public):
        ids = cohort.context[i].nonzero().flatten()
        if not len(ids) or condition(public) is None:
            continue
        images = cohort.images(i, ids).tolist()
        slots = [tuple(s) for s in out["target_slots"][i][ids].tolist()]
        paths = [bank.eval_path[im] for im in images]
        pair, person, full = candidate_tensors(bank, "eval", images, slots, paths)
        caption, clauses = query_texts(public, vectors)
        x[i, ids] = model(pair, person, full, caption, clauses)
    return x


class Packed:
    """Flat candidate tensors of many query groups for vectorized mini-batches."""

    def __init__(self, groups):
        self.pair = torch.cat([g["pair"] for g in groups])
        self.person = torch.cat([g["person"] for g in groups])
        self.full = torch.cat([g["full"] for g in groups])
        self.labels = torch.cat([g["labels"] for g in groups])
        self.gid = torch.cat([torch.full((len(g["labels"]),), k) for k, g in enumerate(groups)])
        self.caption = torch.stack([g["caption"] for g in groups])
        self.clauses = torch.stack([g["clauses"] for g in groups])
        self.offsets = torch.tensor([0] + [len(g["labels"]) for g in groups]).cumsum(0)
        self.groups = len(groups)

    def batch(self, picks):
        idx = torch.cat([torch.arange(self.offsets[k], self.offsets[k + 1]) for k in picks.tolist()])
        remap = torch.full((self.groups,), -1, dtype=torch.long)
        remap[picks] = torch.arange(len(picks))
        return idx, remap[self.gid[idx]]


def batch_scores(model, packed, idx, local, picks):
    p = model.project(packed.pair[idx])
    q = model.project(packed.person[idx])
    f = model.project(packed.full[idx])
    cap = F.normalize(packed.caption[picks], dim=-1)[local]
    raw = packed.clauses[picks][local]  # [n,2,D]
    active = raw.norm(dim=-1).gt(0).float()
    text = F.normalize(raw + 1e-8, dim=-1) * active[..., None]
    count = active.sum(-1).clamp_min(1)
    c = (p * cap[:, None]).sum(-1)
    cf = (f * cap).sum(-1)
    per = torch.einsum("npvd,npd->nv", q, text) / count[:, None]
    cols = torch.stack(
        (c[:, 0], c[:, 1], c[:, 2], cf, c[:, 0] - cf, c[:, 1] - cf, c[:, 2] - cf,
         per[:, 0], per[:, 1], per[:, 2], per[:, 1] - per[:, 0], per[:, 2] - per[:, 0]),
        -1,
    ) * 10
    return cols @ model.w


def segment_listwise(scores, local, labels, groups):
    big = torch.full((groups,), -1e9).scatter_reduce(0, local, scores, "amax", include_self=True)
    lse = torch.zeros(groups).index_add(0, local, (scores - big[local]).exp()).log() + big
    term = (scores - lse[local]) * labels.float()
    npos = torch.zeros(groups).index_add(0, local, labels.float()).clamp_min(1)
    return -(torch.zeros(groups).index_add(0, local, term) / npos).mean()


def fit_reader_fast(groups, *, rank=16, wd=1e-3, steps=300, lr=0.01, adapt=True, seed=0, init_w=None, batch=64):
    torch.manual_seed(seed)
    packed = Packed(groups)
    model = Reader(rank=rank, adapt=adapt)
    if init_w is not None:
        with torch.no_grad():
            model.w.copy_(torch.as_tensor(init_w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        picks = torch.randperm(packed.groups, generator=generator)[:batch]
        idx, local = packed.batch(picks)
        s = batch_scores(model, packed, idx, local, picks)
        loss = segment_listwise(s, local, packed.labels[idx], len(picks))
        loss = loss + wd * (model.u.square().sum() + model.v.square().sum()) + 1e-3 * model.w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model
