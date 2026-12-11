"""General Context Reasoner arms on frozen SigLIP 2 tokens (runs on the GPU server).

Arms (all read the anonymized sentence tokens, the mention masks of the two
Subjects, 17 tokens of each bound person crop, of the pair union crop and of the
full image, and the two body boxes):

  T  Subject-guided text attention with late fusion
  L  Subject-bound late interaction (token-wise MaxSim)
  J  Lightweight joint attention with exchangeable binding tags

Every arm is one function of the ordered pair (person of Subject 1, person of
Subject 2). Swapping the two mention masks together with the two people returns
the same score by construction, so no Subject-order shortcut exists.

Usage: reasoner.py <config.json or json text>. Keys: arm, seed, steps, out, and optional
fit ("all" or "split"), control ("none", "visual_null", "geometry_only"),
shuffle_binding, lbind, residual.
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

RUN = os.environ.get("RCR_RUN", "/workspace/runs/rcr-context-general-20261207")
DEV = "cuda"
D = 256


def load(name):
    return torch.load(f"{RUN}/{name}", map_location="cpu", weights_only=False)


class Bank:
    def __init__(self):
        text = load("text-tokens.pt")
        self.text = text["tokens"].to(DEV)  # [T,64,768] fp16
        self.pooled_text = F.normalize(text["pooled"].float(), dim=-1).to(DEV)
        self.mentions = text["mentions"].to(DEV)
        self.valid = text["valid"].to(DEV)
        # The visual bank stays in host memory; batches move to the GPU.
        self.visual = load("visual-tokens.pt")["tokens"]  # [R,17,768] fp16
        self.pooled_visual = F.normalize(self.visual[:, 16].float(), dim=-1).to(DEV)

    def tokens(self, rows):
        return self.visual[rows.cpu()].to(DEV, non_blocking=True).float()

    def batch(self, text, a, b, pair, image, geometry, swap=False):
        if swap:
            a, b = b, a
            geometry = torch.cat((geometry[:, 4:], geometry[:, :4]), 1)
        return {
            "x": self.text[text].float(),
            "valid": self.valid[text],
            "mentions": self.mentions[text],
            "a": self.tokens(a),
            "b": self.tokens(b),
            "u": self.tokens(pair),
            "g": self.tokens(image),
            "geometry": geometry.to(DEV),
        }

    def global_cosine(self, text, image):
        return (self.pooled_visual[image] * self.pooled_text[text]).sum(-1)


def box_features(geometry):
    """[N,2,8]: x0,y0,x1,y1,cx,cy,w,h of each person box."""
    boxes = geometry.view(-1, 2, 4)
    w = boxes[..., 2] - boxes[..., 0]
    h = boxes[..., 3] - boxes[..., 1]
    cx = (boxes[..., 0] + boxes[..., 2]) / 2
    cy = (boxes[..., 1] + boxes[..., 3]) / 2
    return torch.cat((boxes, torch.stack((cx, cy, w, h), -1)), -1)


class Front(nn.Module):
    """Shared projections of frozen text and visual tokens."""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, D))
        self.vis = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, D))
        self.cell = nn.Parameter(torch.zeros(17, D))
        self.kind = nn.Parameter(torch.zeros(3, D))
        self.box = nn.Sequential(nn.Linear(8, D), nn.GELU(), nn.Linear(D, D))
        self.absent = nn.Parameter(torch.zeros(D))
        self.drop = nn.Dropout(dropout)

    def forward(self, batch, control="none"):
        x = self.drop(self.text(batch["x"]))
        boxes = self.box(box_features(batch["geometry"]))  # [N,2,D]
        people = []
        for k, key in enumerate(("a", "b")):
            tokens = self.vis(batch[key])
            if control in ("visual_null", "geometry_only"):
                tokens = torch.zeros_like(tokens)
            tokens = tokens + self.cell + self.kind[0]
            if control != "visual_null":
                tokens = tokens + boxes[:, k, None]
            people.append(self.drop(tokens))
        scene = []
        for k, key in enumerate(("u", "g")):
            tokens = self.vis(batch[key])
            if control in ("visual_null", "geometry_only"):
                tokens = torch.zeros_like(tokens)
            scene.append(self.drop(tokens + self.cell + self.kind[k + 1]))
        mentions = batch["mentions"].float()  # [N,2,64]
        count = mentions.sum(-1, keepdim=True)
        queries = (mentions @ x) / count.clamp_min(1)
        queries = torch.where(count > 0, queries, self.absent.expand_as(queries))
        return x, queries, people, scene


def attend(query, keys, mask=None, scale=None):
    """Single-head attention weights of query [N,D] (or [N,K,D]) over keys [N,L,D]."""
    scale = scale or 1 / math.sqrt(keys.shape[-1])
    if query.dim() == 2:
        query = query[:, None]
    logits = (query @ keys.transpose(1, 2)) * scale
    if mask is not None:
        logits = logits.masked_fill(~mask[:, None], -1e4)
    return logits.softmax(-1)


class ArmT(nn.Module):
    """Subject-guided text attention: per-Subject and relation phrases, late fusion."""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.front = Front(dropout)
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.rel = nn.Parameter(torch.zeros(D))
        self.rq = nn.Linear(D, D)
        self.vq = nn.Linear(D, D)
        self.vk = nn.Linear(D, D)
        self.t_out = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        self.v_out = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        self.weights = nn.Parameter(torch.tensor([2.0, 2.0, 2.0]))
        self.bias = nn.Parameter(torch.zeros(()))

    def read(self, phrase, tokens):
        weights = attend(self.vq(phrase), self.vk(tokens))
        return (weights @ tokens).squeeze(1)

    def forward(self, batch, control="none"):
        x, queries, people, scene = self.front(batch, control)
        keys = self.k(x)
        subject = attend(self.q(queries), keys, batch["valid"]) @ x  # [N,2,D]
        relation_query = self.rq(queries.mean(1)) + self.rel
        relation = (attend(relation_query, keys, batch["valid"]) @ x).squeeze(1)
        score = 0
        for k in (0, 1):
            visual = self.read(subject[:, k], people[k])
            score = score + self.weights[0] * F.cosine_similarity(
                self.t_out(subject[:, k]), self.v_out(visual), dim=-1
            )
        for k in (0, 1):
            visual = self.read(relation, scene[k])
            score = score + self.weights[k + 1] * F.cosine_similarity(
                self.t_out(relation), self.v_out(visual), dim=-1
            )
        return score + self.bias


class ArmL(nn.Module):
    """Subject-bound late interaction: soft token ownership, then MaxSim per owner."""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.front = Front(dropout)
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.shared = nn.Parameter(torch.zeros(D))
        self.importance = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.t_out = nn.Linear(D, D)
        self.v_out = nn.Linear(D, D)
        self.scale = nn.Parameter(torch.tensor(8.0))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, batch, control="none"):
        x, queries, people, scene = self.front(batch, control)
        owners = torch.cat((self.q(queries), self.shared.expand(len(x), 1, D)), 1)
        ownership = (self.k(x) @ owners.transpose(1, 2) / math.sqrt(D)).softmax(-1)
        importance = self.importance(x).squeeze(-1).masked_fill(~batch["valid"], -1e4)
        importance = importance.softmax(-1)
        text = F.normalize(self.t_out(x), dim=-1)
        sims = []
        for tokens in (people[0], people[1], torch.cat(scene, 1)):
            visual = F.normalize(self.v_out(tokens), dim=-1)
            sims.append((text @ visual.transpose(1, 2)).amax(-1))
        sims = torch.stack(sims, -1)  # [N,64,3]
        score = (importance * (ownership * sims).sum(-1)).sum(-1)
        return self.scale * score + self.bias


class ArmJ(nn.Module):
    """Joint attention over sentence and bound visual tokens with binding tags."""

    def __init__(self, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.front = Front(dropout)
        self.tag = nn.Parameter(torch.randn(2, D) * 0.02)
        self.cls = nn.Parameter(torch.zeros(D))
        layer = nn.TransformerEncoderLayer(
            D, heads, 2 * D, dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

    def once(self, x, mentions, valid, people, scene, order):
        tags = self.tag[list(order)]  # tag of Subject 1, tag of Subject 2
        text = x + mentions.float().transpose(1, 2) @ tags
        tokens = [self.cls.expand(len(x), 1, D), text]
        tokens += [people[k] + tags[k] for k in (0, 1)] + scene
        sequence = torch.cat(tokens, 1)
        visual = sequence.shape[1] - 1 - x.shape[1]
        keep = torch.cat(
            (valid.new_ones(len(x), 1), valid, valid.new_ones(len(x), visual)), 1
        )
        out = self.encoder(sequence, src_key_padding_mask=~keep)
        return self.head(out[:, 0]).squeeze(-1)

    def forward(self, batch, control="none"):
        x, _, people, scene = self.front(batch, control)
        args = (x, batch["mentions"], batch["valid"], people, scene)
        if self.training:
            order = (0, 1) if torch.rand(()) < 0.5 else (1, 0)
            return self.once(*args, order)
        return (self.once(*args, (0, 1)) + self.once(*args, (1, 0))) / 2


ARMS = {"T": ArmT, "L": ArmL, "J": ArmJ}


def group_zscore(values, group, groups):
    count = torch.zeros(groups, device=values.device).index_add_(
        0, group, torch.ones_like(values)
    )
    mean = (
        torch.zeros(groups, device=values.device).index_add_(0, group, values) / count
    )
    var = (
        torch.zeros(groups, device=values.device).index_add_(
            0, group, (values - mean[group]) ** 2
        )
        / count
    )
    return (values - mean[group]) / var.sqrt().clamp_min(1e-3)[group]


def listwise(scores, group, labels, groups):
    top = torch.full((groups,), -1e9, device=scores.device).scatter_reduce(
        0, group, scores, "amax"
    )
    lse = (
        torch.zeros(groups, device=scores.device)
        .index_add_(0, group, (scores - top[group]).exp())
        .log()
        + top
    )
    log_p = (scores - lse[group]) * labels
    positives = torch.zeros(groups, device=scores.device).index_add_(0, group, labels)
    loss = -torch.zeros(groups, device=scores.device).index_add_(0, group, log_p)
    return (loss / positives.clamp_min(1))[positives > 0].mean()


def group_ap(scores, group, labels):
    aps = []
    for g in group.unique().tolist():
        use = group == g
        y = labels[use][scores[use].argsort(descending=True)]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        hits = y.cumsum(0)
        ranks = torch.arange(1, len(y) + 1, device=y.device)
        aps.append(float((hits / ranks)[y > 0].mean()))
    return sum(aps) / max(1, len(aps)), len(aps)


@torch.no_grad()
def predict(
    model, bank, ints, geometry, columns, control="none", swap=False, chunk=512
):
    model.eval()
    out = []
    for start in range(0, len(ints), chunk):
        rows = ints[start : start + chunk].to(DEV)
        batch = bank.batch(
            rows[:, columns["text"]],
            rows[:, columns["person_a"]],
            rows[:, columns["person_b"]],
            rows[:, columns["pair"]],
            rows[:, columns["image"]],
            geometry[start : start + chunk],
            swap=swap,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(batch, control).float().cpu())
    return torch.cat(out)


def main():
    arg = sys.argv[1]
    cfg = json.loads(open(arg).read() if os.path.exists(arg) else arg)
    torch.manual_seed(cfg["seed"])
    bank = Bank()
    train = load("plan/trainlarge.pt")
    columns = {name: k for k, name in enumerate(train["columns"])}
    ints, geometry = train["ints"], train["geometry"]
    albums = sorted({g["album"] for g in train["groups"]})
    held = set(albums[::5]) if cfg.get("fit", "split") == "split" else set()
    held_groups = torch.tensor([g["album"] in held for g in train["groups"]])
    is_held = held_groups[ints[:, columns["group"]]]
    fit_groups = (~held_groups).nonzero().flatten()
    by_group = [[] for _ in train["groups"]]
    for row, g in enumerate(ints[:, columns["group"]].tolist()):
        by_group[g].append(row)
    model = ARMS[cfg["arm"]](**cfg.get("model", {})).to(DEV)
    steps, batch_groups = cfg.get("steps", 800), cfg.get("batch", 24)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("wd", 0.05)
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, cfg.get("lr", 3e-4), total_steps=steps, pct_start=0.08
    )
    residual = cfg.get("residual", 1.0)
    all_cosine = bank.global_cosine(
        ints[:, columns["text"]].to(DEV), ints[:, columns["image"]].to(DEV)
    ).cpu()
    all_offset = group_zscore(
        all_cosine, ints[:, columns["group"]], len(train["groups"])
    )
    held_offset = all_offset[is_held]
    generator = torch.Generator().manual_seed(cfg["seed"])
    history, start = [], time.time()
    for step in range(steps):
        model.train()
        picks = fit_groups[
            torch.randperm(len(fit_groups), generator=generator)[:batch_groups]
        ]
        rows = torch.tensor([r for g in picks.tolist() for r in by_group[g]])
        sub = ints[rows].to(DEV)
        geo = geometry[rows]
        local = torch.unique(sub[:, columns["group"]], return_inverse=True)[1]
        labels = sub[:, columns["label"]].float()
        swap = False
        if cfg.get("shuffle_binding") and torch.rand((), generator=generator) < 0.5:
            swap = True
        batch = bank.batch(
            sub[:, columns["text"]],
            sub[:, columns["person_a"]],
            sub[:, columns["person_b"]],
            sub[:, columns["pair"]],
            sub[:, columns["image"]],
            geo,
            swap=swap,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(batch).float()
        count = int(local.max()) + 1
        offset = residual * group_zscore(
            bank.global_cosine(sub[:, columns["text"]], sub[:, columns["image"]]),
            local,
            count,
        )
        loss = listwise(h + offset, local, labels, count)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if (step + 1) % cfg.get("eval_every", 50) == 0 or step == steps - 1:
            entry = {"step": step + 1, "loss": round(float(loss.detach()), 4)}
            if is_held.any():
                held_h = predict(model, bank, ints[is_held], geometry[is_held], columns)
                held_group = ints[is_held][:, columns["group"]]
                held_y = ints[is_held][:, columns["label"]].float()
                entry["held_h"] = round(group_ap(held_h, held_group, held_y)[0], 4)
                entry["held_cosine+h"] = round(
                    group_ap(residual * held_offset + held_h, held_group, held_y)[0], 4
                )
            history.append(entry)
            print(json.dumps(entry), f"{time.time() - start:.0f}s", flush=True)
    result = {"config": cfg, "history": history, "train_seconds": time.time() - start}
    result["parameters"] = sum(p.numel() for p in model.parameters())
    # Held-out TRAIN-large albums: within-group AP of the offset and of offset + H.
    h_all = predict(model, bank, ints, geometry, columns)
    cosine = bank.global_cosine(
        ints[:, columns["text"]].to(DEV), ints[:, columns["image"]].to(DEV)
    ).cpu()
    group, labels = ints[:, columns["group"]], ints[:, columns["label"]].float()
    offset = group_zscore(cosine, group, len(train["groups"]))
    for name, mask in (("held", is_held), ("fit", ~is_held)):
        if mask.any():
            result[f"{name}_ap"] = {
                "cosine": group_ap(offset[mask], group[mask], labels[mask]),
                "h": group_ap(h_all[mask], group[mask], labels[mask]),
                "cosine+h": group_ap(
                    (residual * offset + h_all)[mask], group[mask], labels[mask]
                ),
            }
    print(
        json.dumps({k: v for k, v in result.items() if k.endswith("_ap")}), flush=True
    )
    # Cohort candidates: H for the bound and swapped orders, plus controls.
    outputs = {}
    for name in () if cfg.get("explore") else ("train", "dev", "confirm", "extra"):
        for seed in (0, 21):
            cands = load(f"plan/cands-{name}-{seed}.pt")
            cols = {n: k for k, n in enumerate(cands["columns"])}
            entry = {}
            for control in ("none", "visual_null", "geometry_only"):
                for swap in (False, True):
                    key = f"{control}/{'swapped' if swap else 'bound'}"
                    entry[key] = predict(
                        model,
                        bank,
                        cands["ints"],
                        cands["geometry"],
                        cols,
                        control,
                        swap,
                    )
            pairs = load(f"plan/pairs-{name}-{seed}.pt")
            if len(pairs["ints"]):
                pc = {n: k for k, n in enumerate(pairs["columns"])}
                for which in ("positive", "negative"):
                    view = {**pc, "text": pc[which]}
                    for control in ("none", "visual_null", "geometry_only"):
                        for swap in (False, True):
                            order = "swapped" if swap else "bound"
                            key = f"pair/{which}/{control}/{order}"
                            entry[key] = predict(
                                model,
                                bank,
                                pairs["ints"],
                                pairs["geometry"],
                                view,
                                control,
                                swap,
                            )
            outputs[f"{name}-{seed}"] = entry
    torch.save(
        {"result": result, "outputs": outputs, "state": model.state_dict()}, cfg["out"]
    )
    print("saved", cfg["out"], flush=True)


if __name__ == "__main__":
    main()
