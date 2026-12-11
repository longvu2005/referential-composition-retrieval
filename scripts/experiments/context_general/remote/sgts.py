"""Subject-Guided Token Selection (SGTS) on the frozen SigLIP 2 text tower (GPU server).

Each Subject gets a soft visibility over the sentence tokens. The frozen text
tower re-encodes the sentence once per Subject with log-visibility added to the
attention logits of every layer, so each Subject view is a native joint-space
sentence embedding. Only the ownership module (and three mixing scalars) is
trained; the towers, the crop vectors and the cosine scoring stay frozen.

Ownership modes:
  full      every token visible to both Subjects (no binding; ablation)
  rule      tokens from a Subject's mention up to the next mention (diagnostic)
  position  learned weights over mention-relative position features
  content   position bias plus a low-rank read of the frozen token states

The module is symmetric in the two Subjects: one scorer is applied to
(token, own mention) and (token, other mention). Swapping the mention masks
swaps the two Subject views exactly.

Usage: sgts.py <config.json>. Keys: mode, seed, steps, out, fit, lr, bind.
Writes per-text Subject views [T,3,768] (Subject 1, Subject 2, full sentence),
ownership diagnostics and held-out metrics.
"""

import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

RUN = os.environ.get("RCR_RUN", "/workspace/runs/rcr-context-general-20261207")
MODEL = "google/siglip2-base-patch16-256"
REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
EOS, LENGTH, FEATURES = 1, 64, 9
DEV = "cuda"


def load(name):
    return torch.load(f"{RUN}/{name}", map_location="cpu", weights_only=False)


class Texts:
    """Token ids, mention masks and relative positions of every planned sentence."""

    def __init__(self):
        items = json.load(open(f"{RUN}/plan/texts.json"))
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, use_fast=True
        )
        encoded = tokenizer(
            [x["text"] for x in items],
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        n = len(items)
        self.ids = torch.zeros(n, LENGTH, dtype=torch.long)
        self.mention = torch.zeros(n, 2, LENGTH, dtype=torch.bool)
        self.content = torch.zeros(n, LENGTH, dtype=torch.bool)
        for t, (item, line, offsets) in enumerate(
            zip(items, encoded["input_ids"], encoded["offset_mapping"], strict=True)
        ):
            line, offsets = line[: LENGTH - 1], offsets[: LENGTH - 1]
            self.ids[t, : len(line)] = torch.tensor(line)
            self.ids[t, len(line)] = EOS
            self.content[t, : len(line)] = True
            for j, (a, b) in enumerate(offsets):
                for start, end, subject in item["spans"]:
                    if a < end and b > start:
                        self.mention[t, subject, j] = True
        self.keys = [x["key"] for x in items]
        self.offsets = self.relative_features()  # [T,2,64,F]
        self.rule = self.right_rule()

    def relative_features(self):
        """[T,2,64,F] position of each token relative to the mentions of each Subject.

        For Subject k at token i: whether the nearest mention before i is k or
        the other Subject, the same for the nearest mention after i, whether no
        mention precedes or follows, two distance decays, and a bias.
        """
        n = len(self.ids)
        out = torch.zeros(n, 2, LENGTH, FEATURES)
        for t in range(n):
            owner = torch.full((LENGTH,), -1)
            owner[self.mention[t, 0]] = 0
            owner[self.mention[t, 1]] = 1
            last, last_at = [-1] * LENGTH, [0] * LENGTH
            current, where = -1, 0
            for i in range(LENGTH):
                if owner[i] >= 0:
                    current, where = int(owner[i]), i
                last[i], last_at[i] = current, i - where
            nxt = [-1] * LENGTH
            current = -1
            for i in range(LENGTH - 1, -1, -1):
                if owner[i] >= 0:
                    current = int(owner[i])
                nxt[i] = current
            for k in (0, 1):
                for i in range(LENGTH):
                    f = out[t, k, i]
                    f[0] = last[i] == k
                    f[1] = last[i] == 1 - k
                    f[2] = nxt[i] == k
                    f[3] = nxt[i] == 1 - k
                    f[4] = last[i] < 0
                    f[5] = nxt[i] < 0
                    decay = 2.718 ** (-last_at[i] / 8)
                    f[6] = decay if last[i] == k else 0.0
                    f[7] = decay if last[i] == 1 - k else 0.0
                    f[8] = 1.0
        return out

    def right_rule(self):
        """Diagnostic ownership: a token belongs to the last mentioned Subject."""
        own = torch.zeros(len(self.ids), 2, LENGTH)
        for t in range(len(self.ids)):
            last = -1
            for j in range(LENGTH):
                if self.mention[t, 0, j]:
                    last = 0
                elif self.mention[t, 1, j]:
                    last = 1
                if self.content[t, j]:
                    if last >= 0:
                        own[t, last, j] = 1
                    else:  # words before the first mention are shared
                        own[t, :, j] = 1
        return own


class Ownership(nn.Module):
    """Visibility of each token for each Subject from mention-relative position.

    One weight vector is shared by both Subjects, so exchanging the two mention
    masks exchanges the two visibilities exactly. Every token starts visible.
    """

    def __init__(self, mode, rank=8):
        super().__init__()
        self.mode = mode
        self.w = nn.Parameter(torch.zeros(FEATURES))
        with torch.no_grad():
            self.w[FEATURES - 1] = 3.0
        if mode == "content":
            self.token = nn.Linear(768, rank, bias=False)
            self.query = nn.Linear(768, rank, bias=False)
            nn.init.normal_(self.token.weight, std=0.01)
            nn.init.normal_(self.query.weight, std=0.01)

    def forward(self, features, states=None, mention=None):
        """features [N,2,64,F] -> visibility [N,2,64] of each token for each Subject."""
        logits = features @ self.w
        if self.mode == "content":
            count = mention.float().sum(-1, keepdim=True).clamp_min(1)
            anchor = (mention.float() @ states) / count  # [N,2,768]
            read = torch.einsum("nir,nkr->nki", self.token(states), self.query(anchor))
            logits = logits + read - read.flip(1)
        return torch.sigmoid(logits)


class Tower(nn.Module):
    """Frozen SigLIP 2 text tower with a per-token visibility bias on attention keys."""

    def __init__(self):
        super().__init__()
        model = AutoModel.from_pretrained(MODEL, revision=REVISION).text_model
        self.text = model.eval().requires_grad_(False)

    def forward(self, ids, visibility=None):
        hidden = self.text.embeddings(input_ids=ids)
        mask = None
        if visibility is not None:
            mask = visibility.clamp_min(1e-9).log()[:, None, None, :].to(hidden.dtype)
        hidden = self.text.encoder(inputs_embeds=hidden, attention_mask=mask)
        states = self.text.final_layer_norm(hidden.last_hidden_state)
        return F.normalize(self.text.head(states[:, -1]), dim=-1), states


def visibility_for(texts, ownership, tower, index, mode):
    """Visibility [n,2,64] of the indexed sentences (EOS and padding stay visible)."""
    ids = texts.ids[index].to(DEV)
    content = texts.content[index].to(DEV)
    mention = texts.mention[index].to(DEV)
    if mode == "full":
        vis = torch.ones(len(index), 2, LENGTH, device=DEV)
    elif mode == "rule":
        vis = texts.rule[index].to(DEV)
    else:
        states = None
        if mode == "content":
            with torch.no_grad():
                states = tower(ids)[1].float()
        vis = ownership(texts.offsets[index].to(DEV), states, mention)
    # A Subject always sees its own mention and never the other mention.
    vis = torch.where(mention, 1.0, vis)
    vis = torch.where(mention.flip(1), 0.0, vis) if mode != "full" else vis
    vis = torch.where(content[:, None], vis, 1.0)
    return ids, vis


def views(texts, ownership, tower, index, mode):
    """[n,3,768]: Subject 1 view, Subject 2 view and the full sentence."""
    ids, vis = visibility_for(texts, ownership, tower, index, mode)
    n = len(index)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        subject = tower(ids.repeat_interleave(2, 0), vis.reshape(2 * n, LENGTH))[0]
        with torch.no_grad():
            full = tower(ids)[0]
    return torch.cat((subject.float().view(n, 2, -1), full.float()[:, None]), 1), vis


INIT = (0.19, 0.93, 0.64, -1.54, 0.56, 1.25, 1.20, 0.47)  # light-head fit on rule views


def scores(vectors, bank, rows, col, weights, scale, swap=False):
    """H of candidate rows from bound, free and pair cosines (see heads.py)."""
    people = torch.stack(
        (bank[rows[:, col["person_a"]]], bank[rows[:, col["person_b"]]]), 1
    )
    if swap:
        people = people.flip(1)
    scene = bank[rows[:, col["image"]], 0]
    bound = torch.einsum("nkd,nkvd->nv", vectors[:, :2], people)
    scene_k = (vectors[:, :2] * scene[:, None]).sum(-1).sum(-1)
    free = torch.einsum("nd,nkd->n", vectors[:, 2], people[:, :, 0])
    pairs = torch.einsum("nd,nvd->nv", vectors[:, 2], bank[rows[:, col["pair"]]])
    parts = torch.cat((bound, scene_k[:, None], free[:, None], pairs), -1)
    return scale * (parts * weights).sum(-1)


def group_zscore(values, group, groups):
    ones = torch.ones_like(values)
    count = torch.zeros(groups, device=values.device).index_add_(0, group, ones)
    mean = (
        torch.zeros(groups, device=values.device).index_add_(0, group, values) / count
    )
    var = torch.zeros(groups, device=values.device).index_add_(
        0, group, (values - mean[group]) ** 2
    )
    return (values - mean[group]) / (var / count).sqrt().clamp_min(1e-3)[group]


def listwise(logits, group, labels, groups):
    top = torch.full((groups,), -1e9, device=logits.device).scatter_reduce(
        0, group, logits, "amax"
    )
    lse = (
        torch.zeros(groups, device=logits.device)
        .index_add_(0, group, (logits - top[group]).exp())
        .log()
        + top
    )
    positives = torch.zeros(groups, device=logits.device).index_add_(0, group, labels)
    loss = -torch.zeros(groups, device=logits.device).index_add_(
        0, group, (logits - lse[group]) * labels
    )
    return (loss / positives.clamp_min(1))[positives > 0].mean()


def group_ap(values, group, labels):
    aps = []
    for g in group.unique().tolist():
        use = group == g
        y = labels[use][values[use].argsort(descending=True)]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        ranks = torch.arange(1, len(y) + 1, device=y.device)
        aps.append(float((y.cumsum(0) / ranks)[y > 0].mean()))
    return round(sum(aps) / max(1, len(aps)), 4)


def main():
    arg = sys.argv[1]
    cfg = json.loads(open(arg).read() if os.path.exists(arg) else arg)
    torch.manual_seed(cfg["seed"])
    mode = cfg["mode"]
    texts, tower = Texts(), Tower().to(DEV)
    ownership = Ownership(mode).to(DEV)
    weights = nn.Parameter(torch.tensor(INIT, device=DEV))
    scale = nn.Parameter(torch.tensor(11.4, device=DEV))
    views768 = torch.load(
        os.environ.get(
            "RCR_VIEWS", "/workspace/runs/rcr-context-optim-20261207/views-768.pt"
        ),
        map_location="cpu",
        weights_only=False,
    )["vectors"]
    bank = F.normalize(views768.float(), dim=-1).to(DEV)  # [R,3,768]
    pooled = bank[:, 0]
    pooled_text = F.normalize(load("text-tokens.pt")["pooled"].float(), dim=-1).to(DEV)
    train = load("plan/trainlarge.pt")
    col = {n: k for k, n in enumerate(train["columns"])}
    ints = train["ints"].to(DEV)
    group_all, labels_all = ints[:, col["group"]], ints[:, col["label"]].float()
    albums = sorted({g["album"] for g in train["groups"]})
    held = set(albums[::5]) if cfg.get("fit", "split") == "split" else set()
    held_groups = torch.tensor(
        [g["album"] in held for g in train["groups"]], device=DEV
    )
    is_held = held_groups[group_all]
    fit_groups = (~held_groups).nonzero().flatten()
    rows_of = [[] for _ in train["groups"]]
    for row, g in enumerate(group_all.tolist()):
        rows_of[g].append(row)
    cosine = (pooled[ints[:, col["image"]]] * pooled_text[ints[:, col["text"]]]).sum(-1)
    offset = group_zscore(cosine, group_all, len(train["groups"]))
    is_dual = torch.tensor([g["case"] == "DUAL" for g in train["groups"]], device=DEV)

    def evaluate(mask):
        with torch.no_grad():
            index = ints[mask][:, col["text"]].unique()
            vectors = torch.zeros(len(texts.ids), 3, 768, device=DEV)
            for chunk in index.split(64):
                vectors[chunk] = views(texts, ownership, tower, chunk.cpu(), mode)[0]
            sub = ints[mask]
            v = vectors[sub[:, col["text"]]]
            h = scores(v, bank, sub, col, weights, scale)
            hs = scores(v, bank, sub, col, weights, scale, swap=True)
            g, y = group_all[mask], labels_all[mask]
            z = h
            dual = is_dual[g]
            out = {}
            for tag, use in (("DUAL", dual), ("REL", ~dual)):
                pos = (y > 0) & use
                out[tag] = {
                    "cosine": group_ap(offset[mask][use], g[use], y[use]),
                    "h": group_ap(h[use], g[use], y[use]),
                    "cosine+h": group_ap((offset[mask] + z)[use], g[use], y[use]),
                    "binding": round(float(((h - hs)[pos] > 0).float().mean()), 4),
                }
            return out

    result = {"config": cfg, "history": []}
    steps = cfg.get("steps", 0) if mode in ("position", "content") else 0
    if steps:
        optimizer = torch.optim.Adam(
            [
                {"params": list(ownership.parameters()), "lr": cfg.get("lr", 0.05)},
                {"params": [weights, scale], "lr": cfg.get("head_lr", 0.005)},
            ]
        )
        generator = torch.Generator().manual_seed(cfg["seed"])
        start = time.time()
        for step in range(steps):
            picks = fit_groups[
                torch.randperm(len(fit_groups), generator=generator)[:16]
            ]
            rows = torch.tensor(
                [r for g in picks.tolist() for r in rows_of[g]], device=DEV
            )
            sub = ints[rows]
            index, inverse = sub[:, col["text"]].unique(return_inverse=True)
            vectors, _ = views(texts, ownership, tower, index.cpu(), mode)
            v = vectors[inverse]
            h = scores(v, bank, sub, col, weights, scale)
            local = torch.unique(sub[:, col["group"]], return_inverse=True)[1]
            count = int(local.max()) + 1
            y = sub[:, col["label"]].float()
            loss = listwise(offset[rows] + h, local, y, count)
            if cfg.get("bind", 0):
                hs = scores(v, bank, sub, col, weights, scale, swap=True)
                loss = loss + cfg["bind"] * F.softplus(-(h - hs)[y > 0]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if (step + 1) % cfg.get("eval_every", 25) == 0 or step == steps - 1:
                entry = {"step": step + 1, "loss": round(float(loss.detach()), 4)}
                if is_held.any():
                    entry["held"] = evaluate(is_held)
                entry["weights"] = [round(float(x), 2) for x in weights]
                result["history"].append(entry)
                print(json.dumps(entry), f"{time.time() - start:.0f}s", flush=True)
    result["all"] = evaluate(torch.ones_like(is_held))
    if is_held.any():
        result["held"] = evaluate(is_held)
        result["fit"] = evaluate(~is_held)
    print(
        json.dumps({k: result[k] for k in ("all", "held", "fit") if k in result}),
        flush=True,
    )
    with torch.no_grad():
        vectors = torch.zeros(len(texts.ids), 3, 768)
        visibility = torch.zeros(len(texts.ids), 2, LENGTH)
        for chunk in torch.arange(len(texts.ids)).split(64):
            v, vis = views(texts, ownership, tower, chunk, mode)
            vectors[chunk], visibility[chunk] = v.cpu(), vis.cpu()
    torch.save(
        {
            "result": result,
            "vectors": vectors,
            "visibility": visibility,
            "keys": texts.keys,
            "weights": weights.detach().cpu(),
            "scale": float(scale),
            "ownership": {
                k: v.detach().cpu() for k, v in ownership.state_dict().items()
            },
        },
        cfg["out"],
    )
    print("saved", cfg["out"], flush=True)


if __name__ == "__main__":
    main()
