"""E047: one learned membership mechanism for every Subject (labels: TRAIN supervision only).

E046 (TRAIN) located why the selector grounds better than SubjectGrounding. SubjectGrounding fails
on *which Subject* (two-Subject queries: 45% of the Subjects empty, 41% role-swapped) and on *how
many* (INDIVIDUAL: recall .96, precision .58). The raw description-crop cosine alone finds the
single annotated person 81-85% of the time, and exclusive joint decoding adds 2-3 points. The v3
selector adds regex position cues and a calibration MLP, and serves only singular descriptions.

E047 keeps the useful evidence (each Subject's description against body and head crops, and
exclusivity across Subjects) and replaces the regex route, the cue parser and the singular/plural
split by learned parts that are trained on every Subject, plural ones included:

  evidence   s_kj = a cos(t_k, body_j) + c cos(t_k, head_j)       a, c start at E022's 14.4, 3.6
                  + (A t_k).(B [body_j; head_j])                    rank 48       (--no-bilinear)
                  + (P [t_k; 1]).(Q g_j)                            rank 16       (--no-geometry)
             g_j: box geometry of E022's selector (centre, sizes, anchor x, left-right relative rank,
             head validity) and the one-hot ordinal from each side (1..5, 6+); position words are
             learned from the description vector, not parsed
  background beta, one logit per detection (exclusive softmax over background and Subjects)
  cardinality  log p(n | t_k), n in {1, ..., 5, 6+}, linear on [t_k; 1]       (--no-count: flat)
  decoding   exact MAP over exclusive member sets, every Subject has at least one person:
                 max  sum_k [ log p(|M_k| | t_k) + sum_{j in M_k} (s_kj - beta) ]
             one assignment problem per choice of count bins (6 per Subject); the 6+ bin has six
             mandatory slots plus optional slots that a detection takes only when s - beta > 0.
             The same code decodes one or two Subjects and one or many people.

Loss: per-detection cross-entropy over {background, Subjects} (the exclusive membership
likelihood) averaged per query, plus the cross-entropy of the count prior. The Subject text is the
dataset schema split of the selection sentence (the only sentence with an observed split).
TRAIN membership is out-of-fold over the 5 album folds of e042_lab; VAL membership comes from one
fit on all TRAIN queries. No VAL label is read.

Usage: python e047_membership.py <run> <mine> <bank_dir> <out_dir> [variant ...]
Variants (pre-registered): E047 (all parts), E047-nocount, E047-nogeo, E047-cos (count prior only).
Writes <out_dir>/<tag>.pt  {sample_id: {"members": [[detection, ...] per Subject],
                                        "probability": [[p, ...] per Subject]}}
and <out_dir>/<tag>.json  (out-of-fold TRAIN grounding against the annotation, by case and size).
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))

FOLDS = 5
BINS = 6  # count prior: 1, 2, 3, 4, 5, 6+
GEOMETRY = 9 + 2 * BINS
EPOCHS, BATCH, LR = 15, 32, 1e-3
VARIANTS = {
    "E047": dict(count=True, geometry=True, bilinear=True),
    "E047-nocount": dict(count=False, geometry=True, bilinear=True),
    "E047-nogeo": dict(count=True, geometry=False, bilinear=True),
    "E047-cos": dict(count=True, geometry=False, bilinear=False),
}


def size_bucket(n):
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def geometry_features(boxes, heads, valid, size):
    from rcr.proposed.nn.selector import relative_positions

    wh = size.float().repeat(2)
    geometry, ranks = relative_positions(boxes.float() / wh, heads.float() / wh, valid)
    ordinal = F.one_hot((ranks - 1).clamp(0, BINS - 1), BINS).flatten(1).float()
    return torch.cat((geometry, ordinal), 1)


class Membership(nn.Module):
    def __init__(self, bilinear=True, geometry=True, count=True):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(14.4))
        self.c = nn.Parameter(torch.tensor(3.6))
        self.beta = nn.Parameter(torch.tensor(1.8))
        self.drop = nn.Dropout(0.1)
        self.bilinear = bilinear
        self.geometry = geometry
        self.count = count
        if bilinear:
            self.A = nn.Linear(768, 48, bias=False)
            self.B = nn.Linear(1536, 48, bias=False)
            nn.init.zeros_(self.B.weight)
        if geometry:
            self.P = nn.Linear(769, 16, bias=False)
            self.Q = nn.Linear(GEOMETRY, 16, bias=False)
            nn.init.zeros_(self.Q.weight)
        if count:
            self.C = nn.Linear(769, BINS)

    def forward(self, text, body, head, geom):
        """text [B,S,768], body/head [B,K,768] (normalized), geom [B,K,G] -> s [B,S,K], prior [B,S,BINS]."""
        s = self.a * text @ body.transpose(1, 2) + self.c * text @ head.transpose(1, 2)
        lifted = torch.cat((text, torch.ones_like(text[..., :1])), -1)
        if self.bilinear:
            visual = torch.cat((body, head), -1)
            s = s + self.A(self.drop(text)) @ self.B(self.drop(visual)).transpose(1, 2)
        if self.geometry:
            s = s + self.P(lifted) @ self.Q(geom).transpose(1, 2)
        if self.count:
            prior = F.log_softmax(self.C(lifted), -1)
        else:
            prior = torch.zeros(*text.shape[:2], BINS, device=text.device)
        return s, prior


def collate(items, device):
    S = max(it["text"].shape[0] for it in items)
    K = max(it["body"].shape[0] for it in items)
    B = len(items)
    text = torch.zeros(B, S, 768)
    body = torch.zeros(B, K, 768)
    head = torch.zeros(B, K, 768)
    geom = torch.zeros(B, K, GEOMETRY)
    subj = torch.zeros(B, S, dtype=torch.bool)
    det = torch.zeros(B, K, dtype=torch.bool)
    target = torch.zeros(B, K, dtype=torch.long)  # 0 background, 1 + k Subject k
    count = torch.zeros(B, S, dtype=torch.long)
    for b, it in enumerate(items):
        s, k = it["text"].shape[0], it["body"].shape[0]
        text[b, :s], body[b, :k], head[b, :k], geom[b, :k] = it["text"], it["body"], it["head"], it["geom"]
        subj[b, :s], det[b, :k] = True, True
        if "gold" in it:
            gold = it["gold"]  # [s, k] bool
            for kk in range(s - 1, -1, -1):  # a detection in two Subjects keeps the first
                target[b, :k][gold[kk]] = 1 + kk
            count[b, :s] = (gold.sum(1) - 1).clamp(0, BINS - 1)
    return [t.to(device) for t in (text, body, head, geom, subj, det, target, count)]


def loss_of(model, batch):
    text, body, head, geom, subj, det, target, count = batch
    s, prior = model(text, body, head, geom)
    logits = torch.cat((model.beta.expand(s.shape[0], 1, s.shape[2]), s), 1)  # [B, 1+S, K]
    logits = logits.masked_fill(~torch.cat((torch.ones_like(subj[:, :1]), subj), 1)[..., None], -1e4)
    ce = F.cross_entropy(logits, target, reduction="none")  # [B, K]
    member = ((ce * det).sum(1) / det.sum(1).clamp_min(1)).mean()
    loss = member
    if model.count:
        loss = loss + F.nll_loss(prior[subj], count[subj])
    return loss, member


def fit(items, device, options, seed=0):
    torch.manual_seed(seed)
    model = Membership(**options).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(items))
        total, n = 0.0, 0
        for start in range(0, len(order), BATCH):
            batch = collate([items[i] for i in order[start : start + BATCH]], device)
            loss, member = loss_of(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + float(member), n + 1
        if epoch in (0, EPOCHS - 1):
            print(f"  epoch {epoch} membership loss {total / n:.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def scores(model, items, device):
    out = []
    for start in range(0, len(items), 64):
        chunk = items[start : start + 64]
        text, body, head, geom, subj, det, _, _ = collate(chunk, device)
        s, prior = model(text, body, head, geom)
        logits = torch.cat((model.beta.expand(s.shape[0], 1, s.shape[2]), s), 1)
        logits = logits.masked_fill(~torch.cat((torch.ones_like(subj[:, :1]), subj), 1)[..., None], -1e4)
        prob = logits.softmax(1)[:, 1:]
        for b, it in enumerate(chunk):
            S, K = it["text"].shape[0], it["body"].shape[0]
            w = (s[b, :S, :K] - model.beta).cpu().double().numpy()
            out.append((w, prior[b, :S].cpu().double().numpy(), prob[b, :S, :K].cpu().numpy()))
    return out


def decode(w, prior):
    """Exact MAP member sets (see module docstring). w [S, K], prior [S, BINS] -> list of index lists."""
    S, K = w.shape
    if K == 0:
        return [[] for _ in range(S)]
    best, best_sets = -np.inf, None
    big = 1e6
    for bins in np.ndindex(*([BINS] * S)):
        mandatory = [b + 1 for b in bins]
        if sum(mandatory) > K:
            continue
        rows, owner, optional = [], [], []
        for k, b in enumerate(bins):
            extra = int((w[k] > 0).sum()) if b == BINS - 1 else 0
            for r in range(mandatory[k] + extra):
                rows.append(k)
                optional.append(r >= mandatory[k])
        n_opt = sum(optional)
        cost = np.full((len(rows), K + n_opt), big)
        dummy = K
        for r, (k, opt) in enumerate(zip(rows, optional)):
            cost[r, :K] = -w[k]
            if opt:
                cost[r, dummy] = 0.0
                dummy += 1
        r_idx, c_idx = linear_sum_assignment(cost)
        if cost[r_idx, c_idx].max() >= big:
            continue
        sets = [[] for _ in range(S)]
        for r, c in zip(r_idx, c_idx):
            if c < K:
                sets[rows[r]].append(int(c))
        value = -cost[r_idx, c_idx].sum() + sum(prior[k, bins[k]] for k in range(S))
        if value > best:
            best, best_sets = value, sets
    if best_sets is None:  # fewer detections than Subjects: each detection joins its best Subject
        best_sets = [[] for _ in range(S)]
        for j in range(K):
            best_sets[int(w[:, j].argmax())].append(j)
    return [sorted(s) for s in best_sets]


def main():
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, sample_selection_texts, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.nn.encoders import encode_native_text

    from capture_train import annotated_membership

    cli = argparse.ArgumentParser()
    for name in ("run", "mine", "bank", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("variants", nargs="*", default=list(VARIANTS))
    args = cli.parse_args()
    device = torch.device("cpu")
    torch.set_num_threads(8)
    t0 = time.time()

    cfg = load_config("configs/proposed.yaml")
    cfg["split"] = "train"
    for key, value in (
        ("final_dir", args.run / "inputs/dataset/data/final"),
        ("detection_cache", args.run / "inputs/cache/detections"),
        ("crop_cache", args.mine / "crops-train-val"),
        ("scene_cache", args.run / "inputs/scene-rois"),
        ("native_text_cache", args.mine / "native-train"),
    ):
        cfg["data"][key] = str(value)
    cache_paths(cfg)
    data = load_rcr_data(cfg["data"]["final_dir"])
    public = {row["sample_id"]: row for split in ("train", "val") for row in split_inputs(data, split)}
    labels = {row["sample_id"]: row for row in split_samples(data, "train")}
    cache = GalleryCache(**gallery_cache_options(cfg))
    crop = torch.load(str(args.mine / "crops-train-val/index.pt"), map_location="cpu")
    common = torch.load(str(args.bank / "common.pt"), map_location="cpu", weights_only=False)
    if list(crop["image_ids"]) != list(common["image_ids"]):
        raise SystemExit("crop index and bank common.pt disagree on image order")
    valid = common["head_valid"].bool()
    body_all = F.normalize(crop["body"].float(), dim=-1)
    head_all = torch.where(valid[:, None], F.normalize(crop["head"].float(), dim=-1), body_all)
    offsets = common["offsets"].long()
    index_of = {name: k for k, name in enumerate(common["image_ids"])}

    bank = torch.load(str(args.bank / "bank-0.pt"), map_location="cpu", weights_only=False)
    train_ids, val_ids = list(bank["train"]["sample_ids"]), list(bank["val"]["sample_ids"])
    albums = np.array(bank["train"]["albums"])
    unique = sorted(set(albums.tolist()))
    fold = {sid: unique.index(a) % FOLDS for sid, a in zip(train_ids, albums)}  # e042_lab folds
    cases = dict(zip(train_ids, bank["train"]["cases"]))
    del bank

    items, texts, unsplit = {}, [], 0
    for sid in train_ids + val_ids:
        sample = public[sid]
        S = len(sample["subjects"])
        parts = sample_selection_texts(sample)
        if len(parts) != S:  # schema split unavailable: every Subject reads the whole sentence
            parts, unsplit = [sample["final_desc"]] * S, unsplit + 1
        image = index_of[sample["query_image_id"]]
        first, last = int(offsets[image]), int(offsets[image + 1])
        rows = torch.arange(first, last)
        item = {
            "text_rows": (len(texts), S),
            "body": body_all[rows],
            "head": head_all[rows],
            "geom": geometry_features(
                common["boxes"][rows], common["head_boxes"][rows], valid[rows], common["image_sizes"][image]
            )
            if last > first
            else torch.zeros(0, GEOMETRY),
        }
        texts.extend(parts)
        if sid in labels:
            gold = annotated_membership(labels[sid], cache, data).bool()
            if gold.shape[1] != last - first:
                raise SystemExit(f"{sid}: annotation has {gold.shape[1]} detections, bank {last - first}")
            item["gold_all"] = gold
        items[sid] = item
    print(f"{len(items)} queries, {len(texts)} Subject descriptions, {unsplit} without schema split "
          f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    cached = args.out / "descriptions.pt"
    if cached.exists() and torch.load(str(cached))["texts"] == texts:
        vectors = torch.load(str(cached))["vectors"]
    else:  # the frozen text tower on the GPU when one is visible (seconds instead of tens of minutes)
        where = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vectors = F.normalize(encode_native_text(texts, where).float().cpu(), dim=-1)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({"texts": texts, "vectors": vectors}, str(cached))
    for item in items.values():
        start, S = item.pop("text_rows")
        item["text"] = vectors[start : start + S]
    print(f"descriptions encoded ({time.time() - t0:.0f}s)", flush=True)

    def trainable(sids):  # every annotated identity matched to a detection
        out = []
        for sid in sids:
            it = items[sid]
            if "gold_all" in it and it["body"].shape[0] and bool(it["gold_all"].any(1).all()):
                out.append({**it, "gold": it["gold_all"]})
        return out

    for tag in args.variants:
        options = VARIANTS[tag]
        print(tag, options, flush=True)
        result = {}
        plan = [(k, [s for s in train_ids if fold[s] != k], [s for s in train_ids if fold[s] == k]) for k in range(FOLDS)]
        plan.append(("all", train_ids, val_ids))
        for k, fit_ids, pred_ids in plan:
            train_items = trainable(fit_ids)
            print(f"fold {k}: fit on {len(train_items)} queries, predict {len(pred_ids)}", flush=True)
            model = fit(train_items, device, options)
            print(f"  a {float(model.a):.2f} c {float(model.c):.2f} beta {float(model.beta):.2f}", flush=True)
            for sid, (w, prior, prob) in zip(pred_ids, scores(model, [items[s] for s in pred_ids], device)):
                sets = decode(w, prior)
                result[sid] = {
                    "members": sets,
                    "probability": [[float(prob[s, j]) for j in m] for s, m in enumerate(sets)],
                }
            print(f"  decoded ({time.time() - t0:.0f}s)", flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(result, str(args.out / f"{tag}.pt"))

        stats = defaultdict(list)
        for sid in train_ids:
            it = items[sid]
            if "gold_all" not in it or not it["body"].shape[0] or not bool(it["gold_all"].any(1).all()):
                continue  # the E046 query set
            gold = it["gold_all"]
            S = gold.shape[0]
            gold_sets = [set(torch.nonzero(gold[k]).flatten().tolist()) for k in range(S)]
            pred = [set(m) for m in result[sid]["members"]]
            for k in range(S):
                g, p = gold_sets[k], pred[k]
                other = set().union(*[gold_sets[j] for j in range(S) if j != k]) if S > 1 else set()
                row = (float(p == g), len(p & g) / len(p) if p else 0.0, len(p & g) / len(g),
                       float(len(p & other) > 0), float(len(p) == 0))  # fmt: skip
                stats[f"{cases[sid]} | size {size_bucket(len(g))}"].append(row)
                stats["ALL"].append(row)
        report = {
            "options": options,
            "tag": tag,
            "unsplit": unsplit,
            "membership": {
                key: dict(zip(("exact", "precision", "recall", "role_swap", "empty"),
                              [round(float(np.mean(v)), 4) for v in zip(*rows)]), n=len(rows))  # fmt: skip
                for key, rows in sorted(stats.items())
            },
        }
        (args.out / f"{tag}.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report["membership"]["ALL"]), flush=True)
        print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
