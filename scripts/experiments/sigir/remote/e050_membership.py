"""E050: membership conditioned on the text *and* the set of people of the reference image.

E047 (learned membership for every Subject) trails the v3 selector also on the albums the selector
never fit on (micro .798 against .838). The gap is measured (RESEARCH_LOG, E047 fairness check):
position language ("second from the left", IND -10.5), descriptions that mention another person
("holding a baby", DUAL+REL -10.4) and, in two-Subject queries, picking the wrong single person
(13.2% against 6.6%). All three are relations of person j to the other people of the image. E050
keeps E047's probabilistic frame (evidence s_kj, exact MAP decoding with exclusive sets and at least
one person per Subject; one formula for any number of Subjects or people; no regex) and adds:

  (c) within-set contrast: every member must beat every non-member,
        -(1/|M|) sum_{j in M} log[exp s_j / (exp s_j + sum_{j' not in M} exp s_j')]
      (the selector's softmax when |M| = 1, multi-positive contrast when |M| > 1)
  (a) token-level, set-relative position reading: two learned attention heads over the frozen
      SigLIP 2 text token states h_i of the description, alpha = softmax_i(V h_i), map the pooled
      token states to a geometry query that scores g_j (centre, size, left-right rank and ordinal
      within the image's people). Replaces E047's reading of geometry from the pooled sentence.
  (b) latent context person: s_ctx(k, j) = g * sigmoid(w . t_k) * log sum_{j' != j} pi(j' | j)
      exp c(t_k, j'), pi a learned kernel on the geometry of j' relative to j, c the description
      against j''s crops; g starts at 0, so the model starts at E047.
      Control `-shuf`: the context people are a random permutation of the image's people.
  (d) set-conditioned count: p(n | t_k, set) = softmax_n(C [t_k; 1] + Theta q_k), q_k the k-th
      Subject's sorted evidence relative to its best person (top 8) and log of the number of people.

Variants (pre-registered, cumulative): E050-c, E050-ca, E050-cab, E050 (+ count); control E050-cab-shuf.
Folds, decoding, outputs and the TRAIN report as E047, plus the report on the albums the v3
selector never fit on and the pre-registered decision (decision.json; CHOSEN when it passes).

Usage: python e050_membership.py <run> <mine> <bank_dir> <out_dir> [variant ...]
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
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from e047_membership import BINS, FOLDS, GEOMETRY, decode, geometry_features, size_bucket  # noqa: E402

EPOCHS, BATCH, LR = 15, 32, 1e-3
TOPQ = 8
TOKENS = 64
VARIANTS = {
    "E050-c": dict(contrast=True, token=False, context=False, setcount=False, shuffle=False),
    "E050-ca": dict(contrast=True, token=True, context=False, setcount=False, shuffle=False),
    "E050-cab": dict(contrast=True, token=True, context=True, setcount=False, shuffle=False),
    "E050": dict(contrast=True, token=True, context=True, setcount=True, shuffle=False),
    "E050-cab-shuf": dict(contrast=True, token=True, context=True, setcount=False, shuffle=True),
    # v2: token states scaled to unit length like the sentence vector (v1 read them raw, norm ~20,
    # an effective ~20x step for the token reader; RESEARCH_LOG E050 v1 result)
    "E050v2-ca": dict(contrast=True, token=True, context=False, setcount=False, shuffle=False, unit_tokens=True),
    "E050v2-cab": dict(contrast=True, token=True, context=True, setcount=False, shuffle=False, unit_tokens=True),
    "E050v2": dict(contrast=True, token=True, context=True, setcount=True, shuffle=False, unit_tokens=True),
    "E050v2-cab-shuf": dict(contrast=True, token=True, context=True, setcount=False, shuffle=True, unit_tokens=True),
    # E051: the matching term of the v3 selector that its ablation found decisive (-7.1 DUAL+REL
    # without it, on the albums it never fit on): 4 cos(L t, V [body; head]), rank 48, normalized,
    # dropout 0.15, weight decay 0.025, in place of E050's unnormalized (A t).(B v)
    "E051-c": dict(contrast=True, token=False, context=False, setcount=False, shuffle=False, cosine_match=True),
    "E051-cab": dict(contrast=True, token=True, context=True, setcount=False, shuffle=False, unit_tokens=True, cosine_match=True),
    "E051-cab-shuf": dict(contrast=True, token=True, context=True, setcount=False, shuffle=True, unit_tokens=True, cosine_match=True),
    # E055: the final grounding without the token-level position reader (no demonstrated value, E050 v2)
    "E051-cb": dict(contrast=True, token=False, context=True, setcount=False, shuffle=False, cosine_match=True),
    # E052: (k) the matching temperature learned (starts at 4) instead of fixed; (m) a learned
    # calibration of each person's frozen cosines and absolute box geometry (the selector's MLP
    # without its regex cue features), last layer zero-initialized so the model starts at E051
    "E052-k": dict(contrast=True, token=True, context=True, setcount=False, shuffle=False, unit_tokens=True, cosine_match=True, learn_kappa=True),
    "E052-km": dict(contrast=True, token=True, context=True, setcount=False, shuffle=False, unit_tokens=True, cosine_match=True, learn_kappa=True, calibrate=True),
}
SETS = {"v1": ("E050-c", "E050-ca", "E050-cab", "E050"), "v2": ("E050-c", "E050v2-ca", "E050v2-cab", "E050v2"),
        "v3": ("E051-c", "E051-cab"), "v4": ("E051-cab", "E052-k", "E052-km"), "v5": ("E051-cb", "E051-cab")}


class SetMembership(nn.Module):
    def __init__(self, contrast, token, context, setcount, shuffle, unit_tokens=False, cosine_match=False,
                 learn_kappa=False, calibrate=False):
        super().__init__()
        self.kappa = nn.Parameter(torch.tensor(4.0), requires_grad=learn_kappa)
        self.calibrate = calibrate
        if calibrate:
            self.calibration = nn.Sequential(nn.Linear(2 + 9, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1))
            nn.init.zeros_(self.calibration[-1].weight)
            nn.init.zeros_(self.calibration[-1].bias)
        self.unit_tokens = unit_tokens
        self.cosine_match = cosine_match
        self.a = nn.Parameter(torch.tensor(14.4))
        self.c = nn.Parameter(torch.tensor(3.6))
        self.beta = nn.Parameter(torch.tensor(1.8))
        self.drop = nn.Dropout(0.1)
        self.A = nn.Linear(768, 48, bias=False)
        self.B = nn.Linear(1536, 48, bias=False)
        if cosine_match:
            self.match_drop = nn.Dropout(0.15)
        else:
            nn.init.zeros_(self.B.weight)
        self.C = nn.Linear(769, BINS)
        self.contrast, self.token, self.context, self.setcount, self.shuffle = contrast, token, context, setcount, shuffle
        if token:
            self.V = nn.Linear(768, 2)
            self.G = nn.Linear(2 * 768, GEOMETRY, bias=False)
            nn.init.zeros_(self.G.weight)
        if context:
            self.ctx_scale = nn.Parameter(torch.tensor(18.0))
            self.kernel = nn.Linear(5, 1)
            nn.init.zeros_(self.kernel.weight)
            nn.init.zeros_(self.kernel.bias)
            self.gate = nn.Linear(769, 1)
            self.gain = nn.Parameter(torch.tensor(0.0))
        if setcount:
            self.theta = nn.Linear(TOPQ + 1, BINS, bias=False)
            nn.init.zeros_(self.theta.weight)

    def forward(self, text, tokens, tmask, body, head, geom, det):
        """text [B,S,768]; tokens [B,S,T,768], tmask [B,S,T]; body/head [B,K,768]; geom [B,K,G]; det [B,K]."""
        cos = 0.8 * text @ body.transpose(1, 2) + 0.2 * text @ head.transpose(1, 2)  # [B,S,K]
        s = self.a * text @ body.transpose(1, 2) + self.c * text @ head.transpose(1, 2)
        lifted = torch.cat((text, torch.ones_like(text[..., :1])), -1)
        visual = torch.cat((body, head), -1)
        if self.cosine_match:
            language = F.normalize(self.A(self.match_drop(text)), dim=-1)
            vision = F.normalize(self.B(self.match_drop(visual)), dim=-1)
            s = s + self.kappa * language @ vision.transpose(1, 2)
        else:
            s = s + self.A(self.drop(text)) @ self.B(self.drop(visual)).transpose(1, 2)
        if self.calibrate:  # per person: frozen cosines (x10) and absolute geometry, no cue features
            cb, ch = text @ body.transpose(1, 2), text @ head.transpose(1, 2)  # [B,S,K]
            absolute = geom[..., :9][:, None].expand(-1, text.shape[1], -1, -1)
            s = s + self.calibration(torch.cat((10 * cb[..., None], 10 * ch[..., None], absolute), -1)).squeeze(-1)
        if self.token:
            if self.unit_tokens:
                tokens = F.normalize(tokens, dim=-1)
            weight = self.V(tokens).masked_fill(~tmask[..., None], -1e4).softmax(2)  # [B,S,T,2]
            pooled = torch.einsum("bsth,bstd->bshd", weight, tokens).flatten(2)  # [B,S,1536]
            s = s + self.G(self.drop(pooled)) @ geom.transpose(1, 2)
        if self.context:
            centre, size = geom[..., 0:2], geom[..., 2:4].clamp_min(1e-3)
            delta = (centre[:, None, :, :] - centre[:, :, None, :]) / size[:, :, None, :]  # [B,K(j),K(j'),2]
            delta = delta.clamp(-5, 5)
            ratio = (size[:, None, :, :].prod(-1) / size[:, :, None, :].prod(-1)).log().clamp(-4, 4)
            feats = torch.cat((delta, delta.abs(), ratio[..., None]), -1)
            K = geom.shape[1]
            allowed = det[:, None, :] & det[:, :, None] & ~torch.eye(K, dtype=torch.bool, device=geom.device)[None]
            log_pi = self.kernel(feats).squeeze(-1).masked_fill(~allowed, -1e4).log_softmax(-1)  # [B,K,K]
            other = self.ctx_scale * cos  # [B,S,K'] description against each context person
            if self.shuffle:
                perm = torch.stack([torch.randperm(K, device=geom.device) for _ in range(geom.shape[0])])
                other = torch.gather(other, 2, perm[:, None, :].expand_as(other))
            ctx = torch.logsumexp(log_pi[:, None] + other[:, :, None, :], -1)  # [B,S,K]
            has = allowed.any(-1)[:, None, :]
            ctx = torch.where(has, ctx - ctx.detach().masked_fill(~has, 0).amax(-1, keepdim=True), torch.zeros_like(ctx))
            s = s + self.gain * torch.sigmoid(self.gate(lifted)) * ctx
        logits = self.C(lifted)
        if self.setcount:
            ranked = s.detach().masked_fill(~det[:, None, :], -1e4).sort(-1, descending=True).values
            width = min(TOPQ, ranked.shape[-1])
            q = torch.full((*s.shape[:2], TOPQ), -10.0, device=s.device)
            q[..., :width] = (ranked[..., :width] - ranked[..., :1]).clamp_min(-10)
            people = det.sum(-1).clamp_min(1).float().log()[:, None, None].expand(*s.shape[:2], 1)
            logits = logits + self.theta(torch.cat((q, people), -1))
        return s, F.log_softmax(logits, -1)


def collate(items, device, token_bank):
    S = max(it["text"].shape[0] for it in items)
    K = max(it["body"].shape[0] for it in items)
    B = len(items)
    text = torch.zeros(B, S, 768)
    tokens = torch.zeros(B, S, TOKENS, 768)
    tmask = torch.zeros(B, S, TOKENS, dtype=torch.bool)
    body, head = torch.zeros(B, K, 768), torch.zeros(B, K, 768)
    geom = torch.zeros(B, K, GEOMETRY)
    subj = torch.zeros(B, S, dtype=torch.bool)
    det = torch.zeros(B, K, dtype=torch.bool)
    target = torch.zeros(B, K, dtype=torch.long)
    count = torch.zeros(B, S, dtype=torch.long)
    goldm = torch.zeros(B, S, K, dtype=torch.bool)
    for b, it in enumerate(items):
        s, k = it["text"].shape[0], it["body"].shape[0]
        text[b, :s], body[b, :k], head[b, :k], geom[b, :k] = it["text"], it["body"], it["head"], it["geom"]
        rows = slice(it["text_start"], it["text_start"] + s)
        tokens[b, :s] = token_bank["states"][rows].float()
        tmask[b, :s] = torch.arange(TOKENS)[None] < token_bank["length"][rows][:, None]
        subj[b, :s], det[b, :k] = True, True
        if "gold" in it:
            gold = it["gold"]
            for kk in range(s - 1, -1, -1):
                target[b, :k][gold[kk]] = 1 + kk
            count[b, :s] = (gold.sum(1) - 1).clamp(0, BINS - 1)
            goldm[b, :s, :k] = gold
    return [t.to(device) for t in (text, tokens, tmask, body, head, geom, subj, det, target, count, goldm)]


def loss_of(model, batch):
    text, tokens, tmask, body, head, geom, subj, det, target, count, goldm = batch
    s, prior = model(text, tokens, tmask, body, head, geom, det)
    logits = torch.cat((model.beta.expand(s.shape[0], 1, s.shape[2]), s), 1)
    logits = logits.masked_fill(~torch.cat((torch.ones_like(subj[:, :1]), subj), 1)[..., None], -1e4)
    ce = F.cross_entropy(logits, target, reduction="none")
    member = ((ce * det).sum(1) / det.sum(1).clamp_min(1)).mean()
    loss = member + F.nll_loss(prior[subj], count[subj])
    if model.contrast:
        negative = s.masked_fill(goldm | ~det[:, None, :], -1e4).logsumexp(-1, keepdim=True)  # [B,S,1]
        has_negative = (~goldm & det[:, None, :]).any(-1, keepdim=True)
        term = -(s - torch.logaddexp(s, negative))  # [B,S,K]
        term = torch.where(goldm & has_negative, term, torch.zeros_like(term))
        per_subject = term.sum(-1) / goldm.sum(-1).clamp_min(1)
        valid = subj & goldm.any(-1)
        loss = loss + (per_subject * valid).sum() / valid.sum().clamp_min(1)
    return loss, member


def fit(items, device, options, token_bank, seed=0):
    torch.manual_seed(seed)
    model = SetMembership(**options).to(device)
    match = [p for n, p in model.named_parameters() if options.get("cosine_match") and n in ("A.weight", "B.weight")]
    rest = [p for n, p in model.named_parameters() if not (options.get("cosine_match") and n in ("A.weight", "B.weight"))]
    groups = [{"params": rest}] + ([{"params": match, "weight_decay": 0.025}] if match else [])
    opt = torch.optim.AdamW(groups, lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(items))
        total, n = 0.0, 0
        for start in range(0, len(order), BATCH):
            batch = collate([items[i] for i in order[start : start + BATCH]], device, token_bank)
            loss, member = loss_of(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + float(member), n + 1
        if epoch in (0, EPOCHS - 1):
            print(f"  epoch {epoch} membership loss {total / n:.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def scores(model, items, device, token_bank):
    out = []
    for start in range(0, len(items), 32):
        chunk = items[start : start + 32]
        text, tokens, tmask, body, head, geom, subj, det, _, _, _ = collate(chunk, device, token_bank)
        s, prior = model(text, tokens, tmask, body, head, geom, det)
        logits = torch.cat((model.beta.expand(s.shape[0], 1, s.shape[2]), s), 1)
        logits = logits.masked_fill(~torch.cat((torch.ones_like(subj[:, :1]), subj), 1)[..., None], -1e4)
        prob = logits.softmax(1)[:, 1:]
        for b, it in enumerate(chunk):
            S, K = it["text"].shape[0], it["body"].shape[0]
            w = (s[b, :S, :K] - model.beta).cpu().double().numpy()
            out.append((w, prior[b, :S].cpu().double().numpy(), prob[b, :S, :K].cpu().numpy()))
    return out


def token_states(texts, path):
    """Frozen SigLIP 2 text token states (first 63 tokens + EOS) of every description, cached."""
    if path.exists():
        cached = torch.load(str(path))
        if cached["texts"] == texts:
            return cached
    from rcr.proposed.nn.encoders import SIGLIP_EOS_ID, _native_tokenizer_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = _native_tokenizer_model(device)
    ids = tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    rows, length = [], []
    for line in ids:
        content = line[: TOKENS - 1]
        rows.append(content + [SIGLIP_EOS_ID] + [0] * (TOKENS - 1 - len(content)))
        length.append(len(content) + 1)
    states = []
    with torch.inference_mode():
        for batch in torch.tensor(rows).split(64):
            states.append(model(input_ids=batch.to(device)).last_hidden_state.half().cpu())
    bank = {"texts": texts, "states": torch.cat(states), "length": torch.tensor(length)}
    torch.save(bank, str(path))
    del model
    return bank


def main():
    from rcr.common.config import load_config
    from rcr.common.data import load_rcr_data, sample_selection_texts, split_inputs, split_samples
    from rcr.proposed.cache.build import cache_paths
    from rcr.proposed.cache.store import GalleryCache, gallery_cache_options
    from rcr.proposed.calibration import album, album_bucket

    from capture_train import annotated_membership

    cli = argparse.ArgumentParser()
    for name in ("run", "mine", "bank", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("variants", nargs="*", default=list(VARIANTS))
    cli.add_argument("--no-decision", action="store_true")  # variants split across machines
    cli.add_argument("--decide-only", action="store_true")  # decision from the saved reports
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--set", default="v1", choices=list(SETS))
    args = cli.parse_args()
    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    if args.decide_only:
        decide(args.mine, args.out, {}, args.set)
        return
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
    fold = {sid: unique.index(a) % FOLDS for sid, a in zip(train_ids, albums)}
    cases = dict(zip(train_ids, bank["train"]["cases"]))
    del bank

    items, texts = {}, []
    for sid in train_ids + val_ids:
        sample = public[sid]
        S = len(sample["subjects"])
        parts = sample_selection_texts(sample)
        if len(parts) != S:
            parts = [sample["final_desc"]] * S
        image = index_of[sample["query_image_id"]]
        first, last = int(offsets[image]), int(offsets[image + 1])
        rows = torch.arange(first, last)
        item = {
            "text_start": len(texts),
            "body": body_all[rows],
            "head": head_all[rows],
            "geom": geometry_features(common["boxes"][rows], common["head_boxes"][rows], valid[rows], common["image_sizes"][image])
            if last > first
            else torch.zeros(0, GEOMETRY),
        }  # fmt: skip
        texts.extend(parts)
        if sid in labels:
            gold = annotated_membership(labels[sid], cache, data).bool()
            if gold.shape[1] != last - first:
                raise SystemExit(f"{sid}: annotation has {gold.shape[1]} detections, bank {last - first}")
            item["gold_all"] = gold
        items[sid] = item
    described = torch.load(str(args.mine / "e047/descriptions.pt"))
    if described["texts"] != texts:
        raise SystemExit("description order differs from E047")
    vectors = described["vectors"]
    for sid, item in items.items():
        S = len(public[sid]["subjects"])
        item["text"] = vectors[item["text_start"] : item["text_start"] + S]
    token_bank = token_states(texts, Path("/dev/shm/e050_tokens.pt"))
    print(f"{len(items)} queries, {len(texts)} descriptions, token states {tuple(token_bank['states'].shape)} "
          f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip

    def usable(it):
        return "gold_all" in it and it["body"].shape[0] and bool(it["gold_all"].any(1).all())

    reports = {}
    for tag in args.variants:
        options = VARIANTS[tag]
        print(tag, options, flush=True)
        result = {}
        plan = [(k, [s for s in train_ids if fold[s] != k], [s for s in train_ids if fold[s] == k]) for k in range(FOLDS)]
        plan.append(("all", train_ids, val_ids))
        for k, fit_ids, pred_ids in plan:
            train_items = [{**items[s], "gold": items[s]["gold_all"]} for s in fit_ids if usable(items[s])]
            print(f"fold {k}: fit on {len(train_items)} queries, predict {len(pred_ids)}", flush=True)
            model = fit(train_items, device, options, token_bank)
            extra = f" gain {float(model.gain):.3f}" if options["context"] else ""
            print(f"  a {float(model.a):.2f} c {float(model.c):.2f} beta {float(model.beta):.2f}{extra}", flush=True)
            for sid, (w, prior, prob) in zip(pred_ids, scores(model, [items[s] for s in pred_ids], device, token_bank)):
                sets = decode(w, prior)
                result[sid] = {"members": sets, "probability": [[float(prob[s, j]) for j in m] for s, m in enumerate(sets)]}
            print(f"  decoded ({time.time() - t0:.0f}s)", flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(result, str(args.out / f"{tag}.pt"))
        stats = defaultdict(list)
        for sid in train_ids:
            it = items[sid]
            if not usable(it):
                continue
            gold = it["gold_all"]
            S = gold.shape[0]
            gold_sets = [set(torch.nonzero(gold[k]).flatten().tolist()) for k in range(S)]
            pred = [set(m) for m in result[sid]["members"]]
            bucket = "held-out albums" if album_bucket(album(public[sid]["query_image_id"]), 5) else "fit albums"
            for k in range(S):
                g, p = gold_sets[k], pred[k]
                other = set().union(*[gold_sets[j] for j in range(S) if j != k]) if S > 1 else set()
                row = (float(p == g), len(p & g) / len(p) if p else 0.0, len(p & g) / len(g), float(len(p & other) > 0), float(len(p) == 0))
                for key in (f"{cases[sid]} | size {size_bucket(len(g))}", "ALL", f"{bucket} | ALL",
                            f"{bucket} | {cases[sid]}·{size_bucket(len(g))}"):  # fmt: skip
                    stats[key].append(row)
        report = {
            "options": options,
            "membership": {
                key: dict(zip(("exact", "precision", "recall", "role_swap", "empty"), [round(float(np.mean(v)), 4) for v in zip(*rows)]), n=len(rows))
                for key, rows in sorted(stats.items())
            },
        }  # fmt: skip
        reports[tag] = report
        (args.out / f"{tag}.json").write_text(json.dumps(report, indent=1))
        m = report["membership"]
        print(tag, "ALL", json.dumps(m["ALL"]), "| held-out", json.dumps(m.get("held-out albums | ALL")), flush=True)
        print(f"{tag} done ({time.time() - t0:.0f}s)", flush=True)

    if not args.no_decision:
        decide(args.mine, args.out, reports, args.set)


def decide(mine, out, reports, which="v1"):
    """Pre-registered decision (RESEARCH_LOG E050) over every main variant's report."""
    v3 = json.loads((mine / "e047/fair.json").read_text())["v3"]
    e040 = json.loads((mine / "e017x/e046_grounding.json").read_text())["membership"]["e040"]
    simplicity = SETS[which]
    for tag in simplicity:
        if tag not in reports and (out / f"{tag}.json").exists():
            reports[tag] = json.loads((out / f"{tag}.json").read_text())
    missing = [t for t in simplicity if t not in reports]
    if missing:
        raise SystemExit(f"decision needs every main variant; missing {missing}")
    main_tags = list(simplicity)
    best = max(reports[t]["membership"]["ALL"]["exact"] for t in main_tags)
    chosen = next(t for t in main_tags if reports[t]["membership"]["ALL"]["exact"] >= best - 0.01)
    m = reports[chosen]["membership"]

    def held(key):
        return m.get(f"held-out albums | {key}", {}).get("exact", float("nan"))

    guards = {
        "micro_heldout >= v3-0.01": (held("ALL"), v3["held-out albums | ALL"][0] - 0.01),
        "DUAL1_heldout >= v3-0.03": (held("DUAL·1"), v3["held-out albums | DUAL·1"][0] - 0.03),
        "REL1_heldout >= v3-0.03": (held("RELATIONAL·1"), v3["held-out albums | RELATIONAL·1"][0] - 0.03),
        "IND1_heldout >= v3-0.02": (held("INDIVIDUAL·1"), v3["held-out albums | INDIVIDUAL·1"][0] - 0.02),
        "GROUP2-3 >= E040": (m["GROUP | size 2-3"]["exact"], e040["GROUP | size 2-3"]["exact"]),
        "GROUP4+ >= E040": (m["GROUP | size 4+"]["exact"], e040["GROUP | size 4+"]["exact"]),
    }
    passed = {k: bool(a >= b) for k, (a, b) in guards.items()}
    decision = {"chosen": chosen, "best_micro": best, "guards": {k: [round(a, 4), round(b, 4), passed[k]] for k, (a, b) in guards.items()},
                "pass": all(passed.values())}  # fmt: skip
    suffix = "" if which == "v1" else f"-{which}"
    (out / f"decision{suffix}.json").write_text(json.dumps(decision, indent=1))
    print("DECISION", which, json.dumps(decision), flush=True)
    if decision["pass"]:
        (out / f"CHOSEN{suffix}").write_text(chosen)


if __name__ == "__main__":
    main()
