"""E017 lab: referential set scorers fitted from the evidence bank (GPU, minutes per arm).

    S = S_D + rho( pool_refs pool_people phi(pair evidence), image scores )

The bank (e017_bank.py) holds indices, so the pair evidence is built here from
the frozen crop vectors and Subject views. An arm is a dict of options:

    columns   pair inputs out of id, body, head, flag            (default id, body, head)
    centre    "query" (E010) or "ref": median of the condition cosines taken per
              query or per reference person
    low       also pool the weakest reference person (mean and min)
    high      also pool the best reference person (mean and max)
    rank      r > 0 adds a zero-initialized low-rank bilinear term to the frozen
              cosine between the Subject view and a person crop:
                  c(v, b) = v.b + (A^T v).(B^T b),  B = 0 at the start
    image_extra  image-level inputs out of gs, gr (see EXTRA); "grank" r > 0 adds the
              same zero-initialized bilinear term to the sentence-image cosine
    geo       r > 0 adds the channel "geo": the Subject view read against the
              person's box in the image, (A^T v).g(box), g a small MLP
              ("geo_inputs" picks the box numbers, default cx, cy, w, h)
    people    False drops the person branch (image scores only)
    views     "singular": person evidence of single-Subject queries always reads the
              singular sentence (default: plural when the grounding selects several people)
    ref_pool  "weight": mean over reference people weighted by membership probability
    loss      "pair" (default) or "list"
    pool      "set" (default, E010: mean and max of phi over image people) or "bind": each
              reference person attends to image people by identity alone,
              a_r(j) = softmax_j(beta_u * sim(r, j)), and phi is read on that binding,
              sum_j a_r(j) phi(e_rj): condition evidence of another person cannot stand in
    relation  r > 0 adds the pairwise relation factor of two-Subject queries (E024):
                  E_rel = sum_{j1 != j2} a_1(j1) a_2(j2) (U^T s) . h(g(j1, j2))
              a_k = softmax_j(beta * mean identity similarity of Subject k's reference
              people to image person j), s the sentence vector, g the geometry of the
              ordered pair of image people, h a small MLP (zero-initialized output).
              E_rel enters rho as one input. Controls: rel_bind "uniform" (no identity
              binding), rel_text False (no sentence), rel_swap_eval True (Subjects
              exchanged when the held-out queries are scored, fit unchanged).
    balance   True draws the fitting queries so that the four cases are equally frequent
    steps, seed

Selection is the album cross-fit on TRAIN-pg3 (Top-500 AP against S_D and against
a named reference arm, paired album bootstrap). Canonical VAL is read only with
--val for arms listed under "locked".

Usage: python e017_lab.py <spec.json> <out.json> [--val]
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from fusion_fit2 import load as load_packs  # noqa: E402
from fusion_fit2 import paired_ci, seed_mean, summarize  # noqa: E402

DEV = "cuda"
FOLDS = 5
SEEDS = tuple(int(s) for s in os.environ.get("E017_SEEDS", "0,21").split(","))
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")
MINE = Path("/workspace/runs/rcr-sigir-20261208")
BANK = Path(os.environ.get("E017_BANK", "/dev/shm/rcr-sigir-e017"))
CHECKPOINTS = Path("/workspace/runs/rcr-context-reasoner-20261206/checkpoints")
SCENES = Path("/workspace/runs/rcr-acrr-20261207/inputs/scene-rois/index.pt")
# Image-level evidence beyond the five frozen scores: "gs" full sentence against
# the global image vector (centred per query like the person cosines), "gr"
# global vector of the reference image against the candidate image.
EXTRA = ("gs", "gr")
# Pair channels: fused identity similarity of D; its two parts (body and head view,
# with a flag for "both heads visible"); Subject view against body and head crop;
# the assignment flag of the frozen matcher.
# "nb", "nh": cosine of the reference person and the image person in the native
# SigLIP 2 space (body crop, head crop) - appearance of the moment, not identity.
# "q1".."q4": frozen identity similarity of the image person to the people matched
# to the same reference person in the four best other candidates of the first stage
# (person-level query expansion); "c1".."c4": how well those people matched.
CHANNELS = (
    "id", "idb", "idh", "hv", "body", "head", "flag", "geo", "nb", "nh",
    "q1", "q2", "q3", "q4", "c1", "c2", "c3", "c4", "mw", "rv", "as", "ad",
)  # fmt: skip
# "as": probability that image person j is the reference person r under a soft one-to-one
# assignment between ALL people of the reference image and the image people, with a
# "missing" slot on both sides (log-domain Sinkhorn on identity similarity, E028);
# "ad": the missing mass of r (no image person is r)
# "rv": frozen identity similarity of the image person to the most similar *other*
# person of the reference image (an image person is at most one reference person)
# "mw": predicted membership probability of the reference person (bank version 2)
LARGE = ("sim", "cos", "cos_sg", "cos_rs", "idparts", "both", "native", "qe", "qconf", "rival", "allsim", "cos_cf", "cos_sent")
OTHERS = 16  # people of the reference image read as rivals
EXPAND = 4
TOP_BIND = 3  # image people per Subject in the relation factor
PAIR_GEO = 7  # dx, dy (in mean person size), log height and width ratio, IoU, cx of both
LEARNED = ("geo", "as", "ad")  # channels produced by a learned readout: not standardized
READOUTS = ("text", "crop", "g_text", "g_image", "geo_text", "rel_text")


class Bank:
    """Frozen vectors and the per-seed index tensors.

    Small tensors stay on the GPU; the large pair tensors (LARGE and the centred
    cosines) live on the CPU and ``use`` moves those an arm needs to the GPU.
    """

    def use(self, keys, only=None):
        """Large tensors ``keys`` on the GPU for the runs ``only`` (default all); the
        other runs keep theirs on the CPU, so TRAIN and VAL need not fit at once."""
        for runs in self.runs.values():
            for run in runs:
                wanted = keys if only is None or any(run is o for o in only) else set()
                for key in [k for k in run if (k in LARGE or isinstance(k, tuple)) and k not in wanted]:
                    del run[key]
                if not wanted:
                    continue
                for key in keys:
                    if key in run:
                        continue
                    if isinstance(key, tuple) and key not in run["store"]:
                        run["store"][key] = self.centre(run, key[1], key[2])
                    run[key] = run["store"][key].to(DEV)
        torch.cuda.empty_cache()

    @staticmethod
    @torch.no_grad()
    def centre(run, mode, source):
        """Frozen condition cosines centred once per run (half precision, as E010)."""
        out = []
        for start in range(0, len(run["base"]), 256):
            s = slice(start, start + 256)
            mask = run["good"][s][:, :, None, :] & run["reference"][s][:, None, :, None]
            cos = run["store"][source][:, s].to(DEV)
            out.append(torch.stack([centred(c, mask, mode) for c in cos]).half().cpu())
        return torch.cat(out, 1)

    def __init__(self, splits=("train",)):
        crop = torch.load(str(MINE / "crops-train-val/index.pt"), map_location="cpu")
        common = torch.load(str(BANK / "common.pt"), map_location="cpu")
        valid = common["head_valid"].bool()
        body = F.normalize(crop["body"].float(), dim=-1)
        head = torch.where(valid[:, None], F.normalize(crop["head"].float(), dim=-1), body)
        self.body, self.head = body.half().to(DEV), head.half().to(DEV)
        self.raw_head = F.normalize(crop["head"].float(), dim=-1).half().to(DEV)
        # Box of every detection in its image: centre, size (fractions of the image),
        # position in the left-to-right order of the image people, log people count.
        offsets = common["offsets"].long()
        count = offsets.diff()
        image = torch.repeat_interleave(torch.arange(len(count)), count)
        size = common["image_sizes"].float()[image]
        box = common["boxes"].float()
        cx, cy = (box[:, 0] + box[:, 2]) / 2 / size[:, 0], (box[:, 1] + box[:, 3]) / 2 / size[:, 1]
        w, h = (box[:, 2] - box[:, 0]) / size[:, 0], (box[:, 3] - box[:, 1]) / size[:, 1]
        order = torch.argsort(image.double() * 4 + cx.double().clamp(0, 1), stable=True)
        place = torch.empty_like(order)
        place[order] = torch.arange(len(order))
        among = count[image].float()
        left = (place - offsets[image]).float() / (among - 1).clamp_min(1)
        self.geometry = torch.stack((cx, cy, w, h, left, among.log()), -1).to(DEV)
        self.head_valid = valid.to(DEV)
        self.offsets = offsets.to(DEV)
        scene = torch.load(str(SCENES), map_location="cpu", weights_only=False)
        self.globe = F.normalize(scene["global_features"].float(), dim=-1).half().to(DEV)
        del crop, body, head, scene
        views = torch.load(str(MINE / "plan/views.pt"), map_location="cpu")["vectors"]
        self.views = F.normalize(views.float(), dim=-1).to(DEV)
        # E041: unified SGTS views (one operator for every Subject), indexed by sample id.
        self.text_map = None
        unified = os.environ.get("E017_VIEWS")
        if unified:
            views = torch.load(str(Path(unified) / "views.pt"), map_location="cpu")["vectors"]
            self.views = F.normalize(views.float(), dim=-1).to(DEV)
            self.text_map = json.loads((Path(unified) / "index_unified.json").read_text())
            print("views: unified SGTS from", unified, flush=True)
        # Text counterfactuals of the user's context pairs (TRAIN and VAL only): the
        # condition clause with the Subjects' roles exchanged, as planned texts (E036).
        self.cf_index, self.cf_views = {}, None
        cf_dir = MINE / "cf"
        if (cf_dir / "views_cf.pt").exists():
            self.cf_index = json.loads((cf_dir / "cf_index.json").read_text())
            cf = torch.load(str(cf_dir / "views_cf.pt"), map_location="cpu")["vectors"]
            self.cf_views = F.normalize(cf.float(), dim=-1).to(DEV)
        image_ids = list(common["image_ids"])
        self.image_row = {name: k for k, name in enumerate(image_ids)}
        # Annotated identity per detection row, TRAIN images only (-1 elsewhere): used
        # only to supervise the assignment of BAE while fitting on TRAIN (E037).
        self.det_label = None
        if (cf_dir / "det_labels_train.pt").exists():
            self.det_label = torch.load(str(cf_dir / "det_labels_train.pt"))["label"].to(DEV)
        self.runs = {s: [] for s in splits}
        for seed in SEEDS:
            stored = torch.load(str(BANK / f"bank-{seed}.pt"), map_location="cpu")
            weights = torch.load(
                str(CHECKPOINTS / f"seed-{seed}/best.pt"), map_location="cpu", weights_only=False
            )["identity"]
            identity = [
                F.normalize(F.linear(v.float(), weights[k].float().to(DEV)), dim=-1)
                for k, v in (("body", self.body), ("head", self.raw_head))
            ]
            for split in splits:
                self.runs[split].append(self.prepare(stored[split], identity))
            del stored, identity
        del self.raw_head

    @torch.no_grad()
    def prepare(self, raw, identity):
        run = {k: raw[k].to(DEV) for k in ("base", "refs", "count")}
        run["cand"] = raw["cand"].long().to(DEV)
        if "good" in raw:
            run.update({k: raw[k].to(DEV) for k in ("picked", "good", "linked")})
        else:  # compact bank: slot of each image person; valid people come first
            slot = raw["picked"].long().to(DEV)
            people = run["count"].long().clamp_max(slot.shape[-1])[..., None]
            run["good"] = torch.arange(slot.shape[-1], device=DEV)[None, None] < people
            run["picked"] = (self.offsets[run["cand"]][..., None] + slot).masked_fill(
                ~run["good"], 0
            ).int()
            run["linked"] = torch.full(
                (*slot.shape[:2], run["refs"].shape[1]), -1, dtype=torch.int32, device=DEV
            )
        run["store"] = {}
        for key in ("same", "tail_full", "tail_same", "cases", "albums"):
            if key in raw:  # evaluator labels carried by the bank (version 3)
                run[key] = raw[key].to(DEV) if key == "same" else raw[key]
        for key in ("full", "total"):
            if key in raw:
                run[key] = raw[key].to(DEV)
        run["reference"] = run["refs"] >= 0
        run["image"] = torch.cat(
            (raw["components"].float(), raw["count"].float().log1p()[..., None]), -1
        ).to(DEV)
        text = raw["text"].long().clamp_min(0).to(DEV)
        if self.text_map is not None:
            text = torch.tensor([self.text_map[sid] for sid in raw["sample_ids"]], device=DEV)
        subject = raw["ref_subject"].long().clamp_min(0).to(DEV)
        run["subject"] = raw["ref_subject"].long().to(DEV).masked_fill(~run["reference"], -1)
        run["view"] = self.views[text[:, None], subject]  # (Q, R, 768)
        queries, m = run["base"].shape
        run["sentence"] = self.views[text, 2]
        first = run["refs"][:, 0].long()
        origin = torch.searchsorted(self.offsets, first.clamp_min(0), right=True) - 1
        scene = torch.zeros(2, queries, m, device=DEV)
        for start in range(0, queries, 64):
            s = slice(start, start + 64)
            there = self.globe[run["cand"][s]].float()
            scene[0, s] = torch.einsum("qd,qmd->qm", run["sentence"][s], there)
            scene[1, s] = torch.einsum("qd,qmd->qm", self.globe[origin[s]].float(), there)
        scene[1] *= (first >= 0)[:, None]
        run["scene"] = scene
        sources = {"cos": run["view"]}
        # Role swap probe (E034): with two Subjects, each reference person reads the
        # *other* Subject's view, i.e. the conditions are bound to the wrong Subject.
        two = (run["subject"] == 0).any(1) & (run["subject"] == 1).any(1)
        other_subject = torch.where(two[:, None] & (subject <= 1), 1 - subject, subject)
        run["view_rs"] = self.views[text[:, None], other_subject]
        run["two"] = two
        sources["cos_rs"] = run["view_rs"]
        # Simplification control (E038): every reference person reads the whole sentence
        # vector instead of its Subject's SGTS view.
        run["view_sent"] = run["sentence"][:, None, :].expand_as(run["view"]).contiguous()
        sources["cos_sent"] = run["view_sent"]
        # Text counterfactual (E036): Subject views of the role-exchanged clause where the
        # query has a verified context pair; the original views elsewhere.
        cf = torch.full((queries,), -1, dtype=torch.long)
        target = torch.full((queries,), -1, dtype=torch.long)
        cand = run["cand"].cpu()
        for q, sid in enumerate(raw["sample_ids"]):
            entry = self.cf_index.get(sid)
            if entry is None or self.cf_views is None:
                continue
            cf[q] = entry["cf"]
            where = torch.nonzero(cand[q] == self.image_row.get(entry["target"], -7)).flatten()
            target[q] = int(where[0]) if len(where) else -1
        run["cf"], run["cf_target"] = cf.to(DEV), target.to(DEV)
        if self.cf_views is not None:
            has = (run["cf"] >= 0)[:, None, None]
            run["view_cf"] = torch.where(has, self.cf_views[run["cf"].clamp_min(0)[:, None], subject], run["view"])
            sources["cos_cf"] = run["view_cf"]
        if "ref_weight" in raw:  # bank version 2
            run["ref_weight"] = raw["ref_weight"].float().to(DEV)
            run["members"] = raw["members"].to(DEV)
            # A person crop shows one person: the singular sentence of a
            # single-Subject query, whatever number of people the grounding selected.
            other = raw["text_alt"][:, 0].long().to(DEV)
            if self.text_map is not None:  # one text per query: no singular variant
                other = torch.full_like(other, -1)
            singular = self.views[other.clamp_min(0), 0][:, None].expand_as(run["view"])
            run["view_sg"] = torch.where((other >= 0)[:, None, None], singular, run["view"])
            sources["cos_sg"] = run["view_sg"]
        for key, view in sources.items():
            cos = torch.zeros(2, queries, m, run["refs"].shape[1], run["picked"].shape[2])
            for start in range(0, queries, 32):
                s = slice(start, start + 32)
                rows = run["picked"][s].long()
                for k, vectors in enumerate((self.body, self.head)):
                    cos[k, s] = torch.einsum(
                        "brd,bmpd->bmrp", view[s], vectors[rows].float()
                    ).cpu()
            run["store"][key] = cos  # raw cosines, (2, Q, m, R, P)
        # The two parts of the frozen identity similarity (it is their mean when
        # both heads are visible and the body part otherwise).
        parts = torch.zeros(4, *cos.shape[1:], dtype=torch.float16)
        both = torch.zeros(cos.shape[1:], dtype=torch.bool)
        refs = run["refs"].long().clamp_min(0)
        for start in range(0, queries, 32):
            s = slice(start, start + 32)
            rows = run["picked"][s].long()
            for k, vectors in enumerate((*identity, self.body, self.raw_head)):
                parts[k, s] = torch.einsum(
                    "brd,bmpd->bmrp", vectors[refs[s]].float(), vectors[rows].float()
                ).half().cpu()
            both[s] = (
                self.head_valid[refs[s]][:, None, :, None] & self.head_valid[rows][:, :, None, :]
            ).cpu()
        mask = (run["good"][:, :, None, :] & run["reference"][:, None, :, None]).cpu()
        fused = torch.where(both, (parts[0].float() + parts[1].float()) / 2, parts[0].float())
        if "sim" in raw:
            gap = ((fused - raw["sim"].float()) * mask).abs().max()
            print("identity parts against the stored similarity: max gap", float(gap), flush=True)
            run["store"]["sim"] = raw["sim"]
        else:
            run["store"]["sim"] = (fused * mask).half()
        parts[1], parts[3] = parts[1] * both, parts[3] * both
        run["store"].update(idparts=parts[:2].clone(), both=both, native=parts[2:].clone())
        # Person-level query expansion: the people matched to each reference person
        # in the best candidates of the first stage act as further references.
        qe = torch.zeros(EXPAND, *cos.shape[1:], dtype=torch.float16)
        qconf = torch.zeros(EXPAND, queries, m, cos.shape[3], dtype=torch.float16)
        body_id, head_id = identity
        for start in range(0, queries, 16):
            s = slice(start, start + 16)
            good, rows = run["good"][s], run["picked"][s].long()
            sim = run["store"]["sim"][s].float().to(DEV).masked_fill(~good[:, :, None, :], -2.0)
            best, slot = sim.max(-1)  # (B, m, R)
            matched = rows.gather(2, slot)  # (B, m, R)
            top = run["base"][s].topk(EXPAND + 1, dim=1).indices  # (B, K)
            pick = top[:, :, None].expand(-1, -1, matched.shape[2])
            source, trust = matched.gather(1, pick), best.gather(1, pick)  # (B, K, R)
            value = torch.einsum("bkrd,bmpd->bmkrp", body_id[source], body_id[rows])
            head = torch.einsum("bkrd,bmpd->bmkrp", head_id[source], head_id[rows])
            seen = self.head_valid[source][:, None, :, :, None] & self.head_valid[rows][:, :, None, None, :]
            value = torch.where(seen, (value + head) / 2, value)  # (B, m, K, R, P)
            # a candidate never serves as its own further reference
            own = top[:, None, :] == torch.arange(m, device=DEV)[None, :, None]  # (B, m, K)
            order = own.float().argsort(dim=2, stable=True)[:, :, :EXPAND]
            value = value.gather(2, order[:, :, :, None, None].expand(-1, -1, -1, *value.shape[3:]))
            trust = trust[:, None].expand(-1, m, -1, -1).gather(
                2, order[:, :, :, None].expand(-1, -1, -1, trust.shape[2])
            )  # (B, m, EXPAND, R)
            qe[:, s] = value.permute(2, 0, 1, 3, 4).half().cpu()
            qconf[:, s] = trust.permute(2, 0, 1, 3).half().cpu()
        run["store"].update(qe=qe, qconf=qconf)
        # Rivals: every other person of the reference image, Subject member or not.
        rival = torch.zeros(cos.shape[1:], dtype=torch.float16)
        allsim = torch.full((queries, m, OTHERS, cos.shape[4]), -2.0, dtype=torch.float16)
        first_row = self.offsets[origin]
        people = (self.offsets[origin + 1] - first_row).clamp_max(OTHERS)
        slots = torch.arange(OTHERS, device=DEV)
        for start in range(0, queries, 16):
            s = slice(start, start + 16)
            rows = run["picked"][s].long()
            real = slots[None] < people[s, None]  # (B, K)
            source = (first_row[s, None] + slots[None]).masked_fill(~real, 0)
            value = torch.einsum("bkd,bmpd->bkmp", body_id[source], body_id[rows])
            head = torch.einsum("bkd,bmpd->bkmp", head_id[source], head_id[rows])
            seen = self.head_valid[source][:, :, None, None] & self.head_valid[rows][:, None]
            value = torch.where(seen, (value + head) / 2, value)  # (B, K, m, P)
            allsim[s] = value.masked_fill(~real[:, :, None, None], -2.0).permute(0, 2, 1, 3).half().cpu()
            allowed = real[:, None, :] & (source[:, None, :] != refs[s][:, :, None])  # (B, R, K)
            allowed = allowed & (run["refs"][s] >= 0)[:, :, None]
            best = value[:, None].masked_fill(~allowed[:, :, :, None, None], -2.0).amax(2)
            best = best.masked_fill(~allowed.any(2)[:, :, None, None], 0.0)  # nobody else
            rival[s] = best.permute(0, 2, 1, 3).half().cpu()
        run["store"]["rival"] = rival
        run["store"]["allsim"] = allsim  # (Q, m, K, P): every reference-image person
        run["kreal"] = slots[None] < people[:, None]  # (Q, K)
        slot = run["refs"].long() - first_row[:, None]
        run["slot"] = slot.masked_fill(~run["reference"] | (slot >= OTHERS), -1)  # (Q, R)
        run["sample_ids"] = raw["sample_ids"]
        return run


def centred(value, mask, mode):
    """30 x (cosine - median over the valid pairs of the query or of each reference)."""
    if mode == "none":  # E038: raw cosine, scaled only by the fitted standardization
        return value.clone()
    x = value.masked_fill(~mask, float("nan"))
    if mode == "query":
        median = x.flatten(1).nanmedian(dim=1).values[:, None, None, None]
    else:  # per reference person
        median = x.permute(0, 2, 1, 3).flatten(2).nanmedian(dim=2).values[:, None, :, None]
    return 30.0 * (value - median.nan_to_num(0.0))


class Scorer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.columns = [CHANNELS.index(c) for c in arm.get("columns", ("id", "body", "head"))]
        self.people, self.low = arm.get("people", True), arm.get("low", False)
        self.centre, self.rank = arm.get("centre", "query"), arm.get("rank", 0)
        singular = arm.get("views") == "singular"
        self._source, self._view = ("cos_sg", "view_sg") if singular else ("cos", "view")
        if arm.get("views") == "sentence":
            self._source, self._view = "cos_sent", "view_sent"
        self.variant = None  # probes: "rs" other Subject's view, "cf" text counterfactual
        self.ref_pool = arm.get("ref_pool", "mean")
        width, hidden = arm.get("width", 8), arm.get("hidden", 32)
        inputs = len(self.columns) + (1 if arm.get("geo", 0) else 0)
        self.unbind = arm.get("unbind", False)
        if self.unbind:  # control (E029): identity and condition evidence read by separate
            # phi and pooled independently - no joint predicate, equal total width
            cond = {CHANNELS.index(c) for c in ("body", "head", "geo")}
            self.split = [k for k, c in enumerate(self.columns) if c not in cond]
            self.split_c = [k for k, c in enumerate(self.columns) if c in cond]
            assert not arm.get("geo", 0), "unbind does not take the geo channel"
            self.phi_i = nn.Sequential(
                nn.Linear(len(self.split), 8), nn.GELU(), nn.Linear(8, width // 2), nn.GELU()
            )
            self.phi_c = nn.Sequential(
                nn.Linear(len(self.split_c), 8), nn.GELU(), nn.Linear(8, width - width // 2), nn.GELU()
            )
        self.phi = nn.Sequential(
            nn.Linear(inputs, 16), nn.GELU(), nn.Linear(16, width), nn.GELU()
        )
        self.high = arm.get("high", False)
        self.pool = arm.get("pool", "set")
        per_ref = width if self.pool in ("bind", "assign", "mean", "max") else 2 * width
        size = ((1 + self.low + self.high) * per_ref if self.people else 0) + 5
        if self.pool == "bind":
            self.bind_beta = nn.Parameter(torch.tensor(10.0))
        size += len(arm.get("image_extra", ()))
        self.bae = arm.get("bae", False)  # E037: Bound Assignment Energy (see bae_forward)
        if self.bae:
            names = [CHANNELS[c] for c in self.columns]
            self.i_id = names.index("id")
            self.i_cond = [names.index(n) for n in ("body", "head")]
            self.id_w, self.id_b = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.0))
            self.cond = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))
            self.miss_b = nn.Parameter(torch.tensor(1.0))  # missing cost -softplus(b) <= 0
            self.w_out = nn.Parameter(torch.tensor(0.0))  # weight softplus(w) > 0
            self.bae_tau = arm.get("bae_tau", 1.0)
            self.bae_mode = arm.get("bae_mode", "joint")  # joint | rows (no column constraint) | identity
            self.bae_bounded = arm.get("bae_bounded", True)
            self._assign = None
        self.duo = arm.get("pairs", 0)  # E030: joint binding lifted to pairs of Subjects
        self.duo_swap = False
        if self.duo:
            size += 2 * self.duo
            self.phi2 = nn.Sequential(
                nn.Linear(2 * inputs + (PAIR_GEO if arm.get("pair_geo", True) else 0), 16),
                nn.GELU(), nn.Linear(16, self.duo), nn.GELU(),
            )
        self.assign_iters = arm.get("assign_iters", 5)
        self.uses_assign = bool({"as", "ad"} & set(arm.get("columns", ()))) or self.pool == "assign"
        if self.pool == "assign":  # expected phi of the bound person, plus the missing mass
            size += 1 * (1 + self.low + self.high)
        if self.uses_assign:
            self.assign_beta = nn.Parameter(torch.tensor(10.0))
            self.assign_theta = nn.Parameter(torch.tensor(0.5))  # set from the data in fit
        self.relation = arm.get("relation", 0)
        self.rel_swap = False
        if self.relation:
            size += 1
            r = self.relation
            self.rel_text = nn.Parameter(torch.randn(768, r) / r**0.5)
            if not arm.get("rel_text", True):  # control: one learned query vector
                self.rel_const = nn.Parameter(torch.randn(r) / r**0.5)
            self.rel_geo = nn.Sequential(nn.Linear(PAIR_GEO, 32), nn.GELU(), nn.Linear(32, r))
            nn.init.zeros_(self.rel_geo[2].weight)
            nn.init.zeros_(self.rel_geo[2].bias)
            self.rel_beta = nn.Parameter(torch.tensor(10.0))
        self.rho = nn.Sequential(
            nn.Linear(size, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if self.rank:
            self.text = nn.Parameter(torch.randn(768, self.rank) / self.rank**0.5)
            self.crop = nn.Parameter(torch.zeros(2, 768, self.rank))
        self.extra = [EXTRA.index(e) for e in arm.get("image_extra", ())]
        self.grank = arm.get("grank", 0)
        if self.grank:
            self.g_text = nn.Parameter(torch.randn(768, self.grank) / self.grank**0.5)
            self.g_image = nn.Parameter(torch.zeros(768, self.grank))
        self.geo = arm.get("geo", 0)
        if self.geo:
            self.geo_inputs = list(arm.get("geo_inputs", (0, 1, 2, 3)))
            self.geo_text = nn.Parameter(torch.randn(768, self.geo) / self.geo**0.5)
            self.geo_net = nn.Sequential(
                nn.Linear(len(self.geo_inputs), 32), nn.GELU(), nn.Linear(32, self.geo)
            )
            self.columns.append(CHANNELS.index("geo"))

    @property
    def source(self):
        return {"rs": "cos_rs", "cf": "cos_cf"}.get(self.variant, self._source)

    @property
    def view(self):
        return {"rs": "view_rs", "cf": "view_cf"}.get(self.variant, self._view)

    def pairs(self, bank, run, pick, exchange=None):
        """Pair evidence (B, m, R, P, columns) and its masks for the queries ``pick``."""
        good, reference = run["good"][pick], run["reference"][pick]
        mask = good[:, :, None, :] & reference[:, None, :, None]
        rows = run["picked"][pick]
        names = {CHANNELS[c] for c in self.columns}
        value = {}
        if names & {"body", "head"}:
            static = self.rank == 0 and exchange is None
            key = ("centred", self.centre, self.source)
            if static:
                value["body"], value["head"] = run[key][:, pick].float()
            else:
                cos = run[self.source][:, pick]
                if self.rank:
                    text = run[self.view][pick] @ self.text  # (B, R, r)
                    with torch.autocast("cuda", dtype=torch.float16):
                        crop = torch.stack(
                            [v @ self.crop[k] for k, v in enumerate((bank.body, bank.head))]
                        )
                    cos = cos + torch.einsum(
                        "brk,nbmpk->nbmrp", text, crop[:, rows.long()].float()
                    )
                if exchange is not None:  # condition evidence moves between real people
                    cos = cos.gather(4, exchange[None, :, :, None, :].expand_as(cos))
                value["body"], value["head"] = (centred(c, mask, self.centre) for c in cos)
        if "geo" in names and not self.geo:  # the probe for the input moments
            value["geo"] = torch.zeros(mask.shape, device=mask.device)
        elif "geo" in names:
            box = self.geo_net(bank.geometry[rows.long()][..., self.geo_inputs])
            geo = torch.einsum("brk,bmpk->bmrp", run[self.view][pick] @ self.geo_text, box)
            if exchange is not None:
                geo = geo.gather(3, exchange[:, :, None, :].expand_as(geo))
            value["geo"] = geo
        if "id" in names:
            value["id"] = run["sim"][pick].float()
        if names & {"idb", "idh"}:
            value["idb"], value["idh"] = run["idparts"][:, pick].float()
        if names & {"nb", "nh"}:
            value["nb"], value["nh"] = run["native"][:, pick].float()
        for k in range(EXPAND):
            if f"q{k + 1}" in names:
                value[f"q{k + 1}"] = run["qe"][k, pick].float()
            if f"c{k + 1}" in names:
                value[f"c{k + 1}"] = run["qconf"][k, pick].float()[..., None].expand(mask.shape)
        if "rv" in names:
            value["rv"] = run["rival"][pick].float()
        if names & {"as", "ad"}:
            if self.arm.get("probe"):
                value["as"] = value["ad"] = torch.zeros(mask.shape, device=mask.device)
            else:
                prob, missing = self.assign(run, pick)
                value["as"], value["ad"] = prob, missing[..., None].expand(mask.shape)
        if "mw" in names:
            value["mw"] = run["ref_weight"][pick][:, None, :, None].expand(mask.shape)
        if "hv" in names:
            value["hv"] = run["both"][pick].float()
        if "flag" in names:
            value["flag"] = (rows[:, :, None, :] == run["linked"][pick][..., None]).float()
        x = torch.stack([value[CHANNELS[c]] for c in self.columns], -1)
        return x * mask[..., None], good, reference

    def needs(self):
        """Large tensors this scorer reads."""
        names, keys = {CHANNELS[c] for c in self.columns}, set()
        if self.relation or self.pool == "bind":
            keys.add("sim")
        if self.uses_assign:
            keys.add("allsim")
        if not self.people:
            return keys
        if names & {"body", "head"}:
            keys.add(("centred", self.centre, self.source))  # also read by the moments
            if self.rank:
                keys.add(self.source)
            for flag, key in (("cf_role", "cos_rs"), ("cf_text", "cos_cf")):
                if self.arm.get(flag):  # counterfactual negatives read other views
                    keys.add(("centred", self.centre, key))
                    if self.rank:
                        keys.add(key)
            if self.arm.get("cf_people") and self.rank == 0:
                keys.add(self._source)  # exchanged evidence starts from the raw cosines
        for key, group in (
            ("sim", {"id"}), ("idparts", {"idb", "idh"}), ("both", {"hv"}),
            ("native", {"nb", "nh"}), ("qe", {"q1", "q2", "q3", "q4"}),
            ("qconf", {"c1", "c2", "c3", "c4"}), ("rival", {"rv"}), ("allsim", {"as", "ad"}),
        ):  # fmt: skip
            if names & group:
                keys.add(key)
        return keys

    def scene(self, bank, run, pick):
        """Image-level evidence (B, m, 2): sentence and reference against the image."""
        sentence, origin = run["scene"][:, pick]
        if self.grank:
            with torch.autocast("cuda", dtype=torch.float16):
                there = bank.globe @ self.g_image
            sentence = sentence + torch.einsum(
                "qk,qmk->qm", run["sentence"][pick] @ self.g_text, there[run["cand"][pick]].float()
            )
        sentence = 30.0 * (sentence - sentence.median(1, keepdim=True).values)
        return torch.stack((sentence, origin), -1)[..., self.extra]

    def bae_forward(self, bank, run, pick, stats, exchange=None):
        """Bound Assignment Energy (E037).

        u_rj = log s(f_id(id_rj)) + log s(f_c(cond_k(r)(j)))   <= 0   (bounded conjunction)
        u_r0 = -softplus(b)                                     <= 0   (person missing)
        P    = one-to-one Sinkhorn of u / tau over the reference people of the query and
               the image people, with a missing slot on both sides (joint: identity AND
               condition decide the assignment)
        E    = mean_r [ sum_j P_rj u_rj + P_r0 u_r0 ]           <= 0
        S    = S_D + softplus(w) E        (no learned scene term)
        Modes: "rows" drops the column constraint (several reference people may take the
        same image person); "identity" assigns by the identity factor alone (pipeline
        binding); bae_bounded False uses unbounded linear factors (compensation possible).
        """
        x, valid, reference = self.pairs(bank, run, pick, exchange)
        x = (x - stats["pair"][0]) / stats["pair"][1]
        a = self.id_w * x[..., self.i_id] + self.id_b
        c = self.cond(x[..., self.i_cond])[..., 0]
        if self.bae_bounded:
            a, c = F.logsigmoid(a), F.logsigmoid(c)
        u = a + c  # (B, m, R, P)
        miss = -F.softplus(self.miss_b)
        live = valid[:, :, None, :] & reference[:, None, :, None]
        decide = a if self.bae_mode == "identity" else u
        B, m, R, P = u.shape
        z = torch.full((B, m, R + 1, P + 1), -1e4, device=u.device)
        z[:, :, :R, :P] = (decide / self.bae_tau).masked_fill(~live, -1e4)
        z[:, :, :R, P] = (miss / self.bae_tau).expand(B, m, R)
        z[:, :, R, :P] = 0.0
        z[:, :, R, P] = 0.0
        rows = F.pad(reference[:, None, :].expand(B, m, R), (0, 1), value=True)
        cols = F.pad(valid, (0, 1), value=True)
        z = z.masked_fill(~rows[..., :, None] | ~cols[..., None, :], -1e4)
        if self.bae_mode == "rows":
            log_p = z - z.logsumexp(-1, keepdim=True)
        else:
            n_r = reference.sum(-1).float()[:, None].expand(B, m)
            n_p = valid.sum(-1).float()
            log_mu = torch.zeros(B, m, R + 1, device=u.device)
            log_mu[..., R] = n_p.clamp_min(1e-4).log()
            log_mu = log_mu.masked_fill(~rows, -1e4)
            log_nu = torch.zeros(B, m, P + 1, device=u.device)
            log_nu[..., P] = n_r.clamp_min(1e-4).log()
            log_nu = log_nu.masked_fill(~cols, -1e4)
            f, g = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
            for _ in range(self.arm.get("bae_iters", 10)):
                f = log_mu - (z + g[..., None, :]).logsumexp(-1)
                g = log_nu - (z + f[..., :, None]).logsumexp(-2)
            log_p = z + f[..., :, None] + g[..., None, :]
        prob = log_p.exp()[:, :, :R]  # rows of the reference people
        energy = (prob[..., :P] * u.masked_fill(~live, 0.0)).sum(-1) + prob[..., P] * miss
        energy = (energy * reference[:, None, :]).sum(-1) / reference.sum(-1).clamp_min(1)[:, None]
        self._assign = (prob, live)
        return F.softplus(self.w_out) * energy

    def duo_pool(self, bank, run, pick, x, valid):
        """Pair predicate of two Subjects (E030), the pair-level analogue of max_j phi.

        For an ordered pair of Subjects (k, l) and image people (j, j'), j != j':
            psi = phi2( x_k(j), x_l(j'), g(j, j') )
        x_k(j) is the pair evidence (identity, conditions) of image person j averaged over
        Subject k's reference people, g the geometry of the ordered pair. Pooled by mean
        and max over (j, j'): a relaxation of exists (j, j') [Same_k(j) and Same_l(j') and
        Rel(j, j')]. Queries with fewer than two Subjects have no Subject pair: zeros.
        """
        subject = run["subject"][pick]  # (B, R)
        good = valid  # (B, m, P)
        side = []
        for k in (0, 1):
            w = (subject == k).float()[:, None, :, None, None]
            side.append((x * w).sum(2) / w.sum(2).clamp_min(1))  # (B, m, P, C)
        two = (subject == 0).any(1) & (subject == 1).any(1)
        if self.duo_swap:
            side = side[::-1]
        P = good.shape[-1]
        a = side[0][:, :, :, None, :].expand(-1, -1, -1, P, -1)
        b = side[1][:, :, None, :, :].expand(-1, -1, P, -1, -1)
        feats = [a, b]
        if self.arm.get("pair_geo", True):
            rows = run["picked"][pick].long()
            g = bank.geometry[rows]  # (B, m, P, 6)
            cx1, cy1, w1, h1 = (g[..., i][..., :, None] for i in range(4))
            cx2, cy2, w2, h2 = (g[..., i][..., None, :] for i in range(4))
            sw, sh = ((w1 + w2) / 2).clamp_min(1e-3), ((h1 + h2) / 2).clamp_min(1e-3)
            inter = (
                (torch.minimum(cx1 + w1 / 2, cx2 + w2 / 2) - torch.maximum(cx1 - w1 / 2, cx2 - w2 / 2)).clamp_min(0)
                * (torch.minimum(cy1 + h1 / 2, cy2 + h2 / 2) - torch.maximum(cy1 - h1 / 2, cy2 - h2 / 2)).clamp_min(0)
            )
            iou = inter / (w1 * h1 + w2 * h2 - inter).clamp_min(1e-6)
            geo = torch.stack(
                (
                    ((cx2 - cx1) / sw).clamp(-5, 5) / 2, ((cy2 - cy1) / sh).clamp(-5, 5) / 2,
                    (h2.clamp_min(1e-3) / h1.clamp_min(1e-3)).log().clamp(-3, 3),
                    (w2.clamp_min(1e-3) / w1.clamp_min(1e-3)).log().clamp(-3, 3),
                    iou * 2, (cx1.expand_as(iou) - 0.5) * 2, (cx2.expand_as(iou) - 0.5) * 2,
                ),
                -1,
            )
            feats.append(geo)
        e = self.phi2(torch.cat(feats, -1))  # (B, m, P, P, w)
        eye = torch.eye(P, dtype=torch.bool, device=e.device)
        live = good[:, :, :, None] & good[:, :, None, :] & ~eye & two[:, None, None, None]
        e = e * live[..., None]
        count = live.sum((2, 3)).float()[..., None]
        mean = e.sum((2, 3)) / (count + 1)
        most = e.flatten(2, 3).amax(2)
        return torch.cat((mean, most), -1)

    def assign(self, run, pick):
        """Soft one-to-one assignment of reference-image people to image people (E028).

        Z(k, j) = beta (sim(k, j) - theta) for every person k of the reference image and
        every image person j; one extra row and column ("missing") with logit 0 take the
        unmatched mass. Log-domain Sinkhorn with marginals 1 per real person, the other
        side's count for the missing slot (SuperGlue). assign_iters 0 normalizes the rows
        only: each reference person picks among the image people or "missing" without
        competition (control). Returns P(r, j) for the query's reference people
        (B, m, R, P) and their missing mass (B, m, R).
        """
        good = run["good"][pick]  # (B, m, P)
        kreal = run["kreal"][pick]  # (B, K)
        sim = run["allsim"][pick].float()  # (B, m, K, P)
        B, m, K, P = sim.shape
        live = kreal[:, None, :, None] & good[:, :, None, :]
        z = (self.assign_beta * (sim - self.assign_theta)).masked_fill(~live, -1e4)
        z = F.pad(z, (0, 1, 0, 1))  # missing row and column, logit 0
        rows_ok = F.pad(kreal[:, None, :].expand(B, m, K), (0, 1), value=True)
        cols_ok = F.pad(good, (0, 1), value=True)
        z = z.masked_fill(~rows_ok[..., :, None] | ~cols_ok[..., None, :], -1e4)
        nk = kreal.sum(-1).float()[:, None].expand(B, m)
        npp = good.sum(-1).float()
        if self.assign_iters == 0:
            log_p = z - z.logsumexp(-1, keepdim=True)
        else:
            log_mu = torch.zeros(B, m, K + 1, device=z.device)
            log_mu[..., K] = npp.clamp_min(1e-4).log()
            log_mu = log_mu.masked_fill(~rows_ok, -1e4)
            log_nu = torch.zeros(B, m, P + 1, device=z.device)
            log_nu[..., P] = nk.clamp_min(1e-4).log()
            log_nu = log_nu.masked_fill(~cols_ok, -1e4)
            u = torch.zeros_like(log_mu)
            v = torch.zeros_like(log_nu)
            for _ in range(self.assign_iters):
                u = log_mu - (z + v[..., None, :]).logsumexp(-1)
                v = log_nu - (z + u[..., :, None]).logsumexp(-2)
            log_p = z + u[..., :, None] + v[..., None, :]
        prob = log_p.exp()  # rows of real people sum to 1
        slot = run["slot"][pick]  # (B, R)
        index = slot.clamp_min(0)[:, None, :, None].expand(B, m, slot.shape[1], P + 1)
        bound = prob.gather(2, index) * (slot >= 0)[:, None, :, None]
        return bound[..., :P] * good[:, :, None, :], bound[..., P] + (slot < 0)[:, None, :].float()

    def relate(self, bank, run, pick):
        """Pairwise relation factor E_rel (B, m); 0 for queries without two grounded Subjects.

        Binding mass concentrates on the best identity matches, so each Subject's
        binding is taken over its TOP_BIND most similar image people (all people for
        the uniform-binding control).
        """
        good = run["good"][pick]  # (B, m, P)
        subject = run["subject"][pick]  # (B, R), -1 = no reference person
        two = (subject == 0).any(1) & (subject == 1).any(1)
        sim = run["sim"][pick].float()  # (B, m, R, P)
        uniform = self.arm.get("rel_bind") == "uniform"
        top = good.shape[-1] if uniform else min(TOP_BIND, good.shape[-1])
        rows = run["picked"][pick].long()
        index, binding = [], []
        for k in (0, 1):
            w = (subject == k).float()
            mean = (sim * w[:, None, :, None]).sum(2) / w.sum(1).clamp_min(1)[:, None, None]
            if uniform:
                mean = torch.zeros_like(mean)
            # finite fill: a -inf here would make d/d rel_beta = 0 * inf = NaN (E024 bug)
            value, slot = mean.masked_fill(~good, -2.0).topk(top, dim=-1)  # (B, m, T)
            live = good.gather(2, slot)
            logit = (self.rel_beta * value).masked_fill(~live, -1e4)
            binding.append(torch.softmax(logit, -1) * live)
            index.append(slot)
        if self.rel_swap:
            binding, index = binding[::-1], index[::-1]
        with torch.autocast("cuda", dtype=torch.float16, enabled=uniform):
            g = [bank.geometry[rows.gather(2, i)] for i in index]  # (B, m, T, 6) each
            ok = [good.gather(2, i) for i in index]
            cx1, cy1, w1, h1 = (g[0][..., i][..., :, None] for i in range(4))
            cx2, cy2, w2, h2 = (g[1][..., i][..., None, :] for i in range(4))
            sw, sh = ((w1 + w2) / 2).clamp_min(1e-3), ((h1 + h2) / 2).clamp_min(1e-3)
            inter = (
                (torch.minimum(cx1 + w1 / 2, cx2 + w2 / 2) - torch.maximum(cx1 - w1 / 2, cx2 - w2 / 2)).clamp_min(0)
                * (torch.minimum(cy1 + h1 / 2, cy2 + h2 / 2) - torch.maximum(cy1 - h1 / 2, cy2 - h2 / 2)).clamp_min(0)
            )
            iou = inter / (w1 * h1 + w2 * h2 - inter).clamp_min(1e-6)
            feats = torch.stack(
                (
                    ((cx2 - cx1) / sw).clamp(-5, 5),
                    ((cy2 - cy1) / sh).clamp(-5, 5),
                    (h2.clamp_min(1e-3) / h1.clamp_min(1e-3)).log().clamp(-3, 3),
                    (w2.clamp_min(1e-3) / w1.clamp_min(1e-3)).log().clamp(-3, 3),
                    iou,
                    cx1.expand_as(iou),
                    cx2.expand_as(iou),
                ),
                -1,
            )  # (B, m, T, T, PAIR_GEO)
            if hasattr(self, "rel_const"):
                text = self.rel_const[None].expand(len(pick), -1)
            else:
                text = run["sentence"][pick] @ self.rel_text  # (B, r)
            psi = torch.einsum("bmijr,br->bmij", self.rel_geo(feats), text.to(feats.dtype)).float()
        distinct = index[0][..., :, None] != index[1][..., None, :]
        psi = psi * (distinct & ok[0][..., :, None] & ok[1][..., None, :])
        value = torch.einsum("bmi,bmj,bmij->bm", binding[0], binding[1], psi)
        return value * two[:, None]

    def forward(self, bank, run, pick, stats, exchange=None):
        if self.bae:
            return self.bae_forward(bank, run, pick, stats, exchange)
        image = (run["image"][pick] - stats["image"][0]) / stats["image"][1]
        if self.arm.get("no_image"):  # E038: rho does not re-read D's image-level scores
            image = torch.zeros_like(image)
        parts = [image]
        if self.relation:
            parts.append(self.relate(bank, run, pick)[..., None])
        if self.extra:
            parts.append((self.scene(bank, run, pick) - stats["extra"][0]) / stats["extra"][1])
        if self.people:
            x, valid, reference = self.pairs(bank, run, pick, exchange)
            x = (x - stats["pair"][0]) / stats["pair"][1]
            if self.unbind:
                e = torch.cat((self.phi_i(x[..., self.split]), self.phi_c(x[..., self.split_c])), -1)
            else:
                e = self.phi(x)
            e = e * valid[:, :, None, :, None]
            if self.duo:
                parts.append(self.duo_pool(bank, run, pick, x, valid))
            if self.pool == "assign":  # expected phi of the bound person, and the missing mass
                prob, missing = self.assign(run, pick)
                pooled = torch.cat(((prob[..., None] * e).sum(3), missing[..., None]), -1)
            elif self.pool == "bind":  # identity decides the person; phi is read on it
                sim = run["sim"][pick].float()
                logit = (self.bind_beta * sim).masked_fill(~valid[:, :, None, :], float("-inf"))
                attend = torch.softmax(logit, -1).nan_to_num(0.0)  # (B, m, R, P)
                pooled = (attend[..., None] * e).sum(3)
            elif self.pool == "max":  # E038: the existential relaxation alone
                pooled = e.masked_fill(~valid[:, :, None, :, None], float("-inf")).amax(3)
                pooled = torch.where(torch.isinf(pooled), torch.zeros_like(pooled), pooled)
            elif self.pool == "mean":  # control (E029): no existential (max) relaxation
                count = valid.sum(-1)[:, :, None, None].float()
                pooled = e.sum(3) / (count + 1)
            else:
                count = valid.sum(-1)[:, :, None, None].float()
                pooled = torch.cat((e.sum(3) / (count + 1), e.amax(3)), -1)
            weight = reference[:, None, :, None].float()
            if self.ref_pool == "weight":  # mean weighted by the membership probability
                weight = weight * run["ref_weight"][pick][:, None, :, None]
            mean = (pooled * weight).sum(2) / weight.sum(2).clamp_min(1e-6)
            parts.append(mean)
            if self.high:  # the best reference person: one of the selected people matches
                most = pooled.masked_fill(~reference[:, None, :, None], float("-inf")).amax(2)
                parts.append(torch.where(torch.isinf(most), mean, most))
            if self.low:
                least = pooled.masked_fill(~reference[:, None, :, None], float("inf")).amin(2)
                parts.append(torch.where(torch.isinf(least), mean, least))
        return self.out(self.rho(torch.cat(parts, -1)))[..., 0]


def pair_loss(scores, full, kind="pair", tau=1.0):
    """Loss of each Top-500 list, averaged over the lists with a Full Positive.

    "pair": mean logistic loss over (Full Positive, other) pairs (E003-E010).
    "list": every Full Positive against all others at once,
            -log e^s+ / (e^s+ + sum_others e^s-), which weighs the hardest others.
    """
    most = int(full.sum(1).max())
    if most == 0:
        return scores.sum() * 0.0
    index = full.float().topk(most, dim=1).indices
    real = full.gather(1, index)
    positive = scores.gather(1, index)
    if kind == "list":
        scores, positive = scores / tau, positive / tau
        others = scores.masked_fill(full, float("-inf")).logsumexp(1, keepdim=True)
        per_list = (F.softplus(others - positive) * real).sum(1) / real.sum(1).clamp_min(1)
        return per_list[real.any(1) & ~full.all(1)].mean()
    diff = positive[:, :, None] - scores[:, None, :]
    weight = (real[:, :, None] & ~full[:, None, :]).float()
    total = weight.sum((1, 2))
    per_list = (F.softplus(-diff) * weight).sum((1, 2)) / total.clamp_min(1)
    return per_list[total > 0].mean()


@torch.no_grad()
def moments(bank, runs, pools, arm):
    """Input moments from the fitting queries only (label-free)."""
    probe = Scorer({**arm, "rank": 0, "geo": 0, "grank": 0, "probe": True}).to(DEV)
    probe.columns = Scorer(arm).columns
    flat = torch.cat([r["image"][p].flatten(0, 1) for r, p in zip(runs, pools)])
    stats = {"image": (flat.mean(0), flat.std(0).clamp_min(1e-6))}
    if probe.extra:
        flat = torch.cat(
            [
                probe.scene(bank, r, p[k : k + 256]).flatten(0, 1)
                for r, p in zip(runs, pools)
                for k in range(0, len(p), 256)
            ]
        )
        stats["extra"] = (flat.mean(0), flat.std(0).clamp_min(1e-6))
    if not probe.people:
        return stats
    total, square, count = 0.0, 0.0, 0.0
    for run, pool in zip(runs, pools):
        for start in range(0, len(pool), 128):
            pick = pool[start : start + 128]
            x, valid, reference = probe.pairs(bank, run, pick)
            mask = valid[:, :, None, :] & reference[:, None, :, None]
            rows = x[mask].double()
            total, square, count = total + rows.sum(0), square + (rows**2).sum(0), count + len(rows)
    mean = total / count
    std = (square / count - mean**2).clamp_min(0).sqrt().clamp_min(1e-6)
    for k, column in enumerate(probe.columns):
        if CHANNELS[column] in LEARNED:
            mean[k], std[k] = 0.0, 1.0
    stats["pair"] = (mean.float(), std.float())
    return stats


def fit(bank, runs, masks, arm):
    bank.use(Scorer(arm).needs(), only=runs)
    torch.manual_seed(arm.get("seed", 0))
    pools = [m.nonzero().flatten() for m in masks]
    stats = moments(bank, runs, pools, arm)
    model = Scorer(arm).to(DEV)
    if model.uses_assign:  # threshold of the assignment logits: a high quantile of sim (label-free)
        run, pool = runs[0], pools[0][:48]
        sim = run["allsim"][pool].float()
        live = run["kreal"][pool][:, None, :, None] & run["good"][pool][:, :, None, :]
        with torch.no_grad():
            model.assign_theta.fill_(float(sim[live].float().quantile(arm.get("theta_q", 0.95))))
    # Learned readouts of frozen 768-d vectors take their own (smaller) step size.
    slow = [p for n, p in model.named_parameters() if n in READOUTS]
    fast = [p for n, p in model.named_parameters() if n not in READOUTS]
    rate = arm.get("lr", 3e-3)
    optimizer = torch.optim.Adam(
        [{"params": fast}, {"params": slow, "lr": arm.get("readout_lr", rate)}],
        lr=rate,
        weight_decay=arm.get("decay", 1e-3),
    )
    for _ in range(arm.get("steps", 3000)):
        # The loss is a sum over the D-seed runs: one backward per run gives the same
        # gradient with half the activation memory (VAL reads fit on 8 GB).
        optimizer.zero_grad()
        for run, pool in zip(runs, pools):
            if arm.get("balance"):  # every case equally often (TRAIN labels, fitting only)
                pick = pool[torch.multinomial(run["case_weight"][pool], 96)]
            else:
                pick = pool[torch.randperm(len(pool), device=DEV)[:96]]
            term = model(bank, run, pick, stats)
            scores, full = run["base"][pick] + term, run["full"][pick]
            supervise = None
            if arm.get("bae_sup") and bank.det_label is not None:
                # Direct binding supervision (TRAIN labels): reference person r should be
                # assigned to the image person with the same annotated identity.
                prob, live = model._assign
                label_r = bank.det_label[run["refs"][pick].long().clamp_min(0)]  # (B, R)
                label_r = label_r.masked_fill(~run["reference"][pick], -1)
                label_j = bank.det_label[run["picked"][pick].long()]  # (B, m, P)
                match = (label_j[:, :, None, :] == label_r[:, None, :, None]) & (label_r >= 0)[:, None, :, None] & live
                has = match.any(-1)  # (B, m, R)
                if has.any():
                    chosen = (prob[..., : match.shape[-1]] * match).sum(-1).clamp_min(1e-6)
                    supervise = -(chosen.log() * has).sum() / has.sum()
            # Counterfactual binding negatives (E035): each Full Positive scored with its
            # evidence bound wrongly - roles of the two Subjects swapped, or the condition
            # evidence moved to another real person - joins the list as a negative,
            # weighted w in the softmax denominator (log w added to its score).
            extra = []
            if arm.get("cf_role"):
                model.variant = "rs"
                swapped = run["base"][pick] + model(bank, run, pick, stats)
                model.variant = None
                use = full & run["two"][pick][:, None]
                extra.append((swapped + math.log(arm["cf_role"])).masked_fill(~use, float("-inf")))
            if arm.get("cf_text"):  # TRAIN context pairs: the role-exchanged sentence
                model.variant = "cf"
                text_cf = run["base"][pick] + model(bank, run, pick, stats)
                model.variant = None
                use = full & (run["cf"][pick] >= 0)[:, None]
                extra.append((text_cf + math.log(arm["cf_text"])).masked_fill(~use, float("-inf")))
            if arm.get("cf_people"):
                moved = rotation(run["good"][pick], int(torch.randint(1 << 30, (1,))))
                exchanged = run["base"][pick] + model(bank, run, pick, stats, moved)
                use = full & (run["good"][pick].sum(-1) >= 2)
                extra.append((exchanged + math.log(arm["cf_people"])).masked_fill(~use, float("-inf")))
            if extra:
                scores = torch.cat([scores, *extra], 1)
                full = torch.cat([full, *[torch.zeros_like(full)] * len(extra)], 1)
            loss_here = pair_loss(scores, full, arm.get("loss", "pair"), arm.get("tau", 1.0))
            if supervise is not None:
                loss_here = loss_here + arm["bae_sup"] * supervise
            loss_here.backward()
        optimizer.step()
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:  # a silent NaN parameter can switch a branch off (E024)
        raise FloatingPointError(f"non-finite parameters after fitting: {bad}")
    return model.eval(), stats


def rotation(good, seed):
    """Index that moves condition evidence by a nonzero cyclic offset among real people."""
    count = good.sum(-1, keepdim=True)
    generator = torch.Generator(device=good.device).manual_seed(seed)
    offset = 1 + (
        torch.rand(count.shape, device=good.device, generator=generator)
        * (count - 1).clamp_min(1)
    ).long().clamp_max((count - 2).clamp_min(0))
    slot = torch.arange(good.shape[-1], device=good.device).expand_as(good)
    moved = (slot + offset) % count.clamp_min(1)
    return torch.where(good & (count > 1), moved, slot)


@torch.no_grad()
def score(bank, model, stats, run, exchange_seed=None):
    # exchanged-condition tests read the raw cosines
    bank.use(model.needs() | ({model.source} if exchange_seed is not None else set()), only=[run])
    out = torch.zeros_like(run["base"])
    for start in range(0, len(out), 64):
        pick = torch.arange(start, min(start + 64, len(out)), device=DEV)
        exchange = None
        if exchange_seed is not None:
            exchange = rotation(run["good"][pick], exchange_seed + start)
        out[pick] = model(bank, run, pick, stats, exchange)
    return run["base"] + out


def train_metrics(run, scores):
    """Per-query Top-500 AP, Full AP against all positives of the gallery part, R@1."""
    order = scores.argsort(dim=1, descending=True, stable=True)
    hit = run["full"].gather(1, order).double()
    rank = torch.arange(1, hit.shape[1] + 1, dtype=torch.double, device=hit.device)
    gain = (hit.cumsum(1) / rank * hit).sum(1)
    out = {
        "top_ap": gain / hit.sum(1).clamp_min(1),
        "full_ap": gain / run["total"].double().clamp_min(1),
        "full_r1": hit[:, 0],
    }
    if "same" in run:
        same = run["same"].gather(1, order).double()
        inside = same.cumsum(1).clamp_min(1)
        out["same_id_ap"] = (hit.cumsum(1) / inside * hit).sum(1) / hit.sum(1).clamp_min(1)
        out["id_r1"] = same[:, 0]
    return {k: v.cpu().numpy() for k, v in out.items()}


def crossfit(bank, arm, fold):
    runs = bank.runs["train"]
    held = [r["base"].clone() for r in runs]
    exch = [r["base"].clone() for r in runs]
    swap = [r["base"].clone() for r in runs]
    text = [r["base"].clone() for r in runs]
    for k in range(FOLDS):
        keep = torch.tensor(fold != k, device=DEV)
        out = torch.tensor(fold == k, device=DEV)
        model, stats = fit(bank, runs, [keep, keep], arm)
        model.rel_swap = bool(arm.get("rel_swap_eval"))
        model.duo_swap = bool(arm.get("pair_swap_eval"))
        for j, run in enumerate(runs):
            held[j][out] = score(bank, model, stats, run)[out]
            if arm.get("probes", True):
                exch[j][out] = score(bank, model, stats, run, exchange_seed=11)[out]
                model.variant = "rs"
                swap[j][out] = score(bank, model, stats, run)[out]
                if bank.cf_views is not None:
                    model.variant = "cf"
                    text[j][out] = score(bank, model, stats, run)[out]
                model.variant = None
    rows = [train_metrics(r, s) for r, s in zip(runs, held)]
    out = {k: np.mean([row[k] for row in rows], 0) for k in rows[0]}
    if arm.get("probes", True):
        texts = text if bank.cf_views is not None else [None] * len(runs)
        probes = [probe_metrics(r, h, x, w, t) for r, h, x, w, t in zip(runs, held, exch, swap, texts)]
        for key in probes[0]:
            out[key] = np.nanmean(np.stack([p[key] for p in probes]), 0)
    if arm.get("scores"):  # keep the held-out scores for error analysis
        out["held_scores"] = torch.stack(held).half().cpu().numpy()  # (D seeds, Q, 500)
    return out


def probe_metrics(run, bound, exchanged, swapped, text_cf=None):
    """Identity-bound reasoning probes per query (E034; labels: evaluation only).

    probe_fc:    AUC of Full Positives against right-people-wrong-condition images
                 (same identity set, not Full) in the Top-500.
    probe_bind:  fraction of Full Positives (two or more image people) whose score falls
                 when the condition evidence is moved to another real person of the image.
    probe_role:  two-Subject queries: fraction of Full Positives whose score falls when
                 each reference person reads the other Subject's view (roles swapped).
    Ties count one half; NaN where a query has nothing to test.
    """
    full, same = run["full"].bool(), run["same"].bool()
    wrong = same & ~full
    many = run["good"].sum(-1) >= 2  # (Q, m)
    q = len(bound)
    fc = torch.full((q,), float("nan"), device=bound.device)
    pos, neg = bound.masked_fill(~full, float("nan")), bound.masked_fill(~wrong, float("nan"))
    has = full.any(1) & wrong.any(1)
    for i in torch.nonzero(has).flatten().tolist():
        a, b = bound[i][full[i]], bound[i][wrong[i]]
        fc[i] = ((a[:, None] > b[None]).float() + 0.5 * (a[:, None] == b[None]).float()).mean()
    del pos, neg

    def falls(other, use):
        hit = ((bound > other).float() + 0.5 * (bound == other).float()) * use
        count = use.sum(1)
        return torch.where(count > 0, hit.sum(1) / count.clamp_min(1), torch.full_like(count, float("nan"), dtype=torch.float))

    bind = falls(exchanged, (full & many).float())
    role = falls(swapped, (full & run["two"][:, None]).float())
    role = torch.where(run["two"], role, torch.full_like(role, float("nan")))
    out = {"probe_fc": fc.cpu().numpy(), "probe_bind": bind.cpu().numpy(), "probe_role": role.cpu().numpy()}
    if text_cf is not None and "cf" in run:
        # probe_text: the user's verified context pair - the target image must score
        # higher under the query than under the role-exchanged sentence (E036)
        has = run["cf"] >= 0
        slot = run["cf_target"].clamp_min(0)
        a, b = bound.gather(1, slot[:, None])[:, 0], text_cf.gather(1, slot[:, None])[:, 0]
        hit = (a > b).float() + 0.5 * (a == b).float()
        out["probe_text"] = torch.where(has & (run["cf_target"] >= 0), hit, torch.full_like(hit, float("nan"))).cpu().numpy()
        out["probe_text_all"] = falls(text_cf, (full & has[:, None]).float()).masked_fill(~has, float("nan")).cpu().numpy()
    return out


def report(per_query, reference, cases, albums):
    row = {}
    per_query = {k: v for k, v in per_query.items() if k != "held_scores"}
    probes = {k: per_query.pop(k) for k in list(per_query) if k.startswith("probe_")}
    for key, value in probes.items():  # identity-bound reasoning, per case (NaN skipped)
        row[key] = round(100 * float(np.nanmean(value)), 2)
        for case in CASES:
            use = (cases == case) & ~np.isnan(value)
            if use.any():
                row[f"{key} {case}"] = round(100 * float(value[use].mean()), 2)
        for name, other in reference.items():
            if key in other:
                use = ~np.isnan(value) & ~np.isnan(other[key])
                for case in ("DUAL", "RELATIONAL"):
                    sel = use & (cases == case)
                    if sel.sum() > 10:
                        row[f"{key} {case} vs {name}"] = paired_ci((value - other[key])[sel], albums[sel])
    for key in per_query:
        row[key] = round(100 * float(per_query[key].mean()), 3)
    for case in CASES:
        row[case] = round(100 * float(per_query["full_ap"][cases == case].mean()), 3)
    row["macro"] = round(float(np.mean([row[c] for c in CASES])), 3)
    for name, other in reference.items():
        for key in ("top_ap", "full_ap", "same_id_ap", "id_r1"):
            if key in per_query:
                row[f"{key} vs {name}"] = paired_ci(per_query[key] - other[key], albums)
        for case in CASES:
            use = cases == case
            row[f"{case} vs {name}"] = paired_ci(
                (per_query["full_ap"] - other["full_ap"])[use], albums[use]
            )
    return row


def attach_labels(bank):
    """Cases, albums and the same-identity mask of the Top-500 (bank or TRAIN-pg3 packs)."""
    runs = bank.runs["train"]
    if "same" in runs[0]:  # bank version 3 carries its own labels
        for run in runs:
            cases = np.array(run["cases"])
            share = {c: float((cases == c).mean()) for c in CASES}
            run["case_weight"] = torch.tensor([1.0 / share[c] for c in cases], device=DEV)
        return np.array(runs[0]["cases"]), np.array(runs[0]["albums"])
    packs = load_packs(str(MINE / "packs-unified"), "trainpg3")
    for run, pack in zip(runs, packs):
        gap = float((run["base"].cpu() - pack["base_d"]).abs().max())
        if gap > 1e-3 or not torch.equal(run["full"].cpu(), pack["full"]):
            raise ValueError(f"bank and TRAIN-pg3 pack disagree (max gap {gap})")
        run["same"] = pack["same"].to(DEV)
        share = {c: float((pack["cases"] == c).mean()) for c in CASES}
        run["case_weight"] = torch.tensor([1.0 / share[c] for c in pack["cases"]], device=DEV)
    return packs[0]["cases"], packs[0]["albums"]


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    output = Path(sys.argv[2])
    read_val = "--val" in sys.argv
    bank = Bank(("train", "val") if read_val else ("train",))
    cases, albums = attach_labels(bank)
    unique = sorted(set(albums.tolist()))
    fold = np.array([unique.index(a) % FOLDS for a in albums])
    store = Path(os.environ.get("E017_STORE", str(BANK / "per-query")))
    store.mkdir(parents=True, exist_ok=True)
    plain = [train_metrics(r, r["base"]) for r in bank.runs["train"]]
    plain = {k: np.mean([row[k] for row in plain], 0) for k in plain[0]}
    result = {"S_D": report(plain, {}, cases, albums), "arms": {}}
    if output.exists():
        result["arms"] = json.loads(output.read_text()).get("arms", {})
    for name, arm in spec["arms"].items():
        path = store / f"{name}.npz"
        if path.exists():
            per_query = dict(np.load(path))
        else:
            start = time.time()
            per_query = crossfit(bank, arm, fold)
            np.savez(path, **per_query)
            print(name, f"cross-fit in {time.time() - start:.0f}s", flush=True)
        reference = {"S_D": plain}
        for other in arm.get("against", ()):
            # "@<bank dir>/<arm>" names an arm fitted on another bank (same query order)
            path_other = (
                Path("/dev/shm") / other[1:].split("/")[0] / "per-query" / (other.split("/")[1] + ".npz")
                if other.startswith("@")
                else store / f"{other}.npz"
            )
            reference[other] = dict(np.load(path_other))
        row = report(per_query, reference, cases, albums)
        result["arms"][name] = {"arm": arm, "train_crossfit": row}
        print(name, json.dumps(row), flush=True)
        output.write_text(json.dumps(result, indent=1))
    if read_val:
        val_read(bank, spec, result, output)


def val_read(bank, spec, result, output):
    """Canonical VAL for the locked arms: fitted on all TRAIN queries, three fit seeds."""
    old = load_packs(str(MINE / "packs-unified"), "val")
    cases, albums = old[0]["cases"], old[0]["albums"]
    locked = seed_mean(old, [p["base_locked"] for p in old])  # D+A4+Single cache
    packs = old
    if "tail_full" in bank.runs["val"][0]:  # this bank ranked VAL itself
        packs = [
            {
                **{k: r[k].cpu() for k in ("full", "same", "total")},
                "tail_full": r["tail_full"],
                "tail_same": r["tail_same"],
            }
            for r in bank.runs["val"]
        ]
    plain = seed_mean(packs, [r["base"].cpu() for r in bank.runs["val"]])
    result["canonical_val"] = {
        "locked D+A4+Single cache": summarize(locked, cases),
        "S_D of this bank": summarize(plain, cases),
    }
    print("VAL S_D of this bank", json.dumps(result["canonical_val"]["S_D of this bank"]), flush=True)
    everything = [
        torch.ones(len(r["base"]), dtype=torch.bool, device=DEV) for r in bank.runs["train"]
    ]
    for name in spec.get("locked", ()):
        arm = spec["arms"][name]
        bound, moved, by_seed, states = [], [], [], {}
        for seed in spec.get("fit_seeds", (0, 7, 21)):
            model, stats = fit(bank, bank.runs["train"], everything, {**arm, "seed": seed})
            states[seed] = {k: v.cpu() for k, v in model.state_dict().items()}
            scores = [score(bank, model, stats, r).cpu() for r in bank.runs["val"]]
            bound.append(seed_mean(packs, scores))
            by_seed.append(summarize(bound[-1], cases)["full_map"])
            for turn in (11, 23, 47, 89):
                scores = [
                    score(bank, model, stats, r, exchange_seed=turn).cpu()
                    for r in bank.runs["val"]
                ]
                moved.append(seed_mean(packs, scores))
        entry = {"val_full_map_by_fit_seed": by_seed}
        for tag, rows in (("val", bound), ("val, condition exchanged among real people", moved)):
            mean_q = {k: np.mean([p[k] for p in rows], 0) for k in rows[0]}
            row = summarize(mean_q, cases)
            for other, values in (("locked", locked), ("S_D", plain)):
                for key in ("full_ap", "same_id_ap", "id_r1"):
                    row[f"delta_{key}_vs_{other}"] = paired_ci(mean_q[key] - values[key], albums)
            for case in CASES:
                use = cases == case
                row[f"delta_{case}_vs_locked"] = paired_ci(
                    (mean_q["full_ap"] - locked["full_ap"])[use], albums[use]
                )
            entry[tag] = row
            np.savez(
                Path(os.environ.get("E017_STORE", str(BANK / "per-query")))
                / f"VAL {name} {'exchanged' if 'exchanged' in tag else 'bound'}.npz",
                **mean_q,
            )
        full_bound = {k: np.mean([p[k] for p in bound], 0) for k in bound[0]}
        full_moved = {k: np.mean([p[k] for p in moved], 0) for k in moved[0]}
        entry["bound_minus_exchanged"] = {
            "all": {k: paired_ci(full_bound[k] - full_moved[k], albums) for k in ("full_ap", "same_id_ap", "id_r1")},
            **{c: paired_ci((full_bound["full_ap"] - full_moved["full_ap"])[cases == c], albums[cases == c]) for c in CASES},
        }
        result["arms"][name]["canonical_val"] = entry
        torch.save(states, str(output.with_suffix("")) + f".{name}.pt")
        print(name, "VAL", json.dumps(entry["val"]), flush=True)
        output.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
