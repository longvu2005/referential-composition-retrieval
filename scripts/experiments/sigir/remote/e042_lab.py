"""E042 lab: the unified RCR binding scorer over every grounded member and every detected person.

No cap on either side: every member r of every Subject (as grounded) and every detected
person j of each Top-500 candidate. Person instances are packed (one row per candidate
person) and pooled per candidate with segment operations, so memory follows the real
number of people.

    x_rj = [ id(r, j),  c_body(v_k(r), j),  c_head(v_k(r), j) ]          (standardized)
    c(v, j) = v . f_j + (A^T v) . (B^T f_j)          frozen cosine + zero-initialized rank-r reader
    e_rj = phi(x_rj)                                  one shared phi: identity and condition of the same person
    p_r  = [ mean_j e_rj , max_j e_rj ]               over every person j of the candidate (max ~ exists j)
    z    = mean_r p_r                                 over every member of every Subject (~ for all r)
    S    = S_D + rho( z, d )                          d: D's image-level scores (optional)

v_k(r) is the SGTS view of r's Subject from the unified texts (E041, E017_VIEWS).
Options (arm dict): steps, lr, readout_lr, rank, width, hidden, centre ("query": 30 x
(cos - per-query median), "none"), no_image, cap ({"refs": 4, "people": 8}: the old caps,
for parity), probes, seed. Selection: album cross-fit on TRAIN-pg3; canonical VAL only
with --val for arms under "locked".

Usage: python e042_lab.py <spec.json> <out.json> [--val]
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
BANK = Path(os.environ.get("E017_BANK", "/dev/shm/rcr-sigir-e040"))
VIEWS = Path(os.environ.get("E017_VIEWS", str(MINE / "e041")))
CHECKPOINTS = Path("/workspace/runs/rcr-context-reasoner-20261206/checkpoints")
READOUTS = ("text", "crop", "sup", "res_gain")
BATCH = 96
SIGLIP_TEMPERATURE = 112.9  # exp(logit_scale) of google/siglip2-base-patch16-256 (checked 2026-12-10)


class Data:
    """Frozen vectors on the GPU and, per D seed and split, the packed person instances."""

    def __init__(self, splits=("train",)):
        crop = torch.load(str(MINE / "crops-train-val/index.pt"), map_location="cpu")
        common = torch.load(str(BANK / "common.pt"), map_location="cpu")
        valid = common["head_valid"].bool()
        body = F.normalize(crop["body"].float(), dim=-1)
        raw_head = F.normalize(crop["head"].float(), dim=-1)
        head = torch.where(valid[:, None], raw_head, body)
        self.body, self.head = body.half().to(DEV), head.half().to(DEV)
        self.head_valid = valid.to(DEV)
        # E039: contextual person vectors pooled from the whole-image patch tokens
        # (every detection of the candidate images); the arm option "body" picks them in
        # place of the body crop for the condition evidence only.
        self.context = {}
        context = os.environ.get("E042_CONTEXT")
        if context:
            stored = torch.load(context, map_location="cpu")
            covered = stored["covered"]
            for name in ("avg", "map", "map_sharp", "map_core", "map_ctx"):
                if name not in stored:
                    continue
                vectors = torch.where(covered[:, None], F.normalize(stored[name].float(), dim=-1), body)
                self.context[f"ctx_{name}"] = vectors.half().to(DEV)
            del stored
            print("contextual person vectors:", int(covered.sum()), "covered detections", flush=True)
        # E049: identity-anchored supports (exact SigLIP 2 MAP-head outputs over the box grown
        # x1..x3 around each person, and the unanchored whole image), from e048_extract.py
        self.supports = {}
        supports = os.environ.get("E049_SUPPORTS")
        if supports:
            stored = torch.load(supports, map_location="cpu")
            covered = stored["covered"]
            for name in ("map_g1", "map_g1.5", "map_g2", "map_g3", "global"):
                vectors = torch.where(covered[:, None], F.normalize(stored[name].float(), dim=-1), body)
                self.supports[name] = vectors.half().to(DEV)
            del stored
            print("anchored supports:", list(self.supports), int(covered.sum()), "covered detections", flush=True)
        # E053: person-level grounding supervision (TRAIN only), bank TRAIN order (e053_export.py)
        self.ground = None
        ground = os.environ.get("E053_GROUND")
        if ground:
            g = torch.load(ground, map_location="cpu")
            width = int(g["width"])
            rows = g["first"][:, None] + torch.arange(width)[None]
            alive = torch.arange(width)[None] < g["count"][:, None]
            self.ground = {"sample_ids": g["sample_ids"], "rows": rows.masked_fill(~alive, 0).to(DEV), "alive": alive.to(DEV),
                           "desc": F.normalize(g["desc"].float(), dim=-1).half().to(DEV), "subjects": g["subjects"].to(DEV),
                           "gold": g["gold"].to(DEV), "usable": g["usable"].to(DEV)}  # fmt: skip
            print("grounding supervision:", int(g["usable"].sum()), "TRAIN queries", flush=True)
        # E057: frozen SigLIP 2 global vector of every gallery image (the scene instance of the matcher)
        self.globe = None
        globe = os.environ.get("E057_GLOBAL")
        if globe:
            stored = torch.load(globe, map_location="cpu", weights_only=False)
            if list(stored["image_ids"]) != list(common["image_ids"]):
                raise SystemExit("global vectors are not in the bank's image order")
            self.globe = F.normalize(stored["global_features"].float(), dim=-1).half().to(DEV)
            del stored
            print("global image vectors:", tuple(self.globe.shape), flush=True)
        # E058: text-patch match maps of every (query, Subject, Top-500 candidate) and person boxes in patch units
        self.maps_dir = os.environ.get("E058_MAPS")
        if self.maps_dir:
            geometry = torch.load(str(Path(self.maps_dir) / "geometry.pt"), map_location="cpu")
            self.geom = geometry["geometry"].to(DEV)
            grid = int(geometry["grid"])
            centre = torch.arange(grid, dtype=torch.float32, device=DEV) + 0.5
            self.patch_xy = torch.stack((centre.repeat(grid), centre.repeat_interleave(grid)), -1)  # (P, 2), row-major
        # E061: patch keys (R-dim projection of u_p), image slots and person-patch affinities
        self.pcr = None
        keys = os.environ.get("E061_KEYS")
        if keys:
            stored = torch.load(keys, map_location="cpu")
            offsets = common["offsets"].long()
            det_image = torch.repeat_interleave(torch.arange(len(offsets) - 1), offsets[1:] - offsets[:-1])
            self.pcr = {"keys": stored["keys"].to(DEV), "slot": stored["slot"].to(DEV),
                        "affinity": stored["affinity"].to(DEV), "det_image": det_image.to(DEV)}  # fmt: skip
            print("E061 keys", tuple(stored["keys"].shape), "energy", round(float(stored["energy"]), 4), flush=True)
            del stored
        # E070 (APSI): query-independent low-rank patch cache z (u_p ~ P z_p), boxes in patch units
        self.apsi = None
        zpath = os.environ.get("E070_Z")
        if zpath:
            stored = torch.load(zpath, map_location="cpu")
            offsets = common["offsets"].long()
            det_image = torch.repeat_interleave(torch.arange(len(offsets) - 1), offsets[1:] - offsets[:-1])
            geometry = torch.load(os.environ.get("E070_GEOM", "/dev/shm/e058/geometry.pt"), map_location="cpu")["geometry"]
            if len(geometry) != int(offsets[-1]) or len(stored["slot"]) != len(offsets) - 1:
                raise SystemExit("E070 cache or geometry does not match the bank")
            self.apsi = {"z16": stored["z"], "slot": stored["slot"].to(DEV), "basis": stored["basis"].float().to(DEV),
                         "det_image": det_image.to(DEV), "geom": geometry.to(DEV), "grids": {}}  # fmt: skip
            print("E070 cache", tuple(stored["z"].shape), stored.get("basis_name"), "energy", round(float(stored["energy"]), 4), flush=True)
            del stored
        self.offsets = common["offsets"].long().to(DEV)
        self.image_row = {name: k for k, name in enumerate(common["image_ids"])}
        views = torch.load(str(VIEWS / "views.pt"), map_location="cpu")["vectors"]
        self.views = F.normalize(views.float(), dim=-1).to(DEV)
        self.text_map = json.loads((VIEWS / "index_unified.json").read_text())
        # E080-CF: Subject views of the user's verified role-exchanged sentences (context pairs, TRAIN only), encoded by
        # the same SGTS as the views (cf/views_cf.pt; checked against e041old: slot cosines 0.73 / 0.77 / 0.975). They are
        # appended to the view table; a query with a pair reads them under variant "cf" (training negatives, probe_text).
        self.cf_index = {}
        cf_dir = os.environ.get("E042_CF")
        if cf_dir:
            index = json.loads((Path(cf_dir) / "cf_index.json").read_text())
            self.cf_index = {s: e for s, e in index.items() if e["split"] == "train"}
            cf = torch.load(str(Path(cf_dir) / "views_cf.pt"), map_location="cpu")["vectors"]
            self.cf_base = len(self.views)
            self.views = torch.cat((self.views, F.normalize(cf.float(), dim=-1).to(DEV)))
            print("E080-CF: verified role-exchanged sentences (TRAIN):", len(self.cf_index), flush=True)
        self.runs = {s: [] for s in splits}
        for seed in SEEDS:
            stored = torch.load(str(BANK / f"bank-{seed}.pt"), map_location="cpu")
            weights = torch.load(
                str(CHECKPOINTS / f"seed-{seed}/best.pt"), map_location="cpu", weights_only=False
            )["identity"]
            ident = [
                F.normalize(F.linear(v.float(), weights[k].float()), dim=-1).half().to(DEV)
                for k, v in (("body", body), ("head", raw_head))
            ]
            for split in splits:
                self.runs[split].append(self.prepare(stored[split], ident))
                if self.maps_dir:  # pinned host copy; each batch moves its own rows to the GPU
                    folder = Path(self.maps_dir)
                    maps = torch.from_numpy(np.load(folder / f"maps-{split}-{seed}.npy"))
                    if maps.shape[0] != len(stored[split]["sample_ids"]):
                        raise SystemExit("E058 maps do not match the bank")
                    self.runs[split][-1]["maps"] = maps.pin_memory()
                    covered = torch.from_numpy(np.load(folder / f"covered-{split}-{seed}.npy"))
                    self.runs[split][-1]["map_covered"] = covered.to(DEV)
                    print(f"E058 maps {split} seed {seed}: {tuple(maps.shape)}, covered {float(covered.float().mean()):.4f}", flush=True)
                if split == "train" and self.ground is not None and list(stored[split]["sample_ids"]) != self.ground["sample_ids"]:
                    raise SystemExit("grounding supervision is not in the bank's TRAIN order")
            del stored
        del crop
        # E081: the bank's hard member sets (grounding v3) as an indicator over the reference image's detections
        if self.ground is not None and "train" in self.runs:
            rows, alive = self.ground["rows"], self.ground["alive"]
            for run in self.runs["train"]:
                refs, sub = run["refs"], run["subject"]
                eq = (rows[:, :, None] == refs[:, None, :]) & alive[:, :, None] & (refs >= 0)[:, None, :]
                run["v3_member"] = torch.stack([(eq & (sub == k)[:, None, :]).any(-1) for k in (0, 1)], 1)  # (Q, 2, W)
                found = eq.any(1) | (refs < 0)
                print(f"E081: bank members inside the reference detections {float(found.all(1).float().mean()):.4f} of queries", flush=True)

    def apsi_grid(self, grid):
        """z on a grid x grid token lattice (8: mean of 2 x 2 patches; linear, so = P^T of the pooled u) and token centres."""
        if grid not in self.apsi["grids"]:
            self.apsi["grids"].clear()  # one lattice on the GPU at a time (arms run one after another)
            torch.cuda.empty_cache()
            z = self.apsi["z16"]  # host copy
            if grid != 16:
                f = 16 // grid
                n, _, r = z.shape
                z = torch.cat([c.view(-1, grid, f, grid, f, r).float().mean((2, 4)).reshape(-1, grid * grid, r).half()
                               for c in z.split(2048)])  # fmt: skip
            z = z.to(DEV)
            centre = (torch.arange(grid, dtype=torch.float32, device=DEV) + 0.5) * (16 / grid)  # in 16-patch units
            xy = torch.stack((centre.repeat(grid), centre.repeat_interleave(grid)), -1)
            # query-independent per detection: relative-position bucket of every token and person-token affinity f . u_t
            geom, det_image, slot = self.apsi["geom"], self.apsi["det_image"], self.apsi["slot"]
            bucket = torch.zeros(len(geom), grid * grid, dtype=torch.uint8, device=DEV)
            affinity = torch.zeros(len(geom), grid * grid, dtype=torch.float16, device=DEV)
            for lo in range(0, len(geom), 32768):
                box = geom[lo : lo + 32768]
                cen = (box[:, :2] + box[:, 2:]) / 2
                half = ((box[:, 2:] - box[:, :2]) / 2).clamp_min(0.25)
                d = (xy[None] - cen[:, None]) / half[:, None]  # (n, P, 2) offset in half-box units
                r = d.abs().amax(-1)
                ring = torch.log2(r.clamp_min(1.0)).floor().clamp(0, 3).long()
                sector = ((torch.atan2(d[..., 1], d[..., 0]) + math.pi) * (4 / math.pi)).floor().long().clamp(0, 7)
                bucket[lo : lo + 32768] = torch.where(r <= 1, torch.zeros_like(ring), 1 + ring * 8 + sector).to(torch.uint8)
                own = slot[det_image[lo : lo + 32768]].clamp_min(0)
                fb = (self.body[lo : lo + 32768].float() @ self.apsi["basis"]).half()  # crops in the patch basis
                affinity[lo : lo + 32768] = torch.einsum("nr,npr->np", fb, z[own])
            inside = torch.zeros(len(geom), grid * grid, dtype=torch.bool, device=DEV)
            for lo in range(0, len(geom), 32768):
                box = geom[lo : lo + 32768]
                inside[lo : lo + 32768] = ((xy[None, :, 0] >= box[:, :1]) & (xy[None, :, 0] <= box[:, 2:3])
                                           & (xy[None, :, 1] >= box[:, 1:2]) & (xy[None, :, 1] <= box[:, 3:]))  # fmt: skip
            occupied = torch.zeros(len(self.offsets) - 1, grid * grid, device=DEV).index_add_(0, det_image, inside.float())
            others = (occupied[det_image] - inside.float()) > 0.5  # tokens inside another person's box of the same image
            self.apsi["grids"][grid] = (z, xy, bucket, affinity)
            self.apsi["masks"] = (inside, others)
        return self.apsi["grids"][grid]

    def prepare(self, raw, ident):
        run = {"ident": ident}
        run["base"] = raw["base"].float().to(DEV)
        run["cand"] = raw["cand"].long().to(DEV)
        count = raw["count"].long()
        run["image"] = torch.cat((raw["components"].float(), count.float().log1p()[..., None]), -1).to(DEV)
        for key in ("full", "total", "same", "tail_full", "tail_same"):
            if key in raw:
                run[key] = raw[key].to(DEV) if key in ("full", "total", "same") else raw[key]
        for key in ("cases", "albums", "sample_ids"):
            if key in raw:
                run[key] = raw[key]
        run["text"] = torch.tensor([self.text_map.get(s, -1) for s in raw["sample_ids"]], device=DEV)
        if self.cf_index:
            alt = [self.cf_base + self.cf_index[s]["cf"] if s in self.cf_index and self.text_map.get(s, -1) >= 0 else -1
                   for s in raw["sample_ids"]]  # fmt: skip
            alt = torch.tensor(alt, device=DEV)
            run["has_cf"] = alt >= 0
            run["text_cf"] = torch.where(run["has_cf"], alt, run["text"])
            run["cf_target"] = [self.cf_index[s]["target"] if s in self.cf_index else None for s in raw["sample_ids"]]
            print("E080-CF: queries with a verified pair", int(run["has_cf"].sum()), "of", len(alt), flush=True)
        tag = "_all" if "refs_all" in raw else ""  # banks before E040: the capped fields
        refs = raw[f"refs{tag}"].long()
        run["refs"] = refs.to(DEV)
        run["subject"] = raw[f"ref_subject{tag}"].long().to(DEV).masked_fill(refs.to(DEV) < 0, -1)
        run["ref_weight"] = raw[f"ref_weight{tag}"].float().to(DEV)
        run["two"] = (run["subject"] == 0).any(1) & (run["subject"] == 1).any(1)
        queries, m = count.shape
        flat = count.flatten()
        seg = torch.repeat_interleave(torch.arange(queries * m), flat)  # (q * m + c) of each person
        start = torch.cumsum(flat, 0) - flat
        position = torch.arange(len(seg)) - start[seg]
        run["rows"] = (common_offsets := self.offsets.cpu())[raw["cand"].long().flatten()][seg].add(position).int().to(DEV)
        run["seg"] = seg.int().to(DEV)
        run["position"] = position.short().to(DEV)
        run["seg_count"] = flat.short().to(DEV)
        per_query = count.sum(1)
        run["q_ptr"] = torch.cat((torch.zeros(1, dtype=torch.long), torch.cumsum(per_query, 0))).to(DEV)
        del common_offsets
        print(f"packed {len(seg)} candidate people for {queries} queries"
              f" (max {int(flat.max())} per image, max {int(refs.ge(0).sum(1).max())} members)", flush=True)
        return run


def rotation_in_segments(seg, position, counts, seed):
    """Index moving every person's condition evidence to another person of the same image."""
    n = counts.long()[seg.long()]
    g = torch.Generator(device=seg.device).manual_seed(seed)
    off = 1 + (torch.rand(len(seg), device=seg.device, generator=g) * (n - 1).clamp_min(1)).long().clamp_max((n - 2).clamp_min(0))
    moved = torch.where(n > 1, (position.long() + off) % n.clamp_min(1), position.long())
    return torch.arange(len(seg), device=seg.device) - position.long() + moved


class Scorer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.rank = arm.get("rank", 16)
        width, hidden = arm.get("width", 8), arm.get("hidden", 32)
        self.extra = list(arm.get("extra", ()))  # contextual cosines read beside the crop
        # E049: one channel reading a text-conditioned mixture over anchored supports
        self.supports = list(arm.get("supports", ()))
        # E053: one Text-Person Alignment shared by condition reading and grounding:
        #   m(t, j) = kappa cos(L t, V_b body_j + V_h head_j)   (the normalized form of the v3 selector)
        self.tpa = arm.get("tpa")
        residual = bool(self.tpa) and self.tpa.get("mode") == "residual"
        inputs = 3 + len(self.extra) + (1 if self.supports else 0) + (1 if self.tpa and not residual else 0)
        # E059 (from the grounding branch): exclusive competition between Subjects, and contrast within the image's people
        inputs += (2 if arm.get("exclusive") else 0) + (1 if arm.get("relative") else 0)
        self.phi = nn.Sequential(nn.Linear(inputs, 16), nn.GELU(), nn.Linear(16, width), nn.GELU())
        # E056: the condition reader in the grounding's form, with its own parameters:
        #   c_s(v, j) = cos(v, f_j^s) + g_s * 4 cos(L v, V_b f_j^body + V_h f_j^head),  g zero-initialized
        self.match = arm.get("match")
        if self.match is not None:
            r = self.match.get("rank", 16)
            self.m_L, self.m_Vb, self.m_Vh = (nn.Linear(768, r, bias=False) for _ in range(3))
            self.m_gain = nn.Parameter(torch.zeros(2))
        # E057: the same matcher on the whole candidate image (sentence vs global vector):
        #   sc = cos(u, g) [+ g_s * 4 cos(L_s u, V_s g)], z-scored over the query's Top-500;
        #   fusion "rho" (an input of rho), "linear" (+ b sc) or "gate" (+ (b + w.u) sc)
        self.scene = arm.get("scene")
        if self.scene:
            if self.scene.get("rank"):
                r = self.scene["rank"]
                self.s_L, self.s_V = (nn.Linear(768, r, bias=False) for _ in range(2))
                self.s_gain = nn.Parameter(torch.zeros(()))
            if self.scene["fusion"] in ("linear", "gate"):
                self.s_b = nn.Parameter(torch.zeros(()))
            if self.scene["fusion"] == "gate":
                self.s_w = nn.Parameter(torch.zeros(768))
        # E058: person-anchored attention over the whole image (box <-> image interaction), for person j and Subject k:
        #   a_p = softmax_p( -1/2 || (d_jp - mu_k) / sigma_k ||^2 + gamma_k s_kp ),  e_kj = sum_p a_p s_kp
        #   d_jp: patch p's offset from j's box centre in box units; s_kp = cos(v_k, u_p) (frozen, precomputed);
        #   mu_k, log sigma_k, gamma_k linear in the Subject view (text-conditioned extent, direction, content)
        self.bii = arm.get("bii")  # a dict, possibly empty ({} = the full model): test with "is not None"
        if self.bii is not None:
            self.b_mu = nn.Parameter(torch.zeros(768, 2))
            self.b_sigma = nn.Parameter(torch.zeros(768, 2))
            self.b_gamma = nn.Parameter(torch.zeros(768))
            self.b_sigma0 = nn.Parameter(torch.full((2,), math.log(self.bii.get("sigma", 0.5))))
            self.b_gamma0 = nn.Parameter(torch.tensor(self.bii.get("gamma0", -2.0)))
            if self.bii.get("fixed"):  # control: extent, direction and content weight not text-conditioned
                for p in (self.b_mu, self.b_sigma, self.b_gamma):
                    p.requires_grad_(False)
            if self.bii.get("iso"):  # control: no direction
                self.b_mu.requires_grad_(False)
            inputs += 1
            self.phi = nn.Sequential(nn.Linear(inputs, 16), nn.GELU(), nn.Linear(16, width), nn.GELU())
        # E061: person-conditioned context reader. The body reading of member r's Subject view v on person j becomes
        #   c_body = (1 - alpha_k) cos(v, f_j) + alpha_k sum_p a_p cos(v, u_p)   (= v . f~_j, f~_j context-enriched)
        #   a_p = softmax_p( geometry prior around j (mu_k, sigma_k) + gamma_k cos(v_k, u_p) + eta cos(f_j, u_p)
        #                    + (W^T (f_j * v_k)) . K u_p )      W zero-initialized: person x text x patch interaction
        self.pcr = arm.get("pcr")
        if self.pcr is not None:
            self.c_mu = nn.Parameter(torch.zeros(768, 2))
            self.c_sigma = nn.Parameter(torch.zeros(768, 2))
            self.c_gamma = nn.Parameter(torch.zeros(768))
            self.c_sigma0 = nn.Parameter(torch.full((2,), math.log(self.pcr.get("sigma", 0.5))))
            self.c_gamma0 = nn.Parameter(torch.tensor(0.5413))  # softplus = 1: the content terms start at SigLIP's temperature
            self.c_eta = nn.Parameter(torch.zeros(()))
            self.c_W = nn.Parameter(torch.zeros(768, self.pcr.get("rank", 32)))
            self.c_alpha = nn.Parameter(torch.zeros(768))
            self.c_alpha0 = nn.Parameter(torch.tensor(-3.0))
            if self.pcr.get("partner"):  # E065: a second spatial mode on the other Subject's person, located by identity
                self.c_beta = nn.Parameter(torch.zeros(768))
                self.c_beta0 = nn.Parameter(torch.tensor(-2.0))
                self.c_sigp = nn.Parameter(torch.tensor(math.log(0.75)))
            if self.pcr.get("noperson"):  # control: attention from geometry and text only
                self.c_eta.requires_grad_(False)
                self.c_W.requires_grad_(False)
        # E070/E071 APSI (Adaptive Person-Scene Interaction, APSI_DESIGN.md): person j's body condition evidence for
        # Subject view v becomes a softmax mixture over {j's own crop} U {every scene token t of j's image}:
        #   l_self = b0 + w0.v ;  l_t = beta(bucket(t | box_j), v) + T z_t . [gamma(v) P^T v + W^T unit(f_j * v) + eta P^T f_j]
        #   value: self = the G-core reader on the crop; token t = the same reader on u_t ~ P z_t
        # Starts at G-core (self ~0.9 of the mass; W, E, w0 zero); replaces the body channel, adds no channel.
        self.apsi = arm.get("apsi")
        if self.apsi is not None:
            R = self.apsi.get("R", 64)
            # inside the box + 4 log-rings x 8 directions; round 4 "types": x2 for tokens inside another person's box
            nb = 66 if self.apsi.get("types") else 33
            rq = self.apsi.get("rank_q", 16)
            self.a_W1 = nn.Parameter(torch.zeros(768, rq))  # (f_j * v) side, zero: starts at G-core
            self.a_W2 = nn.Parameter(torch.randn(R, rq) / R**0.5)  # token side
            self.a_eta = nn.Parameter(torch.zeros(()))
            self.a_E = nn.Parameter(torch.zeros(nb, 8))
            self.a_D = nn.Parameter(torch.randn(768, 8) / 8**0.5)
            self.a_e0 = nn.Parameter(torch.zeros(nb))
            self.a_gamma = nn.Parameter(torch.zeros(768))
            self.a_gamma0 = nn.Parameter(torch.tensor(-0.4328))  # softplus = 0.5
            self.a_w0 = nn.Parameter(torch.zeros(768))
            # E071 round 2: the reliance on the crop is a gate of its own, sigma(b0 + w0.v - kappa (lse - log P)), not the
            # self token's share of one joint softmax (round 1, "joint": sharper context logits pushed the crop out).
            # kappa = 1 is the joint softmax; kappa starts at 0 (gate decoupled from where the context looks).
            self.a_b0 = nn.Parameter(torch.tensor(math.log(9.0)))  # self ~0.9 at the start ("joint": calibrated in fit)
            self.a_kappa = nn.Parameter(torch.zeros(()))
            if self.apsi.get("kappa_fixed") is not None:  # round 6 control: no evidence-strength term in the gate
                with torch.no_grad():
                    self.a_kappa.fill_(float(self.apsi["kappa_fixed"]))
                self.a_kappa.requires_grad_(False)
            if self.apsi.get("local") is not None:  # E071 round 3: a locality prior over the relative-position buckets
                # (learned afterwards, not a limit): e0 = -c (ring + 1) outside the box, 0 inside
                with torch.no_grad():
                    ring = (torch.arange(32) // 8).float()
                    for base in range(0, nb, 33):
                        self.a_e0[base + 1 : base + 33] = -float(self.apsi["local"]) * (ring + 1)
            if self.apsi.get("notext"):  # round 4 option: where to look chosen by position and person only (no text match)
                with torch.no_grad():
                    self.a_gamma0.fill_(-20.0)
                self.a_gamma0.requires_grad_(False)
                self.a_gamma.requires_grad_(False)
            if self.apsi.get("mode") == "channel":  # round 4 option: the scene evidence as phi's own input, crop kept intact
                inputs += 1
                self.phi = nn.Sequential(nn.Linear(inputs, 16), nn.GELU(), nn.Linear(16, width), nn.GELU())
            if self.apsi.get("noperson"):  # control: context chosen by text and position only
                self.a_W1.requires_grad_(False)
                self.a_W2.requires_grad_(False)
                self.a_eta.requires_grad_(False)
            if self.apsi.get("noaff"):  # round 7: the learned person query W1 only, no crop-token appearance affinity
                self.a_eta.requires_grad_(False)
            if self.apsi.get("nopos"):  # control: no relative position
                for p in (self.a_E, self.a_D, self.a_e0):
                    p.requires_grad_(False)
        # E081 SSM (soft set membership): every detection i of the query's reference image is a member column of Subject k,
        # weighted by p_ik = softmax over {background, Subjects} of
        #   mu_ik = b [i in v3 set_k] + a cos(d_k, body_i) + c cos(d_k, head_i) + (L d_k) . (Vb body_i + Vh head_i)
        # (d_k the Subject's selection description; L zero-initialized). The candidate score is the p-weighted mean over
        # member columns: a singular Subject is a set of one, no branch. Mode "v3": the bank's hard sets through the same
        # path (parity); "gold": annotated sets where available (TRAIN diagnostic oracle, never a method).
        self.members = arm.get("members")
        if self.members is not None and self.members.get("mode", "soft") == "soft":
            r = self.members.get("rank", 16)
            self.mb_a, self.mb_c = nn.Parameter(torch.tensor(14.4)), nn.Parameter(torch.tensor(3.6))
            self.mb_v3, self.mb_beta = nn.Parameter(torch.tensor(0.0)), nn.Parameter(torch.tensor(0.0))
            self.mb_L = nn.Linear(768, r, bias=False)
            nn.init.zeros_(self.mb_L.weight)
            self.mb_Vb, self.mb_Vh = nn.Linear(768, r, bias=False), nn.Linear(768, r, bias=False)
            # E084: the Subject description's openness: a logit shift w_o.d_k for detections outside the v3 set (zero: SSM)
            self.mb_o = nn.Parameter(torch.zeros(768)) if self.members.get("open") else None
            if self.members.get("fixed"):  # control: the initial weights (v3 sets + calibrated cosine), not learned
                for p in (self.mb_a, self.mb_c, self.mb_v3, self.mb_beta, *self.mb_L.parameters()):
                    p.requires_grad_(False)
            self._mb_ready = False
        # E083 identity PRF: each reference identity vector e_r = unit(id_r + gamma sum_n softmax_n(tau cos(id_n, id_r)) id_n), n over the
        # people of the query's own Top-500 (no labels; Rocchio-style feedback). gamma = 0 at start (G-core); replaces cos_id, no channel.
        self.prf = arm.get("prf")
        if self.prf is not None:
            self.prf_gamma = nn.Parameter(torch.tensor(0.0))
            self.prf_tau = nn.Parameter(torch.tensor(math.log(math.expm1(self.prf.get("tau", 20.0)))))
            if self.prf.get("fixed_tau"):
                self.prf_tau.requires_grad_(False)
        # E088 RGS (binding-gated scene evidence): score += w * sigmoid(kappa * m + b) * sc, sc = cos(sentence, whole image)
        # z-scored in the query, m = binding margin: condition evidence on the person bound (soft, by identity) to each member
        # minus that on the image's other people, mean over members. w = 0 at start (APSI-np). "open": gate = 1 (additive control);
        # "shufgate": the margin of the query's next candidate (control: the gate's content).
        self.rgs = arm.get("rgs")
        if self.rgs is not None:
            self.rg_w = nn.Parameter(torch.zeros(()))
            self.rg_kappa = nn.Parameter(torch.tensor(1.0))
            self.rg_b = nn.Parameter(torch.zeros(()))
            self.rg_beta = nn.Parameter(torch.tensor(math.log(math.expm1(4.0))))
        # E082 CAI (condition-aware identity): identity = lam(v) cos_id(body) + (1 - lam(v)) cos_id(head), lam = sigmoid(b + w.v)
        # from the Subject view v (w at the reader's step, zero: starts at the fixed average). "const": b only (no text).
        self.cai = arm.get("cai")
        if self.cai is not None:
            self.id_w = nn.Parameter(torch.zeros(768))
            self.id_b = nn.Parameter(torch.zeros(()))
            if self.cai.get("const"):
                self.id_w.requires_grad_(False)
        scene_in = 1 if self.scene and self.scene["fusion"] == "rho" else 0
        self.rho = nn.Sequential(nn.Linear(2 * width + 5 + scene_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if self.tpa:
            r = self.tpa.get("rank", 48)
            self.tpa_L = nn.Linear(768, r, bias=False)
            self.tpa_Vb = nn.Linear(768, r, bias=False)
            self.tpa_Vh = nn.Linear(768, r, bias=False)
            self.tpa_kappa = nn.Parameter(torch.tensor(4.0))
            self.tpa_drop = nn.Dropout(0.15)
            if self.tpa.get("mode") == "residual":  # zero-initialized gains on the frozen body/head cosines
                self.res_gain = nn.Parameter(torch.zeros(2))
            # grounding head: its own linear read of the frozen cosines and a background logit
            self.g_a, self.g_c, self.g_beta = (nn.Parameter(torch.tensor(v)) for v in (14.4, 3.6, 1.8))
        if self.rank:
            self.text = nn.Parameter(torch.randn(768, self.rank) / self.rank**0.5)
            self.crop = nn.Parameter(torch.zeros(2, 768, self.rank))
            if self.supports:
                self.sup = nn.Parameter(torch.zeros(768, self.rank))
        if len(self.supports) > 1:  # support weights from the Subject view; start near the box
            self.mix = nn.Parameter(torch.zeros(768, len(self.supports)))
            self.mix_bias = nn.Parameter(torch.tensor([2.0] + [0.0] * (len(self.supports) - 1)))
        self.variant = None  # probes: "role" (other Subject's view), "cf" (role-swapped sentence)
        self.reader = None  # E044: learned attribution of the raw condition sentence to its Subjects
        if arm.get("learned_views"):
            from e044_text import TextReader

            self.reader = TextReader(DEV, arm.get("own_rank", 32))

    def features(self, data, run, pick, move_seed=None):
        """Packed pair evidence of the queries ``pick``.

        Returns x (N, R, 3), the local segment (b * m + c) of each person, the member mask
        (B, R) and the batch index of each person.
        """
        B, m = len(pick), run["base"].shape[1]
        lo, hi = run["q_ptr"][pick], run["q_ptr"][pick + 1]
        lengths = hi - lo
        within = torch.arange(int(lengths.sum()), device=DEV) - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
        index = torch.repeat_interleave(lo, lengths) + within
        rows = run["rows"][index].long()
        owner = torch.repeat_interleave(torch.arange(B, device=DEV), lengths)
        local = owner * m + (run["seg"][index].long() - pick[owner] * m)
        refs, subject = run["refs"][pick], run["subject"][pick]
        mweight = None
        if self.members is not None:
            refs, subject, mweight = self.member_table(data, run, pick)
        cap = self.arm.get("cap")
        if cap:  # the old caps (parity runs): most probable members only
            weight = run["ref_weight"][pick].masked_fill(refs < 0, -1)
            keep = weight.topk(min(cap["refs"], refs.shape[1]), dim=1).indices
            member = torch.zeros_like(refs, dtype=torch.bool).scatter_(1, keep, True) & (refs >= 0)
            refs, subject = refs.masked_fill(~member, -1), subject.masked_fill(~member, -1)
        R = max(1, int((refs >= 0).sum(1).max()))
        order = (refs < 0).float().argsort(dim=1, stable=True)[:, :R]
        refs, subject = refs.gather(1, order), subject.gather(1, order)
        self._member_w = None if mweight is None else mweight.gather(1, order)
        member = refs >= 0
        text = run["text_cf" if self.variant == "cf" and "text_cf" in run else "text"][pick]
        member = member & (text >= 0)[:, None]
        # flat list of the batch's members
        flat_b, flat_r = torch.nonzero(member, as_tuple=True)
        column = torch.full((B, R), 0, dtype=torch.long, device=DEV)
        column[flat_b, flat_r] = torch.arange(len(flat_b), device=DEV)
        ref_rows = refs[flat_b, flat_r].long()
        sub = subject[flat_b, flat_r]
        if self.variant == "role":  # each member reads the other Subject's view
            sub = torch.where(run["two"][pick][flat_b] & (sub <= 1), 1 - sub, sub)
        if self.reader is not None:  # online Subject views of the raw sentence (or its counterfactual)
            self.reader.ensure(id(run), run["sample_ids"])
            which = "cf" if self.variant == "cf" else "main"
            subject_views, _ = self.reader.views(id(run), pick, which)
            self._graded_queries = self.reader.st.data[id(run)][which]["label"][pick].any(-1).all(-1)
            view = subject_views[flat_b, sub.clamp(0, 1)]  # (T, 768)
        else:
            view = data.views[text[flat_b], sub]  # (T, 768)
        body_id, head_id = run["ident"]
        with torch.autocast("cuda", dtype=torch.float16):
            sim_b = body_id[rows] @ body_id[ref_rows].T
            sim_h = head_id[rows] @ head_id[ref_rows].T
        both = data.head_valid[rows][:, None] & data.head_valid[ref_rows][None]
        if self.prf is not None:  # E083: identity pseudo-relevance feedback within each query's own Top-500 people
            src = (flat_b + 1) % B if self.prf.get("shuffle") else flat_b  # control: feedback from the next query's people
            same_q = owner[:, None] == src[None, :]  # (N, T) person n belongs to member t's query
            tau = F.softplus(self.prf_tau)
            sims = []
            for ident, s_raw, ok in ((body_id, sim_b, None), (head_id, sim_h, data.head_valid)):
                mask = same_q if ok is None else same_q & ok[rows][:, None]
                a = torch.softmax((tau * s_raw.float()).masked_fill(~mask, float("-inf")), 0).nan_to_num(0.0)  # over n
                fb = a.T @ ident[rows].float()  # (T, D) feedback centroid of each member's best matches
                e = F.normalize(ident[ref_rows].float() + self.prf_gamma * fb, dim=-1)
                with torch.autocast("cuda", dtype=torch.float16):
                    sims.append(ident[rows] @ e.T.half())
            sim_b, sim_h = sims
        if self.cai is not None:  # E082: the Subject's condition decides how far body appearance is trusted for identity
            lam = torch.sigmoid(self.id_b + (0.0 if self.cai.get("const") else view.float() @ self.id_w))  # (T,), 0.5 at start
            sim = torch.where(both, lam[None] * sim_b.float() + (1 - lam[None]) * sim_h.float(), sim_b.float())
        else:
            sim = torch.where(both, (sim_b.float() + sim_h.float()) / 2, sim_b.float())  # (N, T)
        cond_rows = rows
        if move_seed is None and self.arm.get("always_move"):  # ablation: binding destroyed in training and test
            move_seed = 11
        if move_seed is not None:  # probe: condition evidence moved to another person
            local_seg = run["seg"][index]
            moved = rotation_in_segments(local_seg, run["position"][index], run["seg_count"], move_seed)
            cond_rows = rows[moved]
        cos = []
        body = data.context[self.arm["body"]] if self.arm.get("body", "crop") != "crop" else data.body
        # Learned views (E044) carry gradients only for two-Subject sentences: the frozen cosine
        # is computed without gradients everywhere and recomputed with gradients only on the
        # block (people of two-Subject queries x their members). Identical values, far less memory.
        if view.requires_grad:
            graded_q = self._graded_queries  # (B,) two-Subject sentences in the batch
            graded_rows = torch.nonzero(graded_q[owner]).flatten()
            graded_cols = torch.nonzero(graded_q[flat_b]).flatten()

        def frozen_cosine(vectors):
            with torch.autocast("cuda", dtype=torch.float16):
                with torch.no_grad():
                    c = (vectors[cond_rows] @ view.detach().T.half()).float()
                if view.requires_grad and len(graded_rows) and len(graded_cols):
                    block = (vectors[cond_rows[graded_rows]] @ view[graded_cols].T.half()).float()
                    c = c.index_put((graded_rows[:, None], graded_cols[None, :]), block)
            return c

        for k, crops in enumerate((body, data.head)):
            c = frozen_cosine(crops)
            if self.rank:
                with torch.autocast("cuda", dtype=torch.float16):
                    c = c + ((crops[cond_rows] @ self.crop[k]) @ (view @ self.text).T).float()
            cos.append(c)
        if self.pcr is not None:
            context = self.person_context(data, run, pick, index, local, owner, cond_rows, text, sub,
                                          sim=sim, column=column, subject=subject)  # (N, T)
            alpha = torch.sigmoid(view.float() @ self.c_alpha + self.c_alpha0)  # (T,) per member's Subject view
            covered = run["map_covered"][pick].flatten()[local][:, None]
            cos[0] = torch.where(covered, (1 - alpha)[None] * cos[0] + alpha[None] * context, cos[0])
        if self.apsi is not None:
            ctx, lse, covered, ent = self.apsi_context(data, run, pick, index, local, owner, cond_rows, text)  # (N, 2) each
            if getattr(self, "_calib", None) is not None:
                self._calib.append(lse[covered][:, 0])
            k = sub.clamp(0, 1)
            if self.apsi.get("noself"):  # control: the scene alone, the crop removed
                share = torch.zeros_like(cos[0])
            else:
                views2 = data.views[text.clamp_min(0)][:, :2].float()
                l_self = (views2 @ self.a_w0 + self.a_b0)[owner]  # (N, 2)
                if self.apsi.get("joint"):  # round 1: the self token's mass in one softmax with the scene tokens
                    share = torch.sigmoid(l_self - lse)[:, k]
                else:
                    tokens = math.log(data.apsi_grid(self.apsi.get("grid", 8))[0].shape[1])
                    share = torch.sigmoid(l_self - self.a_kappa * (lse - tokens))[:, k]  # (N, T)
            if getattr(self, "_diag", None) is not None:
                use = member[owner].float()  # (N, R); member columns of each person's own query
                qn = torch.zeros(B, device=DEV).index_add_(0, owner, use.sum(1)).clamp_min(1)
                per_q = lambda t: torch.zeros(B, device=DEV).index_add_(0, owner, (t.gather(1, column[owner]) * use).sum(1)) / qn  # noqa: E731
                own_m, oth_m = self._masses
                self._diag.append((pick.clone(), per_q(share), per_q(ent[:, k]), per_q(own_m[:, k]), per_q(oth_m[:, k])))
            if self.apsi.get("mode") == "channel":  # crop evidence unchanged; scene evidence read by phi beside it
                cos.append(torch.where(covered[:, None], ctx[:, k], cos[0]))
            else:
                mixed = share * cos[0] + (1 - share) * ctx[:, k]
                cos[0] = torch.where(covered[:, None], mixed, cos[0])
        if self.arm.get("exclusive"):
            # E059: the *other* Subject's condition on the same person (grounding's exclusive likelihood over
            # Subjects): a person who fits the other Subject's condition better is evidence against this one.
            two_b = run["two"][pick][flat_b] & (sub <= 1)
            view_o = data.views[text[flat_b], torch.where(two_b, 1 - sub, sub)]
            for k, crops in enumerate((body, data.head)):
                with torch.autocast("cuda", dtype=torch.float16):
                    c = (crops[cond_rows] @ view_o.T.half()).float()
                    if self.rank:
                        c = c + ((crops[cond_rows] @ self.crop[k]) @ (view_o @ self.text).T).float()
                cos.append(c * two_b[None, :].float())
        if self.arm.get("relative"):
            # E059: the condition on j minus its mean over the people of the same candidate image (grounding's
            # within-set contrast): does j fit the condition better than the others around it?
            c = cos[0].float().contiguous()
            total = torch.zeros(B * m, c.shape[1], device=DEV).index_add_(0, local, c)
            people = torch.bincount(local, minlength=B * m).clamp_min(1).float()[:, None]
            cos.append(c - (total / people)[local])
        if self.match is not None:  # E056: project the whole tables first (backward keeps (rows, r), not (N, 768))
            with torch.autocast("cuda", dtype=torch.float16):
                code = self.m_Vb(data.body) + self.m_Vh(data.head)
            code = F.normalize(code.float(), dim=-1)
            query = F.normalize(self.m_L(view.float()), dim=-1)
            m_cos = 4.0 * (code[cond_rows] @ query.T)
            cos[0] = cos[0] + self.m_gain[0] * m_cos
            cos[1] = cos[1] + self.m_gain[1] * m_cos
        for name in self.extra:  # frozen cosine of the Subject view with a contextual vector
            cos.append(frozen_cosine(data.context[name]))
        if self.tpa and self.tpa.get("mode") == "residual":
            # E053 TPA-res: the shared alignment (learned from person-level supervision only) as a
            # zero-initialized residual on the frozen cosines, like C-core's readers: c_k = cos_k + g_k m
            scale = self.tpa.get("ranking_grad_scale", 0.0)
            with torch.set_grad_enabled(torch.is_grad_enabled() and scale > 0):
                table = self.tpa_table(data)
                match = self.tpa_kappa * (table[cond_rows] @ self.tpa_text(view).T)
            if scale > 0 and match.requires_grad:  # joint: ranking moves the module at scale x its step
                match = scale * match + (1 - scale) * match.detach()
            cos[0] = cos[0] + self.res_gain[0] * match
            cos[1] = cos[1] + self.res_gain[1] * match
        elif self.tpa:  # E053: the shared alignment as the condition reader of each (member view, person)
            if self.tpa.get("ranking_grad", True):
                table = self.tpa_table(data)
                cos.append(self.tpa_kappa * (table[cond_rows] @ self.tpa_text(view).T))
            else:  # transfer: the module learns from grounding only; ranking reads it without updating it
                with torch.no_grad():
                    table = self.tpa_table(data)
                    cos.append(self.tpa_kappa * (table[cond_rows] @ self.tpa_text(view).T))
        if self.supports:  # E049: sum_m w_m(view) [cos(view, z_jm) + reader], z_jm anchored on j
            srows = cond_rows
            if self.arm.get("support_shuffle"):  # control: supports of another person of the image
                local_seg = run["seg"][index]
                srows = cond_rows[rotation_in_segments(local_seg, run["position"][index], run["seg_count"], 7)]
            weight = self.support_weights(view)  # (T, M)
            mixed = 0.0
            if self.rank:
                query = view @ self.text  # (T, rank)
            for k_sup, name in enumerate(self.supports):  # (not m: m is the number of candidates)
                vectors = data.supports[name]
                with torch.autocast("cuda", dtype=torch.float16):
                    with torch.no_grad():
                        c = (vectors[srows] @ view.detach().T.half()).float()
                    if self.rank:  # project the whole table first: backward keeps (rows, rank), not (N, 768)
                        c = c + ((vectors @ self.sup)[srows] @ query.T).float()
                mixed = mixed + weight[None, :, k_sup] * c
            if self.arm.get("support_relative"):  # keep only what is specific to the anchor person:
                # subtract the mean over the people of the same candidate image (shared scene cancels)
                mixed = mixed.float().contiguous()
                total = torch.zeros(B * m, mixed.shape[1], device=DEV).index_add_(0, local, mixed)
                people = torch.bincount(local, minlength=B * m).clamp_min(1).float()[:, None]
                mixed = mixed - (total / people)[local]
            cos.append(mixed)
        if self.bii is not None:
            cos.append(self.anchored_attention(data, run, pick, index, local, owner, cond_rows, text, sub, cos[0]))
        gather = column[owner]  # (N, R)
        x = torch.stack([v.gather(1, gather) for v in (sim, *cos)], -1)  # (N, R, 3 + extra)
        valid = member[owner]  # (N, R)
        alive = torch.ones(len(rows), dtype=torch.bool, device=DEV)
        if cap:  # the old target cap: the people most similar in identity to any member
            best = x[..., 0].masked_fill(~valid, -2.0).amax(1)
            key = local.double() * 4.0 - best.double()
            order = key.argsort(stable=True)
            ranked = torch.empty_like(order)
            ranked[order] = torch.arange(len(order), device=DEV)
            first = torch.zeros(B * m, dtype=torch.long, device=DEV).scatter_reduce_(
                0, local, ranked, "amin", include_self=False
            )
            alive = (ranked - first[local]) < cap["people"]
            valid = valid & alive[:, None]
        self._alive = alive
        if self.arm.get("centre", "none") == "query":  # E038: centring removed by default
            for k in range(1, x.shape[-1]):
                values = x[..., k].masked_fill(~valid, float("nan"))
                med = torch.stack([values[owner == b].nanmedian() if (owner == b).any() else values.new_zeros(()) for b in range(B)])
                x[..., k] = 30.0 * (x[..., k] - med.nan_to_num(0.0)[owner][:, None])
        return x * valid[..., None], local, member & True, owner

    def anchored_attention(self, data, run, pick, index, local, owner, cond_rows, text, sub, fallback):
        """E058 evidence (N, T): each person attends over every patch of its image, per Subject view."""
        B, m = len(pick), run["base"].shape[1]
        maps = run["maps"][pick.cpu()].to(DEV, non_blocking=True)  # (B, 2, m, P) fp16
        person = maps.permute(0, 2, 1, 3).reshape(B * m, 2, -1)[local]  # (N, 2, P)
        anchor = cond_rows
        if self.bii.get("shuffle"):  # control: anchored on another person of the same image (train and test)
            anchor = cond_rows[rotation_in_segments(run["seg"][index], run["position"][index], run["seg_count"], 7)]
        box = data.geom[anchor]  # (N, 4) patch units
        centre = (box[:, :2] + box[:, 2:]) / 2
        size = (box[:, 2:] - box[:, :2]).clamp_min(0.5)
        views = data.views[text.clamp_min(0)][:, :2].float()  # (B, 2, 768)
        mu = (views @ self.b_mu)[owner]  # (N, 2 Subjects, 2 axes)
        sigma = (views @ self.b_sigma + self.b_sigma0).exp()[owner]
        gamma = F.softplus(views @ self.b_gamma + self.b_gamma0)[owner]  # (N, 2)
        unanchored = bool(self.bii.get("global"))

        px, py = data.patch_xy[:, 0], data.patch_xy[:, 1]

        def attend(person, centre, size, mu, sigma, gamma):
            s = person.float()  # (n, 2, P)
            logit = gamma[..., None] * s
            if not unanchored:
                dx = (px[None] - centre[:, :1]) / size[:, :1]  # (n, P)
                dy = (py[None] - centre[:, 1:]) / size[:, 1:]
                zx = (dx[:, None] - mu[..., :1]) / sigma[..., :1]  # (n, 2, P)
                zy = (dy[:, None] - mu[..., 1:]) / sigma[..., 1:]
                logit = logit - 0.5 * (zx * zx + zy * zy)
            return (logit.softmax(-1) * s).sum(-1)  # (n, 2)

        parts = []
        for lo in range(0, len(person), 65536):  # chunks: the (n, 2, P) temporaries stay small
            args = [t[lo : lo + 65536] for t in (person, centre, size, mu, sigma, gamma)]
            if torch.is_grad_enabled():
                parts.append(torch.utils.checkpoint.checkpoint(attend, *args, use_reentrant=False))
            else:
                parts.append(attend(*args))
        e = torch.cat(parts)[:, sub.clamp(0, 1)]  # (N, T): the Subject of each member
        covered = run["map_covered"][pick].flatten()[local]  # (N,)
        return torch.where(covered[:, None], e, fallback)  # not covered: the box crop's own evidence

    def person_context(self, data, run, pick, index, local, owner, cond_rows, text, sub, sim=None, column=None, subject=None):
        """E061: sum_p a_p cos(v_k, u_p) for every person j (N) and member (T), attention conditioned on j's
        own visual feature, the Subject view and every patch of j's image."""
        B, m = len(pick), run["base"].shape[1]
        maps = run["maps"][pick.cpu()].to(DEV, non_blocking=True)
        person = maps.permute(0, 2, 1, 3).reshape(B * m, 2, -1)[local]  # (N, 2, P) cos(v_k, u_p)
        anchor = cond_rows
        if self.pcr.get("shuffle"):  # control: another person's box, feature and affinities (train and test)
            anchor = cond_rows[rotation_in_segments(run["seg"][index], run["position"][index], run["seg_count"], 7)]
        views = data.views[text.clamp_min(0)][:, :2].float()  # (B, 2, 768)
        mu, sigma = views @ self.c_mu, (views @ self.c_sigma + self.c_sigma0).exp()
        gamma = F.softplus(views @ self.c_gamma + self.c_gamma0)
        T = SIGLIP_TEMPERATURE  # E058-I: unscaled content terms (cos sd ~0.045) never moved the softmax
        P = data.pcr
        px, py = data.patch_xy[:, 0], data.patch_xy[:, 1]
        anchored = not self.pcr.get("unanchored")
        use_person = not self.pcr.get("noperson")
        N = len(person)
        other = partner = valid = None
        with torch.no_grad():
            box = data.geom[cond_rows]
            centre_all = (box[:, :2] + box[:, 2:]) / 2  # (N, 2) true positions of the people
            if self.pcr.get("mask_others"):  # E064 H2a: no attention on patches inside another person's box
                inside = ((px[None] >= box[:, :1]) & (px[None] <= box[:, 2:3]) & (py[None] >= box[:, 1:2]) & (py[None] <= box[:, 3:])).float()
                occupied = torch.zeros(B * m, inside.shape[1], device=DEV).index_add_(0, local, inside)
                other = (occupied[local] - inside) > 0.5  # (N, P)
            if self.pcr.get("partner"):
                # where is the other Subject's person in this candidate? soft argmax of identity to that Subject's members
                sim_r = sim.gather(1, column[owner])  # (N, R)
                subj_r = subject[owner]  # (N, R)
                partner = torch.zeros(N, 2, 2, device=DEV)
                for k in (0, 1):  # partner of view slot k: the people matching Subject 1 - k
                    score = 20.0 * sim_r.masked_fill(subj_r != 1 - k, -1e4).amax(1)  # (N,)
                    top = torch.full((B * m,), -1e9, device=DEV).scatter_reduce(0, local, score, "amax", include_self=True)
                    w = (score - top[local]).exp()
                    total = torch.zeros(B * m, device=DEV).index_add_(0, local, w).clamp_min(1e-9)
                    where = torch.zeros(B * m, 2, device=DEV).index_add_(0, local, w[:, None] * centre_all) / total[:, None]
                    partner[:, k] = where[local]
                if self.pcr.get("partner_shuffle"):  # control: the partner is a random other person of the image
                    moved = rotation_in_segments(run["seg"][index], run["position"][index], run["seg_count"], 13)
                    partner = centre_all[moved][:, None].expand(-1, 2, -1).contiguous()
                valid = run["two"][pick][owner]  # (N,) only two-Subject queries have another Subject
        if self.pcr.get("partner"):
            beta = torch.sigmoid(views @ self.c_beta + self.c_beta0)  # (B, 2)
            sig_p = self.c_sigp.exp()

        def attend(s16, rows, own, other_c, partner_c, valid_c):
            s = s16.float()  # (n, 2, P)
            logit = T * gamma[own][..., None] * s
            if anchored:
                box = data.geom[rows]
                centre, size = (box[:, :2] + box[:, 2:]) / 2, (box[:, 2:] - box[:, :2]).clamp_min(0.5)
                dx = (px[None] - centre[:, :1]) / size[:, :1]
                dy = (py[None] - centre[:, 1:]) / size[:, 1:]
                m_, s_ = mu[own], sigma[own]  # (n, 2, 2)
                zx = (dx[:, None] - m_[..., :1]) / s_[..., :1]
                zy = (dy[:, None] - m_[..., 1:]) / s_[..., 1:]
                prior = -0.5 * (zx * zx + zy * zy)  # (n, 2, P)
                if partner_c is not None:  # mixture prior: around j, and around the identity-located partner
                    qx = (px[None, None] - partner_c[..., :1]) / (sig_p * size[:, None, :1])
                    qy = (py[None, None] - partner_c[..., 1:]) / (sig_p * size[:, None, 1:])
                    b = beta[own]  # (n, 2)
                    mix = torch.logaddexp((1 - b).log()[..., None] + prior, b.log()[..., None] - 0.5 * (qx * qx + qy * qy))
                    prior = torch.where(valid_c[:, None, None], mix, prior)
                logit = logit + prior
            if other_c is not None:
                logit = logit.masked_fill(other_c[:, None], -1e4)
            if use_person:
                logit = logit + T * self.c_eta * P["affinity"][rows].float()[:, None]
                keys = P["keys"][P["slot"][P["det_image"][rows]].clamp_min(0)]  # (n, P, R) fp16
                agree = F.normalize(data.body[rows].float()[:, None] * views[own], dim=-1)  # (n, 2, 768): f_j * v_k, unit
                query = agree @ self.c_W  # (n, 2, R)
                logit = logit + T * torch.einsum("nkr,npr->nkp", query.half(), keys).float()
            return (logit.softmax(-1) * s).sum(-1)  # (n, 2)

        parts = []
        for lo in range(0, len(person), 16384):
            hi = lo + 16384
            args = (person[lo:hi], anchor[lo:hi], owner[lo:hi], None if other is None else other[lo:hi],
                    None if partner is None else partner[lo:hi], None if valid is None else valid[lo:hi])  # fmt: skip
            if torch.is_grad_enabled():
                parts.append(torch.utils.checkpoint.checkpoint(attend, *args, use_reentrant=False))
            else:
                parts.append(attend(*args))
        return torch.cat(parts)[:, sub.clamp(0, 1)]  # (N, T)

    def apsi_context(self, data, run, pick, index, local, owner, cond_rows, text):
        """APSI: per person j (N) and Subject slot k (2), the scene-token mixture value ctx and the token
        logsumexp lse (the self token's softmax mass is sigmoid(l_self - lse)); covered (N,) has a cache row.
        Cost: the text and value scores and the token keys are computed once per candidate image; per person only
        gathers and a rank-16 product (relative-position buckets and person-token affinities are precomputed)."""
        A = data.apsi
        Z, xy, bucket_tab, affinity_tab = data.apsi_grid(self.apsi.get("grid", 8))
        if Z.shape[-1] != self.a_W2.shape[0]:
            raise SystemExit("APSI rank R does not match the cache")
        Pb, T = A["basis"], SIGLIP_TEMPERATURE
        B, m = len(pick), run["base"].shape[1]
        views = data.views[text.clamp_min(0)][:, :2].float()  # (B, 2, 768)
        vt = views @ Pb  # (B, 2, R) Subject views in the patch basis
        gamma = F.softplus(views @ self.a_gamma + self.a_gamma0)  # (B, 2)
        value = vt
        if self.rank:  # the G-core reader on u_t ~ P z_t: z_t . [P^T v + (P^T B)(A^T v)]
            value = vt + (views @ self.text) @ (Pb.T @ self.crop[0]).T
        use_person, use_pos = not self.apsi.get("noperson"), not self.apsi.get("nopos")
        image = run["cand"][pick]  # (B, m) bank image rows
        if self.apsi.get("sshuf"):  # control: the scene tokens of the query's next Top-500 candidate (another image)
            image = image.roll(-1, 1)
        slot = A["slot"][image]
        covered = (slot >= 0).flatten()[local]
        Zi = Z[slot.clamp_min(0)]  # (B, m, P, R) fp16: one copy per candidate image, not per person
        vecs = torch.cat((T * gamma[..., None] * vt, value), 1).half()  # (B, 4, R)
        S = torch.einsum("bkr,bmpr->bmkp", vecs, Zi).reshape(B * m, 4, -1)  # (B m, 4, P)
        K = (Zi @ self.a_W2.half()).reshape(B * m, Zi.shape[2], -1) if use_person else None  # (B m, P, rq)
        beta = (self.a_e0 + (views @ self.a_D) @ self.a_E.T) if use_pos else None  # (B, 2, 33)
        frows = cond_rows
        if self.apsi.get("pshuf"):  # control: another person's feature in the logit (box and image kept)
            frows = cond_rows[rotation_in_segments(run["seg"][index], run["position"][index], run["seg_count"], 7)]
        sshuf = bool(self.apsi.get("sshuf"))
        query = None
        if use_person:  # unit(f_j * v_k) @ W1 = (f_j @ diag(v_k) W1) / sqrt(f_j^2 . v_k^2): one small matmul per query,
            # no (people, 2, 768) tensor; people are packed contiguously by query (owner ascending)
            counts = torch.bincount(owner, minlength=B).tolist()

            def person_query(W1):
                out, lo = [], 0
                for b, n in enumerate(counts):
                    if n:
                        f = data.body[frows[lo : lo + n]]  # (n, 768) fp16, unit
                        v = views[b]  # (2, 768)
                        M = (v[:, :, None] * W1[None]).permute(1, 0, 2).reshape(768, -1)  # (768, 2 rq)
                        num = (f @ M.half()).float().view(n, 2, -1)
                        den = ((f.float() ** 2) @ (v**2).T).clamp_min(1e-12).sqrt()  # (n, 2)
                        out.append(num / den[..., None])
                    lo += n
                return torch.cat(out)  # (N, 2, rq)

            if torch.is_grad_enabled():
                query = torch.utils.checkpoint.checkpoint(person_query, self.a_W1, use_reentrant=False)
            else:
                query = person_query(self.a_W1)

        diagnose = getattr(self, "_diag", None) is not None
        types, mask_others = bool(self.apsi.get("types")), bool(self.apsi.get("mask_others"))
        gate_text = self.apsi.get("gate") == "text"
        if types or mask_others or diagnose:
            data.apsi_grid(self.apsi.get("grid", 8))  # builds the masks with the lattice

        def attend(loc_c, frow_c, row_c, own_c, q):
            out = S[loc_c].float()  # (n, 4, P)
            logit, val = out[:, :2], out[:, 2:]
            pers = None
            if use_person:
                pers = T * torch.einsum("nkq,npq->nkp", q.half(), K[loc_c]).float()
                if sshuf:  # the person's affinity with the other image's tokens (sub-chunks: per-person token copies)
                    fz, Zf = (data.body[frow_c].float() @ Pb).half(), Zi.reshape(B * m, Zi.shape[2], -1)
                    aff = torch.cat([torch.einsum("nr,npr->np", fz[i : i + 8192], Zf[loc_c[i : i + 8192]])
                                     for i in range(0, len(loc_c), 8192)]).float()  # fmt: skip
                else:
                    aff = affinity_tab[frow_c].float()
                pers = pers + T * self.a_eta * aff[:, None]
            if use_pos:
                bk = bucket_tab[row_c].long()
                if types:  # the token's relation to j also says whether it lies on another person
                    bk = bk + 33 * data.apsi["masks"][1][row_c].long()
                logit = logit + beta[own_c].gather(2, bk[:, None].expand(-1, 2, -1))
            if mask_others:  # diagnostic control: no attention on other people's boxes
                logit = logit.masked_fill(data.apsi["masks"][1][row_c][:, None], -1e4)
            # round 6 "gate": "text": the gate reads the evidence strength of the text + position logits only; the
            # person terms still choose where to look (R5: person-appearance terms corrupt the gate's evidence signal)
            gate_lse = logit.logsumexp(-1) if gate_text else None
            if pers is not None:
                logit = logit + pers
            p_ = torch.softmax(logit, -1)
            ent = -(p_ * p_.clamp_min(1e-12).log()).sum(-1)
            if diagnose:  # attention mass on j's own box and on the other people of the image
                own_m, oth_m = (mask[row_c].float()[:, None] for mask in data.apsi["masks"])
                extra = ((p_ * own_m).sum(-1), (p_ * oth_m).sum(-1))
            else:
                extra = (torch.zeros_like(ent), torch.zeros_like(ent))
            lse_out = gate_lse if gate_text else logit.logsumexp(-1)
            return torch.stack(((p_ * val).sum(-1), lse_out, ent.detach(), *extra), -1)  # (n, 2, 5)

        step = 65536
        parts = []
        for lo in range(0, len(cond_rows), step):
            args = (local[lo : lo + step], frows[lo : lo + step], cond_rows[lo : lo + step], owner[lo : lo + step],
                    None if query is None else query[lo : lo + step])  # fmt: skip
            if torch.is_grad_enabled():
                parts.append(torch.utils.checkpoint.checkpoint(attend, *args, use_reentrant=False))
            else:
                parts.append(attend(*args))
        out = torch.cat(parts)
        self._masses = (out[..., 3], out[..., 4]) if diagnose else None
        return out[..., 0], out[..., 1], covered, out[..., 2]

    def tpa_table(self, data):
        """Unit visual codes of every detection (rows, r); the frozen tables are not copied."""
        with torch.autocast("cuda", dtype=torch.float16):
            code = self.tpa_Vb(data.body) + self.tpa_Vh(data.head)
        return F.normalize(code.float(), dim=-1)

    def tpa_text(self, text):
        return F.normalize(self.tpa_L(self.tpa_drop(text.float())), dim=-1)

    def ground_scores(self, data, table, pick):
        """Grounding logits s (B, 2, K) of TRAIN queries pick on their reference detections."""
        G = data.ground
        rows, desc = G["rows"][pick], G["desc"][pick]  # (B, K), (B, 2, 768)
        body, head = data.body[rows].float(), data.head[rows].float()
        cos_b = torch.einsum("bsd,bkd->bsk", desc.float(), body)
        cos_h = torch.einsum("bsd,bkd->bsk", desc.float(), head)
        match = torch.einsum("bsr,bkr->bsk", self.tpa_text(desc), table[rows])
        return self.g_a * cos_b + self.g_c * cos_h + self.tpa_kappa * match

    def ground_loss(self, data, pick):
        """Exclusive membership likelihood over {background, Subjects} per detection plus the
        within-set contrast (every member beats every non-member): E051-c's losses."""
        G = data.ground
        pick = pick[G["usable"][pick]]
        if len(pick) == 0:
            return torch.zeros((), device=DEV)
        s = self.ground_scores(data, self.tpa_table(data), pick)
        alive, subj, gold = G["alive"][pick], G["subjects"][pick], G["gold"][pick]
        logits = torch.cat((self.g_beta.expand(len(pick), 1, s.shape[2]), s), 1)
        logits = logits.masked_fill(~torch.cat((torch.ones_like(subj[:, :1]), subj), 1)[..., None], -1e4)
        target = torch.zeros(alive.shape, dtype=torch.long, device=DEV)
        for k in (1, 0):  # a detection in two Subjects keeps the first
            target = torch.where(gold[:, k], k + 1, target)
        ce = F.cross_entropy(logits, target, reduction="none")
        member = ((ce * alive).sum(1) / alive.sum(1).clamp_min(1)).mean()
        negative = s.masked_fill(gold | ~alive[:, None], -1e4).logsumexp(-1, keepdim=True)
        has_negative = (~gold & alive[:, None]).any(-1, keepdim=True)
        term = torch.where(gold & has_negative, -(s - torch.logaddexp(s, negative)), torch.zeros_like(s))
        per_subject = term.sum(-1) / gold.sum(-1).clamp_min(1)
        valid = subj & gold.any(-1)
        return member + (per_subject * valid).sum() / valid.sum().clamp_min(1)

    @torch.no_grad()
    def ground_accuracy(self, data, queries):
        """Held-out grounding of single-person Subjects: joint exclusive argmax over the parsed
        Subjects (distinct people). Returns per query the fraction right (NaN when none apply)."""
        G = data.ground
        out = torch.full((len(queries),), float("nan"), device=DEV)
        table = self.tpa_table(data)
        for start in range(0, len(queries), 128):
            pick = queries[start : start + 128]
            s = self.ground_scores(data, table, pick).float()
            alive, subj, gold = G["alive"][pick], G["subjects"][pick], G["gold"][pick]
            s = s.masked_fill(~alive[:, None], -1e9)
            two = subj[:, 1]
            choice = s.argmax(-1)  # (B, 2)
            pair = s[:, 0, :, None] + s[:, 1, None, :]
            K = s.shape[2]
            pair = pair.masked_fill(torch.eye(K, dtype=torch.bool, device=DEV)[None], -1e18)
            best = pair.flatten(1).argmax(-1)
            choice = torch.where(two[:, None], torch.stack((best // K, best % K), -1), choice)
            single = (gold.sum(-1) == 1) & subj & G["usable"][pick][:, None]
            right = gold.gather(2, choice[..., None]).squeeze(-1) & single
            n = single.sum(-1)
            out[start : start + len(pick)] = torch.where(n > 0, right.sum(-1).float() / n.clamp_min(1), torch.full_like(n, float("nan"), dtype=torch.float))
        return out

    def member_logits(self, data, run, pick):
        """E081: membership logits mu (B, 2, W) of every reference detection for each Subject (-inf where absent)."""
        G = data.ground
        rows, alive, subj, desc = G["rows"][pick], G["alive"][pick], G["subjects"][pick], G["desc"][pick].float()
        v3 = run["v3_member"][pick].float()
        body, head = data.body[rows].float(), data.head[rows].float()  # (B, W, 768)
        cos_b = torch.einsum("bkd,bwd->bkw", desc, body)
        cos_h = torch.einsum("bkd,bwd->bkw", desc, head)
        valid = subj[:, :, None] & alive[:, None, :]
        if not self._mb_ready:  # once, on the first (TRAIN) batch, no labels: v3 members start at p ~ 0.95, others ~ 0.02
            with torch.no_grad():
                raw = self.mb_a * cos_b + self.mb_c * cos_h
                on, off = valid & (v3 > 0.5), valid & (v3 < 0.5)
                m1 = raw[on].mean() if on.any() else raw[valid].mean()
                m0 = raw[off].mean() if off.any() else m1
                self.mb_beta.fill_(float(m0) + math.log(0.98 / 0.02))
                self.mb_v3.fill_(float(self.mb_beta) + math.log(0.95 / 0.05) - float(m1))
            self._mb_ready = True
        code = self.mb_Vb(body) + self.mb_Vh(head)  # (B, W, r)
        res = torch.einsum("bkr,bwr->bkw", self.mb_L(desc), code)
        mu = self.mb_v3 * v3 + self.mb_a * cos_b + self.mb_c * cos_h + res
        if self.mb_o is not None:  # E084: openness of the Subject's set beyond the v3 members, read from its description
            mu = mu + (1 - v3) * (desc @ self.mb_o)[:, :, None]
        return mu.masked_fill(~valid, float("-inf")), valid

    def member_table(self, data, run, pick):
        """E081: member columns (B, C): detection rows, Subject slot and weight; queries without descriptions (or
        outside the ground table) keep the bank's hard members with weight 1."""
        G = data.ground
        mode = self.members.get("mode", "soft")
        rows, alive, subj = G["rows"][pick], G["alive"][pick], G["subjects"][pick]
        B, W = rows.shape
        if mode == "soft":
            mu, valid = self.member_logits(data, run, pick)
            bg = self.mb_beta.expand(B, 1, W)
            p = torch.softmax(torch.cat((bg, mu), 1), 1)[:, 1:]  # (B, 2, W) exclusive over {background, Subjects}
            w = p * valid
            keep = valid & (w > self.members.get("floor", 0.05))  # sparsity constant (not tuned): columns below 5% are dropped
        else:
            v3 = run["v3_member"][pick]
            sets = v3
            if mode == "gold":
                usable = G["usable"][pick]
                sets = torch.where(usable[:, None, None], G["gold"][pick], v3)
            keep = sets & subj[:, :, None] & alive[:, None, :]
            w = keep.float()
        has = keep.flatten(1).any(1)  # a usable membership table (else the bank's members)
        c_refs = torch.where(keep, rows[:, None, :].expand(-1, 2, -1), torch.full_like(rows[:, None, :].expand(-1, 2, -1), -1))
        c_sub = torch.arange(2, device=DEV)[None, :, None].expand(B, 2, W).masked_fill(~keep, -1)
        c_refs, c_sub, w = c_refs.flatten(1), c_sub.flatten(1), w.flatten(1)
        bank_refs, bank_sub = run["refs"][pick], run["subject"][pick]
        width = max(c_refs.shape[1], bank_refs.shape[1])
        pad = lambda t, v: F.pad(t, (0, width - t.shape[1]), value=v)  # noqa: E731
        c_refs, c_sub, w, bank_refs, bank_sub = pad(c_refs, -1), pad(c_sub, -1), pad(w, 0.0), pad(bank_refs, -1), pad(bank_sub, -1)
        refs = torch.where(has[:, None], c_refs, bank_refs)
        subject = torch.where(has[:, None], c_sub, bank_sub.long())
        weight = torch.where(has[:, None], w, (bank_refs >= 0).float())
        return refs, subject, weight

    def member_loss(self, data, run, pick):
        """E081: exclusive membership CE over {background, Subjects} per reference detection on the annotated TRAIN
        queries of the batch (the fold's training queries only), mean per query."""
        G = data.ground
        pick = pick[G["usable"][pick]]
        if len(pick) == 0:
            return torch.zeros((), device=DEV)
        mu, valid = self.member_logits(data, run, pick)
        B, W = mu.shape[0], mu.shape[2]
        logits = torch.cat((self.mb_beta.expand(B, 1, W), mu.masked_fill(~valid, -1e4)), 1)
        gold = G["gold"][pick][:, :, :W]
        target = torch.zeros(B, W, dtype=torch.long, device=DEV)
        for k in (1, 0):  # a detection in two Subjects keeps the first
            target = torch.where(gold[:, k], k + 1, target)
        alive = G["alive"][pick]
        ce = F.cross_entropy(logits, target, reduction="none")
        return ((ce * alive).sum(1) / alive.sum(1).clamp_min(1)).mean()

    def support_weights(self, view):
        if len(self.supports) <= 1:
            return torch.ones(len(view), max(1, len(self.supports)), device=view.device)
        return (view.float() @ self.mix + self.mix_bias).softmax(-1)

    def forward(self, data, run, pick, stats, move_seed=None):
        B, m = len(pick), run["base"].shape[1]
        x, local, member, owner = self.features(data, run, pick, move_seed)
        x = (x - stats["pair"][0]) / stats["pair"][1]
        alive = self._alive
        valid = member[owner] & alive[:, None]
        e = self.phi(x) * valid[..., None]  # (N, R, W)
        total = torch.zeros(B * m, *e.shape[1:], device=DEV).index_add_(0, local, e)
        count = torch.bincount(local[alive], minlength=B * m).float()[:, None, None]
        e = e.masked_fill(~alive[:, None, None], float("-inf"))
        most = torch.full_like(total, float("-inf")).scatter_reduce_(0, local[:, None, None].expand_as(e), e, "amax", include_self=True)
        most = torch.where(torch.isinf(most), torch.zeros_like(most), most)  # candidate without people
        if self.arm.get("pool") == "mean":  # ablation: no max over the candidate's people (no "exists")
            most = torch.zeros_like(most)
        pooled = torch.cat((total / (count + 1), most), -1).view(B, m, -1, 2 * e.shape[-1])
        weight = member[:, None, :, None].float()
        if self._member_w is not None:  # E081: membership-weighted mean over the member columns
            weight = weight * self._member_w[:, None, :, None]
            z = (pooled * weight).sum(2) / weight.sum(2).clamp_min(1e-6)
        else:
            z = (pooled * weight).sum(2) / weight.sum(2).clamp_min(1)
        image = (run["image"][pick] - stats["image"][0]) / stats["image"][1]
        if self.arm.get("no_image"):
            image = torch.zeros_like(image)
        if self.rgs is not None:  # E088
            term = self.out(self.rho(torch.cat((z, image), -1)))[..., 0]
            sc = self.rgs_scene(data, run, pick)
            if self.rgs.get("open"):
                gate = torch.ones_like(sc)
            else:
                margin = self.binding_margin(x, local, valid, member, B, m)
                if self.rgs.get("shufgate"):
                    margin = margin.roll(1, 1)
                gate = torch.sigmoid(self.rg_kappa * margin + self.rg_b)
            self._rgs_gate = gate.detach()
            return term + self.rg_w * gate * sc
        if not self.scene:
            return self.out(self.rho(torch.cat((z, image), -1)))[..., 0]
        sc, sentence = self.scene_scores(data, run, pick)
        fusion = self.scene["fusion"]
        if fusion == "rho":
            return self.out(self.rho(torch.cat((z, image, sc[..., None]), -1)))[..., 0]
        term = self.out(self.rho(torch.cat((z, image), -1)))[..., 0]
        return term + self.scene_weight(sentence)[:, None] * sc

    def rgs_scene(self, data, run, pick):
        """E088: frozen cos(whole sentence, whole candidate image), z-scored over the query's Top-500 (0 without text)."""
        text = run["text"][pick]
        sentence = data.views[text.clamp_min(0), 2].float()
        raw = torch.einsum("bd,bmd->bm", sentence, data.globe[run["cand"][pick]].float())
        sc = (raw - raw.mean(1, keepdim=True)) / raw.std(1, keepdim=True).clamp_min(1e-4)
        return sc * (text >= 0)[:, None]

    def binding_margin(self, x, local, valid, member, B, m):
        """E088: per candidate (B, m), mean over members of [condition on the identity-bound person - mean condition on
        the image's other people]; soft binding w_j = softmax_j(beta * identity) within the image (standardized inputs)."""
        R = x.shape[1]
        beta = F.softplus(self.rg_beta)
        s = (beta * x[..., 0]).masked_fill(~valid, -1e4)
        c = 0.5 * (x[..., 1] + x[..., 2]) * valid
        idx = local[:, None].expand_as(s)
        top = torch.full((B * m, R), -1e4, device=DEV).scatter_reduce(0, idx, s, "amax", include_self=True)
        e = torch.exp(s - top[local]) * valid
        Z = torch.zeros(B * m, R, device=DEV).index_add(0, local, e)
        w = e / Z[local].clamp_min(1e-9)
        bound = torch.zeros(B * m, R, device=DEV).index_add(0, local, w * c)
        total = torch.zeros(B * m, R, device=DEV).index_add(0, local, c)
        n = torch.zeros(B * m, R, device=DEV).index_add(0, local, valid.float())
        other = torch.where(n > 1.5, (total - bound) / (n - 1).clamp_min(1), torch.zeros_like(total))  # no others: population mean 0
        margin = (bound - other).view(B, m, R)
        use = member[:, None, :].float()
        return (margin * use).sum(-1) / use.sum(-1).clamp_min(1)

    def scene_scores(self, data, run, pick):
        """sc (B, m): the sentence against each candidate's global vector, z-scored per query."""
        text = run["text"][pick]
        sentence = data.views[text.clamp_min(0), 2]  # (B, 768) whole condition sentence
        cand = run["cand"][pick]  # (B, m) image rows
        raw = torch.einsum("bd,bmd->bm", sentence.float(), data.globe[cand].float())
        if self.scene.get("rank"):
            with torch.autocast("cuda", dtype=torch.float16):
                code = self.s_V(data.globe)  # whole table first, then gather
            code = F.normalize(code.float(), dim=-1)[cand]  # (B, m, r)
            query = F.normalize(self.s_L(sentence.float()), dim=-1)
            raw = raw + self.s_gain * 4.0 * torch.einsum("br,bmr->bm", query, code)
        sc = (raw - raw.mean(1, keepdim=True)) / raw.std(1, keepdim=True).clamp_min(1e-4)
        return sc * (text >= 0)[:, None], sentence

    def scene_weight(self, sentence):
        """Per-query weight of the scene term: b (linear) or b + w.u (gate; u optionally another query's)."""
        if self.scene["fusion"] == "linear":
            return self.s_b.expand(len(sentence))
        u = sentence.roll(1, 0) if self.scene.get("shuffle") else sentence  # control: another query's text
        return self.s_b + u.float() @ self.s_w


def listwise(scores, full):
    most = int(full.sum(1).max())
    if most == 0:
        return scores.sum() * 0.0
    index = full.float().topk(most, dim=1).indices
    real = full.gather(1, index)
    positive = scores.gather(1, index)
    others = scores.masked_fill(full, float("-inf")).logsumexp(1, keepdim=True)
    per_list = (F.softplus(others - positive) * real).sum(1) / real.sum(1).clamp_min(1)
    return per_list[real.any(1) & ~full.all(1)].mean()


@torch.no_grad()
def moments(data, runs, pools, arm):
    keep_apsi = (arm.get("apsi") or {}).get("mode") == "channel"  # mixture mode starts at G-core's x; channel mode adds an input
    probe = Scorer({**{k: v for k, v in arm.items() if k != "apsi" or keep_apsi}, "rank": 0}).to(DEV)
    flat = torch.cat([r["image"][p].flatten(0, 1) for r, p in zip(runs, pools)])
    stats = {"image": (flat.mean(0), flat.std(0).clamp_min(1e-6))}
    total, square, count = 0.0, 0.0, 0.0
    for run, pool in zip(runs, pools):
        step = 64 // arm.get("micro", 1)  # E081: smaller batches when the member table is wide
        for start in range(0, min(len(pool), 1536), step):
            x, _, member, owner = probe.features(data, run, pool[start : start + step])
            rows = x[member[owner] & probe._alive[:, None]].double()
            total, square, count = total + rows.sum(0), square + (rows**2).sum(0), count + len(rows)
    mean = total / count
    std = (square / count - mean**2).clamp_min(0).sqrt().clamp_min(1e-6)
    stats["pair"] = (mean.float(), std.float())
    return stats


def fit(data, runs, masks, arm):
    torch.manual_seed(arm.get("seed", 0))
    pools = [m.nonzero().flatten() for m in masks]
    stats = moments(data, runs, pools, arm)
    model = Scorer(arm).to(DEV)
    if model.apsi is not None and model.apsi.get("joint") and not model.apsi.get("noself"):
        # APSI: the self token starts with ~0.9 of the softmax mass, b0 = log 9 + mean scene logsumexp (one TRAIN batch)
        model._calib = []
        with torch.no_grad():
            model.features(data, runs[0], pools[0][:BATCH])
            model.a_b0.fill_(math.log(9.0) + float(torch.cat(model._calib).mean()))
        model._calib = None
    # E056/E057: the learned projections of the matcher are readers (slow step); their gains are fast
    slow_gain = ("m_gain",) if (arm.get("match") or {}).get("slow_gain") else ()  # E059: the gain at the reader's step
    # E061: the person x text x patch interaction W is a learned bilinear reader too (sparse ranking supervision)
    slow_person = ("a_W1", "a_W2") if not (arm.get("apsi") or {}).get("fast_person") else ()  # round 4 option
    readers = lambda n: n in READOUTS or n in slow_gain or n in ("c_W", "id_w") or n in slow_person or n.startswith(("m_L.", "m_Vb.", "m_Vh.", "s_L.", "s_V.", "mb_L.", "mb_Vb.", "mb_Vh."))  # noqa: E731
    slow = [p for n, p in model.named_parameters() if readers(n)]
    own = [p for n, p in model.named_parameters() if n.startswith("reader.")]
    shared = [p for n, p in model.named_parameters() if n.startswith(("tpa_", "g_"))]
    fast = [p for n, p in model.named_parameters() if not readers(n) and not n.startswith(("reader.", "tpa_", "g_"))]
    rate = arm.get("lr", 3e-3)
    gate_names = ("mb_o", "id_w") if arm.get("gate_lr") else ()  # E084: 768-d text gates at their own step
    gates = [p for n, p in model.named_parameters() if n in gate_names]
    fast = [p for p in fast if all(p is not g for g in gates)]
    slow = [p for p in slow if all(p is not g for g in gates)]
    groups = [{"params": fast}, {"params": slow, "lr": arm.get("readout_lr", 3e-5)}]
    if gates:
        groups.append({"params": gates, "lr": arm["gate_lr"]})
    if own:
        groups.append({"params": own, "lr": arm.get("own_lr", 1e-3)})
    if shared:  # E053: the selector's recipe for the shared alignment
        groups.append({"params": shared, "lr": model.tpa.get("lr", 1e-3), "weight_decay": model.tpa.get("decay", 0.025)})
    optimizer = torch.optim.Adam(groups, lr=rate, weight_decay=arm.get("decay", 1e-3))
    for _ in range(arm.get("steps", 1000)):
        optimizer.zero_grad()
        for run, pool in zip(runs, pools):
            pick = pool[torch.randperm(len(pool), device=DEV)[:BATCH]]
            micro = arm.get("micro", 1)
            if micro > 1:  # E081: the same objective in micro-batches (gradient accumulation; each list weighted 1/#lists of the batch)
                full_all = run["full"][pick]
                n_lists = (full_all.any(1) & ~full_all.all(1)).sum().clamp_min(1)
                for part in pick.chunk(micro):
                    f = run["full"][part]
                    k = (f.any(1) & ~f.all(1)).sum()
                    if k > 0:
                        s = run["base"][part] + model(data, run, part, stats)
                        (arm.get("rank_weight", 1.0) * listwise(s, f) * (k / n_lists)).backward()
                if model.members is not None and model.members.get("ground") and run is runs[0]:
                    (model.members["ground"] * model.member_loss(data, run, pick)).backward()
                continue
            term = model(data, run, pick, stats)
            scores, full = run["base"][pick] + term, run["full"][pick]
            if arm.get("cf_text") and (model.reader is not None or "has_cf" in run):
                # TRAIN context pairs: a Full Positive scored under its role-swapped sentence
                # joins the list as a negative (weight w in the softmax denominator)
                has = model.reader.st.data[id(run)]["has_cf"][pick] if model.reader is not None else run["has_cf"][pick]
                negative = torch.full_like(scores, float("-inf"))
                if has.any():  # only queries with a verified pair have a counterfactual sentence
                    rows = torch.nonzero(has).flatten()
                    model.variant = "cf"
                    swapped = run["base"][pick[rows]] + model(data, run, pick[rows], stats)
                    model.variant = None
                    use = full[rows]
                    block = (swapped + math.log(arm["cf_text"])).masked_fill(~use, float("-inf"))
                    negative = negative.index_put((rows,), block)
                scores, full = torch.cat((scores, negative), 1), torch.cat((full, torch.zeros_like(full)), 1)
            loss = arm.get("rank_weight", 1.0) * listwise(scores, full)
            if model.tpa and model.tpa.get("ground", 0) and run is runs[0]:
                # E053: person-level supervision of the shared alignment (the fold's TRAIN queries only)
                loss = loss + model.tpa["ground"] * model.ground_loss(data, pick)
            if model.members is not None and model.members.get("ground") and run is runs[0]:
                # E081: annotated membership of the fold's TRAIN queries supervises the same membership logits
                loss = loss + model.members["ground"] * model.member_loss(data, run, pick)
            if arm.get("sel_sup") and model.reader is not None:
                # E045: the selection sentence's observed attribution supervises the same model
                loss = loss + arm["sel_sup"] * model.reader.selection_loss(id(run), pick)
            loss.backward()
        optimizer.step()
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise FloatingPointError(f"non-finite parameters: {bad}")
    return model.eval(), stats


@torch.no_grad()
def score(data, model, stats, run, variant=None, move_seed=None):
    model.variant = variant
    out = torch.zeros_like(run["base"])
    for start in range(0, len(out), 48):
        pick = torch.arange(start, min(start + 48, len(out)), device=DEV)
        out[pick] = model(data, run, pick, stats, None if move_seed is None else move_seed + start)
    model.variant = None
    return run["base"] + out


@torch.no_grad()
def score_rows(data, model, stats, run, rows, variant=None, move_seed=None):
    """Like score(), on the query indices `rows` only (fast_score: the held-out fold, not all of TRAIN).
    The probe's random relocation is seeded by each batch's first query index."""
    model.variant = variant
    out = run["base"][rows].clone()
    for start in range(0, len(rows), 48):
        pick = rows[start : start + 48]
        out[start : start + len(pick)] += model(data, run, pick, stats, None if move_seed is None else move_seed + int(pick[0]))
    model.variant = None
    return out


def train_metrics(run, scores):
    order = scores.argsort(dim=1, descending=True, stable=True)
    hit = run["full"].gather(1, order).double()
    rank = torch.arange(1, hit.shape[1] + 1, dtype=torch.double, device=hit.device)
    gain = (hit.cumsum(1) / rank * hit).sum(1)
    same = run["same"].gather(1, order).double()
    inside = same.cumsum(1).clamp_min(1)
    out = {
        "top_ap": gain / hit.sum(1).clamp_min(1),
        "full_ap": gain / run["total"].double().clamp_min(1),
        "same_id_ap": (hit.cumsum(1) / inside * hit).sum(1) / hit.sum(1).clamp_min(1),
        "id_r1": same[:, 0],
    }
    return {k: v.cpu().numpy() for k, v in out.items()}


def probe_metrics(run, bound, moved, swapped):
    """probe_bind: Full Positives (2+ people) whose score falls when the condition moves to
    another person; probe_role: two-Subject queries, falls when roles are swapped."""
    full = run["full"].bool()
    many = (torch.bincount(run["seg"].long(), minlength=full.numel()).view(full.shape) >= 2)

    def falls(other, use):
        hit = ((bound > other).float() + 0.5 * (bound == other).float()) * use
        n = use.sum(1)
        return torch.where(n > 0, hit.sum(1) / n.clamp_min(1), torch.full_like(n, float("nan")))

    bind = falls(moved, (full & many).float())
    role = falls(swapped, (full & run["two"][:, None]).float())
    role = torch.where(run["two"], role, torch.full_like(role, float("nan")))
    return {"probe_bind": bind.cpu().numpy(), "probe_role": role.cpu().numpy()}


_LAST = {}


def text_probe(data, run, bound, swapped):
    """Context pairs: the target scores higher under the query than under the role-swapped
    sentence (NaN where the query has no verified pair or the target is outside the Top-500)."""
    if "cf_target" in run:  # E080-CF: fixed views
        targets = run["cf_target"]
    else:
        from e044_text import static

        targets = static(DEV).data[id(run)]["cf_target"]
    out = np.full(len(bound), np.nan)
    cand = run["cand"].cpu()
    for q, target in enumerate(targets):
        if target is None or target not in data.image_row:
            continue
        where = torch.nonzero(cand[q] == data.image_row[target]).flatten()
        if len(where):
            a, b = float(bound[q, where[0]]), float(swapped[q, where[0]])
            out[q] = 1.0 if a > b else 0.5 if a == b else 0.0
    return out


def crossfit(data, arm, fold):
    runs = data.runs["train"]
    held = [r["base"].clone() for r in runs]
    moved = [r["base"].clone() for r in runs]
    swapped = [r["base"].clone() for r in runs]
    text_cf = [r["base"].clone() for r in runs]
    learned = bool(arm.get("learned_views")) or "text_cf" in runs[0]  # a role-exchanged sentence to probe with
    for k in range(FOLDS):
        keep = torch.tensor(fold != k, device=DEV)
        out = torch.tensor(fold == k, device=DEV)
        fold_start = time.time()
        model, stats = fit(data, runs, [keep, keep], arm)
        print(f"fold {k + 1}/{FOLDS} fitted in {time.time() - fold_start:.0f}s", flush=True)
        if model.reader is not None:
            _LAST["reader"] = model.reader  # the last fold's learned attribution, saved by main
        if model.supports or model.scene or model.match is not None or model.bii is not None or model.pcr is not None or model.apsi is not None:
            _LAST["scorer"] = model
        if model.tpa and data.ground is not None:
            if "ground" not in locals():
                ground = torch.full((len(fold),), float("nan"), device=DEV)
            held_q = torch.nonzero(out).flatten()
            model.eval()
            ground[held_q] = model.ground_accuracy(data, held_q)
        for j, run in enumerate(runs):
            if arm.get("fast_score"):  # E061: score only the held-out fold (5x fewer passes)
                rows = torch.nonzero(out).flatten()
                held[j][out] = score_rows(data, model, stats, run, rows)
                if arm.get("probes", True):
                    moved[j][out] = score_rows(data, model, stats, run, rows, move_seed=11)
                    swapped[j][out] = score_rows(data, model, stats, run, rows, variant="role")
                    if learned:
                        text_cf[j][out] = score_rows(data, model, stats, run, rows, variant="cf")
                continue
            held[j][out] = score(data, model, stats, run)[out]
            if arm.get("probes", True):
                moved[j][out] = score(data, model, stats, run, move_seed=11)[out]
                swapped[j][out] = score(data, model, stats, run, variant="role")[out]
                if learned:
                    text_cf[j][out] = score(data, model, stats, run, variant="cf")[out]
    if arm.get("dump"):  # E057-D2: keep the held-out scores (per D seed) for diagnostics
        torch.save([h.cpu() for h in held], Path(os.environ.get("E017_STORE", "/tmp")) / f"{arm['dump']}.held.pt")
        if arm.get("probes", True):  # E087: the probes' counterfactual scores too (binding effect sizes)
            for tag, scores in (("moved", moved), ("swapped", swapped)):
                torch.save([h.cpu() for h in scores], Path(os.environ.get("E017_STORE", "/tmp")) / f"{arm['dump']}.{tag}.pt")
    rows = [train_metrics(r, s) for r, s in zip(runs, held)]
    result = {k: np.mean([row[k] for row in rows], 0) for k in rows[0]}
    if "ground" in locals():
        result["probe_ground"] = ground.cpu().numpy()
    if arm.get("probes", True):
        probes = [probe_metrics(r, h, x, w) for r, h, x, w in zip(runs, held, moved, swapped)]
        if learned:
            for p, r, h, c in zip(probes, runs, held, text_cf):
                p["probe_text"] = text_probe(data, r, h, c)
        for key in probes[0]:
            result[key] = np.nanmean(np.stack([p[key] for p in probes]), 0)
    return result


def report(per_query, reference, cases, albums):
    row = {}
    probes = {k: v for k, v in per_query.items() if k.startswith("probe_")}
    plain = {k: v for k, v in per_query.items() if not k.startswith("probe_")}
    for key, value in probes.items():
        row[key] = round(100 * float(np.nanmean(value)), 2)
        for case in CASES:
            use = (cases == case) & ~np.isnan(value)
            if use.any():
                row[f"{key} {case}"] = round(100 * float(value[use].mean()), 2)
    for key in plain:
        row[key] = round(100 * float(plain[key].mean()), 3)
    for case in CASES:
        row[case] = round(100 * float(plain["full_ap"][cases == case].mean()), 3)
    row["macro"] = round(float(np.mean([row[c] for c in CASES])), 3)
    for name, other in reference.items():
        for key in ("full_ap", "same_id_ap", "id_r1"):
            if key in other:
                row[f"{key} vs {name}"] = paired_ci(plain[key] - other[key], albums)
        for case in CASES:
            use = cases == case
            row[f"{case} vs {name}"] = paired_ci((plain["full_ap"] - other["full_ap"])[use], albums[use])
        for key, value in probes.items():
            if key in other:
                for case in ("DUAL", "RELATIONAL", "INDIVIDUAL", "GROUP"):
                    sel = (cases == case) & ~np.isnan(value) & ~np.isnan(other[key])
                    if sel.sum() > 10:
                        row[f"{key} {case} vs {name}"] = paired_ci((value - other[key])[sel], albums[sel])
    return row


def val_read(data, spec, result, output):
    packs = [{k: r[k].cpu() if torch.is_tensor(r[k]) else r[k] for k in ("full", "same", "total", "tail_full", "tail_same")}
             for r in data.runs["val"]]  # fmt: skip
    cases = np.array(load_packs(str(MINE / "packs-unified"), "val")[0]["cases"])
    albums = np.array(load_packs(str(MINE / "packs-unified"), "val")[0]["albums"])
    plain = seed_mean(packs, [r["base"].cpu() for r in data.runs["val"]])
    result["canonical_val"] = {"S_D of this bank": summarize(plain, cases)}
    everything = [torch.ones(len(r["base"]), dtype=torch.bool, device=DEV) for r in data.runs["train"]]
    for name in spec.get("locked", ()):
        arm = spec["arms"][name]
        bound, moved, by_seed = [], [], []
        for seed in spec.get("fit_seeds", (0, 7, 21)):
            model, stats = fit(data, data.runs["train"], everything, {**arm, "seed": seed})
            scores = [score(data, model, stats, r).cpu() for r in data.runs["val"]]
            bound.append(seed_mean(packs, scores))
            by_seed.append(summarize(bound[-1], cases)["full_map"])
            moved.append(seed_mean(packs, [score(data, model, stats, r, move_seed=11).cpu() for r in data.runs["val"]]))
        mean_b = {k: np.mean([p[k] for p in bound], 0) for k in bound[0]}
        mean_m = {k: np.mean([p[k] for p in moved], 0) for k in moved[0]}
        entry = {"val_full_map_by_fit_seed": by_seed, "val": summarize(mean_b, cases),
                 "val, condition moved to another person": summarize(mean_m, cases),
                 "bound_minus_moved_full": paired_ci(mean_b["full_ap"] - mean_m["full_ap"], albums)}  # fmt: skip
        result["arms"][name]["canonical_val"] = entry
        np.savez(Path(os.environ.get("E017_STORE", "/tmp")) / f"VAL {name}.npz", **mean_b)
        print(name, "VAL", json.dumps(entry["val"]), flush=True)
        output.write_text(json.dumps(result, indent=1))


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    output = Path(sys.argv[2])
    read_val = "--val" in sys.argv
    data = Data(("train", "val") if read_val else ("train",))
    runs = data.runs["train"]
    cases, albums = np.array(runs[0]["cases"]), np.array(runs[0]["albums"])
    unique = sorted(set(albums.tolist()))
    fold = np.array([unique.index(a) % FOLDS for a in albums])
    store = Path(os.environ.get("E017_STORE", str(BANK / "per-query")))
    store.mkdir(parents=True, exist_ok=True)
    plain = [train_metrics(r, r["base"]) for r in runs]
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
            _LAST.clear()
            per_query = crossfit(data, arm, fold)
            np.savez(path, **per_query)
            if "reader" in _LAST:  # E044: keep the learned attribution and show it on a few sentences
              try:
                reader = _LAST["reader"]
                torch.save({k: v.detach().cpu() for k, v in reader.state_dict().items()}, store / f"{name}.reader.pt")
                run = runs[0]
                two = [q for q in range(len(cases)) if cases[q] in ("DUAL", "RELATIONAL")][:4]
                for q, tokens in zip(two, reader.describe(id(run), two)):
                    print("attribution", cases[q], " ".join(f"{t}[{a:.2f}|{b:.2f}]" for t, a, b in tokens), flush=True)
              except Exception as error:  # noqa: BLE001  (diagnostic only; results are already saved)
                print("warning: attribution diagnostic failed:", repr(error), flush=True)
            if "scorer" in _LAST and len(_LAST["scorer"].supports) > 1:  # E049: where does each case look?
                scorer, run = _LAST["scorer"], runs[0]
                with torch.no_grad():
                    text = run["text"]
                    w = scorer.support_weights(data.views[text.clamp_min(0), 0]).cpu().numpy()
                mix = {c: dict(zip(scorer.supports, np.round(w[(cases == c) & (text.cpu().numpy() >= 0)].mean(0), 3).tolist())) for c in CASES}
                print("support weights", json.dumps(mix), flush=True)
                np.save(store / f"{name}.support_weights.npy", w)
            if "scorer" in _LAST and (_LAST["scorer"].scene or _LAST["scorer"].match is not None or _LAST["scorer"].bii is not None or _LAST["scorer"].pcr is not None or _LAST["scorer"].apsi is not None):
                scorer, run = _LAST["scorer"], runs[0]
                learned = {n: [round(float(v), 4) for v in p.detach().flatten()] for n, p in scorer.named_parameters()
                           if n in ("m_gain", "s_gain", "s_b", "b_sigma0", "b_gamma0", "c_sigma0", "c_gamma0", "c_eta", "c_alpha0", "c_beta0", "c_sigp", "a_gamma0", "a_b0", "a_eta")}  # fmt: skip
                if scorer.scene and scorer.scene["fusion"] == "gate":
                    with torch.no_grad():
                        text = run["text"]
                        w = scorer.scene_weight(data.views[text.clamp_min(0), 2]).cpu().numpy()
                    alive = text.cpu().numpy() >= 0
                    learned["gate by case"] = {c: round(float(w[(cases == c) & alive].mean()), 4) for c in CASES}
                    np.save(store / f"{name}.gate.npy", w)
                if scorer.apsi is not None and not scorer.apsi.get("noself"):  # where does APSI lean: crop or scene?
                    scorer._diag = []
                    with torch.no_grad():
                        for s0 in range(0, len(cases), 48):
                            scorer.features(data, run, torch.arange(s0, min(s0 + 48, len(cases)), device=DEV))
                    diag = scorer._diag
                    share = torch.cat([d[1] for d in diag]).cpu().numpy()
                    ent = torch.cat([d[2] for d in diag]).cpu().numpy()
                    scorer._diag = None
                    alive = run["text"].cpu().numpy() >= 0
                    learned["self share by case"] = {c: round(float(share[(cases == c) & alive].mean()), 4) for c in CASES}
                    learned["scene entropy by case (nats; uniform = log P)"] = {c: round(float(ent[(cases == c) & alive].mean()), 3) for c in CASES}
                    learned["a_kappa"] = round(float(scorer.a_kappa.detach()), 4)
                    for slot_i, label in ((3, "mass on own box by case"), (4, "mass on other people by case")):
                        mass = torch.cat([d[slot_i] for d in diag]).cpu().numpy()
                        learned[label] = {c: round(float(mass[(cases == c) & alive].mean()), 4) for c in CASES}
                if scorer.apsi is not None:
                    torch.save({n: p.detach().cpu() for n, p in scorer.state_dict().items()}, store / f"{name}.scorer.pt")
                print("learned (last fold)", name, json.dumps(learned), flush=True)
            print(name, f"cross-fit in {time.time() - start:.0f}s", flush=True)
        reference = {"S_D": plain}
        for other in arm.get("against", ()):
            if (store / f"{other}.npz").exists():
                reference[other] = dict(np.load(store / f"{other}.npz"))
            else:  # a failed or missing reference arm must not lose this arm's result
                print(f"warning: reference {other} not found, comparison skipped", flush=True)
        row = report(per_query, reference, cases, albums)
        result["arms"][name] = {"arm": arm, "train_crossfit": row}
        print(name, json.dumps(row), flush=True)
        output.write_text(json.dumps(result, indent=1))
    if read_val:
        val_read(data, spec, result, output)


if __name__ == "__main__":
    main()
