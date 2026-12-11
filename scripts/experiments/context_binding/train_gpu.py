"""Fit and score the context energy on the assigned RTX 4060."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from model import MIRROR_DIM, ContextEnergy, Features, exchange, listwise, query_basis

COHORTS = ("train", "dev", "confirm", "extra")
SEEDS = (0, 21)
WIDTH = 24
MODELS = {
    "joint": {},
    "split": {},
    "no_role": {},
    "no_rewrite": {},
    "no_rank": {},
    "no_geometry": {"learned_geometry": False},
    "no_witness": {"witnesses": False},
    "no_pair": {"local_pair": False},
    "unbound": {"binding": False},
    "unary": {"learned_geometry": False, "local_pair": False, "witnesses": False},
    "no_selector_role": {},
    "roles": {},
    "mirrors": {"mirrored": True},
    "roles_mirrors": {"mirrored": True},
    "roles_verified_only": {"mirrored": True},
    "roles_without_scene_offset": {"mirrored": True},
}
TAGGED = {"roles", "roles_mirrors", "roles_verified_only", "roles_without_scene_offset"}


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def subselect(x, index):
    return {name: v[index] for name, v in x.items()}


class GPUData:
    def __init__(self, run, selector, *, tagged, mirrored, album_holdout=False):
        self.run = run
        self.general = run.parent / "rcr-context-general-20261207"
        self.plan = self.general / "plan"
        self.fit = read(self.plan / "trainlarge.pt")
        self.single = read(run / "single/single-train.pt")
        self.supervision = read(run / "supervision.pt")
        self.reviews = json.loads((run / "train-verified.json").read_text())
        suffix = "-album" if album_holdout else ""
        self.selector = read(run / f"ownership-{selector}{suffix}-0.pt")
        self.fold = read(run / "album-holdout.pt") if album_holdout else None
        pair_groups = len(self.fit["groups"])
        single_groups = len(self.single["groups"])
        self.pair_fit = (
            self.fold["pair_fit"]
            if self.fold
            else torch.ones(pair_groups, dtype=torch.bool)
        )
        self.single_fit = (
            self.fold["single_fit"]
            if self.fold
            else torch.ones(single_groups, dtype=torch.bool)
        )
        self.pair_fit_rows = self.pair_fit[self.fit["ints"][:, 0]]
        self.single_fit_rows = self.single_fit[self.single["ints"][:, 0]]
        items = json.loads((run / "augmented/plan/texts.json").read_text())
        assert self.selector["keys"] == [x["key"] for x in items]
        orientation = [1.0 if x["spans"][0][2] == 0 else -1.0 for x in items]
        self.orientation = torch.tensor(orientation, device="cuda")
        a = read(run.parent / "rcr-context-optim-20261207/views-768.pt")["vectors"]
        b = read(self.general / "people-views.pt")["vectors"]
        self.bank = F.normalize(
            torch.cat((a, b)).to("cuda", dtype=torch.float32), dim=-1
        )
        self.views = F.normalize(self.selector["vectors"].cuda().float(), dim=-1)
        self.single_text = F.normalize(
            read(run / "single/single-text-vectors.pt")["vectors"].cuda().float(),
            dim=-1,
        )
        self.lookup = {key: i for i, key in enumerate(self.selector["keys"])}
        self.role, self.mirrored = None, None
        if tagged:
            marker = read(run / "text-role.pt")
            assert marker["keys"] == self.selector["keys"]
            a, b = marker["ordered"].cuda().unbind(1)
            self.role = (a - b) / 2
        if mirrored:
            parent = run.parent / "rcr-context-optim-20261207"
            vectors = F.normalize(
                read(parent / "mirror-views.pt")["vectors"].cuda().float(), dim=-1
            )
            d = vectors[:, 0] - vectors[:, 1]
            mapping = read(run / "mirror-map.pt")
            mirrored_rows = mapping["row"]
            learn_from = mirrored_rows[
                self.fit["ints"][self.pair_fit_rows, 2:4].unique()
            ]
            learn_from = learn_from[(learn_from >= 0) & mapping["valid"][learn_from]]
            _, projection = query_basis(
                torch.cat((d[learn_from], -d[learn_from])), MIRROR_DIM
            )
            result = torch.zeros(len(self.bank), MIRROR_DIM, device="cuda")
            use = (mirrored_rows >= 0) & mapping["valid"][mirrored_rows]
            result[use.nonzero().flatten()] = (
                (d[mirrored_rows[use]]) @ projection
            ).clamp(-4, 4)
            self.mirrored = result

    def text_features(self, mu, basis):
        text_odd = None
        if self.role is not None:
            train = self.role[self.fit["ints"][self.pair_fit_rows, 1].unique()]
            _, code = query_basis(torch.cat((train, -train)), WIDTH)
            text_odd = (self.role @ code).clamp(-4, 4)
        return Features(
            self.views,
            self.orientation,
            self.bank,
            mu,
            basis,
            text_odd=text_odd,
            mirrored=self.mirrored,
        )

    def pair_pack(self, features, ints, geometry, first):
        x = []
        for j in range(0, len(ints), 512):
            idx = slice(j, j + 512)
            rows = ints[idx].cuda()
            pe = geometry["people"][idx].cuda()
            others = geometry["others"][idx].cuda()
            x.append(
                features.pair(
                    rows[:, first],
                    rows[:, first + 1 : first + 3],
                    rows[:, first + 3],
                    rows[:, first + 4],
                    pe,
                    others,
                )
            )
        return {name: torch.cat([v[name] for v in x]) for name in x[0]}

    def single_pack(self, features, ints, first):
        x = []
        for rows in ints.cuda().split(512):
            x.append(
                features.single(
                    self.single_text[rows[:, first]],
                    rows[:, first + 1],
                    rows[:, first + 2 : first + 8],
                    rows[:, first + 8 : first + 12],
                )
            )
        return {name: torch.cat([v[name] for v in x]) for name in x[0]}

    def training(self):
        p, s = self.fit["ints"], self.single["ints"]
        mu, basis = query_basis(
            torch.cat(
                (
                    self.views[p[self.pair_fit_rows, 1].unique(), -1],
                    self.single_text[s[self.single_fit_rows, 1].unique()],
                )
            ),
            WIDTH,
        )
        self.features = self.text_features(mu, basis)
        g = read(self.run / "geometry/fit.pt")
        fit = self.pair_pack(self.features, p, g, 1)
        single = self.single_pack(self.features, s, 1)
        x = {n: torch.cat((fit[n], single[n])) for n in fit}
        reviews = torch.tensor([r["index"] for r in self.reviews])
        pure = torch.tensor([r["pure"] for r in self.reviews])
        use = self.pair_fit_rows[reviews]
        binding = reviews[pure & use].cuda()
        rewrite = reviews[~pure & use].cuda()
        neg = p[rewrite.cpu()].clone()
        neg[:, 1] = torch.tensor(
            [
                self.lookup[r["key"]]
                for r, k in zip(self.reviews, use, strict=True)
                if not r["pure"] and k
            ]
        )
        rewrite_x = self.pair_pack(
            self.features,
            neg,
            {k: g[k][rewrite.cpu()] for k in ("people", "others")},
            1,
        )
        assert (p[reviews, -1] == 1).all()
        group = torch.cat((p[:, 0], len(self.fit["groups"]) + s[:, 0])).cuda()
        labels = torch.cat((p[:, -1], s[:, -1])).cuda().float()
        scoped = torch.cat(
            (self.supervision["pair_scope"], self.supervision["single_scope"])
        ).cuda()
        groups = len(self.fit["groups"]) + len(self.single["groups"])
        allow = torch.cat((self.pair_fit, self.single_fit))
        rows_of = [
            torch.where((group == i) & scoped)[0] for i in range(groups) if allow[i]
        ]
        assert all(len(i) for i in rows_of)
        count = torch.zeros(groups, device="cuda").index_add_(
            0, group, torch.ones_like(labels)
        )
        scene = x["scene"]
        avg = torch.zeros_like(count).index_add_(0, group, scene) / count
        sd = (
            torch.zeros_like(count).index_add_(0, group, (scene - avg[group]).square())
            / count
        ).sqrt()
        offset = (scene - avg[group]) / sd[group].clamp_min(1e-3)
        return x, rows_of, labels, group, offset, binding, rewrite, rewrite_x, mu, basis

    @torch.no_grad()
    def held_report(self, model, training):
        x, _, y, groups, _, _, _, _, _, _ = training
        even, odd = model(x)
        mask = torch.cat((self.fold["pair_held"], self.fold["single_held"]))
        records = self.fit["groups"] + self.single["groups"]
        components = self.supervision["pair_albums"] + self.supervision["single_albums"]
        scores = {
            "siglip_scene": x["scene"],
            "bound": even + odd,
            "unbound": even,
            "scene_plus_bound": x["scene"] * 10 + even + odd,
        }
        by_query = []
        for i in mask.nonzero().flatten().tolist():
            positives = y[groups == i].bool()
            row = {**records[i], "component": components[i], "n": len(positives)}
            for name, value in scores.items():
                ordered = positives[
                    value[groups == i].argsort(descending=True, stable=True)
                ]
                ranks = torch.arange(1, len(ordered) + 1, device="cuda")
                row[name] = float((ordered.cumsum(0) / ranks)[ordered].mean())
            by_query.append(row)
        pure = [
            r
            for r in self.reviews
            if r["pure"] and self.fold["pair_held"][self.fit["ints"][r["index"], 0]]
        ]
        margins = [
            {
                "sample_id": r["sample_id"],
                "case": r["case"],
                "component": r["component"],
                "margin": float(2 * odd[r["index"]]),
            }
            for r in pure
        ]
        return {
            "queries": by_query,
            "pure": margins,
            "fold_counts": self.fold["counts"],
        }

    def eval_features(self, name, seed, features):
        key = f"{name}-{seed}"
        pair = read(self.plan / f"cands-{key}.pt")["ints"]
        g = read(self.run / f"geometry/{key}.pt")
        xi = self.pair_pack(features, pair, g, 2)
        single = read(self.run / f"single/single-{key}.pt")["ints"]
        xs = self.single_pack(features, single, 2)
        caption = read(self.plan / f"pairs-{key}.pt")["ints"]
        dimensions = pair[:, :2].amax(0) + 1
        pos_index = torch.full(dimensions.tolist(), -1, dtype=torch.long)
        pos_index[pair[:, 0], pair[:, 1]] = torch.arange(len(pair))
        index = pos_index[caption[:, 0], caption[:, 1]]
        assert (index >= 0).all()
        row = torch.cat((caption[:, :2], caption[:, 3:8]), 1)
        xp = subselect(xi, index.cuda())
        xn = self.pair_pack(
            features, row, {k: g[k][index] for k in ("people", "others")}, 2
        )
        return pair[:, :2], single[:, :2], xi, xs, caption, xp, xn


def fit(data, mode, seed, steps):
    x, rows, labels, group, offset, binding, rewrite, neg, mu, basis = data
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ContextEnergy(WIDTH, **MODELS[mode]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.026, weight_decay=0.03)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    history = []
    for step in range(steps):
        gi = torch.randperm(len(rows), generator=generator)[:64].tolist()
        ix = torch.cat([rows[i] for i in gi])
        queries = group[ix].unique(return_inverse=True)[1]
        a, b = model(subselect(x, ix), split=mode == "split")
        rank_evidence = offset[ix] if mode != "roles_without_scene_offset" else 0.0
        if mode == "roles_verified_only":
            b = b.detach()
        ranking = listwise(rank_evidence + a + b, queries, labels[ix], len(gi))
        role_ids = binding[torch.randperm(len(binding), generator=generator)[:64]]
        _, role = model(subselect(x, role_ids))
        role_loss = F.softplus(-2 * role).mean()
        ip = torch.randperm(len(rewrite), generator=generator)[:64].cuda()
        pa, pb = model(subselect(x, rewrite[ip]))
        na, nb = model(subselect(neg, ip))
        cf_loss = F.softplus(na + nb - pa - pb).mean()
        loss = ranking if mode != "no_rank" else ranking * 0
        if mode not in ("no_role", "unbound"):
            loss = loss + 0.35 * role_loss
        if mode != "no_rewrite":
            loss = loss + 0.25 * cf_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 80 == 0 or step == steps - 1:
            history.append(
                {
                    "steps": step + 1,
                    "rank": float(ranking.detach()),
                    "bind": float(role_loss.detach()),
                    "rewrite": float(cf_loss.detach()),
                }
            )
    torch.cuda.synchronize()
    return {
        "mode": mode,
        "seed": seed,
        "steps": steps,
        "weights": model.state_dict(),
        "basis": basis,
        "mu": mu,
        "losses": history,
        "fit_seconds": time.perf_counter() - start,
        "train_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def predictions(model, e):
    q, qs, xi, xs, captions, pos, neg = e

    def energy(x):
        a, b = model(x)
        return torch.stack((a, b), dim=-1)

    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(12):
        pair_h, single_h = energy(xi), energy(xs)
    torch.cuda.synchronize()
    infer = (time.perf_counter() - start) / 12
    valid = torch.arange(min(2048, len(q)), device="cuda")
    xx = subselect(xi, valid)
    hf = energy(xx)
    swapped = exchange(xx)
    renamed = {
        **swapped,
        "z_odd": -swapped["z_odd"],
        "unary_odd": xx["unary_odd"],
        "intersection_odd": xx["intersection_odd"],
    }
    no_visual = {
        k: torch.zeros_like(v) if k not in ("z", "z_odd") else v for k, v in xx.items()
    }
    error = {
        "role_renaming": float((energy(renamed) - hf).abs().max()),
        "assignment_swap": float(
            (energy(swapped) - hf * hf.new_tensor([1.0, -1.0])).abs().max()
        ),
        "visual_null": float(energy(no_visual).abs().max()),
    }
    correct, changed = energy(pos), energy(neg)
    return {
        "pair_rows": q,
        "single_rows": qs,
        "pair": pair_h.cpu(),
        "single": single_h.cpu(),
        "pair_checks": captions,
        "positive": correct.cpu(),
        "negative": changed.cpu(),
        "inference_seconds": infer,
        "inference_rows": len(q) + len(qs),
        "controls": error,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--arms", nargs="+", choices=tuple(MODELS), default=["joint"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--cohorts", nargs="+", choices=COHORTS, default=["train", "dev"])
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--tag", default="screen")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--album-holdout", action="store_true")
    cfg = p.parse_args()
    torch.set_num_threads(4)
    # Small inputs and a fixed seed make full fp32 inexpensive on this GPU.
    torch.backends.cuda.matmul.allow_tf32 = False
    out = cfg.run / cfg.tag
    out.mkdir(exist_ok=True)
    cache = {}
    for arm in cfg.arms:
        selector = "semantic" if arm == "no_selector_role" else "verified"
        tagged, mirrored = arm in TAGGED, MODELS[arm].get("mirrored", False)
        key_features = selector, tagged, mirrored
        if key_features not in cache:
            data = GPUData(
                cfg.run,
                selector,
                tagged=tagged,
                mirrored=mirrored,
                album_holdout=cfg.album_holdout,
            )
            training = None if cfg.predict_only else data.training()
            cache[key_features] = data, training, {}
        data, training, features_by_cohort = cache[key_features]
        for seed in cfg.seeds:
            ckpt = out / f"{arm}-{seed}.pt"
            state = (
                read(ckpt) if cfg.predict_only else fit(training, arm, seed, cfg.steps)
            )
            if not cfg.predict_only:
                state.update(
                    selector=selector,
                    device=torch.cuda.get_device_name(),
                    torch=torch.__version__.__str__(),
                )
                torch.save(state, ckpt)
            reader = ContextEnergy(WIDTH, **MODELS[arm]).cuda().eval()
            reader.load_state_dict(state["weights"])
            if cfg.album_holdout:
                item = data.held_report(reader, training)
                (out / f"{arm}-{seed}-held.json").write_text(
                    json.dumps(item, indent=2) + "\n"
                )
                print(arm, seed, len(item["queries"]), len(item["pure"]), flush=True)
                continue
            oracle = data.text_features(state["mu"].cuda(), state["basis"].cuda())
            for name in cfg.cohorts:
                for baseline_seed in SEEDS:
                    key = f"{name}-{baseline_seed}"
                    if key not in features_by_cohort:
                        features_by_cohort[key] = data.eval_features(
                            name, baseline_seed, oracle
                        )
                    pred = predictions(reader, features_by_cohort[key])
                    torch.save(pred, out / f"{arm}-{seed}-{key}.pt")
            print(
                arm,
                seed,
                state["parameters"],
                round(state["fit_seconds"], 3),
                state["losses"][-1],
                flush=True,
            )


if __name__ == "__main__":
    main()
