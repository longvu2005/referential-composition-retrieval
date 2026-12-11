"""Unified evidence packs: one parser-free feature set for every cohort.

Features come only from the frozen D components and the Subject-view set
reader, identically for INDIVIDUAL, GROUP, DUAL and RELATIONAL:
  identity  z_coarse, coverage, z_match, matched, minimum, people
  caption   z_caption
  context   ctx_arg = (H - median_q H_unbound) / tau with H = k_b sum_s e_s +
            k_g scene (e_s is the bound reading, or the every-person reading
            when the Subject has no assigned person), ctx_support, ctx_complete,
            pair_query, weak, strong, head, view_scene
Base scores: ``base_d`` = S_D and ``base_ctx`` = S_D + lambda tanh(ctx_arg) with
the locked Single lambda and tau for every case. Evaluation cohorts also carry
the locked D+A4+Single score as the reference.

Cohort "trainfull" is the frozen D pipeline on all 4,893 TRAIN queries with
annotated reference membership; it has no ranking tail, only Top-500 labels.

Usage: python -m scripts.experiments.sigir.unified_pack <trainfull|train|dev|val> ...
"""

import sys

import numpy as np
import torch

from rcr.common.data import split_samples
from scripts.experiments.context_reasoner.diagnose import album_components, label_sets
from scripts.experiments.sigir.base import (
    OUT,
    SEEDS,
    pilot_runs,
    single_recipe,
    val_data,
    val_runs,
)
from scripts.experiments.sigir.setread import Bank, Texts, read

# TRAIN pipeline runs: annotated membership (full gallery, three gallery parts)
# and predicted grounding on three gallery parts.
STEMS = {"trainfull": "train", "traing3": "train-g3", "trainpg3": "train-pg3"}
NAMES = (
    "z_coarse",
    "z_caption",
    "coverage",
    "z_match",
    "matched",
    "minimum",
    "people",
    "ctx_arg",
    "ctx_support",
    "ctx_complete",
    "pair_query",
    "weak",
    "strong",
    "head",
    "view_scene",
    "head_weak",
    "head_strong",
    "role_contrast",
    "head_role_contrast",
    "binding_contrast",
    "scene_centred",
    "a4_readout",
    "confidence",
)


class TrainFull:
    """Frozen D outputs on canonical TRAIN with labels of the Top-500."""

    name = "trainfull"

    def __init__(self, seed, stem="train"):
        self.seed = seed
        path = OUT / f"trainfull/{stem}-{seed}.pt"
        self.output = out = torch.load(path, weights_only=False)
        data = val_data()
        labels = {s["sample_id"]: s for s in split_samples(data, "train")}
        self.samples = [labels[q] for q in out["sample_ids"]]
        self.cases = np.array([s["case_type"] for s in self.samples])
        self.albums = album_components(self.samples)
        full, same = label_sets(data, out, self.samples)
        top = out["coarse_topm"].long()
        self.full = torch.stack(
            [
                torch.isin(t, torch.tensor(sorted(f)))
                for t, f in zip(top, full, strict=True)
            ]
        )
        self.same = torch.stack(
            [
                torch.isin(t, torch.tensor(sorted(s)))
                for t, s in zip(top, same, strict=True)
            ]
        )
        self.total = torch.tensor([len(f) for f in full]).float()


def features(out, sets, subjects):
    recipe = single_recipe()
    scale = recipe["body_weight"] / recipe["tau"]
    comp, has = out["components"], sets["has"]
    pair = torch.tensor([n == 2 for n in subjects])[:, None]
    known = sets["known"][:, None]
    slots = torch.tensor(subjects).clamp(1, 2)[:, None, None]
    real = torch.arange(2)[None, None] < slots  # Subject slots that exist
    e = torch.where(has, sets["bound"], sets["every"]) * real
    rest = torch.where(has, sets["rest"], sets["every"]) * real
    scene = recipe["scene_weight"] * sets["scene"]
    h = recipe["body_weight"] * e.sum(-1) + scene
    unbound = recipe["body_weight"] * rest.sum(-1) + scene
    support = has.any(-1) & known
    centre = (
        unbound.masked_fill(~support, float("nan")).nanmedian(1).values.nan_to_num(0)
    )
    arg = ((h - centre[:, None]) / recipe["tau"]) * known
    complete = (has | ~real).all(-1) & known
    per = sets["rest"].masked_fill(~has, float("nan")).nanmedian(1).values.nan_to_num(0)
    centred = scale * (e - per[:, None]) * real
    weak = torch.where(pair, centred.amin(-1), centred[..., 0]) * known
    strong = torch.where(pair, centred.amax(-1), centred[..., 0]) * known
    e_head = torch.where(has, sets["bound_head"], sets["every_head"]) * real
    per_head = (
        sets["rest_head"]
        .masked_fill(~has, float("nan"))
        .nanmedian(1)
        .values.nan_to_num(0)
    )
    head = scale * ((e_head - per_head[:, None]) * real).sum(-1) * known
    view = sets["scene_view"] * real
    view_scene = scale * (view - view.median(1).values[:, None]).sum(-1) * known
    centred_head = scale * (e_head - per_head[:, None]) * real
    head_weak = torch.where(pair, centred_head.amin(-1), centred_head[..., 0]) * known
    head_strong = torch.where(pair, centred_head.amax(-1), centred_head[..., 0]) * known
    both = has.all(-1) & pair & known
    role = scale * (sets["bound"] - sets["cross"]).sum(-1) * both
    head_role = scale * (sets["bound_head"] - sets["cross_head"]).sum(-1) * both
    binding = scale * ((sets["bound"] - sets["every"]) * has * real).sum(-1) * known
    scene_c = (scene - scene.median(1).values[:, None]) / recipe["tau"] * known
    zero = torch.zeros_like(arg)
    a4 = out["context_readout"].float() if "context_readout" in out else zero
    confidence = out["confidence"].float() if "confidence" in out else zero
    rows = (
        comp[..., 0],
        comp[..., 1],
        comp[..., 2],
        comp[..., 3],
        out["matched_identity"],
        out["minimum_similarity"].clamp(-1, 1),
        sets["people"].float().log1p(),
        arg,
        support.float(),
        complete.float(),
        pair.expand_as(arg).float(),
        weak,
        strong,
        head,
        view_scene,
        head_weak,
        head_strong,
        role,
        head_role,
        binding,
        scene_c,
        a4,
        confidence,
    )
    x = torch.stack(rows, -1).float()
    base_d = out["base_scores"].float()
    return x, base_d, base_d + recipe["lambda"] * torch.tanh(arg)


def main():
    texts = Texts()
    (OUT / "packs-v3").mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        if name in STEMS:
            stem = STEMS[name]
            runs = [TrainFull(seed, stem) for seed in SEEDS]
        else:
            runs = val_runs(False) if name == "val" else pilot_runs(name, False)
        for run in runs:
            sets = read(run, texts, Bank(run))
            subjects = [len(s["subjects"]) for s in run.samples]
            x, base_d, base_ctx = features(run.output, sets, subjects)
            pack = {
                "names": list(NAMES),
                "x": x.half(),
                "base_d": base_d,
                "base_ctx": base_ctx,
                "full": run.full,
                "same": run.same,
                "total": run.total.float(),
                "cases": run.cases.tolist(),
                "albums": run.albums.tolist(),
            }
            if name not in STEMS:
                pack.update(
                    base_locked=run.research_base.float(),
                    tail_full=run.tail_full,
                    tail_same=run.tail_same,
                )
            torch.save(pack, OUT / f"packs-v3/{name}-{run.seed}.pt")
            print(
                name,
                run.seed,
                tuple(x.shape),
                "known",
                int(sets["known"].sum()),
                "positives in Top-500",
                int(run.full.sum()),
                "of",
                int(run.total.sum()),
                flush=True,
            )


if __name__ == "__main__":
    main()
