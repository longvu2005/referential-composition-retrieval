"""Unified reasoner on all four cases, against the locked D+A4 baseline.

Two-Subject queries (RELATIONAL, DUAL): ``pair`` selects the context H:
  "a4"    keep the locked A4 H (baseline for these queries)
  "none"  no context (H = 0)
  "s3h"   locked parser-based recipe of the previous campaign (reference)
  "sgts"  Subject-view head; ``mix`` is "total" (standardize the summed evidence),
          "raw" (summed evidence as is) or [a, d, u] for
          a*sigma*z(appearance) + d*directed + u*undirected. ``scale`` multiplies
          H, ``pair_weight`` replaces the locked 1.44 and ``ungated`` drops the
          confidence gate of the context term (search_pair)
Single-Subject queries (INDIVIDUAL, GROUP): ``single`` names the bound head and
adds lambda * g * tanh((H_bound - median_q H_unbound)/sigma). ``gate`` enables
the TRAIN-calibrated identity gate g; ``binding`` "any" replaces the bound
members by the best-matching person of the image (control without binding) and
"scene" reads only the whole image. ``tau`` replaces sigma by a TRAIN-calibrated
scale (search_single).

Usage: python -m scripts.experiments.context_general.evaluate_all <configs.json> <name>
"""

import json
import sys

import torch

from rcr.proposed.ranking import rerank_topm
from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.heads import Evidence, load_head
from scripts.experiments.context_general.train_heads import inputs, load_bank
from scripts.experiments.context_general.train_single import (
    Evidence as SingleEvidence,
)
from scripts.experiments.context_general.train_single import (
    Single,
    apply_gate,
    fit_gate,
)
from scripts.experiments.context_general.train_single import load_bank as single_bank
from scripts.experiments.context_optim.common import OUT as S3H
from scripts.experiments.context_optim.common import Cohort, summary
from scripts.experiments.context_optim.model import standardize
from scripts.experiments.context_optim.pool import Banks, gfpr_pool
from scripts.experiments.context_optim.recipe import compose
from scripts.experiments.context_reasoner.diagnose import re_rank

COHORTS = ("train", "dev", "confirm", "extra")
CASES = ("all", "RELATIONAL", "DUAL", "INDIVIDUAL", "GROUP")


def pair_h(cohort, evidence, head, mix):
    """[Q,M,2] H of the Subject-view head on the planned two-Subject candidates."""
    cands = torch.load(PLAN / f"cands-{cohort.key}.pt", weights_only=True)
    x = inputs(evidence, cands["ints"], cands["geometry"], 2, 3)
    q, m = cands["ints"][:, 0], cands["ints"][:, 1]
    shape = (*cohort.output["base_scores"].shape, 2)
    maps = [torch.zeros(shape) for _ in range(3)]
    with torch.no_grad():
        for order, sign in ((0, 1.0), (1, -1.0)):
            name = "bound" if order == 0 else "swapped"
            parts = head.parts(
                x[name], x["role"], x["sentence"], sign * x["anti"], x["sym"]
            )
            for k, part in enumerate(parts):
                maps[k][q, m, order] = part
    if mix == "raw":
        return maps[0] + maps[1] + maps[2]
    if mix == "total":
        total = (maps[0] + maps[1] + maps[2])[..., None].contiguous()
        return cohort.sigma * standardize(total, cohort.context)[..., 0]
    app = standardize(maps[0][..., None].contiguous(), cohort.context)[..., 0]
    a, d, u = mix
    return a * cohort.sigma * app + d * maps[1] + u * maps[2]


def single_readout(
    cohort, plan, evidence, head, gate, binding="bound", tau=None, fallback=None
):
    """tanh((H_bound - median_q H_unbound) / tau) on single-Subject candidates.

    ``tau`` defaults to the locked A4 sigma. ``binding`` "any" reads the
    best-matching person, "scene" only the sentence against the whole image.
    ``fallback`` {stat, a, b, rho} scores the candidates without a matched person:
    H is imputed as a + b * crop-cache cosine (mean or best person of the image)
    and enters the same readout scaled by rho.
    """
    ints = plan["ints"]
    b, o, ov, s = evidence.read(ints, 2, 3, 4)
    with torch.no_grad():
        hb = head(b, s, plan["geometry"])
        ho = head(o)
    unbound = (hb + (ho * ov).sum(-1)) / (1 + ov.float().sum(-1))
    if binding == "any":
        hb = torch.maximum(hb, ho.masked_fill(~ov, -1e9).amax(-1))
    elif binding == "scene":
        hb = unbound = (head.scale * head.weights[3] * b[:, 3]).detach()
    q, m = ints[:, 0], ints[:, 1]
    shape = cohort.output["base_scores"].shape
    unbound_map = torch.full(shape, float("nan"))
    unbound_map[q, m] = unbound
    center = unbound_map.nanmedian(1).values.nan_to_num(0)
    tau = tau or cohort.sigma
    value = ((hb - center[q]) / tau).tanh()
    if gate is not None:
        value = value * apply_gate(gate, cohort, q, m)
    readout = torch.zeros(shape)
    readout[q, m] = value
    if fallback:
        cache = torch.load(PLAN / f"cache-people-{cohort.key}.pt", weights_only=False)
        rows, cos = cache["ints"], cache["cosines"]
        free = ~rows[:, 2].bool()
        fq, fm = rows[free, 0], rows[free, 1]
        stat = cos[free, cache["columns"].index(fallback["stat"])]
        imputed = fallback["a"] + fallback["b"] * stat
        readout[fq, fm] = fallback["rho"] * ((imputed - center[fq]) / tau).tanh()
    return readout


def effects_row(effects):
    row = {}
    for case in CASES:
        if case in effects["full_ap"]:
            e = effects["full_ap"][case]
            row[case] = {
                "mean": round(100 * e["mean"], 3),
                "ci95": [round(100 * x, 3) for x in e["ci95"]],
                "seeds": [round(100 * x, 3) for x in e["seed_means"]],
            }
    row["macro_seeds"] = [
        round(100 * x, 3) for x in effects["macro_full_ap_seed_means"]
    ]
    row["same_id_ap"] = round(100 * effects["same_id_ap"]["all"]["mean"], 3)
    row["id_r1"] = round(100 * effects["id_r1"]["all"]["mean"], 3)
    return row


def main():
    configs = json.loads(open(sys.argv[1]).read())
    name = sys.argv[2]
    loaded = {
        n: [
            (c, torch.load(PLAN / f"single-{c.key}.pt", weights_only=False))
            for c in (Cohort(n, s) for s in (0, 21))
        ]
        for n in COHORTS
    }
    base = {n: [c.measure() for c, _ in pairs] for n, pairs in loaded.items()}
    texts = torch.load(PLAN / "single-text-vectors.pt", weights_only=False)["vectors"]
    single_evidence = SingleEvidence(single_bank(), texts)
    pair_bank = load_bank()
    gate = fit_gate(loaded["train"])
    s3h_banks = s3h_recipe = None
    if any(c.get("pair") == "s3h" for c in configs.values()):
        s3h_banks = Banks()
        s3h_recipe = json.loads((S3H / "recipe-lock.json").read_text())["recipe"]
    report = {}
    for label, cfg in configs.items():
        pair_head = evidence = single_head = None
        if cfg.get("pair", "a4") == "sgts":
            state = torch.load(RUN / f"heads/{cfg['head']}.pt", weights_only=False)
            pair_head = load_head(state["head"])
            views = torch.load(RUN / f"arms/{cfg['views']}.pt", weights_only=False)
            evidence = Evidence(views["vectors"], pair_bank)
        if cfg.get("single"):
            state = torch.load(RUN / f"heads/{cfg['single']}.pt", weights_only=False)
            single_head = Single(geometry="box.weight" in state["head"])
            single_head.load_state_dict(state["head"])
            single_head.eval()
        report[label] = {"config": cfg}
        for cohort_name, pairs in loaded.items():
            runs = [c for c, _ in pairs]
            metrics = []
            for cohort, plan in pairs:
                out = cohort.output
                if cfg.get("pair") == "none":
                    out = re_rank(out, torch.zeros_like(out["base_scores"]))
                elif cfg.get("pair") == "s3h":
                    # Locked parser-based recipe of rcr-context-optim-20261207.
                    pool = gfpr_pool(cohort, 0 if cohort.seed == 0 else 1, s3h_banks)
                    h = compose(pool, s3h_recipe, cohort.sigma)
                    out = re_rank(out, cohort.readout(h))
                elif pair_head is not None:
                    h = pair_h(cohort, evidence, pair_head, cfg["mix"])
                    readout = cohort.readout(cfg.get("scale", 1.0) * h)
                    if cfg.get("ungated"):
                        # Same readout form as the single-Subject term: no gate.
                        recipe = out["score_config"]["recipe"]
                        scores = out["base_scores"] + (
                            recipe["identity_weight"] * out["confidence"]
                            + cfg["pair_weight"] * readout
                        )
                        out = {**out, "final_scores": scores}
                    else:
                        out = re_rank(out, readout, weight=cfg.get("pair_weight"))
                scores = out["final_scores"]
                if single_head is not None:
                    scores = scores + cfg["lambda"] * single_readout(
                        cohort,
                        plan,
                        single_evidence,
                        single_head,
                        gate if cfg.get("gate") else None,
                        cfg.get("binding", "bound"),
                        cfg.get("tau"),
                        cfg.get("fallback"),
                    )
                ranks = rerank_topm(out["coarse_rankings"], out["coarse_topm"], scores)
                metrics.append(cohort.measure({**out, "rankings": ranks}))
            row = effects_row(summary(runs, metrics, base[cohort_name]))
            report[label][cohort_name] = row
            print(
                f"{label:30s} {cohort_name:8s}",
                " ".join(f"{k[:3]} {row[k]['mean']:+.2f}" for k in CASES if k in row),
                "| CI all",
                row["all"]["ci95"],
                flush=True,
            )
        (RUN / f"{name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
