"""Compare re-encoded regional evidence and one-sided semantic correction."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.conditions import MENTION, SCENE, caption_prompt, condition
from rcr.proposed.scores import context_readout
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    subsets,
    summarize,
)
from scripts.experiments.context_reasoner.evaluate import paired
from scripts.experiments.context_reasoner.fit import split_albums
from scripts.experiments.context_reasoner.predicates import relations
from scripts.experiments.context_repair.regions import pair_key


def anonymized_caption(change):
    """Keep the same scene prompt under Subject renaming or a pure role swap."""
    text = SCENE.sub("", change.casefold().replace("’", "'"))
    labels = {}

    def replace(match):
        identity = match[1]
        if identity not in labels:
            labels[identity] = "another person" if labels else "a person"
        return labels[identity]

    return "a photo of " + MENTION.sub(replace, " ".join(text.split()))


SIGNALS = (
    "full_scene",
    "union",
    "union_delta",
    "body",
    "wide",
    "focus",
    "body_margin",
    "wide_margin",
    "focus_margin",
    "relation_body",
    "relation_wide",
    "relation_focus",
    "relation_body_margin",
    "relation_wide_margin",
    "relation_focus_margin",
    "relation_union",
    "geometry",
)
IX = {name: i for i, name in enumerate(SIGNALS)}


def cosine_views(vectors, visual):
    active = vectors.norm(dim=-1).gt(0)
    dot = torch.einsum("rd,nrd->nr", vectors, visual)
    swapped = torch.einsum("rd,nrd->nr", vectors, visual.flip(1))
    count = active.sum().clamp_min(1)
    ordered = dot.sum(-1) / count
    margin = (dot - swapped).sum(-1) / count
    return 10 * ordered, 10 * margin


class Evidence:
    def __init__(
        self, detector, crops, scene, plan, features, native_text, scene_text=None
    ):
        self.detector = detector
        self.scene = F.normalize(scene.float(), dim=-1)
        self.body = F.normalize(crops.body.float(), dim=-1)
        self.pair_rows = {tuple(row): i for i, row in enumerate(plan["pairs"])}
        self.people_rows = {tuple(row): i for i, row in enumerate(features["people"])}
        self.pair = features["pair_views"].float()
        self.wide = features["wide_views"].float()
        self.text = dict(zip(native_text["texts"], native_text["vectors"], strict=True))
        self.text[""] = torch.zeros(768)
        self.scene_text = (
            None
            if scene_text is None
            else dict(
                zip(
                    scene_text["texts"],
                    scene_text["vectors"],
                    strict=True,
                )
            )
        )
        self.means = {
            "scene": F.normalize(self.scene.mean(0), dim=0),
            "body": F.normalize(self.body.mean(0), dim=0),
            "wide": F.normalize(self.wide.mean(0), dim=0),
            "focus": F.normalize(self.pair[:, 1:].mean((0, 1)), dim=0),
            "union": F.normalize(self.pair[:, 0].mean(0), dim=0),
        }

    def regions(self, images, slots, control=None):
        indices = torch.tensor([self.detector.by_id[i] for i in images])
        targets = self.detector.offsets[indices, None] + torch.tensor(slots)
        order = torch.tensor([[0, 1] if a < b else [1, 0] for a, b in slots])
        views = self.pair[
            [self.pair_rows[pair_key(i, p)] for i, p in zip(images, slots, strict=True)]
        ]
        local = {
            "scene": self.scene[indices],
            "body": self.body[targets],
            "union": views[:, 0],
            "focus": views[torch.arange(len(indices))[:, None], order + 1],
            "wide": self.wide[
                [
                    self.people_rows[(i, s)]
                    for i, pair in zip(images, slots, strict=True)
                    for s in pair
                ]
            ].view(-1, 2, 768),
        }
        if control == "text_only":
            return {
                key: self.means[key].expand_as(value) for key, value in local.items()
            }
        if control == "visual_null":
            return {key: torch.zeros_like(value) for key, value in local.items()}
        return local

    def read(self, public, images, slots, control=None):
        visual = self.regions(images, slots, control)
        columns = torch.zeros(len(images), len(SIGNALS))

        def add(key, value):
            columns[:, IX[key]] = value

        change = public["final_change"]
        query = (
            self.scene_text[anonymized_caption(change)]
            if self.scene_text is not None
            else self.text[caption_prompt(change)]
        )
        scene = 10 * (visual["scene"] @ query)
        union = 10 * (visual["union"] @ query)
        add("full_scene", scene)
        add("union", union)
        add("union_delta", union - scene)
        parsed = condition(public)
        if parsed is not None:
            vectors = torch.stack([self.text[prompt] for prompt in parsed.prompts])
            for source in ("body", "wide", "focus"):
                diagonal, margin = cosine_views(vectors, visual[source])
                add(source, diagonal)
                add(source + "_margin", margin)
        claims = relations(public)
        for claim in claims:
            vectors = torch.stack(
                (self.text[claim.actor_prompt], self.text[claim.other_prompt])
            )
            if not claim.directed:
                vectors = vectors.mean(0).expand_as(vectors)
            for source in ("body", "wide", "focus"):
                selected = visual[source][:, [claim.actor, claim.other]]
                diagonal, margin = cosine_views(vectors, selected)
                columns[:, IX["relation_" + source]] += diagonal / len(claims)
                columns[:, IX["relation_" + source + "_margin"]] += margin / len(claims)
            columns[:, IX["relation_union"]] += (
                10 * (visual["union"] @ self.text[claim.scene_prompt]) / len(claims)
            )
        return columns


def one_column(x, key):
    return x[..., IX[key]]


def corrections(values):
    """Equal-weight changes isolate pixels, actor placement and scene context."""
    wide = one_column(values, "wide") - one_column(values, "body")
    focus = one_column(values, "focus") - one_column(values, "body")
    local_margin = one_column(values, "body_margin") + one_column(
        values, "relation_body_margin"
    )
    wide_margin = one_column(values, "wide_margin") + one_column(
        values, "relation_wide_margin"
    )
    focus_margin = one_column(values, "focus_margin") + one_column(
        values, "relation_focus_margin"
    )
    return {
        "pixel_union": one_column(values, "union_delta"),
        "pixel_wide": wide + 0.6 * (wide_margin - local_margin),
        "pixel_focus": focus + 0.6 * (focus_margin - local_margin),
        "pixel_bound": 0.5 * one_column(values, "union_delta")
        + 0.5 * focus
        + 0.4 * (focus_margin - local_margin),
    }


def verified_train(bank, plan, audit):
    examples = {r["sample_id"]: r for r in audit["examples"]}
    records = []
    for row in plan["fit_rows"]:
        example = examples[row["sample_id"]]
        captions = [example[side] for side in ("positive", "negative")]
        if not all(condition(x) or relations(x) for x in captions):
            continue
        vectors = torch.stack(
            [
                bank.read(sample, [row["image"]], [row["slots"]])[0]
                for sample in captions
            ]
        )
        records.append({**row, "value": vectors})
    return records


def truth_models(records):
    """Keep an identical small classifier while ablating the training objective."""
    torch.manual_seed(0)
    train, cal = split_albums(records)
    corpus = torch.stack([row["value"] for row in train])
    reserve = torch.stack([row["value"] for row in cal])
    center = corpus.flatten(0, 1).mean(0)
    scale = corpus.flatten(0, 1).std(0).clamp_min(0.15)
    x = (corpus - center) / scale
    held = (reserve - center) / scale
    policies = {
        "truth_absolute": (tuple(range(len(SIGNALS))), False),
        "truth_pair": (tuple(range(len(SIGNALS))), True),
        "truth_no_region": (
            tuple(
                IX[k]
                for k in (
                    "full_scene",
                    "body",
                    "body_margin",
                    "relation_body",
                    "relation_body_margin",
                )
            ),
            False,
        ),
    }
    results = {}
    for arm, (keys, pair_loss) in policies.items():
        model = torch.nn.Linear(len(keys), 1, bias=True)
        torch.nn.init.zeros_(model.weight)
        torch.nn.init.zeros_(model.bias)
        opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.03)
        gradients = []
        for _ in range(160):
            raw = model(x[..., list(keys)]).squeeze(-1)
            loss = (
                F.softplus(raw[:, 1] - raw[:, 0]).mean()
                if pair_loss
                else (F.softplus(-raw[:, 0]) + F.softplus(raw[:, 1])).mean() / 2
            )
            loss += 0.08 * model.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(model.weight.grad).all():
                raise ValueError("non-finite truth reader gradient")
            gradients.append(model.weight.grad.norm().item())
            opt.step()
        with torch.no_grad():
            checked = model(held[..., list(keys)]).squeeze(-1)
            threshold = float(checked[:, 0].quantile(0.15))
            full_weight = torch.zeros(len(SIGNALS))
            full_weight[list(keys)] = model.weight[0]
            results[arm] = {
                "weight": full_weight / scale,
                "bias": float(model.bias - (full_weight / scale) @ center),
                "threshold": threshold,
                "fit_examples": len(train),
                "calibration_examples": len(cal),
                "strict_pair_accuracy": float(
                    checked[:, 0].gt(checked[:, 1]).float().mean()
                ),
                "negative_below_threshold": float(
                    checked[:, 1].lt(threshold).float().mean()
                ),
                "mean_gradient_norm": sum(gradients) / len(gradients),
            }
    return results


def truth_veto(values, recipe):
    logits = values @ recipe["weight"] + recipe["bias"]
    return -2.2 * (recipe["threshold"] - logits).clamp_min(0).tanh()


def pack_cohort(data, output, samples, bank, locked):
    complete = output["complete_support"] & output["confidence"].gt(0)
    values = torch.zeros((*complete.shape, 2, len(SIGNALS)))
    use = torch.zeros_like(complete)
    lookup = {}
    for row in locked["rows"]:
        i = row["i"]
        if row["sample_id"] != output["sample_ids"][i]:
            raise ValueError("pixel evidence differs from the candidate snapshot")
        columns = [int(j) for j in row["columns"]]
        if not complete[i, columns].all():
            raise ValueError("pixel claim outside the frozen assignment gate")
        images = [value[0] for value in row["columns"].values()]
        slots = [value[1] for value in row["columns"].values()]
        public = inference_sample(samples[i])
        if not (condition(public) or relations(public)):
            continue
        values[i, columns, 0] = bank.read(public, images, slots)
        values[i, columns, 1] = bank.read(public, images, [p[::-1] for p in slots])
        use[i, columns] = True
        lookup[i] = dict(zip(images, slots, strict=True))
    return values, use, lookup


def role_check(bank, audits, lookup, output, learned):
    i_by_id = {qid: i for i, qid in enumerate(output["sample_ids"])}
    observed = {}
    for row in audits:
        qid = row["sample_id"]
        image = row["target"]
        if qid not in i_by_id or image not in lookup.get(i_by_id[qid], {}):
            continue
        slots = lookup[i_by_id[qid]][image]
        margins = {}
        for control in (None, "visual_null", "text_only"):
            matrices = torch.cat(
                [
                    bank.read(row[key], [image], [slots], control)
                    for key in (
                        "positive",
                        "negative",
                    )
                ]
            )
            raw = {k: v for k, v in corrections(matrices).items()}
            raw.update(
                {k: matrices @ m["weight"] + m["bias"] for k, m in learned.items()}
            )
            margins[control or "visual"] = {
                k: float(v[0] - v[1]) for k, v in raw.items()
            }
        observed[qid] = {"pure_swap": row["pure_swap"], "margins": margins}
    return observed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (
        "pilot",
        "detections",
        "crops",
        "scene",
        "plan",
        "regions",
        "native",
        "supervision",
        "out",
    ):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--baseline", nargs=2, action="append", required=True)
    cli.add_argument("--scene-text", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    data = load_rcr_data(args.pilot)
    plan = json.loads(args.plan.read_text())
    embeddings = torch.load(args.regions, weights_only=True, map_location="cpu")
    if embeddings["plan_sha256"] != sha256_file(args.plan):
        raise ValueError("region artifact used another candidate plan")
    det = DetectionCache(args.detections)
    crops = CropCache(args.crops)
    crops.validate_detections(det)
    scene = torch.load(args.scene, weights_only=True, map_location="cpu")["scene"]
    text = torch.load(args.native, weights_only=True, map_location="cpu")["text"]
    scene_text = (
        torch.load(args.scene_text, weights_only=True, map_location="cpu")
        if args.scene_text
        else None
    )
    bank = Evidence(det, crops, scene, plan, embeddings, text, scene_text=scene_text)
    audit = json.loads(args.supervision.read_text())
    trained = truth_models(verified_train(bank, plan, audit))
    metrics, ranks, role, raw_scores = {}, {}, {}, {}
    for name, path in args.baseline:
        output, _, samples = load_artifact(path, data)
        locked = plan["baseline_runs"][name]
        if locked["baseline_sha256"] != sha256_file(path):
            raise ValueError(f"{name}: baseline differs from the pixel capture")
        features, use, lookup = pack_cohort(data, output, samples, bank, locked)
        additions = corrections(features)
        additions.update({arm: truth_veto(features, m) for arm, m in trained.items()})
        base = torch.stack(
            (output["h_bound"], 2 * output["h_unbound"] - output["h_bound"]), -1
        )
        support = output["context_support"]
        sigma = output["score_config"]["calibration"]["context_scale"]
        variants = {"A4": output}
        variants["A4_wide_scale"] = re_rank(
            output,
            context_readout(
                base[..., 0],
                base.mean(-1),
                support,
                sigma * 2.0,
            )[0],
        )
        for arm, delta in additions.items():
            h = base + delta.masked_fill(~use[..., None], 0)
            variants[arm] = re_rank(
                output, context_readout(h[..., 0], h.mean(-1), support | use, sigma)[0]
            )
        for arm in ("pixel_bound", "truth_absolute"):
            h = base + additions[arm].masked_fill(~use[..., None], 0)
            variants[f"{arm}_common"] = re_rank(
                output, context_readout(h[..., 0], h.mean(-1), support, sigma)[0]
            )
        truths = label_sets(data, output, samples)
        metrics[name] = {
            arm: measure(data, samples, ranked, truths)
            for arm, ranked in variants.items()
        }
        ranks[name] = {arm: ranked["rankings"] for arm, ranked in variants.items()}
        role[name] = role_check(bank, audit["dev_examples"], lookup, output, trained)
        raw_scores[name] = {"additions": additions, "use": use, "features": features}
        print(
            name,
            int(use.sum()),
            {
                arm: round(100 * m["overall"]["full_map"], 4)
                for arm, m in metrics[name].items()
            },
            flush=True,
        )
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(
        {"weights": trained, "raw": raw_scores, "rankings": ranks},
        args.out / "scores.pt",
    )
    write_json(
        args.out / "report.json",
        {
            "paired": paired(metrics, subsets(samples), album_components(samples)),
            "role": role,
            "metrics": metrics,
            "regions_sha256": sha256_file(args.regions),
            "anonymous_scene_sha256": sha256_file(args.scene_text)
            if args.scene_text
            else None,
            "training": {
                k: {j: v for j, v in cfg.items() if j != "weight"}
                for k, cfg in trained.items()
            },
            "summaries": {
                k: {a: summarize(m) for a, m in r.items()} for k, r in metrics.items()
            },
        },
    )


if __name__ == "__main__":
    main()
