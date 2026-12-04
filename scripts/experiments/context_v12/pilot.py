"""Fit v12 context on frozen matching and evaluate on original held-out queries."""

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import torch
import torch.nn.functional as F
from objectives import (
    COARSE,
    COVERAGE,
    SCORE_MODES,
    Recipe,
    ap_gain,
    base_score,
    install_base,
    loss_for_query,
    select,
)
from torch import nn
from train_pilot import (
    Inputs,
    atomic_torch,
    legacy_model_cls,
    make_model,
    measurements,
    read_checkpoint,
    summary,
    write_json,
    write_rows,
)

from rcr.dataset.cases import CASE_TYPES
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ranking import _reasoning_layout

V11_BOUNDED = Recipe("tanh", 0.16, 0.013627292588353157, 4.114328861236572)


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str = "tanh"
    gain: float = 0.24
    miner: str = "targeted"
    objective: str = "pair"
    trainable: str = "context"
    lr: float = 2e-5
    epochs: int = 3


class PilotInputs(Inputs):
    """Use the existing cached inputs while running the real v12 context forward."""

    def __init__(self, root, device, phase, metadata, *, expanded=False):
        self.device = device
        full_val = phase == "val"
        self.train = (
            []
            if full_val
            else read_checkpoint(
                root / ("train_expanded.pt" if expanded else "train.pt")
            )
        )
        self.dev = [] if full_val else read_checkpoint(root / "dev.pt")
        self.confirm = []
        if phase in ("confirm", "val"):
            self.confirm = read_checkpoint(
                root / ("val_all.pt" if full_val else "confirm.pt")
            )
        suffix = "_val" if full_val else "_expanded" if expanded else ""
        shared = read_checkpoint(root / f"shared{suffix}.pt")
        scene_names = ["scenes.pt"]
        if suffix:
            scene_names.append(f"scenes{suffix}.pt")
        lookup = torch.full((shared["scene_image_count"],), -1, dtype=torch.long)
        offset, scene_banks = 0, []
        for name in scene_names:
            scenes = read_checkpoint(root / name)
            if any(
                scenes[k] != shared[k] for k in ("scene_index_sha256", "gallery_digest")
            ):
                raise ValueError("Portable scene bank differs from the frozen cache")
            count = len(scenes["ids"])
            lookup[scenes["ids"]] = torch.arange(offset, offset + count)
            offset += count
            scene_banks.append(scenes["values"].to(device))
        self.scene_bank = (
            scene_banks[0] if len(scene_banks) == 1 else torch.cat(scene_banks)
        )
        self.semantic = shared["semantic"].to(device)
        self.boxes = shared["boxes"].to(device)
        self.heads = shared["heads"].to(device)
        self.patch_hw = tuple(shared["patch_hw"])
        self.weights = shared["val_case_weights"]
        for row in self.train + self.dev + self.confirm:
            row["scene_rows"] = lookup[row["target_ids"].long()]
            row["compute"] = (row["assignment"] >= 0).any(1).nonzero().flatten()
            if (row["scene_rows"][row["compute"]] < 0).any():
                raise ValueError(
                    "A matched target is missing from the portable scene bank"
                )
        print(f"Loaded {len(self.scene_bank)} exact cached target scenes", flush=True)
        by_id = {} if full_val else metadata["train"]
        if set(by_id) != {row["sample"] for row in self.train}:
            raise ValueError("Mining metadata differs from the TRAIN cohort")
        for row in self.train:
            flags = by_id[row["sample"]]
            if not torch.equal(flags["targets"], row["target_ids"]):
                raise ValueError("Mining metadata target order differs from the pack")
            row.update({k: flags[k] for k in ("known", "natural", "partial_id")})
            if not (row["full"] & row["known"]).any():
                raise ValueError("Training row requires a positive")
        install_base(self.dev + self.confirm)

    def forward(self, model, query, scene_rows, body, assigned, *, layout=None):
        ids = assigned.to(self.device, dtype=torch.long)
        local = torch.arange(ids.shape[1], device=self.device)[None].expand_as(ids)
        local = local.masked_fill(ids < 0, -1)
        indices = ids.clamp_min(0)
        scene = self.scene_bank[scene_rows.to(self.device)].float()
        boxes = self.boxes[indices]
        if model.architecture_version.endswith("v11"):
            return model.score_aligned_context(
                query,
                scene,
                body.to(self.device).float(),
                boxes,
                local,
                self.patch_hw,
                heads=self.heads[indices].float(),
                layout=layout,
            )
        semantic = self.semantic[indices].float()
        if hasattr(model, "context_evidence_adapter"):
            semantic = semantic + model.context_evidence_adapter(
                F.normalize(body.to(self.device).float(), dim=-1)
                * body.shape[-1] ** 0.5
            )
        return model.score_aligned_context(
            query,
            scene,
            semantic,
            boxes,
            local,
            self.patch_hw,
            layout=layout,
        )


def make_arm_model(cls, ckpt, device, arm):
    trainable = "score" if arm.trainable == "evidence" else arm.trainable
    model = make_model(cls, ckpt, device, trainable)
    if arm.trainable == "evidence":
        layer = nn.Linear(
            ckpt["native_input_dim"], ckpt["dim"], bias=False, device=device
        )
        nn.init.zeros_(layer.weight)
        model.context_evidence_adapter = layer
    return model


def archive_scores(rows, version):
    is_v11 = version == "v11"
    return [
        base_score(
            r["binding"],
            r["coverage"],
            r["coarse"],
            coverage_weight=0.06 if is_v11 else 0.08,
            coarse_weight=0.0875 if is_v11 else 0.125,
            context=r["old_h" if is_v11 else "new_h"],
            context_weight=0.01 if is_v11 else 0.005,
        )
        for r in rows
    ]


def scores_for(rows, values, recipe, *, archive="new_h"):
    return [
        recipe.score(r["s0"], h, r["coverage"], r.get("anchor_h", r.get(archive)))
        for r, h in zip(rows, values, strict=True)
    ]


def check_forward(data, model, rows, key):
    reconstructed = data.rank_h(model, rows)
    expected = [r[key] for r in rows]
    error = torch.cat([a - b for a, b in zip(reconstructed, expected, strict=True)])
    result = dict(
        mae=error.abs().mean().item(),
        p99=error.abs().quantile(0.99).item(),
        max=error.abs().max().item(),
        pairs=len(error),
    )
    if result["mae"] > 0.004 or result["p99"] > 0.02:
        raise ValueError(f"{key} reconstruction failed: {result}")
    print(f"Replayed {key}: {result}", flush=True)
    return result


@torch.inference_mode()
def check_chunks(data, model):
    row = next(
        r
        for r in data.dev
        if len(r["compute"]) >= 63 and len(r["ref"]["subjects"]) == 2
    )
    use = row["compute"][:63]
    h_train = data.paired(model, [row], [use]).cpu()
    query = data.encode([row], model)
    layout = _reasoning_layout(query)
    h_eval = torch.cat(
        [
            data.forward(
                model,
                query.repeat_candidates(len(p)),
                row["scene_rows"][p],
                row["body"][p],
                row["assignment"][p],
                layout=layout,
            ).cpu()
            for p in use.split(13)
        ]
    )
    torch.testing.assert_close(h_train, h_eval, rtol=1e-4, atol=1e-4)
    return float((h_train - h_eval).abs().max())


def evaluate(rows, scores, values, weights, contrasted=()):
    orders = [s.argsort(descending=True, stable=True) for s in scores]
    records = measurements(rows, orders)
    per_case = defaultdict(list)
    for record, row, h in zip(records, rows, values, strict=True):
        record["context_pair_accuracy"] = None
        available = (row["coverage"] > 0) & row["coarse"].isfinite()
        p = row["full"] & available
        n = row["same"] & ~row["full"] & available
        if p.any() and n.any():
            delta = h[p, None] - h[n][None]
            success = ((delta > 0).float() + 0.5 * (delta == 0)).mean().item()
            record["context_pair_accuracy"] = success
            per_case[row["case"]].append(success)
    metrics = summary(records, weights)
    metrics["context_pair_accuracy_by_case"] = {
        case: dict(queries=len(xs), accuracy=sum(xs) / len(xs))
        for case, xs in per_case.items()
    }
    combined = [v for xs in per_case.values() for v in xs]
    metrics["context_pair_accuracy"] = (
        sum(combined) / len(combined) if combined else None
    )
    lookup = {r["sample"]: i for i, r in enumerate(rows)}
    count = {
        key: defaultdict(int) for key in ("pairs", "context_correct", "score_correct")
    }
    for a, p, n, b, u, v, case in contrasted:
        i, j = lookup[a], lookup[b]
        count["pairs"][case] += 1
        for key, array in (("context_correct", values), ("score_correct", scores)):
            count[key][case] += int(
                array[i][p] > array[i][n] and array[j][u] > array[j][v]
            )
    metrics["original_dual_direction"] = {k: dict(v) for k, v in count.items()}
    return metrics, records


def scale_for(rows, h):
    flat = torch.cat(
        [v[(r["coverage"] > 0) & r["known"]] for r, v in zip(rows, h, strict=True)]
    )
    return flat.mean().item(), flat.std(unbiased=False).clamp_min(0.01).item()


def batches_for(data, seed, epoch):
    rng = torch.Generator().manual_seed(seed + 103 * epoch)
    grouped = defaultdict(list)
    for i in torch.randperm(len(data.train), generator=rng).tolist():
        grouped[len(data.train[i]["ref"]["subjects"])].append(i)
    batches = [
        rows[i : i + 8] for rows in grouped.values() for i in range(0, len(rows), 8)
    ]
    return [batches[i] for i in torch.randperm(len(batches), generator=rng).tolist()]


def train_epoch(data, model, optimizer, arm, recipe, running, seed, epoch):
    # Keep dropout disabled so the optimized forward matches deployment.
    model.eval()
    rng = torch.Generator().manual_seed(131 + seed + epoch * 643)
    stats = defaultdict(float)
    seen = set()
    losses = []
    case_count = {c: sum(r["case"] == c for r in data.train) for c in CASE_TYPES}
    for group in optimizer.param_groups:
        group["lr"] = arm.lr * (1 - 0.5 * (epoch - 1) / max(1, arm.epochs - 1))
    for indices in batches_for(data, seed, epoch):
        rows = [data.train[i] for i in indices]
        draws = [
            select(r, running[i], recipe, arm.miner, rng)
            for r, i in zip(rows, indices, strict=True)
        ]
        choices = [torch.cat(pair) for pair in draws]
        h = data.paired(model, rows, choices).float()
        losses_by_row = torch.stack(
            [
                loss_for_query(r, draw, v, recipe, arm.objective, running[i])
                for r, i, draw, v in zip(
                    rows,
                    indices,
                    draws,
                    h.split([len(c) for c in choices]),
                    strict=True,
                )
            ]
        )
        # Match the mean of natural-frequency and macro-case weighting in selection.
        weights = h.new_tensor(
            [
                (1 + 4 * data.weights[r["case"]] / sum(data.weights.values()))
                / case_count[r["case"]]
                for r in rows
            ]
        )
        loss = (losses_by_row * weights).sum() / weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            1,
            error_if_nonfinite=True,
        )
        optimizer.step()
        losses.append(loss.detach())
        for row, i, (p, n) in zip(rows, indices, draws, strict=True):
            prior = running[i]
            gap = prior[n][None] - prior[p, None]
            stats["pairs"] += gap.numel()
            stats["violations"] += int((gap >= 0).sum())
            stats["near_margin"] += int((gap.abs() <= 0.24).sum())
            stats["semantic"] += int(row["same"][n].sum()) * len(p)
            stats["sibling"] += int(row["natural"][n].sum()) * len(p)
            stats["sibling_two_subject_cases"] += (
                int(row["natural"][n].sum())
                * len(p)
                * (row["case"] in ("DUAL", "RELATIONAL"))
            )
            stats["partial_id"] += int(row["partial_id"][n].sum()) * len(p)
            stats["top10_negatives"] += int((row["base_rank"][n] < 10).sum())
            stats["potential_ap"] += float(ap_gain(row, p, n).sum())
            seen.update((i, int(a), int(b)) for a in p for b in n)
    return {
        **{key: int(value) for key, value in stats.items() if key != "potential_ap"},
        "potential_ap": stats["potential_ap"],
        "updates": len(losses),
        "pairs_distinct": len(seen),
        "loss": torch.stack(losses).mean().item(),
    }


def fit(data, cls, ckpt, arm, seed, scale, initial_h, output, persist):
    key = f"{arm.name}-s{seed}"
    journal = output / f"{key}.json"
    if journal.exists():
        prior = json.loads(journal.read_text())
        if len(prior["epochs"]) == arm.epochs and prior["arm"] == asdict(arm):
            return prior
    torch.manual_seed(seed)
    recipe = Recipe(arm.mode, arm.gain, *scale)
    model = make_arm_model(cls, ckpt, data.device, arm)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=arm.lr,
        weight_decay=1e-3,
    )
    archive = "old_h" if cls is not RCRModel else "new_h"
    dev_init = [r[archive] for r in data.dev]
    initial, _ = evaluate(
        data.dev,
        scores_for(data.dev, dev_init, recipe, archive=archive),
        dev_init,
        data.weights,
    )
    if recipe.mode == "anchored":
        for row, h in zip(data.train, initial_h, strict=True):
            row["anchor_h"] = h
    running = scores_for(data.train, initial_h, recipe)
    history, best = [], None
    for epoch in range(1, arm.epochs + 1):
        start = perf_counter()
        if epoch > 1 and arm.miner == "targeted":
            running = scores_for(data.train, data.rank_h(model, data.train), recipe)
        counts = train_epoch(data, model, optimizer, arm, recipe, running, seed, epoch)
        h = data.rank_h(model, data.dev)
        result, _ = evaluate(
            data.dev, scores_for(data.dev, h, recipe, archive=archive), h, data.weights
        )
        row = dict(epoch=epoch, seconds=perf_counter() - start, train=counts, **result)
        history.append(row)
        print(json.dumps(dict(arm=arm.name, seed=seed, **row)), flush=True)
        if best is None or result["checkpoint"] > best["checkpoint"]:
            path = output / f"{key}.pt"
            names = {name for name, p in model.named_parameters() if p.requires_grad}
            atomic_torch(
                path,
                {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                    if name in names
                },
            )
            best = dict(**row, weight_file=path.name)
        report = dict(
            arm=asdict(arm),
            seed=seed,
            recipe=asdict(recipe),
            initial=initial,
            epochs=history,
            best=best,
        )
        write_json(journal, report)
        persist()
    return report


def load_selected(data, cls, ckpt, result, output):
    arm = Arm(**result["arm"])
    model = make_arm_model(cls, ckpt, data.device, arm)
    state = read_checkpoint(output / result["best"]["weight_file"])
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(
        p.requires_grad and name in missing for name, p in model.named_parameters()
    ):
        raise ValueError("Selected checkpoint differs from its trainable parameters")
    return model


def baseline_specs(rows, recipe):
    h11, h12 = ([r[key] for r in rows] for key in ("old_h", "new_h"))
    scores = {
        "base_context_off": (
            [r["s0"] for r in rows],
            [torch.zeros_like(v) for v in h12],
        ),
        "v11_archived": (archive_scores(rows, "v11"), h11),
        "v11_bounded": (scores_for(rows, h11, V11_BOUNDED), h11),
        "v12_archived": (archive_scores(rows, "v12"), h12),
        "v12_same_recipe_untrained": (scores_for(rows, h12, recipe), h12),
    }
    return scores


def screen(data, cls, ckpt, inputs, output, persist, provenance):
    init = make_model(cls, ckpt, data.device)
    checks = check_forward(data, init, data.dev, "new_h")
    max_diff = check_chunks(data, init)
    initial = data.rank_h(init, data.train)
    scale = scale_for(data.train, initial)
    del init
    arms = [Arm(mode, mode=mode) for mode in SCORE_MODES]
    studied = [
        fit(data, cls, ckpt, arm, 0, scale, initial, output, persist) for arm in arms
    ]
    strongest = max(studied, key=lambda r: r["best"]["checkpoint"])
    chosen = Arm(**strongest["arm"])
    followup = [
        replace(chosen, name="uniform_same_score", miner="uniform"),
        replace(chosen, name="static_same_score", miner="static"),
        replace(chosen, name="lambda_ap", objective="lambda_ap"),
        replace(chosen, name="smooth_ap", objective="smooth_ap"),
        replace(chosen, name="score_head", trainable="score", lr=6e-5),
        replace(chosen, name="query_evidence", trainable="evidence", lr=6e-5),
    ]
    studied.extend(
        fit(data, cls, ckpt, arm, 0, scale, initial, output, persist)
        for arm in followup
    )
    shortlist = sorted(studied, key=lambda r: r["best"]["checkpoint"], reverse=True)[:3]
    repeats = [
        fit(data, cls, ckpt, Arm(**r["arm"]), 21, scale, initial, output, persist)
        for r in shortlist
    ]
    best = sorted(
        zip(shortlist, repeats, strict=True),
        key=lambda pair: sum(r["best"]["checkpoint"] for r in pair),
        reverse=True,
    )[0]
    recipe = Recipe(**best[0]["recipe"])
    bases = {
        k: evaluate(data.dev, scores, h, data.weights)[0]
        for k, (scores, h) in baseline_specs(data.dev, recipe).items()
    }
    result = dict(
        provenance=provenance,
        runtime=runtime(data.device),
        reconstructed_v12=checks,
        training_vs_retrieval_h_max_error=max_diff,
        scale=scale,
        scorer_comparison_winner=strongest["arm"]["mode"],
        baselines=bases,
        seed0=studied,
        repeat_seed21=repeats,
        selected=best,
        prior_inputs=str(inputs),
    )
    write_json(output / "screen.json", result)
    persist()
    return result


def expand(data, cls, ckpt, output, persist, provenance):
    screen_report = json.loads((output / "screen.json").read_text())
    base_selected = screen_report["selected"]
    arm = Arm(**base_selected[0]["arm"])
    scale = tuple(screen_report["scale"])
    initial = data.rank_h(make_model(cls, ckpt, data.device), data.train)
    variant = replace(arm, name="expanded_targeted", miner="targeted")
    arms = [
        variant,
        replace(variant, name="expanded_uniform", miner="uniform"),
        replace(variant, name="expanded_conservative", gain=0.12),
        replace(variant, name="expanded_wide", gain=0.40),
        replace(variant, name="expanded_anchored", mode="anchored", gain=0.12),
        replace(
            variant,
            name="expanded_semantic_guard",
            mode="anchored",
            gain=0.12,
            objective="semantic_guard",
        ),
    ]
    if variant.trainable != "score":
        arms.append(
            replace(
                variant,
                name="expanded_anchored_head",
                mode="anchored",
                gain=0.12,
                trainable="score",
                lr=6e-5,
            )
        )
    studied = [
        fit(data, cls, ckpt, a, 0, scale, initial, output, persist) for a in arms
    ]
    strongest = sorted(studied, key=lambda r: r["best"]["checkpoint"], reverse=True)[:2]
    repeats = [
        fit(data, cls, ckpt, Arm(**r["arm"]), 21, scale, initial, output, persist)
        for r in strongest
    ]
    best = max(
        zip(strongest, repeats, strict=True),
        key=lambda pair: sum(r["best"]["checkpoint"] for r in pair),
    )
    candidates = dict(base=base_selected, expanded=list(best))
    pool = max(
        candidates, key=lambda k: sum(r["best"]["checkpoint"] for r in candidates[k])
    )
    result = dict(
        runtime=runtime(data.device),
        provenance=provenance,
        selected_pool=pool,
        selected=candidates[pool],
        base_selected=base_selected,
        expanded_selected=best,
        seed0=studied,
        repeat_seed21=repeats,
    )
    write_json(output / "expand.json", result)
    persist()
    return result


def confirm(data, cls, ckpt, inputs, legacy, output, persist, metadata):
    comparison = output / "expand.json"
    study = json.loads(
        (comparison if comparison.exists() else output / "screen.json").read_text()
    )
    selected = list(study["selected"])
    arm = Arm(**selected[0]["arm"])
    recipe = Recipe(**selected[0]["recipe"])
    initial = data.rank_h(make_model(cls, ckpt, data.device), data.train)
    selected.append(
        fit(
            data,
            cls,
            ckpt,
            arm,
            42,
            (recipe.center, recipe.std),
            initial,
            output,
            persist,
        )
    )
    primary = max(selected, key=lambda r: r["best"]["checkpoint"])
    model_file = primary["best"]["weight_file"]
    with (output / model_file).open("rb") as stream:
        delta_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(
        output / "locked_recipe.json",
        dict(
            recipe=asdict(recipe),
            arm=primary["arm"],
            seed=primary["seed"],
            epoch=primary["best"]["epoch"],
            top_m=500,
            tau_bg=-2.0,
            binding_scale=1.0,
            coverage_weight=COVERAGE,
            fine_coarse_weight=COARSE,
            coarse_beta=1.16,
            pooling="subject_mean",
            std_unbiased=False,
            eps=1e-6,
            support="finite_coarse_top_m",
            tie_break="stable_coarse_order",
            context_off_without_coverage=True,
            architecture=ckpt["architecture_version"],
            checkpoint_sha256=metadata["provenance"]["checkpoint_sha256"]["v12"],
            train_pool=study.get("selected_pool", "base"),
            delta_file=model_file,
            delta_sha256=delta_sha256,
            val_sha256=metadata["provenance"]["val_sha256"],
        ),
    )
    persist()
    rows = data.confirm
    contrasts = metadata["contrasts"]["confirm"]
    specs = baseline_specs(rows, recipe)
    for trial in selected:
        model = load_selected(data, cls, ckpt, trial, output)
        h = data.rank_h(model, rows)
        specs[f"v12_trained_seed{trial['seed']}"] = (scores_for(rows, h, recipe), h)
    if comparison.exists():
        for name in ("base", "expanded"):
            if name == study["selected_pool"]:
                continue
            trial = study[f"{name}_selected"][0]
            model = load_selected(data, cls, ckpt, trial, output)
            h = data.rank_h(model, rows)
            specs[f"v12_{name}_alternative_seed0"] = (
                scores_for(rows, h, Recipe(**trial["recipe"])),
                h,
            )

    # The matched v11 control starts from the trained v11 checkpoint.
    v11 = read_checkpoint(inputs / "v11.pt")
    legacy_cls = legacy_model_cls(legacy)
    # The legacy source imports the current contracts module in the pilot image.
    legacy_cls.architecture_version = v11["architecture_version"]
    legacy_init = make_model(legacy_cls, v11, data.device)
    legacy_check = check_forward(data, legacy_init, rows, "old_h")
    train_h = data.rank_h(legacy_init, data.train)
    legacy_scale = scale_for(data.train, train_h)
    legacy_arm = replace(
        arm,
        name="v11_matched",
        trainable=("score" if arm.trainable == "evidence" else arm.trainable),
    )
    legacy_trial = fit(
        data, legacy_cls, v11, legacy_arm, 0, legacy_scale, train_h, output, persist
    )
    v11_recipe = Recipe(**legacy_trial["recipe"])
    legacy_model = load_selected(data, legacy_cls, v11, legacy_trial, output)
    h = data.rank_h(legacy_model, rows)
    specs["v11_same_recipe_untrained"] = (
        scores_for(rows, [r["old_h"] for r in rows], v11_recipe, archive="old_h"),
        [r["old_h"] for r in rows],
    )
    specs["v11_matched_seed0"] = (scores_for(rows, h, v11_recipe, archive="old_h"), h)
    data_rows, metrics = [], {}
    for key, (scores, h) in specs.items():
        metrics[key], records = evaluate(rows, scores, h, data.weights, contrasts)
        data_rows.extend(dict(system=key, **record) for record in records)
    result = dict(
        runtime=runtime(data.device),
        selected=selected,
        selected_pool=study.get("selected_pool", "base"),
        primary_seed=primary["seed"],
        v11_control=legacy_trial,
        recovered_v11=legacy_check,
        metrics=metrics,
        val_case_weights=data.weights,
        cohort=dict(queries=len(rows), albums=len({r["album"] for r in rows})),
        provenance=metadata["provenance"],
    )
    write_rows(output / "confirm_per_query.csv", data_rows)
    write_json(output / "confirm.json", result)
    persist()
    return result


def full_validation(data, cls, ckpt, protocol, output, persist):
    locked = json.loads((output / "confirm.json").read_text())
    selected = locked["selected"]
    recipe = Recipe(**selected[0]["recipe"])
    if selected[0]["arm"]["trainable"] == "evidence" and not protocol["fafa_body"]:
        raise ValueError("The locked context adapter requires FAFA bodies in VAL")
    rows = data.confirm
    base_init = make_model(cls, ckpt, data.device)
    reproduced = check_forward(data, base_init, rows[::11], "new_h")
    del base_init
    specs = baseline_specs(rows, recipe)
    for trial in selected:
        model = load_selected(data, cls, ckpt, trial, output)
        h = data.rank_h(model, rows)
        specs[f"v12_trained_seed{trial['seed']}"] = (scores_for(rows, h, recipe), h)
    metrics, data_rows, orders = {}, [], {}
    for key, (scores, h) in specs.items():
        metrics[key], records = evaluate(
            rows, scores, h, data.weights, protocol["contrasts"]
        )
        data_rows.extend(dict(system=key, **record) for record in records)
        orders[key] = (
            torch.stack(scores).argsort(dim=1, descending=True, stable=True).int()
        )
    result = dict(
        runtime=runtime(data.device),
        metrics=metrics,
        reproduced_v12=reproduced,
        protocol={k: v for k, v in protocol.items() if k != "contrasts"},
        val_case_weights=data.weights,
        selected=selected,
        selected_pool=locked["selected_pool"],
    )
    write_rows(output / "val_per_query.csv", data_rows)
    write_json(output / "val.json", result)
    atomic_torch(
        output / "val_shortlist_orders.pt",
        dict(sample_ids=[r["sample"] for r in rows], orders=orders),
    )
    persist()
    return result


def runtime(device):
    return dict(
        gpu=torch.cuda.get_device_name(device),
        torch=str(torch.__version__),
        device_memory_gib=torch.cuda.get_device_properties(device).total_memory / 2**30,
        peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        tf32=bool(torch.backends.cuda.matmul.allow_tf32),
    )


def run(inputs, output, legacy, phase, persist):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    if "L4" not in gpu or "L40" in gpu:
        raise ValueError(f"Expected an NVIDIA L4, got {gpu}")
    print(f"RCR v12 context experiment on {gpu}, Torch {torch.__version__}", flush=True)
    ckpt = read_checkpoint(inputs / "v12.pt")
    output.mkdir(parents=True, exist_ok=True)
    if phase == "val":
        protocol = read_checkpoint(inputs / "val_protocol.pt")
        data = PilotInputs(inputs, device, phase, {})
        return full_validation(data, RCRModel, ckpt, protocol, output, persist)
    expanded = phase == "expand"
    if phase == "confirm" and (output / "expand.json").exists():
        expanded = (
            json.loads((output / "expand.json").read_text())["selected_pool"]
            == "expanded"
        )
    metadata = read_checkpoint(
        inputs / ("mining_expanded.pt" if expanded else "mining.pt")
    )
    data = PilotInputs(inputs, device, phase, metadata, expanded=expanded)
    if phase == "screen":
        result = screen(
            data, RCRModel, ckpt, inputs, output, persist, metadata["provenance"]
        )
        return {key: result[key] for key in ("selected", "runtime")}
    if phase == "expand":
        return expand(data, RCRModel, ckpt, output, persist, metadata["provenance"])
    result = confirm(data, RCRModel, ckpt, inputs, legacy, output, persist, metadata)
    return {key: result[key] for key in ("metrics", "runtime", "cohort")}
