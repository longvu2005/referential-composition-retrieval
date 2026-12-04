"""Compare context inputs, attention order and supervision with frozen matching."""

import json
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from objectives import TEMPERATURE, Recipe, select
from pilot import (
    V11_BOUNDED,
    PilotInputs,
    batches_for,
    check_chunks,
    check_forward,
    evaluate,
    runtime,
    scores_for,
)
from train_pilot import (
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
from rcr.proposed.losses import rejection_hinge_loss
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.scores import bounded_context

SEEDS = (0, 21)


@dataclass(frozen=True)
class Arm:
    name: str
    pathway: str = "topk"
    objective: str = "bounded"
    epochs: int = 4
    lr: float = 9e-5
    gain: float = 0.16


ARMS = (
    Arm("v12_topk_bounded"),
    Arm("v12_pooled_bounded", "pooled"),
    Arm("v11_attention_bounded", "v11"),
    Arm("v12_topk_semantic_only", objective="semantic_only"),
    Arm("v12_topk_raw_aux", objective="raw_aux"),
    Arm("v12_pooled_raw_aux", "pooled", "raw_aux"),
    Arm("v11_attention_raw_aux", "v11", "raw_aux"),
    Arm("latest_continue", "latest", epochs=2, lr=3e-5, gain=0.12),
    Arm("latest_raw_aux", "latest", "raw_aux", epochs=2, lr=3e-5, gain=0.12),
)
GUARD_ARMS = (
    Arm("v12_topk_guard", objective="guard"),
    Arm("v12_topk_delayed_guard", objective="delayed_guard"),
    Arm("v12_topk_raw_aux_guard", objective="raw_aux_guard"),
)


class LatestInputs(PilotInputs):
    def forward(self, model, query, scene_rows, body, assigned, *, layout=None):
        if not getattr(model, "context_topk", False):
            return super().forward(
                model, query, scene_rows, body, assigned, layout=layout
            )
        ids = assigned.to(self.device, dtype=torch.long)
        local = torch.arange(ids.shape[1], device=self.device)[None].expand_as(ids)
        local = local.masked_fill(ids < 0, -1)
        indices = ids.clamp_min(0)
        return model.score_aligned_context(
            query,
            self.scene_bank[scene_rows.to(self.device)].float(),
            self.heads[indices].float(),
            self.boxes[indices],
            local,
            self.patch_hw,
            layout=layout,
            body=body.to(self.device).float(),
        )


def fresh_model(cls, checkpoint, device, *, topk, seed):
    torch.manual_seed(seed)
    config = dict(checkpoint["config"]["model"])
    config.pop("context_topk", None)
    if cls is RCRModel:
        config["context_topk"] = topk
    model = cls.from_config(
        config,
        input_dim=checkpoint["input_dim"],
        person_input_dim=checkpoint["person_input_dim"],
        native_input_dim=checkpoint["native_input_dim"],
        global_dim=checkpoint["global_dim"],
        body_head=True,
        shared_binding=True,
    )
    state = model.state_dict()
    for key, value in checkpoint["model"].items():
        if key.split(".")[0] in RCRModel.matching_base_modules:
            state[key] = value
            if key.startswith("grounding.binding."):
                state[key.replace("grounding.binding.", "reasoning_binding.", 1)] = (
                    value
                )
    model.load_state_dict(state)
    if not model.split_reasoning_binding():
        raise ValueError(
            "Expected to initialize context binding from the frozen warmup"
        )
    model.freeze_matching_base()
    return model.to(device).eval()


def sampling_plans(data):
    plans = {}
    for seed in SEEDS:
        for epoch in range(1, max(arm.epochs for arm in ARMS) + 1):
            rng = torch.Generator().manual_seed(131 + seed + epoch * 643)
            plans[seed, epoch] = [
                [
                    (
                        i,
                        *select(
                            data.train[i],
                            data.train[i]["s0"],
                            V11_BOUNDED,
                            "targeted",
                            rng,
                        ),
                    )
                    for i in indices
                ]
                for indices in batches_for(data, seed, epoch)
            ]
    return plans


def context_loss(row, p, n, h, gain, objective):
    choice = torch.cat((p, n))
    coverage = row["coverage"][choice].to(h.device)
    base = row["s0"][choice].to(h.device)
    residual = bounded_context(h, coverage, gain)
    score = base + residual
    sp, sn = score.split((len(p), len(n)))
    semantic = row["same"][n].to(h.device)
    all_pairs = F.softplus((sn[None] - sp[:, None]) / TEMPERATURE)
    rank = all_pairs.mean()
    if objective == "bounded":
        return rank
    num_semantic_pairs = (len(p) * semantic.sum()).clamp_min(1)
    semantic_rank = (all_pairs * semantic).sum() / num_semantic_pairs
    if objective == "semantic_only":
        return semantic_rank
    if objective in ("guard", "raw_aux_guard"):
        positive = torch.arange(len(choice), device=h.device) < len(p)
        valid = torch.cat((positive[: len(p)], ~semantic))
        rank = semantic_rank + 0.5 * rejection_hinge_loss(
            base[None], residual[None], positive[None], valid[None], TEMPERATURE
        )
        if objective == "guard":
            return rank
    hp, hn = h.split((len(p), len(n)))
    raw_rank = F.softplus((hn[None] - hp[:, None]) / V11_BOUNDED.std)
    raw_rank = (raw_rank * semantic).sum() / num_semantic_pairs
    x = (h - V11_BOUNDED.center) / V11_BOUNDED.std
    penalty = (x.abs() - 1.5).clamp_min(0).square().mean()
    return rank + 0.25 * raw_rank + 0.04 * penalty


def train_epoch(data, model, optimizer, plan, arm, epoch, seed):
    torch.manual_seed(seed + 147 * epoch)
    model.train()
    model.grounding.eval()
    weights = {
        c: (1 + 4 * data.weights[c] / sum(data.weights.values()))
        / sum(r["case"] == c for r in data.train)
        for c in CASE_TYPES
    }
    for group in optimizer.param_groups:
        group["lr"] = arm.lr * (1 - 0.5 * (epoch - 1) / max(1, arm.epochs - 1))
    losses, sampled_h = [], []
    objective = arm.objective
    if objective == "delayed_guard":
        objective = "semantic_only" if epoch <= 2 else "guard"
    for batch in plan:
        rows = [data.train[i] for i, _, _ in batch]
        choices = [torch.cat((p, n)) for _, p, n in batch]
        h = data.paired(model, rows, choices).float()
        terms = torch.stack(
            [
                context_loss(row, p, n, logit, arm.gain, objective)
                for row, (_, p, n), logit in zip(
                    rows, batch, h.split([len(c) for c in choices]), strict=True
                )
            ]
        )
        w = h.new_tensor([weights[row["case"]] for row in rows])
        loss = (terms * w).sum() / w.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad),
            1,
            error_if_nonfinite=True,
        )
        optimizer.step()
        losses.append(loss.detach())
        sampled_h.append(h.detach())
    x = (torch.cat(sampled_h) - V11_BOUNDED.center) / V11_BOUNDED.std
    return dict(
        loss=torch.stack(losses).mean().item(), sat=(x.abs() >= 2).float().mean().item()
    )


def validation(data, rows, values, gain):
    recipe = Recipe("tanh", gain, V11_BOUNDED.center, V11_BOUNDED.std)
    scores = scores_for(rows, values, recipe)
    stats, records = evaluate(rows, scores, values, data.weights)
    h = torch.cat([v[r["coverage"] > 0] for r, v in zip(rows, values, strict=True)])
    stats["saturation"] = (
        (h.sub(recipe.center).div(recipe.std).abs() >= 2).float().mean().item()
    )
    return stats, records


def model_for_arm(arm, latest, legacy, device, seed):
    if arm.pathway == "latest":
        return make_model(RCRModel, latest, device)
    return fresh_model(
        legacy if arm.pathway == "v11" else RCRModel,
        latest,
        device,
        topk=arm.pathway == "topk",
        seed=seed,
    )


def restore_arm(arm, latest, legacy, device, seed, output):
    model = model_for_arm(arm, latest, legacy, device, seed)
    name = f"{arm.name}-s{seed}"
    state = read_checkpoint(output / f"{name}.pt")
    if set(state) != {k for k, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Pilot state differs from the expected context tensors")
    model.load_state_dict(state, strict=False)
    return name, model


def fit_arm(arm, data, latest, legacy, plans, output, persist):
    journal = output / f"{arm.name}.json"
    if journal.is_file():
        saved = json.loads(journal.read_text())
        if (
            saved["arm"] == asdict(arm)
            and len(saved["history"]) == arm.epochs
            and all((output / f"{arm.name}-s{seed}.pt").is_file() for seed in SEEDS)
        ):
            print(f"Reusing completed arm {arm.name}", flush=True)
            return saved
    started = perf_counter()
    models = [model_for_arm(arm, latest, legacy, data.device, seed) for seed in SEEDS]
    optimizers = [
        torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=arm.lr,
            weight_decay=1e-3,
        )
        for model in models
    ]
    select_score = -float("inf")
    history = []
    for epoch in range(1, arm.epochs + 1):
        points = []
        for seed, model, optimizer in zip(SEEDS, models, optimizers, strict=True):
            train = train_epoch(
                data, model, optimizer, plans[seed, epoch], arm, epoch, seed
            )
            dev, _ = validation(data, data.dev, data.rank_h(model, data.dev), arm.gain)
            points.append(dict(seed=seed, train=train, dev=dev))
        mean = float(np.mean([r["dev"]["checkpoint"] for r in points]))
        history.append(dict(epoch=epoch, seeds=points, mean_dev_checkpoint=mean))
        print(
            json.dumps(
                {
                    "arm": arm.name,
                    "epoch": epoch,
                    "dev_checkpoint": mean,
                    "dev_H_pair": [r["dev"]["context_pair_accuracy"] for r in points],
                    "dev_sat": [r["dev"]["saturation"] for r in points],
                }
            ),
            flush=True,
        )
        if mean > select_score:
            select_score = mean
            best = epoch
            for seed, model in zip(SEEDS, models, strict=True):
                atomic_torch(
                    output / f"{arm.name}-s{seed}.pt",
                    {
                        k: p.detach().cpu()
                        for k, p in model.named_parameters()
                        if p.requires_grad
                    },
                )
    result = dict(
        arm=asdict(arm),
        best_epoch=best,
        dev_checkpoint=select_score,
        history=history,
        dev_seconds=perf_counter() - started,
    )
    write_json(journal, result)
    persist()
    return result


def confirmation(data, latest, legacy, results, output):
    archived = {
        "base": ("latest_h", 0.0),
        "latest_fixed": ("latest_h", 0.16),
        "latest_gain_012": ("latest_h", 0.12),
        "v11_bounded": ("old_h", 0.16),
        "prior_v12_bounded": ("new_h", 0.16),
    }
    metrics, records = {}, []

    def collect(name, values, gain):
        stats, per_query = validation(data, data.confirm, values, gain)
        metrics[name] = stats
        records.extend(dict(system=name, **r) for r in per_query)

    for name, (field, gain) in archived.items():
        collect(name, [r[field] for r in data.confirm], gain)
    for result in results:
        arm = Arm(**result["arm"])
        for seed in SEEDS:
            name, model = restore_arm(arm, latest, legacy, data.device, seed, output)
            collect(name, data.rank_h(model, data.confirm), arm.gain)
    write_rows(output / "confirm_per_query.csv", records)
    return metrics


def run(inputs, latest_inputs, output, legacy_source, persist, *, guard=False):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    info = runtime(device)
    if "L4" not in info["gpu"] or "L40" in info["gpu"]:
        raise ValueError(f"Expected one NVIDIA L4, got {info['gpu']}")
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    latest = read_checkpoint(latest_inputs / "latest.pt")
    overlay = read_checkpoint(latest_inputs / "latest_h.pt")
    legacy = legacy_model_cls(legacy_source)
    legacy.architecture_version = "fafa-aligned-pair-cls-v11"
    metadata = read_checkpoint(inputs / "mining_expanded.pt")
    data = LatestInputs(inputs, device, "confirm", metadata, expanded=True)
    for row in data.dev + data.confirm:
        row["latest_h"] = overlay[row["sample"]]
    model = make_model(RCRModel, latest, device)
    parity = dict(
        forward=check_forward(data, model, data.dev, "latest_h"),
        chunks=check_chunks(data, model),
    )
    del model
    plans = sampling_plans(data)
    arms = GUARD_ARMS if guard else ARMS
    results = [
        fit_arm(arm, data, latest, legacy, plans, output, persist) for arm in arms
    ]
    selection = {
        r["arm"]["name"]: dict(
            epoch=r["best_epoch"], dev_checkpoint=r["dev_checkpoint"]
        )
        for r in results
    }
    write_json(output / "selection.json", selection)
    persist()
    confirm = confirmation(data, latest, legacy, results, output)
    report = dict(
        parity=parity,
        selection=selection,
        confirm=confirm,
        cohorts=dict(
            train=len(data.train), dev=len(data.dev), confirm=len(data.confirm)
        ),
        seeds=SEEDS,
        runtime=dict(seconds=perf_counter() - started, **runtime(device)),
    )
    write_json(output / "latest_l4.json", report)
    persist()
    return {"runtime": report["runtime"], "selection": selection, "parity": parity}


def full_validation(inputs, latest_root, output, legacy_source, persist):
    """Evaluate preselected L4 arms on all canonical validation queries."""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    latest_inputs = latest_root / "inputs"
    latest = read_checkpoint(latest_inputs / "latest.pt")
    native = read_checkpoint(latest_inputs / "sparse_val.pt")
    legacy = legacy_model_cls(legacy_source)
    legacy.architecture_version = "fafa-aligned-pair-cls-v11"
    data = LatestInputs(inputs, device, "val", {})
    rows = data.confirm
    if set(native["rows"]) != {r["sample"] for r in rows}:
        raise ValueError("The sparse VAL sample IDs differ from the canonical pack")
    for row in rows:
        saved = native["rows"][row["sample"]]
        pos = saved["positions"]
        if not torch.isin(pos, row["compute"]).all():
            raise ValueError("The sparse VAL pack contains unassigned context")
        row["compute"] = pos
        row["body"] = saved["body"].new_zeros(
            (*row["assignment"].shape, saved["body"].shape[-1])
        )
        row["body"][pos] = saved["body"]
        row["latest_h"] = saved["latest_h"]

    metrics, records = {}, []

    def collect(name, values, gain):
        recipe = Recipe("tanh", gain, V11_BOUNDED.center, V11_BOUNDED.std)
        scores = scores_for(rows, values, recipe)
        orders = [s.argsort(descending=True, stable=True) for s in scores]
        per_query = measurements(rows, orders)
        metrics[name] = summary(per_query, data.weights)
        records.extend(dict(system=name, **r) for r in per_query)
        print(json.dumps(dict(system=name, **metrics[name])), flush=True)

    for name, field, gain in (
        ("base", "latest_h", 0.0),
        ("latest_fixed", "latest_h", 0.16),
        ("latest_gain_012", "latest_h", 0.12),
        ("v11_bounded", "old_h", 0.16),
        ("prior_v12_bounded", "new_h", 0.16),
    ):
        collect(name, [r[field] for r in rows], gain)

    main_results = latest_root / "results"
    guard_results = latest_root / "guard/results"
    guard_selection = json.loads((guard_results / "selection.json").read_text())
    chosen_guard = max(
        guard_selection, key=lambda k: guard_selection[k]["dev_checkpoint"]
    )
    selected = [
        (main_results, k)
        for k in (
            "v12_topk_bounded",
            "v12_topk_raw_aux",
            "v11_attention_raw_aux",
            "latest_raw_aux",
        )
    ]
    selected.append((guard_results, chosen_guard))
    fixed = make_model(RCRModel, latest, device)
    fixed_h = data.rank_h(fixed, rows)
    error = torch.cat(
        [
            (got - row["latest_h"])[row["compute"]]
            for got, row in zip(fixed_h, rows, strict=True)
        ]
    ).abs()
    parity = dict(
        mae=error.mean().item(), p99=error.quantile(0.99).item(), max=error.max().item()
    )
    if parity["mae"] > 0.004 or parity["p99"] > 0.02:
        raise ValueError(f"Sparse latest context reconstruction failed: {parity}")
    collect("latest_sparse_replay", fixed_h, V11_BOUNDED.gain)
    del fixed, fixed_h

    for source, key in selected:
        saved = json.loads((source / f"{key}.json").read_text())
        arm = Arm(**saved["arm"])
        if arm.gain > V11_BOUNDED.gain:
            raise ValueError("Trial gain exceeds the sparse evaluation bound")
        for seed in SEEDS:
            name, model = restore_arm(arm, latest, legacy, device, seed, source)
            collect(name, data.rank_h(model, rows), arm.gain)
    report = dict(
        validation_queries=len(rows),
        candidates=native["candidates"],
        parity=parity,
        frozen_fda_max_error=native["max_binding_error"],
        frozen_fda_outliers=native["binding_outliers"],
        selected_guard=chosen_guard,
        metrics=metrics,
        runtime=dict(seconds=perf_counter() - started, **runtime(device)),
    )
    write_rows(output / "val_per_query.csv", records)
    write_json(output / "latest_val.json", report)
    persist()
    return {
        "runtime": report["runtime"],
        "parity": parity,
        "validation_queries": report["validation_queries"],
        "selected_guard": chosen_guard,
    }
