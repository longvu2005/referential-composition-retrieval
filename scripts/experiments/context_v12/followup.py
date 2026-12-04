"""Compare frozen context readouts and reciprocal losses on reviewed queries."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from time import perf_counter

import torch
import torch.nn.functional as F
from objectives import TEMPERATURE, Recipe, select
from pilot import (
    V11_BOUNDED,
    PilotInputs,
    archive_scores,
    evaluate,
    runtime,
    scale_for,
)
from torch import nn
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

from rcr.proposed.nn.model import RCRModel
from rcr.proposed.ranking import _reasoning_layout, normalize_fusion_scores

CAP = 0.12
EPOCHS = 10
SEEDS = (0, 21)
MINER_RANGE = Recipe("tanh", CAP, 0.0, 1.0)
RECIPROCAL_WEIGHT = 0.5


@dataclass(frozen=True)
class Arm:
    name: str
    view: str
    worst_direction: bool = False
    single_model: bool = False


ARMS = (
    Arm("score_features", "scalars"),
    Arm("cls", "cls"),
    Arm("cls_reciprocal", "cls", True),
    Arm("subjects", "late"),
    Arm("subjects_reciprocal", "late", True),
    Arm("early_subjects", "early"),
    Arm("v12_single_model", "late", single_model=True),
)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CaptureViews:
    """Read the frozen CLS, per-Subject person means and ordered pair token."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.hidden = model.reasoner.score[0].in_features
        self.captured = {}
        self.hooks = []

    def __enter__(self):
        for name in ("norm_out", "norm_cross", "pair_proj"):
            self.hooks.append(
                getattr(self.model.reasoner, name).register_forward_hook(
                    lambda _, __, value, key=name: self.captured.__setitem__(key, value)
                )
            )
        return self

    def __exit__(self, *exc):
        for hook in self.hooks:
            hook.remove()
        self.captured.clear()

    @torch.no_grad()
    def row(self, row, chunk_size=128):
        device = self.data.device
        width = len(row["binding"])
        # CLS, late (Subject 1, Subject 2, relation), early in the same order.
        tokens = torch.zeros(width, 7, self.hidden, device=device, dtype=torch.float16)
        present = torch.zeros(width, 3, device=device, dtype=torch.bool)
        logits = torch.zeros(width, device=device)
        if not len(row["compute"]):
            return tokens, present, logits.cpu()
        query = self.data.encode([row], self.model)
        _, roles, people = query.membership.shape
        if roles not in (1, 2):
            raise ValueError("Readout expects the benchmark's one or two Subjects")
        layout = _reasoning_layout(query)
        crops = layout.person_indices % people
        slot = layout.person_indices // people
        membership = query.membership.flatten()[layout.person_indices]
        role = F.one_hot(slot, num_classes=2).float()
        start = layout.person_offset
        stop = start + len(crops)
        early_rows = query.reference.shape[1] - roles * people + layout.person_indices
        two_roles = bool(row["ref"]["subjects"].sum() == 2)

        for positions in row["compute"].split(chunk_size):
            self.captured.clear()
            assignments = row["assignment"][positions]
            raw = self.data.forward(
                self.model,
                query.repeat_candidates(len(positions)),
                row["scene_rows"][positions],
                row["body"][positions],
                assignments,
                layout=layout,
            )
            indices = positions.to(device)
            matched = assignments.to(device)[:, crops] >= 0
            weights = (matched * membership)[..., None] * role
            count = weights.sum(dim=1)
            weights = (weights / count.clamp_min(1e-6)[:, None]).transpose(1, 2)
            late = self.captured["norm_out"]
            tokens[indices, 0] = late[:, 0].half()
            for offset, states in (
                (1, late[:, start:stop]),
                (4, self.captured["norm_cross"].index_select(1, early_rows)),
            ):
                tokens[indices, offset : offset + 2] = (weights @ states.float()).half()
            active = count > 0
            present[indices, :2] = active
            if two_roles:
                tokens[indices, 3] = late[:, -1].half()
                tokens[indices, 6] = self.captured["pair_proj"][:, 0].half()
                present[indices, 2] = active.all(1)
            logits.index_copy_(0, indices, raw)
        self.captured.clear()
        return tokens, present, logits.cpu()


class Readout(nn.Module):
    def __init__(self, arm, width, numeric_dim):
        super().__init__()
        self.arm = arm
        size = numeric_dim - int(arm.single_model)
        if arm.view != "scalars":
            size += width
        self.head = nn.Sequential(nn.Linear(size, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, tokens, present, numeric, coverage):
        if self.arm.single_model:
            numeric = numeric[..., :-1]
        if self.arm.view == "scalars":
            logits = self.head(numeric).squeeze(-1)
        elif self.arm.view == "cls":
            logits = self.head(torch.cat((tokens[:, 0].float(), numeric), -1))
            logits = logits.squeeze(-1)
        else:
            offset = 1 if self.arm.view == "late" else 4
            views = tokens[:, offset : offset + 3].float()
            features = torch.cat((views, numeric[:, None].expand(-1, 3, -1)), -1)
            terms = self.head(features).squeeze(-1)
            # Normalized soft minimum gives weak visible roles more influence.
            number = present.sum(1)
            valid = present | (number == 0)[:, None]
            logits = -0.4 * (
                (-terms / 0.4).masked_fill(~valid, -torch.inf).logsumexp(1)
                - number.clamp_min(1).float().log()
            )
            logits = logits.masked_fill(number == 0, 0.0)
        return CAP * coverage * logits.tanh()


def numeric_features(row, h11, h12):
    coarse = (
        row["coarse_z"]
        if "coarse_z" in row
        else normalize_fusion_scores(row["coarse"], row["coarse"].isfinite())
    )
    members = row["ref"]["membership"] > 0
    covered = row["coverage"]
    return torch.stack(
        (
            row["binding"],
            covered,
            row["s0"].nan_to_num(neginf=0),
            coarse.nan_to_num(neginf=0),
            h12,
            torch.full_like(covered, int(members.sum(1).max())),
            torch.full_like(covered, len(members)),
            h11,
        ),
        -1,
    )


@dataclass
class Evidence:
    tokens: torch.Tensor
    present: torch.Tensor
    numeric: torch.Tensor
    coverage: torch.Tensor
    base: torch.Tensor
    original: torch.Tensor
    single: torch.Tensor
    offsets: list

    def score(self, model, choice):
        extra = model(
            self.tokens[choice],
            self.present[choice],
            self.numeric[choice],
            self.coverage[choice],
        )
        h = self.single if model.arm.single_model else self.original
        return self.base[choice] + h[choice] + extra, h[choice] + extra


def evidence(rows, features, h11, stats, device):
    h12 = [row[-1] for row in features]
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row["binding"]))
    numeric = torch.cat(
        [numeric_features(r, a, b) for r, a, b in zip(rows, h11, h12, strict=True)]
    )
    numeric = (
        (numeric - torch.tensor(stats["mean"])) / torch.tensor(stats["std"])
    ).clamp(-8, 8)
    c = torch.cat([r["coverage"] for r in rows])
    return Evidence(
        torch.cat([x[0] for x in features]),
        torch.cat([x[1] for x in features]),
        numeric.to(device),
        c.to(device),
        torch.cat([r["s0"] for r in rows]).to(device),
        V11_BOUNDED.residual(torch.cat(h11), c).to(device),
        Recipe("tanh", 0.16, *stats["scale_v12"])
        .residual(torch.cat(h12), c)
        .to(device),
        offsets,
    )


def archive_error(rows, h, field):
    error = torch.cat([a - r[field] for a, r in zip(h, rows, strict=True)]).abs()
    result = dict(
        mae=error.mean().item(), p99=error.quantile(0.99).item(), pairs=len(error)
    )
    if result["mae"] > 0.004 or result["p99"] > 0.02:
        raise ValueError(f"Archived {field} differs from pilot forward: {result}")
    return result


def sampling_plan(rows, contrasts, bank, weights, seed, epoch):
    rng = torch.Generator().manual_seed(1981 + 241 * seed + 281 * epoch)
    order = torch.randperm(len(rows), generator=rng)
    batches = order.split(32)
    quads = torch.randperm(len(contrasts), generator=rng).tensor_split(len(batches))
    names = {r["sample"]: i for i, r in enumerate(rows)}
    counts = Counter(r["case"] for r in rows)
    case_weights = {
        key: (1 + 4 * val / sum(weights.values())) / counts[key]
        for key, val in weights.items()
    }
    anchor = (bank.base + bank.original).cpu()
    result = []
    for batch, take in zip(batches, quads, strict=True):
        pairs, scale = [], []
        for i in batch.tolist():
            row, start, end = rows[i], bank.offsets[i], bank.offsets[i + 1]
            p, n = select(row, anchor[start:end], MINER_RANGE, "targeted", rng)
            if not len(p) or not len(n):
                raise ValueError("TRAIN row lacks sampled positive/negative pairs")
            edges = torch.cartesian_prod(p + start, n + start).reshape(-1, 2)
            pairs.append(edges)
            scale.extend([case_weights[row["case"]] / len(edges)] * len(edges))
        groups = []
        for j in take.tolist():
            a, p, n, b, u, v, _ = contrasts[j]
            sa, sb = bank.offsets[names[a]], bank.offsets[names[b]]
            groups.append((sa + p, sa + n, sb + u, sb + v))
        pairs = torch.cat(pairs)
        groups = torch.tensor(groups, dtype=torch.long).reshape(-1, 4)
        used, inverse = torch.cat((pairs.flatten(), groups.flatten())).unique(
            return_inverse=True
        )
        pair_local = inverse[: pairs.numel()].reshape_as(pairs)
        quad_local = inverse[pairs.numel() :].reshape_as(groups)
        scale = torch.tensor(scale)
        result.append(
            tuple(
                x.to(bank.base.device)
                for x in (used, pair_local, quad_local, scale / scale.sum())
            )
        )
    return result


def reciprocal_loss(scores, groups, worst_direction):
    p, n, u, v = scores[groups].unbind(1)
    losses = F.softplus(torch.stack((n - p, v - u), dim=1) / TEMPERATURE)
    if worst_direction:
        losses = 0.25 * ((losses / 0.25).logsumexp(dim=1) - 0.6931471805599453)
    return losses.mean()


@torch.no_grad()
def ranks(model, bank):
    scores, context = [], []
    for start in range(0, len(bank.base), 4096):
        s, h = bank.score(model, slice(start, start + 4096))
        scores.append(s.cpu())
        context.append(h.cpu())
    lengths = [b - a for a, b in zip(bank.offsets[:-1], bank.offsets[1:], strict=True)]
    return torch.cat(scores).split(lengths), torch.cat(context).split(lengths)


def fit(arm, seed, plans, train, dev, rows, weights, *, model_class=Readout):
    torch.manual_seed(seed)
    model = model_class(arm, train.tokens.shape[-1], train.numeric.shape[-1]).to(
        train.base.device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    states, history = [], []
    for epoch, batches in enumerate(plans, 1):
        model.train()
        epoch_loss = []
        for candidates, pairs, quads, scale in batches:
            s, h = train.score(model, candidates)
            margin = (s[pairs[:, 1]] - s[pairs[:, 0]]) / TEMPERATURE
            loss = (F.softplus(margin) * scale).sum()
            if len(quads):
                loss = loss + RECIPROCAL_WEIGHT * reciprocal_loss(
                    s, quads, arm.worst_direction
                )
            anchor = train.single if arm.single_model else train.original
            loss = loss + 0.015 * ((h - anchor[candidates]) / CAP).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            epoch_loss.append(loss.detach())
        model.eval()
        scores, _ = ranks(model, dev)
        orders = [s.argsort(descending=True, stable=True) for s in scores]
        metrics = summary(measurements(rows, orders), weights)
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        states.append(state)
        history.append(
            dict(epoch=epoch, loss=torch.stack(epoch_loss).mean().item(), **metrics)
        )
    print(
        json.dumps(
            dict(
                arm=arm.name,
                seed=seed,
                dev=[round(r["checkpoint"], 6) for r in history],
            )
        ),
        flush=True,
    )
    return states, history


def trial_models(lock, output, device, *, model_class=Readout):
    for entry in lock["selected"]:
        name = entry["system"]
        path = output / entry["weight_file"]
        if file_sha(path) != entry["sha256"]:
            raise ValueError("A locked readout checkpoint changed")
        model = model_class(
            Arm(**entry["arm"]),
            lock["hidden"],
            lock["stats"].get("numeric_dim", len(lock["stats"]["mean"])),
        )
        model.load_state_dict(read_checkpoint(path))
        yield name, model.to(device).eval()


def baselines(rows, scale_v12):
    context = {
        "v11_bounded": [r["old_h"] for r in rows],
        "v12_archived": [r["new_h"] for r in rows],
        "v12_bounded": [r["new_h"] for r in rows],
    }
    scores = {
        "v11_bounded": [
            V11_BOUNDED.score(r["s0"], r["old_h"], r["coverage"]) for r in rows
        ],
        "v12_archived": archive_scores(rows, "v12"),
        "v12_bounded": [
            Recipe("tanh", 0.16, *scale_v12).score(r["s0"], r["new_h"], r["coverage"])
            for r in rows
        ],
    }
    return scores, context


def write_cohort(rows, scores, h, weights, contrasts, cohort, output):
    metrics, records, orders = {}, [], {}
    for name, value in scores.items():
        metrics[name], by_query = evaluate(rows, value, h[name], weights, contrasts)
        records.extend(dict(cohort=cohort, system=name, **r) for r in by_query)
        if cohort == "val":
            orders[name] = (
                torch.stack(value).argsort(dim=1, descending=True, stable=True).int()
            )
    if orders:
        atomic_torch(
            output / "val_shortlist_orders.pt",
            dict(
                sample_ids=[r["sample"] for r in rows],
                orders=orders,
            ),
        )
    write_rows(output / f"{cohort}_per_query.csv", records)
    return metrics


def select_heads(arms, model_class, data, manifest, train, dev, output):
    plans = {
        seed: [
            sampling_plan(
                data.train,
                manifest["train_quads"],
                train,
                data.weights,
                seed,
                epoch,
            )
            for epoch in range(1, EPOCHS + 1)
        ]
        for seed in SEEDS
    }
    selected, history = [], {}
    for arm in arms:
        attempts = [
            fit(
                arm,
                seed,
                plans[seed],
                train,
                dev,
                data.dev,
                data.weights,
                model_class=model_class,
            )
            for seed in SEEDS
        ]
        curves = [rows for _, rows in attempts]
        best = max(range(EPOCHS), key=lambda i: sum(r[i]["checkpoint"] for r in curves))
        history[arm.name] = dict(
            seeds=list(SEEDS),
            selected_epoch=best + 1,
            epochs=curves,
            dev_checkpoint=sum(r[best]["checkpoint"] for r in curves) / len(curves),
        )
        for seed, (states, curve) in zip(SEEDS, attempts, strict=True):
            key = f"{arm.name}_seed{seed}"
            path = output / f"{key}.pt"
            atomic_torch(path, states[best])
            selected.append(
                dict(
                    system=key,
                    arm=asdict(arm),
                    seed=seed,
                    epoch=best + 1,
                    dev_checkpoint=curve[best]["checkpoint"],
                    weight_file=path.name,
                    sha256=file_sha(path),
                )
            )
    primary = max(history, key=lambda k: history[k]["dev_checkpoint"])
    return selected, history, primary


def screen(inputs, output, legacy, manifest, persist):
    device = torch.device("cuda")
    start = perf_counter()
    meta = read_checkpoint(inputs / "mining_expanded.pt")
    data = PilotInputs(inputs, device, "confirm", meta, expanded=True)
    ckpt = read_checkpoint(inputs / "v12.pt")
    model = make_model(RCRModel, ckpt, device)
    model.requires_grad_(False)
    old = read_checkpoint(inputs / "v11.pt")
    cls = legacy_model_cls(legacy)
    cls.architecture_version = old["architecture_version"]
    v11 = make_model(cls, old, device)
    old_train = data.rank_h(v11, data.train)
    del v11
    with CaptureViews(model, data) as capture:
        train_views = [capture.row(row) for row in data.train]
        dev_views = [capture.row(row) for row in data.dev]
        old_dev = [r["old_h"] for r in data.dev]
        repro = archive_error(data.dev, [x[-1] for x in dev_views], "new_h")
        print(f"Reproduced DEV context {repro}", flush=True)
        numeric = torch.cat(
            [
                numeric_features(row, h, views[-1])[
                    row["known"] & (row["coverage"] > 0)
                ]
                for row, h, views in zip(
                    data.train, old_train, train_views, strict=True
                )
            ]
        )
        stats = dict(
            mean=numeric.mean(0).tolist(),
            std=numeric.std(0, unbiased=False).clamp_min(0.01).tolist(),
            scale_v12=scale_for(data.train, [x[-1] for x in train_views]),
        )
        train = evidence(data.train, train_views, old_train, stats, device)
        dev = evidence(data.dev, dev_views, old_dev, stats, device)
        del train_views, dev_views
        selected, history, primary = select_heads(
            ARMS, Readout, data, manifest, train, dev, output
        )
        lock = dict(
            selected=selected,
            stats=stats,
            hidden=capture.hidden,
            primary=primary,
            manifest=manifest,
            cap=CAP,
            epochs=EPOCHS,
            reciprocal_weight=RECIPROCAL_WEIGHT,
            dev_albums=sorted({r["album"] for r in data.dev}),
        )
        write_json(output / "selection.json", lock)
        write_json(output / "train_history.json", history)
        persist()
        specs, h = baselines(data.dev, stats["scale_v12"])
        for name, head in trial_models(lock, output, device):
            specs[name], h[name] = ranks(head, dev)
        dev_metrics = write_cohort(data.dev, specs, h, data.weights, (), "dev", output)
        del train, dev

        # Every epoch and primary arm was locked before computing CONFIRM results.
        conf_views = [capture.row(row) for row in data.confirm]
        confirm_error = archive_error(
            data.confirm, [x[-1] for x in conf_views], "new_h"
        )
        conf = evidence(
            data.confirm, conf_views, [r["old_h"] for r in data.confirm], stats, device
        )
        specs, h = baselines(data.confirm, stats["scale_v12"])
        for name, head in trial_models(lock, output, device):
            specs[name], h[name] = ranks(head, conf)
        metrics = write_cohort(
            data.confirm,
            specs,
            h,
            data.weights,
            meta["contrasts"]["confirm"],
            "confirm",
            output,
        )
    report = dict(
        metrics=metrics,
        dev=dev_metrics,
        runtime=runtime(device),
        selection=lock,
        val_case_weights=data.weights,
        seconds=perf_counter() - start,
        reconstruction=dict(dev=repro, confirm=confirm_error),
    )
    write_json(output / "screen.json", report)
    persist()
    return dict(runtime=report["runtime"], seconds=report["seconds"], primary=primary)


@torch.no_grad()
def full_validation(inputs, output, persist):
    start = perf_counter()
    device = torch.device("cuda")
    lock = json.loads((output / "selection.json").read_text())
    protocol = read_checkpoint(inputs / "val_protocol.pt")
    if protocol["val_sha256"] != lock["manifest"]["val_sha256"]:
        raise ValueError("VAL split differs from the locked pilot")
    data = PilotInputs(inputs, device, "val", {})
    rows = data.confirm
    stats = lock["stats"]
    scores, h = baselines(rows, stats["scale_v12"])
    heads = list(trial_models(lock, output, device))
    for name, _ in heads:
        scores[name], h[name] = [], []
    frozen = make_model(RCRModel, read_checkpoint(inputs / "v12.pt"), device)
    frozen.requires_grad_(False)
    reconstructed = []
    role_support = {}
    with CaptureViews(frozen, data) as capture:
        for i, row in enumerate(rows, 1):
            view = capture.row(row)
            reconstructed.append(view[-1])
            if len(row["ref"]["subjects"]) == 2:
                both = view[1][:, 2].cpu()
                covered = row["coverage"] > 0
                positive = row["full"]
                counts = role_support.setdefault(row["case"], Counter())
                counts.update(
                    {
                        "queries": 1,
                        "positive_in_top_m": int(positive.sum()),
                        "positive_with_match": int((positive & covered).sum()),
                        "positive_with_both_subjects": int((positive & both).sum()),
                        "queries_with_at_least_one_both_subject_positive": int(
                            (positive & both).any()
                        ),
                    }
                )
            bank = evidence([row], [view], [row["old_h"]], stats, device)
            for name, head in heads:
                s, context = bank.score(head, slice(None))
                scores[name].append(s.cpu())
                h[name].append(context.cpu())
            if i % 256 == 0:
                print(f"Scored {i}/{len(rows)} VAL queries", flush=True)
    error = archive_error(rows, reconstructed, "new_h")
    metrics = write_cohort(
        rows, scores, h, data.weights, protocol["contrasts"], "val", output
    )
    report = dict(
        metrics=metrics,
        val_case_weights=data.weights,
        runtime=runtime(device),
        seconds=perf_counter() - start,
        selection=lock,
        reconstruction=error,
        role_support=role_support,
        protocol={k: v for k, v in protocol.items() if k != "contrasts"},
    )
    write_json(output / "val.json", report)
    persist()
    return dict(runtime=report["runtime"], seconds=report["seconds"])


def run(inputs, output, legacy, phase, persist):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if "NVIDIA L4" != torch.cuda.get_device_name():
        raise ValueError(f"Expected NVIDIA L4, got {torch.cuda.get_device_name()}")
    manifest = json.loads((output.parent / "train_contrasts.json").read_text())
    for name, expected in manifest["checkpoint_sha256"].items():
        if file_sha(inputs / f"{name}.pt") != expected:
            raise ValueError("Archived checkpoint changed")
    for name, expected in manifest["input_sha256"].items():
        if file_sha(inputs / name) != expected:
            raise ValueError(f"Pilot pack changed for {name}")
    output.mkdir(parents=True, exist_ok=True)
    if phase == "screen":
        return screen(inputs, output, legacy, manifest, persist)
    if phase == "val":
        return full_validation(inputs, output, persist)
    if phase == "geometry":
        from geometry_followup import run_geometry

        return run_geometry(
            inputs, output.parent / "geometry" / "results", legacy, manifest, persist
        )
    raise ValueError(f"Unknown pilot phase {phase}")
