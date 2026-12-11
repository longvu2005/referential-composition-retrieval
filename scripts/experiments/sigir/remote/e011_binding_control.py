"""Audit the person-binding intervention without rotating through padding."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

try:
    from . import fusion_fit2 as evaluation
    from . import person_fit
except ImportError:
    import fusion_fit2 as evaluation
    import person_fit


COLUMNS = (0, 1, 2)
PERMUTATION_SEEDS = (11, 23, 47, 89)
FOLDS = 5
BATCH = 96


def read_runs(person_dir, pack_dir, cohort):
    packs = evaluation.load(pack_dir, cohort)
    runs = []
    for seed, pack in zip((0, 21), packs, strict=True):
        slim = torch.load(person_dir / f"{cohort}-{seed}.pt", weights_only=True)
        columns = [pack["names"].index(name) for name in person_fit.IMAGE]
        if slim["pairs"].shape[:2] != pack["base_d"].shape:
            raise ValueError(
                "Shortlist shape differs between the person and score packs"
            )
        runs.append(
            {
                **slim,
                "base": pack["base_d"],
                "image": pack["x"][..., columns],
                "full": pack["full"],
            }
        )
    if not all(np.array_equal(packs[0][k], packs[1][k]) for k in ("cases", "albums")):
        raise ValueError("D seeds must share query order and album blocks")
    return packs, runs


def standardization(runs, keep, device):
    pairs, images = [], []
    for run in runs:
        valid = run["valid"][keep, :, None] & run["reference"][keep, None, :, None]
        pairs.append(run["pairs"][keep][valid][:, COLUMNS].float())
        images.append(run["image"][keep].flatten(0, 1))

    def moments(parts):
        values = torch.cat(parts)
        mean, std = torch.std_mean(values, dim=0)[::-1]
        return mean.to(device), std.clamp_min(1e-6).to(device)

    return moments(pairs), moments(images)


def positive_pair_loss(scores, full):
    """Same pairwise objective, materializing rows with a positive only."""
    query, candidate = full.nonzero(as_tuple=True)
    differences = scores[query, candidate, None] - scores[query]
    mask = ~full[query]
    total = (F.softplus(-differences) * mask).sum(-1)
    positives = full.sum(-1)
    denominator = positives * (full.shape[-1] - positives)
    per_query = scores.new_zeros(scores.shape[0]).index_add(0, query, total)
    return (per_query / denominator.clamp_min(1)).sum() / (
        denominator > 0
    ).sum().clamp_min(1)


def score_inputs(model, run, index, stats, device, transform=None):
    pairs = run["pairs"][index].float().to(device)
    valid = run["valid"][index].to(device)
    reference = run["reference"][index].to(device)
    if transform is not None:
        pairs = transform(pairs, valid)
    image = (run["image"][index].to(device) - stats[1][0]) / stats[1][1]
    return run["base"][index].to(device) + model(
        pairs, valid, reference, stats[0], image
    )


def fit(model, runs, keep, stats, device, seed, steps):
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    pool = keep.nonzero().flatten().to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        loss = 0.0
        for run in runs:
            index = pool[
                torch.randperm(len(pool), generator=rng, device=device)[:BATCH]
            ].cpu()
            scores = score_inputs(model, run, index, stats, device)
            loss += positive_pair_loss(scores, run["full"][index].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if not bool(torch.isfinite(loss)):
        raise ValueError("Non-finite fit loss")
    return model.eval()


def permute_real_people(pairs, valid, rng, *, condition_only):
    """Rotate among exactly the valid slots. Padding and singletons stay fixed."""
    n = valid.sum(-1, keepdim=True)
    offset = (
        torch.rand(n.shape, generator=rng, device=pairs.device) * (n - 1).clamp_min(0)
    ).long() + 1
    order = valid.to(torch.int8).argsort(dim=-1, descending=True, stable=True)
    rank = order.argsort(dim=-1)
    source = order.gather(-1, (rank + offset) % n.clamp_min(1))
    positions = torch.arange(pairs.shape[-2], device=pairs.device)
    source = torch.where(valid, source, positions)
    index = source[:, :, None, :, None].expand_as(pairs)
    if condition_only:
        permuted = pairs.clone()
        permuted[..., 1:3] = pairs[..., 1:3].gather(3, index[..., 1:3])
        return permuted
    return pairs.gather(3, index)


def padded_rotation(pairs, _valid):
    rotated = pairs.clone()
    rotated[..., 1:3] = pairs[..., 1:3].roll(1, dims=3)
    return rotated


@torch.no_grad()
def score_interventions(model, run, held, stats, device):
    transforms = {"bound": None, "legacy_padding": padded_rotation}
    for seed in PERMUTATION_SEEDS:
        rng = torch.Generator(device=device).manual_seed(seed)
        transforms[f"valid_{seed}"] = lambda x, v, g=rng: permute_real_people(
            x, v, g, condition_only=True
        )
    rng = torch.Generator(device=device).manual_seed(PERMUTATION_SEEDS[0])
    transforms["sham"] = lambda x, v: permute_real_people(
        x, v, rng, condition_only=False
    )
    result = {key: [] for key in transforms}
    for index in held.nonzero().flatten().split(32):
        for key, transform in transforms.items():
            result[key].append(
                score_inputs(model, run, index, stats, device, transform).cpu()
            )
    return {key: torch.cat(scores) for key, scores in result.items()}


def paired_report(packs, scores):
    values = {name: evaluation.seed_mean(packs, rank) for name, rank in scores.items()}
    cases, albums = packs[0]["cases"], packs[0]["albums"]
    valid_only = [values.pop(f"valid_{seed}") for seed in PERMUTATION_SEEDS]
    values["valid_people_only"] = {
        k: np.mean([draw[k] for draw in valid_only], axis=0) for k in valid_only[0]
    }
    report = {"metrics": {k: evaluation.summarize(v, cases) for k, v in values.items()}}
    report["per_rotation_full_map"] = [100 * v["full_ap"].mean() for v in valid_only]
    report["bound_minus_control_pp"] = {}
    for control in ("valid_people_only", "legacy_padding", "sham"):
        diff = values["bound"]["full_ap"] - values[control]["full_ap"]
        slices = {c: cases == c for c in evaluation.CASES}
        report["bound_minus_control_pp"][control] = {
            "Full AP": evaluation.paired_ci(diff, albums),
            "Same-ID AP": evaluation.paired_ci(
                values["bound"]["same_id_ap"] - values[control]["same_id_ap"], albums
            ),
            **{c: evaluation.paired_ci(diff[m], albums[m]) for c, m in slices.items()},
        }
    report["sham_max_abs_score_delta"] = max(
        float((a - b).abs().max())
        for a, b in zip(scores["bound"], scores["sham"], strict=True)
    )
    if report["sham_max_abs_score_delta"] > 1e-5:
        raise ValueError("A whole-person permutation changed the score")
    return report


def write_report(path, report):
    partial = path.with_suffix(".partial.json")
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("person", "packs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--transfer-dev", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    packs, train = read_runs(args.person, args.packs, "train")
    _, group = np.unique(packs[0]["albums"], return_inverse=True)
    fold_ids = torch.from_numpy(group % FOLDS)
    held_scores = {}

    def train_model(keep):
        torch.manual_seed(0)
        model = person_fit.SetConjunction(COLUMNS, len(person_fit.IMAGE)).to(device)
        stats = standardization(train, keep, device)
        return fit(model, train, keep, stats, device, 0, args.steps), stats

    for fold in range(FOLDS):
        held = fold_ids == fold
        model, stats = train_model(~held)
        for i, run in enumerate(train):
            for name, rank in score_interventions(
                model, run, held, stats, device
            ).items():
                if name not in held_scores:
                    held_scores[name] = [torch.empty_like(r["base"]) for r in train]
                held_scores[name][i][held] = rank
        print(f"Completed TRAIN folds {fold + 1}/{FOLDS}", flush=True)
    report = {
        "steps": args.steps,
        "batch_per_seed": BATCH,
        "fit_seed": 0,
        "D_seeds": [0, 21],
        "permutation_seeds": PERMUTATION_SEEDS,
        "torch": torch.__version__,
        "device": str(device),
        "train_crossfit": paired_report(packs, held_scores),
    }
    write_report(args.output, report)
    if args.transfer_dev:
        dev_packs, dev = read_runs(args.person, args.packs, "dev")
        model, stats = train_model(torch.ones_like(fold_ids, dtype=torch.bool))
        per_seed = [
            score_interventions(
                model,
                run,
                torch.ones(len(run["base"]), dtype=torch.bool),
                stats,
                device,
            )
            for run in dev
        ]
        report["dev_transfer"] = paired_report(
            dev_packs, {k: [d[k] for d in per_seed] for k in per_seed[0]}
        )
        write_report(args.output, report)


if __name__ == "__main__":
    main()
