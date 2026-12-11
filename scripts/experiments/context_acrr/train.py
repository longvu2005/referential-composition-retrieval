"""Fit ACRR on canonical TRAIN, with auditable exhaustive or update-matched arms."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from scripts.experiments.context_acrr.banks import (
    Evidence,
    assignment_mask,
    slot_tensor,
    subject_tensor,
)
from scripts.experiments.context_acrr.model import (
    ACRR,
    TEXT_READERS,
    VISUAL_READERS,
    assignment_readings,
)
from scripts.experiments.context_acrr.text_cache import rename_two

LOSS_ARMS = ("all", "semantic", "semantic-text", "binding", "verified-only")


def nested_queries(rows, size, seed):
    """Deterministic strata by case, with common subsets across model seeds."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["case"]].append(i)
    keys = sorted(groups)
    orders = [rng.permutation(groups[case]) for case in keys]
    priority = [
        (j / len(order), int(i)) for order in orders for j, i in enumerate(order)
    ]
    return [i for _, i in sorted(priority)[:size]]


class Supervision:
    def __init__(self, plan, bank, size, subset_seed, flags):
        if plan["audit"]["split"] != "train":
            raise ValueError("ACRR optimization accepts only canonical TRAIN plans")
        selected = nested_queries(plan["queries"], size, subset_seed)
        self.rows = [plan["queries"][i] for i in selected]
        self.owner = subject_tensor([row["subject_ids"] for row in self.rows])
        self.arities = subject_tensor([row["expected"] for row in self.rows])
        self.text = torch.tensor([bank.texts[row["text"]] for row in self.rows])
        self.cases = Counter(row["case"] for row in self.rows)
        images, allocations, obs_query = [], [], []
        comparisons, rewrites, swaps = [], [], []
        sample_weights, targets = [], []
        for q, row in enumerate(self.rows):
            case_weight = len(self.rows) / (len(self.cases) * self.cases[row["case"]])
            pos, neg = [], []
            target = None
            for image, kind, slots in row["records"]:
                is_pos = kind == "positive"
                if not is_pos and (
                    flags == "binding"
                    or flags == "verified-only"
                    and kind == "catalog_preference"
                ):
                    continue
                obs = len(images)
                images.append(bank.gallery[image])
                allocations.append(slots)
                obs_query.append(q)
                if is_pos:
                    pos.append(obs)
                else:
                    neg.append((obs, 1.0 if kind == "explicit_negative" else 0.35))
                if image == row["target"]:
                    target = obs
            targets.append(target)
            if flags != "binding":
                mass = len(pos) + sum(w for _, w in neg)
                comparisons.extend((obs, obs, False) for obs in pos)
                sample_weights.extend(case_weight / mass for _ in pos)
                for j, (obs, weight) in enumerate(neg):
                    comparisons.append((pos[j % len(pos)], obs, True))
                    sample_weights.append(case_weight * weight / mass)
            review = row["review"]
            if review and flags != "semantic":
                if flags != "binding":
                    rewrites.append((target, bank.texts[review["negative_change"]]))
                parts = allocations[target]
                if (
                    review["pure_swap"]
                    and flags in {"all", "binding", "verified-only"}
                    and len(parts) == 2
                    and len(parts[0]) == len(parts[1])
                    and all(i >= 0 for role in parts for i in role)
                ):
                    swaps.append((target, bank.texts[review["negative_change"]]))
        self.images = torch.tensor(images)
        self.obs_query = torch.tensor(obs_query)
        self.slots = slot_tensor(allocations)
        self.positive_support = self.slots.ge(0).any((1, 2))
        self.rewrites = torch.tensor(rewrites, dtype=torch.long).reshape(-1, 2)
        self.swaps = torch.tensor(swaps, dtype=torch.long).reshape(-1, 2)
        self.comparisons = torch.tensor(comparisons, dtype=torch.long).reshape(-1, 3)
        self.weights = torch.tensor(sample_weights)
        self.targets = targets
        self.crossovers = []
        if flags == "all":
            by_qid = {row["qid"]: i for i, row in enumerate(self.rows)}
            for group in plan["crossovers"]:
                if group["sample_id"] in by_qid:
                    q = by_qid[group["sample_id"]]
                    self.crossovers.append(
                        {
                            "q": q,
                            "images": [bank.gallery[im] for im, _ in group["records"]],
                            "slots": [slots for _, slots in group["records"]],
                            "texts": [bank.texts[t] for t in group["texts"]],
                            "diagonal": group["labels"][0] == "true",
                        }
                    )
        if not bool(bank.available[self.images].all()):
            raise ValueError("supervision references images outside the visual cache")
        lengths = bank.counts[self.images]
        self.work = lengths[self.comparisons[:, :2]].max(1).values.numpy()

    def batches(self, rng, batch_size):
        """Shuffle batch order while keeping highly crowded scenes in small batches."""
        groups = np.digitize(self.work, [5, 9, 17, 33, 65, 129])
        batches = []
        for group in np.unique(groups):
            rows = rng.permutation(np.flatnonzero(groups == group))
            size = max(12, batch_size // (2 ** max(0, int(group) - 1)))
            batches.extend(
                torch.from_numpy(rows[i : i + size]) for i in range(0, len(rows), size)
            )
        return [batches[i] for i in rng.permutation(len(batches))]


def gather(indices, table, bank, model, *, alternative=None, swap=False, rename=False):
    questions = table.obs_query[indices]
    texts = table.text[questions] if alternative is None else alternative
    owners, arities = table.owner[questions], table.arities[questions]
    if alternative is None:
        unique, inverse = questions.unique(return_inverse=True)
        language = bank.text(table.text[unique], table.owner[unique])
        encoded = model.encode_text(
            *language, table.arities[unique].gt(0).to(bank.device)
        )
        encoded = tuple(
            x[inverse.to(bank.device)] if x is not None else None for x in encoded
        )
    else:
        if rename:
            owners = 3 - owners
        encoded = model.encode_text(
            *bank.text(texts, owners), arities.gt(0).to(bank.device)
        )
    person, scene, position, valid = bank.world(table.images[indices])
    unary, pair = model.kernels(encoded, person, scene, position)
    assigned = assignment_mask(table.slots[indices], valid)
    expected = arities.to(bank.device)
    readings = assignment_readings(unary, pair, assigned, expected, valid)
    counterfactual = (
        assignment_readings(unary, pair, assigned.flip(1), expected, valid)
        if swap
        else None
    )
    return readings, bank.native_score(scene, texts), counterfactual


def crossover_loss(groups, table, bank, model, native_weight, *, strict):
    q = torch.tensor([row["q"] for row in groups for _ in range(4)])
    image = torch.tensor([i for row in groups for i in row["images"] for _ in range(2)])
    text = torch.tensor([i for row in groups for i in row["texts"] * 2])
    slots = slot_tensor(
        [slot for row in groups for slot in row["slots"] for _ in range(2)]
    )
    person, scene, coords, mask = bank.world(image)
    scores = model(
        *bank.text(text, table.owner[q]),
        person,
        scene,
        coords,
        assignment_mask(slots, mask),
        table.arities[q].to(bank.device),
        mask,
    ).residual
    scores = (scores + native_weight * bank.native_score(scene, text)).reshape(-1, 2, 2)
    diagonal = torch.tensor([row["diagonal"] for row in groups], device=scores.device)
    return image_crossover_objective(scores, diagonal, strict=strict)


def image_crossover_objective(scores, diagonal, *, strict):
    """Align the four cells with the verified positive diagonal before scoring."""
    scores = torch.where(diagonal[:, None, None], scores, scores.flip(-1))
    if strict:
        return strict_crossover_loss(scores)
    contrast = scores[:, 0, 0] + scores[:, 1, 1] - scores[:, 0, 1] - scores[:, 1, 0]
    return F.softplus(-contrast).mean()


def strict_crossover_loss(scores):
    """Require each verified diagonal score to beat both off-diagonal scores."""
    correct = scores.diagonal(dim1=-2, dim2=-1)
    wrong = scores.flip(-1).diagonal(dim1=-2, dim2=-1)
    return F.softplus(wrong[:, None, :] - correct[:, :, None]).mean()


def audit_seen(table, seen, rewrites, swaps, bank, image_groups, rename_obs):
    rows = table.comparisons[seen]
    image_obs = rows[:, :2].flatten().unique()
    semantic = rows[rows[:, 2].bool()]
    positive = rows[~rows[:, 2].bool(), 0]
    paired_support = table.positive_support[semantic[:, :2]].any(1)
    binding_obs = table.swaps[swaps, 0]
    text_obs = table.rewrites[rewrites, 0]
    seen_obs = torch.cat((image_obs, text_obs, binding_obs, rename_obs)).unique()
    questions = set(table.obs_query[seen_obs].tolist())
    questions.update(group["q"] for group in image_groups)
    image_indices = set(table.images[seen_obs].tolist())
    image_indices.update(image for group in image_groups for image in group["images"])
    ids = list(bank.gallery)
    return {
        "queries_with_loss": len(questions),
        "case_queries_with_loss": dict(
            Counter(table.rows[i]["case"] for i in questions)
        ),
        "unique_images_with_loss": len(image_indices),
        "reference_albums_with_loss": len(
            {table.rows[i]["reference"].split("_")[0] for i in questions}
        ),
        "target_albums_with_loss": len({ids[i].split("_")[0] for i in image_indices}),
        "album_components_with_loss": len(
            {table.rows[i]["component"] for i in questions}
        ),
        "full_positive_rows_in_loss": len(positive),
        "full_positive_rows_with_visible_assignment": int(
            table.positive_support[positive].sum()
        ),
        "semantic_image_pairs_in_loss": len(semantic),
        "semantic_image_pairs_with_visible_assignment": int(paired_support.sum()),
        "verified_text_pairs_in_loss": int(rewrites.sum()),
        "verified_text_pairs_with_visible_assignment": int(
            table.positive_support[text_obs].sum()
        ),
        "pure_assignment_pairs_in_loss": int(swaps.sum()),
        "verified_2x2_groups_in_loss": len(image_groups),
    }


def fit(args, bank, plan):
    started = perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    spec = {
        "width": args.width,
        "text_reader": args.text_reader,
        "reader": args.reader,
        "coordinates": not args.no_coordinates,
    }
    if args.relative_coordinates:
        spec["relative_coordinates"] = True
    model = ACRR(**spec).to(bank.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    table = Supervision(plan, bank, args.size, args.subset_seed, args.loss)
    seen = torch.zeros(len(table.comparisons), dtype=torch.bool)
    seen_rewrite = torch.zeros(len(table.rewrites), dtype=torch.bool)
    seen_swap = torch.zeros(len(table.swaps), dtype=torch.bool)
    image_groups = table.crossovers if args.image_crossover != "off" else []
    seen_image_crossover = torch.zeros(len(image_groups), dtype=torch.bool)
    image_crossover_rng = np.random.default_rng(args.seed)
    renamings = []
    if args.renaming_text:
        for row, target in zip(table.rows, table.targets, strict=True):
            if row["subject_ids"] == [1, 2]:
                renamed = rename_two(row["text"])
                if renamed != row["text"]:
                    renamings.append((target, bank.texts[renamed]))
    renamings = torch.tensor(renamings, dtype=torch.long).reshape(-1, 2)
    seen_rename = torch.zeros(len(renamings), dtype=torch.bool)
    rename_rng = np.random.default_rng(args.seed)
    objective_native = args.native_weight if args.combined_loss else 0.0
    step = 0
    start_loss, end_loss = [], []
    for epoch in range(args.epochs if not args.updates else args.updates):
        batches = table.batches(rng, args.batch)
        if not batches:
            batches = [None] * max(
                1, (len(table.swaps) + args.verified_batch - 1) // args.verified_batch
            )
        rewrite_order = torch.from_numpy(rng.permutation(len(table.rewrites)))
        swap_order = torch.from_numpy(rng.permutation(len(table.swaps)))
        rename_order = torch.from_numpy(rename_rng.permutation(len(renamings)))
        image_crossover_order = torch.from_numpy(
            image_crossover_rng.permutation(len(image_groups))
        )
        for batch in batches:
            terms = []
            with torch.autocast(
                bank.device.type,
                dtype=torch.bfloat16,
                enabled=bank.device.type == "cuda",
            ):
                if batch is not None:
                    pairs = table.comparisons[batch]
                    unique, inverse = pairs[:, :2].flatten().unique(return_inverse=True)
                    reads, native, _ = gather(unique, table, bank, model)
                    # Catalog preferences supervise which people supply useful
                    # evidence. Verified pairs still supervise both role readings.
                    image_term = (
                        reads.selection if args.image_selection_loss else reads.residual
                    )
                    score = image_term + objective_native * native
                    w = table.weights[batch].to(bank.device)
                    left, right = score[inverse.to(bank.device)].reshape(-1, 2).T
                    paired = pairs[:, 2].bool().to(bank.device)
                    losses = torch.where(
                        paired, F.softplus(right - left), 0.15 * F.softplus(-left)
                    )
                    terms.append((losses * w).sum() / w.sum())
                    seen[batch] = True
                if len(rewrite_order):
                    ids = rewrite_order[
                        (step * args.verified_batch + torch.arange(args.verified_batch))
                        % len(rewrite_order)
                    ]
                    obs, alt = table.rewrites[ids].T
                    pos, native_pos, _ = gather(obs, table, bank, model)
                    neg, native_neg, _ = gather(
                        obs, table, bank, model, alternative=alt
                    )
                    delta = (
                        pos.residual
                        - neg.residual
                        + objective_native * (native_pos - native_neg)
                    )
                    terms.append(0.35 * F.softplus(-delta).mean())
                    seen_rewrite[ids] = True
                if len(swap_order):
                    ids = swap_order[
                        (step * args.verified_batch + torch.arange(args.verified_batch))
                        % len(swap_order)
                    ]
                    obs, alternative = table.swaps[ids].T
                    pos, _, neg = gather(obs, table, bank, model, swap=True)
                    margin = pos.bound - neg.bound
                    if args.assignment_crossover:
                        # The verified alternative only relabels the two Subjects.
                        # With equal arities and both sets present, relabelling the
                        # assignment reverses which sentence is true on this image.
                        wrong, _, right = gather(
                            obs, table, bank, model, alternative=alternative, swap=True
                        )
                        margin = 0.5 * (margin + right.bound - wrong.bound)
                        if args.strict_assignment_crossover:
                            grid = torch.stack(
                                (
                                    pos.residual,
                                    neg.residual,
                                    wrong.residual,
                                    right.residual,
                                ),
                                dim=-1,
                            ).reshape(-1, 2, 2)
                    binding = (
                        strict_crossover_loss(grid)
                        if args.strict_assignment_crossover
                        else F.softplus(-margin).mean()
                    )
                    terms.append(0.35 * binding)
                    seen_swap[ids] = True
                if len(rename_order):
                    ids = rename_order[
                        (step * args.verified_batch + torch.arange(args.verified_batch))
                        % len(rename_order)
                    ]
                    obs, alt = renamings[ids].T
                    original, _, _ = gather(obs, table, bank, model)
                    renamed, _, _ = gather(
                        obs, table, bank, model, alternative=alt, rename=True
                    )
                    values = torch.stack((original.selection, original.role), dim=-1)
                    renamed_values = torch.stack(
                        (renamed.selection, renamed.role), dim=-1
                    )
                    terms.append(0.15 * F.smooth_l1_loss(values, renamed_values))
                    seen_rename[ids] = True
                if image_groups:
                    count = min(args.verified_batch, len(image_groups))
                    ids = image_crossover_order[
                        (step * count + torch.arange(count)) % len(image_groups)
                    ]
                    terms.append(
                        0.35
                        * crossover_loss(
                            [image_groups[i] for i in ids.tolist()],
                            table,
                            bank,
                            model,
                            objective_native,
                            strict=args.image_crossover == "strict",
                        )
                    )
                    seen_image_crossover[ids] = True
                loss = sum(terms)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
            if step < 20:
                start_loss.append(float(loss.detach()))
            end_loss.append(float(loss.detach()))
            step += 1
            if step == 1 or step % 100 == 0:
                elapsed = perf_counter() - started
                print(
                    f"{step} updates, epoch {epoch + 1}, {elapsed:.1f}s, "
                    f"loss {end_loss[-1]:.4f}",
                    flush=True,
                )
            if args.updates and step == args.updates:
                break
        if args.updates and step == args.updates:
            break
    summary = audit_seen(
        table,
        seen,
        seen_rewrite,
        seen_swap,
        bank,
        [image_groups[i] for i in seen_image_crossover.nonzero().flatten().tolist()],
        renamings[seen_rename, 0],
    )
    summary["verified_assignment_text_crossovers_in_loss"] = (
        int(seen_swap.sum()) if args.assignment_crossover else 0
    )
    summary["strict_assignment_text_crossovers_in_loss"] = (
        int(seen_swap.sum()) if args.strict_assignment_crossover else 0
    )
    summary["subject_renamings_in_loss"] = int(seen_rename.sum())
    summary["subject_renamings_with_visible_assignment"] = int(
        table.positive_support[renamings[seen_rename, 0]].sum()
    )
    summary.update(
        {
            "hyperparameters": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "model": spec,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seed": args.seed,
            "updates": step,
            "seconds": perf_counter() - started,
            "mean_first_20_losses": float(np.mean(start_loss)),
            "mean_last_20_losses": float(np.mean(end_loss[-20:])),
            "subset_qids": [row["qid"] for row in table.rows],
            "runtime": numerical_runtime(bank.device),
            "visual_cache_id": bank.visual_id,
            "train_fingerprint": plan["audit"]["fingerprints"]["split"],
            "input_sha256": {
                key: sha256_file(getattr(args, key))
                for key in ("plan", "visual", "text", "renaming_text")
                if getattr(args, key) is not None
            },
            "source_sha256": {
                name: sha256_file(Path(__file__).with_name(name))
                for name in ("train.py", "model.py", "banks.py", "text_cache.py")
            },
        }
    )
    save_torch({"state": model.state_dict(), "metadata": summary}, args.output)
    write_json(args.output.with_suffix(".json"), summary)
    print({k: v for k, v in summary.items() if k != "subset_qids"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "visual", "text", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--text-reader", choices=TEXT_READERS, default="guided")
    parser.add_argument("--reader", choices=VISUAL_READERS, default="set")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=4893)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subset-seed", type=int, default=1207)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--verified-batch", type=int, default=24)
    parser.add_argument("--loss", choices=LOSS_ARMS, default="all")
    parser.add_argument("--combined-loss", action="store_true")
    parser.add_argument("--native-weight", type=float, default=12.0)
    parser.add_argument("--assignment-crossover", action="store_true")
    parser.add_argument(
        "--image-crossover",
        choices=("contrast", "strict", "off"),
        default="contrast",
        help="Objective for verified two-image, two-sentence TRAIN groups",
    )
    parser.add_argument(
        "--strict-assignment-crossover",
        action="store_true",
        help="Penalize each of the four verified sentence–assignment comparisons",
    )
    parser.add_argument(
        "--renaming-text", type=Path, help="Supplemental TRAIN-only renaming cache"
    )
    parser.add_argument(
        "--image-selection-loss",
        action="store_true",
        help="Use the fixed-union expectation for the image preference objective",
    )
    parser.add_argument("--no-coordinates", action="store_true")
    parser.add_argument(
        "--relative-coordinates",
        action="store_true",
        help="Put the learned box projection on directed person edges",
    )
    args = parser.parse_args()
    if args.strict_assignment_crossover and not args.assignment_crossover:
        parser.error("--strict-assignment-crossover requires --assignment-crossover")
    if args.renaming_text and not args.strict_assignment_crossover:
        parser.error("--renaming-text requires --strict-assignment-crossover")
    if args.relative_coordinates and (args.no_coordinates or args.reader == "light"):
        parser.error("--relative-coordinates requires a pair reader and boxes")
    if args.assignment_crossover and args.loss not in {
        "all",
        "binding",
        "verified-only",
    }:
        parser.error(
            "--assignment-crossover requires an objective with binding supervision"
        )
    if args.image_selection_loss and args.loss == "binding":
        parser.error(
            "--image-selection-loss requires an objective with image supervision"
        )
    if args.image_crossover == "strict" and args.loss != "all":
        parser.error("--image-crossover strict requires --loss all")
    torch.set_num_threads(3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bank = Evidence(
        args.visual, args.text, torch.device(args.device), extra_text=args.renaming_text
    )
    fit(args, bank, torch.load(args.plan, weights_only=True))


if __name__ == "__main__":
    main()
