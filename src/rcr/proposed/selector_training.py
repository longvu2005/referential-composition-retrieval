"""TRAIN supervision and fitting of the residual Subject selector."""

import torch

from rcr.common.data import inference_sample
from rcr.proposed.calibration import album, album_bucket
from rcr.proposed.conditions import selectors
from rcr.proposed.nn.selector import SelectorScorer, joint_decode, selector_views
from rcr.proposed.training_run import FitLoop

SELECTOR_TRAINING_KEYS = (
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "null_offsets",
    "holdout_album_modulus",
)


def selector_training_settings(settings):
    if not isinstance(settings, dict) or set(settings) != set(SELECTOR_TRAINING_KEYS):
        raise ValueError(
            "train.selector requires exactly " + ", ".join(SELECTOR_TRAINING_KEYS)
        )
    for key in ("epochs", "batch_size", "holdout_album_modulus"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"train.selector.{key} must be a positive integer")
    for key in ("lr", "weight_decay"):
        if type(settings[key]) not in (int, float) or settings[key] < 0:
            raise ValueError(f"train.selector.{key} must be nonnegative")
    offsets = settings["null_offsets"]
    if not offsets or len(set(offsets)) != len(offsets):
        raise ValueError("train.selector.null_offsets must be distinct values")
    return dict(settings)


def selector_examples(samples, cache, labels_for, modulus, covered):
    """Rows with public selectors, gold slots from aligned TRAIN heads.

    ``labels_for(image)`` returns canonical identity strings (or None) per
    detection slot. Rows whose required identity aligns to two slots are skipped.
    """
    rows = []
    for sample in samples:
        image = cache.by_id[sample["query_image_id"]]
        if not covered(image) or not all(
            len(subject["identity_ids"]) == 1 for subject in sample["subjects"]
        ):
            continue
        parsed = selectors(inference_sample(sample))
        if parsed is None or not int(cache.counts[image]):
            continue
        truth = labels_for(image)
        gold = [str(subject["identity_ids"][0]) for subject in sample["subjects"]]
        if any(truth.count(person) > 1 for person in gold):
            continue
        rows.append(
            {
                "query_id": sample["sample_id"],
                "image": image,
                "texts": [prompts for prompts, _ in parsed],
                "cues": [cue for _, cue in parsed],
                "gold": [truth.index(p) if p in truth else -1 for p in gold],
                "known": [value is not None for value in truth],
                "cal": album_bucket(album(sample["query_image_id"]), modulus),
            }
        )
    return rows


class Examples:
    """Padded selector batch tensors on one device."""

    def __init__(self, rows, cache, prompts, device):
        self.rows = rows
        texts = list(dict.fromkeys(t for row in rows for v in row["texts"] for t in v))
        index = {text: i for i, text in enumerate(texts)}
        self.text = prompts.get(texts).to(device)
        images = sorted({row["image"] for row in rows})
        slots = cache.slots(images)
        body, head, _ = cache.crop_views(slots)
        self.visual = selector_views(body, head).to(device)
        counts_by_image = cache.counts[images]
        starts = torch.cat(
            (torch.zeros(1, dtype=torch.long), counts_by_image.cumsum(0)[:-1])
        )
        start = dict(zip(images, starts.tolist(), strict=True))
        counts = [int(cache.counts[row["image"]]) for row in rows]
        width = max(counts)
        n = len(rows)
        self.active = torch.zeros(n, 2, dtype=torch.bool)
        self.valid = torch.arange(width)[None] < torch.tensor(counts)[:, None]
        self.known = self.valid.clone()
        self.coords = torch.zeros(n, width, 9)
        self.ranks = torch.zeros(n, width, 2, dtype=torch.long)
        self.persons = torch.zeros(n, width, dtype=torch.long)
        self.prompts = torch.zeros(n, 2, 2, dtype=torch.long)
        self.cues = torch.zeros_like(self.prompts)
        self.gold = torch.full((n, 2), -1, dtype=torch.long)
        for i, (row, count) in enumerate(zip(rows, counts, strict=True)):
            roles = len(row["texts"])
            self.coords[i, :count], self.ranks[i, :count] = cache.positions(
                row["image"]
            )
            self.persons[i, :count] = start[row["image"]] + torch.arange(count)
            self.prompts[i, :roles] = torch.tensor(
                [[index[t] for t in variants] for variants in row["texts"]]
            )
            self.cues[i, :roles] = torch.tensor(row["cues"])
            self.active[i, :roles] = True
            if "gold" in row:
                self.known[i, :count] = torch.tensor(row["known"])
                self.gold[i, :roles] = torch.tensor(row["gold"])
        for field in (
            "active",
            "valid",
            "known",
            "coords",
            "ranks",
            "persons",
            "prompts",
            "cues",
            "gold",
        ):
            setattr(self, field, getattr(self, field).to(device))

    def features(self, rows):
        return (
            self.text[self.prompts[rows]],
            self.visual[self.persons[rows]].float(),
            self.coords[rows],
            self.ranks[rows],
            self.cues[rows],
        )

    def loss(self, rows, logits, null):
        known, active, targets = self.known[rows], self.active[rows], self.gold[rows]
        logits = logits.masked_fill(~known[:, None], -torch.inf)
        width = known.shape[-1]
        scores = torch.cat((logits, null.expand(*logits.shape[:2], 1)), -1)
        target = targets.masked_fill(targets < 0, width)
        nll = -scores.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
        return nll.masked_fill(~active, 0).sum() / active.sum().clamp_min(1)


@torch.no_grad()
def _logits(model, examples, rows):
    logits = []
    for chunk in rows.split(128):
        scores, null = model(*examples.features(chunk))
        logits.append(scores)
    return torch.cat(logits), null


def measure(choices, gold, active):
    visible = gold.ge(0) & active
    approved = choices.eq(gold)
    two = active.sum(-1) == 2
    two_visible = two & visible.all(-1)
    complete = (approved | ~active).all(-1)
    selected = choices.ge(0) & active
    correct = selected & approved

    def mean(mask):
        return float(mask.float().mean()) if mask.numel() else 0.0

    return {
        "slot_accuracy": mean(approved[active]),
        "slot_recall_visible": float(correct.sum() / visible.sum().clamp_min(1)),
        "slot_precision_selected": float(correct.sum() / selected.sum().clamp_min(1)),
        "exact_two": mean(complete[two]),
        "exact_two_visible": mean(complete[two_visible]),
        "two": int(two.sum()),
        "two_visible": int(two_visible.sum()),
    }


@torch.no_grad()
def calibrate_null(model, examples, selection, offsets):
    """Choose the NULL offset on the album-held-out TRAIN calibration rows."""
    logits, null = _logits(model, examples, selection)
    valid = examples.valid[selection]
    active = examples.active[selection]
    gold = examples.gold[selection]
    results = []
    for offset in offsets:
        choices, _, _ = joint_decode(logits, null + offset, valid, active)
        stats = measure(choices, gold, active)
        stats["null_offset"] = offset
        stats["null"] = float(null + offset)
        stats["score"] = (
            stats["exact_two"] + stats["slot_accuracy"] + stats["exact_two_visible"]
        ) / 3
        results.append(stats)
    return max(
        results, key=lambda row: (row["score"], -abs(row["null_offset"]))
    ), results


def fit_selector(examples, seed, settings, *, run=None, validate_epoch=None):
    """Fit with TRAIN NLL and NULL calibration, exposing epochs for VAL selection."""
    torch.manual_seed(seed)
    device = examples.text.device
    selection = torch.tensor(
        [i for i, row in enumerate(examples.rows) if row["cal"]],
        device=device,
        dtype=torch.long,
    )
    training = torch.tensor(
        [i for i, row in enumerate(examples.rows) if not row["cal"]],
        device=device,
        dtype=torch.long,
    )
    if not len(selection) or not len(training):
        raise ValueError("selector fit needs TRAIN rows in both album buckets")
    model = SelectorScorer(residual=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    loop = FitLoop("selector", model, optimizer, device, run=run)
    history = list(loop.extra.get("history", []))
    best = loop.extra.get("best")
    checkpoint = loop.extra.get("checkpoint")
    counts = {"fit": len(training), "calibration": len(selection)}

    def batches():
        shuffled = training[torch.randperm(len(training), device=device)]
        # Keep the saved batch order on CPU so a resume uses the same plan.
        return shuffled.cpu().split(settings["batch_size"])

    def compute_loss(rows):
        rows = rows.to(device)
        logits, null = model(*examples.features(rows))
        return examples.loss(rows, logits, null)

    def snapshot():
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    for epoch in range(loop.first_epoch, settings["epochs"] + 1):
        model.train()
        losses = loop.optimize_epoch(epoch, batches, compute_loss)
        model.eval()
        stats, grid = calibrate_null(
            model, examples, selection, settings["null_offsets"]
        )
        record = {
            "epoch": epoch,
            "loss": float(losses.mean()),
            "calibration": stats,
            "grid": grid,
        }
        history.append(record)
        if best is None or stats["score"] > best["calibration"]["score"]:
            best = record
            checkpoint = snapshot()
        validation = None
        if validate_epoch is not None:
            devices = [device] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                validation = validate_epoch(snapshot(), {**record, "rows": counts})
        loop.finish_epoch(
            epoch,
            record["loss"],
            extra={"history": history, "best": best, "checkpoint": checkpoint},
            validation=validation,
        )
    if validate_epoch is not None:
        best, checkpoint = history[-1], snapshot()
    return checkpoint, {
        **best,
        "history": history,
        "rows": counts,
    }
