"""Fit the selector scorer and export groundings indexed by archived query ID."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from diagnose import native_text
from inputs import load, read
from selector_model import SelectorScorer, joint_decode, native_logits

from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.common.torch_io import save_torch


class Examples:
    def __init__(self, rows, places, text, crops, device):
        self.rows = rows
        counts = [
            places[row["image"]]["stop"] - places[row["image"]]["start"] for row in rows
        ]
        width = max(counts)
        self.visual = crops
        self.text = text
        self.active = torch.zeros(len(rows), 2, dtype=torch.bool)
        self.valid = torch.arange(width)[None] < torch.tensor(counts)[:, None]
        self.known = self.valid.clone()
        self.coords = torch.zeros(len(rows), width, 9)
        self.ranks = torch.zeros(len(rows), width, 2, dtype=torch.long)
        self.persons = torch.zeros(len(rows), width, dtype=torch.long)
        self.prompts = torch.zeros(len(rows), 2, 2, dtype=torch.long)
        self.cues = torch.zeros_like(self.prompts)
        self.gold = torch.full((len(rows), 2), -1, dtype=torch.long)
        for i, (row, count) in enumerate(zip(rows, counts, strict=True)):
            place = places[row["image"]]
            roles = len(row["texts"])
            self.coords[i, :count] = place["coords"]
            self.ranks[i, :count] = place["ranks"]
            self.persons[i, :count] = torch.arange(place["start"], place["stop"])
            self.prompts[i, :roles] = torch.tensor(row["texts"])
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
def get_logits(model, examples, rows):
    logits = []
    for chunk in rows.split(128):
        inputs = examples.features(chunk)
        if model is None:
            scores, null = native_logits(*inputs), examples.text.new_tensor(1.5)
        else:
            scores, null = model(*inputs)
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
    return {
        "slot_accuracy": float(approved[active].float().mean()),
        "slot_recall_visible": float(correct.sum() / visible.sum().clamp_min(1)),
        "slot_precision_selected": float(correct.sum() / selected.sum().clamp_min(1)),
        "exact_two": float(complete[two].float().mean()),
        "exact_two_visible": float(complete[two_visible].float().mean()),
        "two": int(two.sum()),
        "two_visible": int(two_visible.sum()),
    }


@torch.no_grad()
def calibrate(model, examples, selection, offsets):
    logits, null = get_logits(model, examples, selection)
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


def fit(examples, seed, arm, config):
    torch.manual_seed(seed)
    device = examples.text.device
    selection = torch.tensor(
        [i for i, row in enumerate(examples.rows) if row["cal"]], device=device
    )
    training = torch.tensor(
        [i for i, row in enumerate(examples.rows) if not row["cal"]], device=device
    )
    offsets = config["null_offsets"]
    if arm == "native":
        best, grid = calibrate(None, examples, selection, offsets)
        return None, {"calibration": best, "grid": grid, "epoch": 0}
    model = SelectorScorer(residual=arm == "residual").to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    best, checkpoint, history = None, None, []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        losses = []
        batches = training[torch.randperm(len(training), device=device)]
        for rows in batches.split(config["batch_size"]):
            logits, null = model(*examples.features(rows))
            loss = examples.loss(rows, logits, null)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        stats, grid = calibrate(model, examples, selection, offsets)
        record = {
            "epoch": epoch,
            "loss": float(torch.stack(losses).mean()),
            "calibration": stats,
            "grid": grid,
        }
        history.append(record)
        if best is None or stats["score"] > best["calibration"]["score"]:
            best = record
            checkpoint = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    model.load_state_dict(checkpoint)
    return model.eval(), {**best, "history": history}


@torch.no_grad()
def predict(examples, model, settings):
    rows = torch.arange(len(examples.rows), device=examples.text.device)
    raw, _ = get_logits(model, examples, rows)
    null = raw.new_tensor(settings["calibration"]["null"])
    choices, confidence, tied = joint_decode(raw, null, examples.valid, examples.active)
    choices, confidence, tied = (
        choices.cpu().tolist(),
        confidence.cpu().tolist(),
        tied.cpu().tolist(),
    )
    return {
        row["query_id"]: {
            "image": row["image"],
            "slots": slots,
            "confidence": conf,
            "tied": tie,
            "gap_to_null": [
                float(raw[i, s, p] - null) if p >= 0 else None
                for s, p in enumerate(slots)
            ],
        }
        for i, (row, slots, conf, tie) in enumerate(
            zip(examples.rows, choices, confidence, tied, strict=True)
        )
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "output", "crops", "protocol"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    started = perf_counter()
    configure_determinism()
    torch.set_num_threads(3)
    protocol = read(args.protocol)
    req = load(args.input)
    crop = load(args.crops)
    assert sha256_file(args.crops) == req["crop_index_sha256"]
    assert crop["encoder"] == req["encoder"]
    assert crop["detection_cache_id"] == req["detection_cache_id"]
    for index, row in req["positions"].items():
        assert crop["offsets"][index : index + 2].tolist() == [
            row["start"],
            row["stop"],
        ]
    device = torch.device("cuda")
    prompts, _ = native_text(req["texts"])
    text = prompts.to(device)
    print("Encoded", len(text), "public selector prompts", flush=True)
    views = torch.stack(
        [F.normalize(crop[key].float(), dim=-1).half() for key in ("body", "head")], 1
    ).to(device)
    groups = {
        name: Examples(rows, req["positions"], text, views, device)
        for name, rows in req["groups"].items()
    }
    config = protocol["grounding"]
    predictions = {}
    provenance = {
        "input_sha256": sha256_file(args.input),
        "crop_index_sha256": req["crop_index_sha256"],
        "protocol_sha256": sha256_file(args.protocol),
        "effective_config": config,
        "fingerprints": req["fingerprints"],
        "supervision": req["counts"],
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    if args.checkpoint:
        state = load(args.checkpoint)
        assert state["provenance"]["protocol_sha256"] == provenance["protocol_sha256"]
        assert state["provenance"]["crop_index_sha256"] == req["crop_index_sha256"]
    else:
        state = {"provenance": provenance, "arms": {}}
    reports = {}
    for arm in ("native", "calibrated", "residual"):
        for seed in protocol["seed"]:
            key = f"{arm}/{seed}"
            if args.checkpoint:
                frozen = state["arms"][key]
                settings = frozen["settings"]
                model = None
                if frozen["weights"] is not None:
                    model = SelectorScorer(residual=arm == "residual").to(device).eval()
                    model.load_state_dict(frozen["weights"])
            else:
                model, settings = fit(groups["fit"], seed, arm, config)
                state["arms"][key] = {
                    "settings": settings,
                    "weights": {k: v.cpu() for k, v in model.state_dict().items()}
                    if model is not None
                    else None,
                }
            predictions[key] = {
                name: predict(examples, model, settings)
                for name, examples in groups.items()
                if name != "fit"
            }
            reports[key] = settings
            print(key, settings["epoch"], settings["calibration"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.checkpoint:
        save_torch(state, args.output / "selectors.pt")
    write_json(
        args.output / "selector-predictions.json",
        {
            "provenance": provenance,
            "arms": predictions,
        },
    )
    write_json(
        args.output / "selector-fit.json",
        {
            **provenance,
            "checkpoints": sha256_file(args.checkpoint or args.output / "selectors.pt"),
            "arms": reports,
            "seconds": perf_counter() - started,
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
        },
    )


if __name__ == "__main__":
    main()
