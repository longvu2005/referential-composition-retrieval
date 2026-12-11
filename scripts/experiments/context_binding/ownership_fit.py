"""Refit the nine-parameter SGTS selector on provenance-checked TRAIN examples."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--mode", choices=("verified", "semantic"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--album-holdout", action="store_true")
    cfg = p.parse_args()
    general = cfg.run.parent / "rcr-context-general-20261207"
    sys.path.insert(0, str(general))
    import sgts

    start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    reviews = json.loads((cfg.run / "train-verified.json").read_text())
    original = json.loads((general / "plan/texts.json").read_text())
    augmented = cfg.run / "augmented"
    (augmented / "plan").mkdir(parents=True, exist_ok=True)
    items = original + [x for x in reviews if not x["pure"]]
    (augmented / "plan/texts.json").write_text(json.dumps(items) + "\n")
    sgts.RUN = str(augmented)
    texts = sgts.Texts()
    tower = sgts.Tower().cuda()
    select = sgts.Ownership("position").cuda()
    weights = nn.Parameter(
        torch.tensor([0.0, 1.0, 0.0, -0.5, 0.0, 0.5, 0.0, 0.0], device="cuda")
    )
    scale = nn.Parameter(torch.tensor(10.0, device="cuda"))
    bank = torch.load(
        cfg.run.parent / "rcr-context-optim-20261207/views-768.pt", weights_only=True
    )["vectors"]
    bank = F.normalize(bank.float(), dim=-1).cuda()
    train = torch.load(general / "plan/trainlarge.pt", weights_only=True)
    supervision = torch.load(cfg.run / "supervision.pt", weights_only=True)
    rows, scope = train["ints"].cuda(), supervision["pair_scope"].cuda()
    columns = {k: i for i, k in enumerate(train["columns"])}
    y, group, ti = rows[:, -1].float(), rows[:, 0], rows[:, 1]
    native = torch.load(general / "text-tokens.pt", weights_only=True)["pooled"].cuda()
    scene = (F.normalize(native, dim=-1)[ti] * bank[rows[:, columns["image"]], 0]).sum(
        -1
    )
    offset = sgts.group_zscore(scene, group, len(train["groups"]))
    groups = [torch.where((group == i) & scope)[0] for i in range(len(train["groups"]))]
    pure = torch.tensor([r["index"] for r in reviews if r["pure"]], device="cuda")
    if cfg.album_holdout:
        keep = torch.load(cfg.run / "album-holdout.pt", weights_only=True)["pair_fit"]
        groups = [r for r, k in zip(groups, keep, strict=True) if k]
        pure = pure[keep.cuda()[group[pure]]]
    assert (y[pure] == 1).all()
    optimizer = torch.optim.Adam(
        [
            {"params": select.parameters(), "lr": 0.045},
            {"params": [weights, scale], "lr": 0.012},
        ]
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    history = []
    for step in range(cfg.steps):
        group_ix = torch.randperm(len(groups), generator=generator)[:16].tolist()
        ranking = torch.cat([groups[g] for g in group_ix])
        binding = (
            pure[torch.randperm(len(pure), generator=generator)[:16]]
            if cfg.mode == "verified"
            else pure[:0]
        )
        use = torch.cat((ranking, binding))
        batch = rows[use]
        text_ids, invert = batch[:, 1].unique(return_inverse=True)
        vectors = sgts.views(texts, select, tower, text_ids.cpu(), "position")[0][
            invert
        ]
        values = sgts.scores(vectors, bank, batch, columns, weights, scale)
        n = len(ranking)
        local = group[ranking].unique(return_inverse=True)[1]
        semantic = sgts.listwise(
            offset[ranking] + values[:n], local, y[ranking], len(group_ix)
        )
        loss = semantic
        role = values.new_zeros(())
        if len(binding):
            swapped = sgts.scores(
                vectors[n:], bank, batch[n:], columns, weights, scale, swap=True
            )
            role = F.softplus(swapped - values[n:]).mean()
            loss = loss + role
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 40 == 0 or step == cfg.steps - 1:
            history.append(
                {
                    "step": step + 1,
                    "semantic": float(semantic.detach()),
                    "role": float(role.detach()),
                }
            )
            print(cfg.mode, history[-1], flush=True)
    train_seconds = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    infer_start = time.perf_counter()
    with torch.no_grad():
        chunks = [
            sgts.views(texts, select, tower, idx, "position")[0].cpu()
            for idx in torch.arange(len(items)).split(64)
        ]
    config = {**vars(cfg), "run": str(cfg.run)}
    state = {
        "keys": texts.keys,
        "vectors": torch.cat(chunks),
        "ownership": select.state_dict(),
        "weights": weights.detach().cpu(),
        "scale": scale.detach().cpu(),
        "history": history,
        "config": config,
        "pure_train_count": len(pure) if cfg.mode == "verified" else 0,
        "fit_seconds_including_setup": train_seconds,
        "encode_seconds": time.perf_counter() - infer_start,
        "peak_inference_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    suffix = "-album" if cfg.album_holdout else ""
    torch.save(state, cfg.run / f"ownership-{cfg.mode}{suffix}-{cfg.seed}.pt")
    print(
        config,
        state["fit_seconds_including_setup"],
        state["encode_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
