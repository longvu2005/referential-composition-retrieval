"""Replay the locked E010 models from the evidence bank (no fitting, no new VAL read).

The bank must reproduce E010 on canonical VAL (Full mAP 65.269 and the per-case
values of e010.json) before any new arm is trusted.

Usage: python e017_parity.py
"""

import json

import numpy as np
import torch

import e017_lab as L

NAME = "LOCKED: deep set on raw pairs + image scores, no assignment flag"


def main():
    bank = L.Bank(("val",))
    saved = torch.load(str(L.MINE / "e010.pt"), map_location="cpu")
    old = json.loads((L.MINE / "e010.json").read_text())["arms"][NAME]["val"]
    stats = {
        "image": tuple(s.to(L.DEV) for s in saved["image_stats"]),
        "pair": tuple(s.to(L.DEV) for s in saved["pair_stats"]["(0, 1, 2)"]),  # id, body, head
    }
    packs = [p for p, s in zip(L.load_packs(str(L.MINE / "packs-unified"), "val"), (0, 21)) if s in L.SEEDS]
    rows = []
    for seed in (0, 7, 21):
        model = L.Scorer({}).to(L.DEV)
        model.load_state_dict(saved["models"][f"{NAME} seed {seed}"])
        model.eval()
        scores = [L.score(bank, model, stats, r).cpu() for r in bank.runs["val"]]
        rows.append(L.seed_mean(packs, scores))
    mean_q = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}
    new = L.summarize(mean_q, packs[0]["cases"])
    print("bank ", json.dumps(new))
    print("E010 ", json.dumps({k: old[k] for k in new}))
    print("max abs difference", max(abs(new[k] - old[k]) for k in new))


if __name__ == "__main__":
    main()
