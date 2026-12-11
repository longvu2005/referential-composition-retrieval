"""E086: fit-seed ensembles from stored held-out TRAIN cross-fit scores (CPU only).
usage: e086_ensemble.py A_s0,A_s7,A_s21 B_s0,B_s7,B_s21 [out.json]   (names of <name>.held.pt dumps)
Per D seed: ensemble score = mean over fit seeds; Full AP per query (train_metrics formula), averaged over D seeds.
Reports ensemble A vs ensemble B, and ensemble A vs the mean of A's single seeds (album bootstrap, per case)."""
import json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from fusion_fit2 import paired_ci  # noqa: E402

STORE = Path(os.environ.get("E017_STORE", "/workspace/runs/rcr-sigir-20261208/e017x/per-query/rcr-sigir-e054"))
BANK = Path(os.environ.get("E017_BANK", "/dev/shm/rcr-sigir-e054"))
SEEDS = (0, 21)
CASES = ("INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL")


def full_ap(scores, full, total):
    order = scores.argsort(dim=1, descending=True, stable=True)
    hit = full.gather(1, order).double()
    rank = torch.arange(1, hit.shape[1] + 1, dtype=torch.double)
    return ((hit.cumsum(1) / rank * hit).sum(1) / total.double().clamp_min(1)).numpy()


def main():
    A, B = sys.argv[1].split(","), sys.argv[2].split(",")
    banks = [torch.load(str(BANK / f"bank-{s}.pt"), map_location="cpu", weights_only=False, mmap=True)["train"] for s in SEEDS]
    cases, albums = np.array(banks[0]["cases"]), np.array(banks[0]["albums"])
    held = {n: torch.load(str(STORE / f"{n}.held.pt"), map_location="cpu") for n in A + B}

    def ap_of(names):  # ensemble of the given fit seeds, mean over D seeds
        return np.mean([full_ap(torch.stack([held[n][d].float() for n in names]).mean(0), banks[d]["full"].bool(), banks[d]["total"].float())
                        for d in range(len(SEEDS))], 0)  # fmt: skip

    ens_a, ens_b = ap_of(A), ap_of(B)
    single_a = np.mean([ap_of([n]) for n in A], 0)
    single_b = np.mean([ap_of([n]) for n in B], 0)
    out = {}
    for label, x, y in (("ensA vs ensB", ens_a, ens_b), ("ensA vs singleA", ens_a, single_a), ("ensB vs singleB", ens_b, single_b), ("singleA vs singleB", single_a, single_b)):
        row = {"full": [round(100 * float(x.mean()), 3), round(100 * float(y.mean()), 3), paired_ci(x - y, albums)]}
        mx, my = [], []
        for c in CASES:
            u = cases == c
            mx.append(x[u].mean()); my.append(y[u].mean())
            row[c] = paired_ci(x[u] - y[u], albums[u])
        row["macro"] = [round(100 * float(np.mean(mx)), 3), round(100 * float(np.mean(my)), 3)]
        out[label] = row
    text = json.dumps(out, indent=1)
    print(text)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(text)


if __name__ == "__main__":
    main()
