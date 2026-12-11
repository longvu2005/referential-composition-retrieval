"""E071 cost benchmark: seconds per training step (both D seeds, batch 96) and per scoring batch (48 queries),
and peak GPU memory, for G-core and APSI arms. Usage: python e071_bench.py <spec.json> [steps]"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import e042_lab as lab  # noqa: E402


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    data = lab.Data(("train",))
    runs = data.runs["train"]
    pools = [torch.arange(len(r["base"]), device=lab.DEV) for r in runs]
    for name, arm in spec["arms"].items():
        torch.manual_seed(0)
        stats = lab.moments(data, runs, pools, arm)
        model = lab.Scorer(arm).to(lab.DEV)
        if model.apsi is not None and not model.apsi.get("noself"):
            model._calib = []
            with torch.no_grad():
                model.features(data, runs[0], pools[0][: lab.BATCH])
                model.a_b0.fill_(__import__("math").log(9.0) + float(torch.cat(model._calib).mean()))
            model._calib = None
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        times = []
        for k in range(steps + 2):
            torch.cuda.synchronize()
            t = time.time()
            opt.zero_grad()
            for run, pool in zip(runs, pools):
                pick = pool[torch.randperm(len(pool), device=lab.DEV)[: lab.BATCH]]
                loss = lab.listwise(run["base"][pick] + model(data, run, pick, stats), run["full"][pick])
                loss.backward()
            opt.step()
            torch.cuda.synchronize()
            if k >= 2:
                times.append(time.time() - t)
        train = sum(times) / len(times)
        model.eval()
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad():
            for start in range(0, 480, 48):
                model(data, runs[0], torch.arange(start, start + 48, device=lab.DEV), stats)
        torch.cuda.synchronize()
        score = (time.time() - t) / 10
        peak = torch.cuda.max_memory_allocated() / 2**30
        params = sum(p.numel() for p in model.parameters())
        # full arm: 5 folds x 1000 steps; fast_score: held-out rows x (held, moved, role) per D seed
        est = 5 * arm.get("steps", 1000) * train + 3 * 2 * (4893 / 48) * score
        print(json.dumps({"arm": name, "train_step_s": round(train, 3), "score_batch48_s": round(score, 3),
                          "peak_gb": round(peak, 2), "params": params, "est_arm_min": round(est / 60, 1)}), flush=True)
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
