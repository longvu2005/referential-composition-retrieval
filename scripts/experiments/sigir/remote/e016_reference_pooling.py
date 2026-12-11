"""Test mean and minimum pooling over reference people under a fixed ranker."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

try:
    from . import e011_binding_control as experiment
    from .e012_assignment import compare
except ImportError:
    import e011_binding_control as experiment
    from e012_assignment import compare


class ReferencePool(experiment.person_fit.SetConjunction):
    def __init__(self, include_minimum):
        super().__init__(experiment.COLUMNS, len(experiment.person_fit.IMAGE))
        self.include_minimum = include_minimum
        self.rho[0] = nn.Linear(5 + 32, 32)

    def forward(self, pairs, valid, reference, stats, image):
        x = (pairs[..., self.columns] - stats[0]) / stats[1]
        encoded = self.phi(x) * valid[:, :, None, :, None]
        count = valid.sum(-1)[:, :, None, None]
        pool = torch.cat((encoded.sum(3) / (count + 1), encoded.amax(3)), dim=-1)
        active = reference[:, None, :, None]
        mean = (pool * active).sum(2) / active.sum(2).clamp_min(1)
        other = mean
        if self.include_minimum:
            minimum = pool.masked_fill(~active, float("inf")).amin(2)
            other = torch.where(active.any(2), minimum, torch.zeros_like(minimum))
        return self.out(self.rho(torch.cat((image, mean, other), dim=-1))).squeeze(-1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("person", "packs", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=300)
    args = cli.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    evaluation = experiment.evaluation
    packs, runs = experiment.read_runs(args.person, args.packs, "train")
    _, groups = np.unique(packs[0]["albums"], return_inverse=True)
    fold_ids = torch.from_numpy(groups % experiment.FOLDS)
    multi = (torch.stack([r["reference"].sum(1) for r in runs]).amin(0) > 1).numpy()
    report = {"steps": args.steps, "fit_seed": 0, "D_seeds": [0, 21], "arms": {}}
    scores = {}
    for use_minimum, name in ((False, "mean_control"), (True, "mean_and_minimum")):
        scores[name] = [torch.empty_like(r["base"]) for r in runs]
        for k in range(experiment.FOLDS):
            held = fold_ids == k
            torch.manual_seed(0)
            model = ReferencePool(use_minimum).to(device)
            stats = experiment.standardization(runs, ~held, device)
            experiment.fit(model, runs, ~held, stats, device, 0, args.steps)
            with torch.no_grad():
                indices = held.nonzero().flatten().split(32)
                for run, score in zip(runs, scores[name], strict=True):
                    for index in indices:
                        score[index] = experiment.score_inputs(
                            model, run, index, stats, device
                        ).cpu()
            print(f"{name} TRAIN fold {k + 1}/{experiment.FOLDS}", flush=True)
        report["arms"][name] = evaluation.summarize(
            evaluation.seed_mean(packs, scores[name]), packs[0]["cases"]
        )
        experiment.write_report(args.output, report)
    report["mean_minimum_minus_mean_pp"] = compare(
        packs, scores["mean_and_minimum"], scores["mean_control"], multi
    )
    experiment.write_report(args.output, report)


if __name__ == "__main__":
    main()
