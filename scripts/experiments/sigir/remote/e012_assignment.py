"""Compare independent and exact injective partial-assignment pooling."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from . import e011_binding_control as experiment
except ImportError:
    import e011_binding_control as experiment


def matching_partition(edges):
    """Sum products over partial one-to-one matchings. Private NULLs have weight 1."""
    references, people = edges.shape[-2:]
    if references == 1:
        return 1.0 + edges.sum((-1, -2))
    if references == 2:
        first, second = edges.unbind(-2)
        total = second.sum(-1, keepdim=True)
        return 1.0 + (first + second + first * (total - second)).sum(-1)

    # After processing each real detection, dp[subset] holds the sum of
    # products that assigned exactly those reference rows to real detections.
    bits = 1 << torch.arange(references, device=edges.device)
    subsets = torch.arange(1 << references, device=edges.device)
    contains = (subsets[:, None] & bits) != 0
    previous = subsets[:, None] ^ bits
    dp = (subsets == 0).to(edges.dtype).expand(*edges.shape[:-2], -1)
    for person in range(people):
        assigned = dp[..., previous] * (edges[..., None, :, person] * contains)
        dp = dp + assigned.sum(-1)
    return dp.sum(-1)


class AssignmentConjunction(nn.Module):
    def __init__(self, injective):
        super().__init__()
        self.injective = injective
        self.identity_scale = nn.Parameter(torch.tensor(math.log(math.expm1(2.0))))
        self.identity_bias = nn.Parameter(torch.zeros(()))
        self.condition = nn.Parameter(torch.zeros(2))
        self.image = nn.Sequential(
            nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.image[-1].weight)
        nn.init.zeros_(self.image[-1].bias)

    def forward(self, pairs, valid, reference, stats, image):
        x = (pairs[..., :3] - stats[0]) / stats[1]
        identity = F.softplus(self.identity_scale) * x[..., 0] + self.identity_bias
        condition = x[..., 1:3] @ self.condition
        keep = valid[:, :, None, :] & reference[:, None, :, None]
        edges = torch.stack((identity, identity + condition), dim=-3)
        edges = edges.clamp(-9, 9).exp() * keep[:, :, None]
        if self.injective:
            sizes = reference.sum(1)
            ratio = torch.zeros_like(image[..., 0])
            for size in range(1, reference.shape[1] + 1):
                q = (sizes == size).nonzero().flatten()
                if not len(q):
                    continue
                ranked = (
                    reference[q]
                    .to(torch.int8)
                    .argsort(dim=-1, descending=True, stable=True)[:, :size]
                )
                evidence = edges[q].gather(
                    -2,
                    ranked[:, None, None, :, None].expand(
                        -1, edges.shape[1], 2, -1, edges.shape[-1]
                    ),
                )
                identity_log_z, joint_log_z = (
                    matching_partition(evidence).log().unbind(-1)
                )
                ratio = ratio.index_copy(0, q, (joint_log_z - identity_log_z) / size)
        else:
            identity_log_z, joint_log_z = torch.log1p(edges.sum(-1)).sum(-1).unbind(-1)
            ratio = (joint_log_z - identity_log_z) / reference.sum(1).clamp_min(1)[
                :, None
            ]
        return self.image(image).squeeze(-1) + ratio


def compare(packs, a, b, multi_reference):
    evaluation = experiment.evaluation
    cases, albums = packs[0]["cases"], packs[0]["albums"]
    score_a, score_b = evaluation.seed_mean(packs, a), evaluation.seed_mean(packs, b)
    effects = {}
    for name, mask in {
        "all": np.ones(len(cases), dtype=bool),
        "multi_reference_both_D_seeds": multi_reference,
        **{case: cases == case for case in evaluation.CASES},
    }.items():
        effects[name] = {
            "n": int(mask.sum()),
            **{
                key: evaluation.paired_ci(
                    (score_a[key] - score_b[key])[mask], albums[mask]
                )
                for key in ("full_ap", "same_id_ap", "id_r1")
            },
        }
    return effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("person", "packs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    evaluation = experiment.evaluation
    packs, runs = experiment.read_runs(args.person, args.packs, "train")
    _, groups = np.unique(packs[0]["albums"], return_inverse=True)
    folds = torch.from_numpy(groups % experiment.FOLDS)
    multi = (torch.stack([r["reference"].sum(1) for r in runs]).amin(0) > 1).numpy()
    scores = {}
    report = {"steps": args.steps, "fit_seed": 0, "D_seeds": [0, 21], "arms": {}}
    locked = [pack["base_locked"] for pack in packs]
    report["locked"] = evaluation.summarize(
        evaluation.seed_mean(packs, locked), packs[0]["cases"]
    )
    for injective, name in ((False, "independent"), (True, "injective")):
        held_scores = {}
        for fold in range(experiment.FOLDS):
            held = folds == fold
            torch.manual_seed(0)
            model = AssignmentConjunction(injective).to(device)
            stats = experiment.standardization(runs, ~held, device)
            experiment.fit(model, runs, ~held, stats, device, 0, args.steps)
            for d, run in enumerate(runs):
                for control, rank in experiment.score_interventions(
                    model, run, held, stats, device
                ).items():
                    if control not in held_scores:
                        held_scores[control] = [
                            torch.empty_like(part["base"]) for part in runs
                        ]
                    held_scores[control][d][held] = rank
            print(f"{name} TRAIN fold {fold + 1}/{experiment.FOLDS}", flush=True)
        scores[name] = held_scores["bound"]
        report["arms"][name] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "interventions": experiment.paired_report(packs, held_scores),
            "vs_locked_pp": compare(packs, scores[name], locked, multi),
        }
        experiment.write_report(args.output, report)
    report["injective_minus_independent_pp"] = compare(
        packs, scores["injective"], scores["independent"], multi
    )
    experiment.write_report(args.output, report)


if __name__ == "__main__":
    main()
