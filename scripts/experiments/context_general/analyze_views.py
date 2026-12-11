"""Score Subject-view arms (per-text Subject sentence embeddings) as the context H.

H(order) = a * sum_k cos(view_k, person of Subject k in that order)
         + b * sum_k cos(sentence, person_k) + c * cos(sentence, pair union crop)
with frozen pooled SigLIP 2 crops of the 768-px plan. Usage:
  python -m scripts.experiments.context_general.analyze_views <arm> [<arm> ...]
"""

import json
import sys

import torch
import torch.nn.functional as F

from scripts.experiments.context_general.build_plan import RUN
from scripts.experiments.context_general.evaluate import Runs, line, pair_counts
from scripts.experiments.context_optim.common import OUT as OPTIM

MIXES = {"bound": (1, 0, 0), "bound+pair": (1, 0, 1), "bound+free+pair": (1, 1, 1)}
WEIGHTS = tuple(
    float(w) for w in __import__("os").environ.get("VIEW_WEIGHTS", "1.0").split(",")
)


def pooled_bank():
    saved = torch.load(
        OPTIM / "regions/views-768.pt", map_location="cpu", weights_only=True
    )
    return F.normalize(saved["vectors"][:, 0].float(), dim=-1)


def components(vectors, bank, ints, text_column, first):
    """bound, swapped, free, pair cosines for candidate rows."""
    v = vectors[ints[:, text_column]]
    people = torch.stack((bank[ints[:, first]], bank[ints[:, first + 1]]), 1)
    bound = (v[:, :2] * people).sum(-1).sum(-1)
    swapped = (v[:, :2] * people.flip(1)).sum(-1).sum(-1)
    free = (v[:, 2:3] * people).sum(-1).sum(-1)
    pair = (v[:, 2] * bank[ints[:, first + 2]]).sum(-1)
    return bound, swapped, free, pair


def report(runs, bank, name):
    saved = torch.load(RUN / f"arms/{name}.pt", map_location="cpu", weights_only=False)
    vectors = F.normalize(saved["vectors"].float(), dim=-1)
    result = {"training": saved["result"], "retrieval": {}, "pairs": {}}
    learned = tuple(round(float(x), 3) for x in saved["weights"])
    mixes = {**MIXES, "learned": learned}

    def provider(mix):
        a, b, c = mix

        def read(cohort):
            ints = runs.cands[cohort.key]["ints"]
            bound, swapped, free, pair = components(vectors, bank, ints, 2, 3)
            common = b * free + c * pair
            return runs.scatter(cohort, a * bound + common, a * swapped + common)

        return read

    for label, mix in mixes.items():
        for weight in WEIGHTS:
            rows = runs.effects(provider(mix), weight)
            result["retrieval"][f"{label} w{weight}"] = rows
            print(line(f"{name} {label} w{weight}", rows), flush=True)
    result["hard_pairs"] = {
        label: runs.hard_pairs(provider(mix)) for label, mix in mixes.items()
    }
    print("   hard pairs bound:", result["hard_pairs"]["bound"], flush=True)
    for key, pairs in runs.pairs.items():
        ints = pairs["ints"]
        if not len(ints):
            continue
        pure = ints[:, 8].bool()
        positive, swapped, free_p, pair_p = components(vectors, bank, ints, 2, 4)
        negative, _, free_n, pair_n = components(vectors, bank, ints, 3, 4)
        checks = {
            "bound": pair_counts(positive - negative, pure),
            "bound+free+pair": pair_counts(
                positive + free_p + pair_p - negative - free_n - pair_n, pure
            ),
            "crop_swap": pair_counts(positive - swapped, pure),
        }
        result["pairs"][key] = checks
        c = checks["bound"]
        print(
            f"   pairs {key}: all {c['all']['correct']}/{c['all']['n']}"
            f" pure {c['pure']['correct']}/{c['pure']['n']}"
            f" (ties {c['pure']['ties']})"
            f" rewrite {c['rewrite']['correct']}/{c['rewrite']['n']}",
            flush=True,
        )
    (RUN / f"arms/{name}.report.json").write_text(json.dumps(result, indent=1))


def main():
    runs, bank = Runs(), pooled_bank()
    rows = runs.no_context()
    print(line("D without context (H = 0)", rows), flush=True)
    (RUN / "no-context.json").write_text(json.dumps(rows, indent=1))
    for name in sys.argv[1:]:
        report(runs, bank, name)


if __name__ == "__main__":
    main()
