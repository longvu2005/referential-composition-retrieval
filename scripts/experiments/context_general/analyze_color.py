"""Direction 4: score native SigLIP 2 colour prompts as the context H (no learning).

H(order) is the cosine between the union crop coloured for that order and the
colour-referenced sentence; the swapped order exchanges the two colours on the
image. Writes runs/rcr-context-general-20261207/color-report.json.
"""

import json

import torch
import torch.nn.functional as F

from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_general.evaluate import Runs, line, pair_counts
from scripts.experiments.context_optim.common import OUT as OPTIM

WEIGHTS = (0.5, 1.0, 1.5)


def main():
    saved = torch.load(RUN / "color.pt", map_location="cpu", weights_only=True)
    images = F.normalize(saved["images"].float(), dim=-1)  # [R,4,768]
    texts = F.normalize(saved["texts"].float(), dim=-1)
    color_rows = json.loads((PLAN / "color-rows.json").read_text())
    rows768 = json.loads((OPTIM / "regions/plan-768.json").read_text())["rows"]
    row_of = torch.full((len(rows768),), -1, dtype=torch.long)
    row_of[torch.tensor(color_rows)] = torch.arange(len(color_rows))
    slot = torch.tensor(
        [r["key"][2] if r["key"][0].endswith("person") else -1 for r in rows768]
    )

    def scores(ints, text_column, variant):
        first = 4 if ints.shape[1] == 9 else 3  # person_a, person_b, pair columns
        a, b = slot[ints[:, first]], slot[ints[:, first + 1]]
        pair = row_of[ints[:, first + 2]]
        bound = (a > b).long() + 2 * variant
        swapped = (a < b).long() + 2 * variant
        text = texts[ints[:, text_column]]
        index = torch.arange(len(ints))
        return (
            (images[pair, bound] * text).sum(-1),
            (images[pair, swapped] * text).sum(-1),
            index,
        )

    runs = Runs()
    report = {"retrieval": {}, "pairs": {}}
    for variant, name in enumerate(("box", "blur")):

        def provider(cohort, variant=variant):
            ints = runs.cands[cohort.key]["ints"]
            bound, swapped, _ = scores(ints, 2, variant)
            return runs.scatter(cohort, bound, swapped)

        for weight in WEIGHTS:
            rows = runs.effects(provider, weight)
            report["retrieval"][f"{name} w{weight}"] = rows
            print(line(f"colour {name} replace w{weight}", rows), flush=True)
        report[f"hard_pairs_{name}"] = runs.hard_pairs(provider)
        print("   hard pairs", report[f"hard_pairs_{name}"], flush=True)
        for key, pairs in runs.pairs.items():
            ints = pairs["ints"]
            if not len(ints):
                continue
            pure = ints[:, 8].bool()
            positive, swapped, _ = scores(ints, 2, variant)
            negative, _, _ = scores(ints, 3, variant)
            checks = {
                "caption": pair_counts(positive - negative, pure),
                "colour_swap": pair_counts(positive - swapped, pure),
            }
            report["pairs"][f"{name}/{key}"] = checks
            c, s = checks["caption"], checks["colour_swap"]
            print(
                f"   {name} pairs {key}:"
                f" caption all {c['all']['correct']}/{c['all']['n']}"
                f" pure {c['pure']['correct']}/{c['pure']['n']}"
                f" | colour swap pure {s['pure']['correct']}/{s['pure']['n']}",
                flush=True,
            )
    (RUN / "color-report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
