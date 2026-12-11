"""Score trained reasoner arms: retrieval as A4 replacement, binding checks, controls.

Usage: python -m scripts.experiments.context_general.analyze <arm> [<arm> ...]
Each arm is runs/rcr-context-general-20261207/arms/<arm>.pt from the GPU run.
Writes arms/<arm>.report.json and prints a compact summary.
"""

import json
import sys

import torch

from scripts.experiments.context_general.build_plan import RUN
from scripts.experiments.context_general.evaluate import Runs, line, pair_counts

WEIGHTS = (0.5, 1.0, 1.5, 2.0)


def report(runs, name):
    saved = torch.load(RUN / f"arms/{name}.pt", map_location="cpu", weights_only=False)
    outputs = saved["outputs"]
    result = {"training": saved["result"], "retrieval": {}, "pairs": {}}

    def provider(control):
        def read(cohort):
            entry = outputs[cohort.key]
            return runs.scatter(
                cohort, entry[f"{control}/bound"], entry[f"{control}/swapped"]
            )

        return read

    for weight in WEIGHTS:
        rows = runs.effects(provider("none"), weight)
        result["retrieval"][f"replace w{weight}"] = rows
        print(line(f"{name} replace w{weight}", rows), flush=True)
    best = max(
        WEIGHTS, key=lambda w: result["retrieval"][f"replace w{w}"]["train"]["full"]
    )
    result["train_selected_weight"] = best
    for control in ("visual_null", "geometry_only"):
        rows = runs.effects(provider(control), best)
        result["retrieval"][f"{control} w{best}"] = rows
        print(line(f"{name} {control} w{best}", rows), flush=True)
    rows = runs.effects(provider("none"), best, combine_a4=1.0)
    result["retrieval"][f"A4 + arm w{best}"] = rows
    print(line(f"{name} A4+arm w{best}", rows), flush=True)
    result["hard_pairs"] = runs.hard_pairs(provider("none"))
    print("   hard pairs", result["hard_pairs"], flush=True)
    for key, entry in outputs.items():
        pairs = runs.pairs[key]
        if not len(pairs["ints"]) or "pair/positive/none/bound" not in entry:
            continue
        pure = pairs["ints"][:, 8].bool()
        checks = {}
        for control in ("none", "visual_null", "geometry_only"):
            margin = (
                entry[f"pair/positive/{control}/bound"]
                - entry[f"pair/negative/{control}/bound"]
            ).float()
            checks[control] = pair_counts(margin, pure)
        swap = (
            entry["pair/positive/none/bound"] - entry["pair/positive/none/swapped"]
        ).float()
        checks["crop_swap"] = pair_counts(swap, pure)
        result["pairs"][key] = checks
        c = checks["none"]
        print(
            f"   pairs {key}: all {c['all']['correct']}/{c['all']['n']}"
            f" pure {c['pure']['correct']}/{c['pure']['n']}"
            f" rewrite {c['rewrite']['correct']}/{c['rewrite']['n']}"
            f" | visual-null pure ties {checks['visual_null']['pure']['ties']}"
            f" | geometry-only pure {checks['geometry_only']['pure']['correct']}",
            flush=True,
        )
    (RUN / f"arms/{name}.report.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    runs = Runs()
    rows = runs.no_context()
    print(line("D without context (H = 0)", rows), flush=True)
    (RUN / "no-context.json").write_text(json.dumps(rows, indent=1))
    for name in sys.argv[1:]:
        report(runs, name)


if __name__ == "__main__":
    main()
