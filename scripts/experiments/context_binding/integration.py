"""Diagnose the interaction of order evidence with the frozen identity ranking."""

import json

import numpy as np
import torch

from scripts.experiments.context_binding.replay import (
    COHORTS,
    RUN,
    SEEDS,
    Replay,
    center,
    write,
)
from scripts.experiments.context_optim.common import (
    Cohort,
    load_torch,
    paired_ci,
    per_query,
)


def rank_errors(cohort, a4, sgts):
    """Pairs crossed by changing H, partitioned by the candidate's ID label."""
    rows = []
    for q in np.flatnonzero(cohort.cases == "RELATIONAL"):
        full = cohort.full[q]
        sid = cohort.output["sample_ids"][q]
        row = {"sample_id": sid, "n_positive": int(full.sum())}
        for label, valid in (
            ("same_id", cohort.same[q]),
            ("wrong_id", ~cohort.same[q]),
        ):
            neg = ~full & valid & a4[q].isfinite()
            ma = a4[q, full][:, None] - a4[q, neg]
            mb = sgts[q, full][:, None] - sgts[q, neg]
            row[label] = {
                "fixed": int(((ma < 0) & (mb > 0)).sum()),
                "broken": int(((ma > 0) & (mb < 0)).sum()),
            }
        rows.append(row)
    return rows


def main():
    torch.set_num_threads(4)
    path = RUN / "phase1"
    factors = json.loads((path / "factorial.json").read_text())
    report = {}
    for cohort in COHORTS:
        effects, individual = {}, {}
        for seed in SEEDS:
            c = Cohort(cohort, seed)
            r = Replay(c, load_torch(path / "raw" / f"h-{c.key}.pt"))
            sgts = r.h["sgts"]
            a4 = c.output["final_scores"]
            even, odd = center(sgts, c.context)
            sgts_c = 5.6448 * (0.0426 * (even + odd) / c.sigma).tanh()
            even_c = 5.6448 * (0.0426 * even / c.sigma).tanh()
            a4_c = 1.44 * r.g * c.readout(r.h["a4"])
            scale = factors["calibration"]["sgts_raw_gate"]["train_rms"]
            values = {
                "archived_sgts": sgts_c,
                "archived_sgts_even_only": even_c,
                "archived_sgts_gate_only": sgts_c * r.g,
                "archived_sgts_unbound_correct_id_only": even_c * c.same,
                "archived_sgts_correct_id_only": sgts_c * c.same,
                "wrong_id_uses_a4": torch.where(c.same, sgts_c, a4_c),
                "same_id_uses_a4": torch.where(c.same, a4_c, sgts_c),
                "fixed_sgts_even_only": (1.44 * r.g) * (even / scale).tanh(),
                "fixed_sgts_both_parts": (1.44 * r.g) * ((even + odd) / scale).tanh(),
                "fixed_sgts_odd_only": (1.44 * r.g) * (odd / scale).tanh(),
                "fixed_sgts_unbound_wrong_id_only": torch.where(c.same, a4_c, even_c),
            }
            for label, correction in values.items():
                d = r.ap(r.base + correction) - per_query(r.metric)
                effects.setdefault(label, []).append(d)
            individual[c.key] = rank_errors(c, a4, r.base + sgts_c)
        result = {}
        for label, deltas in effects.items():
            mean = np.mean(deltas, axis=0)
            result[label] = {
                case: paired_ci(mean[mask], c.albums[mask])
                for case, mask in (
                    ("all", np.ones(len(c.cases), bool)),
                    ("RELATIONAL", c.cases == "RELATIONAL"),
                    ("DUAL", c.cases == "DUAL"),
                )
            }
        report[cohort] = {"effects": result, "crossed_pairs": individual}
        print(
            cohort,
            {k: round(100 * v["RELATIONAL"]["mean"], 2) for k, v in result.items()},
            flush=True,
        )
        write(path / "integration.json", report)


if __name__ == "__main__":
    main()
