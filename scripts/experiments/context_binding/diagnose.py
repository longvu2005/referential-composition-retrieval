"""Ownership intervention and visual controls with the frozen SGTS head."""

from functools import cache

import torch

from rcr.proposed.supervision import align_identities
from scripts.experiments.context_binding.replay import (
    COHORTS,
    RUN,
    SEEDS,
    pair_concordance,
    swap_stats,
    write,
)
from scripts.experiments.context_general.build_plan import PLAN
from scripts.experiments.context_general.build_plan import RUN as GENERAL
from scripts.experiments.context_general.evaluate_all import pair_h
from scripts.experiments.context_general.heads import Evidence, load_head
from scripts.experiments.context_general.train_heads import inputs, load_bank
from scripts.experiments.context_optim.common import Cohort, load_torch


def score(head, x, remove_appearance=False, remove_geometry=False):
    both = []
    for sign, key in ((1.0, "bound"), (-1.0, "swapped")):
        appearance, a, s = head.parts(
            x[key], x["role"], x["sentence"], sign * x["anti"], x["sym"]
        )
        app = torch.zeros_like(appearance) if remove_appearance else appearance
        both.append(app if remove_geometry else app + a + s)
    return torch.stack(both, -1)


def pair_alignment(cohort, pairs):
    c, det = cohort, cohort.det

    @cache
    def identities(image, image_id):
        return align_identities(
            det.load_geometry(image),
            c.data.gt_head_boxes_by_image.get(image_id, []),
            settings={"head_iou": 0.5, "match_offset": 0.3},
        )

    result = []
    for q, m in pairs[:, :2].tolist():
        gallery_row = c.output["coarse_topm"][q, m]
        image = c.output["gallery_ids"][gallery_row]
        labels = identities(det.by_id[image], image)
        ids = [str(s["identity_ids"][0]) for s in c.samples[q]["subjects"]]
        found = [labels[i] for i in c.output["target_slots"][q][m].tolist()]
        result.append(found == ids)
    return torch.tensor(result, dtype=torch.bool)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    out = RUN / "phase1"
    trained = load_torch(GENERAL / "arms/sgts-rel-bind.pt")["vectors"]
    head = load_head(load_torch(GENERAL / "heads/rel-mixed.pt")["head"])
    bank = load_bank()
    evidence = Evidence(trained, bank)
    annotation = load_torch(RUN / "oracle-dev.pt")
    index = annotation["indices"]
    manual = {}
    for name, vectors in annotation["views"].items():
        modified = trained.clone()
        modified[index, :2] = vectors
        manual[name] = Evidence(modified, bank)
    probes = (
        ("sgts", evidence, "both"),
        *(
            (name, ev, part)
            for name, ev in manual.items()
            for part in ("both", "appearance", "geometry")
        ),
    )

    def features(label, routing, branch, rows, geom, offset):
        actual = inputs(routing, rows, geom, offset, 4)
        if branch == "both":
            return actual
        baseline = inputs(evidence, rows, geom, offset, 4)
        if branch == "appearance":
            return {**baseline, "bound": actual["bound"], "swapped": actual["swapped"]}
        return {**baseline, "role": actual["role"]}

    result = {"annotation": annotation["annotation"], "runs": {}}
    cases = ("RELATIONAL", "DUAL")
    for name in COHORTS:
        for seed in SEEDS:
            c = Cohort(name, seed)
            pairs = load_torch(PLAN / f"pairs-{c.key}.pt")
            h = load_torch(out / "raw" / f"h-{c.key}.pt")
            rows, geom = pairs["ints"], pairs["geometry"]
            q, m = rows[:, :2].T
            aligned = pair_alignment(c, rows)
            case = {k: torch.from_numpy(c.cases[q] == k) for k in cases}
            pure = rows[:, 8].bool()
            annotated = torch.isin(rows[:, 2:4], index).all(1)
            row_report = {}
            for stem, bank_evidence, branch in probes:
                label = stem if branch == "both" else f"{stem}_{branch}"
                if name != "dev" and label != "sgts":
                    continue
                pos = features(label, bank_evidence, branch, rows, geom, 2)
                neg = features(label, bank_evidence, branch, rows, geom, 3)
                renamed = dict(pos, role=-pos["role"], anti=-pos["anti"])
                candidate_order = rows.clone()
                candidate_order[:, 4:6] = rows[:, 4:6].flip(1)
                order_geometry = geom.reshape(-1, 2, 4).flip(1).flatten(1)
                reversed_evidence = features(
                    label, bank_evidence, branch, candidate_order, order_geometry, 2
                )
                pos_scores = score(head, pos)
                row_report[label] = {
                    "rename_max_error": float(
                        (score(head, renamed) - pos_scores).abs().max()
                    ),
                    "detection_order_inverse_assignment_error": float(
                        (score(head, reversed_evidence).flip(-1) - pos_scores)
                        .abs()
                        .max()
                    ),
                    "raw_margins": {},
                }
                for control, ap, geo in (
                    ("full", False, False),
                    ("appearance", False, True),
                    ("geometry", True, False),
                    ("visual_null_text_only", True, True),
                ):
                    a, b = score(head, pos, ap, geo), score(head, neg, ap, geo)
                    rows_result = {}
                    for k, case_mask in case.items():
                        for scope, mask in (
                            ("all", case_mask),
                            ("aligned", case_mask & aligned),
                            ("oracle_matched", case_mask & annotated),
                            ("oracle_aligned", case_mask & annotated & aligned),
                        ):
                            if label != "sgts" and not scope.startswith("oracle"):
                                continue
                            rows_result[f"{k}/{scope}"] = {
                                "verified_sentence": swap_stats(
                                    (a[:, 0] - b[:, 0])[mask]
                                ),
                                "rewrite": swap_stats(
                                    (a[:, 0] - b[:, 0])[mask & ~pure]
                                ),
                                "pure": swap_stats((a[:, 0] - b[:, 0])[mask & pure]),
                                "crop_swap_pure": swap_stats(
                                    (a[:, 0] - a[:, 1])[mask & pure]
                                ),
                                "even_sentence": swap_stats(
                                    (a.mean(-1) - b.mean(-1))[mask]
                                ),
                                "odd_sentence": swap_stats(
                                    ((a[:, 0] - a[:, 1] - b[:, 0] + b[:, 1]) / 2)[mask]
                                ),
                            }
                    row_report[label]["raw_margins"][control] = rows_result
            for label in ("a4", "s3h"):
                a = h[label][q, m]
                row_report[label] = {
                    k: {
                        "all": swap_stats((a[:, 0] - a[:, 1])[cmask & pure]),
                        "aligned": swap_stats(
                            (a[:, 0] - a[:, 1])[cmask & pure & aligned]
                        ),
                    }
                    for k, cmask in case.items()
                }
            if name == "dev":
                alt = {
                    "sgts": h["sgts"],
                    **{k: pair_h(c, v, head, "raw") for k, v in manual.items()},
                }
                plan = load_torch(PLAN / f"cands-{c.key}.pt")
                plan_rows = plan["ints"]
                query_valid = torch.zeros(len(c.samples), dtype=torch.bool)
                query_valid[plan_rows[torch.isin(plan_rows[:, 2], index), 0]] = True
                eval_support = c.context.clone()
                c.context &= query_valid[:, None]
                row_report["same_id_annotated_query_support"] = {
                    k: pair_concordance(v[..., 0], c) for k, v in alt.items()
                }
                c.context = eval_support
            result["runs"][c.key] = row_report
            for label in row_report.keys() - {
                "a4",
                "s3h",
                "same_id_annotated_query_support",
            }:
                scope = "oracle_matched" if name == "dev" else "all"
                data = row_report[label]["raw_margins"]["full"]
                print(
                    c.key,
                    label,
                    {
                        k: {
                            m: (n["wins"], n["ties"], n["n"])
                            for m, n in data[f"{k}/{scope}"].items()
                            if m in ("verified_sentence", "pure")
                        }
                        for k in cases
                    },
                    flush=True,
                )
            write(out / "ownership-factorial.json", result)


if __name__ == "__main__":
    main()
