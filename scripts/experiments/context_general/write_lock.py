"""Write unified-lock.json: selected configs, fingerprints and effects per cohort.

Usage: python -m scripts.experiments.context_general.write_lock
"""

import hashlib
import json

from scripts.experiments.context_general.build_plan import PLAN, RUN
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import ROOT

GENERAL = "Unified general: SGTS + single final"
BEST = "S3H + single final"


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()}


def main():
    configs = json.loads((RUN / "unified-configs-final.json").read_text())
    effects = json.loads((RUN / "unified-eval-final.json").read_text())
    folder = ROOT / "scripts/experiments/context_general"
    code = sorted(folder.glob("[a-z_]*.py")) + sorted(folder.glob("remote/[a-z_]*.py"))
    evidence = [
        RUN / "heads/single-nogeo.pt",
        RUN / "heads/rel-mixed.pt",
        RUN / "arms/sgts-rel-bind.pt",
        RUN / "people-views.pt",
        OPTIM / "regions/views-768.pt",
        OPTIM / "recipe-lock.json",
        PLAN / "texts.json",
        PLAN / "single-texts.json",
        PLAN / "single-text-vectors.pt",
        PLAN / "trainlarge.pt",
        PLAN / "single-train.pt",
    ]
    for pattern in ("cands-*.pt", "single-*-*.pt", "cache-people-*.pt"):
        evidence += sorted(p for p in PLAN.glob(pattern) if not p.name.startswith("."))
    searches = [
        RUN / f"{name}.json"
        for name in (
            "single-search-fallback-mean",
            "single-search-fallback-best",
            "single-search-bound",
            "single-search-any",
            "single-search-any-fallback",
            "single-search-scene",
            "single-search-cache",
            "single-ablation",
            "pair-search",
            "unified-eval-seeds",
        )
    ]
    baseline = sorted(
        p
        for p in (ROOT / "runs/rcr-context-reasoner-20261206/baseline").glob("*.pt")
        if not p.name.startswith(".")
    )
    lock = {
        "campaign": "runs/rcr-context-general-20261207",
        "baseline": "locked integrated D+A4 (runs/rcr-context-reasoner-20261206)",
        "selected": {
            "general": {"label": GENERAL, "config": configs[GENERAL]},
            "best": {"label": BEST, "config": configs[BEST]},
        },
        "score": {
            "single": (
                "S = S_frozen + lambda tanh((H - median_q H_unbound) / tau) on "
                "INDIVIDUAL and GROUP; H = H_bound of the matched people, or the "
                "imputed unbound evidence scaled by rho when no person is matched"
            ),
            "pair_general": (
                "S = S_D + 0.48 g + lambda tanh(c (H_bound - median_q H_unbound) / "
                "sigma) on RELATIONAL and DUAL, H from the Subject-view head"
            ),
            "pair_best": "locked A4 readout with the S3H recipe",
        },
        "fit": {
            "heads": "canonical TRAIN groups (listwise + binding contrast)",
            "readout_scalars": "TRAIN 480 cohort, direct Full AP, album cross-fit",
            "selection": "DEV 128",
            "diagnostic": "CONFIRM 188 and VAL 325, both opened earlier",
        },
        "seeds": [0, 21],
        "effects_vs_d_a4": {
            label: {k: v for k, v in row.items() if k != "config"}
            for label, row in effects.items()
        },
        "code_sha256": table(code),
        "evidence_sha256": table(evidence),
        "search_sha256": table(searches),
        "baseline_sha256": table(baseline),
        "canonical_test_evaluations": 0,
    }
    (RUN / "unified-lock.json").write_text(json.dumps(lock, indent=1))
    print(
        "wrote unified-lock.json:",
        len(lock["code_sha256"]),
        "code files,",
        len(lock["evidence_sha256"]),
        "evidence files,",
        len(lock["baseline_sha256"]),
        "baseline runs",
    )


if __name__ == "__main__":
    main()
