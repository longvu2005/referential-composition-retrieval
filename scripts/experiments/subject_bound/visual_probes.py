"""Check renaming through ranking and probe the visual dependence of CLS."""
import argparse
from copy import copy
from pathlib import Path

import torch

from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism
from rcr.proposed.nn.encoders import SIGLIP_MODEL, SIGLIP_REVISION
from rcr.proposed.nn.pointers import canonical_subject_ids
from rcr.proposed.ranking import rerank_topm

from diagnose import masked_view, rename, score_inputs
from inputs import Paths, load, read
from models import ContextOnly, Evidence
from train_eval import Cohort, DEVICE, PROTOCOL, final_scores, score_rows


def cls_shortcut(model, cache, cohort):
    results = []
    for qid, (position, wrong) in cohort.verified.items():
        i = cohort.fixed["sample_ids"].index(qid)
        sample = cohort.public[i]
        row = cohort.fixed["rows"][qid]
        assignment = row["assignment"][position:position + 1]
        reference = cache.load_evidence(torch.tensor([row["query_index"]]))
        target = cache.load_evidence(row["targets"][position:position + 1], slots=assignment)
        entry = {"sample_id": qid, "kind": cohort.catalog[qid]["kind"]}
        for key, switches in (
            ("predicted", {}),
            ("scene_masked", {"scene": False}),
            ("person_masked", {"person": False}),
            ("all_visual_zero", {"person": False, "scene": False, "geometry": False}),
        ):
            ref = masked_view(reference, **switches)
            visual = masked_view(target, **switches)
            first = score_inputs(model, cohort.text, sample, ref, visual, row["membership"], assignment)[0]
            second = score_inputs(model, cohort.text, wrong, ref, visual, row["membership"], assignment)[0]
            entry[key] = float(first - second)
        results.append(entry)
    return results


def renaming_ranking(model, cache, cohort, scale, weight):
    selected = copy(cohort)
    number = 8
    selected.public = [rename(sample) for sample in cohort.public[:number]]
    for a, b in zip(selected.public, cohort.public[:number], strict=True):
        assert canonical_subject_ids(a) == canonical_subject_ids(b)
    a, _ = score_rows(model, cache, cohort, row_limit=number)
    b, _ = score_rows(model, cache, selected, row_limit=number)
    # Equality of the original archive prompt after canonicalizing Subject IDs
    # keeps global cosine fixed as well as the predicted assignment and coverage.
    base, coverage = (cohort.fixed[key] if key == "base" else cohort.coverage
                      for key in ("base", "coverage"))
    scores = [final_scores(base, coverage, values, scale, weight) for values in (a, b)]
    ranks = [rerank_topm(cohort.fixed["coarse_rankings"], cohort.fixed["coarse_topm"], s) for s in scores]
    assert torch.equal(a, b) and torch.equal(*ranks)
    return {"queries": number, "H_max_absolute_difference": float((a - b).abs().max()),
            "identical_ranks": True}


def tensor_counts():
    from transformers import SiglipTextConfig, SiglipTextModel, SiglipVisionConfig, SiglipVisionModel

    configs = [module.from_pretrained(SIGLIP_MODEL, revision=SIGLIP_REVISION)
               for module in (SiglipTextConfig, SiglipVisionConfig)]
    with torch.device("meta"):
        towers = [SiglipTextModel(configs[0]), SiglipVisionModel(configs[1])]
    return {key: sum(p.numel() for p in tower.parameters())
            for key, tower in zip(("text", "vision"), towers, strict=True)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    configure_determinism()
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    cache = Evidence(paths, {"crop4"})
    cache.mode = "crop4"
    lock = read(paths.output / "selection-lock.json")
    archive = Path(__file__).resolve().parents[3] / "legacy-cls"
    probes = {"siglip2_parameters": tensor_counts(), "seeds": {}}
    for seed in PROTOCOL["seeds"]:
        result = {}
        for arm in ("E2", "E4"):
            folder = paths.output / f"D-{arm}-{seed}"
            checkpoint = folder / "checkpoint.pt"
            assert sha256_file(checkpoint) == lock["checkpoints"][folder.name]["sha256"]
            state = load(checkpoint)
            model = ContextOnly(PROTOCOL["arms"][arm][1], archive, **PROTOCOL["model"]).eval().to(DEVICE)
            model.load_state_dict(state["model"])
            output = {}
            for name in ("dev", "confirm", "extra"):
                cohort = Cohort(paths, cache, name, seed)
                if arm == "E4":
                    output[name] = renaming_ranking(model, cache, cohort, state["calibration"], .12)
                else:
                    output[name] = cls_shortcut(model, cache, cohort)
            result[arm] = output
        probes["seeds"][str(seed)] = result
    write_json(paths.output / "visual-probes.json", probes)
    print("Visual mask and end-to-end ranking probes passed", flush=True)


if __name__ == "__main__":
    main()
