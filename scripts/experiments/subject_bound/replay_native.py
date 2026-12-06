"""Check the native role contrast against the original cached positive prompts."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.detection import DetectionCache
from rcr.common.io import write_json
from rcr.common.runtime import configure_determinism

from diagnose import margin_stats, native_bank
from inputs import Paths, load, read
from train_eval import Cohort, PROTOCOL


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    configure_determinism()
    torch.set_num_threads(3)
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    cache = DetectionCache(paths.detections)
    names = ("dev", "confirm", "extra")
    native, _ = native_bank(paths, cache, 0, names, "D", raw_only=True)
    vision = F.normalize(load(paths.scene / "index.pt")["global_features"].float())
    checked = {}
    for seed in PROTOCOL["seeds"]:
        for name in names:
            cohort = Cohort(paths, cache, name, seed)
            prior = read(paths.output / f"D-E4-{seed}/{name}-diagnostics.json")
            rows, errors = [], []
            for row in prior["per_pair"]:
                qid = row["sample_id"]
                target = vision[cache.by_id[cohort.catalog[qid]["target"]]]
                positive = native[name, qid, "positive-raw"]
                wrong = native[name, qid, "wrong-raw"]
                margin = float(target @ (positive - wrong))
                errors.append(abs(margin - row["native_global"]))
                rows.append({**row, "native_global": margin})
            stats = margin_stats(rows)
            assert stats["native_role_error_accounting"] == prior["binding"]["native_role_error_accounting"]
            for kind in ("all", "pure", "rewrite"):
                for key in ("n", "correct", "ties"):
                    assert stats[kind]["native_global"][key] == prior["binding"][kind]["native_global"][key]
            checked[f"{name}-{seed}"] = {"pairs": len(rows), "maximum_score_error": max(errors, default=0.),
                                         "native_role_error_accounting": stats["native_role_error_accounting"]}
    write_json(paths.output / "native-archive-verification.json", checked)
    print("Native cosine conclusions reproduced with verified archived positive prompts", flush=True)


if __name__ == "__main__":
    main()
