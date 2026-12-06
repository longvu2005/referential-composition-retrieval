"""Recompute assignment-dependent FAFA scores on the archived RTX 4060 cache."""

import argparse
import hashlib
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from rcr.common.io import sha256_file
from rcr.common.runtime import configure_determinism
from rcr.proposed.cache.store import GalleryCache, gallery_cache_options

RUNS = {0: "current-seed0", 21: "gate0-seed21"}
COMPONENTS = (0, 2, 3, 4, 5)


def caption_values(runner, request, prompts_path):
    prompts = torch.load(prompts_path, weights_only=True, map_location="cpu", mmap=True)
    assert prompts["sample_ids"] == request["sample_ids"]
    positions = torch.tensor([runner.cache.by_id[im] for im in request["gallery_ids"]])
    vision = F.normalize(runner.scene["global_features"][positions], dim=-1)
    indices = request["changed_indices"]
    language = prompts["vectors"][indices, 1]
    return (language @ vision.T).gather(1, request["coarse_topm"].long())


def identity_scores(runner, cache, req, rerank):
    order, samples = req["coarse_topm"].long(), req["samples"]
    query_ids = [row["sample_id"] for row in samples]
    packed = {
        "gallery_ids": req["gallery_ids"],
        "coarse_topm": torch.cat((order, order)),
        "sample_ids": [f"{key}/{q}" for key in ("old", "new") for q in query_ids],
        "rows": {
            f"{key}/{q}": value
            for key in ("old", "new")
            for q, value in req[key].items()
        },
    }
    values = rerank.identity_margins(packed, True, cache, runner.model, runner.device)
    return dict(zip(("old", "new"), values.split(len(order)), strict=True))


@torch.inference_mode()
def score(args, payload):
    pilot = args.root / "rcr-siglip2-pilot-20261205"
    extended = args.scratch / "rcr-siglip2-identity-pilot-20261205"
    sys.path.insert(0, str(pilot))
    import assigned_fda
    import rerank

    expected = payload["locks"]
    assert sha256_file(pilot / "locked-confirmation.json") == expected["fafa_lock"]
    assert sha256_file(pilot / "assigned_fda.py") == expected["assigned_script"]
    assert sha256_file(pilot / "rerank.py") == expected["rerank_script"]
    result = {}
    for seed in sorted({item["seed"] for item in payload["cases"].values()}):
        name = RUNS[seed]
        runner = assigned_fda.Runner(pilot / name)
        assert sha256_file(runner.checkpoint) == expected["checkpoints"][seed]
        assert runner.cache.detection_cache_id == expected["detection_cache_id"]
        for tag, request in payload["cases"].items():
            if request["seed"] != seed:
                continue
            if request["cohort"] == "extra":
                config = dict(runner.cfg)
                config["data"] = {
                    **runner.cfg["data"],
                    "fafa_query_cache": str(
                        extended / "expanded-input-stage/expanded-input/person-queries"
                    ),
                }
                cache = GalleryCache(**gallery_cache_options(config))
                prompts = extended / "expanded/prompts/prompts-extra.pt"
            else:
                cache = runner.cache
                prompts = pilot / f"prompts-{request['cohort']}.pt"
            assert cache.cache_id == runner.cache.cache_id
            assert cache.scene_cache_id == request["scene_cache_id"]
            if not request["samples"]:
                result[tag] = {"indices": request["changed_indices"]}
                continue
            caption = caption_values(runner, request, prompts)
            identities = identity_scores(runner, cache, request, rerank)
            components = {"indices": request["changed_indices"]}
            for mode in ("old", "new"):
                rows = request[mode]
                coverage = torch.stack(
                    [rows[q["sample_id"]]["coverage"] for q in request["samples"]]
                )
                bound = assigned_fda.matched_fda(
                    cache,
                    request["samples"],
                    {"rows": rows},
                    runner.tokens,
                    runner.device,
                    runner.cfg["retrieval"]["fda_k"],
                )
                components[mode] = torch.stack(
                    (
                        assigned_fda.zscore(bound + 0.06 * coverage),
                        coverage,
                        identities[mode][..., 0],
                        identities[mode][..., 1],
                        rerank.robust(caption, coverage > 0).tanh(),
                    ),
                    dim=-1,
                )
                assert torch.isfinite(components[mode]).all()
            result[tag] = {
                **components,
                "prompts_sha256": sha256_file(prompts),
                "input_frozen_sha256": request["input_frozen_sha256"],
                "query_cache_id": cache.native.query_cache.cache_id,
            }
            print("Rebuilt FAFA", tag, len(request["samples"]), "queries", flush=True)
        del runner
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("/workspace/runs"))
    cli.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    args = cli.parse_args()
    torch.set_num_threads(4)
    configure_determinism()
    data = sys.stdin.buffer.read()
    payload = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    started = perf_counter()
    with redirect_stdout(sys.stderr):
        components = score(args, payload)
        result = {
            "input_sha256": hashlib.sha256(data).hexdigest(),
            "source_sha256": sha256_file(Path(__file__)),
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "seconds": perf_counter() - started,
            "archives": payload["locks"],
            "component_indices": COMPONENTS,
            "cases": components,
        }
    torch.save(result, sys.stdout.buffer)


if __name__ == "__main__":
    main()
