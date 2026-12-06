"""Independently verify copied checkpoints, assignments, calibration and rankings."""
import argparse
from pathlib import Path

import torch

from rcr.common.data import split_fingerprint
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.evaluation.evaluate import evaluate_retrieval_output
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.scores import bounded_context

from cohorts import load_cohort
from inputs import load, read


def verify_frozen(path, data, rows, split, detection):
    frozen = load(path)
    meta = read(path.with_name("base.json"))
    assert meta["frozen_candidates_sha256"] == sha256_file(path)
    assert split_fingerprint(data, split) == frozen["fingerprint"]
    assert list(frozen["rows"]) == frozen["sample_ids"] == [row["sample_id"] for row in rows]
    assert torch.equal(frozen["coarse_rankings"][:, :500], frozen["coarse_topm"])
    assert torch.equal(
        rerank_topm(frozen["coarse_rankings"], frozen["coarse_topm"], frozen["base"]),
        frozen["context_off_rankings"],
    )
    for row in frozen["rows"].values():
        assignment = row["assignment"].long()
        membership = row["membership"]
        counts = detection.offsets.diff()[row["targets"].long()]
        chosen = assignment >= 0
        assert (assignment < counts[:, None]).all() and (assignment >= -1).all()
        assert not (chosen & ~membership.gt(0).any(0)[None]).any()
        ordered = assignment.sort(1).values
        assert not (ordered[:, 1:].ge(0) & (ordered[:, 1:] == ordered[:, :-1])).any()
        weights = membership / membership.sum(1, keepdim=True).clamp_min(1e-6)
        coverage = ((chosen[:, None] * weights).sum(-1).clamp(0, 1)).mean(1)
        torch.testing.assert_close(coverage, row["coverage"], rtol=0, atol=1e-6)
    return frozen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("--artifacts", "--pilot", "--extra", "--output"):
        cli.add_argument(arg, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    root = args.artifacts
    data = {name: load_cohort(args.pilot, args.extra, name)
            for name in ("train", "dev", "confirm", "extra")}
    detection = DetectionCache(args.pilot / "cache/detections")
    frozen = {}
    for path in sorted(root.glob("*-*-*/frozen_candidates.pt")):
        family, seed, name = path.parent.name.split("-")
        frozen[family, seed, name] = verify_frozen(path, *data[name], detection)
    verified, numerical = [], {}
    for path in sorted(root.glob("*-*-*/checkpoint.pt")):
        state = load(path)
        checkpoint_hash = sha256_file(path)
        family, cell = path.parent.name.split("-", 1)
        arm, seed = cell.rsplit("-", 1)
        assert state["signature"]["frozen_candidates"] == sha256_file(
            root / f"{family}-{seed}-train/frozen_candidates.pt"
        )
        assert state["history"] == read(path.with_name("history.json")) and len(state["history"]) == 4
        assert state["signature"]["arm"] == arm and state["signature"]["seed"] == int(seed)
        assert state["calibration"]["count"] > 0 and state["calibration"]["scale"] >= 0.05
        assert not any(key.startswith(("grounding.", "person_proj.", "identity_head."))
                       for key in state["model"])
        assert set(state["optimizer"]["state"]).issubset(
            {key for group in state["optimizer"]["param_groups"] for key in group["params"]}
        )
        for ranking in sorted(path.parent.glob("*-rankings.pt")):
            if ranking.name.startswith("._"):
                continue
            name = ranking.name.split("-", 1)[0]
            scores = load(ranking)
            metrics = read(ranking.with_name(ranking.name.replace("-rankings.pt", "-metrics.json")))
            base = frozen[family, seed, name]
            data_obj, rows, split = data[name]
            assert scores["checkpoint_sha256"] == checkpoint_hash == metrics["checkpoint_sha256"]
            assert scores["sample_ids"] == base["sample_ids"] and scores["gallery_ids"] == base["gallery_ids"]
            assert torch.equal(scores["base"], base["base"])
            assert torch.equal(scores["coverage"], torch.stack([x["coverage"][:500] for x in base["rows"].values()]))
            assert not torch.count_nonzero(scores["H"][scores["coverage"] == 0])
            center, scale = (state["calibration"][key] for key in ("center", "scale"))
            weight = metrics.get("weight", metrics.get("lambda"))
            recovered = scores["base"] + weight * scores["coverage"] * bounded_context(
                scores["H"], scores["coverage"], 1., center, scale,
            )
            torch.testing.assert_close(recovered, scores["final"], rtol=2e-7, atol=2e-7)
            reranked = rerank_topm(base["coarse_rankings"], base["coarse_topm"], recovered)
            order = rerank_topm(base["coarse_rankings"], base["coarse_topm"], scores["final"])
            assert torch.equal(order, scores["rankings"].long())
            report = evaluate_retrieval_output(
                data_obj, rows, {**base, "rankings": order}, split=split,
            )
            assert report == metrics["metrics"], ranking
            key = str(ranking.relative_to(root))
            verified.append(key)
            numerical[key] = {"max_absolute_score_error": float((recovered - scores["final"]).abs().max()),
                              "rank_positions_changed_after_recomputing_tanh": int((order != reranked).sum()),
                              "top1_changed_after_recomputing_tanh": int((order[:, 0] != reranked[:, 0]).sum())}
    write_json(args.output, {"frozen_candidate_artifacts": len(frozen), "checked_rankings": verified,
                             "official_evaluator_exact": True, "stored_score_ranking_replay_exact": True,
                             "local_torch": str(torch.__version__), "cross_runtime_score_error": numerical})
    print(f"Verified {len(frozen)} frozen artifacts and {len(verified)} rankings", flush=True)


if __name__ == "__main__":
    main()
