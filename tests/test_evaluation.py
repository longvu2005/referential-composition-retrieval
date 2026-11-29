"""Benchmark metrics, report integrity and result export."""

import csv
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import pytest
import torch

from rcr.common.data import required_identity_ids
from rcr.dataset.cases import CASE_TYPES
from rcr.evaluation.evaluate import (
    TopMSelectionEvaluator,
    evaluate_rankings,
    evaluate_retrieval_output,
)
from rcr.evaluation.metrics import (
    average_precision,
    candidate_recall_at_k,
    recall_at_k,
)
from rcr.evaluation.report import ReportError
from rcr.evaluation.runner import evaluate_run
from rcr.proposed.retrieve import retrieve
from tools.report import main

# Identity and Full Positive metrics.


def test_full_and_identity_metrics_use_their_own_positive_sets():
    gallery = ["q", "p1", "p2", "wrong_id", "wrong_state"]
    identities = {image: {"A", "B"} for image in gallery}
    identities["wrong_id"] = {"A"}
    sample = {
        "sample_id": "query",
        "case_type": "DUAL",
        "query_image_id": "q",
        "subjects": [
            {"subject_id": 1, "identity_ids": ["A"]},
            {"subject_id": 2, "identity_ids": ["B"]},
        ],
        "positive_image_ids": ["p1", "p2"],
    }
    result = evaluate_rankings(
        [sample],
        gallery,
        identities,
        {"query": ["wrong_id", "p1", "wrong_state", "p2"]},
    )
    assert result["overall"]["full_map"] == pytest.approx(0.5)
    assert result["overall"]["id_map"] == pytest.approx((1 / 2 + 2 / 3 + 3 / 4) / 3)
    assert result["overall"]["full_r1"] == 0
    assert result["overall"]["full_r5"] == 1
    assert result["by_case"]["DUAL"]["full_map"] == pytest.approx(0.5)


def test_topm_selection_keeps_official_float_summation_and_fixed_tail():
    generator = torch.Generator().manual_seed(81)
    gallery = [str(i) for i in range(151)]
    coarse = torch.stack([torch.randperm(150, generator=generator) for _ in range(16)])
    samples = []
    for index in range(len(coarse)):
        positives = torch.randperm(150, generator=generator)[: 1 + index * 7]
        samples.append(
            {
                "sample_id": str(index),
                "case_type": CASE_TYPES[index % len(CASE_TYPES)],
                "positive_image_ids": [gallery[i] for i in positives],
            }
        )
    width = 37
    evaluator = TopMSelectionEvaluator(
        samples,
        {
            "gallery_ids": gallery,
            "coarse_rankings": coarse,
            "coarse_topm": coarse[:, :width],
        },
    )
    for _ in range(19):
        orders = torch.stack(
            [torch.randperm(width, generator=generator) for _ in samples]
        )
        result = evaluator.evaluate(orders)
        aps = []
        for sample, row, order in zip(samples, coarse, orders, strict=True):
            ranked = torch.cat((row[:width][order], row[width:]))
            aps.append(
                average_precision(
                    [gallery[i] for i in ranked], sample["positive_image_ids"]
                )
            )
        assert result["overall"]["full_map"] == fmean(aps)
        for case in CASE_TYPES:
            assert result["by_case"][case]["full_map"] == fmean(
                ap
                for ap, sample in zip(aps, samples, strict=True)
                if sample["case_type"] == case
            )


def _random_benchmark(seed, *, num_images=97, num_queries=24):
    generator = torch.Generator().manual_seed(seed)
    gallery = [f"g{i}" for i in range(num_images)]
    identities = {
        image: {"A", "B"} if i % 3 else {"A"} for i, image in enumerate(gallery)
    }
    samples = []
    for index in range(num_queries):
        query = gallery[index]
        required = ["A", "B"] if index % 2 else ["A"]
        pool = [
            image
            for image in gallery
            if image != query and set(required) <= identities[image]
        ]
        chosen = torch.randperm(len(pool), generator=generator)[: 1 + index % 9]
        samples.append(
            {
                "sample_id": f"s{index}",
                "case_type": CASE_TYPES[index % len(CASE_TYPES)],
                "query_image_id": query,
                "subjects": [{"subject_id": 1, "identity_ids": required}],
                "positive_image_ids": [pool[i] for i in chosen.tolist()],
            }
        )
    orders = []
    for index in range(num_queries):
        others = torch.tensor([i for i in range(num_images) if i != index])
        orders.append(others[torch.randperm(len(others), generator=generator)])
    orders = torch.stack(orders)
    return gallery, identities, samples, orders


def test_rankings_are_scored_exactly_like_the_scalar_metrics():
    gallery, identities, samples, orders = _random_benchmark(2005)
    rankings = {
        sample["sample_id"]: [gallery[i] for i in order.tolist()]
        for sample, order in zip(samples, orders, strict=True)
    }
    coarse = {
        sample["sample_id"]: rankings[sample["sample_id"]][: 10 + index]
        for index, sample in enumerate(samples)
    }
    ks = (1, 7, 40)
    result = evaluate_rankings(samples, gallery, identities, rankings, coarse, ks)
    for sample, row in zip(samples, result["per_query"], strict=True):
        ranking, shortlist = rankings[sample["sample_id"]], coarse[sample["sample_id"]]
        full = sample["positive_image_ids"]
        required = set(required_identity_ids(sample))
        identity = [
            image
            for image in gallery
            if image != sample["query_image_id"] and required <= identities[image]
        ]
        assert row["num_id_positives"] == len(identity)
        assert row["full_ap"] == average_precision(ranking, full)
        assert row["id_ap"] == average_precision(ranking, identity)
        for k in (1, 5, 10):
            assert row[f"full_r{k}"] == recall_at_k(ranking, full, k)
            assert row[f"id_r{k}"] == recall_at_k(ranking, identity, k)
        for k in ks:
            assert row[f"candidate_recall_{k}"] == candidate_recall_at_k(
                shortlist, full, k
            )
            assert row[f"candidate_hit_{k}"] == recall_at_k(shortlist, full, k)


def test_saved_index_rankings_match_image_id_evaluation():
    gallery, identities, samples, orders = _random_benchmark(1812)
    generator = torch.Generator().manual_seed(9)
    width = 30
    shuffle = torch.stack([torch.randperm(width, generator=generator) for _ in samples])
    fine = torch.cat((orders[:, :width].gather(1, shuffle), orders[:, width:]), 1)
    data = SimpleNamespace(
        gallery_ids=gallery,
        images_by_id={image: {"path": f"val/{image}.jpg"} for image in gallery},
        splits={"val": [sample["sample_id"] for sample in samples]},
        gt_head_boxes_by_image={
            image: [{"identity_id": identity} for identity in sorted(values)]
            for image, values in identities.items()
        },
    )
    output = {
        "gallery_ids": gallery,
        "sample_ids": data.splits["val"],
        "rankings": fine.to(torch.int32),
        "coarse_rankings": orders,
        "coarse_topm": orders[:, :width],
        "fine_rankings": fine,
    }
    result = evaluate_retrieval_output(data, samples, output, (3, width), split="val")

    def named(rows):
        return {
            sample["sample_id"]: [gallery[i] for i in row.tolist()]
            for sample, row in zip(samples, rows, strict=True)
        }

    expected = evaluate_rankings(
        samples, gallery, identities, named(fine), named(orders), (3, width)
    )
    branch = evaluate_rankings(
        samples, gallery, identities, named(orders), candidate_ks=()
    )
    for row, reference, coarse in zip(
        result["per_query"], expected["per_query"], branch["per_query"], strict=True
    ):
        assert {key: row[key] for key in reference} == reference
        assert row["coarse_full_ap"] == coarse["full_ap"]
        assert row["fine_id_r5"] == reference["id_r5"]
    assert {key: result["overall"][key] for key in expected["overall"]} == expected[
        "overall"
    ]

    with_query = orders[:, :width].clone()
    with_query[:, 0] = torch.arange(len(samples))
    for field, rows, message in (
        ("rankings", torch.cat((fine[:, :1], fine[:, :-1]), 1), "full gallery"),
        ("fine_rankings", fine.clone().fill_(len(gallery)), "invalid gallery index"),
        ("coarse_topm", orders[:, :width].clone().fill_(0), "duplicates"),
        ("coarse_topm", with_query, "query or unknown"),
    ):
        broken = {**output, field: rows}
        if field == "coarse_topm":
            broken.pop("coarse_rankings")
            broken.pop("fine_rankings")
        with pytest.raises(ValueError, match=message):
            evaluate_retrieval_output(data, samples, broken, (3,), split="val")


def test_topm_scores_select_the_stable_descending_sort_positions():
    generator = torch.Generator().manual_seed(5)
    gallery = [str(i) for i in range(80)]
    coarse = torch.stack([torch.randperm(80, generator=generator) for _ in range(12)])
    samples = [
        {
            "sample_id": str(index),
            "case_type": CASE_TYPES[index % len(CASE_TYPES)],
            "positive_image_ids": [
                gallery[i]
                for i in torch.randperm(80, generator=generator)[: 1 + index].tolist()
            ],
        }
        for index in range(len(coarse))
    ]
    width = 25
    evaluator = TopMSelectionEvaluator(
        samples,
        {
            "gallery_ids": gallery,
            "coarse_rankings": coarse,
            "coarse_topm": coarse[:, :width],
        },
    )
    for trial in range(8):
        scores = torch.randint(-2, 3, (len(samples), width), generator=generator) / 2
        scores[scores == 0] = torch.tensor([0.0, -0.0])[trial % 2]
        scores[:3, 20:] = -torch.inf
        if trial == 7:
            scores[1, 2] = torch.nan
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        assert evaluator.evaluate_scores(scores) == evaluator.evaluate(order)


# Report integrity and export.


def test_default_report_exports_evaluated_proposed_results(saved_pipeline, tmp_path):
    cfg, data, _ = saved_pipeline
    cfg["output"]["dir"] = str(tmp_path / "runs" / "proposed" / "selected")
    output = retrieve(cfg)
    metrics = evaluate_run(cfg, data=data, output=output)

    paths = main(
        [
            "--split",
            "val",
            "--runs-root",
            str(tmp_path / "runs"),
            "--output-dir",
            str(tmp_path / "tables"),
        ]
    )
    assert {path.name for path in paths} == {
        f"{name}.{extension}"
        for name in ("overall", "by_case")
        for extension in ("csv", "md", "tex")
    }
    with (tmp_path / "tables/val/overall.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["Method"] == "proposed"
    assert float(rows[0]["Full-mAP"]) == metrics["overall"]["full_map"]


def test_report_rejects_modified_run_metadata_before_writing(saved_pipeline, tmp_path):
    from rcr.evaluation.report import generate_report

    cfg, data, _ = saved_pipeline
    output = retrieve(cfg)
    evaluate_run(cfg, data=data, output=output)
    directory = Path(cfg["output"]["dir"]) / "val"
    metadata = directory / "run.json"
    run = json.loads(metadata.read_text())
    run["checkpoint_sha256"] = "a" * 64
    metadata.write_text(json.dumps(run))
    report_root = tmp_path / "tables"

    with pytest.raises(ReportError, match="different run.json"):
        generate_report({"proposed": directory}, split="val", output_dir=report_root)
    assert not report_root.exists()
