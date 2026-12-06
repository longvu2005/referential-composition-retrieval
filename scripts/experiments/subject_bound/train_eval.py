"""Run the fixed-cohort Stage B factorial and score it with the RCR evaluator."""
import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from rcr.common.data import inference_samples, split_fingerprint
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import derive_seed, derived_generator, numerical_runtime, seed_everything
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import TopMSelectionEvaluator, evaluate_retrieval_output, selection_metrics
from rcr.evaluation.provenance import digest_json
from rcr.proposed.batch import build_context_batch
from rcr.proposed.losses import _context_scores, pairwise_context_loss
from rcr.proposed.nn.encoders import QueryTextCache
from rcr.proposed.ranking import rerank_topm
from rcr.proposed.sampling import sample_context_candidates, training_batches
from rcr.proposed.scores import bounded_context

from cohorts import annotations, load_cohort, load_pairs
from inputs import Paths, load, read
from models import ContextOnly, Evidence

HERE = Path(__file__).resolve().parent
PROTOCOL = read(HERE / "protocol.json")
DEVICE = torch.device("cuda")
CONFIG = PROTOCOL["optimizer"]


class Cohort:
    def __init__(self, paths, cache, name, seed, family="D"):
        self.name = name
        self.data, self.rows, self.split = load_cohort(paths.pilot, paths.extra / "final", name)
        self.public = inference_samples(self.rows)
        self.fixed_path = paths.output / f"{family}-{seed}-{name}" / "frozen_candidates.pt"
        self.fixed = load(self.fixed_path)
        frozen_meta = read(self.fixed_path.with_name("base.json"))
        if self.fixed["fingerprint"] != split_fingerprint(self.data, self.split):
            raise ValueError("Score lock differs from the cohort")
        if self.fixed["sample_ids"] != [row["sample_id"] for row in self.rows]:
            raise ValueError("Frozen queries differ in ID or order")
        if frozen_meta["frozen_candidates_sha256"] != sha256_file(self.fixed_path):
            raise ValueError("Frozen candidate content changed")
        self.width = self.fixed["coarse_topm"].shape[1]
        self.coverage = torch.stack([row["coverage"][:self.width] for row in self.fixed["rows"].values()])
        self.catalog_path = paths.output / f"catalog-{name}.json"
        self.catalog = load_pairs(self.catalog_path, self.data, self.split)
        self.text_path = paths.output / f"text-{name}"
        self.text = QueryTextCache(self.text_path, pointer_binding=True)
        self.identities, self.excluded, self.pools, self.verified = annotations(
            self.rows, self.fixed, self.data, self.catalog, cache
        )

    def evaluate(self, scores):
        top = self.fixed["coarse_topm"]
        order = self.fixed["coarse_rankings"]
        ranks = rerank_topm(order, top, scores)
        result = evaluate_retrieval_output(
            self.data, self.rows, {**self.fixed, "rankings": ranks}, split=self.split,
        )
        return ranks, result

    def semantic(self, scores, *, require_coverage=True):
        by_query = []
        for sample, values, coverage in zip(self.rows, scores, self.coverage, strict=True):
            qid = sample["sample_id"]
            pool = self.pools[qid]
            positives, negatives = pool["positives"], pool["semantic"]
            if not require_coverage:
                same = set(self.identities[qid])
                positive = set(sample["positive_image_ids"])
                candidates = [self.fixed["gallery_ids"][i] for i in self.fixed["rows"][qid]["local_indices"][:self.width]]
                positives = [i for i, image in enumerate(candidates) if image in same & positive]
                negatives = [i for i, image in enumerate(candidates)
                             if image in same - positive - self.excluded.get(qid, set())]
            if not positives or not negatives:
                by_query.append({})
                continue
            p, n = values[positives], values[negatives]
            margin = p[:, None] - n
            chosen = sorted(positives + negatives)
            truth = torch.tensor([i in positives for i in chosen])
            truth = truth[values[chosen].argsort(descending=True, stable=True)]
            precision = truth.cumsum(0) / torch.arange(1, len(truth) + 1)
            by_query.append({"ap": float(precision[truth].mean()),
                             "accuracy": float((margin > 0).float().mean()),
                             "ties": int((margin == 0).sum()), "pairs": margin.numel()})
        kept = [row for row in by_query if row]
        return {"same_id_ap": fmean([row["ap"] for row in kept]) if kept else None,
                "pairwise_accuracy": fmean([row["accuracy"] for row in kept]) if kept else None,
                "pairs": sum(row["pairs"] for row in kept), "ties": sum(row["ties"] for row in kept),
                "queries": len(kept), "per_query": by_query}


def source_signature(archive):
    repo = HERE.parents[2]
    modules = sorted((repo / "src/rcr").rglob("*.py"))
    scripts = [HERE / key for key in ("train_eval.py", "cohorts.py", "models.py", "protocol.json")]
    return {
        **{str(path.relative_to(repo)): sha256_file(path) for path in modules + scripts},
        **{f"archive/{name}": sha256_file(archive / name) for name in ("composition.py", "reasoning.py")},
    }


def signature(paths, train, arm, seed, archive):
    return {
        "arm": arm, "seed": seed, "protocol": sha256_file(HERE / "protocol.json"),
        "training_cohort": train.fixed["fingerprint"],
        "frozen_candidates": sha256_file(train.fixed_path),
        "catalog": sha256_file(train.catalog_path),
        "text": read(train.text_path.with_name(f"{train.text_path.name}-provenance.json")),
        "visual_cache": read(paths.output / "cache-verification.json"),
        "source": digest_json(source_signature(archive)),
        "runtime": numerical_runtime(DEVICE),
    }


def training_rows(train):
    return [row for row in train.rows if row["sample_id"] in train.verified
            or (train.pools[row["sample_id"]]["positives"] and train.pools[row["sample_id"]]["semantic"])]


def stage_batch(cohort, cache, rows, generator):
    plans = sample_context_candidates(rows, cohort.pools, cohort.fixed, cohort.verified, generator, 0.0)
    return build_context_batch(inference_samples(rows), plans, cohort.fixed, cache, cohort.text), plans


@torch.inference_mode()
def fit_calibration(model, cache, train, seed):
    model.eval()
    generator = derived_generator(seed, "calibration")
    order = torch.randperm(len(train.rows), generator=generator)[:256]
    covered = []
    for indices in order.split(CONFIG["batch_size"]):
        rows = [train.rows[i] for i in indices]
        batch, _ = stage_batch(train, cache, rows, generator)
        if batch is not None:
            values = _context_scores(model, batch, DEVICE, CONFIG["context_batch_size"]).cpu()
            covered.append(values[batch["score_base"][:, 1] > 0])
    values = torch.cat(covered)
    if not len(values) or not torch.isfinite(values).all():
        raise ValueError("TRAIN calibration needs finite covered logits")
    return {"center": float(values.mean()), "scale": float(values.std(unbiased=False).clamp_min(.05)),
            "count": len(values), "query_ids_sha256": digest_json([train.rows[i]["sample_id"] for i in order])}


def train_arm(paths, train, cache, architecture, arm, seed, resume, family):
    archive = HERE.parents[2] / "legacy-cls"
    seed_everything(seed)
    model = ContextOnly(architecture, archive, **PROTOCOL["model"]).to(DEVICE)
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    folder = paths.output / f"{family}-{arm}-{seed}"
    folder.mkdir(exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    binding = signature(paths, train, arm, seed, archive)
    if checkpoint.exists():
        if not resume:
            raise ValueError(f"Pass --resume to continue {checkpoint}")
        state = load(checkpoint)
        if state["signature"] != binding:
            raise ValueError(f"Checkpoint input identity differs for {arm} seed {seed}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        if state["calibration"] is not None:
            return model.eval(), folder, state["calibration"], history, parameters
    else:
        history = []
    for epoch in range(len(history) + 1, CONFIG["epochs"] + 1):
        model.train()
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        seed_everything(derive_seed(seed, "dropout", epoch))
        lr = CONFIG["lr"] * (CONFIG["min_lr_ratio"] +
                              (1 - CONFIG["min_lr_ratio"]) * (1 + math.cos(math.pi * (epoch - 1) / CONFIG["epochs"])) / 2)
        optimizer.param_groups[0]["lr"] = lr
        groups = training_batches(
            training_rows(train), CONFIG["batch_size"],
            derived_generator(seed, "query_batches", epoch),
        )
        losses, draw_keys = [], []
        pair_count = Counter()
        for i, rows in enumerate(groups):
            generator = derived_generator(seed, "candidates", (epoch << 32) | i)
            batch, plans = stage_batch(train, cache, rows, generator)
            if batch is None:
                continue
            draw_keys.append({"ids": [row["sample_id"] for row in rows], "plans": plans})
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                scores = _context_scores(model, batch, DEVICE, CONFIG["context_batch_size"])
                pairs = batch["pairs"].to(DEVICE)
                _, image, binding_loss = pairwise_context_loss(scores, pairs, PROTOCOL["loss"]["temperature"])
                mode = arm if arm in {"L1", "L2", "L3"} else "L3"
                total = (0 if mode == "L2" else image) + (0 if mode == "L1" else PROTOCOL["loss"]["beta"] * binding_loss)
            total.backward()
            finite_grad = torch.stack([parameter.grad.isfinite().all() for parameter in model.parameters()
                                       if parameter.grad is not None]).all()
            if not finite_grad or not total.isfinite():
                raise ValueError(f"Nonfinite BF16 update for {arm}/{seed}/{epoch}/{i}")
            optimizer.step()
            losses.append([float(value.detach()) for value in (total, image, binding_loss)])
            pair_count["image"] += int((pairs[:, 2] == 0).sum())
            pair_count["binding"] += int((pairs[:, 2] == 1).sum())
        torch.cuda.synchronize()
        report = {"epoch": epoch, "updates": len(losses), "lr": lr, "seconds": perf_counter() - started,
                  "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "draws_sha256": digest_json(draw_keys), "pairs": dict(pair_count),
                  "loss": np.asarray(losses).mean(0).tolist()}
        history.append(report)
        save_torch({"signature": signature(paths, train, arm, seed, archive),
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history, "calibration": None}, checkpoint)
        write_json(folder / "history.json", history)
        print(arm, seed, report, flush=True)
    calibration = fit_calibration(model, cache, train, seed)
    save_torch({"signature": signature(paths, train, arm, seed, archive),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "history": history, "calibration": calibration}, checkpoint)
    return model.eval(), folder, calibration, history, parameters


@torch.inference_mode()
def score_rows(model, cache, cohort, *, chunk=64, row_limit=None):
    logits = torch.zeros_like(cohort.coverage)
    active_count = 0
    for i, sample in enumerate(cohort.public[:row_limit]):
        row = cohort.fixed["rows"][sample["sample_id"]]
        active = cohort.coverage[i].nonzero().flatten()
        if not len(active):
            continue
        selected = (row["membership"] > 0).any(0).nonzero().flatten()
        membership = row["membership"][:, selected][None].to(DEVICE)
        ref = cache.load_evidence(torch.tensor([row["query_index"]]), slots=selected[None]).to(DEVICE)
        text = {key: value.to(DEVICE) for key, value in cohort.text.batch([sample], selections=False).items()}
        query = model.prepare_context(text, ref, membership, torch.zeros(1, dtype=torch.long, device=DEVICE))
        for indices in active.split(chunk):
            assignment = row["assignment"][indices][:, selected]
            target = cache.load_evidence(row["targets"][indices], slots=assignment).to(DEVICE)
            values = model.score_aligned_context(
                query, target, torch.zeros(len(indices), dtype=torch.long, device=DEVICE),
                torch.arange(len(indices), device=DEVICE), assignment.to(DEVICE),
            )
            logits[i, indices] = values.cpu()
        active_count += len(active)
    return logits, active_count


def logit_batch(model, cache, cohort, rows, plans):
    batch = build_context_batch(rows, plans, cohort.fixed, cache, cohort.text)
    if batch is None:
        return []
    with torch.inference_mode():
        h = _context_scores(model, batch, DEVICE, CONFIG["context_batch_size"]).cpu()
    return (h[batch["pairs"][:, 0]] - h[batch["pairs"][:, 1]]).tolist()


def binding_report(model, cache, cohort):
    observed = []
    for qid, (index, negative) in cohort.verified.items():
        sample = next(row for row in cohort.public if row["sample_id"] == qid)
        margin, = logit_batch(model, cache, cohort, [sample], [{"image": [], "text": (index, negative)}])
        observed.append({"sample_id": qid, "kind": cohort.catalog[qid]["kind"], "margin": margin})
    result = {}
    for kind in ("all", "pure", "rewrite"):
        rows = [row for row in observed if kind == "all" or row["kind"] == kind]
        margins = [row["margin"] for row in rows]
        result[kind] = {"count": len(rows), "correct": sum(x > 0 for x in margins),
                        "ties": sum(x == 0 for x in margins),
                        "accuracy": fmean([x > 0 for x in margins]) if rows else None}
    return {**result, "per_pair": observed,
            "catalog_total": len(cohort.catalog), "complete_2x2": len(read(cohort.catalog_path)["groups"])}


def final_scores(base, coverage, h, calibration, weight):
    if weight == 0:
        return base
    residual = bounded_context(h, coverage, 1., calibration["center"], calibration["scale"])
    return base + weight * coverage * residual


def evaluate_arm(model, folder, calibration, parameters, cache, cohort, *, deployment_weight=None):
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    logits, candidates = score_rows(model, cache, cohort)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite candidate scores")
    base = cohort.fixed["base"]
    shared = PROTOCOL["calibration"]["factorial_shared_lambda"]
    weight = shared if deployment_weight is None else deployment_weight
    scores = final_scores(base, cohort.coverage, logits, calibration, weight)
    ranks, report = cohort.evaluate(scores)
    original, baseline_report = cohort.evaluate(base)
    if not torch.equal(original, cohort.fixed["context_off_rankings"]):
        raise ValueError("Context-off violated the frozen ranking")
    evaluator = TopMSelectionEvaluator(cohort.rows, cohort.fixed)
    grid = {
        str(lam): selection_metrics(evaluator.evaluate(
            final_scores(base, cohort.coverage, logits, calibration, lam).argsort(dim=1, descending=True, stable=True)
        ))
        for lam in (PROTOCOL["calibration"]["deployment_lambda_grid"] if cohort.name == "dev" else [weight])
    }
    torch.cuda.synchronize()
    inference_time = perf_counter() - started
    pairs = binding_report(model, cache, cohort)
    context_report = {label: cohort.semantic(value, require_coverage=True)
                      for label, value in (("H", logits), ("base", base), ("final", scores),
                                           ("native_cosine", cohort.fixed.get("native_cosine", base)))}
    changes = Counter()
    for before, after in zip(baseline_report["per_query"], report["per_query"], strict=True):
        changes["top1_fixed"] += int(not before["full_r1"] and after["full_r1"])
        changes["top1_harmed"] += int(before["full_r1"] and not after["full_r1"])
        for label, row in (("base", before), ("final", after)):
            changes[f"{label}_wrong_id"] += int(not row["id_r1"])
            changes[f"{label}_wrong_condition"] += int(row["id_r1"] and not row["full_r1"])
    results = {"checkpoint_sha256": sha256_file(folder / "checkpoint.pt"),
               "fixed_sha256": sha256_file(cohort.fixed_path), "calibration": calibration,
               "weight": weight, "parameters": parameters, "inference_seconds_including_evaluator": inference_time,
               "candidates_scored": candidates, "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
               "grid": grid, "metrics": report, "context_off": baseline_report,
               "semantic": context_report, "binding": pairs, "changes": dict(changes)}
    save_torch({"sample_ids": cohort.fixed["sample_ids"], "gallery_ids": cohort.fixed["gallery_ids"],
                "rankings": ranks.to(torch.int16), "base": base, "H": logits, "final": scores,
                "coarse_topm": cohort.fixed["coarse_topm"].to(torch.int16), "coverage": cohort.coverage,
                "checkpoint_sha256": results["checkpoint_sha256"], "frozen_sha256": results["fixed_sha256"]},
               folder / f"{cohort.name}-rankings.pt")
    write_json(folder / f"{cohort.name}-metrics.json", results)
    print(folder.name, cohort.name, selection_metrics(report),
          {key: value["accuracy"] for key, value in pairs.items() if key in {"pure", "rewrite"}},
          flush=True)


def smoke(paths, cache, cohorts):
    train, dev = cohorts
    archive = HERE.parents[2] / "legacy-cls"
    for arm in ("E1", "E2", "E3", "E4"):
        cache.mode, architecture = PROTOCOL["arms"][arm]
        model = ContextOnly(architecture, archive, **PROTOCOL["model"]).to(DEVICE)
        rows = training_rows(train)[:8]
        batch, _ = stage_batch(train, cache, rows, derived_generator(0, "smoke"))
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            h = _context_scores(model, batch, DEVICE, CONFIG["context_batch_size"])
            total, image, text = pairwise_context_loss(h, batch["pairs"].to(DEVICE), .12)
        total.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        assert h.isfinite().all()
        model.eval()
        first, _ = score_rows(model, cache, dev, chunk=64, row_limit=3)
        second, _ = score_rows(model, cache, dev, chunk=19, row_limit=3)
        torch.testing.assert_close(first, second, atol=2e-6, rtol=1e-5)
        calibration = {"center": 0., "scale": 1.}
        scores = [final_scores(dev.fixed["base"], dev.coverage, h, calibration, .12) for h in (first, second)]
        ranks = [rerank_topm(dev.fixed["coarse_rankings"], dev.fixed["coarse_topm"], s) for s in scores]
        assert torch.equal(ranks[0], ranks[1]), arm
        assert final_scores(dev.fixed["base"], dev.coverage, first, calibration, 0.) is dev.fixed["base"]
        print("Passed BF16 gradients, context-off and multi-chunk ranking", arm, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["smoke", "train", "held"])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--family", default="D")
    ap.add_argument("--arms", nargs="+", default=["E1", "E2", "E3", "E4", "history-roi2x3"])
    ap.add_argument("--architecture-arm", default="E4")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 21])
    ap.add_argument("--cohorts", nargs="+", default=["confirm", "extra"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(3)
    seed_everything(0)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("This preregistered pilot requires BF16")
    paths = Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve())
    arch_for = {arm: PROTOCOL["arms"][args.architecture_arm if arm in {"L1", "L2", "L3"} else arm] for arm in args.arms}
    modes = {pair[0] for pair in arch_for.values()}
    cache = Evidence(paths, modes)
    if args.stage == "smoke":
        smoke(paths, cache, [Cohort(paths, cache, part, 0, args.family) for part in ("train", "dev")])
        return
    if args.stage == "held":
        locked = read(paths.output / "selection-lock.json")
    for seed in args.seeds:
        train = Cohort(paths, cache, "train", seed, args.family) if args.stage == "train" else None
        cohort_names = ["dev"] if args.stage == "train" else args.cohorts
        for cohort_name in cohort_names:
            cohort = Cohort(paths, cache, cohort_name, seed, args.family)
            for arm in args.arms:
                cache.mode, architecture = arch_for[arm]
                folder = paths.output / f"{args.family}-{arm}-{seed}"
                if (folder / f"{cohort.name}-metrics.json").is_file() and args.resume:
                    continue
                if args.stage == "train":
                    model, folder, calibration, _, parameters = train_arm(
                        paths, train, cache, architecture, arm, seed, args.resume, args.family
                    )
                else:
                    locked_arm = locked["checkpoints"][f"{args.family}-{arm}-{seed}"]
                    checkpoint = folder / "checkpoint.pt"
                    if locked_arm["sha256"] != sha256_file(checkpoint):
                        raise ValueError("Checkpoint changed after the DEV lock")
                    state = load(checkpoint)
                    calibration = state["calibration"]
                    model = ContextOnly(architecture, HERE.parents[2] / "legacy-cls", **PROTOCOL["model"]).to(DEVICE).eval()
                    model.load_state_dict(state["model"])
                    parameters = sum(p.numel() for p in model.parameters())
                evaluate_arm(model, folder, calibration, parameters, cache, cohort)


if __name__ == "__main__":
    main()
