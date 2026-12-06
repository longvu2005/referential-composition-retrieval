"""Measure identity, verified binding interventions and frozen cosine controls."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.data import inference_sample, required_identity_ids
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import configure_determinism, derived_generator
from rcr.common.torch_io import save_torch
from rcr.evaluation.evaluate import evaluate_retrieval_output
from rcr.proposed.nn.encoders import SIGLIP_MODEL, SIGLIP_REVISION
from rcr.proposed.nn.pointers import canonical_subject_ids, condition_pointers
from rcr.proposed.sampling import sample_context_candidates
from rcr.proposed.supervision import align_identities

from inputs import Paths, load, read
from models import ContextOnly, Evidence
from report import AlbumBootstrap
from train_eval import Cohort, DEVICE, PROTOCOL, final_scores


def identity_labels(detections, data):
    return {
        key: align_identities(detections.load_geometry(i), data.gt_head_boxes_by_image.get(key, []))
        for i, key in enumerate(detections.image_ids) if key in data.gt_head_boxes_by_image
    }


def assignment_audit(cohort, evidence, labels):
    stats, sizes = [], []
    gallery = list(evidence.by_id)
    for sample, row in zip(cohort.rows, cohort.fixed["rows"].values(), strict=True):
        ref = labels.get(sample["query_image_id"], ())
        owner = row["membership"].argmax(0)
        used = (row["membership"] > 0).any(0)
        truth = [
            (str(identity) if identity is not None and used[i] and str(identity) in {
                str(key) for key in sample["subjects"][int(owner[i])]["identity_ids"]
            } else None)
            for i, identity in enumerate(ref)
        ]
        if len(truth) < len(used):
            truth.extend([None] * (len(used) - len(truth)))
        selected_slots = int(used.sum())
        totals = Counter()
        for target, assigned in zip(row["targets"][:cohort.width].tolist(),
                                    row["assignment"][:cohort.width].tolist(), strict=True):
            observed = labels.get(gallery[target], ())
            possible = [key is not None and key in observed for key in truth]
            correct = [slot >= 0 and slot < len(observed) and key is not None and key == observed[slot]
                       for slot, key in zip(assigned, truth, strict=True)]
            linked = sum(slot >= 0 for slot in assigned)
            exact = (correct == possible and linked == sum(possible))
            totals.update({"correct": sum(correct), "possible": sum(possible), "predicted": linked,
                           "nonempty_possible": int(any(possible)), "exact_nonempty": int(exact and any(possible)),
                           "exact_all": int(exact), "pairs": 1, "null_selected": selected_slots - linked,
                           "selected_slots": selected_slots, "null_images": int(linked == 0)})
        stats.append(totals)
        sizes.extend(row["coverage"][:cohort.width].tolist())
    totals = sum(stats, Counter())
    return {
        "precision": totals["correct"] / max(1, totals["predicted"]),
        "recall": totals["correct"] / max(1, totals["possible"]),
        "full_assignment_accuracy": totals["exact_nonempty"] / max(1, totals["nonempty_possible"]),
        "full_assignment_all_pairs": totals["exact_all"] / totals["pairs"],
        "coverage_quantiles": np.quantile(sizes, [0, .25, .5, .75, .95, 1]).tolist(),
        "coverage_zero": sum(x == 0 for x in sizes), "coverage_one": sum(x >= 1 - 1e-6 for x in sizes),
        "counts": dict(totals), "per_query": stats,
    }


def score_inputs(model, text_cache, sample, reference, evidence, membership, assignment):
    text = {key: value.to(DEVICE) for key, value in text_cache.batch([sample], selections=False).items()}
    with torch.inference_mode():
        ref = reference.to(DEVICE)
        model_query = model.prepare_context(text, ref, membership[None].to(DEVICE),
                                            torch.zeros(1, dtype=torch.long, device=DEVICE))
        width = len(assignment)
        return model.score_aligned_context(
            model_query, evidence.to(DEVICE),
            torch.zeros(width, dtype=torch.long, device=DEVICE),
            torch.arange(width, device=DEVICE), assignment.to(DEVICE),
        ).cpu()


def swap_visual(target, permutation, geometry):
    kwargs = {"roi": target.roi[:, permutation], "roi_mask": target.roi_mask[:, permutation]}
    if geometry:
        for name in ("boxes", "heads", "head_valid", "original_boxes"):
            kwargs[name] = getattr(target, name)[:, permutation]
    return replace(target, **kwargs)


def masked_view(target, *, person=True, scene=True, geometry=True):
    return replace(
        target, roi=target.roi if person else torch.zeros_like(target.roi),
        scene_mask=target.scene_mask if scene else torch.zeros_like(target.scene_mask),
        boxes=target.boxes if geometry else torch.zeros_like(target.boxes),
        heads=target.heads if geometry else torch.zeros_like(target.heads),
        head_valid=target.head_valid if geometry else torch.zeros_like(target.head_valid),
        original_boxes=target.original_boxes if geometry else torch.zeros_like(target.original_boxes),
    )


def groups_from_truth(sample, reference_slots, target_slots):
    """Form an oracle only if every required annotated ID maps uniquely to slots."""
    ids = [list(map(str, subject["identity_ids"])) for subject in sample["subjects"]]
    need = set(map(str, required_identity_ids(sample)))
    if len(need) != sum(map(len, ids)):
        return None
    if any(reference_slots.count(key) != 1 or target_slots.count(key) != 1 for key in need):
        return None
    assignment = torch.full((1, len(reference_slots)), -1, dtype=torch.long)
    owner = torch.zeros(len(ids), len(reference_slots))
    for i, group in enumerate(ids):
        for key in group:
            ref = reference_slots.index(key)
            assignment[0, ref] = target_slots.index(key)
            owner[i, ref] = 1
    return owner, assignment


def rename(sample):
    canonical = canonical_subject_ids(sample)
    # Change labels with discontinuous values to exercise the pointer, not the
    # order of the declared Subject slots or archived native cosine semantics.
    import re
    ids = {s["subject_id"]: 99 - 13 * s["subject_id"] for s in canonical["subjects"]}
    pattern = re.compile(r"(\bsubject\s+)(\d+)\b", re.I)
    return {
        **canonical,
        **{key: pattern.sub(lambda m: m[1] + str(ids[int(m[2])]), canonical[key])
           for key in ("final_desc", "final_change", "final_instruction") if key in canonical},
        "subjects": [{"subject_id": label} for label in ids.values()],
    }


def margins(model, cohort, evidence, labels):
    aligned = []
    for i, sample in enumerate(cohort.rows):
        qid = sample["sample_id"]
        if qid not in cohort.catalog:
            continue
        pair = cohort.catalog[qid]
        target_id = pair["target"]
        row = cohort.fixed["rows"][qid]
        target_index = evidence.by_id[target_id]
        slot, = (row["targets"] == target_index).nonzero().flatten().tolist()
        target_image = torch.tensor([target_index])
        assignment = row["assignment"][slot:slot + 1]
        matching = row["membership"]
        reference = evidence.load_evidence(torch.tensor([row["query_index"]]))
        target = evidence.load_evidence(target_image, slots=assignment)
        public, wrong = cohort.public[i], pair["negative"]
        entry = {"sample_id": qid, "pair_id": pair["pair_id"], "kind": pair["kind"],
                 "case": sample["case_type"], "coverage": float(row["coverage"][slot])}

        def score(query, visual=target, members=matching, assignments=assignment, ref=reference):
            return float(score_inputs(model, cohort.text, query, ref, visual, members, assignments)[0])

        if entry["coverage"] > 0:
            correct, incorrect = score(public), score(wrong)
            entry.update(H_correct=correct, H_wrong=incorrect,
                         predicted=correct - incorrect, renaming_absolute_delta=abs(correct - score(rename(public))))
            assert canonical_subject_ids(rename(public)) == canonical_subject_ids(public)
            visible = assignment[0] >= 0
            first = ((matching[0] > 0) & visible).nonzero().flatten()
            second = ((matching[1] > 0) & visible).nonzero().flatten()
            if len(first) and len(first) == len(second):
                perm = torch.arange(len(visible))
                perm[first], perm[second] = second, first
                entry["appearance_swap_delta"] = correct - score(public, swap_visual(target, perm, False))
                entry["full_binding_swap_delta"] = correct - score(public, swap_visual(target, perm, True))
                if entry["kind"] == "pure" and len(first) == len(second) == 1:
                    entry["pointer_binding_equivalence_abs"] = abs(correct - entry["full_binding_swap_delta"] - incorrect)
            for name, config in (
                ("mask_person", {"person": False}),
                ("mask_scene", {"scene": False}),
                ("geometry_only", {"person": False, "scene": False}),
                ("text_only_visual_zero", {"person": False, "scene": False, "geometry": False}),
            ):
                visual = masked_view(target, **config)
                entry[name] = score(public, visual) - score(wrong, visual)
        ref_labels = list(labels.get(sample["query_image_id"], ()))
        target_labels = list(labels.get(target_id, ()))
        oracle = groups_from_truth(sample, ref_labels, target_labels)
        if oracle:
            owner, known = oracle
            evidence_oracle = evidence.load_evidence(target_image, slots=known)
            entry["oracle"] = (score(public, evidence_oracle, owner, known)
                               - score(wrong, evidence_oracle, owner, known))
            known_ref = (known >= 0).squeeze(0)
            verified_prediction = torch.equal(matching > 0, owner > 0) and torch.equal(
                assignment.long(), known
            )
            entry["verified_predicted_assignment"] = bool(verified_prediction and known_ref.any())
        aligned.append(entry)
    return aligned


@torch.inference_mode()
def native_text(texts):
    """Pool the pinned native text tower in the same 63-token blocks as the archive."""
    from transformers import AutoTokenizer, SiglipTextModel

    tokenizer = AutoTokenizer.from_pretrained(SIGLIP_MODEL, revision=SIGLIP_REVISION, use_fast=True)
    model = SiglipTextModel.from_pretrained(SIGLIP_MODEL, revision=SIGLIP_REVISION).eval().to(DEVICE)
    model.requires_grad_(False)
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    ids, weights, owners = [], [], []
    for i, line in enumerate(encoded):
        for start in range(0, max(1, len(line)), 63):
            content = line[start:start + 63]
            ids.append(content + [1] + [0] * (63 - len(content)))
            weights.append(len(content) + 1)
            owners.append(i)
    pooled = torch.cat([model(input_ids=batch.to(DEVICE)).pooler_output.float().cpu()
                        for batch in torch.tensor(ids).split(48)])
    out = torch.zeros(len(texts), pooled.shape[-1])
    out.index_add_(0, torch.tensor(owners), pooled * torch.tensor(weights)[:, None])
    return F.normalize(out), sum(p.numel() for p in model.parameters())


def native_bank(paths, evidence, seed, names, family, *, raw_only=False):
    public = {}
    cached = {}
    for name in names:
        cohort = Cohort(paths, evidence, name, seed, family)
        root = paths.old_scratch / "expanded" if name != "confirm" else paths.old_scratch
        prompt_root = root / "prompts" if name == "extra" else paths.siglip
        prompt_path = prompt_root / f"prompts-{name}.pt"
        shared = load(root / f"base-{name}-{seed}.pt")
        if shared["prompt_sha256"] != sha256_file(prompt_path):
            raise ValueError("Archived prompt vectors differ from the frozen D export")
        archived = load(prompt_path)
        prompt_index = {qid: i for i, qid in enumerate(archived["sample_ids"])}
        for row in cohort.public:
            qid = row["sample_id"]
            if raw_only and qid not in cohort.catalog:
                continue
            original = canonical_subject_ids(row)["final_change"].casefold()
            public[(name, qid, "positive-raw")] = original
            if original == row["final_change"].lower():
                cached[original] = archived["vectors"][prompt_index[qid], 0].float()
            if not raw_only:
                public[(name, qid, "positive-anonymous")] = condition_pointers(row)[0]
            if qid in cohort.catalog:
                wrong = cohort.catalog[qid]["negative"]
                public[(name, qid, "wrong-raw")] = canonical_subject_ids(wrong)["final_change"].casefold()
                if not raw_only:
                    public[(name, qid, "wrong-anonymous")] = condition_pointers(wrong)[0]
    missing = dict.fromkeys(text for text in public.values() if text not in cached)
    text_index = {text: i for i, text in enumerate(missing)}
    matrix, text_params = native_text(list(text_index))
    cached.update({text: matrix[i] for text, i in text_index.items()})
    out = {key: cached[text] for key, text in public.items()}
    print("Native cosine prompts", len(text_index), "new,", len(cached) - len(text_index),
          "reused from the verified archive", flush=True)
    return out, text_params


def local_cosine(cohort, evidence, native):
    # An INDIVIDUAL condition describes one verified Subject and needs no
    # inferred action clause or additional label. Score the predicted crop only.
    rows, scores = [], torch.zeros_like(cohort.coverage)
    body = F.normalize(evidence.crop_index["body"].float(), dim=-1)
    for i, sample in enumerate(cohort.rows):
        if sample["case_type"] != "INDIVIDUAL" or len(required_identity_ids(sample)) != 1:
            continue
        key = sample["sample_id"]
        row = cohort.fixed["rows"][key]
        assignment = row["assignment"][:cohort.width]
        # Keep missing selected crops in the denominator.
        count = int((row["membership"] > 0).any(0).sum())
        if count:
            global_slots = (evidence.offsets[row["targets"][:cohort.width].long(), None]
                            + assignment.long().clamp_min(0)).clamp_max(len(body) - 1)
            cosine = body[global_slots] @ native[cohort.name, key, "positive-anonymous"]
            scores[i] = cosine.masked_fill(assignment < 0, 0).sum(1) / count
        rows.append(i)
    return rows, scores


def local_calibration(train, values, use, seed):
    selected = set(use)
    generator = derived_generator(seed, "calibration")
    order = torch.randperm(len(train.rows), generator=generator)[:256]
    observed = []
    for indices in order.split(PROTOCOL["optimizer"]["batch_size"]):
        plan = sample_context_candidates(
            [train.rows[i] for i in indices], train.pools, train.fixed, train.verified, generator, 0.
        )
        for i, row in zip(indices.tolist(), plan, strict=True):
            if i in selected:
                used = sorted({candidate for pair in row["image"] for candidate in pair})
                observed.extend(values[i, used].tolist())
    if not observed:
        raise ValueError("Local cosine needs covered TRAIN singleton examples")
    observed = torch.tensor(observed)
    return {"center": float(observed.mean()), "scale": float(observed.std(unbiased=False).clamp_min(.05)),
            "count": len(observed)}


def compare_local(cohort, selected, values, calibration, context, context_cal, context_weight, local_weight):
    selected = torch.tensor(selected)
    base = cohort.fixed["base"]
    targets = [cohort.rows[i] for i in selected]
    rankings = {}
    metrics = {}
    for name, score in (
        ("S1", base),
        ("S2", final_scores(base, cohort.coverage, values, calibration, local_weight)),
        ("S3", final_scores(base, cohort.coverage, context, context_cal, context_weight)),
    ):
        ranking, _ = cohort.evaluate(score)
        subset = {**cohort.fixed, "sample_ids": [s["sample_id"] for s in targets],
                  "coarse_rankings": cohort.fixed["coarse_rankings"][selected],
                  "coarse_topm": cohort.fixed["coarse_topm"][selected],
                  "rankings": ranking[selected]}
        summary = evaluate_retrieval_output(cohort.data, targets, subset, split=cohort.split)
        semantic = cohort.semantic(score)["per_query"]
        summary["same_id_per_query"] = [semantic[i] for i in selected]
        metrics[name] = summary
        rankings[name] = ranking[selected].to(torch.int16)
    s1, s2, s3 = (metrics[name]["per_query"] for name in ("S1", "S2", "S3"))
    corrected = {}
    for label, rows in (("S2", s2), ("S3", s3)):
        corrected[label] = {
            "fixed_from_full_cosine": sum(not a["full_r1"] and b["full_r1"] for a, b in zip(s1, rows)),
            "harmed_from_full_cosine": sum(a["full_r1"] and not b["full_r1"] for a, b in zip(s1, rows)),
        }
    corrected["S3"]["fixed_when_both_cosine_methods_wrong"] = sum(
        not a["full_r1"] and not b["full_r1"] and c["full_r1"] for a, b, c in zip(s1, s2, s3)
    )
    for l, r in (("S2", "S1"), ("S3", "S1"), ("S3", "S2")):
        delta = [a["full_ap"] - b["full_ap"] for a, b in zip(metrics[l]["per_query"], metrics[r]["per_query"])]
        corrected[f"{l}-{r}"] = AlbumBootstrap(targets).estimate(delta)
    return {"queries": len(targets), "local_lambda": local_weight, "context_lambda": context_weight,
            "metrics": metrics, "paired": corrected}, rankings


def margin_stats(rows):
    fields = ("predicted", "oracle", "appearance_swap_delta", "full_binding_swap_delta",
              "mask_person", "mask_scene", "geometry_only", "text_only_visual_zero",
              "native_global", "anonymous_global")
    groups = {"all": rows, "pure": [row for row in rows if row["kind"] == "pure"],
              "rewrite": [row for row in rows if row["kind"] == "rewrite"],
              "directed": [row for row in rows if row["kind"] == "pure" and row["case"] == "RELATIONAL"],
              "verified_predicted_assignment": [row for row in rows if row.get("verified_predicted_assignment")],
              "oracle_paired": [row for row in rows if "oracle" in row and "predicted" in row]}
    results = {}
    for key, group in groups.items():
        results[key] = {}
        for field in fields:
            if field.endswith("swap_delta") and key not in ("pure", "directed"):
                continue
            margins = [row[field] for row in group if field in row]
            results[key][field] = {"n": len(margins), "correct": sum(x > 1e-7 for x in margins),
                                   "ties": sum(abs(x) <= 1e-7 for x in margins),
                                   "mean_margin": fmean(margins) if margins else None}
    results["renaming_max_absolute_delta"] = max(
        (row["renaming_absolute_delta"] for row in rows if "renaming_absolute_delta" in row), default=0.
    )
    results["exact_one_per_subject_binding_equivalence_max_absolute_delta"] = max(
        (row["pointer_binding_equivalence_abs"] for row in rows if "pointer_binding_equivalence_abs" in row), default=0.
    )
    pure = [row for row in groups["pure"] if "predicted" in row]
    results["native_role_error_accounting"] = {
        "n": len(pure),
        "corrected_native_wrong": sum(row["native_global"] < -1e-7 and row["predicted"] > 1e-7 for row in pure),
        "resolved_native_ties": sum(abs(row["native_global"]) <= 1e-7 and row["predicted"] > 1e-7 for row in pure),
        "native_correct_made_wrong": sum(row["native_global"] > 1e-7 and row["predicted"] < -1e-7 for row in pure),
    }
    return results


def two_by_two(model, cohort, evidence):
    groups = read(cohort.catalog_path)["groups"]
    results = []
    public = {row["sample_id"]: row for row in cohort.public}
    for q1, q2 in groups:
        texts, by_image = [public[q1], public[q2]], []
        for qid in (q1, q2):
            row = cohort.fixed["rows"][qid]
            target = evidence.by_id[cohort.catalog[qid]["target"]]
            slot, = (row["targets"] == target).nonzero().flatten().tolist()
            assignment = row["assignment"][slot:slot + 1]
            reference = evidence.load_evidence(torch.tensor([row["query_index"]]))
            target = evidence.load_evidence(torch.tensor([target]), slots=assignment)
            by_image.append([float(score_inputs(model, cohort.text, text, reference, target, row["membership"], assignment)[0])
                             for text in texts])
        (aa, ba), (ab, bb) = by_image
        image = aa > ab and bb > ba
        text = aa > ba and bb > ab
        results.append({"query_ids": [q1, q2], "H": [aa, ab, ba, bb], "image": image, "text": text,
                        "group": image and text})
    return {"groups": len(groups), **{metric: fmean(row[metric] for row in results) if results else None
                                     for metric in ("image", "text", "group")}, "details": results}


def run(paths, names, family, arm):
    mode, architecture = PROTOCOL["arms"][arm]
    cache = Evidence(paths, {mode})
    cache.mode = mode
    detections = DetectionCache(paths.detections)
    scene = load(paths.scene / "index.pt")
    globals_ = F.normalize(scene["global_features"].float(), dim=-1)
    lock = read(paths.output / "selection-lock.json")
    context_weight = PROTOCOL["calibration"]["factorial_shared_lambda"]
    if lock["selection"]["arm"] == arm and lock["selection"]["lambda"] > 0:
        context_weight = lock["selection"]["lambda"]
    native, text_params = native_bank(paths, cache, 0, names, family)
    for seed in PROTOCOL["seeds"]:
        folder = paths.output / f"{family}-{arm}-{seed}"
        state_path = folder / "checkpoint.pt"
        if lock["checkpoints"][folder.name]["sha256"] != sha256_file(state_path):
            raise ValueError("Diagnostic checkpoint differs from locked DEV selection")
        state = load(state_path)
        model = ContextOnly(architecture, Path(__file__).resolve().parents[3] / "legacy-cls",
                            **PROTOCOL["model"]).eval().to(DEVICE)
        model.load_state_dict(state["model"])
        if family == "D":
            train = Cohort(paths, cache, "train", seed, family)
            selected, scores = local_cosine(train, cache, native)
            train_calibration = local_calibration(train, scores, selected, seed)
            local_weight = PROTOCOL["calibration"]["factorial_shared_lambda"]
        for name in names:
            if name == "train":
                continue
            cohort = Cohort(paths, cache, name, seed, family)
            labels = identity_labels(detections, cohort.data)
            match = assignment_audit(cohort, cache, labels)
            observed = margins(model, cohort, cache, labels)
            for row in observed:
                qid = row["sample_id"]
                target = globals_[cache.by_id[cohort.catalog[qid]["target"]]]
                for kind, field in (("raw", "native_global"), ("anonymous", "anonymous_global")):
                    row[field] = float(target @ (native[name, qid, f"positive-{kind}"] - native[name, qid, f"wrong-{kind}"]))
            output = {"matching": match, "binding": margin_stats(observed),
                      "compositional_2x2": two_by_two(model, cohort, cache),
                      "catalog_sha256": sha256_file(cohort.catalog_path), "per_pair": observed,
                      "text_backbone_parameters": text_params}
            if family == "D":
                local_rows, local = local_cosine(cohort, cache, native)
                h = load(folder / f"{name}-rankings.pt")["H"]
                local_result, rankings = compare_local(
                    cohort, local_rows, local, train_calibration, h, state["calibration"],
                    context_weight, local_weight,
                )
                output["local_cosine"] = {**local_result, "calibration": train_calibration}
                save_torch({"rankings": rankings, "local_cosine": local,
                            "sample_ids": [cohort.fixed["sample_ids"][i] for i in local_rows],
                            "gallery_ids": cohort.fixed["gallery_ids"]}, folder / f"{name}-local.pt")
            write_json(folder / f"{name}-diagnostics.json", output)
            print(family, arm, seed, name, "binding", output["binding"]["pure"]["predicted"],
                  "2x2", output["compositional_2x2"]["groups"],
                  "matching", match["precision"], match["recall"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--family", default="D")
    cli.add_argument("--arm", default="E4")
    cli.add_argument("--cohorts", nargs="+", default=["train", "dev", "confirm", "extra"])
    args = cli.parse_args()
    configure_determinism()
    torch.set_num_threads(3)
    run(Paths(Path("/workspace/runs"), Path("/dev/shm"), args.output.resolve()),
        args.cohorts, args.family, args.arm)


if __name__ == "__main__":
    main()
