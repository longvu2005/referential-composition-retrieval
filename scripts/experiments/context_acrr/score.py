"""Read frozen shortlist assignments without changing identity or coarse order."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from rcr.common.io import sha256_file, write_json
from rcr.common.torch_io import save_torch
from rcr.proposed.scores import normalize_fusion_rows
from scripts.experiments.context_acrr.banks import (
    Evidence,
    assignment_mask,
    slot_tensor,
)
from scripts.experiments.context_acrr.model import ACRR, assignment_readings
from scripts.experiments.context_acrr.text_cache import rename_two


def load_model(path, device, bank):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    meta = checkpoint["metadata"]
    if meta["visual_cache_id"] != bank.visual_id:
        raise ValueError("reader was trained on a different visual cache")
    model = ACRR(**meta["model"]).to(device)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), meta


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def candidate_batches(counts):
    """Pad only within similar detection counts, including crowded images."""
    order = counts.argsort(stable=True)
    ranges = torch.bucketize(counts[order], counts.new_tensor([4, 8, 16, 32, 64, 128]))
    for group, limit in enumerate((250, 250, 250, 192, 64, 16, 4)):
        yield from (
            batch for batch in order[ranges == group].split(limit) if len(batch)
        )


def native_shortlist(bank, output, text_ids, images):
    normalized = F.normalize(bank.scene[images.to(bank.device)].float())
    native = (bank.native[text_ids.to(bank.device)] @ normalized.T).cpu()
    eligible = torch.ones_like(native, dtype=torch.bool)
    eligible.scatter_(1, output["query_image_indices"].long()[:, None], False)
    top = output["coarse_topm"].long()
    return native.gather(1, top), normalize_fusion_rows(native, eligible).gather(1, top)


@torch.inference_mode()
def score_shortlist(bank, model, output, rows):
    """Project one sentence per query and batch candidates by detection count."""
    by_qid = {r["qid"]: r for r in rows}
    images = torch.tensor([bank.gallery[im] for im in output["gallery_ids"]])
    if not bool(bank.available[images].all()):
        raise ValueError("shortlist gallery differs from ACRR visual coverage")
    top = output["coarse_topm"].long()
    result = torch.zeros((*top.shape, 7))
    synchronize(bank.device)
    if bank.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(bank.device)
    start = perf_counter()
    text_ids = torch.tensor(
        [bank.texts[by_qid[qid]["text"]] for qid in output["sample_ids"]]
    )
    result[..., 0], result[..., 6] = native_shortlist(bank, output, text_ids, images)
    (
        assigned_candidates,
        partial_candidates,
        selection_alternatives,
        role_alternatives,
    ) = 0, 0, 0, 0
    for i, qid in enumerate(output["sample_ids"]):
        row = by_qid[qid]
        owner = output["membership"][i, : len(row["subject_ids"])].gt(0)
        if owner.sum(0).gt(1).any():
            raise ValueError(f"frozen assignment overlaps multiple Subjects for {qid}")
        arities = owner.sum(-1, dtype=torch.long)
        assigned = output["matched_indices"][i]
        ids = torch.tensor(row["subject_ids"])[None]
        text = text_ids[i : i + 1]
        dtype = torch.bfloat16
        enabled = bank.device.type == "cuda"
        with torch.autocast(bank.device.type, dtype=dtype, enabled=enabled):
            encoded = model.encode_text(
                *bank.text(text, ids), arities[None].gt(0).to(bank.device)
            )
        global_images = images[top[i]]
        counts = bank.counts[global_images]
        num_expected = int(arities.sum())
        max_arity = max(int(arities.max()), 1)
        for batch in candidate_batches(counts):
            person, scene, coordinates, valid = bank.world(global_images[batch])
            slots = [assigned[batch][:, member] for member in owner]
            indices = torch.full(
                (len(batch), len(slots), max_arity), -1, dtype=torch.int16
            )
            for subject, values in enumerate(slots):
                indices[:, subject, : values.shape[-1]] = values
            allocation = assignment_mask(indices, valid)
            expected = arities[None].expand(len(batch), -1).to(bank.device)
            with torch.autocast(bank.device.type, dtype=dtype, enabled=enabled):
                q = tuple(
                    x.expand(len(batch), *x.shape[1:]) if x is not None else None
                    for x in encoded
                )
                unary, pair = model.kernels(q, person, scene, coordinates)
                bound = assignment_readings(unary, pair, allocation, expected, valid)
            result[i, batch, 1:6] = torch.stack(
                (*bound, bound.selection, bound.role), -1
            ).cpu()
            per_role = allocation.sum(-1).cpu()
            actual = per_role.sum(-1)
            present = actual.gt(0)
            assigned_candidates += int(present.sum())
            partial_candidates += int((present & actual.lt(num_expected)).sum())
            selection_alternatives += int(
                (present & valid.sum(-1).cpu().gt(actual)).sum()
            )
            role_alternatives += int(per_role.gt(0).sum(-1).gt(1).sum())
    synchronize(bank.device)
    elapsed = perf_counter() - start
    return result, {
        "elapsed_seconds": elapsed,
        "candidates": top.numel(),
        "microseconds_per_candidate": 1e6 * elapsed / top.numel(),
        "non_null_candidates": assigned_candidates,
        "partial_assignment_candidates": partial_candidates,
        "selection_alternatives": selection_alternatives,
        "role_alternatives": role_alternatives,
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(bank.device) / 2**20
            if bank.device.type == "cuda"
            else None
        ),
    }


def target_read(bank, model, row, slots, image, text, *, visual_null=False):
    owners = torch.tensor(row["subject_ids"])[None]
    arities = torch.tensor(row["expected"], device=bank.device)[None]
    t = torch.tensor([bank.texts[text]])
    p, g, pos, valid = bank.world(torch.tensor([bank.gallery[image]]))
    if visual_null:
        p, g, pos = (torch.zeros_like(x) for x in (p, g, pos))
    bound = assignment_mask(slot_tensor([slots])[:, : arities.shape[1]], valid)
    scores = model(*bank.text(t, owners), p, g, pos, bound, arities, valid)
    return scores, float(bank.native_score(g, t))


@torch.inference_mode()
def binding_diagnostics(bank, model, plan, frozen=None):
    events = []
    coverage = defaultdict(int)
    if frozen is not None:
        query_index = {qid: i for i, qid in enumerate(frozen["sample_ids"])}
        gallery_index = {im: i for i, im in enumerate(frozen["gallery_ids"])}
    for row in plan["queries"]:
        review = row["review"]
        if not review:
            continue
        image = row["target"]
        oracle = next(slots for i, _, slots in row["records"] if i == image)
        slots = oracle
        exact = None
        coverage["verified_pairs"] += 1
        coverage["verified_pure_swaps"] += int(review["pure_swap"])
        if frozen is not None:
            qi = query_index.get(row["qid"])
            gi = gallery_index.get(image)
            if qi is None or gi is None:
                continue
            hit = (frozen["coarse_topm"][qi] == gi).nonzero().flatten()
            if not len(hit):
                continue
            coverage["target_in_shortlist"] += 1
            owner = frozen["membership"][qi, : len(oracle)].gt(0)
            matches = frozen["matched_indices"][qi, int(hit[0])]
            slots = [matches[member].tolist() for member in owner]
            exact = [sorted(part) for part in slots] == [
                sorted(part) for part in oracle
            ]
            row = {**row, "expected": list(map(len, slots))}
        if len(slots) != 2 or not all(part and min(part) >= 0 for part in slots):
            continue
        coverage["two_visible_subjects"] += 1
        f, native = target_read(bank, model, row, slots, image, row["text"])
        alt, negative = target_read(
            bank, model, row, slots, image, review["negative_change"]
        )
        record = {
            "sample_id": row["qid"],
            "case": row["case"],
            "component": row["component"],
            "source": review["pair_id"],
            "pure": review["pure_swap"],
            "exact_assignment": exact,
            "native_text_margin": native - negative,
            "residual_text_margin": float(f.residual - alt.residual),
            "bound_text_margin": float(f.bound - alt.bound),
            "unbound_text_margin": float(f.unbound - alt.unbound),
        }
        swapped_name = rename_two(row["text"])
        if swapped_name in bank.texts:
            new_ids = [3 - i for i in row["subject_ids"]]
            renamed, renamed_native = target_read(
                bank, model, {**row, "subject_ids": new_ids}, slots, image, swapped_name
            )
            record["original_residual"] = float(f.residual)
            record["renamed_residual"] = float(renamed.residual)
            record["renaming_delta"] = float(f.residual - renamed.residual)
            record["renaming_native_delta"] = native - renamed_native
        if review["pure_swap"] and len(slots[0]) == len(slots[1]):
            flipped, _ = target_read(bank, model, row, slots[::-1], image, row["text"])
            flipped_alt, _ = target_read(
                bank, model, row, slots[::-1], image, review["negative_change"]
            )
            record["assignment_margin"] = float(f.bound - flipped.bound)
            record["alternate_assignment_margin"] = float(flipped_alt.bound - alt.bound)
            record["assignment_text_crossover"] = float(
                f.residual + flipped_alt.residual - alt.residual - flipped.residual
            )
            record["strict_assignment_text_group"] = all(
                margin > 1e-6
                for margin in (
                    f.residual - alt.residual,
                    flipped_alt.residual - flipped.residual,
                    f.residual - flipped.residual,
                    flipped_alt.residual - alt.residual,
                )
            )
            record["role_margin"] = float(f.role - flipped.role)
            record["selection_margin"] = float(f.selection - flipped.selection)
            null, _ = target_read(
                bank, model, row, slots, image, row["text"], visual_null=True
            )
            record["visual_null_residual"] = float(null.residual)
        events.append(record)
    groups = defaultdict(list)
    for entry in events:
        for case in ("all", entry["case"]):
            groups[case].append(entry)
        if entry["exact_assignment"]:
            groups["exact_assignment"].append(entry)
    report = {}
    for case, entries in groups.items():
        report[case] = {}
        for field in (
            "native_text_margin",
            "residual_text_margin",
            "bound_text_margin",
            "unbound_text_margin",
            "assignment_margin",
            "alternate_assignment_margin",
            "assignment_text_crossover",
        ):
            margins = [r[field] for r in entries if field in r]
            if margins:
                report[case][field] = {
                    "n": len(margins),
                    "strict_correct": sum(m > 1e-6 for m in margins),
                    "ties": sum(abs(m) <= 1e-6 for m in margins),
                }
        both = [
            a["residual_text_margin"] + 12 * a["native_text_margin"] for a in entries
        ]
        report[case]["combined_text_margin"] = {
            "n": len(both),
            "strict_correct": sum(m > 1e-6 for m in both),
        }
        strict = [
            a["strict_assignment_text_group"]
            for a in entries
            if "strict_assignment_text_group" in a
        ]
        report[case]["strict_assignment_text_group"] = {
            "n": len(strict),
            "strict_correct": sum(strict),
        }
        null = [
            abs(a["visual_null_residual"])
            for a in entries
            if "visual_null_residual" in a
        ]
        if null:
            report[case]["visual_null"] = {
                "n": len(null),
                "max_abs_residual": max(null),
            }
        margins = [a["renaming_delta"] for a in entries if "renaming_delta" in a]
        if margins:
            magnitude = sum(
                (abs(a["original_residual"]) + abs(a["renamed_residual"])) * 0.5
                for a in entries
                if "renaming_delta" in a
            )
            report[case]["rename"] = {
                "n": len(margins),
                "mean_absolute_delta": sum(map(abs, margins)) / len(margins),
                "relative_absolute_delta": (
                    sum(map(abs, margins)) / magnitude if magnitude else None
                ),
                "max_absolute_delta": max(map(abs, margins)),
                "pure_swap_sign_preserved": sum(
                    a["assignment_margin"] * a["alternate_assignment_margin"] > 0
                    for a in entries
                    if "assignment_margin" in a
                ),
            }
    return {"summary": report, "coverage": dict(coverage), "rows": events}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "visual", "text", "checkpoint", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--binding", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    bank = Evidence(args.visual, args.text, torch.device(args.device))
    model, meta = load_model(args.checkpoint, bank.device, bank)
    plan = torch.load(args.plan, weights_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = None
    if args.baseline:
        baseline = torch.load(
            str(args.baseline), weights_only=True, map_location="cpu", mmap=True
        )
        output = baseline.get("output", baseline)
    if args.binding:
        report = binding_diagnostics(bank, model, plan)
        if output is not None and len(plan["queries"]) == len(output["sample_ids"]):
            report["predicted"] = binding_diagnostics(bank, model, plan, output)
        write_json(args.output.with_suffix(".binding.json"), report)
    if output is not None:
        scores, runtime = score_shortlist(bank, model, output, plan["queries"])
        save_torch(
            {
                "scores": scores,
                "sample_ids": output["sample_ids"],
                "columns": [
                    "native",
                    "bound",
                    "selected_mean",
                    "unbound",
                    "selection",
                    "role",
                    "native_z",
                ],
                "baseline_sha256": sha256_file(args.baseline),
                "runtime": runtime,
                "checkpoint_sha256": sha256_file(args.checkpoint),
                "parameters": meta["parameters"],
            },
            args.output,
        )
        print(runtime, flush=True)


if __name__ == "__main__":
    main()
