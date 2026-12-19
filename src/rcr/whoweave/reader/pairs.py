"""TRAIN/VAL role-only and edited-text swap evaluation; never model parsing."""

import copy
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rcr.common.torch_io import tensor_digest
from rcr.evaluation.statistics import album_bootstrap
from rcr.whoweave.evidence.condition_sentences import SentenceEncoder, tokenize
from rcr.whoweave.features.public_text import MENTION, condition_body, condition_prompt
from rcr.whoweave.reader.public import verified_pairs
from rcr.whoweave.rerank.evaluate import score_shortlist as score
from rcr.whoweave.rerank.subset import subset_run

ROLE_RULE = (
    "exact-flip-or-whole-clause-permutation;pronouns;members-of;present-number-v1"
)
PRONOUN = re.compile(
    r"\b(?:he|she|they|him|her|them|his|hers|their|theirs|himself|herself|themselves)\b"
)
CONNECTOR = re.compile(r"(?:\b(?:and|while|whereas|but)|[,;])\s*$")


def normalized(text):
    text = condition_body(text)
    text = re.sub(r"\bthe members of\s+", "", text)
    text = PRONOUN.sub("pronoun", text)
    text = re.sub(r"\b(?:is|are)\b", "be", text)
    return " ".join(text.split()).strip(" ,;.")


def flip(text, ids=("1", "2")):
    def replace(match):
        if match["id"] not in ids:
            return match[0]
        prefix = "the members of " if match["group"] else ""
        return prefix + "subject " + ids[1 - ids.index(match["id"])]

    return MENTION.sub(replace, condition_body(text))


def clauses(text):
    """Split only coordinated whole clauses, retaining relational object mentions.

    Every Subject mention is inspected. A boundary needs a preceding conjunction
    or comma/semicolon AND predicate text after the preceding Subject. Thus
    'subject 1 left of subject 2' and coordinated Subjects stay together.
    """
    matches = list(MENTION.finditer(text))
    starts, end_previous = [0], {}
    for previous, mention in zip(matches, matches[1:], strict=False):
        between = text[previous.end() : mention.start()]
        connector = CONNECTOR.search(between)
        if connector and between[: connector.start()].strip():
            cut = previous.end() + connector.start()
            end_previous[mention.start()] = cut
            starts.append(mention.start())
    result = []
    for i, start in enumerate(starts):
        next_start = starts[i + 1] if i + 1 < len(starts) else len(text)
        end = end_previous.get(next_start, next_start)
        result.append(text[start:end].strip(" ,;."))
    return sorted(result)


def role_only(original, negative, ids=("1", "2")):
    """Conservative deterministic text classification, not image verification."""
    mentions = [
        set(m["id"] for m in MENTION.finditer(condition_body(t)))
        for t in (original, negative)
    ]
    if any(s - set(ids) for s in mentions):
        return False, "unknown_subject"
    if any(s != set(ids) for s in mentions):
        return False, "missing_subject"
    actual, expected = normalized(negative), normalized(flip(original, ids))
    if normalized(original) == actual:
        return False, "unchanged_after_normalization"
    if expected == actual:
        return True, "label_flip_normalized"
    left, right = clauses(expected), clauses(actual)
    if left == right:
        return True, "whole_clause_reordering"
    return False, "clause_structure_changed" if len(left) != len(
        right
    ) else "predicate_content_changed"


def swap_memberships(run):
    out = dict(run)
    slots = run["reference_subject_indices"]
    two = run["public_subject_counts"] == 2
    out["reference_subject_indices"] = torch.where(
        two[:, None] & (run["reference_detection_rows"] >= 0), 1 - slots, slots
    )
    return out


def swap_columns(cfg, run, image_ids):
    """Shortlist column of each verified TRAIN target, or -1 without a usable swap.

    Review established that every listed pair is false after the exchange. Queries
    with an empty predicted Subject or a target outside the shortlist are skipped.
    """
    from rcr.whoweave.rerank.probes import pooling_population

    pairs = verified_pairs(
        Path(cfg["data"]["final_dir"]) / "context_pairs.jsonl",
        "train",
        set(run["sample_ids"]),
    )
    usable = pooling_population(run)["both_present"].tolist()
    by_id = {sid: q for q, sid in enumerate(run["sample_ids"])}
    by_image = {image: i for i, image in enumerate(image_ids)}
    candidates = run["candidate_image_indices"]
    columns = torch.full((len(by_id),), -1, device=candidates.device)
    counts = {"verified": len(pairs), "empty_prediction": 0, "outside_shortlist": 0}
    for pair in pairs:
        q = by_id[pair["sample_id"]]
        hit = torch.nonzero(candidates[q] == by_image[pair["target_image_id"]])
        if not usable[q]:
            counts["empty_prediction"] += 1
        elif not len(hit):
            counts["outside_shortlist"] += 1
        else:
            columns[q] = hit[0, 0]
    counts["used"] = int((columns >= 0).sum())
    return columns, counts


@torch.no_grad()
def replace_conditions(cfg, ev, run, samples):
    evidence, modified = copy.copy(ev), dict(run)
    resources = ev.condition_views.reader.resources
    tokenizer, tower = resources.tokenizer, SentenceEncoder(resources.tower)
    prompts = [condition_prompt(s) or "" for s in samples]
    ids, _ = tokenize(
        prompts, tokenizer, cfg["architecture"]["token_length"], tokenizer.eos_token_id
    )
    chunks = []
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=str(ev.device).startswith("cuda")
    ):
        for batch in ids.split(cfg["evidence"]["condition_sentences"]["batch_size"]):
            chunks.append(tower(batch.to(ev.device)).float().half().float())
    evidence.condition_sentences = F.normalize(torch.cat(chunks), dim=-1)
    modified["condition_sentence_rows"] = torch.tensor(
        [i if p else -1 for i, p in enumerate(prompts)], device=ev.device
    )
    evidence.condition_views = ev.condition_views.reencode(
        samples, evidence.condition_sentences
    )
    return evidence, modified


TIE = 1e-6


def role_accuracy(margins):
    values = np.asarray(margins)
    return (values > TIE).astype(float) + 0.5 * (np.abs(values) <= TIE)


def median_interval(values, albums, draws):
    if not len(values):
        return None
    groups, inverse = np.unique(albums, return_inverse=True)
    parts = [values[inverse == i] for i in range(len(groups))]
    picks = np.random.default_rng(94).integers(len(groups), size=(draws, len(groups)))
    return np.quantile(
        [np.median(np.concatenate([parts[i] for i in row])) for row in picks],
        [0.025, 0.975],
    ).tolist()


def summarize_records(records, *, draws=8000):
    result = {}
    for kind in ("role_only", "edited"):
        for coverage in ("including_missing", "both_members"):
            for case in ("all", "DUAL", "RELATIONAL"):
                rows = [
                    r
                    for r in records
                    if r["role_only"] == (kind == "role_only")
                    and (coverage == "including_missing" or r["both_members"])
                    and (case == "all" or r["case"] == case)
                ]
                cases, albums = [r["case"] for r in rows], [r["album"] for r in rows]
                entry = {
                    "n": len(rows),
                    "missing_members": sum(not r["both_members"] for r in rows),
                }
                for intervention in ("T", "M"):
                    margins = np.array([r[intervention + "_margin"] for r in rows])
                    accuracy = role_accuracy(margins)
                    entry[intervention] = {
                        "name": "role correctness"
                        if kind == "role_only"
                        else (
                            "membership sensitivity"
                            if intervention == "M"
                            else "edited-text sensitivity"
                        ),
                        "win": int((margins > TIE).sum()),
                        "tie": int((np.abs(margins) <= TIE).sum()),
                        "loss": int((margins < -TIE).sum()),
                        "role_accuracy": float(accuracy.mean()) if len(rows) else None,
                        "accuracy_bootstrap_points": album_bootstrap(
                            accuracy, cases, albums, draws=draws
                        ),
                        "mean_margin": float(margins.mean()) if len(rows) else None,
                        "median_margin": float(np.median(margins))
                        if len(rows)
                        else None,
                        "mean_margin_ci95": [
                            v / 100
                            for v in album_bootstrap(
                                margins, cases, albums, draws=draws
                            )["ci95"]
                        ]
                        if len(rows)
                        else None,
                        "median_margin_ci95": median_interval(margins, albums, draws),
                    }
                result[f"{kind}/{coverage}/{case}"] = entry
    return result


@torch.no_grad()
def pair_records(cfg, ev, model, stats, run):
    """Reuse original and membership-swapped score matrices on a fixed shortlist."""
    if run.get("split") not in ("train", "val"):
        raise PermissionError("condition swaps never read TEST")
    batch = cfg["rerank"]["evaluate"]["batch_size"]
    samples = [
        ev.condition_views.samples[ev.condition_views.by_id[sid]]
        for sid in run["sample_ids"]
    ]
    pairs = verified_pairs(
        Path(cfg["data"]["final_dir"]) / "context_pairs.jsonl",
        run["split"],
        set(run["sample_ids"]),
    )
    if len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError("duplicate verified pair ID")
    base = score(ev, model, stats, run, batch)
    swapped = score(ev, model, stats, swap_memberships(run), batch)
    by_id = {sid: q for q, sid in enumerate(run["sample_ids"])}
    records, excluded, pending = [], [], []
    for pair in pairs:
        q = by_id[pair["sample_id"]]
        sample = samples[q]
        only, reason = role_only(
            sample["final_change"],
            pair["negative_change"],
            tuple(str(s["subject_id"]) for s in sample["subjects"]),
        )
        refs, slots = (
            run["reference_detection_rows"][q],
            run["reference_subject_indices"][q],
        )
        counts = [int(((refs >= 0) & (slots == s)).sum()) for s in range(2)]
        record = {
            "pair_id": pair["pair_id"],
            "sample_id": pair["sample_id"],
            "case": pair["case_type"],
            "album": str(run["album_components"][q]),
            "role_only": only,
            "role_only_rule": ROLE_RULE,
            "role_reason": reason,
            "predicted_members": counts,
            "both_members": all(counts),
            "pair_text_sha256": tensor_digest(
                {
                    "original": sample["final_change"],
                    "negative": pair["negative_change"],
                    "target": pair["target_image_id"],
                }
            ),
        }
        targets = [ev.image_ids[i] for i in run["candidate_image_indices"][q].tolist()]
        if pair["target_image_id"] not in targets:
            excluded.append({**record, "reason": "target_outside_shortlist"})
            continue
        target = targets.index(pair["target_image_id"])
        record.update(
            original_score=float(base[q, target]),
            M_score=float(swapped[q, target]),
            M_margin=float(base[q, target] - swapped[q, target]),
        )
        pending.append((q, target, pair, record))
    # Preserve original evaluation batch/reader padding shapes, including queries
    # without a pair. This avoids introducing CUDA GEMM-dispatch differences into
    # T. Duplicate query IDs with different negatives need another pass.
    while pending:
        batch_start = (pending[0][0] // batch) * batch
        chosen, remaining, seen = [], [], set()
        for item in pending:
            if batch_start <= item[0] < batch_start + batch and item[0] not in seen:
                chosen.append(item)
                seen.add(item[0])
            else:
                remaining.append(item)
        pending = remaining
        indices = list(range(batch_start, min(batch_start + batch, len(samples))))
        sub = subset_run(run, indices)
        negatives = [dict(samples[q]) for q in indices]
        for q, _, pair, _ in chosen:
            negatives[q - batch_start]["final_change"] = pair["negative_change"]
        evidence, changed = replace_conditions(cfg, ev, sub, negatives)
        negative_scores = score(evidence, model, stats, changed, batch)
        for q, target, _, record in chosen:
            record["T_score"] = float(negative_scores[q - batch_start, target])
            record["T_margin"] = record["original_score"] - record["T_score"]
            records.append(record)
    return sorted(records, key=lambda r: r["pair_id"]), excluded
