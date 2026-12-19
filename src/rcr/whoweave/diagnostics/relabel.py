"""Joint relabeling with a frozen-shortlist and a complete public replay."""

import copy
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau

from rcr.common.data import sample_selection_texts
from rcr.whoweave import bank_schema
from rcr.whoweave.coarse.conditions import caption_prompt
from rcr.whoweave.coarse.membership import (
    ReferenceMembershipPredictions,
    load_reference_membership,
)
from rcr.whoweave.coarse.model import CoarseRetrievalModel
from rcr.whoweave.coarse.ranking import retrieve_rankings
from rcr.whoweave.coarse.scores import gallery_population_zscore
from rcr.whoweave.evidence.candidate_bank import native_prompts, pack_candidate_bank
from rcr.whoweave.evidence.condition_sentences import encode_sentences
from rcr.whoweave.evidence.fitted import load_phase
from rcr.whoweave.features.public_text import condition_prompt
from rcr.whoweave.features.store import GalleryCache, gallery_cache_options
from rcr.whoweave.grounding import train as grounding
from rcr.whoweave.grounding.model import ReferenceSetGrounder
from rcr.whoweave.grounding.oracle import extend_oracle_scene
from rcr.whoweave.reader.pairs import swap_memberships
from rcr.whoweave.reader.views import ViewTable, read_views
from rcr.whoweave.rerank.evaluate import score_shortlist
from rcr.whoweave.rerank.metrics import per_query_gallery_metrics

NOOP_ATOL = 1e-4
LABEL = re.compile(r"\b(Subject\s+)([12])\b", re.IGNORECASE)


def relabel(sample):
    if len(sample["subjects"]) != 2:
        return sample
    result = dict(sample)
    for key in ("final_desc", "final_change", "final_instruction"):
        if key in sample:
            result[key] = LABEL.sub(lambda m: m[1] + str(3 - int(m[2])), sample[key])
    # The grammar requires clause order for parsing. After parsing we put the
    # extracted descriptions in numeric slot order for the public scorer.
    result["subjects"] = [
        {"subject_id": 3 - s["subject_id"]} for s in sample["subjects"]
    ]
    return result


def ground_again(cfg, split, samples, changed):
    """The descriptive phrases are unchanged. Permute their cached encodings."""
    directory = Path(cfg["grounding"]["predictions_path"]).parent
    prefix = "test-" if split == "test" else ""
    for suffix in ("vectors", "token-states"):
        if not (directory / f"{prefix}description-{suffix}.pt").is_file():
            raise FileNotFoundError(
                "joint replay requires frozen grounder descriptions"
            )
    data, items, _, _, tokens, device = grounding._grounding_items(
        cfg, test_only=split == "test"
    )
    inputs, indices, canonical = [], [], []
    for sample in samples:
        row = relabel(sample) if changed else sample
        if sample_selection_texts(row) != sample_selection_texts(sample):
            raise ValueError("relabel changed referential phrases")
        order = sorted(
            range(len(row["subjects"])), key=lambda k: row["subjects"][k]["subject_id"]
        )
        canonical.append({**row, "subjects": [row["subjects"][k] for k in order]})
        item = items[row["sample_id"]]
        inputs.append(
            {
                **{k: item[k] for k in ("body", "head", "geom")},
                "text_start": len(indices),
                "text": item["text"][order],
            }
        )
        indices.extend(item["text_start"] + k for k in order)
    bank = {k: tokens[k][indices] for k in ("states", "token_lengths")}
    model = ReferenceSetGrounder(cfg["grounding"]).to(device)
    saved = torch.load(
        directory / "reference-grounder.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(saved["model_state_dict"])
    values = grounding.predict_member_sets(
        model.eval(), inputs, cfg["grounding"], bank, device
    )
    predictions = ReferenceMembershipPredictions.from_config(cfg)
    predictions.rows = {s["sample_id"]: v for s, v in zip(samples, values, strict=True)}
    # VAL grounding loads descriptions without the runtime image root. New
    # shortlist images need the configured pixels on either public replay.
    scene_data = replace(data, image_root=Path(cfg["data"]["image_root"]))
    return scene_data, canonical, predictions


def text_evidence(ev, samples):
    cfg = ev.cfg
    prompts = [condition_prompt(s) for s in samples]
    rows = list(dict.fromkeys(p for p in prompts if p))
    eos = load_phase(cfg, "pretrained")["values"]["eos_token_id"]
    vectors, valid = encode_sentences(cfg, rows, eos, ev.device)
    index = {p: i for i, p in enumerate(rows) if valid[i]}
    other = copy.copy(ev)
    other.condition_sentence_index = {
        s["sample_id"]: index[p]
        for s, p in zip(samples, prompts, strict=True)
        if p in index
    }
    other.condition_sentences = F.normalize(vectors.float(), dim=-1).to(ev.device)
    reader = ev.condition_views.reader
    other.condition_views = ViewTable(
        reader, samples, read_views(reader, other, samples)
    )
    if hasattr(ev.condition_views, "position_reader_class"):
        other.condition_views.position_reader_class = (
            ev.condition_views.position_reader_class
        )
    # ev.cfg already carries the verified TEST feature paths used by the bank.
    return other, native_prompts(cfg, samples, ev.device)


def reretrieve(ev, run, samples, predictions, prompts):
    cfg = ev.cfg
    cache = GalleryCache(**gallery_cache_options(cfg))
    saved = torch.load(
        cfg["coarse"]["checkpoint"], map_location="cpu", weights_only=True
    )
    coarse = CoarseRetrievalModel.from_checkpoint(saved, predictions)
    gallery = run["gallery_image_indices"].long().cpu()
    ids = [ev.image_ids[j] for j in gallery.tolist()]
    params = cfg["evidence"]["candidate_bank"]
    chunks, z_fixed = [], []
    position = torch.full((len(ev.image_ids),), -1, dtype=torch.long)
    position[gallery] = torch.arange(len(gallery))
    pixels = F.normalize(cache.global_features(gallery).float().to(ev.device), dim=-1)
    step = params["query_chunk_size"]
    for start in range(0, len(samples), step):
        batch = samples[start : start + step]
        out = retrieve_rankings(
            batch,
            cache,
            coarse,
            prompts,
            ev.device,
            gallery_ids=ids,
            reference_sets=load_reference_membership(batch, cache, predictions),
        )
        raw = pack_candidate_bank(out, batch, cache, params["reference_capacity"])
        n, k = raw["candidate_image_indices"].shape
        raw["tail_image_indices"] = gallery[out["rankings"][:, k:].long()]
        raw["initial_z_id"] = out["initial_z_id"]
        chunks.append(raw)
        # Fixed shortlist can contain images no longer in the recomputed prefix.
        text = F.normalize(
            prompts.get(list(map(caption_prompt, batch))).float().to(ev.device), dim=-1
        )
        support = torch.ones(n, len(ids), dtype=torch.bool)
        support[torch.arange(n), out["query_image_indices"]] = False
        z = gallery_population_zscore((text @ pixels.T).cpu(), support)
        fixed = position[run["candidate_image_indices"][start : start + n].cpu()]
        z_fixed.append(z.gather(1, fixed).half().float())
    raw = {k: torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]}
    raw.update(
        bank_schema=bank_schema(),
        sample_ids=run["sample_ids"],
        split=run["split"],
        gallery_image_indices=gallery,
        reference_image_indices=run["reference_image_indices"],
    )
    return ev._pack(raw, run["identity_vectors"]), torch.cat(z_fixed)


def sequence(run, scores=None):
    top = run["candidate_image_indices"].cpu()
    if scores is not None:
        top = top.gather(1, scores.cpu().argsort(dim=1, descending=True, stable=True))
    return torch.cat((top, run["tail_image_indices"].cpu()), 1)


def members(run, q, undo=False):
    return {
        (int(r), 1 - int(s) if undo else int(s))
        for r, s in zip(
            run["reference_detection_rows"][q].tolist(),
            run["reference_subject_indices"][q].tolist(),
            strict=True,
        )
        if r >= 0
    }


def _check_ranks(different, what):
    if different.any():
        count = int(different.any(1).sum())
        first = int(different.any(0).nonzero()[0]) + 1
        raise ValueError(
            f"J no-op {what} differs for {count}/{len(different)} queries, "
            f"first affected rank {first}"
        )


def check_noop(run, replay):
    """Require the exact stored shortlist, tail and grounded member sets."""
    differences = []
    for key in ("candidate_image_indices", "tail_image_indices"):
        before, after = run[key], replay[key]
        if before.shape != after.shape:
            raise ValueError(
                f"J no-op {key} shape differs: {before.shape} vs {after.shape}"
            )
        differences.append((before != after).cpu())
    _check_ranks(torch.cat(differences, 1), "initial order")
    n = len(run["candidate_image_indices"])
    count = sum(members(run, q) != members(replay, q) for q in range(n))
    if count:
        raise ValueError(f"J no-op membership differs for {count}/{n} queries")


@torch.no_grad()
def joint_replay(ev, model, stats, run, scores, batch):
    """Score both levels before any TEST evaluator join."""
    rows = [
        ev.condition_views.samples[ev.condition_views.by_id[sid]]
        for sid in run["sample_ids"]
    ]
    output = {}
    for changed in (False, True):
        data, samples, predictions = ground_again(ev.cfg, run["split"], rows, changed)
        other, prompts = text_evidence(ev, samples)
        full, z = reretrieve(other, run, samples, predictions, prompts)
        fixed = swap_memberships(run) if changed else dict(run)
        fixed["condition_sentence_rows"] = full["condition_sentence_rows"]
        fixed["image_features"] = run["image_features"].clone()
        fixed["image_features"][..., 0] = z.to(ev.device)
        if not changed:
            check_noop(run, full)
        else:
            other.scene_tokens = copy.copy(ev.scene_tokens)
            other.scene_tokens.image_to_row = ev.scene_tokens.image_to_row.clone()
            extend_oracle_scene(
                other, ev.cfg, data, full["candidate_image_indices"].cpu()
            )
        for level, replay in (("reranker", fixed), ("full", full)):
            values = score_shortlist(other, model, stats, replay, batch)
            if not changed:
                _check_ranks(
                    ~torch.isclose(values, scores, atol=NOOP_ATOL, rtol=0),
                    f"{level} score (atol={NOOP_ATOL})",
                )
                output[level] = {"noop_max_abs": float((values - scores).abs().max())}
            else:
                output[level].update(run=replay, scores=values)
    return output


def reordered_labels(original, changed):
    """Join original evaluator labels by gallery ID, including the changed tail."""
    src, dst = sequence(original), sequence(changed)
    order = src.argsort(1).gather(1, dst.argsort(1).argsort(1))
    if not torch.equal(src.gather(1, order), dst):
        raise ValueError("J changed the eligible gallery")
    result = dict(changed, num_full_positives=original["num_full_positives"])
    k = changed["candidate_image_indices"].shape[1]
    for key in ("id_positive_mask", "full_positive_mask"):
        values = torch.cat(
            (original[key].cpu(), original["tail_" + key].cpu()), 1
        ).gather(1, order)
        result[key], result["tail_" + key] = values[:, :k], values[:, k:]
    return result


def agreements(a, b, scores, other):
    n = len(scores)
    k = min(10, len(a))
    position = {image: i for i, image in enumerate(b)}
    ranks = [position[image] for image in a[:100]]
    common = set(a[:n]) & set(b[:n])
    sd = float(np.std(list(scores.values())))
    return {
        "shortlist_overlap": len(common) / n,
        "top1_agreement": float(a[0] == b[0]),
        "top10_overlap": len(set(a[:k]) & set(b[:k])) / k,
        "kendall_tau_b": float(
            kendalltau(range(len(ranks)), ranks, variant="b").statistic
        )
        if len(ranks) > 1
        else None,
        "mean_abs_score_change_sd": float(
            np.mean([abs(scores[j] - other[j]) for j in common])
        )
        / sd
        if common and sd
        else None,
    }


def joint_metrics(run, scores, base_ap, replay):
    result = {}
    original = sequence(run, scores)
    for level, info in replay.items():
        changed, values = info["run"], info["scores"]
        ap = per_query_gallery_metrics(reordered_labels(run, changed), values)[
            "full_ap"
        ]
        ranking = sequence(changed, values)
        records = []
        for q in torch.where(run["public_subject_counts"] == 2)[0].tolist():

            def indexed(bank, matrix, q=q):
                return dict(
                    zip(
                        bank["candidate_image_indices"][q].tolist(),
                        matrix[q].tolist(),
                        strict=True,
                    )
                )

            records.append(
                {
                    "sample_id": run["sample_ids"][q],
                    "case": str(run["case_types"][q]),
                    "member_agreement": float(
                        members(run, q) == members(changed, q, True)
                    ),
                    "ap_change": float(ap[q] - base_ap[q]),
                    **agreements(
                        original[q].tolist(),
                        ranking[q].tolist(),
                        indexed(run, scores),
                        indexed(changed, values),
                    ),
                }
            )
        result[level] = {
            "noop_atol": NOOP_ATOL,
            "noop_max_abs": info["noop_max_abs"],
            "records": records,
        }
    return result
