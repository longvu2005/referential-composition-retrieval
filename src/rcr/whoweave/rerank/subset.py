"""Repack a fixed Top-K subset without changing candidate ordering."""

import numpy as np
import torch

QUERY_FIELDS = {
    "candidate_image_indices",
    "image_features",
    "initial_z_id",
    "condition_sentence_rows",
    "reference_detection_rows",
    "reference_subject_indices",
    "public_subject_counts",
    "has_two_subjects",
    "full_positive_mask",
    "id_positive_mask",
    "num_full_positives",
    "reference_image_indices",
    "tail_image_indices",
    "tail_full_positive_mask",
    "tail_id_positive_mask",
}


def subset_run(run, indices):
    """Repack segments; preserve shortlist order and immutable vector tables."""
    indices = list(map(int, indices))
    out = {k: v for k, v in run.items() if k != "metric_groups"}
    for key in QUERY_FIELDS & run.keys():
        out[key] = run[key][indices]
    for key in ("sample_ids", "case_types", "album_components"):
        if key in run:
            out[key] = (
                [run[key][q] for q in indices]
                if key == "sample_ids"
                else np.asarray(run[key])[indices]
            )
    k = run["candidate_image_indices"].shape[1]
    offsets = run["query_detection_offsets"]
    parts = [
        torch.arange(offsets[q], offsets[q + 1], device=offsets.device) for q in indices
    ]
    packed = torch.cat(parts)
    for key in ("candidate_detection_rows", "within_candidate_position"):
        out[key] = run[key][packed]
    out["candidate_segments"] = torch.cat(
        [
            run["candidate_segments"][part] - q * k + i * k
            for i, (q, part) in enumerate(zip(indices, parts, strict=True))
        ]
    )
    lengths = offsets.new_tensor([len(p) for p in parts])
    out["query_detection_offsets"] = torch.cat(
        (offsets.new_zeros(1), lengths.cumsum(0))
    )
    out["flat_detection_counts"] = (
        run["flat_detection_counts"].view(-1, k)[indices].flatten()
    )
    out["candidate_keys"] = [
        key for q in indices for key in run["candidate_keys"][q * k : (q + 1) * k]
    ]
    if "metric_groups" in run:
        for old, labels in run["metric_groups"]:
            mapping = {int(q): i for i, q in enumerate(old)}
            chosen = [(i, mapping[q]) for i, q in enumerate(indices) if q in mapping]
            if chosen:
                new, position = zip(*chosen, strict=True)
                sublabels = {
                    key: (
                        value[list(position)]
                        if isinstance(value, torch.Tensor)
                        and key != "gallery_image_indices"
                        else [value[i] for i in position]
                        if key == "sample_ids"
                        else value
                    )
                    for key, value in labels.items()
                }
                out.setdefault("metric_groups", []).append((np.array(new), sublabels))
    return out
