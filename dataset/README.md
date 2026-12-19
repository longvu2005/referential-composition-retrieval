# RCR Dataset

The dataset supports retrieval from a reference image, Subject descriptions and
a requested change. A Subject may refer to one or several people.

## Case types

| Case | Description |
| --- | --- |
| `INDIVIDUAL` | One Subject with one identity |
| `GROUP` | One Subject with multiple identities |
| `DUAL` | Two Subjects with separate requested changes |
| `RELATIONAL` | Two Subjects connected by an ordered relation |

## Images

The images come from the PIPA dataset and are not distributed here. Obtain them from
its authors and place them under `dataset/data/raw/images/`, keeping the relative
paths in `images.jsonl`, for example `train/<image_id>.jpg`. To use another
location, set `data.image_root` in `configs/runtime/local.yaml`.

## Files in `dataset/data/final/`

| File | Contents |
| --- | --- |
| `samples.jsonl` | Queries, Subjects, instructions and reviewed positives |
| `images.jsonl` | Canonical image registry |
| `gallery.jsonl` | Ordered image registry for shared features |
| `head_boxes.jsonl` | Ground truth head and identity annotations |
| `context_pairs.jsonl` | Verified text pairs for DUAL and RELATIONAL queries |
| `binding_negatives.jsonl` | Reviewed Binding negatives for VAL and TEST queries |
| `manifest.json` | Dataset version and counts |
| `splits/{train,val,test}.txt` | Sample IDs for each split |

Retrieval uses the query's image split and excludes the reference image.
The loader intersects reviewed positives with that gallery in memory.
See the [benchmark protocol](../docs/benchmark_protocol.md) for evaluation rules.

## Sample fields

| Field | Meaning |
| --- | --- |
| `sample_id`, `case_type` | Stable query identifier and case |
| `query_image_id`, `target_image_id` | Reference image and original seed target |
| `positive_image_ids` | Reviewed Full Positives, including the seed target |
| `subjects` | Subject slots and annotated identity membership |
| `final_desc`, `final_change`, `final_instruction` | Reviewed text and composed instruction |

The loader checks identifiers, split membership and identity compatibility. Text
quality and the list of positives were established by human review.

## Verified text pairs

Each row of `context_pairs.jsonl` links one DUAL or RELATIONAL query and its target
to a rewritten condition that is false for that target. Every row was
verified by human review. TRAIN pairs fit the Subject reader. VAL pairs are used only for
diagnostics.

## Binding negatives

A Binding negative contains every required identity and every requested state,
action or relation, but at least one condition is not satisfied by the
specified Subject. Only VAL and TEST queries are annotated. Each row of
`binding_negatives.jsonl` lists one reviewed query
(`sample_id`, `split`, `case_type`, `query_image_id`, `target_image_id`) and its
`binding_negative_image_ids` in the candidate catalog's CLIP order. Candidates
are the query split's identity-compatible images outside the reviewed Full
Positives. An empty list means the query was reviewed and has none; queries
without a row were not reviewed. The images are not Full Positives. The method
and the evaluation do not read this file.
