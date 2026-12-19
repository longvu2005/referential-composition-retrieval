# Frozen reranker evidence

Run `python tools/run.py build-evidence --config configs/whoweave.yaml --seed S` from the
repository root. `--split` overrides `evidence.splits` (TRAIN and VAL by default).
`--part` selects `candidate-bank`, `condition-sentences`, `scene-tokens`, or `all`.
`fit-evidence --seed S` is a separate TRAIN-only phase in the train driver.
Builds require the matching fitted artifacts and never fit, including a fresh
VAL-only build.

Inputs are frozen detection, crop, image feature and pooled text caches,
`evidence.coarse_checkpoint_template`, and `grounding.predictions_path`.
The membership SHA-256 must match the coarse checkpoints. Paths under `evidence`
name the produced artifacts. The builders preserve detection, query, candidate,
reference-member and coarse-seed order.

## Candidate banks

`candidate-bank` uses the coarse model and frozen reference membership. It stores
the original S_init shortlist and FP32 `image_features[Q,K,2]` in fixed order
`[z_caption, log1p(n)]`. Here n counts valid person detections. TRAIN retains the greedy three-way album-component
partition and its group/chunk query order. VAL/TEST retain the complete coarse tail;
TRAIN omits it, so `evaluate-reranker --split train` refuses complete-gallery metrics.

`gallery-geometry.pt` stores the shared gallery geometry. The packed body/head
table is `crop-vectors.pt`. Each `candidate-bank-seed-<seed>.pt` contains only built
TRAIN/VAL splits; `candidate-bank-seed-<seed>-<split>.pt` stores one split for loading
without opening held-out labels. TEST uses a separate label-free extension and
never enters the combined TRAIN/VAL bank. Banks record `membership_sha256` and
`coarse_checkpoint_sha256`. Rebuilding one split preserves the others.

## Shared condition sentences

`condition-sentences` uses the same canonical public body as retrieval.
Both exports validate public IDs and replace Subject 1 with `a person`, other
IDs with `another person` and `the members of Subject N` with `a group of people`.
The frozen unmasked tower reads `a photo where` followed by this body.
Retrieval uses `a photo of` and native pooling.
Both caches require `whoweave-shared-anonymized-v2`.
The last-position head is normalized and saved in `condition-sentences.pt`
as FP16 [encoding rows,768]. The companion `condition-sentence-index.json`
binds public sample IDs to rows and records the seed, membership SHA and
encoder contract. Missing text has no lookup row. New splits append rows.
This cache is independent of the initial retrieval caption readout.

## Frozen Subject views

After TRAIN/VAL evidence is built, `train-role-reader` fits five identity/album
fold readers for 30 epochs, selects a single E by pair-weighted held-out TRAIN
loss. `fitted/role-reader.pt` stores OOF TRAIN views, public VAL fold-mean
views, all five selected fold states and input bindings (F1). Every epoch snapshot
is kept under `role-reader/inner-F/`. Crop and APSI use per-Subject vectors;
global/image features retain the shared sentence. Public TEST views are encoded
with the mean of the five frozen selected readers after the lock. No label bank enters this
view computation. One Subject or a missing mention keeps the shared vector.

## Scene tokens

`scene-tokens` applies the locked JPEG quality 95 round trip after a 256-pixel
letterbox, then the frozen vision pooling head. A null
`evidence.scene_tokens.jpeg_quality` selects lossless letterboxing. All shortlist
candidates across built, permitted splits and seeds are cached; other images have
`image_to_row = -1`. Pipeline seed s supplies its own TRAIN bank for the explicit scene-basis fit.
This builder loads `fitted/scene-basis.pt` and applies it frozen.
Sampling, FP16 unit storage, FP64 uncentred Gram matrices, trace normalization,
eigensolver ordering and FP16 projections follow the locked construction.

`scene-tokens.pt` stores `coordinates`, `image_to_row`, `basis`, `basis_source`, `text_policy` and
`retained_energy_fraction`. `detection-patch-boxes.pt` stores
`detection_patch_boxes`, `image_coverage_mask` and `native_grid_size`.
Full units use a temporary memory-mapped file beside the output, removed on
completion. Geometry uses native patch units.

`evidence.scene_tokens.prepared_image_dir` optionally supplies final
`<image_id>.jpg` encoder inputs. They must already have the configured square size
and undergo no further letterbox or JPEG round trip. Missing IDs are reported
together. `build-evidence --part scene-tokens --list-missing-images DIR` only lists
absent inputs and writes `DIR/image-inventory.txt`, without models or originals.
`export-scene-inputs --split train|val|test|all --output-dir DIR` exports originals;
`--exclude-present-in DIR` filters by existing filenames. Export writes its
inventory before images and requires non-null JPEG quality. See the
[run guide](../../../../docs/whoweave_runs.md).

TEST-only builds require the fitted TRAIN/VAL scene-token cache. They reuse the
basis and retained coordinates exactly and encode only missing TEST candidates.
Missing TRAIN banks, shared sentences or scene tokens cause refusal; TEST never
fits a new basis. Without TEST permission, existing TEST banks are excluded from
scene-token construction.

## Contracts and comparisons

All records use `whoweave-frozen-evidence-4`. Readers refuse other formats with
“rebuild with the current code”; there is no schema adapter. Stage 2 validates
membership and coarse checkpoint bindings before scoring. Builders write
`.provenance.json` sidecars recording snapshot/config/source digests, seeds,
numerical runtime and artifact SHA. Frozen source feature caches keep their
original layout, keys and identities.

TEST requires the verified main-only seed or complete official matrix manifest,
the driver gate record
and the relevant `evidence.allow_test` / `rerank.evaluate.allow_test` flag.
TEST bank construction also verifies each coarse
checkpoint against the adjacent `selected.yaml`: checkpoint hash, scoring
configuration and VAL fingerprint must match the selected coarse model.
Run builders serially; shared tensor outputs are replaced atomically.

Reranker checkpoints hash the consumed TRAIN bank tensors, crop rows, condition
sentence rows by sample ID, candidate scene rows by image ID, basis, detection patch
boxes and coarse identity projections. Evaluation recomputes these hashes and
refuses changes. Extending evidence preserves provenance when retained TRAIN
values remain identical.

`--compare-with DIR` builds fresh outputs and prints one JSON line per part;
output paths must be separate from DIR. Candidate-bank checks align sample IDs
and compare shortlist order, caption and log count, labels, reference
membership and gallery geometry. Shared sentence checks use
`condition-sentence-index.json` to compare per-sentence cosine and absolute
gaps. Scene-token checks align image rows and report raw and sign-aligned
coordinate/basis gaps, subspace agreement, image coverage and geometry.
`evidence.comparison.crop_vectors_path` and
`evidence.comparison.detection_patch_boxes_path` select reference files outside
DIR. These diagnostics retain their existing calculations and thresholds.

Builder settings are in `configs/whoweave.yaml`: `evidence.candidate_bank`,
`evidence.condition_sentences`, `evidence.scene_tokens`, and `evidence.comparison`.
