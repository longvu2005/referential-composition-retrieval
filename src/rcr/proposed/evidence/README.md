# Frozen stage-2 evidence

From a source checkout, run `PYTHONPATH=src:. python tools/run.py build-evidence
--config configs/proposed.yaml`. `--split` overrides `evidence.splits` (default
TRAIN and VAL); `--part` selects `bank`, `views`, `patches`, or `all`. A fresh
`all --split val` also prepares the TRAIN calibration evidence needed by APSI.
Individual parts run in bank → views → patches order. Patches need an existing
TRAIN bank and TRAIN views, even when extracting only VAL candidates.

Inputs are the normal coarse detection/crop/scene/text caches, the checkpoints
in `rerank.coarse_checkpoint`, and `grounding.output` (optionally overridden by
`evidence.membership`). Paths in `evidence` name the produced artifacts. No
research script is imported. The nine learned position ownership values are
shipped in `evidence.subject_views.ownership_weights`; the builder reads them
directly from the configuration and does not train the ownership model.

`bank` retains selector routes, eligibility and confidence, replacing only the
membership matrix with binary learned member sets. TRAIN keeps the exact greedy
three-way album-component partition and group/chunk query order. VAL/TEST retain
the full coarse tail. Reference ROIs missing from the normal scene cache are
encoded in memory using the coarse lossless letterbox and `scene_regions` path;
source caches are not modified. The output crop table preserves the original
body/head vectors and canonical detection rows.

Alongside each multi-split builder bank, `bank-<seed>-<split>.pt` stores one
split's tensors, cases, album components and gallery indices. Stage 2 reads
only these split-specific files; fitting opens TRAIN labels only. Older banks
must be rebuilt with `build-evidence --part bank`. TRAIN omits the coarse tail,
so `evaluate-rerank --split train` refuses complete-gallery metrics.

`views` encodes anonymized pair sentences with mention spans, learned
nine-feature position ownership, log visibility in every text attention layer, 64 tokens with EOS and
visible padding, and the full-sentence vector in all slots when both Subjects
are not mentioned. Single prompts choose person/group from the learned member
count. Plans are derived directly from public query text and predicted member
sets. Only requested queries are encoded.

`patches` reproduces the locked model's in-memory JPEG quality 95 round trip
after the 256-pixel letterbox, followed by the single-patch MAP head. Set `apsi_cache.jpeg_quality` to
null for lossless candidate images. All Top-K candidates across built, permitted
splits/seeds are cached; slots of all other gallery images are -1. TRAIN bank
seed 0 supplies the joint basis fit. Sampling, float16 unit storage, float64
uncentred Grams, trace normalisation, eigensolver ordering and float16 projection
match the locked basis construction. Full units use a temporary memory-mapped
file beside the patch output and removed on completion. Geometry is in native patch units.

`apsi_cache.image_dir` optionally reads final `<image_id>.jpg` encoder inputs
instead of originals: files must already have the configured square image size,
and undergo no letterbox or JPEG round trip. Missing IDs are reported together.
`build-evidence --part patches --list-missing DIR` only prints absent IDs and
writes `DIR/missing.txt`, using banks without loading data or models.
`export-patch-images --split train|val|test|all --out DIR` exports from originals,
with YAML size, JPEG quality, and thread count; `--missing-in DIR` filters by
existing filenames. `all` covers built, permitted splits. Export writes
`missing.txt` before images and requires non-null JPEG quality. See the
[host transfer workflow](../../../../docs/proposed_runs.md#building-the-apsi-cache-on-a-host-without-originals).

TEST requires `evidence.allow_test` or `rerank.evaluate.allow_test`. A patch
rebuild also excludes a previously stored TEST bank unless permission is active.
Rebuilding one split preserves the other bank/view splits. Run parts serially;
their shared outputs are atomically replaced per tensor file.
TEST bank construction also verifies each coarse checkpoint against the
`selected.yaml` beside it, using the same hash, recipe and VAL-fingerprint
binding as coarse TEST retrieval.

Reranker checkpoints record content hashes of the TRAIN slices actually used:
bank tensors, referenced crops, view rows by sample ID, candidate patch rows
by image ID, basis, geometry and coarse identity projections. Evaluation
re-hashes those slices and refuses changes. Extending banks/views/patches with
another split preserves provenance when the TRAIN values remain identical.

`--check DIR` builds fresh outputs and then prints one JSON line per part. Output
paths must be separate from DIR. Bank checks align sample IDs and report ordered
Top-K equality, base/component max gaps, labels, membership and common geometry.
Views compare per-Subject/sentence cosine and maximum absolute gaps using
`index.json`. Patches align cache rows by gallery slots,
report raw and eigenvector-sign-aligned z/basis gaps, basis subspace agreement,
coverage and geometry. `evidence.check.crops` and `.geometry` point to reference
files outside DIR. These are statistics, not an automatic pass/fail threshold.
Numerical differences can depend on GPU kernels, library precision,
Pillow/libjpeg versions, source caches and prompt choices. Compare these reports
alongside the saved input and runtime provenance.

New builder settings are all in `configs/proposed.yaml`: `evidence.splits`,
`allow_test`, `threads`, optional `membership`; `bank.{top_k,groups,chunk_size,
reference_width,scene_batch_size,text_batch_size}`; `subject_views.{
ownership_weights,length,eos_id,batch_size}`; `apsi_cache.{
image_dir,basis_type,basis_rank,basis_seed,seed,grid,image_size,patch_size,jpeg_quality,
batch_size,projection_batch_size,sample_images,sample_patches,crop_images,
sample_crops}`; and `check.{crops,geometry}`.
