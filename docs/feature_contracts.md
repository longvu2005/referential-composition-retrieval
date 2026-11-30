# Feature and checkpoint contracts

The proposed method uses frozen visual features and a pinned CLIP text tower
with optional LoRA adapters. Configuration and cache metadata identify the
encoders and preprocessing used by each run.

## Encoder features

| Source | Features |
| --- | --- |
| CLIP image encoder | Scene patches and global image embeddings |
| CLIP text encoder with optional LoRA | Token and global text embeddings |
| FAFA image encoder | Pooled person features and native target tokens |
| FAFA multimodal encoder | Text-conditioned query person features |

Scene geometry and person boxes must use compatible image transforms. CLIP and
FAFA keep their own text policies, recorded with the extracted features.
Encoder assets are defined in
[configs/person_encoder.yaml](../configs/person_encoder.yaml); experiment
settings are in [configs/proposed.yaml](../configs/proposed.yaml).

## Independent caches

Detection, scene, person-image and person-query caches have distinct directories
and identities. Readers check image order, encoder provenance, preprocessing and
feature compatibility before joining them.

Visual caches contain label-free features. Train annotation alignment is stored
separately and used for supervised learning. Completed compatible caches support
training and retrieval without loading the native FAFA model.

The context token reader reuses the existing FAFA target-token cache; it does
not change cache formats or require re-extraction. The scene remains the same
224 by 224 CLIP ViT-B/32 input and 49 patches. Frozen pooled hidden features and
projected native tokens are separate representations with separate dimensions.

See the [cache guide](detection_cache.md) for construction and reuse.

## Checkpoint compatibility

Checkpoints bind the model architecture, effective settings, encoder metadata
and source cache identities. Retrieval restores the trained matching and pooling
settings. Validation-selected scoring coefficients are frozen for test together
with the checkpoint and validation fingerprints. Matching records the Subject
owner mode, fixed to `crop_log_softmax` for the main architecture.
The text checkpoint records the learned projection and LoRA settings and weights.
Retrieval restores them with the pinned CLIP base and sibling tokenizer files.

Architecture `fafa-aligned-pair-cls-v7` records native person context tokens and
the native token input dimension, and stores distinct coarse identity and fine
matching heads. Retrieval checks dimensions and all cache identities before
loading the model. Ordinary retrieval accepts only this architecture.

The explicit `--init-checkpoint` path accepts a trained v6 baseline and strictly
checks all original parameter keys, then copies the identity head into the new
matching head. V7 initialization retains both heads. This operation starts a
new optimizer and validates on the currently configured data; it is not exact
resume. The source's selected coefficient fields, rather than its original
training coefficients, define the initial scoring contract.

Exact resume requires the same source, configuration, inputs and runtime and a
complete `last.pt` containing optimizer, RNG and progress. An inference-only
`best.pt` can initialize a new refinement run but cannot supply missing optimizer
state. See the [run guide](proposed_runs.md) for both workflows.
