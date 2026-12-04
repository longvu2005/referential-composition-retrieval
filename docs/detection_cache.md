# Feature caches

Feature extraction produces independent caches shared by training and retrieval.
Set their paths in the experiment YAML. The repository provides
[configs/proposed.yaml](../configs/proposed.yaml).

| Config key | Contents |
| --- | --- |
| `data.detection_cache` | Ordered body boxes, associated head boxes, head-valid mask and image sizes |
| `data.scene_cache` | Scene and global image features |
| `data.fafa_image_cache` | FAFA pooled body/head features, head-valid bit and native body tokens |
| `data.fafa_query_cache` | Text-conditioned query features |
| `cache.supervision_cache` | Separate train annotation alignment |

Keep the four feature caches in distinct, non-nested directories. Set
`data.final_dir` and `data.image_root` before extraction.
FAFA stages use the interpreter in
`person_encoder.python` and the encoder YAML in `person_encoder.fafa_config`.

## Build stages independently

From the repository root, set `CONFIG` to the experiment YAML and build
BPJDet detections in the proposed environment. The stage uses the `detector`
and `runtime` settings and prepares its pinned model assets on demand.

```bash
CONFIG=configs/proposed.yaml
.venv-proposed/bin/python -m tools.run build-cache \
  --config "$CONFIG" --cache-stage detections
```

If a notebook supplies an inline Matplotlib backend that the proposed environment
cannot import, set `MPLBACKEND=Agg` for the cache command.

With both environments installed, prepare the model assets and build all
missing stages.

```bash
.venv-proposed/bin/python -m tools.run prepare --config "$CONFIG"
.venv-proposed/bin/python -m tools.run build-cache --config "$CONFIG"
```

Use `--cache-stage` to select an individual stage.

| Stage | Dependency |
| --- | --- |
| `detections` | Raw images and detector |
| `scene` | Raw images and scene encoder |
| `fafa-image` | Detections, raw images and FAFA assets |
| `fafa-query` | Detections, reference images, query text and FAFA assets |
| `fafa` | Both FAFA stages |

Detection and scene extraction can run independently. Both FAFA stages share
the detection cache. Query extraction can run before image extraction.
When both are available, their feature signatures must agree. Re-run an
interrupted stage with the same settings to continue construction.

## Reuse and invalidation

Compatible completed caches can be reused across runs or mounted read-only.
Keep each cache's index and shards together when moving it, then update the
configured path.

Query text changes affect query features. SigLIP 2 scene features use
`cache/scene-siglip2` in the main YAML. Changes to detections or person
preprocessing affect dependent person
features. Readers validate stored identities and provenance before reuse.
Visual extraction and train annotation alignment remain separate.

### Train annotation alignment

The supervision cache uses `train-head-alignment-v6`. It uses partial Hungarian
assignment for observed heads, geometric fallback for eligible headless slots,
and stricter labels for context supervision. See the
[method](proposed_method.md#annotation-alignment).

The cache key includes the alignment version, `supervision.head_iou`,
`supervision.match_offset`, detection identity and train head annotations.
Training recomputes labels when this key changes. To prepare all train labels
before training, use the same experiment YAML.

```bash
.venv-proposed/bin/python -m tools.run prepare-supervision --config "$CONFIG"
```

You can reuse visual feature caches when only annotation alignment changes.
Train in a fresh `output.dir` to use the new labels. Exact resume checks
supervision provenance and source hashes.

## Supported detection inputs

New BPJDet detections use layout `bpjdet-body-head-v3`. The layout version tracks
the association and overlap rules. The cache identity also includes all body and
head coordinates, the head mask, detector settings and pinned model provenance.
FAFA image features, FAFA query features and train alignment each bind this
detection identity.

Build new detection and FAFA caches when switching from Grounding DINO or
BPJDet v2. If `data.detection_cache` points to an older cache, archive it under
a separate path before building. Reuse the scene cache if compatible with the
experiment configuration. Archived BPJDet v2 caches can serve retrieval with
their original checkpoint and FAFA features. See the
[feature contracts](feature_contracts.md).
