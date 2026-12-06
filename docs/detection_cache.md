# Frozen feature cache preparation

Run from the repository root in the `proposed` environment.

```bash
CONFIG=configs/proposed.yaml
.venv-proposed/bin/python -m tools.run build-cache --config "$CONFIG"
```

Select one stage with `--cache-stage detections|crops|scene|text`. BPJDet-S
and SigLIP 2 are frozen and used only during cache preparation.

| Step | Depends on | Writes |
| --- | --- | --- |
| `detections` | Finalized image list and original images | BPJDet-S packed body/head slots and image sizes |
| `crops` | Original images and detection cache | Native SigLIP 2 body/head crop vectors (`data.crop_cache`) |
| `scene` | Original images and detection cache | Image globals for covered images; ROI/scene evidence for reference images (`data.scene_cache`) |
| `text` | Public selectors and conditions | Selection token features (`data.text_cache`) and native pooled prompts (`data.native_text_cache`) |

`cache.splits` lists the split galleries to cover (default TRAIN, VAL and
TEST). Retrieval checks that its split gallery has crops and globals and that
its reference images have ROI evidence.

Each configured path is a separate directory. Compatible caches are reused:
an existing crop cache that covers the requested images, crop sources in
`cache.crop_sources` (image-by-image reuse when IDs, boxes, head boxes, head
mask and slot order match), an existing scene cache with the same encoder and
detections, and text caches with the same policy (missing prompts are
appended with the original numerical runtime). Scene and text builds keep
`.building` and existing shards to resume interrupted builds. After a change to
public text, rerun `text`. After a detection change, rebuild crops and scene
for the new slot order.

See [feature contracts](feature_contracts.md) for shape and provenance checks.
