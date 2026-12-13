# Frozen feature cache preparation

Run from the repository root in the `whoweave` environment.

```bash
CONFIG=configs/whoweave.yaml
.venv-whoweave/bin/python -m tools.run build-features --config "$CONFIG"
```

Select one stage with `--part detections|crops|image-features|text`. BPJDet-S
and SigLIP 2 are frozen and used only during cache preparation.

| Step | Depends on | Writes |
| --- | --- | --- |
| `detections` | Finalized image list and original images | BPJDet-S packed body/head slots and image sizes |
| `crops` | Original images and detection cache | Native SigLIP 2 body/head crop vectors (`data.crop_cache`) |
| `image-features` | Original images and detection cache | Image globals for covered images; ROI/scene evidence for reference images (`data.image_feature_cache`) |
| `text` | Canonical retrieval captions | Native pooled prompts (`data.pooled_text_cache`) |

`cache.splits` lists the split galleries to cover (default TRAIN and VAL). Retrieval checks that its split gallery has crops and globals and that
its reference images have ROI evidence.

Each configured path is a separate directory. Compatible caches are reused:
an existing crop cache that covers the requested images, crop sources in
`cache.crop_sources` (image-by-image reuse when IDs, boxes, head boxes, head
mask and slot order match), an existing image feature cache with the same encoder and
detections, and text caches with the same policy (missing prompts are
appended with the original numerical runtime). Image feature and text builds keep
`.building` and existing shards to resume interrupted builds. After a change to
public text policy, use a fresh caption directory and rerun `text`.
`fit-evidence` and `build-evidence` separately export the shared condition sentences. After a detection change, rebuild crops and image features
for the new slot order.

See [feature contracts](feature_contracts.md) for shape and provenance checks.
