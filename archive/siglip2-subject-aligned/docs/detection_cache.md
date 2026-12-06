# Frozen feature cache preparation

Run from the repository root with the proposed and FAFA extraction
environments available.

```bash
CONFIG=configs/proposed.yaml
.venv-proposed/bin/python -m tools.run build-cache --config "$CONFIG"
```

Select one stage with `--cache-stage detections|scene|text|fafa-image|fafa-query`.
The FAFA stages use the isolated interpreter configured in `person_encoder.python`.
All backbones are frozen and used only during cache preparation.

| Step | Depends on | Writes |
| --- | --- | --- |
| `detections` | Finalized image list and original images | BPJDet-S packed body/head slots and image sizes |
| `scene` | Original images and detection cache | SigLIP ROI, pooled scene, masks, geometry and image globals |
| `text` | Finalized public instructions and verified TRAIN rewrites | SigLIP text tokens and marker offsets |
| `fafa-image` | Original images and detection cache | FAFA pooled body/head identities and native target tokens |
| `fafa-query` | Public instructions, reference crops and detection cache | Native composed query vectors |

Each configured path refers to a separate directory. Existing compatible FAFA
format-8 and BPJDet-S outputs may be reused. Build the ROI cache to
`data.scene_cache` and the text cache to `data.text_cache`. The previous
raw scene layout is incompatible with the current reader.

Scene and text extraction preserve encoder precision in native computation and
store feature shards in `cache.storage_dtype`. Keep `.building` and the
existing shards to resume interrupted builds with the same inputs and settings.
After a change to public text, refresh `text` and, for edited original
conditions, `fafa-query`. After a detection change, rebuild dependent scene and
FAFA caches using their new slot order.

See [feature contracts](feature_contracts.md) for shape and provenance checks.
