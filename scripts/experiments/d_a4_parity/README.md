# D + A4 production parity and GPU smoke

These harnesses verify the production `siglip2-d-a4` code against the locked
pilot artifacts. Results of the 2026-12-06 campaign are in
`runs/rcr-d-a4-production-20261206/`.

| Script | Purpose |
| --- | --- |
| `replay.py prompts` | List the selector and A4 prompts of DEV/CONFIRM/VAL 325 |
| `replay.py replay` | Rebuild D + A4 through the production scorer with the archived export, query IDs, gallery order, Top-500 and coarse D; compare with the synchronized-arms fixtures and A4 rankings |
| `crop_pixels.py` | Crop/scene encoding from original pixels vs the pilot caches (GPU) |
| `fallback_check.py` | Production fallback grounding memberships vs archive (GPU, stdout) |
| `coarse_check.py` | Production coarse D, Top-500 and assignment vs the frozen D replay (GPU) |
| `gpu_smoke.py` | In-memory end-to-end retrieval with saved and newly trained checkpoints (GPU, stdout) |
| `gap_check.py` | Split the end-to-end DEV Full AP change against archived A4 by route and Top-500 change |
| `no_legacy_run.py` | Run `tools/run.py` with FAFA/FDA/CLIP modules unimportable |
| `finalize.py` | Write e2e run directories and the campaign manifest |

```bash
R=runs/rcr-d-a4-production-20261206
# Use the saved seed-0 and seed-21 checkpoints of the parity campaign.
PYTHONPATH=src:. python scripts/experiments/d_a4_parity/replay.py prompts --output $R/parity-prompts.json
# Encode the prompts on the RTX 4060 with rcr.proposed.nn.encoders.prepare_native_text_cache
PYTHONPATH=src:. python scripts/experiments/d_a4_parity/replay.py replay \
  --checkpoints $R/checkpoints --native-text $R/parity-native-text --output $R/parity.json
```

The replay follows `synchronized_prepare.py`: when the selector's binary
membership equals the archive, the archived membership, assignment and
coverage are kept, and `S_D` is the archived base plus the recomputed
coverage/identity delta. The report also gives the pure production formula
`S_D = components · fine_weights` and its rank differences.
