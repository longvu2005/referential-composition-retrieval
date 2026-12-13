# Baseline reproduction inventory

This table reflects this checkout, not historical paper numbers. `tools/report.py`
registers only WhoWeave; no external baseline source or fitted weight adapter is
present. All real protocol-v2 measurements are pending. No historical number is
eligible for a current official table. Hardware/package differences and
supervision differences must be disclosed, not hidden in a shared label.

| Method / source in checkout | Backbone / weights | Public inputs | Supervision / data | Gallery / shortlist | Tuning / checkpoint | Evaluator / command / artifact | Missing / status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WhoWeave main; `src/rcr/whoweave` | Frozen SigLIP2 Base/16-256 pinned revision; BPJDet-S pinned revision/weight SHA; learned body/head, grounder, ownership, reranker per seed | Reference, public selection/change, detections, gallery | TRAIN only fitting; VAL selection | Full split, reference excluded; original S_init Top-500 and untouched tail | Grounding 5/10/15; coarse 3/7/10 recall→base AP; reranker 5/10/15/20 mean Full/Macro | `bash scripts/whoweave.bash train`, then `val`; `results/official/whoweave-v2/val/seed-S/` | Implemented/tested; new real artifacts/metrics pending |
| S_init; `coarse/ranking.py:initial_retrieval_order` | Same main upstream weights | Same public inputs | Inherits same-seed TRAIN-fitted grounder/identity | Complete initial gallery order; original Top-500 | Same selected coarse snapshot; no extra tuning | Initial reference rows in `summary.*` after `val` | Three actual upstream seeds; not a deterministic run |
| S_base; `coarse/scores.py:correspondence_base_scores` | Same main upstream weights | Same inputs | Same grounder/identity | Base sorts original head, S_init tail retained | Same selected coarse snapshot | Base reference rows in `summary.*` after `val` | Same supervised upstream; no reranker fit |
| Frozen sentence/image cosine; `tools/baselines.py:sentence_rankings` | Required public SigLIP2 image/sentence vectors; pinned weights must be recorded by exporter | Public requested change via caption prompt and image globals; no identity labels into ranking | No fitting; no RCR supervision; one actual deterministic run | Complete split gallery, self excluded, stable gallery ties | No tuning/checkpoint selection | Command below; reproduction `metrics.json`, `predictions.npz` | Adapter/test implemented; real signed feature NPZ/export provenance and run pending |
| 19 reranker controls; ablation registry | Same backbone and supervision as main, dependency exceptions explicit | Same public inputs; ownership arms replace views before moments | TRAIN moments/reranker each seed; end-to-end ownership also basis | Same candidate/order/tail/base for reranker-only | Same budgets/VAL selection | `bash scripts/whoweave.bash ablation priority` or `all`; paired `summary.*` | Code ready; real VAL pending; these controls are not independent external baselines |
| FAFA (mentioned in `scripts/README.md`) | Unknown: no source, revision or weights in checkout | No RCR public-input adapter | Unknown; no verified TRAIN/VAL protocol | No full-gallery adapter | No tuning/selection record | No executable command/artifact | Missing all reproduction inputs; no number admitted |
| FDA (mentioned in `scripts/README.md`) | Unknown: no source, revision or weights in checkout | No RCR public-input adapter | Unknown; no verified TRAIN/VAL protocol | No full-gallery adapter | No tuning/selection record | No executable command/artifact | Missing all reproduction inputs; no number admitted |
| CLIP helper; `src/rcr/dataset/clip_rerank.py` | OpenCLIP ViT-B-32, `openai` tag in source; weight-file SHA absent | Dataset curation helper, not the complete RCR public-query evaluator | Not an implemented protocol-v2 baseline | No verified full-gallery RCR ranking/tail adapter | No baseline selection record | No valid benchmark fit/eval command or result artifact | Dataset construction stays separate; do not report curation outputs as baseline measurements |
| External strong composed/identity retrieval baseline | No implementation or pinned weights in checkout | Requires documented adapter to RCR public query/Subject slots | Requires verified TRAIN-only fitting and comparable supervision | Requires full-gallery adapter/tail; no Top-K-only AP | Requires predeclared VAL selection | No valid command/artifact available | Missing source, revision, weights/licence, adapter, config, fit/eval command and results; owner must name/approve method before claiming baseline coverage |

```bash
PYTHONPATH=src:. python tools/baselines.py --config configs/whoweave.yaml \
  --runtime reproduction/runtime.yaml --features reproduction/public-val-features.npz \
  --output reproduction/sentence-baseline-new
```

The feature NPZ contains exactly `sample_ids`, `gallery_ids`, `image_vectors`,
`sentence_vectors`. Its signed sidecar must record backbone/revision, public text
policy, source assets and bytes; the adapter verifies it before loading vectors.
No download is performed. Missing assets are an error, never a historical fallback.
The adapter evaluates once, with no fabricated three-seed SD. Raw image access,
annotation access and pretrained rights must be obtained through their legitimate
sources as described in [asset access](review_assets.md).
