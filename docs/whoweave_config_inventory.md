# WhoWeave configuration

`configs/whoweave.yaml` defines scientific settings. Runtime paths and devices
live in `configs/runtime/local.yaml` or the runtime file selected by
`RUNTIME_CONFIG`. `src/rcr/common/config_schema.json` validates every leaf;
unknown keys fail. `common/config.py` expands seed-local artifact paths and
validates shared dimensions and the five-fold protocol. The generated
[component inventory](whoweave_component_inventory.md) lists every schema leaf.

| Section | Consumer and contract |
| --- | --- |
| `pipeline.seeds` | `[0, 7, 21]`; separate complete fitted chains |
| `pipeline.output_root`, `pipeline.results_root` | Runtime output disk; seed locks and immutable result bundles |
| `data.*`, `cache.*`, `detector.*`, `image_encoder.*`, `text_encoder.*` | Frozen feature construction and public input routing; pinned model revisions |
| `supervision.*` | TRAIN detection-to-identity alignment only |
| `grounding.*` | Full and five identity/album-disjoint TRAIN fits; VAL selection at 5/10/15 |
| `coarse.train.*`, `coarse.scoring.*` | Identity projections; VAL shortlist selection at 3/7/10 |
| `evidence.*`, `architecture.*` | Frozen candidate banks, shared sentences and TRAIN scene basis |
| `role_reader.epochs` | Five complete 30-epoch TRAIN curves; one pair-weighted held-out loss minimum |
| `role_reader.batch_size`, `lr`, `weight_decay` | Reader Adam optimization in `reader/stage.py` |
| `role_reader.rank` | Shared P/R width in `reader/model.py`; 32 by default |
| `rerank.model.*` | Person encoder, APSI, crop bilinear reader and direct fusion dimensions |
| `rerank.train.*` | TRAIN moments and listwise fit; VAL selection at 5/10/15/20 |
| `rerank.evaluate.*` | Fixed-checkpoint evaluation, including the locked TEST gate |
| `ablation` | One registered module replacement; upstream reader remains shared |
| `runtime.shared_features_read_only` | Verify complete source feature/supervision caches without writing |
| `runtime.*`, `wandb.*` | Device, determinism, environment lock and tracking |

Each fitted phase binds its configuration, source, seed and input SHAs. Reader
selection additionally binds fold assignments, strict examples, supervision,
epoch snapshots and public view tables. Campaign locks require identical source,
scientific configuration and runtime across seeds. Runtime output paths can be
on a separate disk; they cannot silently change during a campaign or resume.
