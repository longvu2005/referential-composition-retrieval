# WhoWeave configuration

`configs/whoweave.yaml` defines scientific settings. Runtime paths and devices
live in `configs/runtime/local.yaml` or the runtime file selected by
`RUNTIME_CONFIG`. `src/rcr/common/config_schema.json` validates every leaf;
unknown keys fail. `common/config.py` expands seed-local artifact paths and
validates shared dimensions and the five-fold protocol.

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
| `role_reader.targets` | `members` averages aligned members per Subject; `single` keeps one-person Subjects only |
| `rerank.train.swap_weight`, `swap_margin` | Weight and margin of the membership swap term on verified TRAIN pairs |
| `position_reader.*` | 40 epochs per fold; batch 64, AdamW lr 0.003, decay 0.0001, dropout 0.1; TRAIN fold-loss selection and E-epoch full position refit |
| `role_term.max_iter` | FP64 LBFGS iteration cap (200) for post-reranker TRAIN-only scalar calibration on the mean of separately standardized body/head channels |
| `rerank.model.*` | Person encoder, APSI, crop bilinear reader and direct fusion dimensions |
| `rerank.train.*` | TRAIN moments and listwise fit; VAL selection at 5/10/15/20 |
| `rerank.evaluate.*` | Fixed-checkpoint evaluation, including the locked TEST gate |
| `ablation` | Name of a registered scorer and condition-view policy. Main folds are reused except for registered local role-refit/position controls |
| `runtime.shared_features_read_only` | Verify complete source feature/supervision caches without writing |
| `runtime.*`, `wandb.*` | Device, determinism, environment lock and tracking |

Each fitted phase binds its configuration, source, seed and input SHAs. Reader
selection additionally binds fold assignments, strict examples, supervision,
epoch snapshots and public view tables. Campaign locks require identical source,
scientific configuration and runtime across seeds. Runtime output paths can be
on a separate disk; they cannot silently change during a campaign or resume.

## Frozen main and study extension

The [study registration](../configs/sigir_matrix.json) controls the paper
methods, labels, diagnostics and contrasts. The [source inventory](../configs/main_source.json)
binds the main digest, per-path hashes and allowed extension paths.
These are versioned inputs. No runtime override can change the allow-list.
Reuse the unmodified main runtime file for [the queue](sigir_matrix.md).

The schema's `ablations` list and the study registry contain the same 23 names.
No experimental switches are added to the main scientific YAML: replacements
are selected by `ablation` only. `without-swap-loss` overrides the effective
loss weight to zero in its module; the configured main default stays 0.1.
Main role views are OOF on TRAIN and the selected fold mean elsewhere (F1).
Joint-beta controls freeze TRAIN contrast scales before reranker fitting; the
selected checkpoint supplies beta without a later optimizer step. Position
controls bind their own phase configuration and artifact SHA. Role-refit arms
share a phase whose compatibility digest excludes the arm name, binding instead
the same main role selection and full-TRAIN fit. Neither alters main artifacts.

Main APSI has text selection and the unchanged convex crop/scene gate. Removed
`rerank.model.apsi.initial_position_decay`; no main position-bias parameters remain.
Appendix `with-position-bias` replaces `without-position-bias` (C2), restoring
33 buckets, rank 8 and the previous fixed initial ring decay 1.0. It adds no
configuration keys. Role artifacts validate beta shape `[1]` and sigma shape `[2]`.
