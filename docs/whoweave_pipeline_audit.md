# WhoWeave phase dependencies

| Per-seed stage | Consumed state | Produced state |
|---|---|---|
| Grounding | TRAIN labels, frozen inputs; VAL selection | Full and five identity/album-disjoint OOF models; selected membership |
| Coarse | Same-seed membership and TRAIN identity supervision | Frozen identity projections and VAL-selected S_init |
| Evidence fit | TRAIN native patches/crops/sentences | Pretrained constants, identity export and scene basis |
| Evidence build | Frozen fitted phases, public queries/images | TRAIN/VAL Top-K, sentence and scene caches |
| Subject reader | Strict verified TRAIN pairs and the shared folds | 30-epoch fold snapshots, selected E, full-TRAIN E model and OOF TRAIN views |
| Reranker | OOF TRAIN views, shortlist and TRAIN moments | 20-epoch scorer; VAL-selected snapshot |
| Lock | Completed budgets, VAL results, source/config/input SHAs | Main-only seed or full registered-matrix manifest |
| TEST | Verified lock and public TEST inputs | Frozen inference evidence and evaluator-only metrics |

The single fold implementation is `common/crossfit.py`. Gallery partitions and
album bootstrap have distinct purposes and retain `common/albums.py`. Fitted
phases recursively verify source, config, seed and every consumed file SHA.
Normalization consumes the fitted reader. Source caches can be reused read-only;
all learned outputs are seed-local. No fit or selection executes in TEST mode.

See [method](whoweave_method.md), [runs](whoweave_runs.md),
[configuration](whoweave_config_inventory.md), [components](whoweave_component_inventory.md)
and [protocol](benchmark_protocol.md).
