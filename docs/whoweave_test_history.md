# TEST exposure history and limits on independence

This is a metadata audit, not a new evaluation. No TEST annotations, prediction
tensors, per-query NPZ files or checkpoint scores were opened for this audit.
Historical TEST metrics are deliberately not reproduced here and are not used to
choose an architecture, variant, threshold or budget.

The reviewed checkout is `main`, HEAD
`639b394f6de0d33e098e74e0d5f6c1fc2ff3af90`. Git author and committer timestamps
are evidence of when a snapshot was recorded, not the execution time of a job.
The working-tree fixes described below are uncommitted review passes, not later
commits. Times with an explicit `Z` or `UTC` below are UTC. Earlier ledger rows
without a timezone must not silently be assigned one.

| Time | Recorded event and source | What the evidence supports |
| --- | --- | --- |
| 2026-12-05 16:54–19:38, file times (local, timezone unrecorded) | Pilot run `runs/rcr-siglip2-pilot-20261205`: a locked "independent test" of a DEV-selected identity fusion against the then-current v12 pipeline on 384 stratified TEST queries with a 2,048-image gallery (TEST fingerprint `d24e3482…cfe7a`), CPU and GPU repeats, seeds 0/21 | An earlier TEST exposure on an older pipeline and data snapshot. It is not in the ledger or the experiments README; it was found by a file inventory during the 2026-12-13 review. Whether it shares queries with the current TEST split is not verified. |
| 2026-12-09, ledger local time unspecified | `ledger.jsonl`, records 146–150, records G-core selection on VAL and `test_used: false` | The recorded architecture decision is attributed to TRAIN/VAL. This is a historical statement scoped to those records. |
| 2026-12-11 03:30:58 UTC | Ledger record 211 registers E081; VAL not read, TEST not used | Pre-registration precedes the current-data TEST run. |
| 2026-12-11 09:18:46 UTC | Ledger records 212–215 close membership/scene/role experiments | These records describe TRAIN experiments and diagnostics. They are not evidence of later TEST-driven decisions. |
| 2026-12-11 09:52 / 10:12 UTC | `research_log.md`, §17, locks APSI-np, then records canonical VAL; ledger record 216 says TEST not yet read | The documented adoption criterion uses VAL. The log later records a correction to the scene-anchoring claim in E090 at 10:29 UTC, while keeping the locked architecture. |
| 2026-12-11 12:44:18 UTC | Ledger record 217, `repo-B`, verifies the repository reranker on the older server snapshot and frozen bank | This is a reproduction record. It is the last of 217 ledger records in this checkout; the ledger does not itself record the next day's TEST event. |
| 2026-12-11 17:40:59 +07 / 10:40:59 UTC | Git metadata, `ca89b638…`, subject `upd data` | A data-update snapshot exists. The README identifies the preceding lab/reproduction data as different from the current-data run; no claim of byte equality is made. |
| 2026-12-12 01:41:50 +07 / 2026-12-11 18:41:50 UTC | Git metadata, `10b31e21…`, subject `new era` | This commit precedes the reported TEST execution. Its timestamp alone cannot identify which source was running remotely. |
| 2026-12-12 06:59 UTC | `results/experiments/README.md`, “Previous architecture” | VAL evaluation of the previous selector-coarse architecture, reranker fit seed 0. Coarse seeds 0 and 21 were averaged in each reranker score. |
| 2026-12-12 07:19 UTC | Same README section | It explicitly records one TEST evaluation after VAL. The reported sample-file MD5 is `0cbfa66ce9835ecb71021169ba24aef3`. The README reports an unchanged TRAIN evidence fingerprint across the patch-cache extension; the actual fingerprint value and tensor bytes were not independently read in this pass. |
| 2026-12-12, execution time unspecified | README, “Coarse grounding unified with SetMembership” | A later architecture check is described as VAL-only, on the same reported sample MD5. It states TEST was not run for that architecture. This is a saved assertion, not independent proof from job logs. |
| 2026-12-12 22:28:25 +07 / 15:28:25 UTC | Git metadata, `639b394f…`, subject `new` | This commit is after the reported TEST run and contains the current README, ledger, research log, method and config. These three experiment-history documents were introduced together at this commit. Git therefore does not independently timestamp each narrative entry or establish an exact remote source SHA for 07:19 UTC. |
| Review pass 1, after that snapshot | Pass-1 report: annotation import/fixtures and padding/empty-batch corrections | Correctness changes with synthetic regression evidence; no real TEST rerun. Grounding can change, so its downstream artifacts need rebuilding. |
| Review pass 2 | Pass-2 report: BHC removal, base-only coarse selection, public text/ownership unification, full-TRAIN moments | Protocol/method changes requiring fresh pipelines. The owner's explicit BHC-removal decision is the recorded authority; historical TEST metrics were not used by these passes to select it. |
| Review pass 3 | A6 data views, all-method manifest and Python guards | Further protocol changes, separate TEST evidence roots, and synthetic-only verification. These controls do not retroactively make an exposed split unseen. |
| 2026-12-12 19:19:02 UTC | Owner decision: delete the outputs of both historical TEST runs (2026-12-05 pilot and 2026-12-12 previous architecture): metrics, per-query files, paired reports, staged TEST inputs and caches of the pilot, and the TEST table in `results/experiments/README.md`. 9,155 files, 4.05 GB. A path/size/SHA-256 record is kept outside the repository. | Removes the numbers so that nobody can use them. It does not undo the exposure: both evaluations happened and must be disclosed. The TEST numbers remain in Git history (commit `639b394`, already pushed). |

The prior run differs from the current protocol in at least the selector/coarse
architecture, BHC dependence, coarse-seed averaging, one reranker fit seed,
selection schedules, normalization policy, source and artifact formats. It cannot
be relabelled as the current official three-independent-seed result. A matching
sample MD5 in two README sections establishes a reported annotation snapshot
match, not identity of every image, gallery order, split file or selected model.
The exact historical source SHA, complete runtime manifest, split/gallery SHA and
raw TRAIN fingerprint comparison remain unverified here. Only documentation,
ledger fields and Git metadata were consulted; existing result tensors were not
used to fill these gaps.

No examined record explicitly attributes a post-07:19 architecture or
hyperparameter decision to TEST performance. That is **not proof of absence of
influence**. The ledger ends before this exposure, and the exact time and rationale
of every later decision are not available. Conversely, running TEST once does not
by itself prove that labels entered training or that a later choice used TEST.
The supported conclusion is prior exposure plus incomplete decision provenance.

Publication must disclose this exposure. Do not claim that this dataset's TEST
has never been inspected, or treat a new lock as evidence of statistical
independence. Before a further authorized TEST evaluation, freeze all registered
arms and the analysis plan on TRAIN/VAL, preserve this history, and have the owner
resolve the independence claim. An additional untouched holdout or independently
administered evaluation is the strongest remedy if independent final confirmation
is needed. If later evidence confirms a TEST-driven decision, suspend the
independent-final-evaluation claim and agree that remedy before evaluation.

The input document SHA-256 values for this audit are listed below. They refer
to the versions read before the 2026-12-13 removal of the TEST table from
`results/experiments/README.md`; that file has changed since.

| Document | SHA-256 |
| --- | --- |
| `results/experiments/README.md` | `79136ec64b10a78254b42a1e9e40c8906042df3e44fd1f6d0ce4582a3fb63518` |
| `results/experiments/ledger.jsonl` | `50a3355df6246d3dfe6b8f0a2bc8d883aabccd22d5a1cdea23bef0f1c28d203e` |
| `results/experiments/research_log.md` | `a1d3eaa173c6f8d507395658089a979869c8ab76edcf4cd5f59466ef2ef5d1ab` |
