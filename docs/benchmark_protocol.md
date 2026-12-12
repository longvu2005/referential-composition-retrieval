# RCR benchmark protocol

Training, retrieval and reporting use the evaluator in `src/rcr/evaluation/`.

## Query, gallery and positives

Inference uses the reference image, Subject descriptions, requested change and
public Subject slots. Ground truth identities, head annotations, positives and
case labels provide supervision or evaluation metadata.

Each query searches all registered images in its original PIPA split, excluding
the reference image and leftover images. Rankings contain every eligible image
exactly once. Gallery order resolves coarse ties. Coarse order resolves fine
shortlist ties.

**ID positives** contain every required identity, regardless of the requested
change. **Full positives** are the reviewed images satisfying the complete
query, intersected with the eligible gallery. Full positives must also be
ID positives.

## Metrics and paper tables

Average precision uses the complete ranking and positive set. mAP averages AP
over queries. R@K measures whether a query retrieves at least one positive in
its first K results. CandidateRecall measures the fraction of Full positives
retained in the coarse shortlist.

| Table | Metrics |
| --- | --- |
| Overall | ID-mAP, ID-R@1/5/10, Full-mAP, Full-R@1/5/10 |
| By-case | ID-mAP, ID-R@1, Full-mAP, Full-R@1 |

Overall metrics weight queries equally. By-case metrics cover INDIVIDUAL, GROUP,
DUAL and RELATIONAL; absent cases are left blank.

## Split and leakage policy

TRAIN annotations supervise learning, mining, sampling and score calibration.
VAL selects grounding by Subject-set membership macro-F1 (epochs 5/10/15),
coarse by CandidateRecall@500 then Full-mAP (epochs 3/7/10), and reranker by
(Full-mAP + Macro Full-mAP)/2 (epochs 5/10/15/20). All ties prefer the earliest
checkpoint and every model completes its full budget. The exact macro-F1 and
sampling-epoch definitions are in [the method](whoweave_method.md).

Every seed in pipeline.seeds [0,7,21] is an independent end-to-end experiment.
Only frozen features, dataset splits and seed-independent OOF partitions may be
shared. Evaluation never crosses or averages upstream seeds. Paper results
contain all three seeds and Mean ± sample Std (ddof=1).

TEST is reserved for locked evaluation. The driver requires ALLOW_TEST=1 and
sets an authorization record; YAML flags alone are insufficient. All selected
models, source/config and selection tables must match pipeline-lock.json before
public TEST grounding prediction. TEST membership extends a separate parent-SHA
bound file. TEST evidence reuses that seed's TRAIN-fit basis and retained rows,
without refitting. TRAIN fitting opens only TRAIN split banks; VAL banks are
loaded separately for selection. Connected TRAIN album components define query
families for OOF isolation, bank partitions, calibration and bootstrap groups.

## Reproducibility and saved runs

Use the same final export and ordered gallery when comparing experiments.
Record the source revision, effective configuration, seed, runtime, checkpoint
and cache identities. Dataset counts and version come from `manifest.json`.

Saved results include `rankings.pt`, `run.json` and `metrics.json`. Evaluation
checks dataset and split consistency. Reporting verifies the saved metric and
run metadata binding. Re-evaluate after changing annotations or rankings.
Use separate output directories for separate experiments.
