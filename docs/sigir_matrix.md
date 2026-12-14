# SIGIR matrix

Use a fresh official output/results namespace and the current science YAML.
The exact study is registered in [sigir_matrix.json](../configs/sigir_matrix.json).
It supersedes the earlier exploratory registry for official runs. The older
research plan and [TEST exposure history](whoweave_test_history.md) remain intact.
The old generic ablation-all and grounding-all drivers include exploratory
experiments outside this study. Use the following queue for the paper.

Prepare the frozen detector, image and crop caches with the normal driver or
reuse verified compatible caches read-only. Use a fresh text cache path.
The following commands print the queue, run TRAIN/VAL up to lock, or include
the explicit final TEST stage. Select a single execution mode.

```bash
export PYTHONPATH=src:.
python tools/sigir.py --runtime configs/runtime/local.yaml --include-locked-test
python tools/sigir.py --runtime configs/runtime/local.yaml --execute
ALLOW_TEST=1 python tools/sigir.py --runtime configs/runtime/local.yaml --execute --include-locked-test
```

The final command can also resume a locked VAL-only queue. Only the gated
test driver receives ALLOW_TEST. After exposure begins, resume the same frozen
inference only. Inspect queue/status.json, per-stage logs, registered.json
and exposure.jsonl in the run root. No fitting stage may follow a lock.
The same source and settings are required on resume. Independent method
and split bundles carry their own hashes. Keep historical output roots intact.

S_init uses the original stable gallery ordering. The learned image baseline
reads its own gallery-standardized z_id from the bank alongside the existing
caption and log count. It uses sample moments on TRAIN and a 3→32→32→1 MLP
with GELU and a zero-initialized output. The main image input still has two
columns. Independent pooling uses two 16-hidden, 4-output encoders. Each
applies the original sum, max and valid-member reduction before concatenation.
The Cartesian control computes n² pairs for each valid member, divides the sum
by n(n+1) and takes the maximum over the Cartesian set. Both controls leave
the original reader and APSI in place. Independent pooling changes encoder
capacity and Cartesian pooling changes cost and max population.

Grounder controls use the same full and five OOF fits. Only reference membership
is evaluated. No control trains a downstream retriever. All VAL grounder
bundles and selected snapshots enter the official lock. All TEST predictions
precede their evaluator label join. The fixed VAL oracle changes membership
only or recomputes the whole stable prefix and tail with the same projections.
Report fully aligned identities and their denominator. For K=100 and 250,
truncate the original 500 scores and append the remaining S_init tail.
Runtime describes the original Top-500 scoring pass only, including resident
GPU allocations. Linux hosts can keep temporary native patch arrays in RAM
with WHOWEAVE_RAM_SCRATCH=1 if sufficient memory is available.

The report writes paper-val and paper-test Markdown and JSON in the result
root. Paired differences use the common ordered query population and resample
connected album components 8,000 times, forming Macro from the four case
means in each draw. Grounding resamples weighted subject or identity counts.
Sample SD over three fits is reported separately. Membership swap reports the
intersection of singleton eligibility. The body/head pair moves after APSI
under deterministic sample/image shifts. These diagnostics measure sensitivity.
Preserving a shared sentence gives no guarantee of directed role assignment.
