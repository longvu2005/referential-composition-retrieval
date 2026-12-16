# Results

[official/whoweave-main](official/whoweave-main/summary.md) holds the main method and
its ablations for seeds 0, 7 and 21 on VAL and TEST.

| File | Contents |
| --- | --- |
| `paper-val.md`, `paper-test.md` | Tables with paired comparisons and confidence intervals |
| `summary.md`, `.csv`, `.json` | Every metric for each seed and arm |
| `<split>/seed-<s>/` | Main metrics and manifest |
| `ablations/<name>/<split>/seed-<s>/` | Metrics and manifest of one reranker arm |
| `grounding/<name>/<split>/seed-<s>/` | Metrics and manifest of one grounding arm |

Per-query arrays (`per-query.npz`) and diagnostic bundles are left out of Git
because of their size. Evaluation writes them next to the metrics, and the report
commands need them. The [results guide](../docs/whoweave_results.md) describes the format.
