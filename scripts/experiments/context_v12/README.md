# RCR v12 context experiments on Modal L4

The pilot fine-tunes context from the archived v12 checkpoint. It uses frozen
predicted assignments, FAFA binding scores and coarse-ranked Top-500 candidates
from original RCR queries. It fits the scorer on reviewed TRAIN labels, selects
on DEV and evaluates the locked configuration on the album-disjoint CONFIRM
cohort. The final replay uses all of VAL. Its settings and checkpoint stay
separate from the production training command.

The baseline score is `S0 = z(B + 0.06 C) + 0.125 z(coarse)`. Both population
z-scores use the complete finite coarse Top-500. Each arm adds a correction
`R(H, C)`, with zero correction when coverage is zero. The scorer used in
ranking losses also sorts the shortlist during evaluation. Sorting is stable
and the coarse tail keeps its original order.

| Score family | Context correction |
| --- | --- |
| `linear` | `g (H - center) / std` |
| `tanh` | `g tanh((H - center) / std)` |
| `coverage_tanh` | The tanh correction multiplied by `sqrt(C)` |
| `log_conditional` | A centered log probability mixture with reliability `0.8 C` |
| `anchored` | A fixed tanh residual from the original checkpoint plus a bounded residual for the change in context logit |

Mining keeps separate budgets for same-ID semantic mistakes and wrong-ID
impostors. The targeted sampler refreshes scores from the current model, uses
the frozen rank to estimate AP impact, and reserves draws for diversity and
reviewed negatives identified by another original query for the same reference
and Subject assignment. The alternative objectives include AP swap weights and
an adaptation of Smooth-AP over the retained pool with detached scores for
unselected items. The semantic guard applies pairwise training to same-ID
negatives and penalizes increases in wrong-ID violations relative to the frozen
base. [Smooth-AP](https://arxiv.org/abs/2007.12163)

## Inputs and outputs

The preceding pilot pack and checkpoint revisions are recorded in [HANDOFF.md](../../../HANDOFF.md).
`RCR_PRIOR_PILOT` can point to that pack. `prepare_mining.py` binds it to the
canonical labels. `expand_train.py` adds reviewed original TRAIN queries and
rebuilds relevant candidate pools. `pack_val.py` reconstructs the VAL
assignments using archived coarse order and FAFA scores. `pack_scenes.py`
copies the predicted-match scene features needed by these cohorts from the
pinned scene cache.

With a profile for `vu181205` and the local input packs in
`runs/context-v12-l4`, invoke the launcher for each stage.

```bash
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase screen
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase expand
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase confirm
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase val
```

Results include an epoch journal per arm, selected context weights, per-query
AP and top-1 outcomes. The selected weight files contain the trainable tensors
to load over the archived checkpoint. `summarize.py` computes paired
album-bootstrap intervals and verifies the saved full VAL orders with the
official evaluator. When the selected arm adds a FAFA body adapter, use
`pack_val.py --fafa-body` for its full VAL inputs.
