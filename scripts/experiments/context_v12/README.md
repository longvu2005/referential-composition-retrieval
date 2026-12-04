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

## Follow-up on per-Subject and relation evidence

`prepare_followup.py` binds the original reciprocal TRAIN examples to the
expanded pack. The follow-up reuses its matched candidates, frozen shortlist
scores and portable scene banks. The readout pilot adds a residual bounded by
`0.12 * coverage` to v11 bounded. It compares scalar score features with the
v12 CLS, late per-Subject and relation tokens, and early tokens. The loss
comparison uses the same images for both directions and tests giving the worse
direction extra weight. A v12-only arm measures the readout with one model.

The geometry pilot compares scalar score features, signed inter-Subject
geometry, and pooled CLIP patches inside the two-person union box. These
corrections apply to candidates with matched evidence for both Subjects.
Each job runs on one L4 with a 50-minute timeout and zero automatic retries.
The screen locks the epoch using the mean DEV checkpoint score of two seeds
before evaluating CONFIRM. The VAL job reuses these weights.

```bash
export PYTHONPATH="src:${RCR_PRIOR_PILOT}"
python scripts/experiments/context_v12/prepare_followup.py \
  --prior "$RCR_PRIOR_PILOT" \
  --output runs/context-followup-l4/train_contrasts.json
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase followup-screen
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase followup-val
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase followup-geometry
```

## Audit of the fresh top-k run

`audit_latest.py` checks that the new and archived runs use identical frozen
matching scores and that replay reproduces the VAL shortlist. It evaluates
calibrators on album splits and decomposes reciprocal logits into the effect
of changing the command and the preference for one of the two target images.
It also replays the seeded mining draws and estimates the semantic and
wrong-ID pair contributions to the logit gradient at the saved snapshots.

```bash
export PYTHONPATH="src:${RCR_PRIOR_PILOT}"
python scripts/experiments/context_v12/audit_latest.py \
  --run "$LATEST_RUN" --v11 "$V11_RUN" --v12 "$V12_RUN" \
  --pack runs/context-v12-l4 --prior "$RCR_PRIOR_PILOT/inputs" \
  --output runs/context-7b44-analysis
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase latest-pilot \
  --latest-checkpoint "$LATEST_RUN/best.pt"
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase latest-guard \
  --latest-checkpoint "$LATEST_RUN/best.pt"
python scripts/experiments/context_v12/pack_latest_val.py \
  --repo . --run "$LATEST_RUN" --prior "$RCR_PRIOR_PILOT" \
  --pack runs/context-v12-l4 --output runs/context-7b44-analysis/sparse_val.pt
.venv-modal/bin/modal run --profile vu181205 --env main --detach \
  scripts/experiments/context_v12/modal_experiment.py --phase latest-val \
  --latest-checkpoint "$LATEST_RUN/best.pt"
```

The pilot reuses the 802-query TRAIN pack with fixed candidate draws for each
seed and epoch. It measures pooled and top-k inputs with v12 attention and
top-k inputs with v11 attention. The auxiliary loss adds same-ID ranking on
the raw context logit and a penalty past the tanh operating range. A second
phase compares a wrong-ID hinge from the first epoch, a delayed hinge, and
the hinge with the auxiliary loss. Both phases use the same bounded scoring
function to train and rank. Each selects epochs on DEV before scoring CONFIRM.
Full VAL uses the maximum possible pairwise change from the bounded residual
to rebuild only the FAFA features that can affect AP or top-1. It verifies
those metrics against the dense archive orders and checks the reconstructed
logits before replaying the preselected pilot arms.

`summarize_followup.py` checks full-gallery ranking with the official
evaluator and computes paired album-bootstrap intervals. Results are stored
under `runs/context-followup-l4` and `runs/context-geometry-l4`. The exploratory
two-Subject replay applies the DEV-selected reciprocal readout only to queries
with two public Subject slots.
