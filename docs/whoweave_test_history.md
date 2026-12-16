# TEST history

The TEST split was evaluated several times during development. Locking checkpoints
before an evaluation prevents tuning inside that run. It does not make TEST an
unseen holdout, and any report of these results should say so.

| Date (UTC) | Evaluation |
| --- | --- |
| 2026-12-05 | Pilot of an early pipeline on 384 TEST queries |
| 2026-12-12 | An earlier architecture on the full TEST split |
| 2026-12-14 | The previous main method and its ablations, three seeds |
| 2026-12-14 | The current main method, three seeds |
| 2026-12-15 | The registered ablations of the current method, three seeds, one locked run |
| 2026-12-16 | Extra diagnostics with the fixed checkpoints: condition reassignment, and verified role pairs |

The current method was developed after the first three evaluations. No record
attributes a design decision to a TEST score, but that does not prove there was no
influence. The ablation list and decision rules were fixed before the current main
method was scored on TEST. Results of the superseded evaluations are not distributed.
