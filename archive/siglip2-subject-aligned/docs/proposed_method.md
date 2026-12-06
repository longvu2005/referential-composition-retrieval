# Referential Composition Retrieval

RCR takes a reference photo, one description per Subject and a target condition.
Each detection can belong to one Subject or background. A Subject can own
multiple detections. The number of Subject slots and public instructions are
available at retrieval time. Case labels and annotated identities are
supervision and evaluation fields.

## Subject Grounding

BPJDet-S supplies body and observed-head boxes in a shared slot order. Frozen
SigLIP 2 Base/16-256 encodes the letterboxed image on a 16×16 grid. RoIAlign
reads a 2×3 grid inside each valid body box from the original map. The scene
pools to 8×8 after extracting the ROIs. Valid-area weights exclude letterbox
padding. Each shard stores scene and region masks, normalized body and head
geometry and the native global image vector.

The description of each Subject queries the six-person tokens and then the
pooled scene through the same detection. A shared classifier produces ownership
logits. The existing background acceptance threshold and categorical ownership
posterior produce an exclusive membership matrix. Weak head-disjoint
supervision still excludes a role when its annotated heads support that decision.
Unverified crops without this evidence have zero ownership loss.

## Referential Matching

FAFA encodes a composed query for each reference crop and public Subject
condition. Each selected crop uses its own Subject's composed vector. The
native FDA comparison is the mean of the six highest cosine similarities with
the projected target tokens of a target crop. Coarse scoring takes each
reference person's best target detection score, averages by membership within
each Subject and averages the active Subjects equally. The best detection at
this stage can support more than one reference crop.

The Top-500 candidates use the shared FAFA body/head projection and identity
head for one-to-one matching. The person metric averages body and head cosine
when both heads are valid, with body cosine as fallback. Partial Hungarian
matching uses the existing threshold, confidence-weighted utility and private
NULL assignments. Coverage averages the matched membership fraction per
Subject. Image composition and target conditions are absent from this
visual-to-visual matching operation.

## Context Reasoner

SigLIP encodes conditions with anonymous Subject markers. The original marker
spans bind each mention to its Subject slot. Sentence mention order determines
the role embedding and the source and destination of the directed relation.
Consistently renaming the Subjects preserves these bindings. Exchanging the
mentions in the condition with the descriptions held fixed changes the
bindings.

For each selected member, the condition reads its six ROI tokens and then the
scene with a geometry bias. Reference and target tokens have distinct source
embeddings. Target ROI tokens are gathered by the frozen identity assignment.
Members stay separate through the reads and reasoning blocks. A directed pair
token combines the condition, source and destination evidence, relative
displacement, log size ratios and IoU. Reasoning attends jointly to the member
tokens and valid directed pair tokens. Scene features reach the score through
the member reads. Missing members are masked. A member can read its own aligned reference
and target across source views. Directed pair tokens can read both Subjects.

The raw score is `H`. With a 256-dimensional hidden space, the default
configuration uses four attention heads and two context reasoning blocks.
Grounding and context have separate trainable projections of the same cached
SigLIP features.

## Ranking and supervision

The shortlist is reranked with

```text
S = z(S_coarse) + coverage_weight × Coverage
                + context_weight × tanh((H − context_center) / context_scale)
```

The coarse z-score uses the complete non-self split gallery. The context term
is zero when coverage is zero. The remainder of the gallery keeps its coarse
order.

Stage A trains verified grounding and the existing supervised contrastive
identity objective. Stage B freezes the entire grounding and matching base,
including projections. It reuses coarse scores, coverage and assignment
indices over all context epochs. It applies
`softplus((H_negative − H_positive) / context_temperature)` to verified
same-ID image contrasts and verified text contrasts on one image and assignment.
Score calibration uses TRAIN. Validation evaluates the fixed scoring recipe
and selects the checkpoint.
