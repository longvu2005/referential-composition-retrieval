# WhoWeave computation and data boundaries

```mermaid
flowchart TD
  P[Public reference + selection text] --> M[Grounder: exclusive member sets M]
  L[TRAIN labels] --> G[Full + five identity/album OOF grounders]
  G --> M
  I[Frozen images, crops, image globals] --> Z[Identity projections + caption cosine]
  M --> Z
  C[Shared anonymized condition text] --> Pooled[a photo of + native pooled caption]
  Pooled --> Z
  Z --> S[S_init = 0.25 z_id + 0.75 z_caption]
  S --> K[Original Top-500 and retained tail]
  K --> D[Gallery caption z and log1p valid person count, TRAIN moments]
  K --> A
  C --> V[a photo where + one shared frozen condition sentence]
  I --> E[Joint TRAIN basis, scene coordinates and geometry]
  V --> E
  M --> A[APSI body scene/crop mix + unchanged head condition]
  V --> Reader[Five TRAIN readers select E, full TRAIN refit]
  L --> Reader
  Reader --> Views[v1 = s + half role difference; v2 = s - half role difference]
  Views --> A
  E --> A
  M --> ID[Pairwise identity similarity on detection j]
  I --> ID
  ID --> U
  A --> U[Same-detection phi + sum/max; mean valid members]
  U --> F[Direct rho on 16 person and 2 normalized image channels]
  D --> F
  K --> R
  F --> R[Stable sorted head + original S_init tail]
  R --> Q[Evaluator joins labels after scoring]
  Q --> T[Full/Macro/by-type/ID metrics; paired album CI]
```

The neural reader pools pairwise identity and condition evidence.
Hungarian assignment remains in supervision alignment and grounder decoding.
There is no reference–candidate assignment.
TRAIN Subject views come from the reader that held out the query's identities
and albums; public VAL/TEST text uses the full-TRAIN reader. The crop and APSI
readers share these views. Global/image features keep the sentence vector.
One Subject or a missing mention keeps the sentence exactly. TEST uses frozen
models/statistics after a verified main-only seed or complete matrix lock. Formulas, code paths and controls are
mapped in the [method](whoweave_method.md) and [inventory](whoweave_component_inventory.md).
