# WhoWeave computation and data boundaries

```mermaid
flowchart TD
  P[Public reference + selection text] --> M[Grounder: exclusive member sets M]
  L[TRAIN labels] --> G[Full + five OOF grounders]
  G --> M
  I[Frozen images, crops, image globals] --> Z[Identity projections + caption cosine]
  M --> Z
  C[Public condition text] --> Z
  Z --> S[S_init = 0.25 z_id + 0.75 z_caption]
  S --> K[Original Top-500 and retained tail]
  K --> H[Partial Hungarian, private NULL, strict cosine >0.30]
  H --> B[S_base = 0.5 z_id + z_caption + coverage + 0.5 z_matched]
  C --> V[Subject views: learned TRAIN ownership]
  I --> E[Joint TRAIN basis, scene coordinates and geometry]
  V --> E
  M --> A[APSI body scene/crop mix + unchanged head condition]
  V --> A
  E --> A
  A --> U[Same-detection phi + sum/max; mean valid members]
  B --> D[Five image features, TRAIN moments]
  U --> F[S_final = S_base + rho of person and image evidence]
  D --> F
  B --> F
  F --> R[Stable sorted head + original S_init tail]
  R --> Q[Evaluator joins labels after scoring]
  Q --> T[Full/Macro/by-type/ID metrics; paired album CI]
```

Hard correspondence is confined to base; the neural reader aggregates softly.
The ownership loss is auxiliary TRAIN supervision, not a final score term or an
end-to-end binding loss. TEST uses frozen models/statistics and only after all
required methods and seeds are locked. Formulas, code paths and controls are
mapped in the [method](whoweave_method.md) and [inventory](whoweave_component_inventory.md).
