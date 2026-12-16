# Reranker ablations

`ablation: null` selects WhoWeave. Run `bash scripts/whoweave.bash ablation all`
to train and validate all 14 [registered arms](../../../../configs/sigir_matrix.json),
including `image-level-fusion`. Replace `all` with one arm name to run it alone.
The [study queue](../../../../docs/sigir_matrix.md) handles diagnostics and locked TEST.

`views.py` changes conditions before TRAIN normalization. A1 and B3 share the
sentence across subjects. A3 uses unanchored roles. A4 uses the outer reader
on TRAIN. The other arms replace scorer components. `shared_initialization.py`
preserves the main RNG stream and copies matching parameters.
