# Asset access and redistribution boundary

The anonymous source bundle contains code, configuration, method/reproduction
documentation, tests and a synthetic regression score fixture. It contains no
benchmark images/annotations, pretrained weights, real fitted checkpoints,
cached embeddings, official results, tracking journals or internal logs. No
licence has been chosen. Local review packaging does not establish redistribution
rights; the owner must clear source and asset terms before public release.

Obtain the PIPA source images through the dataset provider's legitimate access
procedure and applicable terms. Obtain RCR annotations through the benchmark's
permitted access process; anonymous distribution/access terms and a reviewer
delivery channel remain owner responsibilities. This repository does not grant
rights to redistribute the underlying photographs or annotations. Do not infer
rights from a file being locally readable.

Obtain BPJDet-S source/weights and SigLIP2 pretrained assets from their respective
upstream maintainers under their own terms. Required BPJDet attribution is kept
in `src/rcr/common/bpjdet.py`; the pinned SigLIP2 model/revision is in
`src/rcr/whoweave/features/encoders.py`. External retrieval is separate from the
offline smoke. Inspect asset terms before acquisition or redistribution; no
third-party source or real weights are included in this bundle.

Expected annotation layout under a user-supplied `data.final_dir`:
`samples.jsonl`, `images.jsonl`, `gallery.jsonl`, `head_boxes.jsonl`, `manifest.json`,
`splits/{train,val,test}.txt`. Image paths under `data.image_root` use original
split subdirectories. TRAIN/VAL does not need TEST annotations decoded or a TEST
routing file. The [data boundary](whoweave_test_boundary.md) explains selective
projection from a combined export without rewriting it.

Integrity uses unique sample/gallery IDs, exact ordered galleries and split
fingerprints; fitted artifacts bind TRAIN source/input SHA and same-seed model
closure. Frozen cache reuse additionally verifies encoder revision/weights,
detector, preprocessing, slot order, coverage and bytes. Missing or modified
assets fail rather than download silently during reproduction. Audit only the
permitted splits; semantic completeness remains unknown without review evidence.
