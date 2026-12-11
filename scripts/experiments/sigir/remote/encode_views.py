"""Subject views of the planned sentences from the frozen SigLIP 2 text tower.

Reuses the Subject-Guided Token Selection modules of the earlier campaign with
fixed ownership weights (no fitting here). A sentence without Subject spans gets
its full-sentence vector in all three slots.

Usage: RCR_RUN=<run with plan/texts.json> python encode_views.py <weights.json> <out.pt>
"""

import json
import sys

import torch

sys.path.insert(0, "/workspace/runs/rcr-context-general-20261207")
import sgts  # noqa: E402


def main():
    weights = json.load(open(sys.argv[1]))["w"]
    texts = sgts.Texts()
    ownership = sgts.Ownership("position").to(sgts.DEV)
    with torch.no_grad():
        ownership.w.copy_(torch.tensor(weights))
    tower = sgts.Tower().to(sgts.DEV)
    paired = texts.mention.any(-1).all(-1)  # both Subjects mentioned
    out = torch.zeros(len(texts.ids), 3, 768, dtype=torch.float16)
    visible = torch.ones(len(texts.ids), 2, sgts.LENGTH, dtype=torch.float16)
    with torch.no_grad():
        for start in range(0, len(texts.ids), 128):
            index = torch.arange(start, min(start + 128, len(texts.ids)))
            vectors, vis = sgts.views(texts, ownership, tower, index, "position")
            pair = paired[index]
            vectors[~pair, :2] = vectors[~pair, 2:]
            out[index] = vectors.cpu().half()
            visible[index] = vis.cpu().half()
    truncated = int((texts.content.sum(-1) >= sgts.LENGTH - 1).sum())
    torch.save(
        {
            "vectors": out,
            "visibility": visible,
            "paired": paired,
            "keys": texts.keys,
            "ownership": weights,
            "truncated_texts": truncated,
        },
        sys.argv[2],
    )
    print(
        f"encoded {len(out)} texts, {int(paired.sum())} with two Subjects, {truncated} at the length limit"
    )


if __name__ == "__main__":
    main()
