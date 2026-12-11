"""Plan colour visual prompts (direction 4) for every eval pair of the 768-px plan.

Each pair gets two colourings of its union crop: colouring 0 marks the lower
slot red and the higher slot blue, colouring 1 the reverse. Texts replace
``Subject 1`` by ``the person in the red box`` and ``Subject 2`` by
``the person in the blue box``; a candidate whose Subject-1 target is the lower
slot reads colouring 0 as its bound order and colouring 1 as its swapped order.
"""

import gzip
import json
import re

from scripts.experiments.context_general.build_plan import MENTION, PLAN, RUN
from scripts.experiments.context_optim.common import OUT as OPTIM
from scripts.experiments.context_optim.common import detections
from scripts.experiments.context_optim.plan768 import resized, scale_box

COLORS = ("red", "blue")


def color_text(text_item, original):
    """Colour-referenced sentence from the anonymized item (spans carry the slots)."""
    text, out, pos = text_item["text"], "", 0
    for start, end, slot in text_item["spans"]:
        out += text[pos:start] + f"the person in the {COLORS[slot]} box"
        pos = end
    return out + text[pos:]


def main():
    det = detections()
    rows768 = json.loads((OPTIM / "regions/plan-768.json").read_text())["rows"]
    sizes = {
        r["path"]: r["size"]
        for r in json.loads((OPTIM / "regions/plan.json").read_text())["rows"]
    }
    rows = []
    for k, row in enumerate(rows768):
        if row["key"][0] != "eval-pair":
            continue
        _, image, a, b = row["key"]
        low, high = min(a, b), max(a, b)
        size, s = resized(sizes[row["path"]])
        start = int(det.offsets[image])
        boxes = [
            scale_box(det.boxes[start + slot].float().tolist(), s, size)
            for slot in (low, high)
        ]
        rows.append(
            {
                "row": k,
                "path": row["path"],
                "size": row["size"],
                "union": row["views"][0],
                "boxes": boxes,
            }
        )
    texts = json.loads((PLAN / "texts.json").read_text())
    colored = [{"key": t["key"], "text": color_text(t, None)} for t in texts]
    (PLAN / "color-texts.json").write_text(json.dumps(colored))
    payload = {"rows": rows, "texts": [c["text"] for c in colored]}
    with gzip.open(PLAN / "color-plan.json.gz", "wt") as handle:
        json.dump(payload, handle)
    (PLAN / "color-rows.json").write_text(json.dumps([r["row"] for r in rows]))
    print(
        len(rows), "pairs;", len(colored), "colour texts; example:", colored[0]["text"]
    )
    assert not re.search(MENTION, colored[0]["text"]) and RUN.exists()


if __name__ == "__main__":
    main()
