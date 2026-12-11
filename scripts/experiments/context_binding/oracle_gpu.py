"""Encode manually annotated DEV ownership with the archived frozen SGTS tower."""

import argparse
import json
import sys
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("general", type=Path)
    p.add_argument("annotation", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.general))
    from sgts import LENGTH, MODEL, REVISION, AutoTokenizer, Texts, Tower

    items = json.loads((args.general / "plan/texts.json").read_text())
    annotation = json.loads(args.annotation.read_text())
    variants = {
        int(key): value
        for group in ("positive", "rewrite")
        for key, value in annotation[group].items()
    }
    for seed in (0, 21):
        rows = torch.load(
            args.general / f"plan/pairs-dev-{seed}.pt", weights_only=True
        )["ints"]
        for positive, negative in rows[rows[:, 8].bool(), 2:4].tolist():
            if positive in variants:
                assert items[positive]["text"] == items[negative]["text"]
                variants[negative] = variants[positive]
    indices = torch.tensor(sorted(variants))
    texts = Texts()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    offsets = tokenizer(
        [items[i]["text"] for i in indices],
        verbose=False,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )["offset_mapping"]
    masks = torch.ones(
        len(indices), 2, LENGTH
    )  # relation and scene tokens shared by both roles
    text_rows = []
    for k, i in enumerate(indices.tolist()):
        item = items[i]
        order = list(dict.fromkeys(s[2] for s in item["spans"]))
        assert sorted(order) == [0, 1], item
        complete = []
        for subject, phrases in zip(order, variants[i], strict=True):
            for phrase in phrases:
                assert item["text"].count(phrase) == 1, (i, phrase)
                begin = item["text"].index(phrase)
                end = begin + len(phrase)
                seen = False
                for j, (a, b) in enumerate(offsets[k][: LENGTH - 1]):
                    if a < end and b > begin:
                        masks[k, 1 - subject, j] = 0
                        seen = True
                if not seen:
                    print(f"truncated unary span in {i}: {phrase}", file=sys.stderr)
                complete.append((begin, end, subject))
        text_rows.append({"index": i, "key": item["key"], "ownership_spans": complete})
    mention = texts.mention[indices]
    masks = torch.where(mention, 1.0, masks).masked_fill(mention.flip(1), 0.0)
    tower = Tower().cuda().eval()
    output = {}
    for label, visibility in (("hard", masks), ("soft", masks.clamp_min(0.1))):
        vectors = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for idx, vis in zip(indices.split(32), visibility.split(32), strict=True):
                ids = texts.ids[idx].cuda().repeat_interleave(2, 0)
                x = tower(ids, vis.flatten(0, 1).cuda())[0].float()
                vectors.append(x.reshape(len(idx), 2, -1).cpu())
        output[label] = torch.cat(vectors)
    torch.save(
        {"indices": indices, "views": output, "annotation": text_rows}, args.output
    )
    print(f"{len(text_rows)} masked texts on {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
