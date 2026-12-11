"""Frozen two-sided role-marker encoding; exchanging names negates the code."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    run = args.run
    sys.path.insert(0, str(run.parent / "rcr-context-general-20261207"))
    from sgts import EOS, LENGTH, MODEL, REVISION, AutoTokenizer, Tower

    items = json.loads((run / "augmented/plan/texts.json").read_text())
    encoding = []
    for row in items:
        for flip in (0, 1):
            prompt = row["text"]
            for start, end, slot in reversed(row["spans"]):
                marker = ("the first person", "the second person")[slot ^ flip]
                prompt = prompt[:start] + marker + prompt[end:]
            encoding.append(prompt)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    ids = tokenizer(
        encoding,
        add_special_tokens=False,
        truncation=True,
        max_length=LENGTH - 1,
        return_attention_mask=False,
    )["input_ids"]
    padded = torch.zeros(len(ids), LENGTH, dtype=torch.long)
    for i, row in enumerate(ids):
        padded[i, : len(row)] = torch.tensor(row)
        padded[i, len(row)] = EOS
    tower = Tower().cuda().eval()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = torch.cat([tower(x.cuda())[0].float().cpu() for x in padded.split(64)])
    ordered = v.reshape(len(items), 2, -1)
    seconds = time.perf_counter() - start
    torch.save(
        {
            "keys": [x["key"] for x in items],
            "ordered": ordered,
            "device": torch.cuda.get_device_name(),
            "encode_seconds": seconds,
        },
        run / "text-role.pt",
    )
    print(f"{len(ordered)} two-orientation text vectors in {seconds:.2f}s", flush=True)


if __name__ == "__main__":
    main()
