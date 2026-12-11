"""Encode unchanged condition text and locate explicitly named Subject tokens."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.io import sha256_file
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.dataset.context_pairs import SUBJECT_MARKER
from rcr.proposed.nn.encoders import (
    NATIVE_TEXT_POLICY,
    SIGLIP_CONTEXT_LENGTH,
    SIGLIP_EOS_ID,
    _native_tokenizer_model,
)


def pointer_rows(text, offsets):
    """Read spans from the original string; numeric IDs only index membership."""
    owners = torch.zeros(len(offsets) + 1, dtype=torch.int16)
    for match in SUBJECT_MARKER.finditer(text):
        for index, (a, b) in enumerate(offsets):
            if max(a, match.start()) < min(b, match.end()):
                owners[index] = int(match[1])
    return owners


def rename_two(text):
    """Swap the two identifiers while preserving the rest of the sentence."""

    def replace(match):
        digit = match[1]
        return (
            match[0][: -len(digit)] + str(3 - int(digit))
            if digit in {"1", "2"}
            else match[0]
        )

    return SUBJECT_MARKER.sub(replace, text)


@torch.inference_mode()
def encode(texts, device, batch_size=80):
    tokenizer, encoder = _native_tokenizer_model(device)
    encoding = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    size = SIGLIP_CONTEXT_LENGTH - 1
    lengths = torch.tensor([len(row) + 1 for row in encoding["input_ids"]])
    starts = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    flat = torch.empty(int(starts[-1]), 768, dtype=torch.float16)
    pooled = torch.zeros(len(texts), 768)
    owners = torch.cat(
        [
            pointer_rows(t, offsets)
            for t, offsets in zip(texts, encoding["offset_mapping"], strict=True)
        ]
    )
    blocks, links = [], []
    for index, row in enumerate(encoding["input_ids"]):
        for start in range(0, len(row) + (not row), size):
            part = row[start : start + size]
            blocks.append(part + [SIGLIP_EOS_ID] + [0] * (size - len(part)))
            last = start + len(part) == len(row)
            links.append((index, int(starts[index]) + start, len(part), last))
    for start in range(0, len(blocks), batch_size):
        ids = torch.tensor(blocks[start : start + batch_size], device=device)
        rows = encoder(input_ids=ids)
        hidden = rows.last_hidden_state.detach().cpu().half()
        global_features = rows.pooler_output.float().cpu()
        for h, g, (i, pos, n, last) in zip(
            hidden, global_features, links[start : start + batch_size], strict=True
        ):
            flat[pos : pos + n + int(last)] = h[: n + int(last)]
            pooled[i] += g * (n + 1)
    return {
        "text": texts,
        "starts": starts,
        "tokens": flat,
        "owners": owners,
        "native": F.normalize(pooled),
        "policy": NATIVE_TEXT_POLICY,
        "multi_block_texts": int((lengths > SIGLIP_CONTEXT_LENGTH).sum()),
        "runtime": numerical_runtime(device),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plans", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--renaming-plan", type=Path)
    cli.add_argument("--exclude-existing", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    texts = {
        text
        for path in args.plans
        for text in torch.load(path, weights_only=True)["texts"]
    }
    if args.renaming_plan:
        plan = torch.load(args.renaming_plan, weights_only=True)
        texts.update(
            rename_two(row["text"])
            for row in plan["queries"]
            if len(row["expected"]) == 2
        )
    if args.exclude_existing:
        existing = torch.load(str(args.exclude_existing), weights_only=True, mmap=True)
        if existing["policy"] != NATIVE_TEXT_POLICY:
            raise ValueError("existing text cache uses a different SigLIP policy")
        texts.difference_update(existing["text"])
    if not texts:
        cli.error("no new condition text to encode")
    value = encode(sorted(texts), torch.device(args.device))
    value["source_sha256"] = sha256_file(Path(__file__))
    value["plans"] = [sha256_file(path) for path in args.plans]
    if args.renaming_plan:
        value["renaming_plan_sha256"] = sha256_file(args.renaming_plan)
    if args.exclude_existing:
        value["existing_text_sha256"] = sha256_file(args.exclude_existing)
    save_torch(value, args.output)
    print(
        f"{len(texts)} texts, {len(value['tokens'])} tokens, "
        f"{value['multi_block_texts']} multi-block texts",
        flush=True,
    )


if __name__ == "__main__":
    main()
