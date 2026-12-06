"""GPU worker: SigLIP 2 text hidden states of anonymized sentences with mention masks.

stdin: gzip JSON list of {"key", "text", "spans": [[start, end, subject], ...]}.
Writes RCR_OUT: keys, tokens [N,64,768] fp16, pooled [N,768], mentions [N,2,64] bool,
valid [N,64] bool (content tokens and EOS). Text longer than 63 tokens is truncated.
"""

import gzip
import json
import os
import sys

import torch

sys.path.insert(0, os.environ["RCR_SRC"])
from rcr.proposed.nn.encoders import (  # noqa: E402
    SIGLIP_CONTEXT_LENGTH,
    SIGLIP_EOS_ID,
    _native_tokenizer_model,
)


@torch.inference_mode()
def main():
    items = json.loads(gzip.decompress(sys.stdin.buffer.read()))
    tokenizer, model = _native_tokenizer_model("cuda")
    encoded = tokenizer(
        [x["text"] for x in items],
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    size = SIGLIP_CONTEXT_LENGTH - 1
    ids = torch.zeros(len(items), SIGLIP_CONTEXT_LENGTH, dtype=torch.long)
    mentions = torch.zeros(len(items), 2, SIGLIP_CONTEXT_LENGTH, dtype=torch.bool)
    valid = torch.zeros(len(items), SIGLIP_CONTEXT_LENGTH, dtype=torch.bool)
    truncated = 0
    for n, (item, line, offsets) in enumerate(
        zip(items, encoded["input_ids"], encoded["offset_mapping"], strict=True)
    ):
        truncated += len(line) > size
        line, offsets = line[:size], offsets[:size]
        ids[n, : len(line)] = torch.tensor(line)
        ids[n, len(line)] = SIGLIP_EOS_ID
        valid[n, : len(line) + 1] = True
        for j, (a, b) in enumerate(offsets):
            for start, end, subject in item["spans"]:
                if a < end and b > start:
                    mentions[n, subject, j] = True
    tokens, pooled = [], []
    for batch in ids.split(64):
        out = model(input_ids=batch.cuda())
        tokens.append(out.last_hidden_state.half().cpu())
        pooled.append(out.pooler_output.float().cpu())
    payload = {
        "keys": [x["key"] for x in items],
        "tokens": torch.cat(tokens),
        "pooled": torch.cat(pooled),
        "mentions": mentions,
        "valid": valid,
        "truncated": truncated,
        "missing_mentions": int((mentions.sum(-1) == 0).sum()),
    }
    torch.save(payload, os.environ["RCR_OUT"])
    print(
        "texts",
        len(items),
        "truncated",
        truncated,
        "missing",
        payload["missing_mentions"],
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
