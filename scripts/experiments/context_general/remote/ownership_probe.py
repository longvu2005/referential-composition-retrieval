"""Probe: per-Subject text embeddings by token selection and frozen re-encoding.

Every variant keeps a subset of the sentence tokens for each Subject and runs
the frozen SigLIP 2 text tower on that subset, so the result is a native
joint-space sentence embedding. Variants differ only in how tokens are owned:

  full      every token for both Subjects (no binding; reference)
  right     tokens from a Subject's mention up to the next mention (diagnostic rule)
  rollout   tokens whose attention rollout to the Subject's mention is larger
            than to the other mention (native attention of the text tower)
  nearest   tokens nearer to the Subject's mention in the sequence (diagnostic)

Scores: sum over Subjects of the cosine with the pooled crop of the bound person.
Reports binding on Full Positives and within-group AP on TRAIN-large by case.
"""

import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

RUN = os.environ.get("RCR_RUN", "/workspace/runs/rcr-context-general-20261207")
MODEL = "google/siglip2-base-patch16-256"
REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
EOS, LENGTH = 1, 64


def load(name):
    return torch.load(f"{RUN}/{name}", map_location="cpu", weights_only=False)


def group_ap(scores, group, labels):
    aps = []
    for g in group.unique().tolist():
        use = group == g
        y = labels[use][scores[use].argsort(descending=True)]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        ranks = torch.arange(1, len(y) + 1)
        aps.append(float((y.cumsum(0) / ranks)[y > 0].mean()))
    return round(sum(aps) / max(1, len(aps)), 4)


def zscore(values, group):
    out = torch.zeros_like(values)
    for g in group.unique().tolist():
        use = group == g
        v = values[use]
        out[use] = (v - v.mean()) / v.std().clamp_min(1e-4) if len(v) > 1 else 0
    return out


@torch.no_grad()
def encode(model, rows):
    """rows: list of token-id lists (content only) -> normalized pooled [N,768]."""
    ids = torch.zeros(len(rows), LENGTH, dtype=torch.long)
    for n, line in enumerate(rows):
        line = line[: LENGTH - 1]
        ids[n, : len(line)] = torch.tensor(line, dtype=torch.long)
        ids[n, len(line)] = EOS
    out = []
    for batch in ids.split(128):
        out.append(model.text_model(input_ids=batch.cuda()).pooler_output.float().cpu())
    return F.normalize(torch.cat(out), dim=-1)


@torch.no_grad()
def main():
    items = json.load(open(f"{RUN}/plan/texts.json"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval().cuda()
    encoded = tokenizer(
        [x["text"] for x in items],
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    prefix = tokenizer("a photo where", add_special_tokens=False)["input_ids"]
    sets = {name: [[], []] for name in ("full", "right", "nearest", "rollout")}
    for item, line, offsets in zip(
        items, encoded["input_ids"], encoded["offset_mapping"], strict=True
    ):
        line, offsets = line[: LENGTH - 1], offsets[: LENGTH - 1]
        n = len(line)
        owner = [-1] * n
        for j, (a, b) in enumerate(offsets):
            for start, end, subject in item["spans"]:
                if a < end and b > start:
                    owner[j] = subject
        ids = torch.zeros(1, LENGTH, dtype=torch.long)
        ids[0, :n] = torch.tensor(line)
        ids[0, n] = EOS
        captured = []
        hooks = [
            layer.register_forward_pre_hook(
                lambda _m, args, store=captured: store.append(args[0])
            )
            for layer in model.text_model.encoder.layers
        ]
        model.text_model(input_ids=ids.cuda())
        for hook in hooks:
            hook.remove()
        roll = torch.eye(LENGTH, device="cuda")
        for layer, hidden in zip(
            model.text_model.encoder.layers, captured, strict=True
        ):
            x = layer.layer_norm1(hidden)[0]
            heads = layer.self_attn.num_heads
            q = layer.self_attn.q_proj(x).view(LENGTH, heads, -1).transpose(0, 1)
            k = layer.self_attn.k_proj(x).view(LENGTH, heads, -1).transpose(0, 1)
            weights = (q @ k.transpose(1, 2) / q.shape[-1] ** 0.5).softmax(-1).mean(0)
            roll = (0.5 * weights + 0.5 * torch.eye(LENGTH, device="cuda")) @ roll
        roll = roll.cpu()
        mention = [[j for j in range(n) if owner[j] == k] for k in (0, 1)]
        skip = len(prefix)
        for k in (0, 1):
            other = 1 - k
            keep = {name: [] for name in sets}
            last = -1
            for j in range(n):
                if owner[j] >= 0:
                    last = owner[j]
                if j < skip:
                    continue
                if owner[j] == k:
                    for name in keep:
                        keep[name].append(j)
                    continue
                if owner[j] == other:
                    keep["full"].append(j)
                    continue
                keep["full"].append(j)
                if last == k:
                    keep["right"].append(j)
                dk = min((abs(j - m) for m in mention[k]), default=99)
                do = min((abs(j - m) for m in mention[other]), default=99)
                if dk <= do:
                    keep["nearest"].append(j)
                rk = sum(float(roll[j, m] + roll[m, j]) for m in mention[k])
                ro = sum(float(roll[j, m] + roll[m, j]) for m in mention[other])
                if rk >= ro:
                    keep["rollout"].append(j)
            for name in sets:
                sets[name][k].append(prefix + [line[j] for j in keep[name]])
    vectors = {
        name: torch.stack([encode(model, rows) for rows in pair], 1)
        for name, pair in sets.items()
    }  # [T,2,768]
    text = load("text-tokens.pt")
    pooled_text = F.normalize(text["pooled"].float(), dim=-1)
    visual = load("visual-tokens.pt")["tokens"]
    pooled = F.normalize(visual[:, 16].float(), dim=-1)
    train = load("plan/trainlarge.pt")
    col = {n: k for k, n in enumerate(train["columns"])}
    ints = train["ints"]
    group, labels = ints[:, col["group"]], ints[:, col["label"]].float()
    case = torch.tensor([g["case"] == "DUAL" for g in train["groups"]])[group]
    t = ints[:, col["text"]]
    people = torch.stack(
        (pooled[ints[:, col["person_a"]]], pooled[ints[:, col["person_b"]]]), 1
    )
    cosine = (pooled[ints[:, col["image"]]] * pooled_text[t]).sum(-1)
    offset = zscore(cosine, group)
    report = {
        "global_cosine_ap": {
            "all": group_ap(cosine, group, labels),
            "DUAL": group_ap(cosine[case], group[case], labels[case]),
            "REL": group_ap(cosine[~case], group[~case], labels[~case]),
        },
        "variants": {},
    }
    for name, vec in vectors.items():
        bound = (vec[t] * people).sum(-1).sum(-1)
        swap = (vec[t] * people.flip(1)).sum(-1).sum(-1)
        margin = bound - swap
        pos = labels > 0
        row = {}
        for tag, use in (("DUAL", case), ("REL", ~case)):
            row[tag] = {
                "binding_positive": round(
                    float((margin[pos & use] > 0).float().mean()), 4
                ),
                "ap": group_ap(bound[use], group[use], labels[use]),
                "ap_cosine+0.5z": group_ap(
                    (offset + 0.5 * zscore(bound, group))[use], group[use], labels[use]
                ),
                "ap_cosine+1.0z": group_ap(
                    (offset + zscore(bound, group))[use], group[use], labels[use]
                ),
            }
        report["variants"][name] = row
    print(json.dumps(report, indent=1))
    torch.save(
        {"vectors": vectors, "keys": [x["key"] for x in items]},
        f"{RUN}/ownership-probe.pt",
    )
    with open(f"{RUN}/ownership-probe.json", "w") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
