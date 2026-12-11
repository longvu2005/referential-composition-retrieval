"""Zero-parameter probes of Subject binding in SigLIP 2's joint space (GPU server).

Token-level joint-space embeddings without learning:
  text  : the frozen text head applied to every final hidden state;
  visual: the value path of the frozen MAP head (value projection, output
          projection, residual MLP) applied to every 4x4 patch cell.

Probes scored on TRAIN-large groups (within-group AP, alone and added to the
z-scored global cosine) and on Subject binding of Full Positives (bound order
versus swapped order):
  mention   cosine of each Subject's mention embedding with its person vector
  attend    mention-guided attention over sentence tokens, then cosine
  late      mention-owned token-wise MaxSim over the person's cells
Writes RCR_RUN/native-probe.json.
"""

import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModel

RUN = os.environ.get("RCR_RUN", "/workspace/runs/rcr-context-general-20261207")
MODEL = "google/siglip2-base-patch16-256"
REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"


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
def main():
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()
    text_head = model.text_model.head
    pool = model.vision_model.head
    d = 768
    w_v = pool.attention.in_proj_weight[2 * d :]
    b_v = pool.attention.in_proj_bias[2 * d :]

    def cells(x):
        value = F.linear(
            F.linear(x, w_v, b_v),
            pool.attention.out_proj.weight,
            pool.attention.out_proj.bias,
        )
        return value + pool.mlp(pool.layernorm(value))

    text = load("text-tokens.pt")
    tokens = F.normalize(text_head(text["tokens"].float()), dim=-1)  # [T,64,768]
    pooled_text = F.normalize(text["pooled"].float(), dim=-1)
    mentions, valid = text["mentions"].float(), text["valid"]
    visual = load("visual-tokens.pt")["tokens"]
    pooled_visual = F.normalize(visual[:, 16].float(), dim=-1)
    # Check the cell map: uniform pooling of the 16 cells against the pooled vector.
    sample = visual[:2000].float()
    approx = F.normalize(cells(sample[:, :16].mean(1)), dim=-1)
    check = float((approx * pooled_visual[:2000]).sum(-1).mean())

    train = load("plan/trainlarge.pt")
    col = {n: k for k, n in enumerate(train["columns"])}
    ints = train["ints"]
    group, labels = ints[:, col["group"]], ints[:, col["label"]].float()
    t_idx = ints[:, col["text"]]

    def person(rows):
        v = visual[rows].float()
        return F.normalize(v[:, 16], dim=-1), F.normalize(cells(v[:, :16]), dim=-1)

    scores = {name: [] for name in ("mention", "attend", "late")}
    swapped = {name: [] for name in scores}
    for start in range(0, len(ints), 1024):
        rows = slice(start, start + 1024)
        tok = tokens[t_idx[rows]]  # [n,64,768]
        ment = mentions[t_idx[rows]]  # [n,2,64]
        val = valid[t_idx[rows]]
        m = F.normalize(ment @ tok, dim=-1)  # [n,2,768] mention embeddings
        pa, ca = person(ints[rows, col["person_a"]])
        pb, cb = person(ints[rows, col["person_b"]])
        pooled = torch.stack((pa, pb), 1)  # [n,2,768]
        grid = torch.stack(
            (torch.cat((ca, pa[:, None]), 1), torch.cat((cb, pb[:, None]), 1)), 1
        )
        # Mention-guided attention over content tokens (no mention tokens themselves).
        content = val & ~ment.sum(1).bool()
        logits = (m @ tok.transpose(1, 2)) * 20  # [n,2,64]
        logits = logits.masked_fill(~content[:, None], -1e4)
        phrase = F.normalize(logits.softmax(-1) @ tok, dim=-1)
        # Token ownership between the two Subjects, then MaxSim over the owner's cells.
        own = ((tok @ m.transpose(1, 2)) * 20).softmax(-1)  # [n,64,2]
        sims = torch.einsum("nid,nkjd->nikj", tok, grid).amax(-1)  # [n,64,2]
        weight = content.float() / content.float().sum(-1, keepdim=True).clamp_min(1)
        for flip in (False, True):
            p = pooled.flip(1) if flip else pooled
            s = sims.flip(-1) if flip else sims
            target = swapped if flip else scores
            target["mention"].append((m * p).sum(-1).sum(-1))
            target["attend"].append((phrase * p).sum(-1).sum(-1))
            target["late"].append((weight * (own * s).sum(-1)).sum(-1))
    cosine = (pooled_visual[ints[:, col["image"]]] * pooled_text[t_idx]).sum(-1)
    union = (pooled_visual[ints[:, col["pair"]]] * pooled_text[t_idx]).sum(-1)
    offset = zscore(cosine, group)
    report = {
        "cell_map_cosine_to_pooled": round(check, 4),
        "global_cosine_ap": group_ap(cosine, group, labels),
        "union_cosine_ap": group_ap(union, group, labels),
        "probes": {},
    }
    positive = labels > 0
    for name in scores:
        bound, swap = torch.cat(scores[name]), torch.cat(swapped[name])
        margin = (bound - swap)[positive]
        report["probes"][name] = {
            "ap": group_ap(bound, group, labels),
            "ap_cosine_plus_0.5z": group_ap(
                offset + 0.5 * zscore(bound, group), group, labels
            ),
            "ap_cosine_plus_1.0z": group_ap(
                offset + zscore(bound, group), group, labels
            ),
            "binding_positive": round(float((margin > 0).float().mean()), 4),
            "binding_margin_all_vs_positive": [
                round(float((bound - swap).mean()), 5),
                round(float(margin.mean()), 5),
            ],
        }
    print(json.dumps(report, indent=1))
    with open(f"{RUN}/native-probe.json", "w") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
