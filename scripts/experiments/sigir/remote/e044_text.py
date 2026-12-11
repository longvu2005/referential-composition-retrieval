"""E044: learned token attribution of the condition sentence to its Subjects.

No rule splits the condition text: the raw final_change ("then retrieve target images
where Subject 1 ... Subject 2 ...") is read as written. The only anchors are the Subject
labels the task defines ("Subject labels establish correspondence between the two text
fields"). Every token is softly assigned to one of the K mentioned Subjects or to a
shared slot, by a learned function of the frozen contextual token states:

    h_i  = frozen SigLIP 2 text states (one plain pass)
    a_k  = mean of h over the tokens of Subject k's label
    l_k(i) = (U h_i) . (V a_k) / sqrt(r) + b[clip(i - first token of label k)]      k = 1..K
    l_0(i) = (U h_i) . s + c                                                          shared
    p(i) = softmax_k l_k(i)        (only the Subjects the sentence mentions)
    vis_k(i) = p_k(i) + p_0(i)

The frozen tower then re-encodes the sentence once per Subject with log vis_k added to
every attention logit (as SGTS), giving the Subject view. With one Subject every token
is its own or shared, so its view is the whole sentence; with two, the Subjects compete
for each token. U, V, s, c and the relative-position table b are learned end to end with
the reranker (and, optionally, from the role-swapped TRAIN context pairs). The shared
slot starts dominant (c = 4), so training starts from whole-sentence views.

E045: the selection sentence follows the dataset schema "Identify Subject N as <description>
and Subject M as <description>", so its attribution is observed: the tokens of "Subject k as
<description k>" belong to Subject k, the template words ("Identify", the joining "and") are
shared. The same attribution model is supervised on these sentences (cross-entropy of p),
then read free-form condition sentences, whose attribution is latent.
"""

import json
import os
import re
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, "/workspace/runs/rcr-context-general-20261207")
import sgts  # noqa: E402

FINAL = "/workspace/runs/rcr-acrr-20261207/inputs/dataset/data/final"
PAIRS = os.environ.get("E044_PAIRS", "/workspace/runs/rcr-sigir-20261208/cf/context_pairs.jsonl")
LENGTH, EOS = sgts.LENGTH, sgts.EOS
LABEL = re.compile(r"\bsubject\s+(\d+)\b", re.IGNORECASE)
REL = 32


SELECT = re.compile(r"Subject\s+(\d+)\s+as\s+(.*?)(?=\s+and\s+Subject\s+\d+\s+as\s+|$)", re.DOTALL)


def selection_spans(text):
    """Character spans (start, end, Subject index) of "Subject k as <description k>"."""
    return [(m.start(), m.end(), int(m.group(1)) - 1) for m in SELECT.finditer(text)]


class Sentences:
    """Token ids, content mask and Subject-label masks of raw sentences (no rewriting)."""

    def __init__(self, tokenizer, sentences, selection=False):
        encoded = tokenizer(sentences, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False)
        n = len(sentences)
        self.ids = torch.zeros(n, LENGTH, dtype=torch.long)
        self.content = torch.zeros(n, LENGTH, dtype=torch.bool)
        self.label = torch.zeros(n, 2, LENGTH, dtype=torch.bool)
        self.target = torch.full((n, LENGTH), -1, dtype=torch.long)  # selection: 0 shared, 1 + k Subject k
        for t, (text, line, offsets) in enumerate(zip(sentences, encoded["input_ids"], encoded["offset_mapping"])):
            line, offsets = line[: LENGTH - 1], offsets[: LENGTH - 1]
            self.ids[t, : len(line)] = torch.tensor(line)
            self.ids[t, len(line)] = EOS
            self.content[t, : len(line)] = True
            for match in LABEL.finditer(text):
                k = int(match.group(1)) - 1
                if k not in (0, 1):
                    continue
                for j, (a, b) in enumerate(offsets):
                    if a < match.end() and b > match.start():
                        self.label[t, k, j] = True
            if selection:
                self.target[t, : len(line)] = 0
                for start, end, k in selection_spans(text):
                    if k not in (0, 1):
                        continue
                    for j, (a, b) in enumerate(offsets):
                        if a < end and b > start:
                            self.target[t, j] = 1 + k


class Static:
    """Frozen tower, tokenizer, raw sentences and tokenized runs: loaded once, shared."""

    def __init__(self, device):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(sgts.MODEL, revision=sgts.REVISION, use_fast=True)
        self.tower = sgts.Tower().to(device)
        self.samples, self.selections = {}, {}
        with open(f"{FINAL}/samples.jsonl") as handle:
            for line in handle:
                row = json.loads(line)
                if not row["sample_id"].startswith("test"):
                    self.samples[row["sample_id"]] = row["final_change"]
                    self.selections[row["sample_id"]] = row["final_desc"]
        self.pairs = {}
        if os.path.exists(PAIRS):
            with open(PAIRS) as handle:
                for line in handle:
                    row = json.loads(line)
                    if row["split"] in ("train", "val") and row["status"] == "verified":
                        self.pairs[row["sample_id"]] = row
        self.data = {}

    def prepare(self, key, sample_ids, device):
        """Tokenized sentences (and role-swapped counterfactuals when available) of a run."""
        text = [self.samples.get(s, "") for s in sample_ids]
        cf = [self.pairs[s]["negative_change"] if s in self.pairs else "" for s in sample_ids]
        main, swap = Sentences(self.tokenizer, text), Sentences(self.tokenizer, cf)
        select = Sentences(self.tokenizer, [self.selections.get(s, "") for s in sample_ids], selection=True)
        self.data[key] = {
            "main": {k: getattr(main, k).to(device) for k in ("ids", "content", "label")},
            "cf": {k: getattr(swap, k).to(device) for k in ("ids", "content", "label")},
            "sel": {k: getattr(select, k).to(device) for k in ("ids", "content", "label", "target")},
            "has_cf": torch.tensor([s in self.pairs for s in sample_ids], device=device),
            "cf_target": [self.pairs[s]["target_image_id"] if s in self.pairs else None for s in sample_ids],
        }



_STATIC = {}


def static(device):
    if "s" not in _STATIC:
        _STATIC["s"] = Static(device)
    return _STATIC["s"]


class TextReader(nn.Module):
    """Learned attribution parameters; the frozen parts live in the shared Static."""

    def __init__(self, device, rank=32):
        super().__init__()
        self.rank = rank
        self.U = nn.Parameter(torch.randn(768, rank) * 0.01)
        self.V = nn.Parameter(torch.randn(768, rank) * 0.01)
        self.s = nn.Parameter(torch.zeros(rank))
        self.c = nn.Parameter(torch.tensor(4.0))
        self.b = nn.Parameter(torch.zeros(2 * REL + 1))
        object.__setattr__(self, "st", static(device))  # not a submodule: no frozen weights in state_dict
        self.device = device

    def ensure(self, key, sample_ids):
        if key not in self.st.data:
            self.st.prepare(key, sample_ids, self.device)

    def attribution(self, ids, content, label, probabilities=False):
        """vis (n, 2, L) of each Subject's view; Subjects not mentioned get all-ones.
        With probabilities=True, the log-probabilities (n, 3, L) over (shared, S1, S2)."""
        with torch.no_grad():
            states = self.st.tower(ids)[1].float()  # (n, L, 768)
        mentioned = label.any(-1)  # (n, 2)
        count = label.float().sum(-1, keepdim=True).clamp_min(1)
        anchor = (label.float() @ states) / count  # (n, 2, 768)
        token = states @ self.U  # (n, L, r)
        logits = torch.einsum("nlr,nkr->nkl", token, anchor @ self.V) / self.rank**0.5
        position = torch.arange(LENGTH, device=ids.device)
        first = torch.where(label, position, LENGTH).amin(-1)  # (n, 2)
        offset = (position[None, None] - first[..., None]).clamp(-REL, REL) + REL
        logits = logits + self.b[offset]
        logits = logits.masked_fill(~mentioned[..., None], float("-inf"))
        shared = (token @ self.s + self.c)[:, None]  # (n, 1, L)
        if probabilities:
            return torch.log_softmax(torch.cat((shared, logits), 1), 1)
        p = torch.softmax(torch.cat((shared, logits), 1), 1)  # (n, 3, L)
        vis = p[:, 1:] + p[:, :1]  # (n, 2, L)
        vis = torch.where(content[:, None], vis, torch.ones_like(vis))  # EOS and padding stay visible
        return torch.where(mentioned[..., None], vis, torch.ones_like(vis))

    def views(self, key, pick, which="main"):
        """(B, 2, 768) Subject views and (B, 768) sentence vectors of the queries ``pick``."""
        d = self.st.data[key][which]
        ids, content, label = d["ids"][pick], d["content"][pick], d["label"][pick]
        n = len(pick)
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            sentence = F.normalize(self.st.tower(ids)[0].float(), dim=-1)
        views = sentence[:, None].repeat(1, 2, 1)
        # With one Subject the softmax is over {shared, Subject 1}, so vis = 1 everywhere and
        # the view equals the sentence exactly (no gradient): only two-Subject sentences are
        # re-encoded. This is the same formula, not a separate branch.
        two = label.any(-1).all(-1)
        if two.any():
            rows = torch.nonzero(two).flatten()
            vis = self.attribution(ids[rows], content[rows], label[rows])
            m = len(rows)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                subject = self.st.tower(ids[rows].repeat_interleave(2, 0), vis.reshape(2 * m, LENGTH))[0]
            views = views.index_put((rows,), F.normalize(subject.float().view(m, 2, -1), dim=-1))
        return views, sentence

    @torch.no_grad()
    def describe(self, key, rows):
        """Token-level attribution of a few sentences: [(token, vis S1, vis S2), ...] each."""
        d = self.st.data[key]["main"]
        rows = torch.as_tensor(rows, device=d["ids"].device)
        vis = self.attribution(d["ids"][rows], d["content"][rows], d["label"][rows])
        out = []
        for k, r in enumerate(rows.tolist()):
            n = int(d["content"][r].sum())
            tokens = self.st.tokenizer.convert_ids_to_tokens(d["ids"][r, :n].tolist())
            out.append([(t, round(float(vis[k, 0, i]), 2), round(float(vis[k, 1, i]), 2)) for i, t in enumerate(tokens)])
        return out

    def selection_loss(self, key, pick):
        """E045: cross-entropy of the attribution on selection sentences (observed attribution)."""
        d = self.st.data[key]["sel"]
        ids, content, label, target = d["ids"][pick], d["content"][pick], d["label"][pick], d["target"][pick]
        logp = self.attribution(ids, content, label, probabilities=True)  # (n, 3, L)
        use = target >= 0
        if not use.any():
            return logp.sum() * 0.0
        picked = logp.gather(1, target.clamp_min(0)[:, None]).squeeze(1)  # (n, L)
        return -(picked * use).sum() / use.sum()
