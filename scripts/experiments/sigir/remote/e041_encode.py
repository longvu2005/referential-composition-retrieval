"""E041: one SGTS operator for every Subject of every query (no fallback branch).

encode_views.py replaced the Subject views of sentences that do not mention both Subjects
by the whole-sentence vector, so INDIVIDUAL and GROUP queries never used SGTS, and their
sentences carried no mention spans (with a "a person" / "a group of people" wording chosen
from the number of grounded people). Here every query's condition clause is anonymized by
one rule ("Subject k" -> "a person", span marked for Subject k), and the same frozen SGTS
ownership produces the view of each mentioned Subject. Slot 2 stays the whole sentence.
A Subject that is not mentioned keeps a view computed with no own mention; no reference
person ever reads it.

E041d: mode "rule" replaces the learned position ownership by the parameter-free rule of
sgts.py (a token belongs to the last Subject mentioned before it; words before the first
mention are shared). The learned weights put -4.27 on "no mention follows", which hides
the whole clause of the last-mentioned Subject from its own view.

Option "noand" (user, 2026-12-09): the word "and" right before another Subject's mention
(the end of the previous Subject's clause) is hidden from the previous Subject's view; the
whole-sentence vector keeps it. One-Subject sentences are unaffected.
Option "k1sentence": the view of a Subject in a one-Subject sentence is the sentence vector.

Usage: RCR_RUN=<dir with plan/texts.json> python e041_encode.py <ownership.json> <out.pt> [cpu|gpu] [position|rule] [options,...]
"""

import json
import sys

import torch

sys.path.insert(0, "/workspace/runs/rcr-context-general-20261207")
import sgts  # noqa: E402


def main():
    if len(sys.argv) > 3 and sys.argv[3] == "cpu":
        sgts.DEV = "cpu"
    mode = sys.argv[4] if len(sys.argv) > 4 else "position"
    options = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else set()
    weights = json.load(open(sys.argv[1]))["w"]
    texts = sgts.Texts()
    ownership = sgts.Ownership("position").to(sgts.DEV)
    with torch.no_grad():
        ownership.w.copy_(torch.tensor(weights))
    tower = sgts.Tower().to(sgts.DEV)
    out = torch.zeros(len(texts.ids), 3, 768, dtype=torch.float16)
    hidden = 0
    if "noand" in options:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(sgts.MODEL, revision=sgts.REVISION)
        and_id = tokenizer.convert_tokens_to_ids("\u2581and")
        assert and_id != tokenizer.unk_token_id
    with torch.no_grad():
        for start in range(0, len(texts.ids), 64):
            index = torch.arange(start, min(start + 64, len(texts.ids)))
            ids, vis = sgts.visibility_for(texts, ownership, tower, index, mode)
            if "noand" in options:
                mention = texts.mention[index].to(ids.device)  # (n, 2, L)
                starts = mention & ~torch.nn.functional.pad(mention, (1, 0))[..., :-1]
                before = torch.nn.functional.pad(starts, (0, 1))[..., 1:]  # token just before a mention start
                for k in (0, 1):  # an "and" before Subject k's mention leaves the other Subject's view
                    drop = before[:, k] & (ids == and_id)
                    vis[:, 1 - k] = torch.where(drop, torch.zeros_like(vis[:, 1 - k]), vis[:, 1 - k])
                    hidden += int(drop.sum())
            n = len(index)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=sgts.DEV == "cuda"):
                subject = tower(ids.repeat_interleave(2, 0), vis.reshape(2 * n, sgts.LENGTH))[0]
                full = tower(ids)[0]
            vectors = torch.cat((subject.float().view(n, 2, -1), full.float()[:, None]), 1)
            out[index] = vectors.cpu().half()
    mentioned = texts.mention.any(-1)  # (T, 2)
    if "k1sentence" in options:
        one = mentioned[:, 0] & ~mentioned[:, 1]
        out[one, 0] = out[one, 2]
        out[one, 1] = out[one, 2]
    print("hidden 'and' tokens:", hidden, "| options", sorted(options), flush=True)
    torch.save({"vectors": out, "mentioned": mentioned, "keys": texts.keys, "ownership": weights, "mode": mode, "options": sorted(options)}, sys.argv[2])
    print(f"encoded {len(out)} texts; Subject 1 mentioned {int(mentioned[:, 0].sum())}, Subject 2 {int(mentioned[:, 1].sum())}")


if __name__ == "__main__":
    main()
