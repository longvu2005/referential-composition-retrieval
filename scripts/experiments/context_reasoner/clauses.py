"""Read independently stated actions that a single pooled clause can dilute."""

import argparse
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch

from rcr.common.data import inference_sample, load_rcr_data
from rcr.common.io import write_json
from rcr.common.runtime import configure_determinism, numerical_runtime
from rcr.proposed.conditions import MENTION, POLARITY, SCENE, condition, edge_at
from rcr.proposed.nn.encoders import encode_native_text
from scripts.experiments.context_reasoner.diagnose import load_artifact

VERB = (
    r"(?:is|are|has|have|wearing|holding|standing|sitting|facing|looking|"
    r"touching|placing|leaning|kneeling|carrying|raising|smiling|walking|"
    r"gesturing|petting|speaking|playing|posing|reading|drinking|eating)"
)
CONJUNCTION = re.compile(rf"\s*(?:,\s*(?:and\s+)?|\s+(?:and|while)\s+)(?={VERB}\b)")
CONTINUATION = re.compile(rf"^(?:while|and)\s+({VERB}\b.*)")


def atoms(sample):
    """Conservatively split unary conjunctions and explicit actor continuations."""
    baseline = condition(sample)
    if baseline is None:
        return ()
    clauses = [
        CONJUNCTION.split(prompt.removeprefix("a person ")) if prompt else []
        for prompt in baseline.prompts
    ]
    changed = any(len(group) > 1 for group in clauses)
    claim = " ".join(
        SCENE.sub("", sample["final_change"]).casefold().replace("’", "'").split()
    ).strip(" .;!?")
    matches = list(MENTION.finditer(claim))
    ids = {str(s["subject_id"]): i for i, s in enumerate(sample["subjects"])}
    for j, (first, other) in enumerate(zip(matches[:-1], matches[1:], strict=True)):
        source, dest = ids[first[1]], ids[other[1]]
        prefix = claim[first.end() : other.start()]
        end = matches[j + 2].start() if j + 2 < len(matches) else len(claim)
        suffix = claim[other.end() : end].strip(" ,;.")
        if edge_at(source, dest, prefix, suffix) is None or POLARITY.search(suffix):
            continue
        if match := CONTINUATION.fullmatch(suffix):
            clauses[source].extend(CONJUNCTION.split(match[1]))
            changed = True
    if not changed:
        return ()
    return tuple(
        tuple(
            dict.fromkeys(
                "a person " + c.strip(" ,;.") for c in group if c.strip(" ,;.")
            )
        )
        for group in clauses
    )


def request(args):
    data = load_rcr_data(args.final_dir)
    texts = set()
    counts = {}
    for name, path in args.baseline:
        output, _, samples = load_artifact(path, data)
        complete = output["complete_support"] & output["confidence"].gt(0)
        counts[name] = 0
        for row, on in zip(samples, complete.any(1).tolist(), strict=True):
            groups = atoms(inference_sample(row)) if on else ()
            if groups:
                counts[name] += 1
                texts.update(text for group in groups for text in group)
    audit = json.loads(args.supervision.read_text())
    for row in audit["dev_examples"]:
        for side in ("positive", "negative"):
            texts.update(text for group in atoms(row[side]) for text in group)
    write_json(args.output, {"texts": sorted(texts), "queries": counts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    local = sub.add_parser("request")
    for key in ("final-dir", "supervision", "output"):
        local.add_argument(f"--{key}", type=Path, required=True)
    local.add_argument("--baseline", nargs=2, action="append", required=True)
    sub.add_parser("encode")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "request":
        request(args)
        return
    configure_determinism()
    device = torch.device("cuda")
    texts = json.load(sys.stdin)["texts"]
    with redirect_stdout(sys.stderr):
        vectors = encode_native_text(texts, device)
    torch.save(
        {
            "texts": texts,
            "vectors": vectors,
            "runtime": numerical_runtime(device),
        },
        sys.stdout.buffer,
    )


if __name__ == "__main__":
    main()
