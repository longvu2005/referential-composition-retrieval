"""Read explicit left/right constraints involving people outside the Subject set."""

import re

import torch
from conditions import MENTION, POLARITY, SCENE, TRAILING

PEOPLE = (
    r"man|woman|boy|girl|child|person|baby|toddler|adult|player|"
    r"gentleman|lady|presenter|speaker|officer"
)
ANCHOR = re.compile(
    r"\b(?P<side>left|right)(?:\s+side)?\s+of\s+"
    rf"(?P<noun_phrase>(?:(?:a|an|the|another)\s+)?(?:\w+\s+){{0,4}}?"
    rf"(?P<noun>{PEOPLE})\b.*)$"
)
TRIM = re.compile(r"[,;]|\b(?:and|while)\s+(?:is|are|was|both|the other)\b")
DEFINITE = re.compile(r"^(?:the|same)\b")
SAME = re.compile(r"\bsame\b")


def anchors(sample):
    slots = {str(row["subject_id"]): i for i, row in enumerate(sample["subjects"])}
    if len(slots) != 2:
        return []
    text = " ".join(SCENE.sub("", sample["final_change"]).casefold().split()).rstrip(
        " .!?"
    )
    mentions = list(MENTION.finditer(text))
    groups = []
    for i, mention in enumerate(mentions):
        end = mentions[i + 1].start() if i + 1 < len(mentions) else len(text)
        clause = TRAILING.sub("", text[mention.end() : end]).strip(" ,;")
        match = ANCHOR.search(clause)
        if match is None or POLARITY.search(clause[: match.end("noun")]):
            continue
        description = TRIM.split(match["noun_phrase"], maxsplit=1)[0].strip()
        noun = match["noun"]
        sign = -1 if match["side"] == "left" else 1
        constraint = (slots[mention[1]], sign)
        entry = None
        if SAME.search(clause[match.start("noun_phrase") : match.end("noun")]):
            candidates = [g for g in groups if g["noun"] == noun]
            if len(candidates) != 1:
                continue
            entry = candidates[0]
        elif DEFINITE.match(description):
            entry = next((g for g in groups if g["text"] == description), None)
        if entry is None:
            entry = {"text": description, "noun": noun, "constraints": []}
            groups.append(entry)
        entry["constraints"].append(constraint)
    return groups


def anchor_scores(visuals, images, assigned, specs, text, settings):
    """Marginalize over the same candidate anchor for each related clause."""
    number = visuals.offsets.diff()[images]
    width = int(number.max())
    slots = torch.arange(width)
    positions = (visuals.offsets[images, None] + slots).clamp_max(len(visuals.body) - 1)
    valid = (slots[None] < number[:, None]) & ~slots[None, :, None].eq(
        assigned[:, None]
    ).any(-1)
    all_pos = visuals.geometry[positions, 6]
    role_pos = visuals.geometry[visuals.offsets[images, None] + assigned, 6]
    head_exists = visuals.geometry[positions, 8].bool()
    body, head = visuals.body[positions], visuals.head[positions]
    results = []
    for spec in specs:
        language = text[spec["text"]]
        body_cos = body @ language
        head_cos = torch.where(head_exists, head @ language, body_cos)
        mixture = (1 - settings["head_weight"]) * body_cos + settings[
            "head_weight"
        ] * head_cos
        alternatives = (mixture - settings["unknown_cosine"]) / settings[
            "cosine_temperature"
        ]
        alternatives = alternatives.masked_fill(~valid, -torch.inf)
        posterior = torch.cat((alternatives, torch.zeros_like(alternatives[:, :1])), -1)
        posterior = posterior.softmax(-1)[:, :-1]
        evidence = [
            (
                (role_pos[:, role, None] - all_pos)
                * sign
                / settings["position_softness"]
            ).tanh()
            for role, sign in spec["constraints"]
        ]
        feasible = torch.stack(evidence).amin(0)
        results.append((posterior * feasible).sum(-1))
    return torch.stack(results).mean(0)
