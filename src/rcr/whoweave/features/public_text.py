"""Shared anonymization of public condition text for both frozen readouts."""

import re

CAPTION_WRAPPER = "a photo of"
CONDITION_WRAPPER = "a photo where"
MENTION = re.compile(r"\b(?P<group>the members of )?subject (?P<id>\d+)\b")
PREFIX = re.compile(r"^then retrieve target images where(?:\s+|$)")


def condition_body(text: str) -> str:
    """Normalize form before matching mentions in the public change."""
    normalized = " ".join(text.replace("’", "'").split()).casefold()
    return PREFIX.sub("", normalized).rstrip(" .;!?")


def condition_spans(sample: dict) -> tuple[str, list[tuple[int, int, int]]]:
    """Name Subjects by first mention; keep character spans in Subject list order."""
    subjects = sample["subjects"]
    slots = {str(s["subject_id"]): k for k, s in enumerate(subjects)}
    if len(slots) != len(subjects) or not 1 <= len(slots) <= 2:
        raise ValueError("public Subject IDs must be distinct, with one or two slots")
    body = condition_body(sample["final_change"])
    pieces, spans, cursor, size = [], [], 0, 0
    mentioned = []
    for mention in MENTION.finditer(body):
        before = body[cursor : mention.start()]
        pieces.append(before)
        size += len(before)
        subject_id = mention["id"]
        if subject_id not in slots:
            raise ValueError(f"public condition mentions unknown Subject {subject_id}")
        if subject_id not in mentioned:
            mentioned.append(subject_id)
        phrase = (
            "a group of people"
            if mention["group"]
            else ("a person" if subject_id == mentioned[0] else "another person")
        )
        spans.append((size, size + len(phrase), slots[subject_id]))
        pieces.append(phrase)
        size += len(phrase)
        cursor = mention.end()
    pieces.append(body[cursor:])
    return "".join(pieces), spans


def canonical_condition(sample: dict) -> str:
    """Public retrieval wording independently of predicted membership."""
    return condition_spans(sample)[0]


def condition_prompt(sample: dict) -> str | None:
    """An empty body has no sentence row. Nonempty text needs no explicit mention."""
    body = canonical_condition(sample)
    return f"{CONDITION_WRAPPER} {body}" if body else None
