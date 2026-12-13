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


def canonical_condition(sample: dict) -> str:
    """Apply the original retrieval wording independently of predicted membership."""
    subjects = sample["subjects"]
    ids = {str(s["subject_id"]) for s in subjects}
    if len(ids) != len(subjects) or not 1 <= len(ids) <= 2:
        raise ValueError("public Subject IDs must be distinct, with one or two slots")

    def anonymize(mention: re.Match) -> str:
        subject_id = mention["id"]
        if subject_id not in ids:
            raise ValueError(f"public condition mentions unknown Subject {subject_id}")
        if mention["group"]:
            return "a group of people"
        return "a person" if subject_id == "1" else "another person"

    return MENTION.sub(anonymize, condition_body(sample["final_change"]))


def condition_prompt(sample: dict) -> str | None:
    """An empty body has no sentence row. Nonempty text needs no explicit mention."""
    body = canonical_condition(sample)
    return f"{CONDITION_WRAPPER} {body}" if body else None
