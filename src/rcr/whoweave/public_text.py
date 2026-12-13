"""Public condition text; no membership or evaluator labels influence language."""

import re

MENTION = re.compile(r"\b(?:the members of\s+)?subject\s+(\d+)\b", re.I)
PREFIX = re.compile(r"^then retrieve target images where\s+", re.I)


def condition_body(text):
    """Canonical whitespace, case, apostrophe and retrieval-prefix normalization."""
    return PREFIX.sub("", " ".join(text.replace("’", "'").split()).casefold()).rstrip(
        " .;!?"
    )


def anonymize_condition(text, *, subject_slots=None, prefix="a photo of "):
    """Preserve plurality explicitly stated in public mentions, even with zero members.

    Missing mentions retain a sentence view. Unknown IDs or duplicate slot IDs are
    malformed public inputs and raise; no labels are consulted to repair them.
    """
    body = condition_body(text)
    if not body:
        return None
    result, spans, pos = prefix, [], 0
    for m in MENTION.finditer(body):
        if subject_slots is not None and m[1] not in subject_slots:
            raise ValueError(f"public condition mentions unknown Subject {m[1]}")
        result += body[pos : m.start()]
        start = len(result)
        plural = m[0].casefold().startswith("the members of")
        result += (
            "a group of people"
            if plural
            else (
                "a person"
                if subject_slots is not None or m[1] == "1"
                else "another person"
            )
        )
        if subject_slots is not None:
            spans.append([start, len(result), subject_slots[m[1]]])
        pos = m.end()
    result += body[pos:]
    return {"text": result, "spans": spans}


def condition_plan(sample):
    subjects = sample["subjects"]
    slots = {str(s["subject_id"]): i for i, s in enumerate(subjects)}
    if len(slots) != len(subjects) or not 1 <= len(slots) <= 2:
        raise ValueError("public Subject IDs must be distinct, with one or two slots")
    return anonymize_condition(
        sample["final_change"], subject_slots=slots, prefix="a photo where "
    )
