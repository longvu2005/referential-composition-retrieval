"""Anonymous condition text and ordered, public Subject pointers."""

import re


_SUBJECT_ID = re.compile(r"(\bsubject\s+)(\d+)\b", re.IGNORECASE)
_MENTION = re.compile(
    r"\b(?:(?P<group>(?:the\s+)?members\s+of\s+)|(?:the\s+))?"
    r"subject\s+(?P<id>\d+)\b"
)
_PLURAL_AUXILIARY = re.compile(r"\s+(?:are|were|have|do|their|themselves)\b")


def canonical_subject_ids(sample):
    """Restore the archive's one-based numbering from the public slot order."""
    ids = {
        int(subject["subject_id"]): slot
        for slot, subject in enumerate(sample["subjects"], 1)
    }
    if not ids or len(ids) != len(sample["subjects"]):
        raise ValueError("query must have unique Subject IDs")

    def replace(match):
        return match[1] + str(ids[int(match[2])])

    return {
        **sample,
        **{
            key: _SUBJECT_ID.sub(replace, sample[key])
            for key in ("final_desc", "final_change", "final_instruction")
            if key in sample
        },
        "subjects": [{"subject_id": slot} for slot in ids.values()],
    }


def condition_pointers(sample):
    """Return the anonymous condition and (slot, start, end) for each mention."""
    ids = [int(subject["subject_id"]) for subject in sample["subjects"]]
    slots = {sid: slot for slot, sid in enumerate(ids)}
    if len(slots) != len(ids) or not slots:
        raise ValueError("query must have unique Subject IDs")
    text = sample["final_change"].casefold()
    mentions, parts = [], []
    position = length = 0
    for match in _MENTION.finditer(text):
        sid = int(match["id"])
        if sid not in slots:
            raise ValueError(f"{sample['sample_id']}: unknown Subject {sid} in condition")
        plural = match["group"] or _PLURAL_AUXILIARY.match(text, match.end())
        marker = "the people" if plural else "the person"
        prefix = text[position : match.start()]
        length += len(prefix)
        parts.extend((prefix, marker))
        mentions.append((slots[sid], length, length + len(marker)))
        length += len(marker)
        position = match.end()
    if {slot for slot, _, _ in mentions} != set(slots.values()):
        raise ValueError(f"{sample['sample_id']}: condition must mention every Subject")
    return "".join(parts) + text[position:], mentions
