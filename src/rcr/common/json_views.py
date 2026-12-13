"""Project public JSON values without deserializing skipped annotation values.

The combined source files remain immutable. Scanning bytes/JSON delimiters is
not annotation decoding: only selected value spans reach ``json.loads``.
"""

import json


def value_end(text, start):
    """Locate a value structurally, treating string contents as opaque bytes."""
    stack, quoted, escaped = [], False, False
    for i in range(start, len(text)):
        c = text[i]
        if quoted:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                quoted = False
            continue
        if c == '"':
            quoted = True
        elif c in "[{":
            stack.append(c)
        elif c in "]}":
            if not stack:
                return i
            if stack.pop() != {"}": "{", "]": "["}[c]:
                raise ValueError("unbalanced JSON value")
        elif c == "," and not stack:
            return i
    if stack or quoted:
        raise ValueError("unterminated JSON value")
    return len(text)


def object_spans(text):
    """Return member spans; decode member names, never their values."""
    decoder = json.JSONDecoder()
    i, spans = 0, {}
    while i < len(text) and text[i].isspace():
        i += 1
    if text[i : i + 1] != "{":
        raise ValueError("expected JSON object")
    i += 1
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if text[i : i + 1] == "}":
            if text[i + 1 :].strip():
                raise ValueError("trailing JSON content")
            return spans
        key, i = decoder.raw_decode(text, i)
        if not isinstance(key, str) or key in spans:
            raise ValueError("duplicate or invalid JSON key")
        while i < len(text) and text[i].isspace():
            i += 1
        if text[i : i + 1] != ":":
            raise ValueError("expected JSON colon")
        i += 1
        while i < len(text) and text[i].isspace():
            i += 1
        end = value_end(text, i)
        spans[key] = text[i:end].strip()
        i = end
        if text[i : i + 1] == ",":
            i += 1
        elif text[i : i + 1] != "}":
            raise ValueError("expected JSON object delimiter")


def project_object(text, fields):
    spans = object_spans(text)
    out = {key: json.loads(spans[key]) for key in fields if key in spans}
    return out


def public_sample(text):
    fields = (
        "sample_id",
        "query_image_id",
        "final_desc",
        "final_change",
        "final_instruction",
    )
    row = project_object(text, fields)
    subjects = object_spans(text)["subjects"].strip()
    if not subjects.startswith("[") or not subjects.endswith("]"):
        raise ValueError("subjects must be a JSON list")
    i, row["subjects"] = 1, []
    while i < len(subjects) - 1:
        while subjects[i].isspace():
            i += 1
        if subjects[i] == "]":
            break
        end = value_end(subjects, i)
        row["subjects"].append(project_object(subjects[i:end], ("subject_id",)))
        i = end + (subjects[end : end + 1] == ",")
    return row


def selected_jsonl(path, key, wanted, *, project=None):
    """Decode only requested records; optionally project each selected record."""
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            identity = project_object(line, (key,))[key]
            if wanted is None or identity in wanted:
                rows.append(json.loads(line) if project is None else project(line))
    return rows
