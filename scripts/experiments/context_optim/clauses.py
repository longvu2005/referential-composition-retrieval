"""Role clauses read by the Context Reasoner from the public change sentence.

The production condition parser keeps a Subject's clause only when a predicate
directly follows its mention. Relational captions often carry the actor's state
after the second mention ("Subject 1 sits to the right of Subject 2 and gestures
while holding a microphone"), so those clauses are dropped and the A4 appearance
term has nothing to compare. This parser:

* marks each mention as a grammatical subject (sentence start, or a clause
  boundary followed by a verb) or an object;
* gives text after an object mention back to the governing subject, except a
  relative clause ("who/which/that ..."), which belongs to the object;
* replaces object mentions inside a clause with "another person";
* removes pure spatial relation phrases (geometry reads them) and collects
  trailing prepositional scene phrases as a separate scene text.

Only public text is read. The production parser stays unchanged for the frozen
selector, assignment and A4 cues; these prompts feed the context term only.
"""

import re
from dataclasses import dataclass

from rcr.proposed.conditions import MENTION, SCENE

AUX = r"(?:is|are|was|were|has|have|had|does|do|did|can|could|will|would|appears|seems)"
BOUNDARY_END = re.compile(
    r"(?:^|[,;]|\b(?:and|while|whilst|as|whereas|when|but|then|so))\s*$"
)
BOUNDARY_TRIM = re.compile(
    r"(?:\s*[,;]\s*|\s+)(?:and|while|whilst|as|whereas|when|but|then|so)?\s*$"
)
NOT_VERB = {
    "his",
    "hers",
    "its",
    "this",
    "as",
    "plus",
    "across",
    "towards",
    "upwards",
    "always",
    "perhaps",
    "sometimes",
    "us",
    "pants",
    "glasses",
    "jeans",
    "shorts",
}
RELATIVE = re.compile(r"^\s*,?\s*(?:who|which|that)\s+")
SPATIAL = re.compile(
    r"\s*\b(?:(?:directly|immediately|right|just|slightly|two spots|one spot)\s+)?"
    r"(?:to|on|at)\s+the\s+(?:left|right)(?:\s+side)?\s+of\s+"
    r"(?:and\s+\w+\s+)?another person\b(?!')"
    r"|\s*\b(?:next to|beside|alongside|near|close to|behind|in front of|"
    r"ahead of|in back of)"
    r"\s+another person\b(?!')"
)
SIDE_ONLY = re.compile(
    r"\s*\b(?:on|at|to)\s+the\s+(?:far\s+)?(?:left|right)(?:\s+side)?\b(?!\s+of)"
)
SCENE_PHRASE = re.compile(
    r"\b(?:on|in|at|outside|inside|during|near|under|beneath|along|across|through|"
    r"around|among|amid|against|beside|next to|in front of|on top of|by)\s+"
    r"(?:a|an|the|some|their|its)\s+"
    r"(?![^,]*\b(?:another person|wearing|holding|hands?|shirt|dress|jacket|coat|"
    r"suit|hat|tie|glasses|pants|jeans|skirt|shorts|sweater|hoodie|uniform|"
    r"costume|head|arms?|lap|shoulders?)\b)"
    r"[^,]*?(?=\s+and\s+\w+ing\b|$)"
)
PIECE_SPLIT = re.compile(
    r"\s*[,;]\s*(?:and\s+|while\s+|as\s+)?|\s+while\s+|\s+whilst\s+|\s+as\s+"
)
PAIR_SCOPE = re.compile(
    r"\b(?:between|each other|one another|both|them|they|together)\b"
)
THIRD_PARTY = re.compile(
    r"^(?:with\s+)?(?:a|an|another|two|three|four|several|other|some)\s+(?:[\w-]+\s+){0,4}"
    r"(?:man|woman|boy|girl|baby|person|child|kid|people|men|women|children|couple|group|crowd|lady|guy)\b"
)
LOOK_ONLY = re.compile(
    r"\b(?:looking|gazing|staring|glancing|facing|watching|turned|turning)\b(?:\s+\w+){0,2}?"
    r"(?:\s+(?:at|towards?|to))?\s+another person\b"
)
GAPPED_SIDE = re.compile(
    r"^\s*(?:is\s+)?(?:on|to|at)\s+the\s+(?:far\s+)?(?:left|right)\b"
)
VERSION = 2
NEGATION_TAIL = re.compile(
    r"\b(?:not|never|neither|rather than|instead of|without)\b.*$"
)
EMPTY = re.compile(rf"(?:{AUX}|now|also|being|both)?")


@dataclass(frozen=True)
class RoleClauses:
    prompts: tuple[str, str]
    scene: str
    raw: tuple[str, str]


def normalize(final_change):
    text = SCENE.sub("", final_change).casefold().replace("’", "'")
    return " ".join(text.split()).rstrip(" .;!?")


def starts_with_verb(after):
    words = re.findall(r"[a-z']+", after)
    if not words:
        return False
    first = words[0]
    if first in ("now", "also", "still", "then", "again") and len(words) > 1:
        first = words[1]
    if re.fullmatch(AUX, first):
        return True
    return (
        first.endswith("s")
        and not first.endswith("ss")
        and first not in NOT_VERB
        and len(first) > 2
    )


def clean_piece(piece):
    piece = SPATIAL.sub("", piece)
    piece = SIDE_ONLY.sub("", piece)
    piece = re.sub(rf"\b{AUX}\s+and\s+(?={AUX}\b)", "", piece)
    piece = re.sub(rf"\s+{AUX}$", "", piece)
    piece = re.sub(r"\s+", " ", piece).strip(" ,;.")
    piece = re.sub(r"^(?:and|while|whilst|as|with)\s+", "", piece)
    piece = re.sub(r"\s+(?:and|while|as|with|of|to|by)$", "", piece)
    return piece.strip(" ,;.")


def person_scope_violation(piece):
    """Text a single person's crop cannot verify: pair scope, a third party, gaze."""
    return bool(
        PAIR_SCOPE.search(piece)
        or THIRD_PARTY.match(piece)
        or LOOK_ONLY.search(piece)
        or piece.startswith("another person")
    )


def pieces_and_scenes(text, keep_scene):
    pieces, scenes = [], []
    for piece in PIECE_SPLIT.split(text):
        piece = clean_piece(piece or "")
        if not piece:
            continue
        match = SCENE_PHRASE.search(piece)
        if match:
            scenes.append(match.group(0).strip())
            if not keep_scene:
                piece = clean_piece(piece[: match.start()])
        if not piece or EMPTY.fullmatch(piece) or person_scope_violation(piece):
            continue
        pieces.append(piece)
    return pieces, scenes


def role_clauses(public, keep_scene=True):
    """Per-slot clause prompts and a scene text; None without two named Subjects."""
    ids = {str(s["subject_id"]): i for i, s in enumerate(public["subjects"])}
    if len(ids) != 2:
        return None
    claim = normalize(public["final_change"])
    mentions = list(MENTION.finditer(claim))
    if not mentions or not {m[1] for m in mentions} <= ids.keys():
        return None
    spans = []
    for k, m in enumerate(mentions):
        end = mentions[k + 1].start() if k + 1 < len(mentions) else len(claim)
        spans.append(claim[m.end() : end])
    roles = []
    previous = 0
    for k, m in enumerate(mentions):
        before = claim[previous : m.start()]
        boundary = bool(BOUNDARY_END.search(before))
        subject = (
            (k == 0 and not before.strip())
            or (
                boundary
                and starts_with_verb(spans[k])
                and not spans[k].startswith("'s")
            )
            or (boundary and bool(GAPPED_SIDE.match(spans[k])))
        )
        roles.append(subject)
        previous = m.end()
    texts = {0: [], 1: []}
    owner, buffer = None, []

    def flush():
        if owner is not None and buffer:
            texts[owner].append(" ".join(buffer))
        buffer.clear()

    for k, m in enumerate(mentions):
        slot = ids[m[1]]
        after = spans[k]
        if k + 1 < len(mentions) and roles[k + 1]:
            after = BOUNDARY_TRIM.sub("", after)
        if roles[k]:
            flush()
            owner = slot
            buffer.append(after)
            continue
        relative = RELATIVE.match(after)
        if relative:
            buffer.append("another person")
            flush()
            owner = slot
            buffer.append(after[relative.end() :])
            continue
        buffer.append("another person" + after)
    flush()
    prompts, raw, scenes = [], [], []
    for slot in (0, 1):
        joined = ", ".join(" ".join(t.split()) for t in texts[slot] if t.strip())
        raw.append(joined)
        joined = NEGATION_TAIL.sub("", joined)
        pieces, found = pieces_and_scenes(joined, keep_scene)
        scenes.extend(found)
        prompts.append("a person " + ", ".join(pieces) if pieces else "")
    return RoleClauses(tuple(prompts), "; ".join(dict.fromkeys(scenes)), tuple(raw))
