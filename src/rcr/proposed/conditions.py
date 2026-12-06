"""Public text parsing: Subject selectors, role-ordered conditions and captions.

Every function reads only public query fields (Subject slots, ``final_desc``
and ``final_change``). Identities, cases and reviewed pairs never enter here.
"""

import re
from dataclasses import dataclass

from rcr.common.data import sample_selection_texts
from rcr.dataset.text import CHANGE_PREFIX

# Selector descriptions --------------------------------------------------------

_PLURAL = re.compile(
    r"^(?:(?:a|an|the) )?(?:two|three|four|five|six|seven|eight|several|"
    r"both|pair|couple|group|family|crowd|men|women|boys|girls|children|people)\b"
)
_POSITION = re.compile(
    r"\b(?:(?P<extreme>leftmost|rightmost|far left|far right)|"
    r"(?P<ordinal>first|second|third|fourth|fifth|sixth|last)\s+from\s+(?:the\s+)?"
    r"(?P<direction>left|right)|"
    r"(?:on|at|in)\s+(?:the\s+)?(?P<region>left|right|center|centre|middle)(?!\s+of\b)"
    r"(?!\s+(?:arm|leg|hand|foot|shoulder|knee|eye|ear)\b)|"
    r"(?:in|near)\s+(?:the\s+)?(?P<center>cent(?:er|re)|middle)\s+"
    r"of\s+(?:the\s+)?(?:image|photo|picture|frame))\b"
)
_OTHER_PERSON = re.compile(
    r"\b(?:and|by|with|of|behind|beside|near|holding|hugging|carrying|touching|"
    r"next to|looking at)\s+(?:a|an|the|another|two|three)\s+"
    r"(?:\w+\s+){0,4}(?:man|woman|boy|girl|baby|person|child|people|men|women)\b"
)
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}


def selector_description(text):
    """Return the full and position-free prompts with a (side, ordinal) cue."""
    text = " ".join(text.casefold().split()).rstrip(" ,;.")
    third_party = _OTHER_PERSON.search(text)
    head = text[: third_party.start()] if third_party else text
    match = _POSITION.search(head)
    if not match:
        return (text, text), (0, 0)
    compact = " ".join((text[: match.start()] + " " + text[match.end() :]).split())
    if match["ordinal"]:
        sign = -1 if match["direction"] == "left" else 1
        num = _ORDINALS.get(match["ordinal"], -1)
        cue = (sign if num > 0 else -sign, abs(num))
    elif match["extreme"]:
        cue = (-1 if "left" in match["extreme"] else 1, 1)
    elif match["region"] in ("left", "right"):
        cue = (-1 if match["region"] == "left" else 1, 0)
    else:
        cue = (2, 0)
    return (text, compact or text), cue


def selectors(sample):
    """Parse one or two singular public selectors; None when unsupported."""
    descriptions = sample_selection_texts(sample)
    if not 1 <= len(descriptions) <= 2:
        return None
    if any(not s.strip() or _PLURAL.match(s.strip().casefold()) for s in descriptions):
        return None
    return [selector_description(s) for s in descriptions]


def selector_route(sample):
    """Queries with exactly two singular selectors use the learned selector."""
    parsed = selectors(sample)
    return parsed if parsed is not None and len(parsed) == 2 else None


# Role-ordered conditions --------------------------------------------------------

SCENE = re.compile(r"^\s*then retrieve target images where\s+", re.I)
MENTION = re.compile(r"\b(?:the members of\s+)?subject\s+(\d+)\b")
PREDICATE = re.compile(
    r"^(?:(?:who|which)\s+)?(?:is|was|are|has|have|wears|holds|stands|sits|"
    r"wearing|standing|sitting|holding|touching|carries|can be seen|lies|kneels|"
    r"walks|looks|faces|hugs|kisses|rides|seated|leaning|being|both)\b"
)
TRAILING = re.compile(r"(?:\s*[,;]\s*|\s+)(?:and|while|whereas|with)\s*$")
LEFT_RIGHT = re.compile(
    r"\b(?P<side>left|right)\s+of(?:\s+and\s+(?:touching|next to))?\s+(?:the\s+)?$"
)
REL = {
    "beside": r"(?:next to|beside|alongside|side by side with|close to|near)",
    "front": r"(?:in front of|ahead of)",
    "behind": r"(?:behind|in back of)",
    "above": r"(?:directly above|above|over)",
    "below": r"(?:directly below|below|underneath)",
    "lap": r"on(?: top of)?(?: the lap of)?",
    "embrace": r"(?:hugging|embracing|(?:an|one|his|her) arm around|arms around)",
    "hold": r"(?:holding|carrying|supporting|lifting|picking up)",
    "receive_hold": r"(?:being held|being carried|being lifted|being supported) by",
    "contact": (
        r"(?:touching|holding hands with|shaking hands with|"
        r"high fiving|leaning against)"
    ),
    "look": r"(?:looking at|looking towards?|facing|watching)",
    "interact": r"(?:kissing|feeding|pushing|pulling|following|handing [^,;]+ to)",
}
PATTERNS = tuple(
    (kind, re.compile(rf"\b{rule}\s+(?:the\s+)?$")) for kind, rule in REL.items()
)
POSESSION = re.compile(r"^'s\s+(lap|shoulders?|back|arms?)\b")
POLARITY = re.compile(r"\b(?:not|never|neither|rather than|instead of|without)\b")
ROLE_WORD = re.compile(r"^(?:who|which)\s+")


@dataclass(frozen=True)
class Edge:
    actor: int
    other: int
    kind: str
    sign: int = 0


@dataclass(frozen=True)
class Condition:
    """Clause prompts and positional cues in Subject slot order, plus relations."""

    prompts: tuple[str, str]
    cues: tuple[tuple[int, int], tuple[int, int]]
    edges: tuple[Edge, ...]

    def flipped(self):
        return Condition(
            self.prompts[::-1],
            self.cues[::-1],
            tuple(Edge(1 - e.actor, 1 - e.other, e.kind, e.sign) for e in self.edges),
        )


def edge_at(source, target, between, after):
    if source == target or POLARITY.search(between):
        return None
    direction = LEFT_RIGHT.search(between)
    if direction:
        return Edge(
            source, target, "horizontal", -1 if direction["side"] == "left" else 1
        )
    possessive = POSESSION.match(after)
    for kind, pattern in PATTERNS:
        if pattern.search(between):
            if kind == "lap":
                if possessive and possessive[1].startswith("shoulder"):
                    kind = "shoulder"
                elif not (possessive or "on the lap of" in between):
                    continue
            return Edge(source, target, kind)
    return None


def condition(sample):
    """Parse a two-Subject public condition; None when it has no readable claim."""
    ids = {str(s["subject_id"]): i for i, s in enumerate(sample["subjects"])}
    if len(ids) != 2:
        return None
    claim = " ".join(
        SCENE.sub("", sample["final_change"]).casefold().replace("’", "'").split()
    ).rstrip(" .;!?")
    mentions = list(MENTION.finditer(claim))
    if not mentions or {m[1] for m in mentions} != ids.keys():
        return None
    clauses = ["", ""]
    edges = []
    for i, m in enumerate(mentions):
        slot = ids[m[1]]
        other = mentions[i + 1] if i + 1 < len(mentions) else None
        raw = claim[m.end() : other.start() if other else len(claim)]
        suffix = claim[other.end() :] if other else ""
        relation = edge_at(slot, ids[other[1]], raw, suffix) if other else None
        if relation and relation not in edges:
            edges.append(relation)
        clean = ROLE_WORD.sub("", TRAILING.sub("", raw).strip(" ,;."))
        if PREDICATE.match(clean) and not POLARITY.search(clean):
            if relation or re.search(r"\b(?:of|to|with|towards?|and|by)\s*$", clean):
                # A pair predicate is read on both matched slots.
                prefix = re.split(r"\s*,\s*|\s+and\s+|\s+while\s+", clean, maxsplit=1)
                if len(prefix) == 1 or re.search(
                    r"\b(?:of|to|with|toward|by)\s*$", prefix[0]
                ):
                    continue
                clean = prefix[0]
            clauses[slot] = (clauses[slot] + ", " + clean).strip(" ,")
    prompts, cues = [], []
    for clause in clauses:
        _, cue = selector_description(clause)
        prompts.append("a person " + clause if clause else "")
        cues.append(cue)
    if not any(prompts) and not edges:
        return None
    return Condition(tuple(prompts), tuple(cues), tuple(edges))


# Native caption -------------------------------------------------------------------


def caption_prompt(final_change):
    """D caption prompt: anonymized change sentence as a photo caption."""
    caption = final_change.lower().removeprefix(CHANGE_PREFIX)
    caption = re.sub(r"\bthe members of subject \d+\b", "a group of people", caption)
    caption = re.sub(r"\bsubject 1\b", "a person", caption)
    caption = re.sub(r"\bsubject \d+\b", "another person", caption)
    return "a photo of " + caption


def query_prompts(sample):
    """All native prompts a public query needs, in a deterministic order."""
    texts = [caption_prompt(sample["final_change"])]
    parsed = selector_route(sample)
    if parsed is not None:
        texts.extend(prompt for prompts, _ in parsed for prompt in prompts)
    parsed_condition = condition(sample)
    if parsed_condition is not None:
        texts.extend(prompt for prompt in parsed_condition.prompts if prompt)
    return texts
