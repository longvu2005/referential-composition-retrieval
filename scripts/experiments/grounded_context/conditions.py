"""Extract public, role-ordered conditions and directly observable relations."""

import re
from dataclasses import dataclass

from selector_model import selector_description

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
EDGE_TYPES = (
    "beside",
    "front",
    "behind",
    "above",
    "below",
    "lap",
    "shoulder",
    "embrace",
    "hold",
    "receive_hold",
    "contact",
    "look",
    "interact",
)


@dataclass(frozen=True)
class Edge:
    actor: int
    other: int
    kind: str
    sign: int = 0


@dataclass(frozen=True)
class Condition:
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
                # A pair predicate is read on both matched slots below.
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
