"""Short canonical relation phrases from public text (SigLIP-friendly) with neutral contrasts."""

import re

from rcr.proposed.conditions import condition

KIND_PHRASES = {
    "embrace": "two people hugging each other",
    "hold": "a person holding another person in their arms",
    "receive_hold": "a person being held by another person",
    "lap": "a person sitting on another person's lap",
    "shoulder": "a person with an arm around another person's shoulders",
    "kiss": "two people kissing",
    "handshake": "two people shaking hands",
    "hands": "two people holding hands",
    "look": "two people looking at each other",
    "photograph": "a person taking a photo of another person",
    "carry_back": "a person carrying another person on their back",
    "front": "a person standing in front of another person",
    "behind": "a person standing behind another person",
    "feed": "a person feeding another person",
    "talk": "two people talking to each other",
    "dance": "two people dancing together",
    "sit": "two people sitting together",
}
TEXT_RULES = (
    ("kiss", r"\bkiss"),
    ("handshake", r"shak\w* hands|handshake"),
    ("hands", r"holding hands|hand in hand|holding (?:the )?hand of|holds? (?:the )?hand"),
    ("shoulder", r"arms? (?:wrapped )?around [\w' ]{0,25}(?:shoulder|neck|waist|back)|arm around|hand on [\w' ]{0,20}shoulder"),
    ("embrace", r"\bhug|embrac|cuddl"),
    ("lap", r"\blap\b|sitting on (?:subject|him|her)"),
    ("carry_back", r"piggyback|on (?:subject \d's|his|her) back|on (?:subject \d's|his|her) shoulders"),
    ("hold", r"(?:holding|carrying|lifting|cradling) (?:subject|him|her)\b|in (?:his|her) arms|from behind"),
    ("photograph", r"photo|picture|camera"),
    ("feed", r"\bfeed"),
    ("look", r"looking (?:at|toward|towards|down at|up at)|facing|gazing|watching"),
    ("talk", r"talking|speaking|chatting|conversation"),
    ("dance", r"\bdanc"),
    ("behind", r"\bbehind\b"),
    ("front", r"in front of"),
    ("sit", r"\bsitting|seated\b"),
)
NEUTRAL = "two people standing next to each other"


def phrases(public):
    """All matched canonical phrases in public-text order of priority."""
    text = public["final_change"].casefold().replace("’", "'")
    found = [kind for kind, rule in TEXT_RULES if re.search(rule, text)]
    parsed = condition(public)
    if parsed:
        for edge in parsed.edges:
            if edge.kind in KIND_PHRASES and edge.kind not in found:
                found.append(edge.kind)
    return [KIND_PHRASES[k] for k in dict.fromkeys(found)]
