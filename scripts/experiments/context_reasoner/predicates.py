"""Conservative public-text templates for role-conditioned SigLIP evidence."""

import re
from dataclasses import dataclass

from rcr.proposed.conditions import MENTION, POLARITY, SCENE


@dataclass(frozen=True)
class Predicate:
    actor: int
    other: int
    kind: str
    actor_prompt: str
    other_prompt: str
    scene_prompt: str
    directed: bool = True


TRANSFER = re.compile(
    r"\b(?:giving|gives|handing|hands|passing|passes|offering|offers|"
    r"receiving|receives|accepting|accepts)\s+(.{1,65}?)\s+(to|from)(?:\s+the)?\s*$"
)
DIRECT_TRANSFER = re.compile(
    r"\b(?:giving|gives|handing|hands|passing|passes|offering|offers)\s*$"
)
OBJECT = re.compile(
    r"^\s+((?:a|an|the|some)\s+[^,;]{1,42}?)(?:\s+(?:while|and|as)\b|[,;]|$)"
)
RULES = (
    (
        "photograph",
        r"(?:taking (?:a photo|photos|pictures|a picture) of"
        r"|photographing|photographs)",
        "taking a photo with a camera",
        "posing for a photo",
        "one person photographing another person",
    ),
    (
        "help",
        r"(?:helping|helps|assisting|assists|guiding|guides)",
        "helping another person",
        "being helped by another person",
        "one person helping another person",
    ),
    (
        "look",
        r"(?:looking(?: up| down| over)? (?:at|towards?)"
        r"|looks(?: up| down)? at|watching|watches|gazing at)",
        "looking at another person",
        "",
        "one person looking at another person",
    ),
    (
        "push",
        r"(?:pushing|pushes|shoving|shoves)",
        "pushing another person",
        "being pushed by another person",
        "one person pushing another person",
    ),
    (
        "pull",
        r"(?:pulling|pulls|tugging|tugs|dragging|drags)",
        "pulling another person",
        "being pulled by another person",
        "one person pulling another person",
    ),
    (
        "feed",
        r"(?:feeding|feeds|spoon feeding)",
        "feeding another person",
        "being fed by another person",
        "one person feeding another person",
    ),
    (
        "carry",
        r"(?:holding|holds|carrying|carries|lifting|lifts"
        r"|supporting|supports|picking up)",
        "holding a person in their arms",
        "being held in another person's arms",
        "one person holding another person",
    ),
    (
        "embrace",
        r"(?:hugging|hugs|embracing|embraces|wrapping (?:an|one) arm around"
        r"|his arm around|her arm around)",
        "hugging another person",
        "being hugged by another person",
        "two people hugging",
    ),
    (
        "speak",
        r"(?:speaking to|talking to|addressing|addresses)",
        "speaking to another person",
        "listening to another person",
        "one person talking to another person",
    ),
)
PATTERNS = tuple(
    (kind, re.compile(rf"\b{pattern}(?:\s+the)?\s*$"), actor, other, scene)
    for kind, pattern, actor, other, scene in RULES
)
CONTACT = re.compile(
    r"\b(?:shaking hands with|holding hands with|holding the hand of|high fiving|"
    r"next to|beside|alongside|side by side with|close to|near|kissing)\s*$"
)
PASSIVE = re.compile(
    r"\b(?:being held|being carried|being lifted|being supported) by\s*$"
)


def person(clause):
    return "a photo of a person " + clause if clause else ""


def transfer(source, target, item):
    return Predicate(
        source,
        target,
        "transfer",
        person(f"offering {item} to another person"),
        person(f"receiving {item} from another person"),
        f"a photo of one person handing {item} to another person",
    )


def relations(sample):
    """Bind recognized predicates to public slots, with no numeric-role input."""
    ids = {
        str(subject["subject_id"]): i for i, subject in enumerate(sample["subjects"])
    }
    if len(ids) != 2:
        return ()
    claim = " ".join(
        SCENE.sub("", sample["final_change"]).casefold().replace("’", "'").split()
    ).rstrip(" .;!?")
    mentions = list(MENTION.finditer(claim))
    if {m[1] for m in mentions} != set(ids):
        return ()
    result = []
    for first, second in zip(mentions[:-1], mentions[1:], strict=True):
        source, target = ids[first[1]], ids[second[1]]
        prefix = claim[first.end() : second.start()]
        suffix = claim[second.end() :]
        if source == target or POLARITY.search(prefix):
            continue
        edge = None
        if match := TRANSFER.search(prefix):
            item, offset = match.groups()
            # A recipient described with “from” is the object of the give action.
            giver, receiver = (target, source) if offset == "from" else (source, target)
            edge = transfer(giver, receiver, item)
        elif DIRECT_TRANSFER.search(prefix) and (item := OBJECT.match(suffix)):
            edge = transfer(source, target, item[1])
        elif CONTACT.search(prefix):
            clause = (
                "two people holding hands"
                if "hand" in prefix
                else "two people kissing"
                if "kissing" in prefix
                else "two people close together"
            )
            edge = Predicate(
                source, target, "symmetric", "", "", "a photo of " + clause, False
            )
        elif PASSIVE.search(prefix):
            edge = Predicate(
                target,
                source,
                "carry",
                person("holding a person in their arms"),
                person("being held in another person's arms"),
                "a photo of one person holding another person",
            )
        else:
            for kind, pattern, actor, other, scene in PATTERNS:
                if pattern.search(prefix):
                    if kind == "carry" and re.match(r"^'s\s+hands?\b", suffix):
                        edge = Predicate(
                            source,
                            target,
                            "symmetric",
                            "",
                            "",
                            "a photo of two people holding hands",
                            False,
                        )
                    else:
                        edge = Predicate(
                            source,
                            target,
                            kind,
                            person(actor),
                            person(other),
                            "a photo of " + scene,
                            kind != "embrace",
                        )
                    break
        if edge is not None and edge not in result:
            result.append(edge)
    return tuple(result)


def role_prompts(sample):
    return {
        prompt
        for edge in relations(sample)
        for prompt in (edge.actor_prompt, edge.other_prompt, edge.scene_prompt)
        if prompt
    }
