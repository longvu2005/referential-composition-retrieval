"""Public-text prompts read on pair regions: full caption, relation clause, neutral."""

from rcr.proposed.conditions import MENTION, SCENE
from scripts.experiments.context_repair.region_readout import anonymized_caption

NEUTRAL = "a photo of two people"


def relation_prompt(public):
    """The clause linking the first two distinct Subject mentions, anonymized."""
    text = " ".join(SCENE.sub("", public["final_change"].casefold().replace("’", "'")).split())
    mentions = list(MENTION.finditer(text))
    for a, b in zip(mentions, mentions[1:]):
        if a[1] != b[1]:
            clause = text[a.start() : b.end()]
            labels = {}

            def replace(match):
                if match[1] not in labels:
                    labels[match[1]] = "another person" if labels else "a person"
                return labels[match[1]]

            return "a photo of " + MENTION.sub(replace, clause)
    return ""


def region_prompts(public):
    return {
        "caption": anonymized_caption(public["final_change"]),
        "relation": relation_prompt(public),
        "neutral": NEUTRAL,
    }
