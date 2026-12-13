"""Initial retrieval uses the shared public body with the native caption wrapper."""

from rcr.whoweave.features.public_text import CAPTION_WRAPPER, canonical_condition


def caption_prompt(sample: dict) -> str:
    body = canonical_condition(sample)
    return f"{CAPTION_WRAPPER} {body}" if body else CAPTION_WRAPPER


def query_prompts(sample: dict) -> list[str]:
    return [caption_prompt(sample)]
