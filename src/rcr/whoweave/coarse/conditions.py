"""Caption anonymization for initial retrieval; public Subject semantics are shared."""

from rcr.whoweave.public_text import anonymize_condition


def caption_prompt(final_change: str) -> str:
    plan = anonymize_condition(final_change)
    return plan["text"] if plan is not None else "a photo of"


def query_prompts(sample: dict) -> list[str]:
    return [caption_prompt(sample["final_change"])]
