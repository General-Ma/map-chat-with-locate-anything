"""Turn natural image questions into prompts LocateAnything was trained to follow."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class PromptPlan:
    model_prompt: str
    spatial: bool
    explicit_spatial_command: bool


def _clean_target(value: str) -> str:
    value = value.strip().rstrip(".?! ")
    value = re.sub(r"^(?:all|every)\s+", "", value, flags=re.IGNORECASE)
    return value or "the requested item"


def plan_prompt(question: str) -> PromptPlan:
    """Choose an official-style prompt and a suitable automatic decoding path."""

    question = re.sub(r"\s+", " ", question).strip()

    point = re.match(r"^(?:please\s+)?point\s+to\s+(.+)$", question, re.IGNORECASE)
    if point:
        target = _clean_target(point.group(1))
        return PromptPlan(f"Point to: {target}.", True, True)

    explicit = re.match(
        r"^(?:please\s+)?(?:locate|find|detect|show(?:\s+me)?)\s+(.+)$",
        question,
        re.IGNORECASE,
    )
    if explicit:
        target = _clean_target(explicit.group(1))
        return PromptPlan(
            f"Locate all the instances that match the following description: {target}.",
            True,
            True,
        )

    where = re.match(
        r"^where\s+(?:(?:and\s+what|also)\s+)?(?:is|are|can\s+i\s+find)\s+(.+)$",
        question,
        re.IGNORECASE,
    )
    if not where:
        where = re.match(
            r"^(?:what\s+and\s+where|what\/where)\s+(?:is|are)\s+(.+)$",
            question,
            re.IGNORECASE,
        )
    if where:
        target = _clean_target(where.group(1))
        return PromptPlan(
            f"Locate all the instances that match the following description: {target}.",
            True,
            False,
        )

    return PromptPlan(question, False, False)

