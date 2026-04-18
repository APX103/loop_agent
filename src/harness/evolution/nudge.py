"""Periodic Nudge — prompts the agent to reflect and create skills."""

from __future__ import annotations


def should_nudge(turn_count: int, interval: int) -> bool:
    """Return True when the turn count hits the nudge interval.

    Only triggers on positive turn counts that are an exact multiple of
    *interval*.
    """
    if turn_count <= 0:
        return False
    return turn_count % interval == 0


def build_nudge_prompt() -> str:
    """Return the reflection prompt that encourages skill creation."""
    return (
        "You've been working for a while. Take a moment to reflect:\n"
        "- Have you repeated any patterns that could become a reusable skill?\n"
        "- Were there any error-recovery sequences worth codifying?\n"
        "- Did you learn something new about this project that should be remembered?\n"
        "If any of these apply, consider creating or updating a skill."
    )
