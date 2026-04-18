"""Rough token estimation utilities for the Harness Agent."""

from __future__ import annotations

_CHARS_PER_TOKEN = 3


def estimate_tokens(text: str) -> int:
    """Return a rough token count for *text*.

    Uses a simple heuristic of ~3 characters per token.  Returns ``0`` for
    empty strings.
    """
    if not text:
        return 0
    return max(1, len(text) // _CHARS_PER_TOKEN)


def count_messages_tokens(messages: list[dict]) -> int:
    """Count total estimated tokens across API-format messages.

    Each message is a dict with a ``content`` field that may be a ``str``
    or a ``list`` of content-block dicts (each with a ``text`` key).
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and "text" in block:
                    total += estimate_tokens(block["text"])
    return total
