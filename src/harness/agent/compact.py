"""Context compaction utilities for the Harness Agent."""

from __future__ import annotations

from harness.config.settings import Settings
from harness.model.schemas import Message, ToolResultBlock

CLEAR_MARKER = "[Old tool result content cleared]"


def microcompact(
    messages: list[Message],
    max_tool_results: int = 10,
) -> list[Message]:
    """Trim old tool result blocks to stay within *max_tool_results*.

    Scans all messages for content blocks that represent tool results (either
    ``ToolResultBlock`` instances or dicts with ``type == "tool_result"``).
    If the total count exceeds *max_tool_results*, the oldest results (by
    position in the message list) have their ``content`` replaced with
    ``CLEAR_MARKER``.

    Returns a **new** list of messages; the originals are not mutated.
    """
    # Collect all (msg_index, block_index) pairs that hold tool result blocks.
    locations: list[tuple[int, int]] = []
    for mi, msg in enumerate(messages):
        if isinstance(msg.content, list):
            for bi, block in enumerate(msg.content):
                if isinstance(block, ToolResultBlock):
                    locations.append((mi, bi))
                elif isinstance(block, dict) and block.get("type") == "tool_result":
                    locations.append((mi, bi))

    if len(locations) <= max_tool_results:
        return messages

    # Determine which positions to clear (the oldest ones).
    clear_count = len(locations) - max_tool_results
    to_clear = set(locations[:clear_count])

    # Build a new message list with cleared blocks.
    new_messages: list[Message] = []
    for mi, msg in enumerate(messages):
        if isinstance(msg.content, list):
            new_blocks: list = []
            for bi, block in enumerate(msg.content):
                if (mi, bi) not in to_clear:
                    new_blocks.append(block)
                elif isinstance(block, ToolResultBlock):
                    new_blocks.append(
                        ToolResultBlock(
                            type=block.type,
                            tool_use_id=block.tool_use_id,
                            content=CLEAR_MARKER,
                        )
                    )
                elif isinstance(block, dict) and block.get("type") == "tool_result":
                    new_blocks.append({**block, "content": CLEAR_MARKER})
                else:
                    new_blocks.append(block)
            new_messages.append(
                Message.model_construct(role=msg.role, content=new_blocks)
            )
        else:
            new_messages.append(msg)

    return new_messages


def needs_autocompact(current_tokens: int, settings: Settings) -> bool:
    """Return ``True`` when *current_tokens* exceeds the compaction threshold.

    The threshold is ``context_window - autocompact_buffer``.
    """
    threshold = settings.agent.context_window - settings.agent.autocompact_buffer
    return current_tokens >= threshold
