"""Context compaction utilities for the Harness Agent."""

from __future__ import annotations

import logging

from harness.config.settings import Settings
from harness.model.caller import ModelCaller
from harness.model.schemas import (
    AssistantResponse,
    Message,
    Role,
    TextBlock,
    ToolResultBlock,
)

logger = logging.getLogger(__name__)

CLEAR_MARKER = "[Old tool result content cleared]"

COMPACT_SYSTEM = (
    "Summarize the following conversation segment concisely. "
    "Preserve key facts, decisions, user preferences, and any important context. "
    "The summary will replace the original messages, so include anything that would be "
    "needed to continue the conversation naturally."
)

COMPACT_USER_MSG = (
    "Please summarize the following conversation messages into a compact summary:\n\n"
)

SINGLE_MSG_TOKEN_LIMIT = 4000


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

    clear_count = len(locations) - max_tool_results
    to_clear = set(locations[:clear_count])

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

    The threshold is ``context_window * 0.8``.
    """
    threshold = int(settings.agent.context_window * 0.8)
    return current_tokens >= threshold


def snip_single_messages(
    messages: list[Message],
    token_limit: int = SINGLE_MSG_TOKEN_LIMIT,
) -> list[Message]:
    """Truncate individual messages that exceed *token_limit* tokens.

    Only targets messages with string content (not list content).
    Returns a new list; originals are not mutated.
    """
    new_messages: list[Message] = []
    changed = False
    for msg in messages:
        if isinstance(msg.content, str):
            estimated = _estimate_tokens(msg.content)
            if estimated > token_limit:
                keep_chars = token_limit * 3
                truncated = msg.content[:keep_chars] + f"\n... [truncated, {estimated} tokens]"
                new_messages.append(Message.model_construct(role=msg.role, content=truncated))
                changed = True
                continue
        new_messages.append(msg)
    return new_messages if changed else messages


async def autocompact(
    messages: list[Message],
    caller: ModelCaller,
    settings: Settings,
    keep_recent_turns: int = 4,
) -> list[Message]:
    """Compact early messages by generating a summary via the model.

    Preserves the most recent *keep_recent_turns* user+assistant pairs
    untouched. Everything earlier is summarized into a single system
    message prepended to the remaining messages.

    Returns the new message list. Returns the original list unchanged
    if compaction is not needed or fails.
    """
    if len(messages) <= keep_recent_turns * 2 + 1:
        return messages

    split_idx = len(messages) - keep_recent_turns * 2
    old_messages = messages[:split_idx]
    recent_messages = messages[split_idx:]

    conversation_text = _messages_to_text(old_messages)
    if not conversation_text.strip():
        return messages

    try:
        compact_user_msg = COMPACT_USER_MSG + conversation_text
        response: AssistantResponse | None = None
        async for event in caller.stream(
            messages=[Message(role=Role.USER, content=compact_user_msg)],
            system=COMPACT_SYSTEM,
            tools=None,
        ):
            if isinstance(event, AssistantResponse):
                response = event

        if response is None or not response.text.strip():
            logger.warning("autocompact: model returned empty summary")
            return messages

        summary = response.text.strip()
        summary_msg = Message(
            role=Role.SYSTEM,
            content=f"[Conversation summary from earlier turns]\n{summary}",
        )
        return [summary_msg] + recent_messages

    except Exception:
        logger.exception("autocompact: failed to generate summary")
        return messages


def _messages_to_text(messages: list[Message]) -> str:
    """Convert a list of messages to plain text for summarization."""
    parts: list[str] = []
    for msg in messages:
        role_label = msg.role.value.upper()
        if isinstance(msg.content, str):
            parts.append(f"[{role_label}]: {msg.content}")
        elif isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, TextBlock):
                    parts.append(f"[{role_label}]: {block.text}")
                elif isinstance(block, ToolResultBlock):
                    text = block.content if isinstance(block.content, str) else str(block.content)
                    parts.append(f"[TOOL RESULT]: {text[:200]}")
                elif isinstance(block, dict):
                    btype = block.get("type", "")
                    if btype == "tool_use":
                        parts.append(f"[TOOL CALL]: {block.get('name', '')}")
                    elif btype == "tool_result":
                        c = block.get("content", "")
                        text = c if isinstance(c, str) else str(c)
                        parts.append(f"[TOOL RESULT]: {text[:200]}")
    return "\n\n".join(parts)


def _estimate_tokens(text: str) -> int:
    """Rough token estimation (~3 chars per token)."""
    if not text:
        return 0
    return max(1, len(text) // 3)
