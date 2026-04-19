"""Fact Extractor — uses LLM to extract important facts from conversation turns."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from harness.model.schemas import Message, Role

logger = logging.getLogger(__name__)


@dataclass
class ExtractedFact:
    content: str
    category: str
    importance: int
    reasoning: str


EXTRACTION_SYSTEM = """\
You are a memory extraction assistant. Your job is to identify important facts \
from a conversation that should be remembered for future interactions.

For each fact, provide:
- content: 1-3 sentences capturing the key information
- category: one of: user, project, feedback, reference, general
- importance: 1-5 (1=trivial, 3=moderate, 5=critical)
- reasoning: brief explanation of why this is worth remembering

Categories:
- user: personal information, preferences, communication style, expertise
- project: goals, decisions, architecture, constraints, deadlines
- feedback: corrections, validated approaches, mistakes to avoid
- reference: external systems, URLs, configuration, useful resources
- general: domain knowledge, patterns, insights

Importance guidelines:
- 5: User's name/role, critical project decisions, hard constraints
- 4: Important preferences, key architecture choices, recurring issues
- 3: Moderate preferences, project context, useful patterns
- 2: Minor details that might be useful
- 1: Very minor, easily re-discovered

Rules:
- Extract facts, NOT opinions or ephemeral details
- Deduplicate: don't extract a fact that's already well-known
- Be specific: "User prefers Python" not "User has programming preferences"
- If nothing important was said, return an empty list
"""

EXTRACTION_USER_TEMPLATE = """\
Extract important facts from this conversation segment.

{conversation}

Respond with a JSON array of objects with keys: content, category, importance, reasoning.
If no important facts, return: []
"""


class FactExtractor:
    """Extracts facts from conversation messages using an LLM call."""

    def __init__(self, caller, extraction_model: str | None = None) -> None:
        self._caller = caller
        self._extraction_model = extraction_model

    async def extract(
        self,
        messages: list[Message],
        min_turns: int = 3,
    ) -> list[ExtractedFact]:
        if len(messages) < min_turns:
            return []

        conversation_text = self._messages_to_text(messages[-20:])
        if not conversation_text.strip():
            return []

        try:
            extraction_messages = [Message(
                role=Role.USER,
                content=EXTRACTION_USER_TEMPLATE.format(conversation=conversation_text),
            )]
            kwargs = {}
            if self._extraction_model:
                kwargs["model"] = self._extraction_model

            response = await self._caller.call(
                messages=extraction_messages,
                system=EXTRACTION_SYSTEM,
                **kwargs,
            )
            return self._parse_response(response.text)
        except Exception:
            logger.warning("Fact extraction failed", exc_info=True)
            return []

    def _messages_to_text(self, messages: list[Message]) -> str:
        lines = []
        for msg in messages:
            role = "User" if msg.role == Role.USER else "Assistant"
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            lines.append(f"{role}: {content[:500]}")
        return "\n".join(lines)

    def _parse_response(self, text: str) -> list[ExtractedFact]:
        text = text.strip()
        if not text or text == "[]":
            return []

        json_start = text.find("[")
        json_end = text.rfind("]")
        if json_start == -1 or json_end == -1 or json_end <= json_start:
            return []

        try:
            raw = json.loads(text[json_start:json_end + 1])
        except json.JSONDecodeError:
            logger.warning("Failed to parse extraction JSON: %s", text[:200])
            return []

        facts = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            content = item.get("content", "").strip()
            if not content:
                continue
            facts.append(ExtractedFact(
                content=content,
                category=item.get("category", "general"),
                importance=max(1, min(5, int(item.get("importance", 3)))),
                reasoning=item.get("reasoning", ""),
            ))
        return facts
