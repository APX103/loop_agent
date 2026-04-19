"""Goal clarification — turns vague user goals into structured GoalSpecs."""

from __future__ import annotations

import json
import re

from harness.model.caller import ModelCaller
from harness.model.schemas import AssistantResponse, Message, Role
from harness.research.goalspec import GoalSpec

CLARIFICATION_SYSTEM_PROMPT = """\
You are a goal clarification assistant. Your job is to help the user define a
clear, measurable goal for an autonomous research loop.

When the user provides a goal:
1. If it is already specific and measurable, respond with ONLY a JSON GoalSpec
   and nothing else.
2. If it is vague or ambiguous, ask 1-2 focused clarifying questions.

A GoalSpec JSON has this schema:
{
  "objective": "A clear, specific description of what to achieve",
  "success_criteria": ["measurable criterion 1", "measurable criterion 2"],
  "verification_command": "shell command that exits 0 on success",
  "max_iterations": 10
}

If the user provides a verification command, include it. Otherwise, suggest one
based on the goal (e.g. pytest, a script, a linting command).
If the user provides max_iterations, use that. Otherwise, default to 10.

IMPORTANT: Respond ONLY with valid JSON for the GoalSpec when the goal is clear
enough, or with clarifying questions otherwise. Do not mix JSON and questions."""

CLARIFICATION_USER_TEMPLATE = """\
The user wants to start a research loop with this goal:

"{goal}"

Respond with clarifying questions if needed, or a JSON GoalSpec if the goal is clear."""


async def clarify_goal(
    goal: str,
    caller: ModelCaller,
) -> tuple[GoalSpec | None, str]:
    """Attempt to clarify a vague goal into a GoalSpec.

    Returns a tuple of:
      - GoalSpec if the goal is clear enough, None otherwise
      - The assistant's response text (GoalSpec JSON or clarifying questions)
    """
    prompt = CLARIFICATION_USER_TEMPLATE.format(goal=goal)

    response: AssistantResponse | None = None
    async for event in caller.stream(
        messages=[Message(role=Role.USER, content=prompt)],
        system=CLARIFICATION_SYSTEM_PROMPT,
    ):
        if isinstance(event, AssistantResponse):
            response = event

    if response is None:
        return None, "Failed to get a response from the model."

    text = response.text.strip()

    goalspec = _try_parse_goalspec(text)
    if goalspec is not None:
        return goalspec, text
    return None, text


def _try_parse_goalspec(text: str) -> GoalSpec | None:
    """Attempt to parse a GoalSpec from text that may contain JSON."""
    json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return GoalSpec(**data)
        except (json.JSONDecodeError, ValueError):
            pass

    try:
        data = json.loads(text)
        return GoalSpec(**data)
    except (json.JSONDecodeError, ValueError):
        pass

    return None
