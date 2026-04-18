"""Agent type definitions and configurations for sub-agent orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AgentType(str, Enum):
    """Enumerates the available sub-agent types."""

    GENERAL = "general"
    EXPLORE = "explore"
    PLAN = "plan"
    VERIFY = "verify"


@dataclass(frozen=True)
class AgentConfig:
    """Immutable configuration for a sub-agent type.

    Attributes
    ----------
    name:
        Human-readable name.
    description:
        Short description of the agent's purpose.
    allowed_tools:
        List of tool names this agent type may use.
    max_turns:
        Maximum number of model-call turns before the agent stops.
    """

    name: str
    description: str
    allowed_tools: list[str]
    max_turns: int = 20


# All known tool names in the system
_ALL_TOOLS = [
    "bash",
    "read_file",
    "write_file",
    "edit_file",
    "glob",
    "grep",
    "web_fetch",
    "web_search",
]

AGENT_TYPES: dict[AgentType, AgentConfig] = {
    AgentType.GENERAL: AgentConfig(
        name="general",
        description="Full-featured agent with access to all tools except web_search stubs.",
        allowed_tools=_ALL_TOOLS,
        max_turns=20,
    ),
    AgentType.EXPLORE: AgentConfig(
        name="explore",
        description="Read-only agent for codebase exploration and web research.",
        allowed_tools=[
            "read_file",
            "glob",
            "grep",
            "web_fetch",
            "web_search",
        ],
        max_turns=10,
    ),
    AgentType.PLAN: AgentConfig(
        name="plan",
        description="Planning agent that reads codebases to devise implementation plans.",
        allowed_tools=[
            "read_file",
            "glob",
            "grep",
            "web_fetch",
            "web_search",
        ],
        max_turns=5,
    ),
    AgentType.VERIFY: AgentConfig(
        name="verify",
        description="Verification agent that can run tests and inspect results.",
        allowed_tools=[
            "bash",
            "read_file",
            "glob",
            "grep",
        ],
        max_turns=10,
    ),
}
