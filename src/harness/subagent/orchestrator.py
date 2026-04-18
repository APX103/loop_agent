"""Sub-agent orchestrator — spawns and manages type-filtered agent instances."""

from __future__ import annotations

import asyncio
import logging

from harness.agent.loop import QueryLoop
from harness.config.settings import Settings
from harness.model.caller import ModelCaller
from harness.model.schemas import AssistantResponse, Message
from harness.subagent.agents import AGENT_TYPES, AgentType
from harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

MAX_CONCURRENT_SUBAGENTS = 3


class SubagentOrchestrator:
    """Manages spawning sub-agents with tool access restricted by agent type.

    Parameters
    ----------
    settings:
        Application settings.
    caller:
        The ``ModelCaller`` instance shared with the parent loop.
    parent_registry:
        The full ``ToolRegistry`` from the parent agent.  Sub-agents
        receive a filtered copy containing only their allowed tools.
    working_dir:
        Working directory passed to spawned query loops.
    """

    def __init__(
        self,
        settings: Settings,
        caller: ModelCaller,
        parent_registry: ToolRegistry,
        working_dir: str,
    ) -> None:
        self._settings = settings
        self._caller = caller
        self._parent_registry = parent_registry
        self._working_dir = working_dir
        self._running_count: int = 0

    @property
    def running_count(self) -> int:
        """Number of sub-agents currently executing."""
        return self._running_count

    def _build_filtered_registry(self, agent_type: AgentType) -> ToolRegistry:
        """Create a new ``ToolRegistry`` containing only allowed tools."""
        config = AGENT_TYPES[agent_type]
        allowed = set(config.allowed_tools)
        filtered = ToolRegistry()
        for tool in self._parent_registry.list_tools():
            if tool.name in allowed:
                filtered.register(tool)
        return filtered

    async def spawn(
        self,
        agent_type: AgentType,
        prompt: str,
        parent_messages: list[Message] | None = None,
    ) -> AssistantResponse:
        """Spawn a sub-agent of *agent_type* and return its final response.

        Enforces ``MAX_CONCURRENT_SUBAGENTS``.  Raises ``RuntimeError``
        if the limit would be exceeded.

        Parameters
        ----------
        agent_type:
            The type of agent to spawn (determines tool access and max turns).
        prompt:
            The user prompt for the sub-agent.
        parent_messages:
            Optional messages from the parent conversation to provide context.

        Returns
        -------
        AssistantResponse
            The final response from the sub-agent loop.
        """
        if self._running_count >= MAX_CONCURRENT_SUBAGENTS:
            raise RuntimeError(
                f"Cannot spawn sub-agent: {MAX_CONCURRENT_SUBAGENTS} "
                f"sub-agents already running"
            )

        self._running_count += 1
        try:
            filtered_registry = self._build_filtered_registry(agent_type)
            loop = QueryLoop(
                settings=self._settings,
                caller=self._caller,
                registry=filtered_registry,
                working_dir=self._working_dir,
            )

            # Collect the final yielded response
            final_response: AssistantResponse | None = None
            async for response in loop.run(prompt):
                final_response = response

            if final_response is None:
                final_response = AssistantResponse(
                    content=[],
                )

            return final_response
        finally:
            self._running_count -= 1
