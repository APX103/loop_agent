"""Main query loop for the Harness Agent."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any

from harness.agent.context import build_system_prompt
from harness.agent.state import QueryState, TurnTracker
from harness.config.settings import Settings
from harness.model.caller import ModelCaller
from harness.model.schemas import (
    AssistantResponse,
    Message,
    Role,
    TextBlock,
    TokenUsage,
    ToolCall,
    ToolUseBlock,
)
from harness.tools.base import ToolContext, ToolResult
from harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

MAX_TURNS = 50


class QueryLoop:
    """Orchestrates a single user query through the model-call-execute cycle."""

    def __init__(
        self,
        settings: Settings,
        caller: ModelCaller,
        registry: ToolRegistry,
        working_dir: str,
        memory_content: str = "",
        skill_index: str = "",
        memory_dir: str = "",
        episodic_db: str = "",
    ) -> None:
        self._settings = settings
        self._caller = caller
        self._registry = registry
        self._working_dir = working_dir
        self._memory_content = memory_content
        self._skill_index = skill_index
        self._memory_dir = memory_dir
        self._episodic_db = episodic_db
        self._system_prompt_cache: str | None = None

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def _get_system_prompt(self) -> str:
        """Return the cached system prompt, building it on first access."""
        if self._system_prompt_cache is None:
            self._system_prompt_cache = build_system_prompt(
                working_dir=self._working_dir,
                memory_content=self._memory_content,
                skill_index=self._skill_index,
                tool_prompts=self._build_tool_prompts(),
            )
        return self._system_prompt_cache

    def _build_tool_prompts(self) -> str:
        """Return a formatted listing of all registered tools."""
        tools = self._registry.list_tools()
        if not tools:
            return ""
        lines: list[str] = []
        for tool in tools:
            lines.append(f"- **{tool.name}**: {tool.description}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def run(
        self,
        user_input: str,
        existing_messages: list[Message] | None = None,
        existing_tracker: TurnTracker | None = None,
        existing_usage: TokenUsage | None = None,
    ) -> AsyncGenerator[AssistantResponse, None]:
        """Execute the query loop and yield final responses.

        If *existing_messages* is provided the conversation continues from
        that point instead of starting from scratch.
        """
        state = QueryState(settings=self._settings)
        if existing_messages is not None:
            state.messages = existing_messages
        if existing_tracker is not None:
            state.tracker = existing_tracker
        if existing_usage is not None:
            state.total_usage = existing_usage
        state.messages.append(Message(role=Role.USER, content=user_input))

        while state.tracker.turn_count < MAX_TURNS:
            state.tracker.increment()

            try:
                system_prompt = self._get_system_prompt()
                tool_schemas = self._registry.get_api_schemas()

                response = await self._caller.call(
                    messages=state.messages,
                    system=system_prompt,
                    tools=tool_schemas if tool_schemas else None,
                )
            except Exception as exc:
                logger.exception("Model call failed in turn %d", state.tracker.turn_count)
                yield AssistantResponse(
                    content=[TextBlock(text=f"Error: {exc}")],
                    usage=TokenUsage(),
                )
                return

            # --- Track usage ---
            state.total_usage.input_tokens += response.usage.input_tokens
            state.total_usage.output_tokens += response.usage.output_tokens

            # --- Append assistant message ---
            state.messages.append(
                Message(
                    role=Role.ASSISTANT,
                    content=response.content,
                )
            )

            # --- If no tool calls, we are done ---
            if not response.has_tool_calls:
                yield response
                return

            # --- Execute tool calls ---
            tool_use_blocks = response.tool_calls
            state.tracker.add_tool_calls(len(tool_use_blocks))

            # Build call dicts enriched with concurrency-safety info
            call_dicts: list[dict[str, Any]] = []
            for block in tool_use_blocks:
                tool = self._registry.get(block.name)
                safe = tool.is_concurrency_safe if tool else False
                call_dicts.append({
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                    "_concurrency_safe": safe,
                })

            batches = ToolRegistry.partition_tool_calls(call_dicts)
            tool_ctx = ToolContext(
                working_dir=self._working_dir,
                env={"memory_dir": self._memory_dir, "episodic_db": self._episodic_db},
            )

            for batch in batches:
                if len(batch) == 1:
                    # Single call — execute directly
                    call_d = batch[0]
                    tc = ToolCall(id=call_d["id"], name=call_d["name"], input=call_d["input"])
                    result = await self._registry.execute_tool(tc, tool_ctx)
                    state.messages.append(
                        Message.model_construct(
                            role=Role.USER,
                            content=[
                                {
                                    "type": "tool_result",
                                    "tool_use_id": call_d["id"],
                                    "content": result.content,
                                }
                            ],
                        )
                    )
                else:
                    # Batch — parallel execution via asyncio.gather
                    async def _exec(cd: dict[str, Any]) -> tuple[str, ToolResult]:
                        tc = ToolCall(id=cd["id"], name=cd["name"], input=cd["input"])
                        r = await self._registry.execute_tool(tc, tool_ctx)
                        return cd["id"], r

                    results = await asyncio.gather(*[_exec(cd) for cd in batch])
                    for tool_use_id, result in results:
                        state.messages.append(
                            Message.model_construct(
                                role=Role.USER,
                                content=[
                                    {
                                        "type": "tool_result",
                                        "tool_use_id": tool_use_id,
                                        "content": result.content,
                                    }
                                ],
                            )
                        )

        # Exhausted max turns
        yield AssistantResponse(
            content=[TextBlock(text="Reached maximum turn limit.")],
            usage=TokenUsage(),
        )
