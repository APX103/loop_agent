"""Main query loop for the Harness Agent."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any

from harness.agent.compact import autocompact, microcompact, needs_autocompact, snip_single_messages
from harness.agent.context import build_system_prompt
from harness.agent.state import QueryState, TurnTracker
from harness.config.settings import Settings
from harness.model.caller import ModelCaller, build_api_messages
from harness.model.schemas import (
    AssistantResponse,
    Message,
    Role,
    TextBlock,
    TokenUsage,
    ToolCall,
    ToolUseBlock,
)
from harness.model.tokens import count_messages_tokens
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
        soul_content: str = "",
        identity_content: str = "",
        user_profile_content: str = "",
        memory_dir: str = "",
        episodic_db: str = "",
        skills_dir: str = "",
        core_blocks_content: str = "",
        top_facts_content: str = "",
        fact_store=None,
        core_blocks=None,
        fact_extractor=None,
    ) -> None:
        self._settings = settings
        self._caller = caller
        self._registry = registry
        self._working_dir = working_dir
        self._memory_content = memory_content
        self._skill_index = skill_index
        self._soul_content = soul_content
        self._identity_content = identity_content
        self._user_profile_content = user_profile_content
        self._memory_dir = memory_dir
        self._episodic_db = episodic_db
        self._skills_dir = skills_dir
        self._core_blocks_content = core_blocks_content
        self._top_facts_content = top_facts_content
        self._fact_store = fact_store
        self._core_blocks = core_blocks
        self._fact_extractor = fact_extractor
        self._system_prompt_cache: str | None = None

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def _get_system_prompt(self) -> str:
        """Return the cached system prompt (frozen snapshot for this session)."""
        if self._system_prompt_cache is None:
            if self._fact_store is not None:
                from harness.agent.context_budget import LayerBudget, build_budgeted_system_prompt
                budget = LayerBudget(
                    core_blocks=self._settings.memory.core_block_budget,
                    working_facts=self._settings.memory.working_facts_budget,
                )
                self._system_prompt_cache = build_budgeted_system_prompt(
                    working_dir=self._working_dir,
                    core_blocks_content=self._core_blocks_content,
                    top_facts_content=self._top_facts_content,
                    skill_index=self._skill_index,
                    tool_prompts=self._build_tool_prompts(),
                    legacy_memory_content=self._memory_content,
                    soul_content=self._soul_content,
                    identity_content=self._identity_content,
                    user_profile_content=self._user_profile_content,
                    context_window=self._settings.agent.context_window,
                    budget=budget,
                )
            else:
                self._system_prompt_cache = build_system_prompt(
                    working_dir=self._working_dir,
                    memory_content=self._memory_content,
                    skill_index=self._skill_index,
                    tool_prompts=self._build_tool_prompts(),
                    soul_content=self._soul_content,
                    identity_content=self._identity_content,
                    user_profile_content=self._user_profile_content,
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
    # Nudge system
    # ------------------------------------------------------------------

    def _should_nudge_memory(self, tracker: TurnTracker) -> bool:
        """Check if it's time to nudge the agent to save memories."""
        interval = self._settings.agent.nudge_interval
        return tracker.turns_since_memory > 0 and tracker.turns_since_memory >= interval

    def _should_nudge_skill(self, tracker: TurnTracker) -> bool:
        """Check if it's time to nudge the agent to create/update skills."""
        interval = self._settings.agent.nudge_interval * 3
        return tracker.iters_since_skill > 0 and tracker.iters_since_skill >= interval

    def _build_memory_nudge_prompt(self) -> str:
        return (
            "\n[SYSTEM NUDGE] You've completed several turns without saving any memories. "
            "Take a moment to review the conversation and save anything worth remembering:\n"
            "- Did the user mention preferences, their role, or background?\n"
            "- Were there any corrections or feedback worth recording?\n"
            "- Did you learn something about the project that should persist?\n"
            "Use `save_memory` if you find anything worth remembering, or continue working if not."
        )

    def _build_skill_nudge_prompt(self) -> str:
        return (
            "\n[SYSTEM NUDGE] You've been working for a while. Consider creating or updating a skill:\n"
            "- Have you repeated a multi-step pattern that could be codified?\n"
            "- Was there an error-recovery sequence worth capturing?\n"
            "- Did you learn a new debugging or analysis approach?\n"
            "Use `skill_manage` to create/update a skill, or continue working if not."
        )

    # ------------------------------------------------------------------
    # Emergency flush
    # ------------------------------------------------------------------

    def _should_emergency_flush(self, state: QueryState) -> bool:
        """Check if we should flush memories before context is lost."""
        return state.is_compacted or state.autocompact_failures > 0

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def run(
        self,
        user_input: str,
        existing_messages: list[Message] | None = None,
        existing_tracker: TurnTracker | None = None,
        existing_usage: TokenUsage | None = None,
    ) -> AsyncGenerator[tuple[str, Any] | AssistantResponse, None]:
        """Execute the query loop, yielding streaming events and final responses.

        Yield types:
          - ``("thinking", chunk_str)`` — streaming thinking delta
          - ``("text", chunk_str)`` — streaming text delta
          - ``("tool_start", tool_name)`` — tool execution about to begin
          - ``("tool_end", tool_name)`` — tool execution finished
          - ``AssistantResponse`` — final response for a completed turn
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

            # --- Check for nudges before calling the model ---
            nudge_text = self._check_nudges(state.tracker)

            # --- Check for emergency flush before context is compressed ---
            flush_text = ""
            if self._should_emergency_flush(state):
                flush_text = self._build_emergency_flush_prompt()

            # --- Inject nudge/flush as a system note if needed ---
            if nudge_text or flush_text:
                inject_parts = []
                if flush_text:
                    inject_parts.append(flush_text)
                if nudge_text:
                    inject_parts.append(nudge_text)
                inject_msg = "\n".join(inject_parts)
                state.messages.append(
                    Message.model_construct(
                        role=Role.USER,
                        content=[
                            {
                                "type": "tool_result",
                                "tool_use_id": "nudge",
                                "content": inject_msg,
                            }
                        ],
                    )
                )

            # --- Context management: microcompact + snip + autocompact ---
            api_msgs = build_api_messages(state.messages)
            current_tokens = count_messages_tokens(api_msgs)
            state.messages = snip_single_messages(state.messages)
            state.messages = microcompact(state.messages)

            if needs_autocompact(current_tokens, self._settings):
                state.messages = await autocompact(
                    state.messages,
                    caller=self._caller,
                    settings=self._settings,
                )
                if len(state.messages) < len(api_msgs):
                    state.is_compacted = True

            try:
                system_prompt = self._get_system_prompt()
                tool_schemas = self._registry.get_api_schemas()

                # Stream the model response
                response: AssistantResponse | None = None
                async for event in self._caller.stream(
                    messages=state.messages,
                    system=system_prompt,
                    tools=tool_schemas if tool_schemas else None,
                ):
                    if isinstance(event, tuple):
                        yield event
                    else:
                        response = event
            except Exception as exc:
                logger.exception("Model call failed in turn %d", state.tracker.turn_count)
                yield AssistantResponse(
                    content=[TextBlock(text=f"Error: {exc}")],
                    usage=TokenUsage(),
                )
                return

            if response is None:
                yield AssistantResponse(
                    content=[TextBlock(text="Error: empty response from model.")],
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

            # Reset nudge counters if agent voluntarily used memory/skill tools
            for block in tool_use_blocks:
                if block.name in ("save_memory", "core_memory", "fact_manage"):
                    state.tracker.reset_memory_counter()
                elif block.name == "skill_manage":
                    state.tracker.reset_skill_counter()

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
                env={
                    "memory_dir": self._memory_dir,
                    "episodic_db": self._episodic_db,
                    "skills_dir": self._skills_dir,
                },
            )

            for batch in batches:
                tool_names = [b["name"] for b in batch]
                for name in tool_names:
                    yield ("tool_start", name)

                if len(batch) == 1:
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

                for name in tool_names:
                    yield ("tool_end", name)

            # Post-turn fact extraction
            await self._post_turn_extraction(state)

        # Exhausted max turns
        yield AssistantResponse(
            content=[TextBlock(text="Reached maximum turn limit.")],
            usage=TokenUsage(),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_nudges(self, tracker: TurnTracker) -> str:
        """Check and build nudge text if any nudge condition is met."""
        parts: list[str] = []
        if self._should_nudge_memory(tracker):
            parts.append(self._build_memory_nudge_prompt())
        if self._should_nudge_skill(tracker):
            parts.append(self._build_skill_nudge_prompt())
        return "\n".join(parts)

    async def _post_turn_extraction(self, state: QueryState) -> None:
        """Extract facts from conversation if extraction interval is reached."""
        if self._fact_extractor is None or self._fact_store is None:
            return
        interval = self._settings.memory.extraction_interval
        if interval <= 0:
            return
        if state.tracker.turns_since_extraction < interval:
            return
        try:
            facts = await self._fact_extractor.extract(state.messages, min_turns=3)
            for fact in facts:
                await self._fact_store.add(
                    content=fact.content,
                    category=fact.category,
                    importance=fact.importance,
                )
            if facts:
                state.tracker.reset_extraction_counter()
                logger.debug("Extracted %d facts from conversation", len(facts))
        except Exception:
            logger.warning("Post-turn fact extraction failed", exc_info=True)

    def _build_emergency_flush_prompt(self) -> str:
        return (
            "\n[SYSTEM] Context is about to be compressed. "
            "If there's anything important from this conversation worth remembering, "
            "use `save_memory` now before the details are lost."
        )
