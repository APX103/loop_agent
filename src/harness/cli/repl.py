"""Interactive REPL for the Harness Agent."""

from __future__ import annotations

import logging
from collections.abc import Callable, Awaitable
from typing import TYPE_CHECKING, AsyncGenerator

if TYPE_CHECKING:
    from harness.app import HarnessApp

import prompt_toolkit
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory

from harness.agent.loop import QueryLoop
from harness.cli.commands import handle_slash_command
from harness.cli.renderer import (
    render_error,
    render_info,
    render_response,
    render_streaming_text,
    render_streaming_thinking,
    render_streaming_thinking_start,
    render_streaming_thinking_end,
    render_tool_start,
    render_tool_end,
    render_phase,
    render_iteration,
    render_verify_result,
)
from harness.model.schemas import AssistantResponse, Message, TokenUsage
from harness.agent.state import TurnTracker

logger = logging.getLogger(__name__)

WELCOME_TEXT = """\
Harness Agent v0.1.0
Type /help for available commands, or enter your query to begin.
"""


class REPL:
    """Read-eval-print loop for interacting with the Harness Agent."""

    def __init__(
        self,
        query_loop_factory: Callable[[], Awaitable[QueryLoop]] | None = None,
        app: HarnessApp | None = None,
    ) -> None:
        self._query_loop_factory = query_loop_factory
        self._app = app
        self._session: PromptSession[str] = PromptSession(history=InMemoryHistory())
        self._total_usage = TokenUsage()
        self._messages: list[Message] = []
        self._tracker = TurnTracker()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Run the main REPL loop until the user exits."""
        render_info(WELCOME_TEXT)

        while True:
            try:
                user_input = await self._session.prompt_async(
                    [("class:prompt", "> ")],
                    style=prompt_toolkit.styles.Style.from_dict({
                        "prompt": "bold green",
                    }),
                )
            except (EOFError, KeyboardInterrupt):
                # Graceful exit on Ctrl-D or Ctrl-C
                print()
                break

            stripped = user_input.strip()
            if not stripped:
                continue

            # --- Slash commands ---
            result = handle_slash_command(stripped)

            if not result.is_command:
                # Forward to the agent
                await self._run_agent(stripped)
                continue

            # Handle command results
            if result.output:
                render_info(result.output)

            if result.clear_history:
                self._total_usage = TokenUsage()
                self._messages = []
                self._tracker = TurnTracker()

            if result.exit_repl:
                break

            if result.show_dynamic:
                self._handle_dynamic_command(result.show_dynamic)
                continue

            if result.research_goal:
                await self._run_research(result.research_goal)
                continue

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run_agent(self, user_input: str) -> None:
        """Run the agent loop for a single user input and render streaming results."""
        if self._query_loop_factory is None:
            render_error("No agent factory configured; cannot process queries.")
            return

        try:
            loop = await self._query_loop_factory()
        except Exception as exc:
            logger.exception("Failed to create query loop")
            render_error(f"Failed to initialise agent: {exc}")
            return

        try:
            thinking_started = False
            async for event in loop.run(
                user_input,
                existing_messages=self._messages,
                existing_tracker=self._tracker,
                existing_usage=self._total_usage,
            ):
                if isinstance(event, tuple):
                    event_type, data = event
                    if event_type == "thinking":
                        if not thinking_started:
                            render_streaming_thinking_start()
                            thinking_started = True
                        render_streaming_thinking(data)
                    elif event_type == "text":
                        if thinking_started:
                            render_streaming_thinking_end()
                            thinking_started = False
                        render_streaming_text(data)
                    elif event_type == "tool_start":
                        render_tool_start(data)
                    elif event_type == "tool_end":
                        render_tool_end(data)
                elif isinstance(event, AssistantResponse):
                    self._total_usage.input_tokens += event.usage.input_tokens
                    self._total_usage.output_tokens += event.usage.output_tokens

            if thinking_started:
                render_streaming_thinking_end()

            self._render_usage()
        except KeyboardInterrupt:
            print("\n[interrupted]")
        except Exception as exc:
            logger.exception("Agent loop failed")
            render_error(str(exc))

    async def _run_research(self, goal_text: str) -> None:
        """Run the research loop for a given goal."""
        if self._app is None:
            render_error("No application configured; cannot run research loop.")
            return

        from harness.research.clarify import clarify_goal
        from harness.research.goalspec import GoalSpec
        from harness.research.loop import ResearchLoop

        render_info("Clarifying goal...")

        try:
            goalspec, response_text = await clarify_goal(goal_text, self._app.caller)
        except Exception as exc:
            logger.exception("Goal clarification failed")
            render_error(f"Goal clarification failed: {exc}")
            return

        if goalspec is None:
            render_info(response_text)
            render_info("Please refine your goal and try /research again.")
            return

        render_info(goalspec.format_for_agent())
        render_info("Goal confirmed. Starting research loop...")

        research_loop = ResearchLoop(
            goalspec=goalspec,
            settings=self._app.settings,
            caller=self._app.caller,
            registry=self._app.registry,
            working_dir=self._app.working_dir,
        )

        thinking_started = False
        try:
            async for event in research_loop.run():
                if isinstance(event, tuple):
                    event_type, data = event
                    if event_type == "phase":
                        if thinking_started:
                            render_streaming_thinking_end()
                            thinking_started = False
                        render_phase(data)
                    elif event_type == "iteration":
                        render_iteration(data)
                    elif event_type == "verify_result":
                        render_verify_result(data.passed, data.summary_lines)
                    elif event_type == "done":
                        render_info(data)
                    elif event_type == "thinking":
                        if not thinking_started:
                            render_streaming_thinking_start()
                            thinking_started = True
                        render_streaming_thinking(data)
                    elif event_type == "text":
                        if thinking_started:
                            render_streaming_thinking_end()
                            thinking_started = False
                        render_streaming_text(data)
                    elif event_type == "tool_start":
                        render_tool_start(data)
                    elif event_type == "tool_end":
                        render_tool_end(data)
                elif isinstance(event, AssistantResponse):
                    pass
        except KeyboardInterrupt:
            print("\n[interrupted]")

        if thinking_started:
            render_streaming_thinking_end()

    def _handle_dynamic_command(self, command: str) -> None:
        """Handle a slash command that needs access to live session state."""
        if command == "status":
            msg_count = len(self._messages)
            turns = self._tracker.turn_count
            tool_calls = self._tracker.total_tool_calls
            total = self._total_usage.total
            inp = self._total_usage.input_tokens
            out = self._total_usage.output_tokens
            render_info(
                f"messages: {msg_count}  |  turns: {turns}  |  "
                f"tool calls: {tool_calls}  |  tokens: {total:,} ({inp:,} in / {out:,} out)"
            )
        elif command == "tokens":
            inp = self._total_usage.input_tokens
            out = self._total_usage.output_tokens
            total = self._total_usage.total
            render_info(f"input: {inp:,}  |  output: {out:,}  |  total: {total:,}")
        elif command == "soul":
            content = self._load_identity_file("SOUL.md")
            render_info(content if content else "SOUL.md not found.")
        elif command == "identity":
            content = self._load_identity_file("IDENTITY.md")
            render_info(content if content else "IDENTITY.md not found.")
        elif command == "user":
            content = self._load_identity_file("USER.md")
            render_info(content if content else "USER.md not found.")
        elif command == "config":
            from harness.config.settings import Settings
            s = Settings()
            render_info(
                f"model: {s.agent.model_name}  |  "
                f"context_window: {s.agent.context_window:,}  |  "
                f"max_iterations: {s.research.max_iterations}  |  "
                f"nudge_interval: {s.agent.nudge_interval}"
            )
        elif command == "skills":
            if self._app is None:
                render_info("No application configured.")
                return
            from pathlib import Path
            skills_dir = Path(self._app._skills_dir).expanduser()
            if not skills_dir.exists() or not any(skills_dir.iterdir()):
                render_info("No skills loaded.")
                return
            lines = []
            for p in sorted(skills_dir.glob("*.md")):
                lines.append(f"- {p.stem}")
            render_info("Available Skills:\n" + "\n".join(lines) if lines else "No skills found.")
        elif command == "consolidate":
            self._run_consolidate()

    def _load_identity_file(self, filename: str) -> str:
        """Load an identity file from the app's memory directory."""
        if self._app is None:
            return ""
        from pathlib import Path
        path = Path(self._app._memory_dir).expanduser() / filename
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def _run_consolidate(self) -> None:
        """Run memory consolidation synchronously (called from REPL command)."""
        if self._app is None:
            render_info("No application configured.")
            return
        import asyncio
        try:
            from harness.memory.fact_store import FactStore
            from harness.memory.consolidator import MemoryConsolidator

            store = FactStore(self._app._episodic_db)
            store._create_tables()
            consolidator = MemoryConsolidator(
                fact_store=store,
                caller=self._app.caller,
            )
            loop = asyncio.get_event_loop()
            if loop.is_running():
                render_info("Cannot run consolidation from within an async context.")
                return
            report = loop.run_until_complete(consolidator.consolidate())
            render_info(
                f"Consolidation complete:\n"
                f"  merged: {report.facts_merged}\n"
                f"  demoted: {report.facts_demoted}\n"
                f"  deleted: {report.facts_deleted}\n"
                f"  scratchpad cleared: {report.scratchpad_cleared}"
            )
        except Exception as exc:
            render_error(f"Consolidation failed: {exc}")

    def _render_usage(self) -> None:
        """Print a compact token-usage summary."""
        inp = self._total_usage.input_tokens
        out = self._total_usage.output_tokens
        total = self._total_usage.total
        render_info(f"tokens: {total:,} ({inp:,} in / {out:,} out)")
