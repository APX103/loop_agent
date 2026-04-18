"""Interactive REPL for the Harness Agent."""

from __future__ import annotations

import logging
from collections.abc import Callable, Awaitable
from typing import AsyncGenerator

import prompt_toolkit
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory

from harness.agent.loop import QueryLoop
from harness.cli.commands import handle_slash_command
from harness.cli.renderer import render_response, render_error, render_info, render_thinking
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
    ) -> None:
        """Initialise the REPL.

        Parameters
        ----------
        query_loop_factory:
            An async callable that returns a fresh ``QueryLoop`` instance.
            If ``None``, the REPL will still start but cannot process agent
            queries (useful for testing the command layer alone).
        """
        self._query_loop_factory = query_loop_factory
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

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run_agent(self, user_input: str) -> None:
        """Run the agent loop for a single user input and render results."""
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
            response: AssistantResponse
            async for response in loop.run(
                user_input,
                existing_messages=self._messages,
                existing_tracker=self._tracker,
                existing_usage=self._total_usage,
            ):
                # Track usage
                self._total_usage.input_tokens += response.usage.input_tokens
                self._total_usage.output_tokens += response.usage.output_tokens

                # Render thinking content (before response)
                if response.thinking:
                    render_thinking(response.thinking)

                # Render text content
                if response.text:
                    render_response(response.text)

            # Show token usage after the full loop completes
            self._render_usage()
        except Exception as exc:
            logger.exception("Agent loop failed")
            render_error(str(exc))

    def _render_usage(self) -> None:
        """Print a compact token-usage summary."""
        inp = self._total_usage.input_tokens
        out = self._total_usage.output_tokens
        total = self._total_usage.total
        render_info(f"tokens: {total:,} ({inp:,} in / {out:,} out)")
