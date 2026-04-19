"""ResearchLoop — autonomous research-implement-verify iteration loop."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any

from harness.agent.loop import QueryLoop
from harness.config.settings import Settings
from harness.evolution.gepa.trajectory import Trajectory, TrajectoryPoint
from harness.model.caller import ModelCaller
from harness.model.schemas import AssistantResponse, Message
from harness.research.goalspec import GoalSpec
from harness.research.verifier import VerifyResult, run_verification
from harness.subagent.agents import AgentType
from harness.subagent.orchestrator import SubagentOrchestrator
from harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

PHASE_RESEARCH = "research"
PHASE_IMPLEMENT = "implement"
PHASE_VERIFY = "verify"
PHASE_DECIDE = "decide"


class ResearchLoop:
    """Autonomous research loop that iterates until a goal is verified.

    Phases per iteration:
      - RESEARCH: read-only tools (EXPLORE agent type)
      - IMPLEMENT: full tools (GENERAL agent type)
      - VERIFY: runs the verification command directly
      - DECIDE: evaluates results and decides next action
    """

    def __init__(
        self,
        goalspec: GoalSpec,
        settings: Settings,
        caller: ModelCaller,
        registry: ToolRegistry,
        working_dir: str,
        orchestrator: SubagentOrchestrator | None = None,
    ) -> None:
        self._goalspec = goalspec
        self._settings = settings
        self._caller = caller
        self._registry = registry
        self._working_dir = working_dir

        if orchestrator is None:
            self._orchestrator = SubagentOrchestrator(
                settings=settings,
                caller=caller,
                parent_registry=registry,
                working_dir=working_dir,
            )
        else:
            self._orchestrator = orchestrator

        self._trajectory = Trajectory(
            task_description=goalspec.objective,
            outcome="in_progress",
        )
        self._iteration: int = 0

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    async def run(
        self,
        initial_context: str = "",
    ) -> AsyncGenerator[tuple[str, Any] | AssistantResponse, None]:
        """Execute the research loop, yielding streaming events.

        Uses asyncio.Queue internally to avoid nested async generator issues.
        """
        queue: asyncio.Queue[tuple[str, Any] | AssistantResponse | None] = asyncio.Queue()
        task = asyncio.create_task(self._execute(queue, initial_context))

        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def _execute(
        self,
        queue: asyncio.Queue,
        initial_context: str,
    ) -> None:
        """Internal execution that puts events into the queue."""
        try:
            await queue.put(("phase", PHASE_RESEARCH))
            self._iteration = 1
            await queue.put(("iteration", self._iteration))

            research_context = self._build_research_prompt(initial_context)
            research_response = await self._run_phase(
                AgentType.EXPLORE, research_context, queue
            )
            research_summary = research_response.text if research_response else "No research output."

            while self._iteration <= self._goalspec.max_iterations:
                # --- Implement ---
                await queue.put(("phase", PHASE_IMPLEMENT))

                implement_prompt = self._build_implement_prompt(research_summary)
                implement_response = await self._run_phase(
                    AgentType.GENERAL, implement_prompt, queue
                )

                implement_summary = (
                    implement_response.text if implement_response else "No implementation output."
                )

                self._trajectory.points.append(
                    TrajectoryPoint(
                        turn=self._iteration,
                        action="implement",
                        input_summary=implement_prompt[:200],
                        output_summary=implement_summary[:500],
                        success=False,
                    )
                )

                # --- Verify ---
                await queue.put(("phase", PHASE_VERIFY))

                if not self._goalspec.verification_command:
                    self._trajectory.points[-1].success = True
                    self._trajectory.outcome = "success"
                    await queue.put(("done", _build_final_report(self._trajectory, "No verification command; assuming goal met.")))
                    return

                verify_result = await run_verification(
                    command=self._goalspec.verification_command,
                    working_dir=self._working_dir,
                    timeout=self._settings.research.verify_timeout,
                )
                await queue.put(("verify_result", verify_result))

                self._trajectory.points.append(
                    TrajectoryPoint(
                        turn=self._iteration,
                        action="verify",
                        input_summary=self._goalspec.verification_command,
                        output_summary=f"exit={verify_result.exit_code}, passed={verify_result.passed}",
                        success=verify_result.passed,
                        error=None if verify_result.passed else verify_result.summary_lines[0] if verify_result.summary_lines else "unknown failure",
                    )
                )

                if verify_result.passed:
                    self._trajectory.points[-2].success = True
                    self._trajectory.outcome = "success"
                    await queue.put(("done", _build_final_report(self._trajectory, "All verification passed!")))
                    return

                # --- Decide ---
                await queue.put(("phase", PHASE_DECIDE))
                failure_context = verify_result.format_for_agent()
                research_summary = (
                    f"Previous attempt failed verification.\n\n"
                    f"{failure_context}\n\n"
                    f"Failure analysis:\n{self._trajectory.failure_analysis()}\n\n"
                    "Please analyze the failures and form a new strategy. "
                    "Focus on what went wrong and how to fix it."
                )

                self._iteration += 1
                await queue.put(("iteration", self._iteration))
                await queue.put(("phase", PHASE_RESEARCH))

                research_response = await self._run_phase(
                    AgentType.EXPLORE, research_summary, queue
                )
                research_summary = (
                    research_response.text if research_response else "No research output."
                )

            self._trajectory.outcome = "max_iterations_reached"
            await queue.put((
                "done",
                _build_final_report(
                    self._trajectory,
                    f"Reached maximum iterations ({self._goalspec.max_iterations}) "
                    f"without passing verification.",
                ),
            ))
        except Exception:
            logger.exception("Research loop execution failed")
            await queue.put(("done", "Research loop failed with an error."))
        finally:
            await queue.put(None)

    async def _run_phase(
        self,
        agent_type: AgentType,
        prompt: str,
        queue: asyncio.Queue,
    ) -> AssistantResponse | None:
        """Run a sub-agent for one phase, forwarding streaming events to queue."""
        from harness.agent.identity import load_identity
        from harness.agent.soul import load_soul
        from harness.agent.user_profile import load_user_profile

        soul_content = load_soul(self._working_dir)
        identity_content = load_identity(self._working_dir)
        user_profile_content = load_user_profile(self._working_dir)
        filtered_registry = self._orchestrator._build_filtered_registry(agent_type)
        loop = QueryLoop(
            settings=self._settings,
            caller=self._caller,
            registry=filtered_registry,
            working_dir=self._working_dir,
            soul_content=soul_content,
            identity_content=identity_content,
            user_profile_content=user_profile_content,
        )

        final_response: AssistantResponse | None = None
        async for event in loop.run(prompt):
            if isinstance(event, tuple):
                await queue.put(event)
            else:
                final_response = event

        return final_response

    def _build_research_prompt(self, extra_context: str) -> str:
        parts = [
            "You are in the RESEARCH phase of an autonomous research loop.",
            "",
            self._goalspec.format_for_agent(),
            "",
            "Your task: Research the codebase and any relevant web resources to understand "
            "the current state and form a strategy for achieving the goal.",
            "",
            "Output a clear strategy with specific steps. Identify which files need to "
            "be created or modified and what changes are needed.",
        ]
        if extra_context:
            parts.append(f"\nAdditional context:\n{extra_context}")
        return "\n".join(parts)

    def _build_implement_prompt(self, research_summary: str) -> str:
        parts = [
            "You are in the IMPLEMENT phase of an autonomous research loop.",
            "",
            self._goalspec.format_for_agent(),
            "",
            "## Research Summary\n",
            research_summary,
            "",
            "Your task: Implement the changes described in the research summary. "
            "Make the minimum necessary changes to satisfy all success criteria.",
            "",
            "After making changes, do NOT run the verification command yourself -- "
            "it will be run automatically.",
        ]
        return "\n".join(parts)


def _build_final_report(trajectory: Trajectory, conclusion: str) -> str:
    parts = [
        "## Research Loop Complete",
        f"**Outcome**: {trajectory.outcome}",
        f"**Iterations**: {len([p for p in trajectory.points if p.action == 'implement'])}",
        "",
        f"**Conclusion**: {conclusion}",
        "",
    ]

    failures = trajectory.find_failure_points()
    if failures:
        parts.append("### Failure Analysis")
        parts.append(trajectory.failure_analysis())
    else:
        parts.append("### No failures detected.")

    return "\n".join(parts)
