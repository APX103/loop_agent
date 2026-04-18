"""HarnessApp — wires together all agent components."""

from __future__ import annotations

import os
from pathlib import Path

from harness.agent.loop import QueryLoop
from harness.config.settings import Settings
from harness.memory.loader import MemoryLoader
from harness.model.caller import ModelCaller
from harness.tools.files import ReadFileTool, WriteFileTool, EditFileTool
from harness.tools.shell import BashTool, GlobTool, GrepTool
from harness.tools.web import WebFetchTool, WebSearchTool
from harness.tools.registry import ToolRegistry


class HarnessApp:
    """Top-level application that assembles all agent components."""

    def __init__(
        self,
        working_dir: str = ".",
        memory_dir: str = "",
        skills_dir: str = "",
        episodic_db: str = "",
        api_key: str = "",
        base_url: str = "",
        settings: Settings | None = None,
    ) -> None:
        # Expand paths
        self._working_dir = str(Path(working_dir).resolve())

        if not memory_dir:
            memory_dir = "~/.harness/memory"
        if not skills_dir:
            skills_dir = "~/.harness/skills"
        if not episodic_db:
            episodic_db = "~/.harness/episodic.db"

        self._memory_dir = str(Path(memory_dir).expanduser())
        self._skills_dir = str(Path(skills_dir).expanduser())
        self._episodic_db = str(Path(episodic_db).expanduser())
        self._api_key = api_key
        self._base_url = base_url
        self._settings = settings or Settings()

        # Build components
        self._registry = ToolRegistry()
        self._register_builtin_tools()
        self._caller = ModelCaller(
            settings=self._settings,
            api_key=self._api_key,
            base_url=self._base_url,
        )
        self._memory_loader = MemoryLoader(
            memory_dir=self._memory_dir,
            skills_dir=self._skills_dir,
            episodic_db=self._episodic_db,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def working_dir(self) -> str:
        return self._working_dir

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def caller(self) -> ModelCaller:
        return self._caller

    @property
    def memory_loader(self) -> MemoryLoader:
        return self._memory_loader

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def _register_builtin_tools(self) -> None:
        """Register all 8 built-in tools."""
        self._registry.register(ReadFileTool())
        self._registry.register(WriteFileTool())
        self._registry.register(EditFileTool())
        self._registry.register(BashTool())
        self._registry.register(GlobTool())
        self._registry.register(GrepTool())
        self._registry.register(WebFetchTool())
        self._registry.register(WebSearchTool())

    # ------------------------------------------------------------------
    # Query loop creation
    # ------------------------------------------------------------------

    async def create_query_loop(self) -> QueryLoop:
        """Create a fully-wired ``QueryLoop`` instance.

        Loads prompt content and skill index from memory, then assembles
        the query loop with all components.
        """
        memory_content = await self._memory_loader.load_prompt_content()
        skill_index = await self._memory_loader.format_skill_index()

        return QueryLoop(
            settings=self._settings,
            caller=self._caller,
            registry=self._registry,
            working_dir=self._working_dir,
            memory_content=memory_content,
            skill_index=skill_index,
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Clean up resources."""
        self._memory_loader.close()
        await self._caller.close()
