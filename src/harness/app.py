"""HarnessApp — wires together all agent components."""

from __future__ import annotations

import logging
from pathlib import Path

from harness.agent.loop import QueryLoop
from harness.config.settings import Settings
from harness.memory.loader import MemoryLoader
from harness.research.goalspec import GoalSpec
from harness.research.loop import ResearchLoop
from harness.subagent.orchestrator import SubagentOrchestrator
from harness.model.caller import ModelCaller
from harness.tools.files import ReadFileTool, WriteFileTool, EditFileTool
from harness.tools.mcp.adapter import MCPToolAdapter
from harness.tools.mcp.client import MCPClient
from harness.tools.memory import SaveMemoryTool, SearchMemoryTool
from harness.tools.shell import BashTool, GlobTool, GrepTool
from harness.tools.skill_manage import SkillManageTool, SkillViewTool
from harness.tools.core_memory import CoreMemoryTool, FactManageTool
from harness.tools.web import WebFetchTool
from harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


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
        self._mcp_clients: list[MCPClient] = []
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

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def orchestrator(self) -> SubagentOrchestrator:
        """Lazily create the sub-agent orchestrator."""
        if not hasattr(self, "_orchestrator"):
            self._orchestrator = SubagentOrchestrator(
                settings=self._settings,
                caller=self._caller,
                parent_registry=self._registry,
                working_dir=self._working_dir,
            )
        return self._orchestrator

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def _register_builtin_tools(self) -> None:
        """Register all built-in tools (excluding web_search, provided via MCP)."""
        self._registry.register(ReadFileTool())
        self._registry.register(WriteFileTool())
        self._registry.register(EditFileTool())
        self._registry.register(BashTool())
        self._registry.register(GlobTool())
        self._registry.register(GrepTool())
        self._registry.register(WebFetchTool())
        self._registry.register(SaveMemoryTool())
        self._registry.register(SearchMemoryTool())
        self._registry.register(SkillManageTool())
        self._registry.register(SkillViewTool())
        self._registry.register(CoreMemoryTool())
        self._registry.register(FactManageTool())

    # ------------------------------------------------------------------
    # Query loop creation
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Async initialization: run migration, connect to MCP servers, register tools."""
        from harness.memory.migration import migrate_memory
        try:
            await migrate_memory(self._memory_dir, self._episodic_db)
        except Exception:
            logger.warning("Memory migration failed (non-fatal)", exc_info=True)
        await self._register_mcp_tools()

    async def _register_mcp_tools(self) -> None:
        """Connect to configured MCP servers and register discovered tools."""
        if not self._settings.mcp.servers:
            logger.debug("No MCP servers configured, skipping MCP tool registration")
            return

        for server_name, server_config in self._settings.mcp.servers.items():
            if not server_config.url:
                logger.warning(
                    "MCP server '%s' has no URL configured, skipping", server_name
                )
                continue

            client = MCPClient(
                url=server_config.url,
                headers=dict(server_config.headers) if server_config.headers else {},
            )
            try:
                tools = await client.connect()
                for tool_info in tools:
                    adapter = MCPToolAdapter(client, tool_info)
                    self._registry.register(adapter)
                self._mcp_clients.append(client)
                logger.info(
                    "Registered %d MCP tools from server '%s'",
                    len(tools),
                    server_name,
                )
            except Exception:
                logger.exception(
                    "Failed to connect to MCP server '%s' at %s",
                    server_name,
                    server_config.url,
                )

    async def create_query_loop(self) -> QueryLoop:
        """Create a fully-wired ``QueryLoop`` instance.

        Loads prompt content, soul, skill index, core blocks, and facts from
        memory, then assembles the query loop with all components.
        """
        from harness.agent.identity import load_identity
        from harness.agent.soul import load_soul
        from harness.agent.user_profile import load_user_profile
        from harness.memory.core_blocks import CoreBlocks
        from harness.memory.fact_store import FactStore
        from harness.memory.extractor import FactExtractor

        memory_content = await self._memory_loader.load_prompt_content()
        skill_index = await self._memory_loader.format_skill_index()
        soul_content = load_soul(self._memory_dir)
        identity_content = load_identity(self._memory_dir)
        user_profile_content = load_user_profile(self._memory_dir)

        # Layered memory components
        core_blocks = CoreBlocks(self._episodic_db)
        core_blocks._create_tables()
        fact_store = FactStore(self._episodic_db)
        fact_store._create_tables()

        await core_blocks.initialize_defaults()
        core_blocks_content = await core_blocks.format_for_prompt()

        top_facts = await fact_store.get_top_facts(
            limit=self._settings.memory.working_facts_limit,
        )
        top_facts_content = "\n".join(
            f"- [{f.importance}] ({f.category}) {f.content}" for f in top_facts
        )

        extraction_model = self._settings.memory.extraction_model or None
        fact_extractor = FactExtractor(
            caller=self._caller,
            extraction_model=extraction_model,
        )

        return QueryLoop(
            settings=self._settings,
            caller=self._caller,
            registry=self._registry,
            working_dir=self._working_dir,
            memory_content=memory_content,
            skill_index=skill_index,
            soul_content=soul_content,
            identity_content=identity_content,
            user_profile_content=user_profile_content,
            memory_dir=self._memory_dir,
            episodic_db=self._episodic_db,
            skills_dir=self._skills_dir,
            core_blocks_content=core_blocks_content,
            top_facts_content=top_facts_content,
            fact_store=fact_store,
            core_blocks=core_blocks,
            fact_extractor=fact_extractor,
        )

    # ------------------------------------------------------------------
    # Research loop creation
    # ------------------------------------------------------------------

    async def create_research_loop(self, goalspec: GoalSpec) -> ResearchLoop:
        """Create a fully-wired ``ResearchLoop`` instance."""
        return ResearchLoop(
            goalspec=goalspec,
            settings=self._settings,
            caller=self._caller,
            registry=self._registry,
            working_dir=self._working_dir,
            orchestrator=self.orchestrator,
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Clean up resources."""
        for client in self._mcp_clients:
            try:
                await client.close()
            except Exception:
                pass
        self._mcp_clients.clear()
        self._memory_loader.close()
        await self._caller.close()
