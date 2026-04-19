"""Settings dataclasses and TOML-based configuration loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.config.defaults import (
    DEFAULTS,
    EVOLUTION_DEFAULTS,
    MEMORY_DEFAULTS,
    McpServerConfig,
    RESEARCH_DEFAULTS,
)

try:
    import tomllib  # Python 3.11+
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]


# --- Individual config dataclasses ---


@dataclass
class AgentConfig:
    """Mutable agent configuration."""

    model_name: str = DEFAULTS.model_name
    fallback_model: str = DEFAULTS.fallback_model
    context_window: int = DEFAULTS.context_window
    max_thinking_tokens: int = DEFAULTS.max_thinking_tokens
    max_tool_concurrency: int = DEFAULTS.max_tool_concurrency
    max_subagent_concurrency: int = DEFAULTS.max_subagent_concurrency
    autocompact_buffer: int = DEFAULTS.autocompact_buffer
    max_autocompact_failures: int = DEFAULTS.max_autocompact_failures
    nudge_interval: int = DEFAULTS.nudge_interval


@dataclass
class MemoryConfig:
    """Mutable memory configuration."""

    memory_dir: str = MEMORY_DEFAULTS.memory_dir
    skills_dir: str = MEMORY_DEFAULTS.skills_dir
    episodic_db: str = MEMORY_DEFAULTS.episodic_db
    user_model_dir: str = MEMORY_DEFAULTS.user_model_dir
    memory_md_max_lines: int = MEMORY_DEFAULTS.memory_md_max_lines
    working_facts_limit: int = MEMORY_DEFAULTS.working_facts_limit
    working_facts_budget: int = MEMORY_DEFAULTS.working_facts_budget
    core_block_budget: int = MEMORY_DEFAULTS.core_block_budget
    extraction_interval: int = MEMORY_DEFAULTS.extraction_interval
    extraction_model: str = MEMORY_DEFAULTS.extraction_model
    consolidation_interval_hours: int = MEMORY_DEFAULTS.consolidation_interval_hours


@dataclass
class EvolutionConfig:
    """Mutable evolution configuration."""

    confidence_high: float = EVOLUTION_DEFAULTS.confidence_high
    confidence_medium: float = EVOLUTION_DEFAULTS.confidence_medium
    skill_max_size_bytes: int = EVOLUTION_DEFAULTS.skill_max_size_bytes
    tool_desc_max_chars: int = EVOLUTION_DEFAULTS.tool_desc_max_chars
    verified_threshold: int = EVOLUTION_DEFAULTS.verified_threshold
    degraded_threshold: int = EVOLUTION_DEFAULTS.degraded_threshold
    archive_days: int = EVOLUTION_DEFAULTS.archive_days


@dataclass
class McpConfig:
    """Mutable MCP server configuration."""

    servers: dict[str, McpServerConfig] = field(default_factory=dict)


@dataclass
class ResearchConfig:
    """Mutable research loop configuration."""

    max_iterations: int = RESEARCH_DEFAULTS.max_iterations
    verify_timeout: int = RESEARCH_DEFAULTS.verify_timeout
    research_max_turns: int = RESEARCH_DEFAULTS.research_max_turns
    implement_max_turns: int = RESEARCH_DEFAULTS.implement_max_turns


# --- Composite Settings ---


@dataclass
class Settings:
    """Top-level settings composing all configuration sections."""

    agent: AgentConfig = field(default_factory=AgentConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    mcp: McpConfig = field(default_factory=McpConfig)


# --- Allowed field names per section (used to reject unknown keys) ---

_AGENT_FIELDS = set(AgentConfig.__dataclass_fields__.keys())
_MEMORY_FIELDS = set(MemoryConfig.__dataclass_fields__.keys())
_EVOLUTION_FIELDS = set(EvolutionConfig.__dataclass_fields__.keys())
_RESEARCH_FIELDS = set(ResearchConfig.__dataclass_fields__.keys())
_MCP_SERVER_FIELDS = set(McpServerConfig.__dataclass_fields__.keys())


# --- TOML loader ---


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from a TOML file.

    If *path* is ``None`` or the file does not exist, returns a ``Settings``
    instance with all defaults.  Unknown keys in the TOML file are silently
    ignored.
    """
    data: dict[str, Any] = {}

    if path is not None and path.exists():
        with open(path, "rb") as f:
            data = tomllib.load(f)

    # Build AgentConfig from [agent] section
    agent_data = data.get("agent", {})
    agent_kwargs = {k: v for k, v in agent_data.items() if k in _AGENT_FIELDS}
    agent = AgentConfig(**agent_kwargs)

    # Build MemoryConfig from [memory] section
    memory_data = data.get("memory", {})
    memory_kwargs = {k: v for k, v in memory_data.items() if k in _MEMORY_FIELDS}
    memory = MemoryConfig(**memory_kwargs)

    # Build EvolutionConfig from [evolution] section
    evolution_data = data.get("evolution", {})
    evolution_kwargs = {k: v for k, v in evolution_data.items() if k in _EVOLUTION_FIELDS}
    evolution = EvolutionConfig(**evolution_kwargs)

    # Build ResearchConfig from [research] section
    research_data = data.get("research", {})
    research_kwargs = {k: v for k, v in research_data.items() if k in _RESEARCH_FIELDS}
    research = ResearchConfig(**research_kwargs)

    # Build McpConfig from [mcp.servers.<name>] sections
    mcp_servers: dict[str, McpServerConfig] = {}
    mcp_data = data.get("mcp", {})
    servers_data = mcp_data.get("servers", {})
    if isinstance(servers_data, dict):
        for server_name, server_data in servers_data.items():
            if isinstance(server_data, dict):
                server_kwargs = {
                    k: v for k, v in server_data.items() if k in _MCP_SERVER_FIELDS
                }
                mcp_servers[server_name] = McpServerConfig(**server_kwargs)
    mcp = McpConfig(servers=mcp_servers)

    return Settings(agent=agent, memory=memory, evolution=evolution, research=research, mcp=mcp)
