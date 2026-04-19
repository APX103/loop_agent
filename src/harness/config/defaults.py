"""Frozen default configuration dataclasses for the Harness Agent."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentDefaults:
    """Default values for agent configuration."""

    model_name: str = "glm-4-plus"
    fallback_model: str = ""
    context_window: int = 128000
    max_thinking_tokens: int = 10000
    max_tool_concurrency: int = 10
    max_subagent_concurrency: int = 3
    autocompact_buffer: int = 13000
    max_autocompact_failures: int = 3
    nudge_interval: int = 5


@dataclass(frozen=True)
class MemoryDefaults:
    """Default values for memory configuration."""

    memory_dir: str = "~/.harness/memory"
    skills_dir: str = "~/.harness/skills"
    episodic_db: str = "~/.harness/episodic.db"
    user_model_dir: str = "~/.harness/user_model"
    memory_md_max_lines: int = 200
    working_facts_limit: int = 30
    working_facts_budget: int = 3000
    core_block_budget: int = 5000
    extraction_interval: int = 5
    extraction_model: str = ""
    consolidation_interval_hours: int = 24


@dataclass(frozen=True)
class EvolutionDefaults:
    """Default values for evolution configuration."""

    confidence_high: float = 0.8
    confidence_medium: float = 0.5
    skill_max_size_bytes: int = 15000
    tool_desc_max_chars: int = 500
    verified_threshold: int = 3
    degraded_threshold: int = 2
    archive_days: int = 30


# Module-level singleton instances
DEFAULTS = AgentDefaults()
MEMORY_DEFAULTS = MemoryDefaults()
EVOLUTION_DEFAULTS = EvolutionDefaults()


@dataclass(frozen=True)
class ResearchDefaults:
    """Default values for research loop configuration."""

    max_iterations: int = 10
    verify_timeout: int = 120
    research_max_turns: int = 15
    implement_max_turns: int = 20


RESEARCH_DEFAULTS = ResearchDefaults()


@dataclass(frozen=True)
class McpServerConfig:
    """Configuration for a single MCP server."""

    url: str = ""
    headers: dict = field(default_factory=dict)
