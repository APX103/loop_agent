"""Tests for the configuration system."""

import textwrap
from pathlib import Path

from harness.config.defaults import (
    DEFAULTS,
    EVOLUTION_DEFAULTS,
    MEMORY_DEFAULTS,
    McpServerConfig,
)
from harness.config.settings import (
    AgentConfig,
    EvolutionConfig,
    McpConfig,
    MemoryConfig,
    Settings,
    load_settings,
)


class TestDefaults:
    def test_agent_defaults(self):
        d = DEFAULTS
        assert d.model_name == "glm-4-plus"
        assert d.fallback_model == ""
        assert d.context_window == 128000
        assert d.max_thinking_tokens == 10000
        assert d.max_tool_concurrency == 10
        assert d.max_subagent_concurrency == 3
        assert d.autocompact_buffer == 13000
        assert d.max_autocompact_failures == 3
        assert d.nudge_interval == 5

    def test_memory_defaults(self):
        d = MEMORY_DEFAULTS
        assert d.memory_dir == "~/.harness/memory"
        assert d.skills_dir == "~/.harness/skills"
        assert d.episodic_db == "~/.harness/episodic.db"
        assert d.user_model_dir == "~/.harness/user_model"
        assert d.memory_md_max_lines == 200

    def test_evolution_defaults(self):
        d = EVOLUTION_DEFAULTS
        assert d.confidence_high == 0.8
        assert d.confidence_medium == 0.5
        assert d.skill_max_size_bytes == 15000
        assert d.tool_desc_max_chars == 500
        assert d.verified_threshold == 3
        assert d.degraded_threshold == 2
        assert d.archive_days == 30


class TestSettingsDefaults:
    def test_settings_has_defaults(self):
        s = Settings()
        assert isinstance(s.agent, AgentConfig)
        assert isinstance(s.memory, MemoryConfig)
        assert isinstance(s.evolution, EvolutionConfig)
        assert isinstance(s.mcp, McpConfig)
        assert s.agent.model_name == "glm-4-plus"
        assert s.mcp.servers == {}


class TestLoadSettings:
    def test_missing_file_returns_defaults(self, tmp_path: Path):
        settings = load_settings(tmp_path / "nonexistent.toml")
        assert settings.agent.model_name == "glm-4-plus"
        assert settings.memory.memory_dir == "~/.harness/memory"
        assert settings.evolution.confidence_high == 0.8

    def test_none_path_returns_defaults(self):
        settings = load_settings(None)
        assert settings.agent.model_name == "glm-4-plus"

    def test_toml_overrides_defaults(self, tmp_path: Path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            textwrap.dedent("""\
                [agent]
                model_name = "gpt-4o"
                context_window = 200000

                [memory]
                memory_dir = "/custom/memory"

                [evolution]
                confidence_high = 0.95
                archive_days = 60
            """)
        )

        settings = load_settings(config_file)

        assert settings.agent.model_name == "gpt-4o"
        assert settings.agent.context_window == 200000
        # Other agent fields stay at default
        assert settings.agent.max_tool_concurrency == 10

        assert settings.memory.memory_dir == "/custom/memory"
        assert settings.memory.skills_dir == "~/.harness/skills"

        assert settings.evolution.confidence_high == 0.95
        assert settings.evolution.archive_days == 60

    def test_unknown_fields_are_ignored(self, tmp_path: Path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            textwrap.dedent("""\
                [agent]
                model_name = "test-model"
                unknown_field = "should be ignored"

                [unknown_section]
                foo = "bar"
            """)
        )

        settings = load_settings(config_file)
        assert settings.agent.model_name == "test-model"
        # No crash, unknown fields silently ignored

    def test_partial_override(self, tmp_path: Path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            textwrap.dedent("""\
                [agent]
                model_name = "deepseek-chat"
            """)
        )

        settings = load_settings(config_file)
        assert settings.agent.model_name == "deepseek-chat"
        assert settings.agent.fallback_model == ""
        assert settings.agent.context_window == 128000


class TestMcpConfig:
    def test_mcp_server_config_defaults(self):
        cfg = McpServerConfig()
        assert cfg.url == ""
        assert cfg.headers == {}

    def test_mcp_server_config_custom(self):
        cfg = McpServerConfig(
            url="https://example.com/mcp",
            headers={"Authorization": "Bearer xxx"},
        )
        assert cfg.url == "https://example.com/mcp"
        assert cfg.headers == {"Authorization": "Bearer xxx"}

    def test_load_mcp_servers_from_toml(self, tmp_path: Path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            textwrap.dedent("""\
                [mcp.servers.web-search]
                url = "https://example.com/mcp"
                headers = { Authorization = "Bearer xxx" }

                [mcp.servers.other]
                url = "https://other.example.com/mcp"
            """)
        )

        settings = load_settings(config_file)
        assert len(settings.mcp.servers) == 2
        assert settings.mcp.servers["web-search"].url == "https://example.com/mcp"
        assert settings.mcp.servers["web-search"].headers == {"Authorization": "Bearer xxx"}
        assert settings.mcp.servers["other"].url == "https://other.example.com/mcp"

    def test_mcp_defaults_when_no_config(self):
        settings = load_settings(None)
        assert settings.mcp.servers == {}

    def test_mcp_unknown_server_fields_ignored(self, tmp_path: Path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            textwrap.dedent("""\
                [mcp.servers.test]
                url = "https://example.com/mcp"
                unknown_field = "ignored"
            """)
        )

        settings = load_settings(config_file)
        assert settings.mcp.servers["test"].url == "https://example.com/mcp"
