"""Tests for sub-agent orchestration — agent types and tool filtering."""

from harness.subagent.agents import AGENT_TYPES, AgentType


class TestAgentTypes:
    def test_agent_types_defined(self) -> None:
        """All 4 agent types are present in AGENT_TYPES."""
        assert AgentType.GENERAL in AGENT_TYPES
        assert AgentType.EXPLORE in AGENT_TYPES
        assert AgentType.PLAN in AGENT_TYPES
        assert AgentType.VERIFY in AGENT_TYPES

    def test_explore_agent_read_only_tools(self) -> None:
        """Explore agent has only read-only tools (no write_file, edit_file, bash)."""
        explore = AGENT_TYPES[AgentType.EXPLORE]
        forbidden = {"bash", "write_file", "edit_file"}
        for tool in explore.allowed_tools:
            assert tool not in forbidden, f"Explore agent should not have '{tool}'"
        # Should have read-only tools
        assert "read_file" in explore.allowed_tools
        assert "glob" in explore.allowed_tools
        assert "grep" in explore.allowed_tools

    def test_general_agent_all_tools(self) -> None:
        """General agent has more tools than explore."""
        general = AGENT_TYPES[AgentType.GENERAL]
        explore = AGENT_TYPES[AgentType.EXPLORE]
        assert len(general.allowed_tools) > len(explore.allowed_tools)
        # General should include write tools
        assert "bash" in general.allowed_tools
        assert "write_file" in general.allowed_tools
        assert "edit_file" in general.allowed_tools

    def test_verify_agent_tools(self) -> None:
        """Verify agent has bash plus read tools."""
        verify = AGENT_TYPES[AgentType.VERIFY]
        assert "bash" in verify.allowed_tools
        assert "read_file" in verify.allowed_tools
        assert "glob" in verify.allowed_tools
        assert "grep" in verify.allowed_tools
        # Verify should NOT have write tools
        assert "write_file" not in verify.allowed_tools
        assert "edit_file" not in verify.allowed_tools

    def test_plan_agent_max_turns(self) -> None:
        """Plan agent should have a low max_turns."""
        plan = AGENT_TYPES[AgentType.PLAN]
        assert plan.max_turns == 5

    def test_general_agent_max_turns(self) -> None:
        """General agent should have max_turns=20."""
        general = AGENT_TYPES[AgentType.GENERAL]
        assert general.max_turns == 20
