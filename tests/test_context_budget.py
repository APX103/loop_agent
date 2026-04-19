"""Tests for the budget-aware system prompt builder."""

import pytest

from harness.agent.context_budget import (
    LayerBudget,
    build_budgeted_system_prompt,
    _truncate_to_budget,
    _trim_facts_to_budget,
)


class TestTruncateToBudget:
    def test_under_budget(self):
        text = "short text"
        result = _truncate_to_budget(text, 1000)
        assert result == "short text"

    def test_over_budget(self):
        text = "a" * 9000  # ~3000 tokens
        result = _truncate_to_budget(text, 1000)  # budget 1000 tokens = 3000 chars
        assert "truncated" in result
        assert len(result) <= 9000 + 50  # plus truncation marker

    def test_empty(self):
        assert _truncate_to_budget("", 100) == ""

    def test_exact_budget(self):
        text = "a" * 3000
        result = _truncate_to_budget(text, 1000)
        assert "truncated" not in result


class TestTrimFactsToBudget:
    def test_under_budget(self):
        content = "- Fact 1\n- Fact 2\n- Fact 3"
        result = _trim_facts_to_budget(content, 1000)
        assert result == content

    def test_over_budget(self):
        facts = "\n".join(f"- Fact number {i} with some detail" for i in range(100))
        result = _trim_facts_to_budget(facts, 10)
        assert "truncated" in result
        assert "more facts available" in result

    def test_empty(self):
        assert _trim_facts_to_budget("", 100) == ""


class TestBuildBudgetedSystemPrompt:
    def test_basic_assembly(self):
        result = build_budgeted_system_prompt(
            working_dir="/test",
            core_blocks_content="### identity\nYou are a researcher.",
        )
        assert "Core Memory" in result
        assert "You are a researcher" in result
        assert "/test" in result

    def test_no_core_blocks(self):
        result = build_budgeted_system_prompt(working_dir="/test")
        assert "Core Memory" not in result

    def test_identity_files_injected(self):
        result = build_budgeted_system_prompt(
            working_dir="/test",
            soul_content="Be concise.",
            identity_content="You are a coding assistant.",
            user_profile_content="Name: Jay",
        )
        assert "Soul" in result
        assert "Be concise" in result
        assert "Identity" in result
        assert "About the User" in result
        assert "Jay" in result

    def test_legacy_memory_injected(self):
        result = build_budgeted_system_prompt(
            working_dir="/test",
            legacy_memory_content="- [user] Some preference",
        )
        assert "Some preference" in result

    def test_tools_injected(self):
        result = build_budgeted_system_prompt(
            working_dir="/test",
            tool_prompts="read_file: Read a file.\nbash: Run a command.",
        )
        assert "Available Tools" in result

    def test_skills_injected(self):
        result = build_budgeted_system_prompt(
            working_dir="/test",
            skill_index="- [search]: Search the web",
        )
        assert "Skills" in result

    def test_working_facts_injected(self):
        result = build_budgeted_system_prompt(
            working_dir="/test",
            top_facts_content="#1 [5] User prefers Python\n#2 [3] Project deadline is Friday",
        )
        assert "Key Facts" in result
        assert "Python" in result

    def test_memory_instructions_present(self):
        result = build_budgeted_system_prompt(working_dir="/test")
        assert "core_memory" in result
        assert "fact_manage" in result

    def test_role_description_present(self):
        result = build_budgeted_system_prompt(working_dir="/test")
        assert "Harness Agent" in result


class TestLayerBudget:
    def test_defaults(self):
        budget = LayerBudget()
        assert budget.core_blocks == 5000
        assert budget.working_facts == 3000

    def test_custom_budget(self):
        budget = LayerBudget(core_blocks=1000, working_facts=500)
        assert budget.core_blocks == 1000
