"""Budget-aware system prompt builder with layer-aware memory injection."""

from __future__ import annotations

from dataclasses import dataclass, field

from harness.model.tokens import estimate_tokens


@dataclass
class LayerBudget:
    core_blocks: int = 5000
    working_facts: int = 3000
    skills_index: int = 1000
    prompt_memory: int = 1000
    identity_files: int = 2000
    tools: int = 2000
    base: int = 1000


def _truncate_to_budget(text: str, max_tokens: int) -> str:
    if not text:
        return text
    estimated = estimate_tokens(text)
    if estimated <= max_tokens:
        return text
    char_budget = max_tokens * 3
    truncated = text[:char_budget]
    return truncated + "\n... [truncated]"


def _trim_facts_to_budget(content: str, max_tokens: int) -> str:
    if not content:
        return content
    lines = content.strip().split("\n")
    total_chars = 0
    budget_chars = max_tokens * 3
    kept = []
    for line in lines:
        total_chars += len(line)
        if total_chars > budget_chars:
            break
        kept.append(line)
    if len(kept) < len(lines):
        return "\n".join(kept) + "\n... [truncated, more facts available via fact_manage]"
    return content


def build_budgeted_system_prompt(
    working_dir: str,
    core_blocks_content: str = "",
    top_facts_content: str = "",
    skill_index: str = "",
    tool_prompts: str = "",
    legacy_memory_content: str = "",
    soul_content: str = "",
    identity_content: str = "",
    user_profile_content: str = "",
    context_window: int = 128000,
    conversation_tokens: int = 0,
    budget: LayerBudget | None = None,
) -> str:
    if budget is None:
        budget = LayerBudget()

    sections: list[str] = []

    # Layer 0: Core blocks (never trimmed — always injected)
    if core_blocks_content:
        sections.append(f"## Core Memory\n\n{core_blocks_content}")

    # Legacy identity files (trimmed to budget)
    if soul_content:
        sections.append(
            f"## Soul\n\n{_truncate_to_budget(soul_content, budget.identity_files // 2)}"
        )
    if identity_content:
        sections.append(
            f"## Identity\n\n{_truncate_to_budget(identity_content, budget.identity_files // 2)}"
        )

    # Role description (fallback)
    role = (
        "You are Harness Agent, a self-evolving research and knowledge worker assistant. "
        "You help users with research, writing, coding, and analysis tasks."
    )
    sections.append(role)

    # User profile
    if user_profile_content:
        sections.append(
            f"## About the User\n\n{_truncate_to_budget(user_profile_content, budget.identity_files // 2)}"
        )

    # Memory & self-evolution instructions
    sections.append(
        "## Memory & Self-Evolution\n\n"
        "You have persistent memory across sessions:\n"
        "- **core_memory**: self-editable blocks (identity, user_model, soul, scratchpad) "
        "that are always in your context\n"
        "- **fact_manage**: granular facts with importance scores, searchable via FTS5\n"
        "- **save_memory**: legacy memory (still works)\n\n"
        "**Important**: Proactively save important information. "
        "Use `core_memory append` for incremental updates to your self-knowledge. "
        "Use `fact_manage add` for project-specific facts and observations."
    )

    # Tools (trimmed to budget)
    if tool_prompts:
        sections.append(
            f"## Available Tools\n\n{_truncate_to_budget(tool_prompts, budget.tools)}"
        )

    # Layer 1: Working facts (trimmed by count to fit budget)
    if top_facts_content:
        sections.append(
            f"## Key Facts\n\n{_trim_facts_to_budget(top_facts_content, budget.working_facts)}"
        )

    # Legacy prompt memory (trimmed to budget)
    if legacy_memory_content:
        sections.append(
            f"## Memory\n\n{_truncate_to_budget(legacy_memory_content, budget.prompt_memory)}"
        )

    # Skills index
    if skill_index:
        sections.append(
            f"## Skills\n\n{_truncate_to_budget(skill_index, budget.skills_index)}"
        )

    # Current context
    context_lines = [f"Working directory: {working_dir}"]
    sections.append(f"## Current Context\n\n" + "\n".join(context_lines))

    return "\n\n---\n\n".join(sections)
