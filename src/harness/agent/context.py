"""System prompt builder for the Harness Agent."""

from __future__ import annotations


def build_system_prompt(
    working_dir: str,
    memory_content: str,
    skill_index: str,
    tool_prompts: str,
) -> str:
    """Construct the system prompt from its constituent sections.

    This is a pure function with no side-effects, making it safe to cache
    or memoize.
    """
    sections: list[str] = []

    # --- Role description ---
    sections.append(
        "You are Harness Agent, an AI coding assistant. "
        "You help users with software engineering tasks by reading, writing, "
        "and executing code, searching codebases, and answering questions."
    )

    # --- Tools ---
    if tool_prompts:
        sections.append(f"## Available Tools\n\n{tool_prompts}")

    # --- Memory ---
    if memory_content:
        sections.append(f"## Memory\n\n{memory_content}")

    # --- Skills ---
    if skill_index:
        sections.append(f"## Skills\n\n{skill_index}")

    # --- Current context ---
    context_lines = [f"Working directory: {working_dir}"]
    sections.append(f"## Current Context\n\n" + "\n".join(context_lines))

    return "\n\n---\n\n".join(sections)
