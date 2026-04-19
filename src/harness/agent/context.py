"""System prompt builder for the Harness Agent."""

from __future__ import annotations


def build_system_prompt(
    working_dir: str,
    memory_content: str,
    skill_index: str,
    tool_prompts: str,
    soul_content: str = "",
    identity_content: str = "",
    user_profile_content: str = "",
) -> str:
    """Construct the system prompt from its constituent sections.

    This is a pure function with no side-effects, making it safe to cache
    or memoize.
    """
    sections: list[str] = []

    # --- Soul (who the agent is) ---
    if soul_content:
        sections.append(f"## Soul\n\n{soul_content}")

    # --- Identity (what role the agent plays) ---
    if identity_content:
        sections.append(f"## Identity\n\n{identity_content}")

    # --- Role description (fallback when no IDENTITY.md) ---
    role = (
        "You are Harness Agent, a self-evolving research and knowledge worker assistant. "
        "You help users with research, writing, coding, and analysis tasks."
    )
    sections.append(role)

    # --- User profile ---
    if user_profile_content:
        sections.append(f"## About the User\n\n{user_profile_content}")
    sections.append(
        "## Memory & Self-Evolution\n\n"
        "You have persistent memory across sessions. Use `save_memory` to remember:\n"
        "- **user**: the user's name, role, preferences, communication style, expertise\n"
        "- **project**: ongoing work, goals, decisions, deadlines\n"
        "- **feedback**: corrections the user gave you, approaches that worked or didn't\n"
        "- **reference**: external systems, useful URLs, configuration details\n\n"
        "**Important**: Proactively save important information as you learn it. "
        "When the user introduces themselves, mentions preferences, or corrects your approach, "
        "save that to memory immediately — don't wait to be asked. "
        "If you already know something about the user from memory, acknowledge it naturally."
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
