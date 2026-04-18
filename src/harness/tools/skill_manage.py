"""Skill management tools — create, view, and manage self-evolving skills."""

from __future__ import annotations

from harness.tools.base import ToolContext, ToolResult


class SkillManageTool:
    """Manage reusable skills (self-evolving knowledge)."""

    name = "skill_manage"
    description = (
        "Create, update, and manage reusable skills that capture patterns, "
        "workflows, and domain knowledge. Skills evolve over time — start "
        "with 'create', refine with 'patch', archive when obsolete.\n\n"
        "Actions:\n"
        "- create: Create a new skill (name + description + content)\n"
        "- patch: Update an existing skill's description or content\n"
        "- delete: Remove a skill entirely\n"
        "- list: List all skill names and descriptions\n\n"
        "WHEN TO CREATE A SKILL:\n"
        "- You repeated a multi-step pattern across several tool calls\n"
        "- An error-recovery sequence could be codified for future use\n"
        "- The user's project has specific conventions worth remembering\n"
        "- A debugging approach worked well and could help again\n\n"
        "SKILL CONTENT FORMAT:\n"
        "Write clear, actionable instructions. Include: when to apply, "
        "exact steps, edge cases to watch for."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "patch", "delete", "list"],
                "description": "Action to perform.",
            },
            "name": {
                "type": "string",
                "description": "Skill name (slug format, e.g. 'debug-pytest-imports')",
            },
            "description": {
                "type": "string",
                "description": "Short description of what the skill does.",
            },
            "content": {
                "type": "string",
                "description": "Full skill content (markdown). For 'create': required. For 'patch': optional (if set, replaces full content).",
            },
        },
        "required": ["action"],
    }
    is_concurrency_safe = True
    is_read_only = False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        action = input_data.get("action", "")
        name = input_data.get("name", "")
        description = input_data.get("description", "")
        content = input_data.get("content", "")

        try:
            from harness.memory.skill_memory import SkillMemory

            mem = SkillMemory(skills_dir=ctx.env.get("skills_dir", "~/.harness/skills"))

            if action == "list":
                skills = await mem.list_skills()
                if not skills:
                    return ToolResult(content="No skills created yet.")
                index = await mem.get_index()
                lines = [f"- **{n}**: {index.get(n, 'no description')}" for n in skills]
                return ToolResult(content="\n".join(lines))

            elif action == "create":
                if not name.strip():
                    return ToolResult(content="Skill name is required.", is_error=True)
                if not content.strip():
                    return ToolResult(content="Skill content is required.", is_error=True)
                await mem.create(name=name, description=description or name, content=content)
                return ToolResult(content=f"Created skill '{name}'.")

            elif action == "patch":
                if not name.strip():
                    return ToolResult(content="Skill name is required.", is_error=True)
                await mem.patch(
                    name=name,
                    new_description=description if description else None,
                    new_content=content if content else None,
                )
                parts = []
                if description:
                    parts.append("description")
                if content:
                    parts.append("content")
                return ToolResult(
                    content=f"Updated skill '{name}' ({', '.join(parts)})."
                )

            elif action == "delete":
                if not name.strip():
                    return ToolResult(content="Skill name is required.", is_error=True)
                from pathlib import Path

                skills_dir = Path(ctx.env.get("skills_dir", "~/.harness/skills")).expanduser()
                md_path = skills_dir / f"{name}.md"
                meta_path = skills_dir / f"{name}.meta.json"
                removed = False
                if md_path.exists():
                    md_path.unlink()
                    removed = True
                if meta_path.exists():
                    meta_path.unlink()
                    removed = True
                if removed:
                    return ToolResult(content=f"Deleted skill '{name}'.")
                return ToolResult(content=f"Skill '{name}' not found.", is_error=True)

            else:
                return ToolResult(content=f"Unknown action: {action}", is_error=True)

        except FileNotFoundError as e:
            return ToolResult(content=str(e), is_error=True)
        except Exception as e:
            return ToolResult(content=f"Failed to manage skill: {e}", is_error=True)


class SkillViewTool:
    """View the full content of a skill (progressive loading Tier 1)."""

    name = "skill_view"
    description = (
        "Load and view the full content of a specific skill. "
        "Use this after checking the skill index in the system prompt — "
        "if a skill seems relevant to your current task, load it with this tool "
        "to get the detailed instructions."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the skill to view.",
            },
        },
        "required": ["name"],
    }
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        name = input_data.get("name", "")
        if not name.strip():
            return ToolResult(content="Skill name is required.", is_error=True)

        try:
            from harness.memory.skill_memory import SkillMemory

            mem = SkillMemory(skills_dir=ctx.env.get("skills_dir", "~/.harness/skills"))
            skill = await mem.load(name)
            if skill is None:
                return ToolResult(content=f"Skill '{name}' not found.", is_error=True)

            lines = [f"# Skill: {skill['name']}", f"Status: {skill['status'].value}"]
            if skill.get("description"):
                lines.append(f"Description: {skill['description']}")
            lines.append(f"\n{skill['content']}")
            return ToolResult(content="\n".join(lines))
        except Exception as e:
            return ToolResult(content=f"Failed to load skill: {e}", is_error=True)
