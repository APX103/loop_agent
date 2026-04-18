"""Memory tools — save and search long-term memories."""

from __future__ import annotations

from harness.tools.base import ToolContext, ToolResult

_MEMORY_GUIDANCE = (
    "WHEN TO SAVE (save proactively, don't wait for the user to ask):\n"
    "- When the user tells you their name, role, or background\n"
    "- When you learn a preference (communication style, tools, workflow)\n"
    "- When the user corrects you (save the correction as feedback)\n"
    "- When you discover project context (goals, constraints, deadlines)\n"
    "- When a pattern repeats that could help in future sessions\n"
    "- When the user says 'remember this' or 'keep in mind'\n\n"
    "WHEN TO SEARCH:\n"
    "- When starting a new session to recall context\n"
    "- When the user references something from a past conversation\n"
    "- When you need context about the user or project\n\n"
    "CATEGORIES:\n"
    "- user: name, role, preferences, expertise, communication style\n"
    "- feedback: corrections, validated approaches, repeated mistakes\n"
    "- project: goals, decisions, constraints, deadlines, architecture\n"
    "- reference: external systems, URLs, configuration, useful resources"
)


class SaveMemoryTool:
    """Save important information to persistent memory."""

    name = "save_memory"
    description = (
        "Save important information to persistent memory. "
        "Actions: 'add' (append new memory), 'replace' (update existing), "
        "'remove' (delete a memory entry). "
        "Categories: user, feedback, project, reference. "
        "Proactively save important information as you learn it.\n\n"
        + _MEMORY_GUIDANCE
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "replace", "remove"],
                "description": "Action to perform. Default: add.",
            },
            "category": {
                "type": "string",
                "enum": ["user", "feedback", "project", "reference"],
                "description": "Memory category.",
            },
            "content": {
                "type": "string",
                "description": "For 'add': the information to remember. "
                "For 'replace': the new content (use 'old_content' for what to replace). "
                "For 'remove': the content to delete.",
            },
            "old_content": {
                "type": "string",
                "description": "Required for 'replace': the existing content to find and replace.",
            },
        },
        "required": ["category", "content"],
    }
    is_concurrency_safe = True
    is_read_only = False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        action = input_data.get("action", "add")
        category = input_data.get("category", "user")
        content = input_data.get("content", "")

        if not content.strip():
            return ToolResult(content="Empty content, nothing to save.", is_error=True)

        try:
            from harness.memory.prompt_memory import PromptMemory

            mem = PromptMemory(memory_dir=ctx.env.get("memory_dir", "~/.harness/memory"))

            if action == "add":
                await mem.save(category, content)
                return ToolResult(content=f"Saved to {category} memory.")
            elif action == "replace":
                old_content = input_data.get("old_content", "")
                if not old_content.strip():
                    return ToolResult(
                        content="'old_content' is required for replace action.",
                        is_error=True,
                    )
                await mem.replace(category, old_content, content)
                return ToolResult(content=f"Replaced in {category} memory.")
            elif action == "remove":
                await mem.remove(category, content)
                return ToolResult(content=f"Removed from {category} memory.")
            else:
                return ToolResult(content=f"Unknown action: {action}", is_error=True)
        except Exception as e:
            return ToolResult(content=f"Failed to save memory: {e}", is_error=True)


class SearchMemoryTool:
    """Search through episodic memory (past session archives)."""

    name = "search_memory"
    description = (
        "Search through past session archives and experiences. "
        "Use this to recall what happened in previous conversations, "
        "find patterns, or retrieve context from earlier work.\n\n"
        + _MEMORY_GUIDANCE
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query for past experiences",
            },
        },
        "required": ["query"],
    }
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        query = input_data.get("query", "")

        if not query.strip():
            return ToolResult(content="Empty query.", is_error=True)

        try:
            from harness.memory.episodic_memory import EpisodicMemory

            mem = EpisodicMemory(db_path=ctx.env.get("episodic_db", "~/.harness/episodic.db"))
            results = await mem.search(query)
            if not results:
                return ToolResult(content="No matching past experiences found.")
            lines = []
            for r in results:
                lines.append(f"- **Task**: {r['task_description']}")
                lines.append(f"  **Outcome**: {r['outcome']}")
                if r.get("summary"):
                    lines.append(f"  **Summary**: {r['summary']}")
            return ToolResult(content="\n".join(lines))
        except Exception as e:
            return ToolResult(content=f"Failed to search memory: {e}", is_error=True)
