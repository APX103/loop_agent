"""Memory tools — save and search long-term memories."""

from __future__ import annotations

from harness.tools.base import ToolContext, ToolResult


class SaveMemoryTool:
    """Save important information to persistent memory.

    Use this to remember facts about the user, project context,
    preferences, and anything that should persist across sessions.
    """

    name = "save_memory"
    description = (
        "Save important information to persistent memory that persists across sessions. "
        "Use this proactively when you learn something about the user (name, role, preferences), "
        "discover project context, or identify reusable patterns. "
        "Memories are loaded automatically in future sessions."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "description": "Memory category: user, feedback, project, or reference",
                "enum": ["user", "feedback", "project", "reference"],
            },
            "content": {
                "type": "string",
                "description": "The information to remember",
            },
        },
        "required": ["category", "content"],
    }
    is_concurrency_safe = True
    is_read_only = False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        category = input_data.get("category", "user")
        content = input_data.get("content", "")

        if not content.strip():
            return ToolResult(content="Empty content, nothing to save.", is_error=True)

        try:
            from harness.memory.prompt_memory import PromptMemory

            mem = PromptMemory(memory_dir=ctx.env.get("memory_dir", "~/.harness/memory"))
            await mem.save(category, content)
            return ToolResult(content=f"Saved to {category} memory.")
        except Exception as e:
            return ToolResult(content=f"Failed to save memory: {e}", is_error=True)


class SearchMemoryTool:
    """Search through episodic memory (past session archives)."""

    name = "search_memory"
    description = (
        "Search through past session archives and experiences. "
        "Use this to recall what happened in previous conversations, "
        "find patterns, or retrieve context from earlier work."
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
