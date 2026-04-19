"""Core Memory Tools — agent tools for self-managing memory blocks and facts."""

from __future__ import annotations

from harness.tools.base import ToolContext, ToolResult


class CoreMemoryTool:
    """Read, write, append, and manage core memory blocks."""

    name = "core_memory"
    description = (
        "Manage your core memory blocks — self-editable sections that persist across sessions.\n\n"
        "Blocks:\n"
        "- identity: your role, capabilities, and behavioral guidelines\n"
        "- user_model: what you know about the user (name, preferences, expertise)\n"
        "- soul: your personality, communication style, and values\n"
        "- scratchpad: temporary working notes (auto-cleared periodically)\n\n"
        "Actions:\n"
        "- read: view a block's content\n"
        "- write: replace entire block content (use sparingly)\n"
        "- append: add content to end of a block\n"
        "- replace: find and replace a section within a block\n\n"
        "GUIDELINES:\n"
        "- Use 'append' for incremental updates\n"
        "- Use 'replace' to correct specific information\n"
        "- Use 'write' only for major rewrites\n"
        "- Keep blocks concise — they're always in your context\n"
        "- Each block has a token budget; exceeding it causes truncation"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "write", "append", "replace"],
                "description": "Action to perform.",
            },
            "block": {
                "type": "string",
                "enum": ["identity", "user_model", "soul", "scratchpad"],
                "description": "Which core block to operate on.",
            },
            "content": {
                "type": "string",
                "description": "For 'write': full new content. For 'append': content to add.",
            },
            "old_text": {
                "type": "string",
                "description": "For 'replace': the text to find within the block.",
            },
            "new_text": {
                "type": "string",
                "description": "For 'replace': the replacement text.",
            },
        },
        "required": ["action", "block"],
    }
    is_concurrency_safe = True
    is_read_only = False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        action = input_data.get("action", "read")
        block = input_data.get("block", "")

        if not block:
            return ToolResult(content="Block name is required.", is_error=True)

        try:
            from harness.memory.core_blocks import CoreBlocks

            db_path = ctx.env.get("episodic_db", "~/.harness/episodic.db")
            blocks = CoreBlocks(db_path)
            blocks._create_tables()

            if action == "read":
                content = await blocks.get(block)
                if content is None:
                    return ToolResult(content=f"Block '{block}' is empty or does not exist.")
                return ToolResult(content=content)

            elif action == "write":
                content = input_data.get("content", "")
                if not content.strip():
                    return ToolResult(content="Empty content, nothing to write.", is_error=True)
                await blocks.set(block, content)
                return ToolResult(content=f"Block '{block}' updated.")

            elif action == "append":
                content = input_data.get("content", "")
                if not content.strip():
                    return ToolResult(content="Empty content, nothing to append.", is_error=True)
                await blocks.append(block, content)
                return ToolResult(content=f"Appended to block '{block}'.")

            elif action == "replace":
                old_text = input_data.get("old_text", "")
                new_text = input_data.get("new_text", "")
                if not old_text.strip():
                    return ToolResult(content="'old_text' is required for replace.", is_error=True)
                if not new_text.strip():
                    return ToolResult(content="'new_text' is required for replace.", is_error=True)
                replaced = await blocks.replace_section(block, old_text, new_text)
                if replaced:
                    return ToolResult(content=f"Replaced section in block '{block}'.")
                return ToolResult(
                    content=f"Text not found in block '{block}'. Nothing replaced.",
                    is_error=True,
                )

            else:
                return ToolResult(content=f"Unknown action: {action}", is_error=True)

        except Exception as e:
            return ToolResult(content=f"Core memory error: {e}", is_error=True)


class FactManageTool:
    """Create, update, search, and manage fragmented facts."""

    name = "fact_manage"
    description = (
        "Manage individual facts — small pieces of information with importance scores.\n\n"
        "Actions:\n"
        "- add: create a new fact with importance 1-5\n"
        "- search: find facts by keyword (FTS5 search)\n"
        "- update: change a fact's content or importance\n"
        "- delete: remove a fact\n"
        "- list: show top facts by importance\n\n"
        "Importance:\n"
        "- 5 (critical): user identity, project constraints, must-remember rules\n"
        "- 4 (high): important preferences, key decisions, recurring patterns\n"
        "- 3 (medium): moderate context, useful for reference\n"
        "- 2 (low): minor details\n"
        "- 1 (trivial): easily re-discovered\n\n"
        "WHEN TO USE vs core_memory:\n"
        "- core_memory: structured, always-in-context knowledge about yourself and the user\n"
        "- fact_manage: granular, searchable facts about the project, domain, or history"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "search", "update", "delete", "list"],
                "description": "Action to perform.",
            },
            "content": {
                "type": "string",
                "description": "Fact text (1-3 sentences). Required for 'add'.",
            },
            "category": {
                "type": "string",
                "enum": ["user", "project", "feedback", "reference", "general"],
                "description": "Fact category. Required for 'add'.",
            },
            "importance": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": "Importance score 1-5. Required for 'add'.",
            },
            "fact_id": {
                "type": "integer",
                "description": "Fact ID. Required for 'update' and 'delete'.",
            },
            "query": {
                "type": "string",
                "description": "Search query. Required for 'search'.",
            },
            "limit": {
                "type": "integer",
                "description": "Max results for 'search' and 'list'. Default: 10.",
            },
        },
        "required": ["action"],
    }
    is_concurrency_safe = True
    is_read_only = False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        action = input_data.get("action", "")

        try:
            from harness.memory.fact_store import FactStore

            db_path = ctx.env.get("episodic_db", "~/.harness/episodic.db")
            store = FactStore(db_path)
            store._create_tables()

            if action == "add":
                content = input_data.get("content", "").strip()
                category = input_data.get("category", "general")
                importance = input_data.get("importance", 3)

                if not content:
                    return ToolResult(content="Content is required for 'add'.", is_error=True)

                fact_id = await store.add(content, category, importance)
                return ToolResult(content=f"Fact #{fact_id} added (importance={importance}, category={category}).")

            elif action == "search":
                query = input_data.get("query", "").strip()
                if not query:
                    return ToolResult(content="Query is required for 'search'.", is_error=True)
                limit = input_data.get("limit", 10)
                results = await store.search(query, limit=limit)
                if not results:
                    return ToolResult(content="No matching facts found.")
                lines = [f"#{f.id} [{f.importance}] ({f.category}) {f.content}" for f in results]
                return ToolResult(content="\n".join(lines))

            elif action == "update":
                fact_id = input_data.get("fact_id")
                if fact_id is None:
                    return ToolResult(content="fact_id is required for 'update'.", is_error=True)
                content = input_data.get("content")
                importance = input_data.get("importance")
                if content is not None:
                    content = content.strip()
                updated = await store.update(fact_id, content=content, importance=importance)
                if updated:
                    return ToolResult(content=f"Fact #{fact_id} updated.")
                return ToolResult(content=f"Fact #{fact_id} not found.", is_error=True)

            elif action == "delete":
                fact_id = input_data.get("fact_id")
                if fact_id is None:
                    return ToolResult(content="fact_id is required for 'delete'.", is_error=True)
                deleted = await store.delete(fact_id)
                if deleted:
                    return ToolResult(content=f"Fact #{fact_id} deleted.")
                return ToolResult(content=f"Fact #{fact_id} not found.", is_error=True)

            elif action == "list":
                limit = input_data.get("limit", 10)
                facts = await store.get_top_facts(limit=limit)
                if not facts:
                    return ToolResult(content="No facts stored.")
                lines = [f"#{f.id} [{f.importance}] ({f.category}) {f.content}" for f in facts]
                return ToolResult(content="\n".join(lines))

            else:
                return ToolResult(content=f"Unknown action: {action}", is_error=True)

        except Exception as e:
            return ToolResult(content=f"Fact management error: {e}", is_error=True)
