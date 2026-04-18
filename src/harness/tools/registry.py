"""Tool registry with batch partitioning for concurrent execution."""

from __future__ import annotations

from typing import Any

from harness.model.schemas import ToolCall
from harness.tools.base import Tool, ToolContext, ToolResult


class ToolRegistry:
    """Registry for managing available tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool to the registry, keyed by its ``name``."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Look up a tool by name.  Returns ``None`` if not found."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """Return all registered tools."""
        return list(self._tools.values())

    def get_api_schemas(self) -> list[dict]:
        """Return tool definitions in OpenAI function-calling format.

        Each dict has the shape::

            {
                "type": "function",
                "function": {
                    "name": ...,
                    "description": ...,
                    "parameters": ...,
                }
            }
        """
        schemas: list[dict] = []
        for tool in self._tools.values():
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            })
        return schemas

    @staticmethod
    def partition_tool_calls(calls: list[dict]) -> list[list[dict]]:
        """Batch consecutive concurrency-safe calls together.

        Each call is a dict with a ``name`` key.  A call whose tool is
        *not* concurrency-safe is placed in its own batch.

        Returns a list of batches (each batch is a list of call dicts).
        """
        if not calls:
            return []

        # Build a lookup of which names are concurrency-safe.
        # Since this is a static method, we infer safety from a marker
        # on each call dict (``_concurrency_safe``) if available,
        # otherwise treat as unsafe.
        batches: list[list[dict]] = []
        current_batch: list[dict] = []

        for call in calls:
            safe = call.get("_concurrency_safe", False)
            if safe:
                current_batch.append(call)
            else:
                # Flush the current safe batch first
                if current_batch:
                    batches.append(current_batch)
                    current_batch = []
                batches.append([call])

        if current_batch:
            batches.append(current_batch)

        return batches

    async def execute_tool(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        """Look up the tool by ``call.name`` and execute it."""
        tool = self.get(call.name)
        if tool is None:
            return ToolResult(content=f"Unknown tool: {call.name}", is_error=True)
        return await tool.execute(call.input, ctx)
