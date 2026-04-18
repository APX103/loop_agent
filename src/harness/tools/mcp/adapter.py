"""Adapts MCP tools to the Harness Tool protocol."""

from __future__ import annotations

import logging

from harness.tools.base import ToolContext, ToolResult
from harness.tools.mcp.client import MCPClient, MCPToolInfo

logger = logging.getLogger(__name__)


class MCPToolAdapter:
    """Wraps a single MCP tool to satisfy the Harness Tool protocol."""

    def __init__(self, client: MCPClient, tool_info: MCPToolInfo) -> None:
        self._client = client
        self._info = tool_info

    @property
    def name(self) -> str:
        return self._info.name

    @property
    def description(self) -> str:
        return self._info.description

    @property
    def input_schema(self) -> dict:
        return self._info.input_schema

    @property
    def is_concurrency_safe(self) -> bool:
        return True

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        try:
            result = await self._client.call_tool(self.name, input_data)
            return ToolResult(content=result)
        except Exception as e:
            logger.error("MCP tool %s failed: %s", self.name, e)
            return ToolResult(content=f"MCP error: {e}", is_error=True)
