"""Tests for MCP client, adapter, and integration."""

from __future__ import annotations

import pytest

from harness.tools.base import Tool, ToolContext, ToolResult
from harness.tools.mcp.adapter import MCPToolAdapter
from harness.tools.mcp.client import MCPClient, MCPToolInfo


# --- MCPToolInfo ---


class TestMCPToolInfo:
    def test_creation(self):
        info = MCPToolInfo(
            name="search",
            description="Search the web",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        )
        assert info.name == "search"
        assert info.description == "Search the web"
        assert "query" in info.input_schema["properties"]


# --- MCPToolAdapter ---


class TestMCPToolAdapter:
    def test_implements_tool_protocol(self):
        """MCPToolAdapter should satisfy the Tool protocol."""
        info = MCPToolInfo(
            name="test_tool",
            description="A test tool",
            input_schema={"type": "object", "properties": {}},
        )
        mock_client = MCPClient(url="http://localhost:8080/mcp")
        adapter = MCPToolAdapter(mock_client, info)

        # Protocol conformance
        assert isinstance(adapter, Tool)
        assert adapter.name == "test_tool"
        assert adapter.description == "A test tool"
        assert adapter.input_schema == {"type": "object", "properties": {}}
        assert adapter.is_concurrency_safe is True
        assert adapter.is_read_only is True

    @pytest.mark.asyncio
    async def test_execute_delegates_to_client(self, mocker):
        """execute() should call MCPClient.call_tool and return ToolResult."""
        info = MCPToolInfo(
            name="search",
            description="Search",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        )
        mock_client = mocker.AsyncMock(spec=MCPClient)
        mock_client.call_tool.return_value = "search result here"

        adapter = MCPToolAdapter(mock_client, info)
        ctx = ToolContext(working_dir="/tmp")

        result = await adapter.execute({"q": "hello"}, ctx)

        assert result.is_error is False
        assert result.content == "search result here"
        mock_client.call_tool.assert_awaited_once_with("search", {"q": "hello"})

    @pytest.mark.asyncio
    async def test_execute_returns_error_on_exception(self, mocker):
        """execute() should return ToolResult with is_error=True on failure."""
        info = MCPToolInfo(
            name="failing_tool",
            description="Fails",
            input_schema={"type": "object", "properties": {}},
        )
        mock_client = mocker.AsyncMock(spec=MCPClient)
        mock_client.call_tool.side_effect = RuntimeError("connection refused")

        adapter = MCPToolAdapter(mock_client, info)
        ctx = ToolContext()

        result = await adapter.execute({}, ctx)

        assert result.is_error is True
        assert "MCP error" in result.content
        assert "connection refused" in result.content

    @pytest.mark.asyncio
    async def test_execute_with_empty_result(self, mocker):
        """execute() should handle tools that return empty or non-text content."""
        info = MCPToolInfo(
            name="empty_tool",
            description="Returns nothing",
            input_schema={"type": "object", "properties": {}},
        )
        mock_client = mocker.AsyncMock(spec=MCPClient)
        mock_client.call_tool.return_value = ""

        adapter = MCPToolAdapter(mock_client, info)
        ctx = ToolContext()

        result = await adapter.execute({}, ctx)
        assert result.is_error is False
        assert result.content == ""


# --- MCPClient ---


class TestMCPClient:
    def test_initial_state(self):
        client = MCPClient(url="http://localhost:8080/mcp")
        assert client.url == "http://localhost:8080/mcp"
        assert client.headers == {}
        assert client.tools == []
        assert client.is_connected is False

    def test_initial_state_with_headers(self):
        client = MCPClient(
            url="http://localhost:8080/mcp",
            headers={"Authorization": "Bearer test-key"},
        )
        assert client.headers == {"Authorization": "Bearer test-key"}
        assert client.tools == []
        assert client.is_connected is False

    @pytest.mark.asyncio
    async def test_call_tool_raises_when_not_connected(self):
        client = MCPClient(url="http://localhost:8080/mcp")
        with pytest.raises(RuntimeError, match="not connected"):
            await client.call_tool("some_tool", {})
