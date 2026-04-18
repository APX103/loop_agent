"""Generic MCP client for StreamableHTTP transport."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

logger = logging.getLogger(__name__)


@dataclass
class MCPToolInfo:
    """Info about a discovered MCP tool."""

    name: str
    description: str
    input_schema: dict


class MCPClient:
    """Generic MCP client that connects to a single MCP server,
    discovers tools, and executes tool calls."""

    def __init__(self, url: str, headers: dict[str, str] | None = None) -> None:
        self.url = url
        self.headers = headers or {}
        self._session: ClientSession | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._transport_ctx = None
        self._session_ctx = None
        self._tools: list[MCPToolInfo] = []

    @property
    def tools(self) -> list[MCPToolInfo]:
        return list(self._tools)

    @property
    def is_connected(self) -> bool:
        return self._session is not None

    async def connect(self) -> list[MCPToolInfo]:
        """Connect to the MCP server, initialize session, discover tools."""
        self._http_client = httpx.AsyncClient(
            headers=self.headers,
            timeout=httpx.Timeout(30.0, read=300.0),
            follow_redirects=True,
        )

        # streamable_http_client returns an async context manager
        self._transport_ctx = streamable_http_client(
            self.url,
            http_client=self._http_client,
        )
        read_stream, write_stream, _ = await self._transport_ctx.__aenter__()

        self._session_ctx = ClientSession(read_stream, write_stream)
        self._session = await self._session_ctx.__aenter__()
        await self._session.initialize()

        # Discover tools
        result = await self._session.list_tools()
        self._tools = [
            MCPToolInfo(
                name=tool.name,
                description=tool.description or "",
                input_schema=tool.inputSchema or {"type": "object", "properties": {}},
            )
            for tool in result.tools
        ]

        logger.info(
            "MCP connected to %s: %d tools discovered", self.url, len(self._tools)
        )
        for t in self._tools:
            logger.debug("  - %s: %s", t.name, t.description[:60])

        return self._tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        """Call an MCP tool by name. Returns the text content of the result."""
        if self._session is None:
            raise RuntimeError("MCP client not connected")

        result = await self._session.call_tool(name, arguments=arguments)

        # Extract text content from result
        parts: list[str] = []
        for content in result.content:
            if hasattr(content, "text"):
                parts.append(content.text)
        return "\n".join(parts) if parts else str(result.content)

    async def close(self) -> None:
        """Close the MCP session and HTTP client."""
        if self._session_ctx is not None:
            try:
                await self._session_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._session_ctx = None
            self._session = None
        if self._transport_ctx is not None:
            try:
                await self._transport_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._transport_ctx = None
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
