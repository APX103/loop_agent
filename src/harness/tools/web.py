"""Web tools for the Harness Agent: web fetch and web search."""

from __future__ import annotations

import re

import httpx

from harness.tools.base import Tool, ToolContext, ToolResult


def _strip_html(html: str) -> str:
    """Strip HTML tags from a string, removing script/style blocks first."""
    # Remove script and style blocks entirely
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
    # Remove all remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n", "\n\n", text)
    return text.strip()


class WebFetchTool:
    """Fetch a URL and return its text content with HTML stripped."""

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return "Fetch a URL and return its content with HTML tags stripped."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Request timeout in seconds.",
                    "default": 30,
                },
            },
            "required": ["url"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return True

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        url = input_data.get("url", "")
        timeout = input_data.get("timeout", 30)

        if not url:
            return ToolResult(content="URL is required", is_error=True)

        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
                response = await client.get(url)
                response.raise_for_status()
        except httpx.TimeoutException:
            return ToolResult(
                content=f"Request timed out after {timeout} seconds",
                is_error=True,
            )
        except httpx.HTTPStatusError as exc:
            return ToolResult(
                content=f"HTTP error {exc.response.status_code}: {exc}",
                is_error=True,
            )
        except httpx.RequestError as exc:
            return ToolResult(content=f"Request error: {exc}", is_error=True)

        body = response.text

        # Strip HTML tags
        text = _strip_html(body)

        # Cap output at 50KB
        max_bytes = 50 * 1024
        encoded = text.encode("utf-8")
        if len(encoded) > max_bytes:
            # Truncate to roughly max_bytes of UTF-8 text
            text = encoded[:max_bytes].decode("utf-8", errors="replace")
            text += "\n\n... (output truncated at 50KB)"

        return ToolResult(content=text)


class WebSearchTool:
    """Search the web. Currently a stub for future API integration."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for information. Requires a search API (e.g., Tavily, SerpAPI) to be configured."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query.",
                },
            },
            "required": ["query"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return True

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        query = input_data.get("query", "")
        return ToolResult(
            content=f"Web search for '{query}': configure a search API (e.g., Tavily, SerpAPI) to enable web search."
        )
