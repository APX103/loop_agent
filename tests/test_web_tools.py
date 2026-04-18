"""Tests for the web tools (web_fetch, web_search)."""

import pytest
import httpx

from harness.tools.base import ToolContext
from harness.tools.web import WebFetchTool, WebSearchTool, _strip_html


@pytest.fixture
def ctx(tmp_path):
    """Provide a ToolContext with a temporary working directory."""
    return ToolContext(working_dir=str(tmp_path))


# --- _strip_html helper ---


class TestStripHtml:
    def test_strips_tags_correctly(self):
        html = "<html><body><h1>Hello</h1><p>World</p></body></html>"
        result = _strip_html(html)
        assert "Hello" in result
        assert "World" in result
        assert "<" not in result
        assert ">" not in result

    def test_removes_script_and_style_blocks(self):
        html = (
            "<html><head><style>body { color: red; }</style></head>"
            "<body><script>var x = 1;</script>Hello</body></html>"
        )
        result = _strip_html(html)
        assert "color: red" not in result
        assert "var x = 1;" not in result
        assert "Hello" in result

    def test_collapses_whitespace(self):
        html = "<p>hello    world</p>\n\n\n<p>foo   bar</p>"
        result = _strip_html(html)
        assert "hello world" in result
        assert "foo bar" in result


# --- WebFetchTool ---


class TestWebFetchTool:
    @pytest.mark.asyncio
    async def test_strip_html_with_mock_client(self, ctx, mocker):
        """Test that web_fetch extracts text content from a mock response."""
        tool = WebFetchTool()
        mock_response = mocker.Mock()
        mock_response.text = "<html><body><h1>Title</h1><p>Content here</p></body></html>"
        mock_response.status_code = 200
        mock_response.raise_for_status = mocker.Mock()

        mock_client = mocker.AsyncMock()
        mock_client.__aenter__ = mocker.AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = mocker.AsyncMock(return_value=False)
        mock_client.get = mocker.AsyncMock(return_value=mock_response)

        mocker.patch("harness.tools.web.httpx.AsyncClient", return_value=mock_client)

        result = await tool.execute({"url": "https://example.com"}, ctx)
        assert result.is_error is False
        assert "Title" in result.content
        assert "Content here" in result.content
        assert "<html>" not in result.content

    @pytest.mark.asyncio
    async def test_http_error_returns_error(self, ctx, mocker):
        """Test that HTTP errors are reported correctly."""
        tool = WebFetchTool()

        mock_response = mocker.Mock()
        mock_response.status_code = 404
        http_error = httpx.HTTPStatusError("Not Found", request=mocker.Mock(), response=mock_response)
        mock_response.raise_for_status = mocker.Mock(side_effect=http_error)

        mock_client = mocker.AsyncMock()
        mock_client.__aenter__ = mocker.AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = mocker.AsyncMock(return_value=False)
        mock_client.get = mocker.AsyncMock(return_value=mock_response)

        mocker.patch("harness.tools.web.httpx.AsyncClient", return_value=mock_client)

        result = await tool.execute({"url": "https://example.com/notfound"}, ctx)
        assert result.is_error is True
        assert "404" in result.content


# --- WebSearchTool ---


class TestWebSearchTool:
    @pytest.mark.asyncio
    async def test_returns_placeholder_message(self, ctx):
        tool = WebSearchTool()
        result = await tool.execute({"query": "python testing"}, ctx)
        assert result.is_error is False
        assert "configure a search API" in result.content
        assert "python testing" in result.content
