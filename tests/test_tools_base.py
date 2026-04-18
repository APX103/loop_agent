"""Tests for the tool base module."""

from harness.tools.base import ToolContext, ToolResult


class TestToolResult:
    def test_creation_success(self):
        result = ToolResult(content="file contents here")
        assert result.content == "file contents here"
        assert result.is_error is False

    def test_creation_error(self):
        result = ToolResult(content="Not found", is_error=True)
        assert result.content == "Not found"
        assert result.is_error is True

    def test_default_is_error(self):
        result = ToolResult(content="ok")
        assert result.is_error is False


class TestToolContext:
    def test_defaults(self):
        ctx = ToolContext()
        assert ctx.working_dir == "."
        assert ctx.env == {}
        assert ctx.metadata == {}

    def test_custom_values(self):
        ctx = ToolContext(working_dir="/tmp", env={"X": "1"}, metadata={"k": "v"})
        assert ctx.working_dir == "/tmp"
        assert ctx.env["X"] == "1"
        assert ctx.metadata["k"] == "v"
