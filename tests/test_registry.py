"""Tests for the tool registry."""

from dataclasses import dataclass, field

import pytest

from harness.model.schemas import ToolCall
from harness.tools.base import Tool, ToolContext, ToolResult
from harness.tools.registry import ToolRegistry


# --- A concrete tool implementation for testing ---


@dataclass
class DummyTool:
    """Minimal concrete tool satisfying the Tool protocol."""

    _name: str = "dummy"
    _description: str = "A dummy tool"
    _input_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    _concurrency_safe: bool = False
    _read_only: bool = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def input_schema(self) -> dict:
        return self._input_schema

    @property
    def is_concurrency_safe(self) -> bool:
        return self._concurrency_safe

    @property
    def is_read_only(self) -> bool:
        return self._read_only

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(content=f"dummy: {input_data}")


@dataclass
class SafeTool:
    """A concurrency-safe tool for testing."""

    @property
    def name(self) -> str:
        return "safe_tool"

    @property
    def description(self) -> str:
        return "A safe tool"

    @property
    def input_schema(self) -> dict:
        return {"type": "object", "properties": {}}

    @property
    def is_concurrency_safe(self) -> bool:
        return True

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(content="safe")


# --- Tests ---


class TestRegisterAndGet:
    def test_register_and_get(self):
        reg = ToolRegistry()
        tool = DummyTool()
        reg.register(tool)
        assert reg.get("dummy") is tool

    def test_get_missing_returns_none(self):
        reg = ToolRegistry()
        assert reg.get("nonexistent") is None


class TestListTools:
    def test_list_tools(self):
        reg = ToolRegistry()
        t1 = DummyTool(_name="a")
        t2 = DummyTool(_name="b")
        reg.register(t1)
        reg.register(t2)
        tools = reg.list_tools()
        assert len(tools) == 2
        names = {t.name for t in tools}
        assert names == {"a", "b"}

    def test_empty_registry(self):
        reg = ToolRegistry()
        assert reg.list_tools() == []


class TestGetApiSchemas:
    def test_schema_format(self):
        reg = ToolRegistry()
        reg.register(DummyTool(_name="my_tool", _description="does things"))
        schemas = reg.get_api_schemas()
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"
        fn = schemas[0]["function"]
        assert fn["name"] == "my_tool"
        assert fn["description"] == "does things"
        assert "parameters" in fn


class TestPartitionToolCalls:
    def test_empty_calls(self):
        assert ToolRegistry.partition_tool_calls([]) == []

    def test_all_safe_batched_together(self):
        calls = [
            {"name": "a", "_concurrency_safe": True},
            {"name": "b", "_concurrency_safe": True},
        ]
        batches = ToolRegistry.partition_tool_calls(calls)
        assert len(batches) == 1
        assert len(batches[0]) == 2

    def test_unsafe_calls_individual(self):
        calls = [
            {"name": "a", "_concurrency_safe": False},
            {"name": "b", "_concurrency_safe": False},
        ]
        batches = ToolRegistry.partition_tool_calls(calls)
        assert len(batches) == 2
        assert batches[0] == [{"name": "a", "_concurrency_safe": False}]
        assert batches[1] == [{"name": "b", "_concurrency_safe": False}]

    def test_mixed_calls(self):
        calls = [
            {"name": "safe1", "_concurrency_safe": True},
            {"name": "safe2", "_concurrency_safe": True},
            {"name": "unsafe1", "_concurrency_safe": False},
            {"name": "safe3", "_concurrency_safe": True},
        ]
        batches = ToolRegistry.partition_tool_calls(calls)
        # safe1+safe2 batched, unsafe1 alone, safe3 alone
        assert len(batches) == 3
        assert len(batches[0]) == 2  # safe1, safe2
        assert len(batches[1]) == 1  # unsafe1
        assert len(batches[2]) == 1  # safe3

    def test_default_unsafe(self):
        """Calls without _concurrency_safe key are treated as unsafe."""
        calls = [{"name": "a"}]
        batches = ToolRegistry.partition_tool_calls(calls)
        assert len(batches) == 1
        assert len(batches[0]) == 1


class TestExecuteTool:
    @pytest.mark.asyncio
    async def test_execute_known_tool(self):
        reg = ToolRegistry()
        reg.register(DummyTool())
        call = ToolCall(id="c1", name="dummy", input={"x": 1})
        ctx = ToolContext()
        result = await reg.execute_tool(call, ctx)
        assert result.is_error is False
        assert "dummy:" in result.content

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self):
        reg = ToolRegistry()
        call = ToolCall(id="c1", name="nonexistent", input={})
        ctx = ToolContext()
        result = await reg.execute_tool(call, ctx)
        assert result.is_error is True
        assert "Unknown tool" in result.content
