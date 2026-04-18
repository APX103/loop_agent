"""Tests for core message and tool schemas."""

from harness.model.schemas import (
    AssistantResponse,
    ContentBlock,
    Message,
    Role,
    TextBlock,
    TokenUsage,
    ToolCall,
    ToolResult,
    ToolResultBlock,
    ToolUseBlock,
)


class TestRole:
    def test_role_values(self):
        assert Role.SYSTEM == "system"
        assert Role.USER == "user"
        assert Role.ASSISTANT == "assistant"


class TestMessage:
    def test_string_content(self):
        msg = Message(role=Role.USER, content="Hello, world!")
        assert msg.role == Role.USER
        assert msg.content == "Hello, world!"

    def test_list_content_with_tool_blocks(self):
        blocks: list[ContentBlock] = [
            TextBlock(type="text", text="Let me look that up."),
            ToolUseBlock(type="tool_use", id="call_123", name="search", input={"q": "test"}),
        ]
        msg = Message(role=Role.ASSISTANT, content=blocks)
        assert len(msg.content) == 2
        assert msg.content[0].text == "Let me look that up."
        assert msg.content[1].name == "search"


class TestToolResultBlock:
    def test_string_content(self):
        block = ToolResultBlock(type="tool_result", tool_use_id="call_123", content="Found 3 results.")
        assert block.tool_use_id == "call_123"
        assert block.content == "Found 3 results."

    def test_list_content(self):
        block = ToolResultBlock(
            type="tool_result",
            tool_use_id="call_456",
            content=[{"type": "text", "text": "line1"}, {"type": "text", "text": "line2"}],
        )
        assert isinstance(block.content, list)
        assert len(block.content) == 2


class TestTokenUsage:
    def test_total_property(self):
        usage = TokenUsage(input_tokens=100, output_tokens=50)
        assert usage.total == 150

    def test_total_zero(self):
        usage = TokenUsage()
        assert usage.total == 0


class TestAssistantResponse:
    def test_has_tool_calls_true(self):
        resp = AssistantResponse(
            content=[
                TextBlock(type="text", text="I'll search for that."),
                ToolUseBlock(type="tool_use", id="c1", name="search", input={"q": "x"}),
            ]
        )
        assert resp.has_tool_calls is True
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].id == "c1"

    def test_has_tool_calls_false(self):
        resp = AssistantResponse(
            content=[TextBlock(type="text", text="Here is the answer.")]
        )
        assert resp.has_tool_calls is False
        assert resp.tool_calls == []

    def test_text_property(self):
        resp = AssistantResponse(
            content=[
                TextBlock(type="text", text="First paragraph."),
                ToolUseBlock(type="tool_use", id="c1", name="search", input={"q": "x"}),
                TextBlock(type="text", text="Second paragraph."),
            ]
        )
        assert resp.text == "First paragraph.\nSecond paragraph."

    def test_text_property_empty(self):
        resp = AssistantResponse(content=[])
        assert resp.text == ""


class TestToolCall:
    def test_creation(self):
        tc = ToolCall(id="c1", name="read_file", input={"path": "/tmp/a.txt"})
        assert tc.id == "c1"
        assert tc.name == "read_file"
        assert tc.input == {"path": "/tmp/a.txt"}


class TestToolResult:
    def test_creation_success(self):
        tr = ToolResult(tool_use_id="c1", content="file contents here")
        assert tr.tool_use_id == "c1"
        assert tr.is_error is False

    def test_creation_error(self):
        tr = ToolResult(tool_use_id="c1", content="Not found", is_error=True)
        assert tr.is_error is True
