"""Core message, tool, and response schemas for the Harness Agent."""

from __future__ import annotations

from enum import Enum
from typing import Union

from pydantic import BaseModel, Field


# --- Roles ---


class Role(str, Enum):
    """Participant roles in a conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


# --- Content Blocks ---


class TextBlock(BaseModel):
    """A plain text content block."""

    type: str = "text"
    text: str


class ToolUseBlock(BaseModel):
    """A tool invocation request from the assistant."""

    type: str = "tool_use"
    id: str
    name: str
    input: dict = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    """The result of a tool invocation, sent back to the model."""

    type: str = "tool_result"
    tool_use_id: str
    content: Union[str, list] = ""


ContentBlock = Union[TextBlock, ToolUseBlock]


# --- Message ---


class Message(BaseModel):
    """A single message in the conversation."""

    role: Role
    content: Union[str, list[ContentBlock]]


# --- Token Usage ---


class TokenUsage(BaseModel):
    """Token consumption for a single API call."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


# --- Assistant Response ---


class AssistantResponse(BaseModel):
    """Structured response from the language model."""

    content: list[ContentBlock]
    usage: TokenUsage = Field(default_factory=TokenUsage)
    thinking: str = Field(default_factory=str)

    @property
    def has_tool_calls(self) -> bool:
        return any(isinstance(block, ToolUseBlock) for block in self.content)

    @property
    def tool_calls(self) -> list[ToolUseBlock]:
        return [block for block in self.content if isinstance(block, ToolUseBlock)]

    @property
    def text(self) -> str:
        parts = []
        for block in self.content:
            if isinstance(block, TextBlock):
                parts.append(block.text)
        return "\n".join(parts)


# --- Tool Call / Result wrappers ---


class ToolCall(BaseModel):
    """A standalone tool call representation."""

    id: str
    name: str
    input: dict = Field(default_factory=dict)


class ToolResult(BaseModel):
    """A standalone tool result representation."""

    tool_use_id: str
    content: Union[str, list] = ""
    is_error: bool = False
