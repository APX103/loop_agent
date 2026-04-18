"""Tool protocol and context/result dataclasses for the Harness Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class ToolContext:
    """Execution context passed to every tool invocation."""

    working_dir: str = "."
    env: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    """Result returned by a tool execution."""

    content: str
    is_error: bool = False


@runtime_checkable
class Tool(Protocol):
    """Protocol that all tools must implement."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def input_schema(self) -> dict: ...

    @property
    def is_concurrency_safe(self) -> bool: ...

    @property
    def is_read_only(self) -> bool: ...

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult: ...
