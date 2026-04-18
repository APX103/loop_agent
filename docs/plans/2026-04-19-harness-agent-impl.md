# Harness Agent Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a research/knowledge worker agent with Claude Code's execution architecture and Hermes's self-evolution capabilities, powered by GLM API.

**Architecture:** Async generator agent loop with layered context management, tool system with MCP support, four-layer hybrid memory (files + SQLite), and a closed-loop self-evolution engine with quality gating and offline GEPA optimization.

**Tech Stack:** Python 3.12+, asyncio, pydantic, prompt_toolkit, rich, httpx, sqlite3 (stdlib), GLM API (OpenAI-compatible)

**Design doc:** `docs/plans/2026-04-19-harness-agent-design.md`

---

## Phase 1: Project Scaffolding & Core Types

### Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/harness/__init__.py`
- Create: `src/harness/__main__.py`
- Create: `tests/__init__.py`
- Create: `.gitignore`
- Create: `.python-version`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "harness-agent"
version = "0.1.0"
description = "A self-evolving research/knowledge worker agent"
requires-python = ">=3.12"
dependencies = [
    "pydantic>=2.0",
    "prompt-toolkit>=3.0",
    "rich>=13.0",
    "httpx>=0.27",
    "tomli>=2.0; python_version < '3.11'",
    "tomli-w>=1.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "pytest-mock>=3.12",
]

[project.scripts]
harness = "harness.__main__:main"

[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

**Step 2: Create source directory structure**

```bash
mkdir -p src/harness/{agent,model,tools,tools/mcp,subagent,memory,evolution/gepa,cli,config}
touch src/harness/{agent,model,tools,tools/mcp,subagent,memory,evolution,evolution/gepa,cli,config}/__init__.py
touch src/harness/__init__.py
touch src/harness/__main__.py
touch tests/__init__.py
```

**Step 3: Create .gitignore**

```
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.venv/
*.db
data/
.pytest_cache/
.mypy_cache/
.ruff_cache/
```

**Step 4: Create .python-version**

```
3.12
```

**Step 5: Create minimal __main__.py**

```python
def main():
    print("Harness Agent v0.1.0 — not yet implemented")


if __name__ == "__main__":
    main()
```

**Step 6: Install in development mode and verify**

Run: `cd /Users/lijialun/work/loop_agent && pip install -e ".[dev]"`

Run: `harness`
Expected: `Harness Agent v0.1.0 — not yet implemented`

**Step 7: Commit**

```bash
git add pyproject.toml src/ tests/ .gitignore .python-version
git commit -m "chore: scaffold project with pyproject.toml and directory structure"
```

---

### Task 2: Core types and schemas

**Files:**
- Create: `src/harness/model/schemas.py`
- Create: `tests/test_schemas.py`

**Step 1: Write the failing tests**

```python
# tests/test_schemas.py
from harness.model.schemas import (
    Message, Role, TextBlock, ToolUseBlock, ToolResultBlock,
    AssistantResponse, ToolCall, ToolResult, TokenUsage,
)


def test_message_creation():
    msg = Message(role=Role.USER, content="hello")
    assert msg.role == Role.USER
    assert msg.content == "hello"


def test_message_with_tool_blocks():
    msg = Message(
        role=Role.ASSISTANT,
        content=[TextBlock(type="text", text="Let me search"),
                 ToolUseBlock(type="tool_use", id="tu_1", name="grep", input={"pattern": "foo"})],
    )
    assert len(msg.content) == 2


def test_tool_result_block():
    block = ToolResultBlock(type="tool_result", tool_use_id="tu_1", content="found 3 matches")
    assert block.tool_use_id == "tu_1"


def test_token_usage():
    usage = TokenUsage(input_tokens=100, output_tokens=50)
    assert usage.total == 150


def test_assistant_response_has_tool_calls():
    resp = AssistantResponse(
        content=[ToolUseBlock(type="tool_use", id="tu_1", name="grep", input={})],
        usage=TokenUsage(input_tokens=100, output_tokens=50),
    )
    assert resp.has_tool_calls is True


def test_assistant_response_no_tool_calls():
    resp = AssistantResponse(
        content=[TextBlock(type="text", text="done")],
        usage=TokenUsage(input_tokens=100, output_tokens=50),
    )
    assert resp.has_tool_calls is False
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_schemas.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/model/schemas.py
from __future__ import annotations

from enum import Enum
from typing import Annotated, Union

from pydantic import BaseModel, Field


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class TextBlock(BaseModel):
    type: str = "text"
    text: str


class ToolUseBlock(BaseModel):
    type: str = "tool_use"
    id: str
    name: str
    input: dict


class ToolResultBlock(BaseModel):
    type: str = "tool_result"
    tool_use_id: str
    content: str | list


ContentBlock = Annotated[Union[TextBlock, ToolUseBlock], Field(discriminator="type")]


class Message(BaseModel):
    role: Role
    content: str | list[ContentBlock]


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class AssistantResponse(BaseModel):
    content: list[ContentBlock]
    usage: TokenUsage = Field(default_factory=TokenUsage)

    @property
    def has_tool_calls(self) -> bool:
        return any(isinstance(b, ToolUseBlock) for b in self.content)

    @property
    def tool_calls(self) -> list[ToolUseBlock]:
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    @property
    def text(self) -> str:
        parts = [b.text for b in self.content if isinstance(b, TextBlock)]
        return "\n".join(parts)


class ToolCall(BaseModel):
    id: str
    name: str
    input: dict


class ToolResult(BaseModel):
    tool_use_id: str
    content: str
    is_error: bool = False
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_schemas.py -v`
Expected: All 6 tests PASS

**Step 5: Commit**

```bash
git add src/harness/model/schemas.py tests/test_schemas.py
git commit -m "feat: add core message and tool schemas"
```

---

### Task 3: Configuration system

**Files:**
- Create: `src/harness/config/settings.py`
- Create: `src/harness/config/defaults.py`
- Create: `tests/test_settings.py`

**Step 1: Write the failing tests**

```python
# tests/test_settings.py
import tempfile
from pathlib import Path

from harness.config.defaults import DEFAULTS
from harness.config.settings import Settings, load_settings


def test_defaults_exist():
    assert DEFAULTS.model_name
    assert DEFAULTS.context_window > 0
    assert DEFAULTS.max_tool_concurrency > 0


def test_load_settings_from_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
        f.write('[agent]\nmodel_name = "glm-4-test"\n')
        path = Path(f.name)

    settings = load_settings(path)
    assert settings.agent.model_name == "glm-4-test"


def test_load_settings_missing_file_returns_defaults():
    settings = load_settings(Path("/nonexistent/config.toml"))
    assert settings.agent.model_name == DEFAULTS.model_name
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_settings.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/config/defaults.py
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentDefaults:
    model_name: str = "glm-4-plus"
    fallback_model: str = ""
    context_window: int = 128_000
    max_thinking_tokens: int = 10_000
    max_tool_concurrency: int = 10
    max_subagent_concurrency: int = 3
    autocompact_buffer: int = 13_000
    max_autocompact_failures: int = 3
    nudge_interval: int = 5  # turns between reflection nudges


@dataclass(frozen=True)
class MemoryDefaults:
    memory_dir: str = "~/.harness/memory"
    skills_dir: str = "~/.harness/skills"
    episodic_db: str = "~/.harness/episodic.db"
    user_model_dir: str = "~/.harness/user_model"
    memory_md_max_lines: int = 200


@dataclass(frozen=True)
class EvolutionDefaults:
    confidence_high: float = 0.8
    confidence_medium: float = 0.5
    skill_max_size_bytes: int = 15_000
    tool_desc_max_chars: int = 500
    verified_threshold: int = 3  # successful uses to verify
    degraded_threshold: int = 2  # consecutive failures to degrade
    archive_days: int = 30  # unused days to archive


DEFAULTS = AgentDefaults()
MEMORY_DEFAULTS = MemoryDefaults()
EVOLUTION_DEFAULTS = EvolutionDefaults()
```

```python
# src/harness/config/settings.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from harness.config.defaults import (
    DEFAULTS, MEMORY_DEFAULTS, EVOLUTION_DEFAULTS,
    AgentDefaults, MemoryDefaults, EvolutionDefaults,
)


@dataclass
class AgentConfig:
    model_name: str = DEFAULTS.model_name
    fallback_model: str = DEFAULTS.fallback_model
    context_window: int = DEFAULTS.context_window
    max_thinking_tokens: int = DEFAULTS.max_thinking_tokens
    max_tool_concurrency: int = DEFAULTS.max_tool_concurrency
    max_subagent_concurrency: int = DEFAULTS.max_subagent_concurrency
    autocompact_buffer: int = DEFAULTS.autocompact_buffer
    max_autocompact_failures: int = DEFAULTS.max_autocompact_failures
    nudge_interval: int = DEFAULTS.nudge_interval


@dataclass
class MemoryConfig:
    memory_dir: str = MEMORY_DEFAULTS.memory_dir
    skills_dir: str = MEMORY_DEFAULTS.skills_dir
    episodic_db: str = MEMORY_DEFAULTS.episodic_db
    user_model_dir: str = MEMORY_DEFAULTS.user_model_dir
    memory_md_max_lines: int = MEMORY_DEFAULTS.memory_md_max_lines


@dataclass
class EvolutionConfig:
    confidence_high: float = EVOLUTION_DEFAULTS.confidence_high
    confidence_medium: float = EVOLUTION_DEFAULTS.confidence_medium
    skill_max_size_bytes: int = EVOLUTION_DEFAULTS.skill_max_size_bytes
    tool_desc_max_chars: int = EVOLUTION_DEFAULTS.tool_desc_max_chars
    verified_threshold: int = EVOLUTION_DEFAULTS.verified_threshold
    degraded_threshold: int = EVOLUTION_DEFAULTS.degraded_threshold
    archive_days: int = EVOLUTION_DEFAULTS.archive_days


@dataclass
class Settings:
    agent: AgentConfig = field(default_factory=AgentConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)


def load_settings(path: Path | None = None) -> Settings:
    if path is None or not path.exists():
        return Settings()

    with open(path, "rb") as f:
        data = tomllib.load(f)

    agent_data = data.get("agent", {})
    memory_data = data.get("memory", {})
    evolution_data = data.get("evolution", {})

    return Settings(
        agent=AgentConfig(**{k: v for k, v in agent_data.items() if k in AgentConfig.__dataclass_fields__}),
        memory=MemoryConfig(**{k: v for k, v in memory_data.items() if k in MemoryConfig.__dataclass_fields__}),
        evolution=EvolutionConfig(**{k: v for k, v in evolution_data.items() if k in EvolutionConfig.__dataclass_fields__}),
    )
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_settings.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/config/ tests/test_settings.py
git commit -m "feat: add configuration system with TOML loading"
```

---

## Phase 2: Model Caller

### Task 4: GLM API caller (streaming)

**Files:**
- Create: `src/harness/model/tokens.py`
- Create: `src/harness/model/caller.py`
- Create: `tests/test_tokens.py`
- Create: `tests/test_caller.py`

**Step 1: Write the failing tests**

```python
# tests/test_tokens.py
from harness.model.tokens import count_tokens, estimate_tokens


def test_estimate_tokens_simple():
    n = estimate_tokens("hello world")
    assert n > 0


def test_estimate_tokens_empty():
    assert estimate_tokens("") == 0


def test_estimate_tokens_longer():
    short = estimate_tokens("hi")
    longer = estimate_tokens("hello world this is a test of token estimation")
    assert longer > short
```

```python
# tests/test_caller.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from harness.config.settings import Settings
from harness.model.caller import ModelCaller
from harness.model.schemas import AssistantResponse, ToolUseBlock, TextBlock, TokenUsage


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def caller(settings):
    return ModelCaller(settings=settings)


def test_caller_init(caller):
    assert caller.model_name == "glm-4-plus"


def test_build_api_messages():
    from harness.model.caller import build_api_messages
    from harness.model.schemas import Message, Role

    messages = [
        Message(role=Role.USER, content="hello"),
        Message(role=Role.ASSISTANT, content="hi there"),
    ]
    api_msgs = build_api_messages(messages)
    assert len(api_msgs) == 2
    assert api_msgs[0]["role"] == "user"
    assert api_msgs[0]["content"] == "hello"
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_tokens.py tests/test_caller.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/model/tokens.py
"""Simple token estimation. Replace with tiktoken or model-specific tokenizer if available."""


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English, ~2 for CJK."""
    if not text:
        return 0
    return max(1, len(text) // 3)


def count_messages_tokens(messages: list[dict]) -> int:
    """Count total tokens across a list of API-format messages."""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text", "") or block.get("content", "")
                    total += estimate_tokens(str(text))
    return total
```

```python
# src/harness/model/caller.py
from __future__ import annotations

import logging
from typing import AsyncGenerator

import httpx

from harness.config.settings import Settings
from harness.model.schemas import (
    AssistantResponse, ContentBlock, Message, Role,
    TextBlock, ToolUseBlock, ToolResultBlock, TokenUsage,
)
from harness.model.tokens import estimate_tokens

logger = logging.getLogger(__name__)

# Default to Zhipu/GLM API; override via settings
DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"


def build_api_messages(messages: list[Message]) -> list[dict]:
    """Convert internal Message objects to API format."""
    result = []
    for msg in messages:
        if isinstance(msg.content, str):
            result.append({"role": msg.role.value, "content": msg.content})
        elif isinstance(msg.content, list):
            blocks = []
            for block in msg.content:
                if isinstance(block, TextBlock):
                    blocks.append({"type": "text", "text": block.text})
                elif isinstance(block, ToolUseBlock):
                    blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
                elif isinstance(block, ToolResultBlock):
                    blocks.append({"type": "tool_result", "tool_use_id": block.tool_use_id, "content": block.content})
            result.append({"role": msg.role.value, "content": blocks})
    return result


class ModelCaller:
    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.settings = settings or Settings()
        self.model_name = self.settings.agent.model_name
        self.fallback_model = self.settings.agent.fallback_model
        self.base_url = base_url or DEFAULT_BASE_URL
        self.api_key = api_key
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
                "Content-Type": "application/json",
            },
            timeout=120.0,
        )

    async def call(
        self,
        messages: list[Message],
        system: str = "",
        tools: list[dict] | None = None,
        **kwargs,
    ) -> AssistantResponse:
        """Non-streaming call. Returns complete response."""
        api_messages = build_api_messages(messages)
        if system:
            api_messages.insert(0, {"role": "system", "content": system})

        payload: dict = {
            "model": self.model_name,
            "messages": api_messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        resp = await self.client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]
        message = choice["message"]
        usage_data = data.get("usage", {})

        content_blocks: list[ContentBlock] = []

        if message.get("content"):
            content_blocks.append(TextBlock(type="text", text=message["content"]))

        if message.get("tool_calls"):
            for tc in message["tool_calls"]:
                content_blocks.append(ToolUseBlock(
                    type="tool_use",
                    id=tc["id"],
                    name=tc["function"]["name"],
                    input=tc["function"].get("arguments", {}),
                    # GLM returns arguments as JSON string; parse it
                ))

        return AssistantResponse(
            content=content_blocks,
            usage=TokenUsage(
                input_tokens=usage_data.get("prompt_tokens", 0),
                output_tokens=usage_data.get("completion_tokens", 0),
            ),
        )

    async def stream(
        self,
        messages: list[Message],
        system: str = "",
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[str | AssistantResponse, None]:
        """Streaming call. Yields text chunks, then final AssistantResponse."""
        api_messages = build_api_messages(messages)
        if system:
            api_messages.insert(0, {"role": "system", "content": system})

        payload: dict = {
            "model": self.model_name,
            "messages": api_messages,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        async with self.client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            full_content = ""
            tool_calls_acc: dict = {}

            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                import json
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                delta = chunk["choices"][0].get("delta", {})

                if delta.get("content"):
                    full_content += delta["content"]
                    yield delta["content"]

            yield AssistantResponse(
                content=[TextBlock(type="text", text=full_content)],
                usage=TokenUsage(),
            )

    async def close(self):
        await self.client.aclose()
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tokens.py tests/test_caller.py -v`
Expected: All 6 tests PASS

**Step 5: Commit**

```bash
git add src/harness/model/ tests/test_tokens.py tests/test_caller.py
git commit -m "feat: add GLM API caller with streaming support"
```

---

## Phase 3: Tool System

### Task 5: Tool protocol and registry

**Files:**
- Create: `src/harness/tools/base.py`
- Create: `src/harness/tools/registry.py`
- Create: `tests/test_tools_base.py`
- Create: `tests/test_registry.py`

**Step 1: Write the failing tests**

```python
# tests/test_tools_base.py
from harness.tools.base import Tool, ToolContext, ToolResult


class FakeTool(Tool):
    name = "fake"
    description = "A fake tool for testing"
    input_schema = {"type": "object", "properties": {}}
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(content="fake result")


async def test_tool_protocol():
    tool = FakeTool()
    ctx = ToolContext(working_dir="/tmp")
    result = await tool.execute({}, ctx)
    assert result.content == "fake result"
    assert result.is_error is False


def test_tool_result():
    r = ToolResult(content="ok")
    assert r.content == "ok"
    assert r.is_error is False

    r2 = ToolResult(content="fail", is_error=True)
    assert r2.is_error is True
```

```python
# tests/test_registry.py
import pytest
from harness.tools.base import ToolContext, ToolResult
from harness.tools.registry import ToolRegistry


class AlphaTool:
    name = "alpha"
    description = "Alpha tool"
    input_schema = {"type": "object", "properties": {}}
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(content="alpha")


class BravoTool:
    name = "bravo"
    description = "Bravo tool"
    input_schema = {"type": "object", "properties": {}}
    is_concurrency_safe = False
    is_read_only = False

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(content="bravo")


def test_registry_register_and_get():
    reg = ToolRegistry()
    reg.register(AlphaTool())
    reg.register(BravoTool())
    assert reg.get("alpha").name == "alpha"
    assert reg.get("nonexistent") is None


def test_registry_list_tools():
    reg = ToolRegistry()
    reg.register(AlphaTool())
    reg.register(BravoTool())
    tools = reg.list_tools()
    assert len(tools) == 2


def test_partition_tool_calls_concurrent():
    reg = ToolRegistry()
    reg.register(AlphaTool())
    reg.register(BravoTool())

    calls = [
        {"id": "1", "name": "alpha", "input": {}},
        {"id": "2", "name": "bravo", "input": {}},
        {"id": "3", "name": "alpha", "input": {}},
    ]
    batches = reg.partition_tool_calls(calls)
    assert len(batches) == 2
    # First batch: consecutive safe calls (alpha, alpha)
    # Second batch: serial call (bravo)
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_tools_base.py tests/test_registry.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/tools/base.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class ToolContext:
    working_dir: str = "."
    env: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


@runtime_checkable
class Tool(Protocol):
    name: str
    description: str
    input_schema: dict
    is_concurrency_safe: bool
    is_read_only: bool

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult: ...
```

```python
# src/harness/tools/registry.py
from __future__ import annotations

from harness.model.schemas import ToolCall, ToolResult
from harness.tools.base import Tool, ToolContext


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_api_schemas(self) -> list[dict]:
        """Return tool definitions in API function-calling format."""
        schemas = []
        for tool in self.list_tools():
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            })
        return schemas

    def partition_tool_calls(self, calls: list[dict]) -> list[list[dict]]:
        """
        Partition tool calls into batches: consecutive concurrency-safe calls
        are batched together, unsafe calls run individually.
        """
        if not calls:
            return []

        batches: list[list[dict]] = []
        current_batch: list[dict] = []

        for call in calls:
            tool = self.get(call["name"])
            if tool and tool.is_concurrency_safe:
                current_batch.append(call)
            else:
                if current_batch:
                    batches.append(current_batch)
                    current_batch = []
                batches.append([call])

        if current_batch:
            batches.append(current_batch)

        return batches

    async def execute_tool(
        self, call: ToolCall, ctx: ToolContext
    ) -> ToolResult:
        tool = self.get(call.name)
        if tool is None:
            return ToolResult(content=f"Unknown tool: {call.name}", is_error=True)
        return await tool.execute(call.input, ctx)
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tools_base.py tests/test_registry.py -v`
Expected: All 6 tests PASS

**Step 5: Commit**

```bash
git add src/harness/tools/base.py src/harness/tools/registry.py tests/test_tools_base.py tests/test_registry.py
git commit -m "feat: add tool protocol and registry with batch partitioning"
```

---

### Task 6: File tools (read, write, edit)

**Files:**
- Create: `src/harness/tools/files.py`
- Create: `tests/test_files_tools.py`

**Step 1: Write the failing tests**

```python
# tests/test_files_tools.py
import tempfile
from pathlib import Path

import pytest
from harness.tools.files import ReadFileTool, WriteFileTool, EditFileTool
from harness.tools.base import ToolContext


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(working_dir=str(tmp_path))


async def test_read_file(ctx, tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello world")
    tool = ReadFileTool()
    result = await tool.execute({"path": str(f)}, ctx)
    assert "hello world" in result.content
    assert result.is_error is False


async def test_read_file_not_found(ctx):
    tool = ReadFileTool()
    result = await tool.execute({"path": "/nonexistent/file.txt"}, ctx)
    assert result.is_error is True


async def test_write_file(ctx, tmp_path):
    f = tmp_path / "new.txt"
    tool = WriteFileTool()
    result = await tool.execute({"path": str(f), "content": "new content"}, ctx)
    assert result.is_error is False
    assert f.read_text() == "new content"


async def test_edit_file(ctx, tmp_path):
    f = tmp_path / "edit.txt"
    f.write_text("foo bar baz")
    tool = EditFileTool()
    result = await tool.execute(
        {"path": str(f), "old_string": "bar", "new_string": "qux"},
        ctx,
    )
    assert result.is_error is False
    assert f.read_text() == "foo qux baz"


async def test_edit_file_not_unique(ctx, tmp_path):
    f = tmp_path / "dup.txt"
    f.write_text("aa aa aa")
    tool = EditFileTool()
    result = await tool.execute(
        {"path": str(f), "old_string": "aa", "new_string": "bb"},
        ctx,
    )
    assert result.is_error is True
    assert "not unique" in result.content
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_files_tools.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/tools/files.py
from __future__ import annotations

from pathlib import Path

from harness.tools.base import Tool, ToolContext, ToolResult


class ReadFileTool:
    name = "read_file"
    description = "Read file contents. Returns the full text."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute path to the file"},
            "offset": {"type": "integer", "description": "Line offset (1-based)"},
            "limit": {"type": "integer", "description": "Max lines to read"},
        },
        "required": ["path"],
    }
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        path = Path(input["path"])
        if not path.exists():
            return ToolResult(content=f"File not found: {path}", is_error=True)

        try:
            text = path.read_text(encoding="utf-8")
        except Exception as e:
            return ToolResult(content=f"Error reading file: {e}", is_error=True)

        offset = input.get("offset")
        limit = input.get("limit")

        if offset is not None or limit is not None:
            lines = text.splitlines()
            start = max(0, (offset or 1) - 1)
            end = start + limit if limit else len(lines)
            text = "\n".join(lines[start:end])

        return ToolResult(content=text)


class WriteFileTool:
    name = "write_file"
    description = "Write content to a file. Creates the file if it doesn't exist, overwrites if it does."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute path to the file"},
            "content": {"type": "string", "description": "Content to write"},
        },
        "required": ["path", "content"],
    }
    is_concurrency_safe = False
    is_read_only = False

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        path = Path(input["path"])
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            path.write_text(input["content"], encoding="utf-8")
            return ToolResult(content=f"Written to {path}")
        except Exception as e:
            return ToolResult(content=f"Error writing file: {e}", is_error=True)


class EditFileTool:
    name = "edit_file"
    description = "Replace an exact string in a file. The old_string must be unique in the file."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute path to the file"},
            "old_string": {"type": "string", "description": "Exact string to replace"},
            "new_string": {"type": "string", "description": "Replacement string"},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences"},
        },
        "required": ["path", "old_string", "new_string"],
    }
    is_concurrency_safe = False
    is_read_only = False

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        path = Path(input["path"])
        if not path.exists():
            return ToolResult(content=f"File not found: {path}", is_error=True)

        try:
            text = path.read_text(encoding="utf-8")
        except Exception as e:
            return ToolResult(content=f"Error reading file: {e}", is_error=True)

        old = input["old_string"]
        new = input["new_string"]
        replace_all = input.get("replace_all", False)

        if not replace_all:
            count = text.count(old)
            if count == 0:
                return ToolResult(content=f"String not found in file", is_error=True)
            if count > 1:
                return ToolResult(
                    content=f"String appears {count} times in file — not unique. Use replace_all=true or provide more context.",
                    is_error=True,
                )

        text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")
        return ToolResult(content=f"Edited {path}")
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_files_tools.py -v`
Expected: All 6 tests PASS

**Step 5: Commit**

```bash
git add src/harness/tools/files.py tests/test_files_tools.py
git commit -m "feat: add file tools (read, write, edit)"
```

---

### Task 7: Bash, glob, grep tools

**Files:**
- Create: `src/harness/tools/shell.py`
- Create: `tests/test_shell_tools.py`

**Step 1: Write the failing tests**

```python
# tests/test_shell_tools.py
import pytest
from harness.tools.shell import BashTool, GlobTool, GrepTool
from harness.tools.base import ToolContext


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(working_dir=str(tmp_path))


async def test_bash_echo(ctx):
    tool = BashTool()
    result = await tool.execute({"command": "echo hello"}, ctx)
    assert "hello" in result.content
    assert result.is_error is False


async def test_bash_exit_code(ctx):
    tool = BashTool()
    result = await tool.execute({"command": "exit 1"}, ctx)
    assert result.is_error is True


async def test_glob(ctx, tmp_path):
    (tmp_path / "a.py").touch()
    (tmp_path / "b.txt").touch()
    (tmp_path / "c.py").touch()
    tool = GlobTool()
    result = await tool.execute({"pattern": "**/*.py", "path": str(tmp_path)}, ctx)
    assert "a.py" in result.content
    assert "c.py" in result.content
    assert "b.txt" not in result.content


async def test_grep(ctx, tmp_path):
    f = tmp_path / "test.py"
    f.write_text("def hello():\n    return 'world'\n")
    tool = GrepTool()
    result = await tool.execute({"pattern": "hello", "path": str(tmp_path)}, ctx)
    assert "hello" in result.content
    assert result.is_error is False
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_shell_tools.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/tools/shell.py
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

from harness.tools.base import Tool, ToolContext, ToolResult


class BashTool:
    name = "bash"
    description = "Run a shell command and return stdout/stderr."
    input_schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute"},
            "timeout": {"type": "integer", "description": "Timeout in seconds (default 120)"},
        },
        "required": ["command"],
    }
    is_concurrency_safe = False
    is_read_only = False

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        cmd = input["command"]
        timeout = input.get("timeout", 120)

        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=ctx.working_dir,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)

            output = ""
            if stdout:
                output += stdout.decode("utf-8", errors="replace")
            if stderr:
                output += "\n" + stderr.decode("utf-8", errors="replace")

            if proc.returncode != 0:
                return ToolResult(
                    content=f"Exit code {proc.returncode}\n{output}",
                    is_error=True,
                )
            return ToolResult(content=output.strip())

        except asyncio.TimeoutError:
            proc.kill()
            return ToolResult(content=f"Command timed out after {timeout}s", is_error=True)
        except Exception as e:
            return ToolResult(content=f"Error: {e}", is_error=True)


class GlobTool:
    name = "glob"
    description = "Find files matching a glob pattern."
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern (e.g. **/*.py)"},
            "path": {"type": "string", "description": "Directory to search in"},
        },
        "required": ["pattern"],
    }
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        pattern = input["pattern"]
        base = Path(input.get("path", ctx.working_dir))

        try:
            matches = sorted(base.glob(pattern))
            paths = [str(m.relative_to(base)) for m in matches if m.is_file()]
            if not paths:
                return ToolResult(content="No matches found")
            return ToolResult(content="\n".join(paths))
        except Exception as e:
            return ToolResult(content=f"Error: {e}", is_error=True)


class GrepTool:
    name = "grep"
    description = "Search file contents using regex (like ripgrep)."
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex pattern to search"},
            "path": {"type": "string", "description": "Directory to search in"},
            "glob": {"type": "string", "description": "File filter (e.g. *.py)"},
            "context": {"type": "integer", "description": "Lines of context around matches"},
        },
        "required": ["pattern"],
    }
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        import re

        pattern = input["pattern"]
        base = Path(input.get("path", ctx.working_dir))
        glob_filter = input.get("glob")
        context = input.get("context", 0)

        try:
            regex = re.compile(pattern)
        except re.error as e:
            return ToolResult(content=f"Invalid regex: {e}", is_error=True)

        results = []
        try:
            for path in base.rglob("*"):
                if not path.is_file():
                    continue
                if glob_filter and not path.match(glob_filter):
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                    lines = text.splitlines()
                    for i, line in enumerate(lines):
                        if regex.search(line):
                            rel = str(path.relative_to(base))
                            results.append(f"{rel}:{i+1}: {line.strip()}")
                except (PermissionError, OSError):
                    continue
        except Exception as e:
            return ToolResult(content=f"Error: {e}", is_error=True)

        if not results:
            return ToolResult(content="No matches found")
        return ToolResult(content="\n".join(results[:200]))  # cap output
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_shell_tools.py -v`
Expected: All 5 tests PASS

**Step 5: Commit**

```bash
git add src/harness/tools/shell.py tests/test_shell_tools.py
git commit -m "feat: add bash, glob, and grep tools"
```

---

### Task 8: Web tools (search, fetch)

**Files:**
- Create: `src/harness/tools/web.py`
- Create: `tests/test_web_tools.py`

**Step 1: Write the failing tests**

```python
# tests/test_web_tools.py
import pytest
from unittest.mock import AsyncMock, patch
from harness.tools.web import WebSearchTool, WebFetchTool
from harness.tools.base import ToolContext


@pytest.fixture
def ctx():
    return ToolContext()


@patch("harness.tools.web.httpx.AsyncClient")
async def test_web_search(mock_client_cls, ctx):
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response = AsyncMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Result: Python is a programming language"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }
    mock_response.raise_for_status = AsyncMock()
    mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client_cls.return_value.__aexit__ = AsyncMock()

    tool = WebSearchTool()
    result = await tool.execute({"query": "What is Python?"}, ctx)
    assert "Python" in result.content
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_web_tools.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/tools/web.py
from __future__ import annotations

import logging

import httpx

from harness.tools.base import Tool, ToolContext, ToolResult

logger = logging.getLogger(__name__)


class WebFetchTool:
    name = "web_fetch"
    description = "Fetch a URL and return its text content (stripped of HTML)."
    input_schema = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL to fetch"},
            "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)"},
        },
        "required": ["url"],
    }
    is_concurrency_safe = True
    is_read_only = True

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        url = input["url"]
        timeout = input.get("timeout", 30)

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "HarnessAgent/0.1"})
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "")

                if "text/html" in content_type:
                    text = self._strip_html(resp.text)
                else:
                    text = resp.text[:50_000]  # cap at 50KB

                return ToolResult(content=text[:50_000])
        except Exception as e:
            return ToolResult(content=f"Error fetching URL: {e}", is_error=True)

    def _strip_html(self, html: str) -> str:
        """Simple HTML stripping. Use a proper library in production."""
        import re
        text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()


class WebSearchTool:
    name = "web_search"
    description = "Search the web. Returns search results as text."
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
        },
        "required": ["query"],
    }
    is_concurrency_safe = True
    is_read_only = True

    def __init__(self, model_caller=None):
        self._caller = model_caller

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult:
        query = input["query"]
        # Web search delegates to the model if it has browsing capability,
        # otherwise returns a placeholder indicating web search is needed.
        return ToolResult(
            content=f"Web search for '{query}': configure a search API (e.g., Tavily, SerpAPI) to enable web search.",
            is_error=False,
        )
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_web_tools.py -v`
Expected: All tests PASS

**Step 5: Commit**

```bash
git add src/harness/tools/web.py tests/test_web_tools.py
git commit -m "feat: add web fetch and search tools"
```

---

## Phase 4: Agent Loop

### Task 9: Agent state and query loop

**Files:**
- Create: `src/harness/agent/state.py`
- Create: `src/harness/agent/loop.py`
- Create: `src/harness/agent/context.py`
- Create: `tests/test_loop.py`

**Step 1: Write the failing tests**

```python
# tests/test_loop.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from harness.agent.state import QueryState, TurnTracker
from harness.agent.loop import QueryLoop
from harness.config.settings import Settings
from harness.model.schemas import (
    AssistantResponse, Message, Role, TextBlock, TokenUsage,
)


@pytest.fixture
def settings():
    return Settings()


def test_turn_tracker():
    tracker = TurnTracker()
    assert tracker.turn_count == 0
    tracker.increment()
    tracker.increment()
    assert tracker.turn_count == 2


def test_turn_tracker_total_tool_calls():
    tracker = TurnTracker()
    tracker.add_tool_calls(3)
    tracker.add_tool_calls(2)
    assert tracker.total_tool_calls == 5


def test_query_state_initial():
    state = QueryState(settings=Settings())
    assert len(state.messages) == 0
    assert state.total_usage.total == 0


async def test_query_loop_single_turn(settings):
    """Test that loop completes after one non-tool-call response."""
    loop = QueryLoop(settings=settings)

    mock_caller = AsyncMock()
    mock_caller.call.return_value = AssistantResponse(
        content=[TextBlock(type="text", text="Done!")],
        usage=TokenUsage(input_tokens=10, output_tokens=5),
    )
    loop.caller = mock_caller

    events = []
    async for event in loop.run("hello"):
        events.append(event)

    assert len(events) == 1
    assert events[0].text == "Done!"
    assert mock_caller.call.call_count == 1
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_loop.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/agent/state.py
from __future__ import annotations

from dataclasses import dataclass, field

from harness.config.settings import Settings
from harness.model.schemas import Message, TokenUsage


@dataclass
class TurnTracker:
    turn_count: int = 0
    total_tool_calls: int = 0
    errors_recovered: int = 0
    user_corrections: int = 0

    def increment(self):
        self.turn_count += 1

    def add_tool_calls(self, n: int):
        self.total_tool_calls += n

    def record_error_recovery(self):
        self.errors_recovered += 1

    def record_user_correction(self):
        self.user_corrections += 1


@dataclass
class QueryState:
    settings: Settings
    messages: list[Message] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    tracker: TurnTracker = field(default_factory=TurnTracker)
    autocompact_failures: int = 0
    is_compacted: bool = False
```

```python
# src/harness/agent/context.py
from __future__ import annotations

import functools
import os
from pathlib import Path


def build_system_prompt(
    working_dir: str = ".",
    memory_content: str = "",
    skill_index: str = "",
    tool_prompts: str = "",
) -> str:
    """Construct the system prompt. Memoized per session for cache optimization."""
    parts = []

    parts.append("You are Harness Agent, a research and knowledge worker AI assistant.")
    parts.append("")

    if tool_prompts:
        parts.append("## Tools\n")
        parts.append(tool_prompts)
        parts.append("")

    if memory_content:
        parts.append("## Memory\n")
        parts.append(memory_content)
        parts.append("")

    if skill_index:
        parts.append("## Available Skills\n")
        parts.append(skill_index)
        parts.append("")

    # Dynamic context
    parts.append("## Current Context")
    parts.append(f"- Working directory: {working_dir}")
    if os.path.exists(os.path.join(working_dir, ".git")):
        parts.append("- Git repository: yes")
    parts.append("")

    return "\n".join(parts)
```

```python
# src/harness/agent/loop.py
from __future__ import annotations

import logging
from typing import AsyncGenerator

from harness.agent.context import build_system_prompt
from harness.agent.state import QueryState
from harness.config.settings import Settings
from harness.model.caller import ModelCaller
from harness.model.schemas import (
    AssistantResponse, Message, Role, ToolResultBlock,
)
from harness.tools.registry import ToolRegistry
from harness.tools.base import ToolContext

logger = logging.getLogger(__name__)

MAX_TURNS = 50


class QueryLoop:
    def __init__(
        self,
        settings: Settings | None = None,
        caller: ModelCaller | None = None,
        registry: ToolRegistry | None = None,
        working_dir: str = ".",
        memory_content: str = "",
        skill_index: str = "",
    ):
        self.settings = settings or Settings()
        self.caller = caller or ModelCaller(settings=self.settings)
        self.registry = registry or ToolRegistry()
        self.working_dir = working_dir
        self.memory_content = memory_content
        self.skill_index = skill_index
        self._system_prompt_cache: str | None = None

    def _get_system_prompt(self) -> str:
        if self._system_prompt_cache is None:
            tool_prompts = self._build_tool_prompts()
            self._system_prompt_cache = build_system_prompt(
                working_dir=self.working_dir,
                memory_content=self.memory_content,
                skill_index=self.skill_index,
                tool_prompts=tool_prompts,
            )
        return self._system_prompt_cache

    def _build_tool_prompts(self) -> str:
        lines = []
        for tool in self.registry.list_tools():
            lines.append(f"- **{tool.name}**: {tool.description}")
        return "\n".join(lines)

    async def run(self, user_input: str) -> AsyncGenerator[AssistantResponse, None]:
        """Main query loop. Yields final responses."""
        state = QueryState(settings=self.settings)
        state.messages.append(Message(role=Role.USER, content=user_input))

        while state.tracker.turn_count < MAX_TURNS:
            state.tracker.increment()

            # Build prompt
            system = self._get_system_prompt()
            tools = self.registry.get_api_schemas()

            # Call model
            try:
                response = await self.caller.call(
                    messages=state.messages,
                    system=system,
                    tools=tools if tools else None,
                )
            except Exception as e:
                logger.error(f"Model call failed: {e}")
                yield AssistantResponse(
                    content=[],
                    usage=state.total_usage,
                )
                return

            state.total_usage.input_tokens += response.usage.input_tokens
            state.total_usage.output_tokens += response.usage.output_tokens

            # Add assistant message to history
            state.messages.append(
                Message(role=Role.ASSISTANT, content=response.content)
            )

            if not response.has_tool_calls:
                yield response
                return

            # Execute tools
            state.tracker.add_tool_calls(len(response.tool_calls))

            tool_ctx = ToolContext(working_dir=self.working_dir)
            batches = self.registry.partition_tool_calls(response.tool_calls)

            for batch in batches:
                if len(batch) == 1:
                    # Single tool — run directly
                    call = batch[0]
                    result = await self.registry.execute_tool(call, tool_ctx)
                    state.messages.append(
                        Message(
                            role=Role.USER,
                            content=[ToolResultBlock(
                                type="tool_result",
                                tool_use_id=call["id"],
                                content=result.content,
                            )],
                        )
                    )
                else:
                    # Parallel batch
                    import asyncio
                    tasks = [
                        self.registry.execute_tool(call, tool_ctx)
                        for call in batch
                    ]
                    results = await asyncio.gather(*tasks)
                    for call, result in zip(batch, results):
                        state.messages.append(
                            Message(
                                role=Role.USER,
                                content=[ToolResultBlock(
                                    type="tool_result",
                                    tool_use_id=call["id"],
                                    content=result.content,
                                )],
                            )
                        )
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_loop.py -v`
Expected: All 4 tests PASS

**Step 5: Commit**

```bash
git add src/harness/agent/ tests/test_loop.py
git commit -m "feat: add agent state, context builder, and query loop"
```

---

### Task 10: Context compaction

**Files:**
- Create: `src/harness/agent/compact.py`
- Create: `tests/test_compact.py`

**Step 1: Write the failing tests**

```python
# tests/test_compact.py
import pytest
from harness.agent.compact import microcompact, needs_autocompact
from harness.config.settings import Settings
from harness.model.schemas import Message, Role, ToolResultBlock


def test_microcompact_clears_old_tool_results():
    messages = [
        Message(role=Role.USER, content="search for foo"),
        Message(role=Role.ASSISTANT, content=[ToolResultBlock(type="tool_result", tool_use_id="1", content="A" * 500)]),
        Message(role=Role.USER, content="search for bar"),
        Message(role=Role.ASSISTANT, content=[ToolResultBlock(type="tool_result", tool_use_id="2", content="B" * 500)]),
    ]
    compacted = microcompact(messages, max_tool_results=1)
    # Should clear the oldest, keep the newest
    tool_results = [m for m in compacted if isinstance(m.content, list)]
    assert len(tool_results) == 2
    assert tool_results[0].content == "[Old tool result content cleared]"
    assert tool_results[1].content != "[Old tool result content cleared]"


def test_needs_autocompact_below_threshold():
    settings = Settings()
    assert needs_autocompact(50_000, settings) is False


def test_needs_autocompact_above_threshold():
    settings = Settings()
    threshold = settings.agent.context_window - settings.agent.autocompact_buffer
    assert needs_autocompact(threshold + 1000, settings) is True
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_compact.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/agent/compact.py
from __future__ import annotations

from harness.config.settings import Settings
from harness.model.schemas import Message, ToolResultBlock

CLEAR_MARKER = "[Old tool result content cleared]"


def microcompact(
    messages: list[Message],
    max_tool_results: int = 10,
) -> list[Message]:
    """Remove or truncate old tool results to save tokens.
    Keeps the N most recent tool results, clears older ones.
    """
    tool_result_indices = []
    for i, msg in enumerate(messages):
        if isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, ToolResultBlock):
                    tool_result_indices.append((i, msg))

    if len(tool_result_indices) <= max_tool_results:
        return messages

    # Clear all but the most recent max_tool_results
    to_clear = tool_result_indices[: len(tool_result_indices) - max_tool_results]
    result = list(messages)
    for i, msg in to_clear:
        new_blocks = []
        for block in msg.content:
            if isinstance(block, ToolResultBlock):
                new_blocks.append(ToolResultBlock(
                    type="tool_result",
                    tool_use_id=block.tool_use_id,
                    content=CLEAR_MARKER,
                ))
            else:
                new_blocks.append(block)
        result[i] = Message(role=msg.role, content=new_blocks)

    return result


def needs_autocompact(current_tokens: int, settings: Settings) -> bool:
    """Check if context exceeds autocompact threshold."""
    threshold = settings.agent.context_window - settings.agent.autocompact_buffer
    return current_tokens >= threshold
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_compact.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/agent/compact.py tests/test_compact.py
git commit -m "feat: add microcompact and autocompact threshold check"
```

---

## Phase 5: Memory System

### Task 11: Prompt memory (Layer 1)

**Files:**
- Create: `src/harness/memory/prompt_memory.py`
- Create: `tests/test_prompt_memory.py`

**Step 1: Write the failing tests**

```python
# tests/test_prompt_memory.py
import tempfile
from pathlib import Path

import pytest
from harness.memory.prompt_memory import PromptMemory, MemoryType


@pytest.fixture
def mem(tmp_path):
    return PromptMemory(memory_dir=str(tmp_path))


async def test_create_memory(mem):
    await mem.save("user", "Test user is a Python developer")
    content = await mem.load_all()
    assert "Test user is a Python developer" in content


async def test_max_lines(mem):
    for i in range(250):
        await mem.save("project", f"Line {i} of content")
    content = await mem.load_all()
    lines = content.strip().split("\n")
    assert len(lines) <= 200


async def test_memory_types(mem):
    await mem.save("user", "user info")
    await mem.save("feedback", "feedback info")
    await mem.save("project", "project info")
    await mem.save("reference", "reference info")
    content = await mem.load_all()
    assert "user info" in content
    assert "reference info" in content
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_prompt_memory.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/memory/prompt_memory.py
from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)

MEMORY_FILENAME = "MEMORY.md"
MAX_LINES = 200


class MemoryType(str, Enum):
    USER = "user"
    FEEDBACK = "feedback"
    PROJECT = "project"
    REFERENCE = "reference"


class PromptMemory:
    """Layer 1: File-based prompt memory. Loaded every session."""

    def __init__(self, memory_dir: str):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.memory_file = self.memory_dir / MEMORY_FILENAME

    async def save(self, memory_type: str, content: str) -> None:
        """Save a memory entry to MEMORY.md."""
        if not self.memory_file.exists():
            self.memory_file.write_text("", encoding="utf-8")

        existing = self.memory_file.read_text(encoding="utf-8")
        entry = f"\n- [{memory_type}] {content}\n"
        new_content = existing + entry

        # Enforce max lines — keep the most recent
        lines = new_content.strip().split("\n")
        if len(lines) > MAX_LINES:
            lines = lines[-MAX_LINES:]
            new_content = "\n".join(lines) + "\n"

        self.memory_file.write_text(new_content, encoding="utf-8")

    async def load_all(self) -> str:
        """Load all memory content."""
        if not self.memory_file.exists():
            return ""
        return self.memory_file.read_text(encoding="utf-8")

    async def clear(self) -> None:
        """Clear all memory."""
        if self.memory_file.exists():
            self.memory_file.write_text("", encoding="utf-8")
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_prompt_memory.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/memory/prompt_memory.py tests/test_prompt_memory.py
git commit -m "feat: add prompt memory (Layer 1) with line limit enforcement"
```

---

### Task 12: Skill memory (Layer 2)

**Files:**
- Create: `src/harness/memory/skill_memory.py`
- Create: `tests/test_skill_memory.py`

**Step 1: Write the failing tests**

```python
# tests/test_skill_memory.py
import tempfile
from pathlib import Path

import pytest
from harness.memory.skill_memory import SkillMemory, SkillStatus


@pytest.fixture
def mem(tmp_path):
    return SkillMemory(skills_dir=str(tmp_path))


async def test_create_and_load_skill(mem):
    await mem.create("test-skill", "A test skill", "## Procedure\nDo X then Y")
    skill = await mem.load("test-skill")
    assert skill is not None
    assert skill["description"] == "A test skill"
    assert skill["status"] == SkillStatus.PROVISIONAL


async def test_skill_index_progressive_loading(mem):
    await mem.create("skill-a", "Skill A desc", "Content A")
    await mem.create("skill-b", "Skill B desc", "Content B")
    index = await mem.get_index()
    assert len(index) == 2
    assert "skill-a" in index
    assert index["skill-a"] == "Skill A desc"
    # Index should NOT include full content
    assert "Content A" not in str(index)


async def test_patch_skill(mem):
    await mem.create("patchable", "Original desc", "## Procedure\nStep 1")
    await mem.patch("patchable", new_description="Updated desc")
    skill = await mem.load("patchable")
    assert skill["description"] == "Updated desc"


async def test_skill_lifecycle(mem):
    await mem.create("lifecycle-skill", "Lifecycle test", "content")
    skill = await mem.load("lifecycle-skill")
    assert skill["status"] == SkillStatus.PROVISIONAL

    await mem.set_status("lifecycle-skill", SkillStatus.VERIFIED)
    skill = await mem.load("lifecycle-skill")
    assert skill["status"] == SkillStatus.VERIFIED
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_skill_memory.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/memory/skill_memory.py
from __future__ import annotations

import json
import logging
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


class SkillStatus(str, Enum):
    PROVISIONAL = "provisional"
    VERIFIED = "verified"
    DEGRADED = "degraded"
    ARCHIVED = "archived"


class SkillMemory:
    """Layer 2: Skill storage with progressive loading.
    Only name + summary in system prompt; full content loaded on-demand.
    """

    def __init__(self, skills_dir: str):
        self.skills_dir = Path(skills_dir)
        self.skills_dir.mkdir(parents=True, exist_ok=True)

    def _skill_path(self, name: str) -> Path:
        return self.skills_dir / f"{name}.md"

    def _meta_path(self, name: str) -> Path:
        return self.skills_dir / f"{name}.meta.json"

    async def create(self, name: str, description: str, content: str) -> None:
        """Create a new skill."""
        self._skill_path(name).write_text(content, encoding="utf-8")
        meta = {
            "name": name,
            "description": description,
            "status": SkillStatus.PROVISIONAL.value,
            "use_count": 0,
            "success_count": 0,
            "failure_count": 0,
            "consecutive_failures": 0,
            "created_at": _now_iso(),
            "last_used_at": None,
        }
        self._meta_path(name).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    async def load(self, name: str) -> dict | None:
        """Load full skill content + metadata."""
        meta_path = self._meta_path(name)
        if not meta_path.exists():
            return None
        skill_path = self._skill_path(name)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["content"] = skill_path.read_text(encoding="utf-8") if skill_path.exists() else ""
        meta["status"] = SkillStatus(meta["status"])
        return meta

    async def get_index(self) -> dict[str, str]:
        """Return skill index: name -> description (progressive loading).
        This is what gets injected into the system prompt.
        """
        index = {}
        for meta_path in self.skills_dir.glob("*.meta.json"):
            if meta_path.stem.endswith(".meta"):
                name = meta_path.stem[:-5]
            else:
                name = meta_path.stem.replace(".meta", "")
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("status") != SkillStatus.ARCHIVED.value:
                    index[name] = meta.get("description", "")
            except (json.JSONDecodeError, KeyError):
                continue
        return index

    async def patch(self, name: str, new_description: str | None = None, new_content: str | None = None) -> None:
        """Patch a skill (partial update)."""
        meta_path = self._meta_path(name)
        if not meta_path.exists():
            raise FileNotFoundError(f"Skill not found: {name}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if new_description:
            meta["description"] = new_description
        if new_content:
            self._skill_path(name).write_text(new_content, encoding="utf-8")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    async def set_status(self, name: str, status: SkillStatus) -> None:
        meta_path = self._meta_path(name)
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["status"] = status.value
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    async def list_skills(self) -> list[str]:
        """List all skill names."""
        return [p.stem.replace(".meta", "") for p in self.skills_dir.glob("*.meta.json")]

    async def record_use(self, name: str, success: bool) -> None:
        """Record a skill usage for lifecycle management."""
        meta_path = self._meta_path(name)
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["use_count"] = meta.get("use_count", 0) + 1
        meta["last_used_at"] = _now_iso()
        if success:
            meta["success_count"] = meta.get("success_count", 0) + 1
            meta["consecutive_failures"] = 0
        else:
            meta["failure_count"] = meta.get("failure_count", 0) + 1
            meta["consecutive_failures"] = meta.get("consecutive_failures", 0) + 1
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_skill_memory.py -v`
Expected: All 4 tests PASS

**Step 5: Commit**

```bash
git add src/harness/memory/skill_memory.py tests/test_skill_memory.py
git commit -m "feat: add skill memory (Layer 2) with progressive loading and lifecycle"
```

---

### Task 13: Episodic memory (Layer 3)

**Files:**
- Create: `src/harness/memory/episodic_memory.py`
- Create: `tests/test_episodic_memory.py`

**Step 1: Write the failing tests**

```python
# tests/test_episodic_memory.py
import tempfile

import pytest
from harness.memory.episodic_memory import EpisodicMemory


@pytest.fixture
def mem(tmp_path):
    db_path = tmp_path / "test.db"
    return EpisodicMemory(db_path=str(db_path))


async def test_store_and_retrieve(mem):
    await mem.store_session(
        task_description="Research Python async patterns",
        tool_calls=["read_file", "grep", "bash"],
        outcome="success",
        summary="Found that asyncio.gather is the recommended pattern",
    )
    results = await mem.search("async")
    assert len(results) >= 1
    assert "async" in results[0]["task_description"].lower()


async def test_store_with_errors(mem):
    await mem.store_session(
        task_description="Fix import error",
        tool_calls=["bash", "edit_file", "bash"],
        outcome="success",
        summary="Fixed circular import by lazy loading",
        errors=["ModuleNotFoundError: no module named 'foo'"],
        corrections=None,
    )
    results = await mem.search("import error")
    assert len(results) >= 1


async def test_search_no_results(mem):
    results = await mem.search("nonexistent_query_xyz")
    assert len(results) == 0
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_episodic_memory.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/memory/episodic_memory.py
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_description TEXT NOT NULL,
    tool_calls TEXT NOT NULL,
    outcome TEXT NOT NULL,
    summary TEXT,
    errors TEXT,
    corrections TEXT,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(
    task_description,
    summary,
    errors,
    content=sessions,
    content_rowid=id
);
"""


class EpisodicMemory:
    """Layer 3: SQLite + FTS5 episodic memory for session archives."""

    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)

    async def store_session(
        self,
        task_description: str,
        tool_calls: list[str],
        outcome: str,
        summary: str = "",
        errors: list[str] | None = None,
        corrections: list[str] | None = None,
    ) -> int:
        """Store a completed session for future retrieval."""
        now = datetime.now(timezone.utc).isoformat()
        cursor = self._conn.execute(
            """INSERT INTO sessions
               (task_description, tool_calls, outcome, summary, errors, corrections, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                task_description,
                json.dumps(tool_calls),
                outcome,
                summary,
                json.dumps(errors) if errors else None,
                json.dumps(corrections) if corrections else None,
                now,
            ),
        )
        self._conn.commit()
        return cursor.lastrowid

    async def search(self, query: str, limit: int = 5) -> list[dict]:
        """Full-text search across session archives."""
        rows = self._conn.execute(
            """SELECT s.id, s.task_description, s.tool_calls, s.outcome,
                      s.summary, s.errors, s.created_at
               FROM sessions_fts f
               JOIN sessions s ON s.id = f.rowid
               WHERE sessions_fts MATCH ?
               ORDER BY rank
               LIMIT ?""",
            (query, limit),
        ).fetchall()

        results = []
        for row in rows:
            results.append({
                "id": row["id"],
                "task_description": row["task_description"],
                "tool_calls": json.loads(row["tool_calls"]),
                "outcome": row["outcome"],
                "summary": row["summary"],
                "errors": json.loads(row["errors"]) if row["errors"] else None,
                "created_at": row["created_at"],
            })
        return results

    async def get_recent(self, limit: int = 10) -> list[dict]:
        """Get the most recent sessions."""
        rows = self._conn.execute(
            """SELECT id, task_description, tool_calls, outcome, summary, errors, created_at
               FROM sessions ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()

        results = []
        for row in rows:
            results.append({
                "id": row["id"],
                "task_description": row["task_description"],
                "tool_calls": json.loads(row["tool_calls"]),
                "outcome": row["outcome"],
                "summary": row["summary"],
                "errors": json.loads(row["errors"]) if row["errors"] else None,
                "created_at": row["created_at"],
            })
        return results

    def close(self):
        self._conn.close()
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_episodic_memory.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/memory/episodic_memory.py tests/test_episodic_memory.py
git commit -m "feat: add episodic memory (Layer 3) with SQLite FTS5 search"
```

---

### Task 14: Memory loader (unified)

**Files:**
- Create: `src/harness/memory/loader.py`
- Create: `tests/test_memory_loader.py`

**Step 1: Write the failing tests**

```python
# tests/test_memory_loader.py
import tempfile

import pytest
from harness.memory.loader import MemoryLoader


@pytest.fixture
def loader(tmp_path):
    return MemoryLoader(
        memory_dir=str(tmp_path / "memory"),
        skills_dir=str(tmp_path / "skills"),
        episodic_db=str(tmp_path / "episodic.db"),
    )


async def test_load_prompt_content(loader):
    await loader.prompt_memory.save("user", "Test user")
    content = await loader.load_prompt_content()
    assert "Test user" in content


async def test_load_skill_index(loader):
    await loader.skill_memory.create("test-skill", "A skill", "content")
    index = await loader.load_skill_index()
    assert "test-skill" in index


async def test_format_skill_index(loader):
    await loader.skill_memory.create("research", "Deep research", "content")
    await loader.skill_memory.create("summarize", "Summarize papers", "content")
    formatted = await loader.format_skill_index()
    assert "- [research]" in formatted
    assert "Deep research" in formatted
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_memory_loader.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/memory/loader.py
from __future__ import annotations

from harness.memory.prompt_memory import PromptMemory
from harness.memory.skill_memory import SkillMemory
from harness.memory.episodic_memory import EpisodicMemory


class MemoryLoader:
    """Unified memory loading — assembles prompt content from all layers."""

    def __init__(
        self,
        memory_dir: str,
        skills_dir: str,
        episodic_db: str,
        user_model_dir: str = "",
    ):
        self.prompt_memory = PromptMemory(memory_dir=memory_dir)
        self.skill_memory = SkillMemory(skills_dir=skills_dir)
        self.episodic_memory = EpisodicMemory(db_path=episodic_db)
        self.user_model_dir = user_model_dir

    async def load_prompt_content(self) -> str:
        """Load Layer 1 (prompt memory) content for system prompt."""
        return await self.prompt_memory.load_all()

    async def load_skill_index(self) -> dict[str, str]:
        """Load skill index (name -> description) for progressive loading."""
        return await self.skill_memory.get_index()

    async def format_skill_index(self) -> str:
        """Format skill index as markdown for system prompt injection."""
        index = await self.load_skill_index()
        if not index:
            return ""
        lines = []
        for name, desc in sorted(index.items()):
            lines.append(f"- [{name}]: {desc}")
        return "\n".join(lines)

    async def load_episodic_context(self, query: str = "", limit: int = 3) -> str:
        """Search episodic memory and return formatted results."""
        if query:
            results = await self.episodic_memory.search(query, limit=limit)
        else:
            results = await self.episodic_memory.get_recent(limit=limit)

        if not results:
            return ""

        lines = ["## Relevant Past Experience"]
        for r in results:
            lines.append(f"- **Task**: {r['task_description']}")
            lines.append(f"  **Outcome**: {r['outcome']}")
            if r.get("summary"):
                lines.append(f"  **Summary**: {r['summary']}")
        return "\n".join(lines)
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_loader.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/memory/loader.py tests/test_memory_loader.py
git commit -m "feat: add unified memory loader"
```

---

## Phase 6: Self-Evolution Engine

### Task 15: Confidence scoring and gating

**Files:**
- Create: `src/harness/evolution/confidence.py`
- Create: `tests/test_confidence.py`

**Step 1: Write the failing tests**

```python
# tests/test_confidence.py
from harness.evolution.confidence import (
    ConfidenceGating, GateDecision, ConfidenceSignals,
)


def test_high_confidence():
    signals = ConfidenceSignals(
        task_success=1.0,
        error_recovery=1.0,
        user_correction=0.0,
        tool_success_rate=1.0,
    )
    gating = ConfidenceGating()
    decision = gating.evaluate(signals)
    assert decision == GateDecision.AUTO_SAVE


def test_low_confidence():
    signals = ConfidenceSignals(
        task_success=0.0,
        error_recovery=0.0,
        user_correction=1.0,
        tool_success_rate=0.0,
    )
    gating = ConfidenceGating()
    decision = gating.evaluate(signals)
    assert decision == GateDecision.DISCARD


def test_medium_confidence():
    signals = ConfidenceSignals(
        task_success=0.7,
        error_recovery=0.5,
        user_correction=0.0,
        tool_success_rate=0.6,
    )
    gating = ConfidenceGating()
    decision = gating.evaluate(signals)
    assert decision == GateDecision.USER_CONFIRM
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_confidence.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/evolution/confidence.py
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GateDecision(str, Enum):
    AUTO_SAVE = "auto_save"
    USER_CONFIRM = "user_confirm"
    DISCARD = "discard"


@dataclass
class ConfidenceSignals:
    task_success: float = 0.0  # 0-1
    error_recovery: float = 0.0  # 0-1
    user_correction: float = 0.0  # 0-1 (1 = was corrected)
    tool_success_rate: float = 0.0  # 0-1


class ConfidenceGating:
    """Three-tier confidence gating for learned knowledge."""

    # Weights from design doc
    W_TASK_SUCCESS = 0.4
    W_ERROR_RECOVERY = 0.15
    W_USER_CORRECTION = 0.2  # inverted: correction reduces confidence
    W_TOOL_SUCCESS = 0.25

    def __init__(
        self,
        high_threshold: float = 0.8,
        medium_threshold: float = 0.5,
    ):
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def evaluate(self, signals: ConfidenceSignals) -> GateDecision:
        score = (
            self.W_TASK_SUCCESS * signals.task_success
            + self.W_ERROR_RECOVERY * signals.error_recovery
            + self.W_USER_CORRECTION * (1.0 - signals.user_correction)  # inverted
            + self.W_TOOL_SUCCESS * signals.tool_success_rate
        )

        if score >= self.high_threshold:
            return GateDecision.AUTO_SAVE
        elif score >= self.medium_threshold:
            return GateDecision.USER_CONFIRM
        else:
            return GateDecision.DISCARD
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_confidence.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/evolution/confidence.py tests/test_confidence.py
git commit -m "feat: add confidence scoring and three-tier gating"
```

---

### Task 16: Periodic nudge and skill creator

**Files:**
- Create: `src/harness/evolution/nudge.py`
- Create: `src/harness/evolution/skill_creator.py`
- Create: `tests/test_evolution.py`

**Step 1: Write the failing tests**

```python
# tests/test_evolution.py
from harness.evolution.nudge import should_nudge
from harness.evolution.skill_creator import SkillCreationTrigger


def test_should_nudge_at_interval():
    assert should_nudge(turn_count=5, interval=5) is True
    assert should_nudge(turn_count=10, interval=5) is True
    assert should_nudge(turn_count=3, interval=5) is False


def test_trigger_many_tool_calls():
    trigger = SkillCreationTrigger()
    signals = trigger.evaluate(
        tool_call_count=6,
        had_error_recovery=True,
        had_user_correction=False,
    )
    assert signals["should_create"] is True
    assert "complex_task" in signals["reasons"]


def test_trigger_error_recovery():
    trigger = SkillCreationTrigger()
    signals = trigger.evaluate(
        tool_call_count=2,
        had_error_recovery=True,
        had_user_correction=False,
    )
    assert signals["should_create"] is True
    assert "error_recovery" in signals["reasons"]


def test_no_trigger():
    trigger = SkillCreationTrigger()
    signals = trigger.evaluate(
        tool_call_count=2,
        had_error_recovery=False,
        had_user_correction=False,
    )
    assert signals["should_create"] is False
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_evolution.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/evolution/nudge.py
from __future__ import annotations


def should_nudge(turn_count: int, interval: int) -> bool:
    """Check if it's time for a periodic reflection nudge."""
    return turn_count > 0 and turn_count % interval == 0


def build_nudge_prompt() -> str:
    """Build the reflection prompt injected at nudge time."""
    return (
        "\n\n<reflection_nudge>\n"
        "Review your recent actions in this conversation. Consider:\n"
        "- Did you discover a non-obvious effective workflow?\n"
        "- Did you recover from an error successfully?\n"
        "- Did the user correct your approach?\n"
        "- Would a reusable skill improve future performance on similar tasks?\n"
        "If any of these apply, use the skill tool to create or patch a skill.\n"
        "</reflection_nudge>"
    )
```

```python
# src/harness/evolution/skill_creator.py
from __future__ import annotations


class SkillCreationTrigger:
    """Evaluates whether the current task warrants autonomous skill creation."""

    def __init__(
        self,
        min_tool_calls: int = 5,
    ):
        self.min_tool_calls = min_tool_calls

    def evaluate(
        self,
        tool_call_count: int,
        had_error_recovery: bool,
        had_user_correction: bool,
    ) -> dict:
        """Evaluate skill creation triggers. Returns dict with should_create and reasons."""
        reasons = []

        if tool_call_count >= self.min_tool_calls:
            reasons.append("complex_task")

        if had_error_recovery:
            reasons.append("error_recovery")

        if had_user_correction:
            reasons.append("user_correction")

        return {
            "should_create": len(reasons) > 0,
            "reasons": reasons,
        }
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_evolution.py -v`
Expected: All 4 tests PASS

**Step 5: Commit**

```bash
git add src/harness/evolution/nudge.py src/harness/evolution/skill_creator.py tests/test_evolution.py
git commit -m "feat: add periodic nudge and skill creation triggers"
```

---

### Task 17: Independent verifier

**Files:**
- Create: `src/harness/evolution/verifier.py`
- Create: `tests/test_verifier.py`

**Step 1: Write the failing tests**

```python
# tests/test_verifier.py
import pytest
from harness.evolution.verifier import VerificationResult, format_verification_prompt


def test_verification_result_pass():
    result = VerificationResult(passed=True, issues=[], security_concerns=[])
    assert result.passed is True


def test_verification_result_fail():
    result = VerificationResult(
        passed=False,
        issues=["Logic error: X should be Y"],
        security_concerns=["Potential injection in line 5"],
    )
    assert result.passed is False
    assert len(result.issues) == 1


def test_format_verification_prompt():
    prompt = format_verification_prompt(
        skill_name="test-skill",
        skill_content="## Procedure\n1. Do X\n2. Do Y",
        context="Used during file analysis task",
    )
    assert "test-skill" in prompt
    assert "Do X" in prompt
    assert "file analysis" in prompt
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_verifier.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/evolution/verifier.py
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VerificationResult:
    passed: bool
    issues: list[str] = field(default_factory=list)
    security_concerns: list[str] = field(default_factory=list)
    logic_errors: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


def format_verification_prompt(
    skill_name: str,
    skill_content: str,
    context: str = "",
) -> str:
    """Build the verification prompt for the independent verifier agent."""
    return f"""You are an independent verifier. Review this skill for correctness, security, and quality.

<task_data>
<skill_name>{skill_name}</skill_name>
<skill_content>
{skill_content}
</skill_content>
<context>{context}</context>
</task_data>

Evaluate the skill for:
1. **Correctness**: Does the procedure describe steps that would actually work?
2. **Security**: Any injection vulnerabilities, hardcoded secrets, or dangerous patterns?
3. **Logic**: Any logical errors or contradictions?
4. **Quality**: Is it clear, specific, and actionable?

Respond in JSON format:
{{
  "passed": true/false,
  "issues": ["..."],
  "security_concerns": ["..."],
  "logic_errors": ["..."],
  "suggestions": ["..."]
}}

Fail-closed: if unsure, set passed=false."""
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_verifier.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/evolution/verifier.py tests/test_verifier.py
git commit -m "feat: add independent verification system"
```

---

### Task 18: Memory auditor

**Files:**
- Create: `src/harness/evolution/auditor.py`
- Create: `tests/test_auditor.py`

**Step 1: Write the failing tests**

```python
# tests/test_auditor.py
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest
from harness.evolution.auditor import MemoryAuditor
from harness.memory.skill_memory import SkillMemory, SkillStatus


@pytest.fixture
def auditor(tmp_path):
    skill_mem = SkillMemory(skills_dir=str(tmp_path / "skills"))
    return MemoryAuditor(skill_memory=skill_mem)


async def test_audit_archives_unused_skills(auditor):
    mem = auditor.skill_memory
    # Create a skill and set its last_used_at to 40 days ago
    await mem.create("old-skill", "Old skill", "content")
    meta_path = mem._meta_path("old-skill")
    import json
    meta = json.loads(meta_path.read_text())
    meta["last_used_at"] = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    meta_path.write_text(json.dumps(meta))

    report = await auditor.audit()
    assert "old-skill" in report["archived"]


async def test_audit_no_action_for_active_skills(auditor):
    mem = auditor.skill_memory
    await mem.create("active-skill", "Active", "content")
    report = await auditor.audit()
    assert "active-skill" not in report["archived"]
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_auditor.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/evolution/auditor.py
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path

from harness.memory.skill_memory import SkillMemory, SkillStatus

logger = logging.getLogger(__name__)


class MemoryAuditor:
    """Periodic memory audit — archives unused/degraded skills."""

    def __init__(
        self,
        skill_memory: SkillMemory,
        archive_unused_days: int = 30,
    ):
        self.skill_memory = skill_memory
        self.archive_unused_days = archive_unused_days

    async def audit(self) -> dict:
        """Run audit. Returns report of actions taken."""
        report = {
            "archived": [],
            "degraded": [],
            "flagged_stale": [],
            "total_skills": 0,
        }

        skills = await self.skill_memory.list_skills()
        report["total_skills"] = len(skills)
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.archive_unused_days)

        for name in skills:
            skill = await self.skill_memory.load(name)
            if skill is None:
                continue

            meta_path = self.skill_memory._meta_path(name)
            meta = json.loads(meta_path.read_text())

            # Check for unused skills
            last_used = meta.get("last_used_at")
            if last_used:
                last_used_dt = datetime.fromisoformat(last_used)
                if last_used_dt < cutoff and skill["status"] != SkillStatus.ARCHIVED:
                    await self.skill_memory.set_status(name, SkillStatus.ARCHIVED)
                    report["archived"].append(name)
                    continue

            # Check for degraded skills (high failure rate)
            use_count = meta.get("use_count", 0)
            if use_count >= 3:
                success_rate = meta.get("success_count", 0) / use_count
                if success_rate < 0.5 and skill["status"] == SkillStatus.VERIFIED:
                    await self.skill_memory.set_status(name, SkillStatus.DEGRADED)
                    report["degraded"].append(name)

        return report
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_auditor.py -v`
Expected: All 2 tests PASS

**Step 5: Commit**

```bash
git add src/harness/evolution/auditor.py tests/test_auditor.py
git commit -m "feat: add memory auditor for skill lifecycle management"
```

---

## Phase 7: CLI REPL

### Task 19: CLI REPL with prompt_toolkit

**Files:**
- Create: `src/harness/cli/repl.py`
- Create: `src/harness/cli/renderer.py`
- Create: `src/harness/cli/commands.py`
- Create: `tests/test_commands.py`

**Step 1: Write the failing tests**

```python
# tests/test_commands.py
from harness.cli.commands import handle_slash_command, CommandResult


def test_help_command():
    result = handle_slash_command("/help")
    assert result.is_command is True
    assert "Available commands" in result.output


def test_clear_command():
    result = handle_slash_command("/clear")
    assert result.is_command is True
    assert result.clear_history is True


def test_non_command():
    result = handle_slash_command("hello world")
    assert result.is_command is False


def test_skills_command():
    result = handle_slash_command("/skills")
    assert result.is_command is True
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_commands.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/cli/commands.py
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CommandResult:
    is_command: bool
    output: str = ""
    clear_history: bool = False
    exit_repl: bool = False


def handle_slash_command(input: str) -> CommandResult:
    """Handle slash commands. Returns CommandResult with appropriate flags."""
    cmd = input.strip().lower()

    if cmd == "/help":
        return CommandResult(
            is_command=True,
            output=(
                "Available commands:\n"
                "  /help     — Show this help message\n"
                "  /skills   — List available skills\n"
                "  /memory   — Show current memory\n"
                "  /compact  — Force context compaction\n"
                "  /clear    — Clear conversation history\n"
                "  /config   — Show current configuration\n"
                "  /exit     — Exit the agent\n"
            ),
        )

    if cmd == "/clear":
        return CommandResult(is_command=True, clear_history=True)

    if cmd == "/exit" or cmd == "/quit":
        return CommandResult(is_command=True, exit_repl=True)

    if cmd == "/skills":
        return CommandResult(is_command=True, output="Skills: (loaded dynamically)")

    if cmd == "/memory":
        return CommandResult(is_command=True, output="Memory: (loaded dynamically)")

    if cmd == "/compact":
        return CommandResult(is_command=True, output="Compaction triggered.")

    if cmd == "/config":
        return CommandResult(is_command=True, output="Config: (loaded dynamically)")

    return CommandResult(is_command=False)
```

```python
# src/harness/cli/renderer.py
from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown

console = Console()


def render_response(text: str) -> None:
    """Render agent response as markdown."""
    console.print(Markdown(text))


def render_error(text: str) -> None:
    """Render an error message."""
    console.print(f"[red]Error: {text}[/red]")


def render_info(text: str) -> None:
    """Render an info message."""
    console.print(f"[dim]{text}[/dim]")


def render_tool_call(name: str, input_summary: str) -> None:
    """Render a tool call indicator."""
    console.print(f"[blue]{name}[/blue] {input_summary}")


def render_streaming_chunk(chunk: str) -> None:
    """Render a streaming text chunk."""
    console.print(chunk, end="")
```

```python
# src/harness/cli/repl.py
from __future__ import annotations

import asyncio
import logging

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory

from harness.cli.commands import handle_slash_command, CommandResult
from harness.cli.renderer import render_response, render_error, render_info

logger = logging.getLogger(__name__)


class REPL:
    def __init__(self, query_loop_factory=None):
        self.query_loop_factory = query_loop_factory
        self.session = PromptSession(history=InMemoryHistory())
        self.running = True

    async def run(self):
        """Main REPL loop."""
        render_info("Harness Agent v0.1.0 — type /help for commands")

        while self.running:
            try:
                user_input = await self.session.prompt_async("harness> ")
            except (EOFError, KeyboardInterrupt):
                break

            if not user_input.strip():
                continue

            # Handle slash commands
            result = handle_slash_command(user_input)
            if result.is_command:
                if result.output:
                    render_info(result.output)
                if result.clear_history:
                    self.session.history.clear()
                    render_info("History cleared.")
                if result.exit_repl:
                    break
                continue

            # Run agent loop
            try:
                loop = self.query_loop_factory()
                async for response in loop.run(user_input):
                    if response.text:
                        render_response(response.text)
                    render_info(
                        f"[{response.usage.input_tokens}in / {response.usage.output_tokens}out tokens]"
                    )
            except Exception as e:
                render_error(str(e))

        render_info("Goodbye!")
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_commands.py -v`
Expected: All 4 tests PASS

**Step 5: Commit**

```bash
git add src/harness/cli/ tests/test_commands.py
git commit -m "feat: add CLI REPL with slash commands and rich rendering"
```

---

## Phase 8: Integration

### Task 20: Wire everything together

**Files:**
- Modify: `src/harness/__main__.py`
- Create: `src/harness/app.py`
- Create: `tests/test_integration.py`

**Step 1: Write the failing tests**

```python
# tests/test_integration.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from harness.app import HarnessApp


@pytest.fixture
def app(tmp_path):
    return HarnessApp(
        working_dir=str(tmp_path),
        memory_dir=str(tmp_path / "memory"),
        skills_dir=str(tmp_path / "skills"),
        episodic_db=str(tmp_path / "episodic.db"),
        api_key="test-key",
    )


def test_app_initializes(app):
    assert app.registry is not None
    assert len(app.registry.list_tools()) > 0


def test_app_has_all_tools(app):
    tools = [t.name for t in app.registry.list_tools()]
    assert "bash" in tools
    assert "read_file" in tools
    assert "write_file" in tools
    assert "edit_file" in tools
    assert "glob" in tools
    assert "grep" in tools
    assert "web_fetch" in tools
    assert "web_search" in tools


async def test_app_creates_query_loop(app):
    loop = app.create_query_loop()
    assert loop is not None
    assert loop.caller is not None
    assert loop.registry is not None
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_integration.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/app.py
from __future__ import annotations

import os
from pathlib import Path

from harness.agent.loop import QueryLoop
from harness.config.settings import Settings
from harness.memory.loader import MemoryLoader
from harness.memory.prompt_memory import PromptMemory
from harness.model.caller import ModelCaller
from harness.tools.registry import ToolRegistry
from harness.tools.files import ReadFileTool, WriteFileTool, EditFileTool
from harness.tools.shell import BashTool, GlobTool, GrepTool
from harness.tools.web import WebFetchTool, WebSearchTool


class HarnessApp:
    """Main application — wires together all components."""

    def __init__(
        self,
        working_dir: str = ".",
        memory_dir: str = "~/.harness/memory",
        skills_dir: str = "~/.harness/skills",
        episodic_db: str = "~/.harness/episodic.db",
        api_key: str | None = None,
        base_url: str | None = None,
        settings: Settings | None = None,
    ):
        self.working_dir = working_dir
        self.settings = settings or Settings()

        # Expand paths
        self.memory_dir = os.path.expanduser(memory_dir)
        self.skills_dir = os.path.expanduser(skills_dir)
        self.episodic_db = os.path.expanduser(episodic_db)

        # Tool registry
        self.registry = ToolRegistry()
        self._register_builtin_tools()

        # Model caller
        self.caller = ModelCaller(
            settings=self.settings,
            api_key=api_key,
            base_url=base_url,
        )

        # Memory
        self.memory_loader = MemoryLoader(
            memory_dir=self.memory_dir,
            skills_dir=self.skills_dir,
            episodic_db=self.episodic_db,
        )

    def _register_builtin_tools(self):
        self.registry.register(ReadFileTool())
        self.registry.register(WriteFileTool())
        self.registry.register(EditFileTool())
        self.registry.register(BashTool())
        self.registry.register(GlobTool())
        self.registry.register(GrepTool())
        self.registry.register(WebFetchTool())
        self.registry.register(WebSearchTool())

    async def create_query_loop(self) -> QueryLoop:
        """Create a query loop with current memory state."""
        memory_content = await self.memory_loader.load_prompt_content()
        skill_index = await self.memory_loader.format_skill_index()

        return QueryLoop(
            settings=self.settings,
            caller=self.caller,
            registry=self.registry,
            working_dir=self.working_dir,
            memory_content=memory_content,
            skill_index=skill_index,
        )
```

```python
# src/harness/__main__.py
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from harness.app import HarnessApp
from harness.cli.repl import REPL


def main():
    parser = argparse.ArgumentParser(description="Harness Agent — self-evolving research assistant")
    parser.add_argument("--api-key", default=os.environ.get("GLM_API_KEY"), help="GLM API key")
    parser.add_argument("--base-url", default=None, help="GLM API base URL")
    parser.add_argument("--memory-dir", default="~/.harness/memory", help="Memory directory")
    parser.add_argument("--skills-dir", default="~/.harness/skills", help="Skills directory")
    parser.add_argument("--episodic-db", default="~/.harness/episodic.db", help="Episodic memory DB path")
    args = parser.parse_args()

    app = HarnessApp(
        working_dir=os.getcwd(),
        memory_dir=args.memory_dir,
        skills_dir=args.skills_dir,
        episodic_db=args.episodic_db,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    async def create_loop():
        return await app.create_query_loop()

    repl = REPL(query_loop_factory=create_loop)
    asyncio.run(repl.run())


if __name__ == "__main__":
    main()
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_integration.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/app.py src/harness/__main__.py tests/test_integration.py
git commit -m "feat: wire all components together in HarnessApp"
```

---

## Phase 9: GEPA Offline Evolution

### Task 21: GEPA trajectory analyzer and skill mutator

**Files:**
- Create: `src/harness/evolution/gepa/trajectory.py`
- Create: `src/harness/evolution/gepa/mutator.py`
- Create: `src/harness/evolution/gepa/gate.py`
- Create: `tests/test_gepa.py`

**Step 1: Write the failing tests**

```python
# tests/test_gepa.py
from harness.evolution.gepa.gate import EvolutionGate, GateResult
from harness.evolution.gepa.mutator import SkillMutator


def test_gate_passes_valid_skill():
    gate = EvolutionGate()
    content = "## Name\n## Description\n## Procedure\n1. Step one\n2. Step two\n"
    result = gate.validate("test-skill", content)
    assert result.passed is True


def test_gate_rejects_oversized_skill():
    gate = EvolutionGate(max_size_bytes=100)
    content = "X" * 200
    result = gate.validate("big-skill", content)
    assert result.passed is False
    assert "size" in result.reason.lower()


def test_mutator_propose_improvement():
    mutator = SkillMutator()
    proposal = mutator.propose(
        skill_name="test",
        current_content="## Procedure\n1. Do X\n2. Do Y\n",
        failure_analysis="Step 2 fails because Y depends on X's output",
    )
    assert proposal is not None
    assert len(proposal) > 0
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_gepa.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/evolution/gepa/trajectory.py
from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryPoint:
    turn: int
    action: str  # tool name or "response"
    input_summary: str
    output_summary: str
    success: bool
    error: str | None = None


@dataclass
class Trajectory:
    task_description: str
    outcome: str  # "success" | "failure"
    points: list[TrajectoryPoint] = field(default_factory=list)

    def find_failure_points(self) -> list[TrajectoryPoint]:
        """Return points where errors occurred."""
        return [p for p in self.points if not p.success]

    def failure_analysis(self) -> str:
        """Generate a text description of failures for the mutator."""
        failures = self.find_failure_points()
        if not failures:
            return "No failures found in trajectory."

        lines = [f"Task: {self.task_description}", f"Outcome: {self.outcome}", "Failures:"]
        for f in failures:
            lines.append(f"  Turn {f.turn}: {f.action} — {f.error or 'unknown error'}")
        return "\n".join(lines)
```

```python
# src/harness/evolution/gepa/mutator.py
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class SkillMutator:
    """Proposes targeted skill improvements based on failure analysis.

    In production, this would call an LLM to analyze failures and propose
    specific changes. This is a structural placeholder.
    """

    def propose(
        self,
        skill_name: str,
        current_content: str,
        failure_analysis: str,
    ) -> str | None:
        """Propose an improved version of the skill based on failure analysis.

        Returns the proposed new content, or None if no improvement possible.
        """
        if not failure_analysis or "No failures" in failure_analysis:
            return None

        # Placeholder: in production, this calls an LLM with:
        # "Given this skill and this failure analysis, propose a specific improvement."
        # The LLM response is validated by the EvolutionGate before saving.

        logger.info(f"GEPA mutator: proposing improvement for {skill_name}")
        return f"{current_content}\n\n## Improvement Notes\n{failure_analysis}"
```

```python
# src/harness/evolution/gepa/gate.py
from __future__ import annotations

from dataclasses import dataclass

from harness.evolution.gepa.trajectory import Trajectory


@dataclass
class GateResult:
    passed: bool
    reason: str = ""


class EvolutionGate:
    """Validation gate for GEPA-evolved skills."""

    def __init__(
        self,
        max_size_bytes: int = 15_000,
        required_sections: list[str] | None = None,
    ):
        self.max_size_bytes = max_size_bytes
        self.required_sections = required_sections or ["name", "description", "procedure"]

    def validate(self, skill_name: str, content: str) -> GateResult:
        """Validate a proposed skill against evolution constraints."""
        # Size check
        if len(content.encode("utf-8")) > self.max_size_bytes:
            return GateResult(
                passed=False,
                reason=f"Skill exceeds size limit ({len(content.encode('utf-8'))} > {self.max_size_bytes} bytes)",
            )

        # Required sections check (case-insensitive)
        content_lower = content.lower()
        for section in self.required_sections:
            if section not in content_lower:
                return GateResult(
                    passed=False,
                    reason=f"Missing required section: {section}",
                )

        return GateResult(passed=True, reason="Validation passed")
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_gepa.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/evolution/gepa/ tests/test_gepa.py
git commit -m "feat: add GEPA evolution engine (trajectory, mutator, gate)"
```

---

## Phase 10: Sub-Agent System

### Task 22: Sub-agent orchestration

**Files:**
- Create: `src/harness/subagent/orchestrator.py`
- Create: `src/harness/subagent/agents.py`
- Create: `tests/test_subagent.py`

**Step 1: Write the failing tests**

```python
# tests/test_subagent.py
import pytest
from harness.subagent.agents import AGENT_TYPES, AgentType


def test_agent_types_defined():
    assert AgentType.GENERAL in AGENT_TYPES
    assert AgentType.EXPLORE in AGENT_TYPES
    assert AgentType.PLAN in AGENT_TYPES
    assert AgentType.VERIFY in AGENT_TYPES


def test_explore_agent_read_only_tools():
    config = AGENT_TYPES[AgentType.EXPLORE]
    assert all(t in config.allowed_tools for t in ["read_file", "glob", "grep"])
    assert "write_file" not in config.allowed_tools
    assert "bash" not in config.allowed_tools


def test_general_agent_all_tools():
    config = AGENT_TYPES[AgentType.GENERAL]
    assert len(config.allowed_tools) > len(AGENT_TYPES[AgentType.EXPLORE].allowed_tools)
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_subagent.py -v`
Expected: FAIL (ImportError)

**Step 3: Write the implementation**

```python
# src/harness/subagent/agents.py
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AgentType(str, Enum):
    GENERAL = "general"
    EXPLORE = "explore"
    PLAN = "plan"
    VERIFY = "verify"


@dataclass(frozen=True)
class AgentConfig:
    name: str
    description: str
    allowed_tools: list[str]
    max_turns: int = 20


AGENT_TYPES: dict[AgentType, AgentConfig] = {
    AgentType.GENERAL: AgentConfig(
        name="general-purpose",
        description="General-purpose agent for complex multi-step tasks",
        allowed_tools=["bash", "read_file", "write_file", "edit_file", "glob", "grep", "web_fetch", "web_search"],
        max_turns=20,
    ),
    AgentType.EXPLORE: AgentConfig(
        name="explore",
        description="Read-only exploration agent for searching and understanding codebases",
        allowed_tools=["read_file", "glob", "grep", "web_fetch", "web_search"],
        max_turns=10,
    ),
    AgentType.PLAN: AgentConfig(
        name="plan",
        description="Planning agent for designing implementation strategies",
        allowed_tools=["read_file", "glob", "grep", "web_fetch", "web_search"],
        max_turns=5,
    ),
    AgentType.VERIFY: AgentConfig(
        name="verify",
        description="Verification agent for checking implementation correctness",
        allowed_tools=["bash", "read_file", "glob", "grep"],
        max_turns=10,
    ),
}
```

```python
# src/harness/subagent/orchestrator.py
from __future__ import annotations

import asyncio
import logging

from harness.agent.loop import QueryLoop
from harness.config.settings import Settings
from harness.model.caller import ModelCaller
from harness.model.schemas import AssistantResponse, Message
from harness.subagent.agents import AgentType, AGENT_TYPES
from harness.tools.registry import ToolRegistry
from harness.tools.base import ToolContext

logger = logging.getLogger(__name__)

MAX_CONCURRENT_SUBAGENTS = 3


class SubagentOrchestrator:
    """Manages sub-agent lifecycle: fork, run, collect results."""

    def __init__(
        self,
        settings: Settings,
        caller: ModelCaller,
        parent_registry: ToolRegistry,
        working_dir: str,
    ):
        self.settings = settings
        self.caller = caller
        self.parent_registry = parent_registry
        self.working_dir = working_dir
        self._running = 0

    async def spawn(
        self,
        agent_type: AgentType,
        prompt: str,
        parent_messages: list[Message] | None = None,
    ) -> AssistantResponse:
        """Spawn and run a sub-agent. Returns its final response."""
        if self._running >= MAX_CONCURRENT_SUBAGENTS:
            return AssistantResponse(
                content=[],
                usage=type('Usage', (), {'input_tokens': 0, 'output_tokens': 0})(),
            )

        config = AGENT_TYPES[agent_type]

        # Create filtered registry for this agent type
        agent_registry = ToolRegistry()
        for tool in self.parent_registry.list_tools():
            if tool.name in config.allowed_tools:
                agent_registry.register(tool)

        # Create isolated query loop
        loop = QueryLoop(
            settings=self.settings,
            caller=self.caller,
            registry=agent_registry,
            working_dir=self.working_dir,
        )

        self._running += 1
        try:
            final_response = None
            async for response in loop.run(prompt):
                final_response = response
            return final_response or AssistantResponse(content=[], usage=type('Usage', (), {'input_tokens': 0, 'output_tokens': 0})())
        except Exception as e:
            logger.error(f"Sub-agent {config.name} failed: {e}")
            return AssistantResponse(content=[], usage=type('Usage', (), {'input_tokens': 0, 'output_tokens': 0})())
        finally:
            self._running -= 1

    @property
    def running_count(self) -> int:
        return self._running
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_subagent.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/harness/subagent/ tests/test_subagent.py
git commit -m "feat: add sub-agent orchestration with type-specific tool filtering"
```

---

## Phase 11: Final Integration & Polish

### Task 23: End-to-end test and .env support

**Files:**
- Create: `tests/test_e2e.py`
- Create: `.env.example`
- Modify: `src/harness/__main__.py` (add dotenv support)

**Step 1: Write the e2e test**

```python
# tests/test_e2e.py
"""End-to-end test: mock the model caller, verify the full loop works."""
import pytest
from unittest.mock import AsyncMock

from harness.app import HarnessApp


@pytest.fixture
def app(tmp_path):
    return HarnessApp(
        working_dir=str(tmp_path),
        memory_dir=str(tmp_path / "memory"),
        skills_dir=str(tmp_path / "skills"),
        episodic_db=str(tmp_path / "episodic.db"),
        api_key="test",
    )


async def test_e2e_simple_conversation(app):
    """Test a full conversation with a mocked model."""
    loop = await app.create_query_loop()

    mock_response = AsyncMock()
    mock_response.has_tool_calls = False
    mock_response.tool_calls = []
    mock_response.text = "Hello! I'm Harness Agent."
    mock_response.usage = type('Usage', (), {'input_tokens': 10, 'output_tokens': 5})()

    app.caller.call = AsyncMock(return_value=mock_response)

    events = []
    async for event in loop.run("Hello"):
        events.append(event)

    assert len(events) == 1
    assert events[0].text == "Hello! I'm Harness Agent."


async def test_e2e_tool_call_loop(app):
    """Test a conversation that requires tool use."""
    from harness.model.schemas import (
        AssistantResponse, TextBlock, ToolUseBlock, TokenUsage,
    )

    loop = await app.create_query_loop()

    call_count = 0
    responses = [
        AssistantResponse(
            content=[
                TextBlock(type="text", text="Let me read that file."),
                ToolUseBlock(type="tool_use", id="tu_1", name="read_file", input={"path": "/tmp/test.txt"}),
            ],
            usage=TokenUsage(input_tokens=10, output_tokens=20),
        ),
        AssistantResponse(
            content=[TextBlock(type="text", text="Here is the file content.")],
            usage=TokenUsage(input_tokens=15, output_tokens=5),
        ),
    ]

    async def mock_call(*args, **kwargs):
        nonlocal call_count
        resp = responses[call_count]
        call_count += 1
        return resp

    app.caller.call = mock_call

    # Create a test file for the read_file tool
    import tempfile, os
    app.working_dir = tempfile.mkdtemp()
    test_file = os.path.join(app.working_dir, "test.txt")
    with open(test_file, "w") as f:
        f.write("test content")

    events = []
    async for event in loop.run("Read /tmp/test.txt"):
        events.append(event)

    assert len(events) == 1
    assert "file content" in events[0].text
    assert call_count == 2
```

**Step 2: Create .env.example**

```
GLM_API_KEY=your-api-key-here
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
```

**Step 3: Add dotenv support to __main__.py**

Add to the top of `main()`:

```python
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
```

Add `python-dotenv` to optional dev dependencies in pyproject.toml.

**Step 4: Run all tests**

Run: `pytest tests/ -v`
Expected: All tests PASS

**Step 5: Commit**

```bash
git add tests/test_e2e.py .env.example src/harness/__main__.py pyproject.toml
git commit -m "feat: add end-to-end tests and dotenv support"
```

---

### Task 24: Run full test suite and verify

**Step 1: Run all tests**

Run: `pytest tests/ -v --tb=short`
Expected: All tests PASS

**Step 2: Run type checker (optional)**

Run: `python -m py_compile src/harness/__main__.py`
Expected: No errors

**Step 3: Final commit with any fixes**

Commit any fixes needed to make all tests pass.

---

## Summary

| Phase | Tasks | Key Components |
|-------|-------|---------------|
| 1. Scaffolding | 1-3 | Project structure, core types, config |
| 2. Model | 4 | GLM API caller with streaming |
| 3. Tools | 5-8 | Tool protocol, files, bash, web |
| 4. Agent Loop | 9-10 | Query loop, context compaction |
| 5. Memory | 11-14 | Prompt, skill, episodic, unified loader |
| 6. Evolution | 15-18 | Confidence, nudge, skill creator, verifier, auditor |
| 7. CLI | 19 | REPL with slash commands |
| 8. Integration | 20 | HarnessApp wiring |
| 9. GEPA | 21 | Trajectory, mutator, gate |
| 10. Sub-agents | 22 | Orchestration, agent types |
| 11. Polish | 23-24 | E2E tests, dotenv, full verification |

**Total: 24 tasks, ~50 test cases**
