"""GLM API caller with streaming support."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from harness.config.settings import Settings
from harness.model.schemas import (
    AssistantResponse,
    ContentBlock,
    Message,
    Role,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
)

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"


def build_api_messages(messages: list[Message]) -> list[dict]:
    """Convert internal ``Message`` objects to the GLM API format.

    Handles both ``str`` content and ``list[ContentBlock]`` content.
    """
    result: list[dict] = []
    for msg in messages:
        role = msg.role.value
        content = msg.content
        if isinstance(content, str):
            result.append({"role": role, "content": content})
        elif isinstance(content, list):
            blocks: list[dict] = []
            for block in content:
                if isinstance(block, TextBlock):
                    blocks.append({"type": "text", "text": block.text})
                elif isinstance(block, ToolUseBlock):
                    blocks.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })
                elif isinstance(block, dict):
                    blocks.append(block)
            result.append({"role": role, "content": blocks})
    return result


def _parse_arguments(args: Any) -> dict:
    """Parse tool call arguments from GLM response.

    GLM returns arguments as a JSON string, but we also handle the case
    where it is already a dict.
    """
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            return json.loads(args)
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def _parse_response(data: dict) -> AssistantResponse:
    """Parse a non-streaming GLM API response into an ``AssistantResponse``."""
    content: list[ContentBlock] = []
    usage = TokenUsage()

    # Extract usage if present
    if "usage" in data:
        u = data["usage"]
        usage = TokenUsage(
            input_tokens=u.get("prompt_tokens", u.get("input_tokens", 0)),
            output_tokens=u.get("completion_tokens", u.get("output_tokens", 0)),
        )

    # Extract choices
    choices = data.get("choices", [])
    if choices:
        choice = choices[0]
        message = choice.get("message", {})

        # Text content
        text = message.get("content", "")
        if text:
            content.append(TextBlock(type="text", text=text))

        # Thinking / reasoning content
        reasoning = message.get("reasoning_content", "")
        if reasoning:
            thinking_text = reasoning
        else:
            thinking_text = ""

        # Tool calls
        tool_calls = message.get("tool_calls", [])
        for tc in tool_calls:
            func = tc.get("function", {})
            arguments = _parse_arguments(func.get("arguments", "{}"))
            content.append(
                ToolUseBlock(
                    type="tool_use",
                    id=tc.get("id", ""),
                    name=func.get("name", ""),
                    input=arguments,
                )
            )

    return AssistantResponse(content=content, usage=usage, thinking=thinking_text)


class ModelCaller:
    """Async client for the GLM chat-completions API."""

    def __init__(
        self,
        settings: Settings,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._settings = settings
        self._api_key = api_key or ""
        self._base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(120.0, connect=10.0),
        )

    async def call(
        self,
        messages: list[Message],
        system: str = "",
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> AssistantResponse:
        """Make a non-streaming call to the GLM API.

        Returns a parsed ``AssistantResponse``.
        """
        api_messages: list[dict] = []
        if system:
            api_messages.append({"role": "system", "content": system})
        api_messages.extend(build_api_messages(messages))

        payload: dict[str, Any] = {
            "model": self._settings.agent.model_name,
            "messages": api_messages,
            "stream": False,
            "thinking": {"type": "enabled"},
        }
        if tools:
            payload["tools"] = tools
        payload.update(kwargs)

        resp = await self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return _parse_response(data)

    async def stream(
        self,
        messages: list[Message],
        system: str = "",
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[str | AssistantResponse, None]:
        """Make a streaming call to the GLM API.

        Yields text chunks (``str``) as they arrive, then a final
        ``AssistantResponse`` with the complete parsed result.
        """
        api_messages: list[dict] = []
        if system:
            api_messages.append({"role": "system", "content": system})
        api_messages.extend(build_api_messages(messages))

        payload: dict[str, Any] = {
            "model": self._settings.agent.model_name,
            "messages": api_messages,
            "stream": True,
            "thinking": {"type": "enabled"},
        }
        if tools:
            payload["tools"] = tools

        async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            collected_text = ""
            collected_tool_calls: dict[int, dict] = {}
            collected_reasoning = ""
            usage = TokenUsage()

            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[len("data: "):]
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # Usage from the final chunk
                if "usage" in chunk:
                    u = chunk["usage"]
                    usage = TokenUsage(
                        input_tokens=u.get("prompt_tokens", u.get("input_tokens", 0)),
                        output_tokens=u.get("completion_tokens", u.get("output_tokens", 0)),
                    )

                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})

                # Reasoning delta (thinking)
                reasoning = delta.get("reasoning_content", "")
                if reasoning:
                    collected_reasoning += reasoning
                    yield ("thinking", reasoning)

                # Text delta
                text = delta.get("content", "")
                if text:
                    collected_text += text
                    yield ("text", text)

                # Tool call deltas
                tc_deltas = delta.get("tool_calls", [])
                for tc_delta in tc_deltas:
                    idx = tc_delta.get("index", 0)
                    if idx not in collected_tool_calls:
                        collected_tool_calls[idx] = {
                            "id": tc_delta.get("id", ""),
                            "name": "",
                            "arguments": "",
                        }
                    tcd = collected_tool_calls[idx]
                    if tc_delta.get("id"):
                        tcd["id"] = tc_delta["id"]
                    func = tc_delta.get("function", {})
                    if func.get("name"):
                        tcd["name"] = func["name"]
                    if func.get("arguments"):
                        tcd["arguments"] += func["arguments"]

            # Build the final response
            content: list[ContentBlock] = []
            if collected_text:
                content.append(TextBlock(type="text", text=collected_text))

            for idx in sorted(collected_tool_calls):
                tcd = collected_tool_calls[idx]
                content.append(
                    ToolUseBlock(
                        type="tool_use",
                        id=tcd["id"],
                        name=tcd["name"],
                        input=_parse_arguments(tcd["arguments"]),
                    )
                )

            yield AssistantResponse(content=content, usage=usage, thinking=collected_reasoning)

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()
