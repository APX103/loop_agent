"""Tests for FactExtractor."""

import json

import pytest

from harness.memory.extractor import FactExtractor, ExtractedFact
from harness.model.schemas import Message, Role, TextBlock, AssistantResponse, TokenUsage


@pytest.fixture
def mock_caller():
    class MockCaller:
        async def call(self, messages, system="", **kwargs):
            return AssistantResponse(
                content=[TextBlock(text="[]")],
                usage=TokenUsage(),
            )
    return MockCaller()


@pytest.fixture
def mock_caller_with_facts():
    class MockCaller:
        async def call(self, messages, system="", **kwargs):
            data = [
                {"content": "User prefers Python", "category": "user", "importance": 4, "reasoning": "stated preference"},
                {"content": "Project deadline is Friday", "category": "project", "importance": 5, "reasoning": "hard constraint"},
            ]
            return AssistantResponse(
                content=[TextBlock(text=json.dumps(data))],
                usage=TokenUsage(),
            )
    return MockCaller()


class TestParseResponse:
    def test_empty_array(self):
        extractor = FactExtractor(None)
        assert extractor._parse_response("[]") == []

    def test_valid_json(self):
        extractor = FactExtractor(None)
        data = [{"content": "test", "category": "user", "importance": 3, "reasoning": "why"}]
        result = extractor._parse_response(json.dumps(data))
        assert len(result) == 1
        assert result[0].content == "test"
        assert result[0].importance == 3

    def test_json_wrapped_in_text(self):
        extractor = FactExtractor(None)
        data = [{"content": "test", "category": "project", "importance": 4, "reasoning": ""}]
        text = "Here are the facts:\n" + json.dumps(data) + "\nDone."
        result = extractor._parse_response(text)
        assert len(result) == 1

    def test_malformed_json(self):
        extractor = FactExtractor(None)
        result = extractor._parse_response("not json at all")
        assert result == []

    def test_invalid_importance_clamped(self):
        extractor = FactExtractor(None)
        data = [{"content": "test", "category": "general", "importance": 99, "reasoning": ""}]
        result = extractor._parse_response(json.dumps(data))
        assert result[0].importance == 5

    def test_negative_importance_clamped(self):
        extractor = FactExtractor(None)
        data = [{"content": "test", "category": "general", "importance": -1, "reasoning": ""}]
        result = extractor._parse_response(json.dumps(data))
        assert result[0].importance == 1

    def test_empty_content_skipped(self):
        extractor = FactExtractor(None)
        data = [{"content": "", "category": "user", "importance": 3, "reasoning": ""}]
        result = extractor._parse_response(json.dumps(data))
        assert result == []

    def test_non_dict_items_skipped(self):
        extractor = FactExtractor(None)
        result = extractor._parse_response('["string", 42, null]')
        assert result == []


class TestExtract:
    @pytest.mark.asyncio
    async def test_fewer_than_min_turns(self, mock_caller):
        extractor = FactExtractor(mock_caller)
        messages = [Message(role=Role.USER, content="Hi")]
        result = await extractor.extract(messages, min_turns=3)
        assert result == []

    @pytest.mark.asyncio
    async def test_successful_extraction(self, mock_caller_with_facts):
        extractor = FactExtractor(mock_caller_with_facts)
        messages = [
            Message(role=Role.USER, content="I prefer Python."),
            Message(role=Role.ASSISTANT, content="Noted."),
            Message(role=Role.USER, content="The deadline is Friday."),
        ]
        result = await extractor.extract(messages, min_turns=3)
        assert len(result) == 2
        assert result[0].content == "User prefers Python"
        assert result[1].importance == 5

    @pytest.mark.asyncio
    async def test_caller_failure_returns_empty(self):
        class FailingCaller:
            async def call(self, **kwargs):
                raise RuntimeError("API error")
        extractor = FactExtractor(FailingCaller())
        messages = [
            Message(role=Role.USER, content="test"),
            Message(role=Role.ASSISTANT, content="ok"),
            Message(role=Role.USER, content="test2"),
        ]
        result = await extractor.extract(messages)
        assert result == []

    @pytest.mark.asyncio
    async def test_empty_response(self, mock_caller):
        extractor = FactExtractor(mock_caller)
        messages = [
            Message(role=Role.USER, content="hello"),
            Message(role=Role.ASSISTANT, content="hi"),
            Message(role=Role.USER, content="bye"),
        ]
        result = await extractor.extract(messages)
        assert result == []


class TestMessagesToText:
    def test_string_content(self):
        extractor = FactExtractor(None)
        messages = [
            Message(role=Role.USER, content="Hello"),
            Message(role=Role.ASSISTANT, content="Hi there"),
        ]
        text = extractor._messages_to_text(messages)
        assert "User: Hello" in text
        assert "Assistant: Hi there" in text

    def test_long_content_truncated(self):
        extractor = FactExtractor(None)
        long_content = "a" * 1000
        messages = [Message(role=Role.USER, content=long_content)]
        text = extractor._messages_to_text(messages)
        assert len(text) < 1100
