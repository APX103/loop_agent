"""Tests for token estimation utilities."""

from harness.model.tokens import count_messages_tokens, estimate_tokens


class TestEstimateTokens:
    def test_simple_estimate(self):
        result = estimate_tokens("Hello, world!")
        # "Hello, world!" = 13 chars, 13 // 3 = 4
        assert result == 4

    def test_empty_string(self):
        assert estimate_tokens("") == 0

    def test_longer_text(self):
        text = "a" * 300
        result = estimate_tokens(text)
        assert result == 100


class TestCountMessagesTokens:
    def test_string_content(self):
        messages = [
            {"role": "user", "content": "Hello, world!"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        total = count_messages_tokens(messages)
        # "Hello, world!" = 4 tokens, "Hi there!" = 3 tokens (9 // 3 = 3)
        assert total == 7

    def test_list_content(self):
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me help."},
                    {"type": "tool_use", "text": "search"},
                ],
            }
        ]
        total = count_messages_tokens(messages)
        # "Let me help." = 12 chars => 4 tokens, "search" = 6 chars => 2 tokens
        assert total == 6

    def test_empty_messages(self):
        assert count_messages_tokens([]) == 0
