"""Tests for the GLM API caller."""

from harness.config.settings import Settings
from harness.model.caller import ModelCaller, build_api_messages
from harness.model.schemas import Message, Role, TextBlock, ToolUseBlock


class TestBuildApiMessages:
    def test_string_content(self):
        messages = [
            Message(role=Role.USER, content="Hello!"),
        ]
        api = build_api_messages(messages)
        assert api == [{"role": "user", "content": "Hello!"}]

    def test_list_content(self):
        messages = [
            Message(
                role=Role.ASSISTANT,
                content=[
                    TextBlock(type="text", text="Looking it up."),
                    ToolUseBlock(type="tool_use", id="c1", name="search", input={"q": "x"}),
                ],
            ),
        ]
        api = build_api_messages(messages)
        assert len(api) == 1
        assert api[0]["role"] == "assistant"
        blocks = api[0]["content"]
        assert len(blocks) == 2
        assert blocks[0]["type"] == "text"
        assert blocks[0]["text"] == "Looking it up."
        assert blocks[1]["type"] == "tool_use"
        assert blocks[1]["name"] == "search"


class TestModelCallerInit:
    def test_default_base_url(self):
        settings = Settings()
        caller = ModelCaller(settings, api_key="test-key")
        assert caller._base_url == "https://open.bigmodel.cn/api/paas/v4"
        assert caller._api_key == "test-key"

    def test_custom_base_url(self):
        settings = Settings()
        caller = ModelCaller(settings, api_key="k", base_url="https://example.com/v1")
        assert caller._base_url == "https://example.com/v1"

    def test_uses_model_from_settings(self):
        settings = Settings()
        assert settings.agent.model_name == "glm-4-plus"
        caller = ModelCaller(settings, api_key="k")
        # The caller stores the full settings object; model name is accessed at call time
        assert caller._settings.agent.model_name == "glm-4-plus"
