"""Settings and images that providers used to drop or refuse for current models."""

import json

import pytest

from onellm import config as onellm_config
from onellm.providers.azure import AzureProvider
from onellm.providers.cohere import CohereProvider
from onellm.providers.deepseek import DeepSeekProvider
from onellm.providers.glm import GLMProvider
from onellm.providers.groq import GroqProvider
from onellm.providers.minimax import MinimaxProvider
from onellm.providers.perplexity import PerplexityProvider
from onellm.providers.together import TogetherProvider
from onellm.providers.xai import XAIProvider
from tests.unit.providers._httpx_mocks import MockHttpxResponse, patch_get_session_safe

IMAGE = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
IMAGE_MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "What is it?"}, IMAGE]}]
MESSAGES = [{"role": "user", "content": "Hi"}]
TOOLS = [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}]
REPLY = {
    "id": "1",
    "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}}],
}


async def chat(provider, model, messages=MESSAGES, response=REPLY, module=None, **kwargs):
    module = module or "onellm.providers.openai"
    patcher, client = patch_get_session_safe(module, MockHttpxResponse(response))
    with patcher:
        result = await provider.create_chat_completion(messages, model, **kwargs)
    return result, client.calls[0]


@pytest.fixture
def azure(tmp_path):
    path = tmp_path / "azure.json"
    path.write_text(
        json.dumps(
            {
                "endpoint": "https://test.openai.azure.com",
                "key1": "k",
                "key2": "k",
                "region": "uksouth",
                "deployment": {
                    "gpt-6-luna": {
                        "endpoint": "https://other.openai.azure.com",
                        "deployment": "luna-prod",
                        "subscription_key": "k",
                    }
                },
            }
        )
    )
    return AzureProvider(azure_config_path=str(path))


@pytest.mark.parametrize(
    "provider_class", [DeepSeekProvider, GLMProvider, PerplexityProvider, TogetherProvider]
)
async def test_max_tokens_keeps_its_name_where_only_that_is_documented(provider_class):
    _, call = await chat(provider_class(api_key="k"), "some-model", max_tokens=50)
    assert call["json"]["max_tokens"] == 50
    assert "max_completion_tokens" not in call["json"]


@pytest.mark.parametrize("provider_class", [DeepSeekProvider, GroqProvider, XAIProvider])
async def test_images_are_sent(provider_class):
    provider = provider_class(api_key="k")
    assert provider.vision_support
    _, call = await chat(provider, "some-model", IMAGE_MESSAGES)
    assert call["json"]["messages"] == IMAGE_MESSAGES


async def test_cohere_images_are_sent():
    provider = CohereProvider(api_key="k")
    assert provider.vision_support
    assert provider._convert_messages_to_cohere(IMAGE_MESSAGES) == IMAGE_MESSAGES


class TestDeepSeekThinking:
    ANSWER = {"role": "assistant", "content": "Hello"}
    FOLLOW_UP = {"role": "user", "content": "What time is it?"}

    async def request(self, answer, **kwargs):
        messages = [*MESSAGES, answer, self.FOLLOW_UP]
        _, call = await chat(DeepSeekProvider(api_key="k"), "deepseek-flash", messages, **kwargs)
        return call["json"]

    async def test_off_when_reasoning_is_missing(self):
        data = await self.request(self.ANSWER, tools=TOOLS)
        assert data["thinking"] == {"type": "disabled"}

    async def test_unchanged_when_reasoning_is_there(self):
        data = await self.request({**self.ANSWER, "reasoning_content": "Greet."}, tools=TOOLS)
        assert "thinking" not in data
        assert data["messages"][1]["reasoning_content"] == "Greet."

    async def test_unchanged_without_tools_or_with_own_setting(self):
        assert "thinking" not in await self.request(self.ANSWER)
        data = await self.request(self.ANSWER, tools=TOOLS, reasoning_effort="low")
        assert "thinking" not in data


class TestAzureReasoningModels:
    async def chat(self, azure, model, response=REPLY, **kwargs):
        return await chat(
            azure, model, response=response, module="onellm.providers.azure", **kwargs
        )

    async def test_limits_and_sampling_options(self, azure):
        _, call = await self.chat(azure, "gpt-6-sol", max_tokens=50, temperature=0.5)
        assert call["json"]["max_completion_tokens"] == 50
        assert not {"max_tokens", "temperature"} & set(call["json"])

    async def test_other_deployments_are_unchanged(self, azure):
        _, call = await self.chat(azure, "my-deployment", max_tokens=50, temperature=0.5)
        assert call["json"]["max_tokens"] == 50
        assert call["json"]["temperature"] == 0.5

    async def test_tools_use_the_responses_api(self, azure):
        response = {
            "id": "resp_1",
            "status": "completed",
            "output": [
                {"type": "function_call", "call_id": "c1", "name": "clock", "arguments": "{}"}
            ],
        }
        result, call = await self.chat(azure, "gpt-6-luna", response, tools=TOOLS)
        assert call["url"] == "https://other.openai.azure.com/openai/v1/responses"
        assert call["json"]["model"] == "luna-prod"
        assert result.choices[0].finish_reason == "tool_calls"
        assert result.choices[0].message["tool_calls"][0]["function"]["name"] == "clock"


@pytest.mark.parametrize("name", ["MINIMAX_API_KEY", "MINMAX_API_KEY"])
def test_minimax_key_names(monkeypatch, name):
    for key in ("MINIMAX_API_KEY", "MINMAX_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(onellm_config.config["providers"]["minimax"], "api_key", None)
    monkeypatch.setenv(name, "secret")
    onellm_config._load_env_vars()
    assert MinimaxProvider().api_key == "secret"
