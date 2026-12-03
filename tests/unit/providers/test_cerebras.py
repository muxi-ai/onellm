#!/usr/bin/env python3
"""Unit tests for the Cerebras provider (fully mocked)."""

import pytest

from onellm import ChatCompletion, Completion, OpenAI
from onellm.config import PROVIDER_API_KEY_ENV_MAP, config, update_provider_config
from onellm.errors import AuthenticationError, InvalidRequestError
from onellm.providers.base import clear_provider_cache
from onellm.providers.cerebras import CerebrasProvider
from tests.unit.providers._httpx_mocks import (
    MockHttpxClient,
    MockHttpxResponse,
    patch_get_session_safe,
)

API_BASE = "https://api.cerebras.ai/v1"

CHAT_RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1775679664,
    "model": "gpt-oss-120b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": '{"colors": ["red"]}'},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


@pytest.fixture
def cerebras_key():
    """Give the global cerebras config an API key and restore it afterwards."""
    saved = dict(config["providers"]["cerebras"])
    update_provider_config("cerebras", api_key="test-cerebras-key")
    clear_provider_cache()
    yield
    config["providers"]["cerebras"].clear()
    config["providers"]["cerebras"].update(saved)
    clear_provider_cache()


def _client(payload=None) -> MockHttpxClient:
    return MockHttpxClient(MockHttpxResponse(payload or CHAT_RESPONSE))


def test_missing_api_key_names_env_var(monkeypatch):
    monkeypatch.setitem(config["providers"], "cerebras", {**config["providers"]["cerebras"]})
    config["providers"]["cerebras"]["api_key"] = None
    with pytest.raises(AuthenticationError) as exc_info:
        CerebrasProvider()
    assert "CEREBRAS_API_KEY" in str(exc_info.value)


def test_defaults_and_env_mapping():
    provider = CerebrasProvider(api_key="k")
    assert PROVIDER_API_KEY_ENV_MAP["cerebras"] == "CEREBRAS_API_KEY"
    assert provider.api_base == API_BASE
    assert provider.json_mode_support is True
    assert provider.vision_support is True
    assert provider.function_calling_support is True


async def test_chat_request_through_public_api(cerebras_key):
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        response = await ChatCompletion.acreate(
            model="cerebras/gpt-oss-120b",
            messages=[{"role": "user", "content": "List one color as JSON"}],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=64,
            reasoning_effort="low",
        )

    call = client.calls[0]
    assert call["url"] == f"{API_BASE}/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-cerebras-key"
    body = call["json"]
    assert body["model"] == "gpt-oss-120b"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0.2
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "low"
    assert response.choices[0].message["content"] == '{"colors": ["red"]}'


def test_sync_client_chat(cerebras_key):
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        response = OpenAI().chat.completions.create(
            model="cerebras/gpt-oss-120b",
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert response.choices[0].message["content"] == '{"colors": ["red"]}'
    assert client.calls[0]["json"]["model"] == "gpt-oss-120b"


async def test_completion_sends_max_tokens(cerebras_key):
    client = _client(
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": "qwen-3.8-27b",
            "choices": [{"index": 0, "text": " night.", "finish_reason": "stop"}],
        }
    )
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        await Completion.acreate(
            model="cerebras/qwen-3.8-27b", prompt="It was a dark and stormy", max_tokens=10
        )

    call = client.calls[0]
    assert call["url"] == f"{API_BASE}/completions"
    assert call["json"]["max_tokens"] == 10
    assert "max_completion_tokens" not in call["json"]


async def test_inline_image_is_sent(cerebras_key):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        await ChatCompletion.acreate(
            model="cerebras/qwen-3.8-27b",
            messages=[{"role": "user", "content": [{"type": "text", "text": "What?"}, image]}],
        )
    assert client.calls[0]["json"]["messages"][0]["content"][1] == image


async def test_remote_image_url_is_rejected():
    provider = CerebrasProvider(api_key="k")
    with pytest.raises(InvalidRequestError, match="data URIs"):
        await provider.create_chat_completion(
            model="qwen-3.8-27b",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                    ],
                }
            ],
        )


async def test_embeddings_are_unsupported():
    provider = CerebrasProvider(api_key="k")
    with pytest.raises(InvalidRequestError, match="embedding"):
        await provider.create_embedding(input="hello", model="gpt-oss-120b")
