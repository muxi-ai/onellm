#!/usr/bin/env python3
"""Unit tests for the Thinking Machines Tinker provider (fully mocked)."""

import json
import warnings

import pytest

from onellm import ChatCompletion, Completion, OpenAI
from onellm.config import PROVIDER_API_KEY_ENV_MAP, config, update_provider_config
from onellm.errors import APIError, AuthenticationError, InvalidRequestError
from onellm.providers.base import clear_provider_cache
from onellm.providers.tinker import TinkerProvider
from tests.unit.providers._httpx_mocks import (
    MockHttpxClient,
    MockHttpxResponse,
    patch_get_session_safe,
)

SAMPLING_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
PRODUCTION_BASE = "https://inference.thinkingmachines.dev/prod/oai/api/v1"

CHAT_RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1794500000,
    "model": "openai/gpt-oss-120b",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "391",
                "reasoning_content": "17 * 23 = 391",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24},
}


@pytest.fixture
def tinker_key():
    """Give the global tinker config an API key and restore it afterwards."""
    saved = dict(config["providers"]["tinker"])
    update_provider_config("tinker", api_key="test-tinker-key")
    clear_provider_cache()
    yield
    config["providers"]["tinker"].clear()
    config["providers"]["tinker"].update(saved)
    clear_provider_cache()


def _client(payload=None, **kwargs) -> MockHttpxClient:
    return MockHttpxClient(MockHttpxResponse(payload or CHAT_RESPONSE, **kwargs))


def _sse(*events) -> str:
    return "\n\n".join(f"data: {json.dumps(e)}" for e in events) + "\n\ndata: [DONE]\n"


def test_missing_api_key_names_env_var(monkeypatch):
    monkeypatch.setitem(config["providers"], "tinker", {**config["providers"]["tinker"]})
    config["providers"]["tinker"]["api_key"] = None
    with pytest.raises(AuthenticationError) as exc_info:
        TinkerProvider()
    assert "TINKER_API_KEY" in str(exc_info.value)


def test_defaults_and_env_mapping():
    provider = TinkerProvider(api_key="k")
    assert PROVIDER_API_KEY_ENV_MAP["tinker"] == "TINKER_API_KEY"
    assert provider.api_base == SAMPLING_BASE
    assert provider.timeout == 120
    assert provider.json_mode_support is False
    assert provider.vision_support is True
    assert provider.function_calling_support is True


async def test_chat_request_through_public_api(tinker_key):
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        response = await ChatCompletion.acreate(
            model="tinker/openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "What is 17 * 23?"}],
            temperature=0.3,
            max_tokens=50,
            reasoning_effort="high",
        )

    call = client.calls[0]
    assert call["url"] == f"{SAMPLING_BASE}/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-tinker-key"
    body = call["json"]
    assert body["model"] == "openai/gpt-oss-120b"
    # Would be stripped by the OpenAI o-series check if the model ID were not exempt
    assert body["temperature"] == 0.3
    assert body["max_completion_tokens"] == 50
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message["content"] == "391"
    assert response.choices[0].message["reasoning_content"] == "17 * 23 = 391"


def test_sync_client_chat(tinker_key):
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        response = OpenAI().chat.completions.create(
            model="tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free",
            messages=[{"role": "user", "content": "What is 17 * 23?"}],
        )
    assert response.choices[0].message["content"] == "391"
    assert response.choices[0].message["reasoning_content"] == "17 * 23 = 391"
    assert client.calls[0]["json"]["model"] == "thinkingmachines/Inkling-2-Mini:peft:65536:free"


@pytest.mark.parametrize(
    "model_id",
    [
        "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "tinker://run-123/sampler_weights/000080",
        "thinkingmachines/Inkling-2-Small:peft:262144;tinker://run-123/sampler_weights/000080",
    ],
)
async def test_model_ids_pass_through_unchanged(tinker_key, model_id):
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        await ChatCompletion.acreate(
            model=f"tinker/{model_id}", messages=[{"role": "user", "content": "hi"}]
        )
    assert client.calls[0]["json"]["model"] == model_id


async def test_completion_sends_max_tokens(tinker_key):
    client = _client(
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": "Qwen/Qwen3.5-9B-Base",
            "choices": [{"index": 0, "text": " Paris.", "finish_reason": "stop"}],
        }
    )
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        response = await Completion.acreate(
            model="tinker/Qwen/Qwen3.5-9B-Base",
            prompt="The capital of France is",
            max_tokens=20,
        )

    call = client.calls[0]
    assert call["url"] == f"{SAMPLING_BASE}/completions"
    assert call["json"]["max_tokens"] == 20
    assert "max_completion_tokens" not in call["json"]
    assert response.choices[0].text == " Paris."


async def test_json_mode_falls_back_to_system_prompt(tinker_key):
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await ChatCompletion.acreate(
            model="tinker/thinkingmachines/Inkling-2-Small",
            messages=[{"role": "user", "content": "List three colors"}],
            response_format={"type": "json_object"},
        )

    body = client.calls[0]["json"]
    assert "response_format" not in body
    assert body["messages"][0]["role"] == "system"
    assert "json" in body["messages"][0]["content"].lower()
    assert any("JSON mode" in str(w.message) for w in caught)


async def test_inline_image_is_sent(tinker_key):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        await ChatCompletion.acreate(
            model="tinker/thinkingmachines/Inkling-2-Small",
            messages=[{"role": "user", "content": [{"type": "text", "text": "What?"}, image]}],
        )
    assert client.calls[0]["json"]["messages"][0]["content"][1] == image


async def test_remote_image_url_is_rejected():
    provider = TinkerProvider(api_key="k")
    with pytest.raises(InvalidRequestError, match="data URIs"):
        await provider.create_chat_completion(
            model="thinkingmachines/Inkling-2-Small",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                    ],
                }
            ],
        )


async def test_stream_yields_reply_chunks():
    events = [
        {"id": "c", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}]},
        {"id": "c", "choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}]},
    ]
    provider = TinkerProvider(api_key="k")
    patcher, client = patch_get_session_safe(
        "onellm.providers.openai", MockHttpxResponse(_sse(*events))
    )
    with patcher:
        stream = await provider.create_chat_completion(
            model="thinkingmachines/Inkling-2-Small",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        chunks = [chunk async for chunk in stream]

    assert client.calls[0]["verb"] == "stream"
    assert "".join(c.choices[0].delta.content for c in chunks) == "Hi!"


async def test_mid_stream_error_event_raises():
    events = [
        {"id": "c", "choices": [{"index": 0, "delta": {"content": "Par"}}]},
        {"error": {"message": "sampler crashed", "type": "server_error"}},
    ]
    provider = TinkerProvider(api_key="k")
    patcher, _ = patch_get_session_safe("onellm.providers.openai", MockHttpxResponse(_sse(*events)))
    received = []
    with patcher:
        stream = await provider.create_chat_completion(
            model="thinkingmachines/Inkling-2-Small",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        with pytest.raises(APIError, match="sampler crashed"):
            async for chunk in stream:
                received.append(chunk)

    assert [c.choices[0].delta.content for c in received] == ["Par"]


async def test_production_endpoint_via_api_base():
    provider = TinkerProvider(api_key="k", api_base=PRODUCTION_BASE)
    client = _client()
    patcher, _ = patch_get_session_safe("onellm.providers.openai", client)
    with patcher:
        await provider.create_chat_completion(
            model="thinkingmachines/Inkling-2-Small:inference",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert client.calls[0]["url"] == f"{PRODUCTION_BASE}/chat/completions"


async def test_embeddings_are_unsupported():
    provider = TinkerProvider(api_key="k")
    with pytest.raises(InvalidRequestError, match="embedding"):
        await provider.create_embedding(input="hello", model="thinkingmachines/Inkling-2-Small")
