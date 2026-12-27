#!/usr/bin/env python3
"""
Integration tests for the Thinking Machines Tinker provider using real API calls.

Skipped unless TINKER_API_KEY is set. Defaults to the free Inkling 2 Mini tier;
override with TINKER_TEST_MODEL (chat) and TINKER_TEST_BASE_MODEL (completions).
"""

import json
import os

import pytest
from dotenv import load_dotenv

from onellm import ChatCompletion, Completion
from onellm.errors import AuthenticationError, OneLLMError
from onellm.providers.tinker import TinkerProvider
from tests.integration.providers._image_fixtures import red_png_data_uri

load_dotenv()

CHAT_MODEL = "tinker/" + os.getenv(
    "TINKER_TEST_MODEL", "thinkingmachines/Inkling-2-Mini:peft:65536:free"
)
BASE_MODEL = "tinker/" + os.getenv("TINKER_TEST_BASE_MODEL", "Qwen/Qwen3.5-9B-Base")

pytestmark = pytest.mark.skipif(not os.getenv("TINKER_API_KEY"), reason="TINKER_API_KEY not set")


async def test_chat_completion():
    response = await ChatCompletion.acreate(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": "What is 17 * 23? Reply with the number only."}],
        max_tokens=200,
        reasoning_effort="none",
    )
    assert "391" in response.choices[0].message["content"]
    assert response.usage["total_tokens"] > 0


async def test_reasoning_content_returned():
    response = await ChatCompletion.acreate(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": "What is 17 * 23?"}],
        max_tokens=1000,
        reasoning_effort="low",
    )
    message = response.choices[0].message
    assert message.get("reasoning_content")
    assert message["content"]


async def test_streaming():
    stream = await ChatCompletion.acreate(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": "Count from 1 to 5, separated by spaces."}],
        max_tokens=200,
        reasoning_effort="none",
        stream=True,
    )
    text = ""
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            text += chunk.choices[0].delta.content
    assert "3" in text


async def test_tool_call():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    response = await ChatCompletion.acreate(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": "What's the weather in Paris? Use the tool."}],
        tools=tools,
        max_tokens=500,
    )
    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    call = choice.message["tool_calls"][0]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"])["city"].lower() == "paris"


async def test_json_mode_fallback_returns_json():
    with pytest.warns(UserWarning, match="JSON mode"):
        response = await ChatCompletion.acreate(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": 'Return {"ok": true} and nothing else.'}],
            response_format={"type": "json_object"},
            max_tokens=200,
            reasoning_effort="none",
        )
    content = response.choices[0].message["content"].strip().strip("`").removeprefix("json")
    assert json.loads(content) == {"ok": True}


async def test_completion_respects_max_tokens():
    response = await Completion.acreate(
        model=BASE_MODEL, prompt="The capital of France is", max_tokens=5
    )
    assert response.choices[0].text
    assert response.usage["completion_tokens"] <= 5


async def test_image_input():
    response = await ChatCompletion.acreate(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this image? One word."},
                    {"type": "image_url", "image_url": {"url": red_png_data_uri()}},
                ],
            }
        ],
        max_tokens=200,
        reasoning_effort="none",
    )
    assert "red" in response.choices[0].message["content"].lower()


async def test_invalid_api_key():
    provider = TinkerProvider(api_key="invalid-key")
    with pytest.raises(AuthenticationError):
        await provider.create_chat_completion(
            model=CHAT_MODEL.removeprefix("tinker/"),
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )


async def test_unknown_model():
    with pytest.raises(OneLLMError):
        await ChatCompletion.acreate(
            model="tinker/thinkingmachines/does-not-exist",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )
