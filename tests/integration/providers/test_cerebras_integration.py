#!/usr/bin/env python3
"""
Integration tests for the Cerebras provider using real API calls.

Skipped unless CEREBRAS_API_KEY is set. Override the model with
CEREBRAS_TEST_MODEL and the vision model with CEREBRAS_TEST_VISION_MODEL.
"""

import json
import os

import pytest
from dotenv import load_dotenv

from onellm import ChatCompletion, Completion
from onellm.errors import AuthenticationError, OneLLMError
from onellm.providers.cerebras import CerebrasProvider
from tests.integration.providers._image_fixtures import red_png_data_uri

load_dotenv()

MODEL = "cerebras/" + os.getenv("CEREBRAS_TEST_MODEL", "gpt-oss-120b")
VISION_MODEL = "cerebras/" + os.getenv("CEREBRAS_TEST_VISION_MODEL", "qwen-3.8-27b")

pytestmark = pytest.mark.skipif(
    not os.getenv("CEREBRAS_API_KEY"), reason="CEREBRAS_API_KEY not set"
)


async def test_chat_completion():
    response = await ChatCompletion.acreate(
        model=MODEL,
        messages=[{"role": "user", "content": "What is 17 * 23? Reply with the number only."}],
        max_tokens=500,
        reasoning_effort="low",
    )
    assert "391" in response.choices[0].message["content"]
    assert response.usage["total_tokens"] > 0


async def test_streaming():
    stream = await ChatCompletion.acreate(
        model=MODEL,
        messages=[{"role": "user", "content": "Count from 1 to 5, separated by spaces."}],
        max_tokens=500,
        reasoning_effort="low",
        stream=True,
    )
    text = ""
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            text += chunk.choices[0].delta.content
    assert "3" in text


async def test_json_mode():
    response = await ChatCompletion.acreate(
        model=MODEL,
        messages=[{"role": "user", "content": 'Return a JSON object {"ok": true}.'}],
        response_format={"type": "json_object"},
        max_tokens=500,
        reasoning_effort="low",
    )
    assert json.loads(response.choices[0].message["content"]) == {"ok": True}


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
        model=MODEL,
        messages=[{"role": "user", "content": "What's the weather in Paris? Use the tool."}],
        tools=tools,
        max_tokens=500,
    )
    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    call = choice.message["tool_calls"][0]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"])["city"].lower() == "paris"


async def test_image_input():
    response = await ChatCompletion.acreate(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this image? One word."},
                    {"type": "image_url", "image_url": {"url": red_png_data_uri()}},
                ],
            }
        ],
        max_tokens=500,
        reasoning_effort="none",
    )
    assert "red" in response.choices[0].message["content"].lower()


async def test_completion_respects_max_tokens():
    response = await Completion.acreate(
        model=VISION_MODEL, prompt="It was a dark and stormy", max_tokens=5
    )
    assert response.choices[0].text
    assert response.usage["completion_tokens"] <= 5


async def test_invalid_api_key():
    provider = CerebrasProvider(api_key="invalid-key")
    with pytest.raises(AuthenticationError):
        await provider.create_chat_completion(
            model=MODEL.removeprefix("cerebras/"),
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )


async def test_unknown_model():
    with pytest.raises(OneLLMError):
        await ChatCompletion.acreate(
            model="cerebras/does-not-exist",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )
