"""Function tools on GPT-5.6+ and GPT-6, which need the Responses API."""

import json

import pytest

from onellm.errors import APIError, InvalidRequestError
from onellm.providers import _openai_responses as responses
from onellm.providers.openai import OpenAIProvider
from onellm.providers.openrouter import OpenRouterProvider
from tests.unit.providers._httpx_mocks import MockHttpxResponse, patch_get_session_safe

TOOL = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}
MESSAGES = [{"role": "user", "content": "Weather in Paris?"}]
RESULT = {
    "id": "resp_1",
    "created_at": 1,
    "model": "gpt-6-luna",
    "status": "completed",
    "output": [
        {"type": "reasoning", "summary": []},
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "weather",
            "arguments": '{"city":"Paris"}',
        },
    ],
    "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 4},
    },
}


async def chat(model, provider=None, response=None, **kwargs):
    provider = provider or OpenAIProvider(api_key="test")
    patcher, client = patch_get_session_safe(
        "onellm.providers.openai", MockHttpxResponse(response or RESULT)
    )
    with patcher:
        result = await provider.create_chat_completion(MESSAGES, model, **kwargs)
        if kwargs.get("stream"):
            result = [chunk async for chunk in result]
    return result, client.calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-5.6-luna", "gpt-6-astra", "gpt-6.1-sol", "gpt-7"])
async def test_tools_use_responses_api(model):
    result, call = await chat(model, tools=[TOOL], max_tokens=5, temperature=0.2, top_p=0.9)

    assert call["url"].endswith("/v1/responses")
    assert call["json"] == {
        "model": model,
        "input": MESSAGES,
        "stream": False,
        "store": False,
        "tools": [
            {
                "type": "function",
                "name": "weather",
                "parameters": {"type": "object"},
                "strict": False,
            }
        ],
        "max_output_tokens": 16,
    }
    choice = result.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message["content"] is None
    assert choice.message["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    assert result.usage["prompt_tokens"] == 10
    assert result.usage["prompt_tokens_cached"] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,tools", [("gpt-6-luna", None), ("gpt-5.4", [TOOL]), ("gpt-5.5", [TOOL])]
)
async def test_other_requests_stay_on_chat_completions(model, tools):
    kwargs = {"tools": tools} if tools else {}
    _, call = await chat(model, response={"choices": []}, **kwargs)
    assert call["url"].endswith("/v1/chat/completions")


@pytest.mark.asyncio
async def test_gateways_stay_on_chat_completions():
    provider = OpenRouterProvider(api_key="test")
    for model in ("openai/gpt-6-luna", "gpt-6-luna"):
        _, call = await chat(model, provider=provider, response={"choices": []}, tools=[TOOL])
        assert call["url"].endswith("/chat/completions")


@pytest.mark.asyncio
async def test_streaming_tool_calls():
    call_item = {"type": "function_call", "call_id": "call_1", "name": "weather"}
    events = [
        {"type": "response.created", "response": {"id": "r", "created_at": 1, "model": "m"}},
        {"type": "response.output_text.delta", "output_index": 0, "delta": "Checking"},
        {"type": "response.output_item.added", "output_index": 1, "item": call_item},
        {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": '{"a":'},
        {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "1}"},
        {"type": "response.completed", "response": {"status": "completed"}},
    ]
    body = "\n\n".join(f"event: {e['type']}\ndata: {json.dumps(e)}" for e in events)
    chunks, _ = await chat("gpt-6-luna", response=body, stream=True, tools=[TOOL])

    deltas = [chunk.choices[0].delta for chunk in chunks]
    assert "".join(delta.content or "" for delta in deltas) == "Checking"
    calls = [call for delta in deltas for call in delta.tool_calls or []]
    assert calls[0]["id"] == "call_1"
    assert {call["index"] for call in calls} == {0}
    assert "".join(call["function"]["arguments"] for call in calls) == '{"a":1}'
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


def test_convert_messages():
    call = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": ""}}
    items = responses.convert_messages(
        [
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image_url", "image_url": {"url": "data:x", "detail": "low"}},
                ],
            },
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "22C"},
            {"role": "assistant", "content": [{"type": "text", "text": "Done"}]},
        ]
    )
    assert items == [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Look"},
                {"type": "input_image", "image_url": "data:x", "detail": "low"},
            ],
        },
        {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "22C"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Done"}]},
    ]


def test_build_request_options():
    data = responses.build_request(
        MESSAGES,
        "gpt-6-luna",
        False,
        {
            "tools": [TOOL],
            "tool_choice": {"type": "function", "function": {"name": "weather"}},
            "reasoning_effort": "low",
            "verbosity": "low",
            "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {}}},
            "parallel_tool_calls": False,
            "stream_options": {"include_usage": True},
            "n": 1,
        },
    )
    assert data["tool_choice"] == {"type": "function", "name": "weather"}
    assert data["reasoning"] == {"effort": "low"}
    assert data["text"] == {
        "format": {"type": "json_schema", "name": "a", "schema": {}},
        "verbosity": "low",
    }
    assert data["parallel_tool_calls"] is False
    assert "stream_options" not in data and "n" not in data

    with pytest.raises(InvalidRequestError, match="'n'"):
        responses.build_request(MESSAGES, "gpt-6-luna", False, {"tools": [TOOL], "n": 2})


def test_incomplete_and_failed_responses():
    result = responses.convert_response(
        {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    )
    assert result["choices"][0]["finish_reason"] == "length"
    with pytest.raises(APIError, match="broken"):
        responses.convert_response({"status": "failed", "error": {"message": "broken"}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,effort,kept",
    [
        ("gpt-5.4", None, True),
        ("gpt-5.4-mini", "low", False),
        ("gpt-5.5", None, False),
        ("gpt-6-luna", None, False),
        ("gpt-6-luna", "none", True),
        ("gpt-4o", None, True),
    ],
)
async def test_sampling_options(model, effort, kept):
    options = {"temperature": 0.2, "top_p": 0.9, "presence_penalty": 0.1}
    kwargs = {"reasoning_effort": effort} if effort else {}
    _, call = await chat(model, response={"choices": []}, **options, **kwargs)
    for name in options:
        assert (name in call["json"]) is kept


def test_gateway_model_names_keep_temperature():
    provider = OpenRouterProvider(api_key="test")
    assert not provider._should_drop_temperature("openai/gpt-4o")
    assert not provider._should_drop_temperature("openai/gpt-oss-120b")
    assert provider._should_drop_temperature("openai/gpt-6-luna")
