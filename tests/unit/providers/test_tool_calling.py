"""Function tools with Claude and Gemini, which have their own request formats."""

import json

import pytest

from onellm.errors import APIError
from onellm.providers import _gemini
from onellm.providers.anthropic import AnthropicProvider
from onellm.providers.google import GoogleProvider
from tests.unit.providers._httpx_mocks import MockHttpxResponse, patch_get_session_safe

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
TOOLS = [
    {
        "type": "function",
        "function": {"name": "weather", "description": "Get it", "parameters": SCHEMA},
    },
    {"type": "function", "function": {"name": "clock"}},
]


def call(call_id, name, arguments, **extra):
    function = {"name": name, "arguments": arguments}
    return {"id": call_id, "type": "function", "function": function, **extra}


HISTORY = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Weather and time in Paris?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("a", "weather", '{"city": "Paris"}'), call("b", "clock", "not json")],
    },
    {"role": "tool", "tool_call_id": "a", "content": '{"temp": 22}'},
    {"role": "tool", "tool_call_id": "b", "content": "14:05"},
    {"role": "system", "content": "The clock may be wrong."},
]


async def chat(provider, model, response, messages=HISTORY, **kwargs):
    module = type(provider).__module__
    patcher, client = patch_get_session_safe(module, MockHttpxResponse(response))
    with patcher:
        result = await provider.create_chat_completion(messages, model, **kwargs)
        if kwargs.get("stream"):
            result = [chunk async for chunk in result]
    return result, client.calls[0]


def sse(events):
    return "\n\n".join(f"data: {json.dumps(event)}" for event in events)


def collect(chunks):
    """Merge streamed deltas the way an OpenAI client does."""
    text, calls = "", {}
    for chunk in chunks:
        delta = chunk.choices[0].delta
        text += delta.content or ""
        for item in delta.tool_calls or []:
            merged = calls.setdefault(item["index"], {"id": None, "name": None, "arguments": ""})
            merged["id"] = item.get("id") or merged["id"]
            merged["name"] = item["function"].get("name") or merged["name"]
            merged["arguments"] += item["function"].get("arguments", "")
    return text, list(calls.values()), chunks[-1].choices[0].finish_reason


class TestAnthropic:
    provider = AnthropicProvider(api_key="test")
    RESULT = {
        "id": "msg_1",
        "content": [
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": "Checking"},
            {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Paris"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 2},
    }

    @pytest.mark.asyncio
    async def test_request(self):
        _, request = await chat(
            self.provider,
            "claude-sonnet-4-6",
            self.RESULT,
            tools=TOOLS,
            tool_choice="required",
            parallel_tool_calls=False,
        )
        data = request["json"]
        assert data["system"] == "Be brief.\n\nThe clock may be wrong."
        assert data["tools"] == [
            {"name": "weather", "description": "Get it", "input_schema": SCHEMA},
            {
                "name": "clock",
                "description": "",
                "input_schema": {"type": "object", "properties": {}},
            },
        ]
        assert data["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
        assert data["messages"] == [
            {"role": "user", "content": "Weather and time in Paris?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "a", "name": "weather", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "b", "name": "clock", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": '{"temp": 22}'},
                    {"type": "tool_result", "tool_use_id": "b", "content": "14:05"},
                ],
            },
        ]

    @pytest.mark.asyncio
    async def test_response(self):
        result, _ = await chat(self.provider, "claude-sonnet-4-6", self.RESULT, tools=TOOLS)
        choice = result.choices[0]
        assert choice.finish_reason == "tool_calls"
        assert choice.message["content"] == "Checking"
        assert choice.message["tool_calls"] == [call("t1", "weather", '{"city": "Paris"}')]

    @pytest.mark.asyncio
    async def test_stream(self):
        def start(index, block):
            return {"type": "content_block_start", "index": index, "content_block": block}

        def delta(index, value):
            return {"type": "content_block_delta", "index": index, "delta": value}

        events = [
            {"type": "message_start", "message": {"id": "msg_1"}},
            start(0, {"type": "text", "text": ""}),
            delta(0, {"type": "text_delta", "text": "Checking"}),
            start(1, {"type": "tool_use", "id": "t1", "name": "weather", "input": {}}),
            delta(1, {"type": "input_json_delta", "partial_json": '{"city":'}),
            delta(1, {"type": "input_json_delta", "partial_json": '"Paris"}'}),
            start(2, {"type": "tool_use", "id": "t2", "name": "clock", "input": {}}),
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ]
        chunks, _ = await chat(self.provider, "claude-x", sse(events), tools=TOOLS, stream=True)
        assert collect(chunks) == (
            "Checking",
            [
                {"id": "t1", "name": "weather", "arguments": '{"city":"Paris"}'},
                {"id": "t2", "name": "clock", "arguments": ""},
            ],
            "tool_calls",
        )
        assert chunks[0].id == "msg_1"

    @pytest.mark.asyncio
    async def test_stream_error(self):
        events = [{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}]
        with pytest.raises(APIError, match="Overloaded"):
            await chat(self.provider, "claude-x", sse(events), stream=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model,kept",
        [
            ("claude-haiku-4-5", ["temperature"]),
            ("claude-sonnet-4-5-20250929", ["temperature"]),
            ("claude-sonnet-4-20250514", ["temperature"]),
            ("claude-sonnet-4-6", ["temperature"]),
            ("claude-opus-4-7", []),
            ("claude-sonnet-5", []),
            ("claude-opus-5-6", []),
            ("claude-mythos-preview", []),
            ("MiniMax-M2", ["temperature", "top_p"]),
        ],
    )
    async def test_sampling_options(self, model, kept):
        _, request = await chat(self.provider, model, self.RESULT, temperature=0.2, top_p=0.9)
        assert [name for name in ("temperature", "top_p") if name in request["json"]] == kept

    def test_image_url(self):
        image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
        converted = self.provider._convert_openai_to_anthropic_messages(
            [{"role": "user", "content": [image]}]
        )
        source = {"type": "url", "url": "https://example.com/a.png"}
        assert converted[0]["content"] == [{"type": "image", "source": source}]


class TestGemini:
    provider = GoogleProvider(api_key="test")
    CANDIDATE = {
        "content": {
            "role": "model",
            "parts": [
                {"text": "Let me think", "thought": True},
                {
                    "functionCall": {"name": "weather", "args": {"city": "Paris"}, "id": "f1"},
                    "thoughtSignature": "sig",
                },
                {"functionCall": {"name": "clock"}},
            ],
        },
        "finishReason": "STOP",
    }

    @pytest.mark.asyncio
    async def test_request(self):
        choice = {"type": "function", "function": {"name": "clock"}}
        _, request = await chat(
            self.provider,
            "gemini-3.6-flash",
            {"candidates": [self.CANDIDATE]},
            tools=TOOLS,
            tool_choice=choice,
            stop="END",
        )
        data = request["json"]
        assert data["systemInstruction"]["parts"][0]["text"].endswith("The clock may be wrong.")
        assert data["tools"] == [
            {
                "functionDeclarations": [
                    {
                        "name": "weather",
                        "description": "Get it",
                        "parametersJsonSchema": SCHEMA,
                    },
                    {"name": "clock", "description": ""},
                ]
            }
        ]
        assert data["toolConfig"] == {
            "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["clock"]}
        }
        assert data["generationConfig"]["stopSequences"] == ["END"]
        assert "maxOutputTokens" not in data["generationConfig"]
        assert data["contents"][1:] == [
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"name": "weather", "args": {"city": "Paris"}},
                        "thoughtSignature": _gemini.PLACEHOLDER_SIGNATURE,
                    },
                    {"functionCall": {"name": "clock", "args": {}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "weather", "response": {"temp": 22}}},
                    {"functionResponse": {"name": "clock", "response": {"output": "14:05"}}},
                ],
            },
        ]

    @pytest.mark.asyncio
    async def test_signature_round_trip(self):
        result, _ = await chat(
            self.provider, "gemini-3.6-flash", {"candidates": [self.CANDIDATE]}, tools=TOOLS
        )
        choice = result.choices[0]
        assert choice.finish_reason == "tool_calls"
        assert choice.message["content"] == ""
        first, second = choice.message["tool_calls"]
        assert first["id"] == "f1"
        assert json.loads(first["function"]["arguments"]) == {"city": "Paris"}
        assert second["id"].startswith("call_")

        _, contents = _gemini.convert_messages([choice.message], "gemini-3.6-flash")
        signatures = [part.get("thoughtSignature") for part in contents[0]["parts"]]
        assert signatures == ["sig", None]

    def test_no_placeholder_for_gemini_2(self):
        _, contents = _gemini.convert_messages(HISTORY, "gemini-2.5-pro")
        assert "thoughtSignature" not in contents[1]["parts"][0]

    @pytest.mark.asyncio
    async def test_stream(self):
        first = {"content": {"parts": [{"text": "Checking"}]}}
        events = [{"candidates": [first]}, {"candidates": [self.CANDIDATE]}, {"usageMetadata": {}}]
        chunks, request = await chat(
            self.provider, "gemini-3.6-flash", sse(events), tools=TOOLS, stream=True
        )
        # Without alt=sse Gemini sends one JSON array instead of events
        assert request["url"].endswith(":streamGenerateContent?alt=sse")
        text, calls, finish_reason = collect(chunks)
        assert text == "Checking"
        assert [item["name"] for item in calls] == ["weather", "clock"]
        assert finish_reason == "tool_calls"

    def test_thinking_tokens_count_as_output(self):
        usage = {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7}
        result = _gemini.convert_response({"usageMetadata": usage}, "m", "gemini")
        assert result.usage["completion_tokens"] == 12
