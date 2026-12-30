#!/usr/bin/env python3
#
# Unified interface for LLM providers using OpenAI format
# https://github.com/muxi-ai/onellm
#
# Copyright (C) 2025 Ran Aroussi
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Translation between Chat Completions and OpenAI's Responses API.

OpenAI's models from GPT-5.6 on only take function tools through ``/v1/responses``
(some also take them on Chat Completions, but only with reasoning turned off).
These helpers let callers keep using Chat Completions requests and results.
"""

from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from ..errors import APIError, InvalidRequestError

# The Responses API rejects lower limits.
MIN_OUTPUT_TOKENS = 16

# Chat Completions options that the Responses API does not have. They only tune
# sampling or streaming, so dropping them does not change what is being asked.
_DROPPED_PARAMS = ("frequency_penalty", "presence_penalty", "seed", "stream_options")


def _convert_part(part: Any, text_type: str) -> Any:
    """Convert one Chat Completions content part."""
    if isinstance(part, str):
        return {"type": text_type, "text": part}
    if not isinstance(part, dict):
        return part

    part_type = part.get("type")
    if part_type == "text":
        return {"type": text_type, "text": part.get("text", "")}
    if part_type == "image_url":
        image = part.get("image_url")
        if not isinstance(image, dict):
            image = {"url": image}
        converted = {"type": "input_image", "image_url": image.get("url")}
        if image.get("detail"):
            converted["detail"] = image["detail"]
        return converted
    if part_type == "file" and isinstance(part.get("file"), dict):
        return {"type": "input_file", **part["file"]}
    return part


def _convert_content(content: Any, text_type: str = "input_text") -> Any:
    if isinstance(content, list):
        return [_convert_part(part, text_type) for part in content]
    return content if content is not None else ""


def convert_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Convert Chat Completions messages to Responses API input items."""
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": _convert_content(content),
                }
            )
            continue

        if role != "assistant":
            items.append({"role": role, "content": _convert_content(content)})
            continue

        if content:
            items.append({"role": role, "content": _convert_content(content, "output_text")})
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            items.append(
                {
                    "type": "function_call",
                    "call_id": call.get("id"),
                    "name": function.get("name"),
                    "arguments": function.get("arguments") or "{}",
                }
            )
    return items


def _flatten(value: Any) -> Any:
    """Turn ``{"type": "x", "x": {...}}`` into ``{"type": "x", ...}``."""
    if isinstance(value, dict) and isinstance(value.get(value.get("type")), dict):
        return {"type": value["type"], **value[value["type"]]}
    return value


def _convert_tool(tool: Any) -> Any:
    tool = _flatten(tool)
    if isinstance(tool, dict) and tool.get("type") == "function":
        # Chat Completions is not strict by default, the Responses API is.
        tool = {**tool, "strict": bool(tool.get("strict"))}
    return tool


def build_request(
    messages: list[Any], model: str, stream: bool, params: dict[str, Any]
) -> dict[str, Any]:
    """Build a Responses API request from Chat Completions parameters."""
    params = {k: v for k, v in params.items() if v is not None and k not in _DROPPED_PARAMS}

    if params.pop("n", 1) != 1:
        raise InvalidRequestError(f"Model '{model}' does not support 'n' together with 'tools'.")

    # OpenAI does not keep Chat Completions requests by default, but it does
    # keep Responses API ones.
    data: dict[str, Any] = {
        "model": model,
        "input": convert_messages(messages),
        "stream": stream,
        "store": False,
        "tools": [_convert_tool(tool) for tool in params.pop("tools", [])],
    }

    if "tool_choice" in params:
        data["tool_choice"] = _flatten(params.pop("tool_choice"))
    if "max_completion_tokens" in params:
        data["max_output_tokens"] = max(params.pop("max_completion_tokens"), MIN_OUTPUT_TOKENS)
    if "reasoning_effort" in params:
        data["reasoning"] = {"effort": params.pop("reasoning_effort")}

    text: dict[str, Any] = {}
    if "response_format" in params:
        text["format"] = _flatten(params.pop("response_format"))
    if "verbosity" in params:
        text["verbosity"] = params.pop("verbosity")
    if text:
        data["text"] = text

    return {**data, **params}


def _convert_usage(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    if not usage:
        return None
    return {
        "prompt_tokens": usage.get("input_tokens", 0),
        "completion_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "prompt_tokens_details": usage.get("input_tokens_details") or {},
        "completion_tokens_details": usage.get("output_tokens_details") or {},
    }


def _finish_reason(response: dict[str, Any], has_tool_calls: bool) -> str:
    if response.get("status") == "incomplete":
        reason = (response.get("incomplete_details") or {}).get("reason")
        return "content_filter" if reason == "content_filter" else "length"
    return "tool_calls" if has_tool_calls else "stop"


def _raise_failure(error: dict[str, Any] | None) -> None:
    error = error or {}
    raise APIError(
        f"OpenAI API error: {error.get('message') or 'The response failed'}",
        provider="openai",
        error_data=error,
    )


def convert_response(response: dict[str, Any]) -> dict[str, Any]:
    """Convert a Responses API result to a Chat Completions one."""
    if response.get("status") == "failed":
        _raise_failure(response.get("error"))

    texts: list[str] = []
    refusals: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in response.get("output") or []:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "refusal":
                    refusals.append(part.get("refusal", ""))
        elif item.get("type") == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": item.get("arguments", ""),
                    },
                }
            )

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(texts) if texts else None,
        "refusal": "".join(refusals) if refusals else None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls

    return {
        "id": response.get("id", ""),
        "object": "chat.completion",
        "created": response.get("created_at"),
        "model": response.get("model"),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": _finish_reason(response, bool(tool_calls)),
            }
        ],
        "usage": _convert_usage(response.get("usage")),
    }


async def convert_stream(
    events: AsyncIterator[dict[str, Any]],
) -> AsyncGenerator[dict[str, Any], None]:
    """Convert Responses API stream events to Chat Completions chunks."""
    head: dict[str, Any] = {"object": "chat.completion.chunk"}
    call_indexes: dict[Any, int] = {}

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return {**head, "choices": [choice]}

    async for event in events:
        kind = event.get("type")
        response = event.get("response") or {}

        if kind == "response.created":
            head.update(
                id=response.get("id", ""),
                created=response.get("created_at"),
                model=response.get("model"),
            )
            yield chunk({"role": "assistant", "content": ""})
        elif kind in ("response.output_text.delta", "response.refusal.delta"):
            yield chunk({"content": event.get("delta", "")})
        elif kind == "response.output_item.added":
            item = event.get("item") or {}
            if item.get("type") == "function_call":
                index = call_indexes[event.get("output_index")] = len(call_indexes)
                function = {"name": item.get("name"), "arguments": ""}
                call = {"index": index, "id": item.get("call_id"), "type": "function"}
                yield chunk({"tool_calls": [{**call, "function": function}]})
        elif kind == "response.function_call_arguments.delta":
            index = call_indexes.get(event.get("output_index"), 0)
            function = {"arguments": event.get("delta", "")}
            yield chunk({"tool_calls": [{"index": index, "function": function}]})
        elif kind in ("response.completed", "response.incomplete"):
            yield chunk({}, _finish_reason(response, bool(call_indexes)))
        elif kind == "response.failed":
            _raise_failure(response.get("error"))
        elif kind == "error":
            _raise_failure(event.get("error") or event)
