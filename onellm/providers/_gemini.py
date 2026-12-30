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
Translation between OpenAI's chat format and Gemini's ``generateContent``.

Google AI Studio and Vertex AI use the same request and response format.
"""

import json
import time
import uuid
from typing import Any

from ..models import (
    ChatCompletionChunk,
    ChatCompletionResponse,
    Choice,
    ChoiceDelta,
    StreamingChoice,
)
from ..types import Message
from .base import parse_tool_arguments

# Gemini 3 and later reject a tool call that comes back without the signature it
# was sent with. Google documents this value for calls that have none, such as
# history from another model.
PLACEHOLDER_SIGNATURE = "skip_thought_signature_validator"

_FINISH_REASONS = {
    "stop": "stop",
    "max_tokens": "length",
    "token_limit": "length",
    "safety": "content_filter",
    "prohibited_content": "content_filter",
    "blocklist": "content_filter",
    "spii": "content_filter",
}


def _text(content: Any) -> str:
    """Return the text of a message, which can be a string or a list of parts."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
    return "" if content is None else str(content)


def _content_parts(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return [{"text": _text(content)}]

    parts: list[dict[str, Any]] = []
    for item in content:
        if item.get("type") == "text":
            parts.append({"text": item.get("text", "")})
        elif item.get("type") == "image_url":
            image_url = item.get("image_url", {})
            url = image_url.get("url", "") if isinstance(image_url, dict) else image_url
            if url.startswith("data:"):
                mime_type, data = url.split(",", 1)
                mime_type = mime_type.split(";")[0].split(":")[1]
                parts.append({"inline_data": {"mime_type": mime_type, "data": data}})
            else:
                # Google Cloud Storage or Files API URLs
                parts.append({"file_data": {"file_uri": url}})
    return parts


def _call_parts(tool_calls: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    parts = []
    for index, call in enumerate(tool_calls):
        function = call.get("function") or {}
        part: dict[str, Any] = {
            "functionCall": {
                "name": function.get("name"),
                "args": parse_tool_arguments(function.get("arguments")),
            }
        }
        google = (call.get("extra_content") or {}).get("google") or {}
        signature = google.get("thought_signature")
        # Only the first of several parallel calls carries a signature.
        if not signature and index == 0 and not model.startswith("gemini-2"):
            signature = PLACEHOLDER_SIGNATURE
        if signature:
            part["thoughtSignature"] = signature
        parts.append(part)
    return parts


def _tool_result(content: Any) -> dict[str, Any]:
    """Gemini only accepts JSON objects as tool results."""
    text = _text(content)
    try:
        result = json.loads(text)
    except ValueError:
        result = text
    return result if isinstance(result, dict) else {"output": result}


def convert_messages(
    messages: list[Message], model: str = ""
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert OpenAI messages to a system instruction and Gemini contents."""
    system: list[str] = []
    contents: list[dict[str, Any]] = []
    function_names: dict[Any, Any] = {}

    for message in messages:
        data: dict[str, Any] = dict(message)
        role = data.get("role", "user")
        content = data.get("content", "")

        if role in ("system", "developer"):
            system.append(_text(content))
        elif role == "tool":
            call_id = data.get("tool_call_id")
            name = function_names.get(call_id) or data.get("name") or call_id
            part = {"functionResponse": {"name": name, "response": _tool_result(content)}}
            # Results of parallel calls belong together in one message.
            if contents and "functionResponse" in contents[-1]["parts"][-1]:
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
        elif role == "assistant":
            tool_calls = data.get("tool_calls") or []
            for call in tool_calls:
                function_names[call.get("id")] = (call.get("function") or {}).get("name")
            parts = _content_parts(content) if content or not tool_calls else []
            contents.append({"role": "model", "parts": parts + _call_parts(tool_calls, model)})
        else:
            parts = _content_parts(content)
            if parts:
                contents.append({"role": "user", "parts": parts})

    return "\n\n".join(system) or None, contents


def _tool_config(tool_choice: Any) -> dict[str, Any] | None:
    config: dict[str, Any]
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        config = {"mode": "ANY", "allowedFunctionNames": [name]}
    elif tool_choice in ("auto", "none", "required"):
        config = {"mode": {"auto": "AUTO", "none": "NONE", "required": "ANY"}[tool_choice]}
    else:
        return None
    return {"functionCallingConfig": config}


def _declaration(function: dict[str, Any]) -> dict[str, Any]:
    declaration = {"name": function.get("name"), "description": function.get("description", "")}
    # ``parameters`` only takes a subset of JSON Schema, which many tools exceed.
    if (function.get("parameters") or {}).get("properties"):
        declaration["parametersJsonSchema"] = function["parameters"]
    return declaration


def build_request(messages: list[Message], model: str, params: dict[str, Any]) -> dict[str, Any]:
    """Build a ``generateContent`` request from OpenAI chat parameters."""
    system_instruction, contents = convert_messages(messages, model)

    config: dict[str, Any] = {
        "temperature": params.get("temperature", 1.0),
        "topP": params.get("top_p", 1.0),
        "topK": params.get("top_k", 40),
    }
    # Thinking counts towards the limit, so a low default can leave no answer.
    if params.get("max_tokens"):
        config["maxOutputTokens"] = params["max_tokens"]
    stop = params.get("stop")
    if stop:
        config["stopSequences"] = stop if isinstance(stop, list) else [stop]
    if (params.get("response_format") or {}).get("type") == "json_object":
        config["responseMimeType"] = "application/json"

    data: dict[str, Any] = {"contents": contents, "generationConfig": config}
    if system_instruction:
        data["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    functions = [t["function"] for t in params.get("tools") or [] if t.get("function")]
    if functions:
        data["tools"] = [{"functionDeclarations": [_declaration(f) for f in functions]}]
        tool_config = _tool_config(params.get("tool_choice"))
        if tool_config:
            data["toolConfig"] = tool_config
    return data


def _read_candidate(candidate: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return the text and the tool calls of a candidate."""
    text = ""
    tool_calls: list[dict[str, Any]] = []
    for part in (candidate.get("content") or {}).get("parts") or []:
        if "functionCall" in part:
            function = part["functionCall"]
            call = {
                "id": function.get("id") or f"call_{uuid.uuid4().hex}",
                "type": "function",
                "function": {
                    "name": function.get("name"),
                    "arguments": json.dumps(function.get("args") or {}),
                },
            }
            if part.get("thoughtSignature"):
                # Same place as in Google's own OpenAI-compatible API.
                signature = {"thought_signature": part["thoughtSignature"]}
                call["extra_content"] = {"google": signature}
            tool_calls.append(call)
        elif not part.get("thought"):
            text += part.get("text", "")
    return text, tool_calls


def _finish_reason(candidate: dict[str, Any], has_tool_calls: bool) -> str:
    reason = (candidate.get("finishReason") or "stop").lower()
    if reason == "stop" and has_tool_calls:
        return "tool_calls"
    return _FINISH_REASONS.get(reason, reason)


def _convert_usage(usage: dict[str, Any]) -> dict[str, int]:
    prompt = usage.get("promptTokenCount", 0)
    cached = usage.get("cachedContentTokenCount", 0)
    return {
        "prompt_tokens": prompt,
        "prompt_tokens_cached": cached,
        "prompt_tokens_uncached": max(prompt - cached, 0),
        # Thinking is billed as output, but Gemini counts it separately.
        "completion_tokens": usage.get("candidatesTokenCount", 0)
        + usage.get("thoughtsTokenCount", 0),
        "total_tokens": usage.get("totalTokenCount", 0),
    }


def convert_response(
    response: dict[str, Any], model: str, id_prefix: str
) -> ChatCompletionResponse:
    """Convert a Gemini response to OpenAI's format."""
    choices = []
    for index, candidate in enumerate(response.get("candidates", [])):
        text, tool_calls = _read_candidate(candidate)
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if tool_calls:
            message["tool_calls"] = tool_calls
        choices.append(
            Choice(
                message=message,  # type: ignore[arg-type]
                finish_reason=_finish_reason(candidate, bool(tool_calls)),
                index=index,
            )
        )

    now = int(time.time())
    return ChatCompletionResponse(
        id=f"{id_prefix}-{now}",
        object="chat.completion",
        created=now,
        model=model,
        choices=choices,
        usage=_convert_usage(response.get("usageMetadata", {})),  # type: ignore[arg-type]
        system_fingerprint=None,
    )


class StreamConverter:
    """Converts the chunks of one Gemini stream to OpenAI's format."""

    def __init__(self, model: str, id_prefix: str):
        self.model = model
        self.created = int(time.time())
        self.id = f"{id_prefix}-{self.created}"
        self.tool_calls = 0

    def convert(self, chunk: dict[str, Any]) -> ChatCompletionChunk | None:
        """Convert one chunk. Returns None when it has nothing to pass on."""
        candidates = chunk.get("candidates") or []
        if not candidates:
            return None

        text, tool_calls = _read_candidate(candidates[0])
        # Gemini sends each call in one piece, and can spread several over chunks.
        for call in tool_calls:
            call["index"] = self.tool_calls
            self.tool_calls += 1

        finish_reason = None
        if candidates[0].get("finishReason"):
            finish_reason = _finish_reason(candidates[0], self.tool_calls > 0)
        if not text and not tool_calls and not finish_reason:
            return None

        delta = ChoiceDelta(
            content=text or None, tool_calls=tool_calls or None, finish_reason=finish_reason
        )
        return ChatCompletionChunk(
            id=self.id,
            object="chat.completion.chunk",
            created=self.created,
            model=self.model,
            choices=[StreamingChoice(delta=delta, finish_reason=finish_reason, index=0)],
            system_fingerprint=None,
        )
