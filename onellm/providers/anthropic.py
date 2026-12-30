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
Anthropic provider implementation for OneLLM.

This module implements the Anthropic provider adapter, supporting Claude models through
their native API format. Anthropic is known for their safety-focused approach and offers
advanced models including Claude 4, Claude 3.7, and Claude 3.5 with unique features like
extended thinking, prompt caching, and comprehensive tool use capabilities.
"""

import json
import re
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from ..config import get_provider_config
from ..errors import (
    APIError,
    AuthenticationError,
    BadGatewayError,
    InvalidRequestError,
    PermissionDeniedError,
    RateLimitError,
    RequestTimeoutError,
    ResourceNotFoundError,
    ServiceUnavailableError,
)
from ..http_pool import get_session_safe
from ..models import (
    ChatCompletionChunk,
    ChatCompletionResponse,
    Choice,
    ChoiceDelta,
    CompletionChoice,
    CompletionResponse,
    EmbeddingResponse,
    FileObject,
    StreamingChoice,
)
from ..types import Message
from ..utils.retry import RetryConfig, retry_async
from .base import Provider, parse_tool_arguments, register_provider

# Required by the API. Newer Claude models think by default, and thinking counts
# towards the limit, so a low value can leave no room for the answer.
DEFAULT_MAX_TOKENS = 16000

_MODEL_VERSION_RE = re.compile(
    r"claude-(?:opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2}))?(?!\d)"
)

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def _model_version(model: str) -> tuple[int, int] | None:
    match = _MODEL_VERSION_RE.search(model)
    return (int(match[1]), int(match[2] or 0)) if match else None


def _convert_tool_choice(tool_choice: Any) -> dict[str, Any] | None:
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            return {"type": "tool", "name": (tool_choice.get("function") or {}).get("name")}
        return tool_choice
    types = {"auto": "auto", "none": "none", "required": "any"}
    return {"type": types[tool_choice]} if tool_choice in types else None


class AnthropicProvider(Provider):
    """Anthropic provider implementation."""

    # Set capability flags
    json_mode_support = False  # Anthropic doesn't have explicit JSON mode

    # Multi-modal capabilities
    vision_support = True  # Claude models support images and PDFs
    audio_input_support = False  # No audio support
    video_input_support = False  # No video support

    # Streaming capabilities
    streaming_support = True  # All models support streaming
    token_by_token_support = True  # Provides token-by-token streaming

    # Realtime capabilities
    realtime_support = False  # No realtime API

    def __init__(self, **kwargs):
        """
        Initialize the Anthropic provider.

        Args:
            api_key: Optional API key
            **kwargs: Additional configuration options
        """
        # Get configuration with potential overrides from global config only
        self.config = get_provider_config("anthropic")

        # Extract credential parameters
        api_key = kwargs.pop("api_key", None)

        # Filter out any other credential parameters
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in ["api_key"]}

        # Update non-credential configuration
        self.config.update(filtered_kwargs)

        # Apply credentials explicitly provided to the constructor
        if api_key:
            self.config["api_key"] = api_key

        # Check for required configuration
        if not self.config.get("api_key"):
            raise AuthenticationError(
                "Anthropic API key is required. Set it via environment variable ANTHROPIC_API_KEY "
                "or with onellm.anthropic_api_key = 'your-key'.",
                provider="anthropic",
            )

        # Store relevant configuration as instance variables
        self.api_key = self.config["api_key"]
        self.api_base = self.config.get("api_base", "https://api.anthropic.com/v1")
        self.timeout = self.config.get("timeout", 30.0)
        self.max_retries = self.config.get("max_retries", 3)

        # Create retry configuration
        self.retry_config = RetryConfig(
            max_retries=self.max_retries, initial_backoff=1.0, max_backoff=60.0
        )

    def _get_headers(self) -> dict[str, str]:
        """
        Get the headers for API requests.

        Returns:
            Dict of headers
        """
        # Create standard headers with Anthropic's specific auth header
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        return headers

    async def _make_request(
        self,
        method: str,
        path: str,
        data: dict[str, Any] | None = None,
        stream: bool = False,
        timeout: float | None = None,
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """
        Make a request to the Anthropic API.

        Args:
            method: HTTP method (GET, POST, etc.)
            path: API path
            data: Request data
            stream: Whether to stream the response
            timeout: Request timeout in seconds
            files: Files to upload

        Returns:
            Response data or streaming response

        Raises:
            OneLLMError: On API errors
        """
        # Construct the full URL by joining the base URL with the path
        url = f"{self.api_base}/{path.lstrip('/')}"
        # Use provided timeout or fall back to default
        timeout = timeout or self.timeout
        # Get authentication and content-type headers
        headers = self._get_headers()

        # Build httpx request kwargs. Multipart uploads use ``files=`` +
        # ``data=`` directly (no FormData class); JSON bodies use ``json=``
        # so httpx handles the serialization.
        request_kwargs: dict[str, Any] = {
            "method": method,
            "url": url,
            "headers": headers,
            "timeout": timeout,
        }
        if files:
            # Strip the JSON Content-Type so httpx can fill in the
            # multipart boundary itself.
            headers.pop("Content-Type", None)
            request_kwargs["files"] = {
                key: (
                    file_info.get("filename", "file"),
                    file_info["data"],
                    file_info.get("content_type", "application/octet-stream"),
                )
                for key, file_info in files.items()
            }
            if data:
                form_fields: dict[str, str] = {}
                for key, value in data.items():
                    form_fields[key] = (
                        json.dumps(value) if isinstance(value, dict | list) else str(value)
                    )
                request_kwargs["data"] = form_fields
        elif data is not None:
            request_kwargs["json"] = data

        async def execute_request():
            """Execute the request, routing streaming vs buffered modes."""
            client, pooled = await get_session_safe("anthropic")
            if stream:
                return self._stream(client, pooled, request_kwargs)
            try:
                response = await client.request(**request_kwargs)
                return await self._handle_response(response)
            finally:
                if not pooled:
                    await client.aclose()

        # Use retry mechanism for non-streaming requests
        if not stream:
            return await retry_async(execute_request, config=self.retry_config)
        else:
            # Streaming requests don't use retry mechanism
            return await execute_request()

    async def _handle_response(self, response: httpx.Response) -> dict[str, Any]:
        """
        Handle an API response.

        Args:
            response: API response

        Returns:
            Response data

        Raises:
            OneLLMError: On API errors
        """
        # Read response body tolerantly so non-JSON error pages (gateway
        # HTML, reverse-proxy text/plain) still reach _handle_error_response
        # instead of crashing with a content-type assumption.
        response_data = await self._read_response_body(response)

        # Check for error status codes
        if response.status_code != 200:
            self._handle_error_response(response.status_code, response_data)

        return response_data

    async def _stream(
        self,
        client: httpx.AsyncClient,
        pooled: bool,
        request_kwargs: dict[str, Any],
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Open a streaming request and yield parsed chunks; manage client
        lifecycle for ad-hoc (non-pooled) clients."""
        try:
            async with client.stream(**request_kwargs) as response:
                async for chunk in self._handle_streaming_response(response):
                    yield chunk
        finally:
            if not pooled:
                await client.aclose()

    async def _handle_streaming_response(
        self, response: httpx.Response
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Handle a streaming API response.

        Args:
            response: httpx.Response from a ``client.stream()`` context.

        Yields:
            Parsed JSON chunks

        Raises:
            OneLLMError: On API errors
        """
        # Check for error status codes
        if response.status_code != 200:
            error_data = await self._read_response_body(response)
            self._handle_error_response(response.status_code, error_data)

        # httpx aiter_lines yields decoded strings with line terminators
        # already stripped; we strip() again for tolerance against
        # whitespace in the SSE framing.
        async for line in response.aiter_lines():
            line = line.strip()
            # Anthropic's streaming format prefixes each JSON chunk with "data: "
            if line.startswith("data: "):
                line = line[6:]  # Remove 'data: ' prefix

                # Check for the stream end marker
                if line == "[DONE]":
                    break

                try:
                    # Parse the JSON chunk
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # Skip invalid lines
                    continue

    def _handle_error_response(self, status_code: int, response_data: dict[str, Any]) -> None:
        """
        Handle an error response.

        Args:
            status_code: HTTP status code
            response_data: Error response data

        Raises:
            OneLLMError: Appropriate error based on the status code
        """
        # Extract error details from the response
        error = response_data.get("error", {})
        message = error.get("message", "Unknown error")

        # Map HTTP status codes to appropriate error types
        if status_code == 401:
            raise AuthenticationError(message, provider="anthropic", status_code=status_code)
        elif status_code == 403:
            raise PermissionDeniedError(message, provider="anthropic", status_code=status_code)
        elif status_code == 404:
            raise ResourceNotFoundError(message, provider="anthropic", status_code=status_code)
        elif status_code == 429:
            raise RateLimitError(message, provider="anthropic", status_code=status_code)
        elif status_code == 400:
            raise InvalidRequestError(message, provider="anthropic", status_code=status_code)
        elif status_code == 500:
            raise ServiceUnavailableError(message, provider="anthropic", status_code=status_code)
        elif status_code == 502:
            raise BadGatewayError(message, provider="anthropic", status_code=status_code)
        elif status_code == 504:
            raise RequestTimeoutError(message, provider="anthropic", status_code=status_code)
        else:
            # Generic error for unhandled status codes
            raise APIError(
                f"Anthropic API error: {message} (status code: {status_code})",
                provider="anthropic",
                status_code=status_code,
                error_data=error,
            )

    def _convert_openai_to_anthropic_messages(
        self, messages: list[Message]
    ) -> list[dict[str, Any]]:
        """
        Convert OpenAI-style messages to Anthropic's native format.

        Args:
            messages: OpenAI-style messages

        Returns:
            Anthropic-style messages
        """
        anthropic_messages: list[dict[str, Any]] = []

        for message in messages:
            data: dict[str, Any] = dict(message)
            role = data.get("role", "user")
            content = data.get("content", "")

            if role in ("system", "developer"):
                # Anthropic system messages go in a separate 'system' parameter
                continue

            if role == "tool":
                result = {
                    "type": "tool_result",
                    "tool_use_id": data.get("tool_call_id"),
                    "content": self._convert_content(content),
                }
                # Results of parallel calls belong together in one message.
                previous = anthropic_messages[-1] if anthropic_messages else {}
                blocks = previous.get("content")
                if isinstance(blocks, list) and blocks and blocks[-1]["type"] == "tool_result":
                    blocks.append(result)
                else:
                    anthropic_messages.append({"role": "user", "content": [result]})
                continue

            anthropic_content = self._convert_content(content)
            tool_calls = data.get("tool_calls") if role == "assistant" else None
            if tool_calls:
                if isinstance(anthropic_content, str):
                    # Empty text blocks are rejected
                    text = {"type": "text", "text": anthropic_content}
                    anthropic_content = [text] if anthropic_content.strip() else []
                for call in tool_calls:
                    function = call.get("function") or {}
                    anthropic_content.append(
                        {
                            "type": "tool_use",
                            "id": call.get("id"),
                            "name": function.get("name"),
                            "input": parse_tool_arguments(function.get("arguments")),
                        }
                    )

            anthropic_messages.append(
                {
                    "role": "assistant" if role == "assistant" else "user",
                    "content": anthropic_content,
                }
            )

        return anthropic_messages

    @staticmethod
    def _convert_content(content: Any) -> str | list[dict[str, Any]]:
        """Convert the content of an OpenAI-style message to Anthropic's format."""
        if not isinstance(content, list):
            return "" if content is None else str(content)

        blocks: list[dict[str, Any]] = []
        for item in content:
            if item.get("type") == "text":
                blocks.append({"type": "text", "text": item.get("text", "")})
            elif item.get("type") == "image_url":
                image_url = item.get("image_url", {})
                url = image_url.get("url", "") if isinstance(image_url, dict) else image_url
                source = {"type": "url", "url": url}
                if url.startswith("data:"):
                    header, data = url.split(",", 1)
                    media_type = header.split(":")[1].split(";")[0]
                    source = {"type": "base64", "media_type": media_type, "data": data}
                blocks.append({"type": "image", "source": source})
        return blocks

    def _extract_system_message(self, messages: list[Message]) -> str | None:
        """
        Extract the system messages from OpenAI-style messages, joined into one.

        Args:
            messages: OpenAI-style messages

        Returns:
            System message content or None
        """
        texts: list[str] = []
        for message in messages:
            if message.get("role") not in ("system", "developer"):
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                # Extract text from complex content
                texts.append(
                    " ".join(item.get("text", "") for item in content if item.get("type") == "text")
                )
        return "\n\n".join(text for text in texts if text) or None

    def _convert_anthropic_to_openai_response(
        self, anthropic_response: dict[str, Any], model: str
    ) -> ChatCompletionResponse:
        """
        Convert Anthropic response to OpenAI format.

        Args:
            anthropic_response: Native Anthropic response
            model: Model name

        Returns:
            OpenAI-compatible response
        """
        # Extract content from Anthropic response
        content = anthropic_response.get("content", [])
        message_content = ""
        tool_calls = []

        # Combine all text content and collect tool calls
        for item in content:
            if item.get("type") == "text":
                message_content += item.get("text", "")
            elif item.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": item.get("id"),
                        "type": "function",
                        "function": {
                            "name": item.get("name"),
                            "arguments": json.dumps(item.get("input") or {}),
                        },
                    }
                )

        # Create choice in OpenAI format
        message: dict[str, Any] = {"role": "assistant", "content": message_content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        stop_reason = anthropic_response.get("stop_reason") or "end_turn"
        choice = Choice(
            message=message,  # type: ignore[arg-type]
            finish_reason=_FINISH_REASONS.get(stop_reason, stop_reason),
            index=0,
        )

        # Create usage information
        usage = None
        if "usage" in anthropic_response:
            usage = self._normalize_usage(anthropic_response["usage"])

        # Create the response object
        return ChatCompletionResponse(
            id=anthropic_response.get("id", ""),
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=[choice],
            usage=usage,
            system_fingerprint=None,
        )

    @staticmethod
    def _normalize_usage(usage_payload: dict[str, Any]) -> dict[str, Any]:
        """Return usage dict extended with cache hit/miss information."""

        normalized: dict[str, Any] = dict(usage_payload)

        def _as_int(value: Any) -> int | None:
            return value if isinstance(value, int) else None

        prompt_total = _as_int(normalized.get("input_tokens"))
        completion_total = _as_int(normalized.get("output_tokens"))

        prompt_cached = _as_int(normalized.get("cache_read_input_tokens"))
        prompt_uncached = _as_int(normalized.get("cache_creation_input_tokens"))

        if prompt_total is None and None not in (prompt_cached, prompt_uncached):
            prompt_total = (prompt_cached or 0) + (prompt_uncached or 0)

        if prompt_total is None:
            prompt_total = 0

        if prompt_cached is None:
            prompt_cached = 0

        if prompt_uncached is None:
            prompt_uncached = max(prompt_total - prompt_cached, 0)

        completion_cached = _as_int(normalized.get("cache_read_output_tokens")) or 0
        completion_uncached = _as_int(normalized.get("cache_creation_output_tokens"))

        if completion_total is None and completion_uncached is not None:
            completion_total = completion_uncached + completion_cached

        if completion_total is None:
            completion_total = 0

        if completion_uncached is None:
            completion_uncached = max(completion_total - completion_cached, 0)

        total_tokens = prompt_total + completion_total

        normalized.update(
            {
                "prompt_tokens": prompt_total,
                "prompt_tokens_cached": prompt_cached,
                "prompt_tokens_uncached": prompt_uncached,
                "completion_tokens": completion_total,
                "completion_tokens_cached": completion_cached,
                "completion_tokens_uncached": completion_uncached,
                "total_tokens": total_tokens,
            }
        )

        return normalized

    @staticmethod
    def _sampling_params(model: str, params: dict[str, Any]) -> dict[str, Any]:
        """Return the sampling options that the model accepts."""
        version = _model_version(model)
        if (version and version >= (4, 7)) or "claude-mythos" in model:
            return {}  # Rejected, except for the default values
        names = ["temperature", "top_p"]
        if version and version >= (4, 0) and params.get("temperature") is not None:
            names.remove("top_p")  # Claude 4 models reject the two together
        return {name: params[name] for name in names if params.get(name) is not None}

    async def create_chat_completion(
        self, messages: list[Message], model: str, stream: bool = False, **kwargs
    ) -> ChatCompletionResponse | AsyncGenerator[ChatCompletionChunk, None]:
        """
        Create a chat completion with Anthropic.

        Args:
            messages: List of messages in the conversation
            model: Model name (without provider prefix)
            stream: Whether to stream the response
            **kwargs: Additional model parameters

        Returns:
            ChatCompletionResponse or a generator yielding ChatCompletionChunk objects
        """
        # Convert OpenAI messages to Anthropic format
        anthropic_messages = self._convert_openai_to_anthropic_messages(messages)
        system_message = self._extract_system_message(messages)

        # Set up the request data in Anthropic's native format
        data: dict[str, Any] = {
            "model": model,
            "messages": anthropic_messages,
            "max_tokens": kwargs.get("max_tokens") or DEFAULT_MAX_TOKENS,  # Required parameter
            "stream": stream,
        }

        # Add system message if present
        if system_message:
            data["system"] = system_message

        data.update(self._sampling_params(model, kwargs))

        if kwargs.get("stop"):
            data["stop_sequences"] = (
                kwargs["stop"] if isinstance(kwargs["stop"], list) else [kwargs["stop"]]
            )

        functions = [t["function"] for t in kwargs.get("tools") or [] if t.get("function")]
        if functions:
            data["tools"] = [
                {
                    "name": function.get("name"),
                    "description": function.get("description") or "",
                    "input_schema": function.get("parameters")
                    or {"type": "object", "properties": {}},
                }
                for function in functions
            ]
            tool_choice = _convert_tool_choice(kwargs.get("tool_choice"))
            if kwargs.get("parallel_tool_calls") is False:
                tool_choice = tool_choice or {"type": "auto"}
                if tool_choice["type"] != "none":
                    tool_choice = {**tool_choice, "disable_parallel_tool_use": True}
            if tool_choice:
                data["tool_choice"] = tool_choice

        # Handle unique Anthropic features
        if "thinking" in kwargs:
            data["thinking"] = kwargs["thinking"]

        # Make the request
        if stream:
            # Handle streaming response
            async def chunk_generator() -> AsyncGenerator[ChatCompletionChunk, None]:
                """Generator function to process streaming chunks"""
                message_id = ""
                created = int(time.time())
                finish_reason = "stop"
                tool_calls = 0

                def make_chunk(
                    content: str | None = None,
                    tool_call: dict[str, Any] | None = None,
                    finish_reason: str | None = None,
                ) -> ChatCompletionChunk:
                    delta = ChoiceDelta(
                        content=content,
                        tool_calls=[tool_call] if tool_call else None,
                        finish_reason=finish_reason,
                    )
                    return ChatCompletionChunk(
                        id=message_id,
                        object="chat.completion.chunk",
                        created=created,
                        model=model,
                        choices=[StreamingChoice(delta=delta, finish_reason=finish_reason)],
                        system_fingerprint=None,
                    )

                async for chunk in await self._make_request(
                    method="POST", path="messages", data=data, stream=True
                ):
                    chunk_type = chunk.get("type")
                    if chunk_type == "message_start":
                        message_id = chunk.get("message", {}).get("id", "")
                    elif chunk_type == "content_block_start":
                        block = chunk.get("content_block", {})
                        if block.get("type") == "tool_use":
                            yield make_chunk(
                                tool_call={
                                    "index": tool_calls,
                                    "id": block.get("id"),
                                    "type": "function",
                                    "function": {"name": block.get("name"), "arguments": ""},
                                }
                            )
                            tool_calls += 1
                    elif chunk_type == "content_block_delta":
                        delta = chunk.get("delta", {})
                        if delta.get("type") == "text_delta":
                            yield make_chunk(content=delta.get("text", ""))
                        elif delta.get("type") == "input_json_delta" and tool_calls:
                            # Blocks arrive one after another, so this is the last call
                            yield make_chunk(
                                tool_call={
                                    "index": tool_calls - 1,
                                    "function": {"arguments": delta.get("partial_json", "")},
                                }
                            )
                    elif chunk_type == "message_delta":
                        stop_reason = chunk.get("delta", {}).get("stop_reason")
                        if stop_reason:
                            finish_reason = _FINISH_REASONS.get(stop_reason, stop_reason)
                    elif chunk_type == "error":
                        error = chunk.get("error") or {}
                        raise APIError(
                            f"Anthropic API error: {error.get('message', 'The stream failed')}",
                            provider="anthropic",
                            error_data=error,
                        )
                    elif chunk_type == "message_stop":
                        yield make_chunk(finish_reason=finish_reason)

            return chunk_generator()
        else:
            # Handle non-streaming response
            response_data = await self._make_request(method="POST", path="messages", data=data)

            # Convert Anthropic response to OpenAI format
            return self._convert_anthropic_to_openai_response(response_data, model)

    async def create_completion(
        self, prompt: str, model: str, stream: bool = False, **kwargs
    ) -> CompletionResponse | AsyncGenerator[Any, None]:
        """
        Create a text completion.

        Note: Anthropic doesn't have a direct completion endpoint, so we convert
        this to a chat completion with the prompt as a user message.

        Args:
            prompt: Text prompt to complete
            model: Model name
            stream: Whether to stream the response
            **kwargs: Additional parameters

        Returns:
            CompletionResponse or generator yielding completion chunks
        """
        # Convert completion to chat completion
        messages = [{"role": "user", "content": prompt}]

        if stream:
            # Handle streaming case
            async def completion_generator():
                async for chunk in await self.create_chat_completion(
                    messages, model, stream=True, **kwargs
                ):
                    # Convert chat completion chunk to completion format
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield {
                            "id": chunk.id,
                            "object": "text_completion",
                            "created": chunk.created,
                            "model": chunk.model,
                            "choices": [
                                {
                                    "text": chunk.choices[0].delta.content,
                                    "index": 0,
                                    "finish_reason": chunk.choices[0].finish_reason,
                                }
                            ],
                        }

            return completion_generator()
        else:
            # Handle non-streaming case
            chat_response = await self.create_chat_completion(
                messages, model, stream=False, **kwargs
            )

            # Convert chat completion to text completion
            choice = CompletionChoice(
                text=chat_response.choices[0].message.get("content", ""),
                index=0,
                logprobs=None,
                finish_reason=chat_response.choices[0].finish_reason,
            )

            return CompletionResponse(
                id=chat_response.id,
                object="text_completion",
                created=chat_response.created,
                model=chat_response.model,
                choices=[choice],
                usage=chat_response.usage,
                system_fingerprint=chat_response.system_fingerprint,
            )

    async def create_embedding(
        self, input: str | list[str], model: str, **kwargs
    ) -> EmbeddingResponse:
        """
        Create embeddings for the provided input.

        Note: Anthropic doesn't provide embedding models, so this will raise an error.

        Args:
            input: Text or list of texts to embed
            model: Model name
            **kwargs: Additional parameters

        Returns:
            EmbeddingResponse containing the generated embeddings

        Raises:
            InvalidRequestError: Anthropic doesn't support embeddings
        """
        raise InvalidRequestError(
            "Anthropic does not provide embedding models. "
            "Use a different provider like OpenAI for embeddings.",
            provider="anthropic",
        )

    async def upload_file(self, file: Any, purpose: str, **kwargs) -> FileObject:
        """
        Upload a file to Anthropic.

        Args:
            file: File to upload (path, bytes, or file-like object)
            purpose: Purpose of the file
            **kwargs: Additional parameters

        Returns:
            FileObject representing the uploaded file
        """
        # Prepare file data based on the input type
        if isinstance(file, str):
            # File path - read the file from disk
            with open(file, "rb") as f:
                file_data = f.read()
            filename = file.split("/")[-1]  # Extract filename from path
        elif isinstance(file, bytes):
            # Bytes data - use directly
            file_data = file
            filename = kwargs.get("filename", "file.dat")  # Use provided or default name
        elif hasattr(file, "read"):
            # File-like object - read the content
            file_data = file.read()
            filename = getattr(file, "name", "file.dat")  # Try to get name from object
        else:
            # Invalid input type
            error_msg = "Invalid file type. Expected file path, bytes, or file-like object."
            raise InvalidRequestError(error_msg)

        # Prepare request data, excluding filename which is handled separately
        request_data = {
            "purpose": purpose,
            **{k: v for k, v in kwargs.items() if k != "filename"},
        }

        # Set up file data for multipart upload
        files = {
            "file": {
                "data": file_data,
                "filename": filename,
                "content_type": "application/octet-stream",
            }
        }

        # Make API request to files endpoint
        response_data = await self._make_request(
            method="POST", path="/files", data=request_data, files=files
        )

        # Convert API response to FileObject model
        return FileObject(
            id=response_data.get("id", ""),
            object=response_data.get("object", "file"),
            bytes=response_data.get("bytes", 0),
            created_at=response_data.get("created_at", int(time.time())),
            filename=response_data.get("filename", filename),
            purpose=response_data.get("purpose", purpose),
            status=response_data.get("status"),
            status_details=response_data.get("status_details"),
        )

    async def download_file(self, file_id: str, **kwargs) -> bytes:
        """
        Download a file from Anthropic.

        Args:
            file_id: ID of the file to download
            **kwargs: Additional parameters

        Returns:
            Bytes content of the file
        """
        # Construct the URL for file download
        url = f"{self.api_base}/files/{file_id}/content"
        # Use provided timeout or fall back to default
        timeout = kwargs.get("timeout", self.timeout)
        # Get authentication headers
        headers = self._get_headers()

        async def execute_request():
            """Inner function to execute the download request with proper error handling"""
            client, pooled = await get_session_safe("anthropic")
            try:
                response = await client.get(url=url, headers=headers, timeout=timeout)
                if response.status_code != 200:
                    error_data = await self._read_response_body(response)
                    self._handle_error_response(response.status_code, error_data)
                return response.content
            finally:
                if not pooled:
                    await client.aclose()

        # Use retry mechanism for reliability
        return await retry_async(execute_request, config=self.retry_config)


# Register the Anthropic provider
register_provider("anthropic", AnthropicProvider)
