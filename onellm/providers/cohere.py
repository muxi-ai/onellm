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
Cohere provider implementation for OneLLM.

This module implements the Cohere provider adapter, supporting their native API
for text generation, embeddings, and reranking. Cohere specializes in enterprise
NLP with advanced RAG capabilities and multilingual support.
"""

import json
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from ..config import get_provider_config
from ..errors import (
    APIError,
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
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
    EmbeddingData,
    EmbeddingResponse,
    FileObject,
    StreamingChoice,
)
from ..types import Message
from ..utils.retry import RetryConfig
from .base import Provider, register_provider


def _convert_finish_reason(finish_reason: str | None) -> str:
    reason = (finish_reason or "complete").lower()
    reasons = {
        "complete": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_call": "tool_calls",
    }
    return reasons.get(reason, reason)


class CohereProvider(Provider):
    """Cohere provider implementation."""

    # Set capability flags
    json_mode_support = False  # No explicit JSON mode

    # Multi-modal capabilities
    vision_support = True  # Command A Vision and later support images
    audio_input_support = False  # No audio support
    video_input_support = False  # No video support

    # Streaming capabilities
    streaming_support = True  # All models support streaming
    token_by_token_support = True  # Provides token-by-token streaming

    # Realtime capabilities
    realtime_support = False  # No realtime API

    # Additional capabilities
    function_calling_support = True  # Advanced tool use support

    def __init__(self, **kwargs):
        """
        Initialize the Cohere provider.

        Args:
            api_key: Optional API key
            **kwargs: Additional configuration options
        """
        # Get configuration
        self.config = get_provider_config("cohere")

        # Extract credential parameters
        api_key = kwargs.pop("api_key", None)

        # Update configuration
        self.config.update(kwargs)

        # Apply credentials explicitly provided
        if api_key:
            self.config["api_key"] = api_key

        # Check for required configuration
        if not self.config.get("api_key"):
            raise AuthenticationError(
                "Cohere API key is required. Set it via environment variable COHERE_API_KEY "
                "or with onellm.cohere_api_key = 'your-key'.",
                provider="cohere",
            )

        # Store configuration
        self.api_key = self.config["api_key"]
        self.api_base = self.config.get("api_base", "https://api.cohere.com/v2")
        self.timeout = self.config.get("timeout", 60.0)
        self.max_retries = self.config.get("max_retries", 3)

        # Create retry configuration
        self.retry_config = RetryConfig(
            max_retries=self.max_retries, initial_backoff=1.0, max_backoff=60.0
        )

    def _get_headers(self) -> dict[str, str]:
        """
        Get headers for API requests.

        Returns:
            Dict of headers
        """
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Client-Name": "onellm",
        }

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, list):
            return "\n".join(i.get("text", "") for i in content if i.get("type") == "text").strip()
        return "" if content is None else str(content)

    def _convert_messages_to_cohere(self, messages: list[Message]) -> list[dict[str, Any]]:
        """
        Convert OpenAI-style messages to Cohere format.

        Cohere's v2 API has the same roles as OpenAI, including "system" and "tool".

        Args:
            messages: OpenAI-style messages

        Returns:
            Cohere-style messages
        """
        cohere_messages: list[dict[str, Any]] = []

        for message in messages:
            data: dict[str, Any] = dict(message)
            role = data.get("role", "user")
            text = self._extract_text(data.get("content"))

            if role == "developer":
                role = "system"
            converted: dict[str, Any] = {"role": role, "content": text}
            content = data.get("content")
            if role == "user" and isinstance(content, list) and any(
                part.get("type") == "image_url" for part in content
            ):
                converted["content"] = [
                    part for part in content if part.get("type") in ("text", "image_url")
                ]
            elif role == "tool":
                converted["tool_call_id"] = data.get("tool_call_id")
            elif role == "assistant" and data.get("tool_calls"):
                converted = {
                    "role": role,
                    "tool_calls": [
                        {
                            "id": call.get("id"),
                            "type": "function",
                            "function": {
                                "name": call["function"].get("name"),
                                "arguments": call["function"].get("arguments") or "{}",
                            },
                        }
                        for call in data["tool_calls"]
                    ],
                }
                if text:
                    # Cohere's name for the text that comes with tool calls
                    converted["tool_plan"] = text
            elif not text:
                continue
            cohere_messages.append(converted)

        return cohere_messages

    async def _make_request(
        self,
        method: str,
        path: str,
        data: dict[str, Any] | None = None,
        stream: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any] | AsyncGenerator[dict[str, Any], None]:
        """
        Make a request to the Cohere API.

        Args:
            method: HTTP method
            path: API path
            data: Request data
            stream: Whether to stream the response
            timeout: Request timeout

        Returns:
            Response data or async generator for streaming
        """
        url = f"{self.api_base}/{path}"
        headers = self._get_headers()

        request_kwargs: dict[str, Any] = {
            "method": method,
            "url": url,
            "json": data,
            "headers": headers,
            "timeout": timeout or self.timeout,
        }

        client, pooled = await get_session_safe("cohere")
        if stream:
            # Stream lifecycle is owned by the generator; close the
            # ad-hoc client inside its ``finally``.
            return self._stream(client, pooled, request_kwargs)
        try:
            response = await client.request(**request_kwargs)
            if response.status_code not in (200, 201):
                # Tolerant read normalizes non-JSON error bodies into
                # the ``{"error": {"message": ...}}`` shape that
                # _handle_error_response expects.
                error_data = await self._read_response_body(response)
                self._handle_error_response(response.status_code, error_data)
            return response.json()
        except httpx.HTTPError as e:
            raise ServiceUnavailableError(
                f"Failed to connect to Cohere API: {str(e)}", provider="cohere"
            )
        finally:
            if not pooled:
                await client.aclose()

    async def _stream(
        self,
        client: httpx.AsyncClient,
        pooled: bool,
        request_kwargs: dict[str, Any],
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Open a streaming request and yield parsed Cohere chunks."""
        try:
            async with client.stream(**request_kwargs) as response:
                if response.status_code not in (200, 201):
                    error_data = await self._read_response_body(response)
                    self._handle_error_response(response.status_code, error_data)
                async for chunk in self._handle_streaming_response(response):
                    yield chunk
        except httpx.HTTPError as e:
            raise ServiceUnavailableError(
                f"Failed to connect to Cohere API: {str(e)}", provider="cohere"
            )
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
        """
        async for line in response.aiter_lines():
            # The v2 API sends server-sent events: "event: ..." and "data: {...}" lines
            line = line.strip().removeprefix("data:").strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def _handle_error_response(self, status_code: int, response_data: dict[str, Any]) -> None:
        """
        Handle an error response.

        Args:
            status_code: HTTP status code
            response_data: Error response data

        Raises:
            Appropriate error based on status code
        """
        # Cohere's native error shape is ``{"message": "..."}`` at the top
        # level, but non-JSON error bodies normalized by
        # ``Provider._read_response_body`` arrive wrapped as
        # ``{"error": {"message": <raw>}}``. Accept both so users still see
        # the upstream error text for HTML/plain-text WAF pages and gateway
        # timeouts instead of a generic "Unknown error" fallback.
        message = (
            response_data.get("message")
            or response_data.get("error", {}).get("message")
            or "Unknown error"
        )

        if status_code == 401:
            raise AuthenticationError(message, provider="cohere", status_code=status_code)
        elif status_code == 404:
            raise ResourceNotFoundError(message, provider="cohere", status_code=status_code)
        elif status_code == 429:
            raise RateLimitError(message, provider="cohere", status_code=status_code)
        elif status_code == 400:
            raise InvalidRequestError(message, provider="cohere", status_code=status_code)
        else:
            raise APIError(
                f"Cohere API error: {message} (status code: {status_code})",
                provider="cohere",
                status_code=status_code,
            )

    def _convert_cohere_to_openai_response(
        self, cohere_response: dict[str, Any], model: str
    ) -> ChatCompletionResponse:
        """
        Convert Cohere response to OpenAI format.

        Args:
            cohere_response: Response from Cohere API
            model: Model name

        Returns:
            OpenAI-compatible response
        """
        # Extract message content
        message = cohere_response.get("message", {})
        content = message.get("content", [])

        # Combine content blocks
        text = ""
        if isinstance(content, list):
            for block in content:
                if block.get("type") == "text":
                    text += block.get("text", "")
        elif isinstance(content, str):
            text = content

        openai_message: dict[str, Any] = {"role": "assistant", "content": text}
        tool_calls = message.get("tool_calls")
        if tool_calls:
            openai_message["content"] = text or message.get("tool_plan") or ""
            openai_message["tool_calls"] = tool_calls

        choice = Choice(
            message=openai_message,  # type: ignore[arg-type]
            finish_reason=_convert_finish_reason(cohere_response.get("finish_reason")),
            index=0,
        )

        # Get token usage
        usage = cohere_response.get("usage", {})
        usage_dict = {
            "prompt_tokens": usage.get("billed_units", {}).get("input_tokens", 0),
            "completion_tokens": usage.get("billed_units", {}).get("output_tokens", 0),
            "total_tokens": 0,
        }
        usage_dict["total_tokens"] = usage_dict["prompt_tokens"] + usage_dict["completion_tokens"]

        return ChatCompletionResponse(
            id=cohere_response.get("id", f"cohere-{int(time.time())}"),
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=[choice],
            usage=usage_dict,
            system_fingerprint=None,
        )

    async def create_chat_completion(
        self, messages: list[Message], model: str, stream: bool = False, **kwargs
    ) -> ChatCompletionResponse | AsyncGenerator[ChatCompletionChunk, None]:
        """
        Create a chat completion with Cohere.

        Args:
            messages: List of messages
            model: Model name
            stream: Whether to stream the response
            **kwargs: Additional parameters

        Returns:
            ChatCompletionResponse or async generator
        """
        # Build request data
        data: dict[str, Any] = {
            "model": model,
            "messages": self._convert_messages_to_cohere(messages),
        }

        # Only add stream parameter when streaming
        if stream:
            data["stream"] = True

        # Add optional parameters
        if "max_tokens" in kwargs:
            data["max_tokens"] = kwargs["max_tokens"]
        if "temperature" in kwargs:
            data["temperature"] = kwargs["temperature"]
        if "top_p" in kwargs:
            data["p"] = kwargs["top_p"]
        if "top_k" in kwargs:
            data["k"] = kwargs["top_k"]
        if "stop" in kwargs:
            data["stop_sequences"] = (
                kwargs["stop"] if isinstance(kwargs["stop"], list) else [kwargs["stop"]]
            )

        functions = [t["function"] for t in kwargs.get("tools") or [] if t.get("function")]
        if functions:
            data["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": function.get("name"),
                        "description": function.get("description") or "",
                        "parameters": function.get("parameters")
                        or {"type": "object", "properties": {}},
                    },
                }
                for function in functions
            ]
            # Cohere picks freely by default, and cannot be made to use one given tool
            if kwargs.get("tool_choice") in ("required", "none"):
                data["tool_choice"] = kwargs["tool_choice"].upper()

        # Make request
        if stream:
            # Handle streaming
            async def stream_generator():
                chunk_id = f"cohere-{int(time.time())}"
                created = int(time.time())

                def make_chunk(
                    content: str | None = None,
                    tool_call: dict[str, Any] | None = None,
                    finish_reason: str | None = None,
                ) -> ChatCompletionChunk:
                    delta = ChoiceDelta(
                        content=content, tool_calls=[tool_call] if tool_call else None
                    )
                    return ChatCompletionChunk(
                        id=chunk_id,
                        object="chat.completion.chunk",
                        created=created,
                        model=model,
                        choices=[StreamingChoice(delta=delta, finish_reason=finish_reason)],
                        system_fingerprint=None,
                    )

                async for chunk in await self._make_request(
                    method="POST",
                    path="chat",
                    data=data,
                    stream=True,
                ):
                    event_type = chunk.get("type")
                    delta = chunk.get("delta") or {}
                    message = delta.get("message") or {}

                    if event_type == "content-delta":
                        text = (message.get("content") or {}).get("text")
                        if text:
                            yield make_chunk(content=text)
                    elif event_type == "tool-plan-delta":
                        if message.get("tool_plan"):
                            yield make_chunk(content=message["tool_plan"])
                    elif event_type in ("tool-call-start", "tool-call-delta"):
                        tool_call = message.get("tool_calls")
                        if tool_call:
                            yield make_chunk(
                                tool_call={"index": chunk.get("index", 0), **tool_call}
                            )
                    elif event_type == "message-end":
                        yield make_chunk(
                            finish_reason=_convert_finish_reason(delta.get("finish_reason"))
                        )

            return stream_generator()
        else:
            # Non-streaming request
            response = await self._make_request(
                method="POST",
                path="chat",
                data=data,
            )

            return self._convert_cohere_to_openai_response(response, model)

    async def create_completion(
        self, prompt: str, model: str, stream: bool = False, **kwargs
    ) -> CompletionResponse | AsyncGenerator[Any, None]:
        """
        Create a text completion.

        Args:
            prompt: Text prompt
            model: Model name
            stream: Whether to stream
            **kwargs: Additional parameters

        Returns:
            CompletionResponse or generator
        """
        # Convert to chat format
        messages = [{"role": "user", "content": prompt}]

        # Use chat completion
        if stream:

            async def completion_generator():
                async for chunk in await self.create_chat_completion(
                    messages, model, stream=True, **kwargs
                ):
                    # Convert chat chunk to completion format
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
            chat_response = await self.create_chat_completion(
                messages, model, stream=False, **kwargs
            )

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
                system_fingerprint=None,
            )

    async def create_embedding(
        self, input: str | list[str], model: str, **kwargs
    ) -> EmbeddingResponse:
        """
        Create embeddings.

        Args:
            input: Text or list of texts
            model: Model name
            **kwargs: Additional parameters

        Returns:
            EmbeddingResponse
        """
        # Ensure input is a list
        texts = [input] if isinstance(input, str) else input

        # Build request data
        data = {
            "model": model,
            "texts": texts,
            "input_type": kwargs.get("input_type", "search_document"),
            "embedding_types": ["float"],
        }

        # Make request
        response = await self._make_request(
            method="POST",
            path="embed",
            data=data,
        )

        # Extract embeddings
        embeddings_data = response.get("embeddings", {})
        float_embeddings = embeddings_data.get("float", [])

        embeddings = []
        for i, embedding in enumerate(float_embeddings):
            embedding_obj = EmbeddingData(
                object="embedding",
                embedding=embedding,
                index=i,
            )
            embeddings.append(embedding_obj)

        # Get token usage
        meta = response.get("meta", {})
        usage = meta.get("billed_units", {})

        return EmbeddingResponse(
            object="list",
            data=embeddings,
            model=model,
            usage={
                "prompt_tokens": usage.get("input_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0),
            },
        )

    async def upload_file(self, file: Any, purpose: str, **kwargs) -> FileObject:
        """
        Upload a file.

        Note: Cohere doesn't support file uploads.

        Args:
            file: File to upload
            purpose: Purpose of the file
            **kwargs: Additional parameters

        Returns:
            FileObject

        Raises:
            InvalidRequestError: Not supported
        """
        raise InvalidRequestError(
            "File upload is not supported by Cohere. " "Use text content directly in messages.",
            provider="cohere",
        )

    async def download_file(self, file_id: str, **kwargs) -> bytes:
        """
        Download a file.

        Args:
            file_id: ID of the file
            **kwargs: Additional parameters

        Returns:
            File bytes

        Raises:
            InvalidRequestError: Not supported
        """
        raise InvalidRequestError("File download is not supported by Cohere.", provider="cohere")


# Register the provider
register_provider("cohere", CohereProvider)
