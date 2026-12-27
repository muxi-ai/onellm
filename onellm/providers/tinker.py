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
Thinking Machines Tinker provider implementation for OneLLM.

Tinker serves Thinking Machines' Inkling models, other open-weight models, and
checkpoints you fine-tuned on Tinker through an OpenAI-compatible API. Whatever
follows ``tinker/`` is sent unchanged as the model ID:

- Base model: ``tinker/thinkingmachines/Inkling-2-Small``
- Your checkpoint: ``tinker/tinker://<run-id>/sampler_weights/000080``
- Checkpoint with another context length:
  ``tinker/thinkingmachines/Inkling-2-Small:peft:262144;tinker://<run-id>/sampler_weights/000080``

The default base URL is Tinker's sampling endpoint. Production inference uses a
separate endpoint (``https://inference.thinkingmachines.dev/prod/oai/api/v1``)
and model IDs ending in ``:inference``; point ``api_base`` at it to use it.

For more information, see:
https://tinker-docs.thinkingmachines.ai/inference/openai/overview/
"""

from collections.abc import AsyncGenerator
from typing import Any

import httpx

from ..errors import APIError, InvalidRequestError
from ..models import EmbeddingResponse
from ..types import Message
from .base import register_provider
from .openai_compatible import OpenAICompatibleProvider, require_inline_images


class TinkerProvider(OpenAICompatibleProvider):
    """Thinking Machines Tinker provider implementation."""

    # Provider configuration
    provider_name = "tinker"
    default_api_base = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
    requires_special_headers = False

    # Tinker /completions reads max_tokens; it silently ignores unknown fields,
    # so sending max_completion_tokens there would drop the limit.
    completions_max_tokens_param = "max_tokens"

    # The server ignores response_format, so JSON mode falls back to the
    # system-prompt instruction OneLLM adds for providers without it.
    json_mode_support = False

    # Multi-modal capabilities
    vision_support = True  # Inkling models only, base64 data URIs only
    audio_input_support = False
    video_input_support = False

    # Streaming capabilities
    streaming_support = True
    token_by_token_support = True

    # Realtime capabilities
    realtime_support = False

    # Additional capabilities
    function_calling_support = True

    def _should_drop_temperature(self, model: str) -> bool:
        # Tinker IDs are "<org>/<model>", so "openai/gpt-oss-..." would match the
        # o-series check even though gpt-oss accepts temperature.
        return False

    def _process_messages_for_vision(self, messages: list[Message], model: str) -> list[Message]:
        return require_inline_images(messages, self.provider_name)

    async def _handle_streaming_response(
        self, response: httpx.Response
    ) -> AsyncGenerator[dict[str, Any], None]:
        # A failure after the stream starts arrives as a 200 response whose
        # last event is {"error": {...}}; without this check it would be
        # dropped as a chunk with no choices and the stream would just end.
        async for chunk in super()._handle_streaming_response(response):
            if isinstance(chunk, dict) and "error" in chunk and not chunk.get("choices"):
                error = chunk["error"]
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise APIError(
                    f"Tinker stream failed: {message or 'unknown error'}",
                    provider=self.provider_name,
                    error_data=chunk,
                )
            yield chunk

    async def create_embedding(
        self, input: str | list[str], model: str, **kwargs
    ) -> EmbeddingResponse:
        """Tinker has no embeddings endpoint."""
        raise InvalidRequestError(
            "Tinker does not provide embedding models. "
            "Use a different provider like OpenAI or local/ for embeddings.",
            provider=self.provider_name,
        )


# Register the Tinker provider
register_provider("tinker", TinkerProvider)
