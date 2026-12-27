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
Cerebras provider implementation for OneLLM.

Cerebras Inference serves open-weight models on wafer-scale hardware through an
OpenAI-compatible API. Shared Inference takes Cerebras model IDs (for example
``cerebras/gpt-oss-120b`` or ``cerebras/qwen-3.8-27b``); Dedicated Inference
takes the endpoint ID assigned to your organization in the same position.

For more information, see: https://inference-docs.cerebras.ai/resources/openai
"""

from ..errors import InvalidRequestError
from ..models import EmbeddingResponse
from ..types import Message
from .base import register_provider
from .openai_compatible import OpenAICompatibleProvider, require_inline_images


class CerebrasProvider(OpenAICompatibleProvider):
    """Cerebras Inference provider implementation."""

    # Provider configuration
    provider_name = "cerebras"
    default_api_base = "https://api.cerebras.ai/v1"
    requires_special_headers = False

    # Cerebras /completions documents max_tokens only
    completions_max_tokens_param = "max_tokens"

    # Set capability flags
    json_mode_support = True  # json_object and json_schema response formats

    # Multi-modal capabilities (model-dependent)
    vision_support = True  # qwen-3.8-27b and some Dedicated models, base64 only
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
        # Cerebras serves no OpenAI reasoning models; gpt-oss accepts temperature.
        return False

    def _process_messages_for_vision(self, messages: list[Message], model: str) -> list[Message]:
        return require_inline_images(messages, self.provider_name)

    async def create_embedding(
        self, input: str | list[str], model: str, **kwargs
    ) -> EmbeddingResponse:
        """Cerebras has no embeddings endpoint."""
        raise InvalidRequestError(
            "Cerebras does not provide embedding models. "
            "Use a different provider like OpenAI or local/ for embeddings.",
            provider=self.provider_name,
        )


# Register the Cerebras provider
register_provider("cerebras", CerebrasProvider)
