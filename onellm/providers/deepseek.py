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
DeepSeek provider implementation for OneLLM.

DeepSeek is a Chinese AI company providing competitive language models with
OpenAI-compatible APIs, known for their cost-effective pricing and strong
performance on coding tasks.
"""

from collections.abc import AsyncGenerator

from ..models import ChatCompletionChunk, ChatCompletionResponse
from ..types import Message
from .base import register_provider
from .openai_compatible import OpenAICompatibleProvider


class DeepSeekProvider(OpenAICompatibleProvider):
    """DeepSeek provider implementation."""

    # Provider configuration
    provider_name = "deepseek"
    default_api_base = "https://api.deepseek.com/v1"
    chat_max_tokens_param = "max_tokens"  # The only name in the API reference

    # Set capability flags
    json_mode_support = True

    # Multi-modal capabilities
    vision_support = True          # deepseek-flash supports images
    audio_input_support = False    # No audio support
    video_input_support = False    # No video support

    # Streaming capabilities
    streaming_support = True       # All models support streaming
    token_by_token_support = True  # Provides token-by-token streaming

    # Realtime capabilities
    realtime_support = False       # No realtime API

    # Additional capabilities
    function_calling_support = True  # Supports function calling

    async def create_chat_completion(
        self, messages: list[Message], model: str, stream: bool = False, **kwargs
    ) -> ChatCompletionResponse | AsyncGenerator[ChatCompletionChunk, None]:
        """
        Create a chat completion with DeepSeek.

        In thinking mode, which is the default, DeepSeek rejects requests with tools
        unless every earlier assistant message still has its ``reasoning_content``.
        When it is missing, this request runs without thinking instead of failing.
        """
        if (
            kwargs.get("tools")
            and "thinking" not in kwargs
            and "reasoning_effort" not in kwargs
            and any(
                message.get("role") == "assistant" and not message.get("reasoning_content")
                for message in messages
            )
        ):
            kwargs["thinking"] = {"type": "disabled"}

        return await super().create_chat_completion(messages, model, stream=stream, **kwargs)


# Register the DeepSeek provider
register_provider("deepseek", DeepSeekProvider)
