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
Base provider interface for OneLLM.

This module defines the abstract base class that all provider
implementations must follow, as well as utility functions for
working with providers.
"""

import importlib
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from ..config import config_version
from ..models import (
    ChatCompletionChunk,
    ChatCompletionResponse,
    CompletionResponse,
    EmbeddingResponse,
    FileObject,
)
from ..types import Message
from ..utils.fallback import FallbackConfig


def parse_model_name(model: str) -> tuple[str, str]:
    """
    Parse a model name with a provider prefix.

    Args:
        model: Model name with provider prefix (e.g., 'openai/gpt-4')

    Returns:
        Tuple of (provider, model_name)

    Raises:
        ValueError: If no provider prefix is found
    """
    # Check if the model name contains a provider prefix (separated by '/')
    if "/" in model:
        # Split the model name into provider and model components
        provider, model_name = model.split("/", 1)
        return provider, model_name
    else:
        # Raise an error if the model name doesn't follow the expected format
        raise ValueError(
            f"Model name '{model}' does not contain a provider prefix. "
            f"Use format 'provider/model-name' (e.g., 'openai/gpt-4')."
        )


def parse_tool_arguments(arguments: Any) -> dict[str, Any]:
    """
    Parse the JSON arguments of a tool call for APIs that take an object.

    Models sometimes write invalid JSON. The call is already in the history by
    then, so an empty object is better than failing every later request.
    """
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class Provider(ABC):
    """
    Base class for all LLM providers.

    This abstract class defines the interface that all provider implementations
    must implement. It includes capability flags that indicate what features
    each provider supports, and abstract methods for core LLM operations.
    """

    # Provider capability flags
    json_mode_support = False  # Whether the provider supports JSON mode output

    # Multi-modal capabilities
    vision_support = False  # Image input support
    audio_input_support = False  # Audio input support
    video_input_support = False  # Video input support

    # Streaming capabilities
    streaming_support = False  # Basic streaming support
    token_by_token_support = False  # Granular streaming

    # Realtime capabilities
    realtime_support = False  # Realtime API support

    @classmethod
    def get_provider_name(cls) -> str:
        """
        Get the name of the provider.

        Returns:
            The provider name in lowercase, derived from the class name.
        """
        # Extract provider name from class name by removing "Provider" suffix
        return cls.__name__.replace("Provider", "").lower()

    async def _read_response_body(self, response: httpx.Response) -> dict[str, Any]:
        """Read a response body tolerantly, always returning a dict.

        Happy-path responses from upstream APIs are JSON, but error
        responses frequently arrive with ``text/plain`` or ``text/html``
        bodies - reverse proxies, WAF rate-limit pages, auth failures
        that return plain text, gateway timeouts, etc. We parse the body
        as JSON if possible and fall back to
        ``{"error": {"message": <raw-text>}}`` otherwise so that each
        provider's ``_handle_error_response`` has a usable shape.
        Non-object JSON (e.g. a bare array from a misbehaving proxy) is
        wrapped the same way so the ``data.get("error", ...)`` lookup
        downstream still works.

        Streamed responses (those entered via ``client.stream()``) need
        an explicit :meth:`~httpx.Response.aread` first; this helper
        triggers the read implicitly via the ``.text`` property, which
        handles both buffered and streamed bodies after read.
        """
        try:
            # Force the body to be read; cheap on already-buffered
            # responses and required for ones still in streaming mode
            # before we touch ``.text``.
            await response.aread()
            raw = response.text
        except Exception:  # pragma: no cover - defensive against decode errors
            raw = ""

        if not raw:
            return {}

        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return {"error": {"message": raw}}

        if not isinstance(data, dict):
            return {"error": {"message": str(data)}}
        return data

    @abstractmethod
    async def create_chat_completion(
        self, messages: list[Message], model: str, stream: bool = False, **kwargs
    ) -> ChatCompletionResponse | AsyncGenerator[ChatCompletionChunk, None]:
        """
        Create a chat completion.

        Args:
            messages: List of messages in the conversation
            model: Model name without provider prefix
            stream: Whether to stream the response
            **kwargs: Additional model parameters

        Returns:
            ChatCompletionResponse or a generator yielding ChatCompletionChunk objects
        """
        pass

    @abstractmethod
    async def create_completion(
        self, prompt: str, model: str, stream: bool = False, **kwargs
    ) -> CompletionResponse | AsyncGenerator[Any, None]:
        """
        Create a text completion.

        Args:
            prompt: Text prompt to complete
            model: Model name without provider prefix
            stream: Whether to stream the response
            **kwargs: Additional model parameters

        Returns:
            CompletionResponse or a generator yielding completion chunks
        """
        pass

    @abstractmethod
    async def create_embedding(
        self, input: str | list[str], model: str, **kwargs
    ) -> EmbeddingResponse:
        """
        Create embeddings for the provided input.

        Args:
            input: Text or list of texts to embed
            model: Model name without provider prefix
            **kwargs: Additional model parameters

        Returns:
            EmbeddingResponse containing the generated embeddings
        """
        pass

    @abstractmethod
    async def upload_file(self, file: Any, purpose: str, **kwargs) -> FileObject:
        """
        Upload a file to the provider.

        Args:
            file: File to upload (path, bytes, or file-like object)
            purpose: Purpose of the file
            **kwargs: Additional parameters

        Returns:
            FileObject representing the uploaded file
        """
        pass

    @abstractmethod
    async def download_file(self, file_id: str, **kwargs) -> bytes:
        """
        Download a file from the provider.

        Args:
            file_id: ID of the file to download
            **kwargs: Additional parameters

        Returns:
            Bytes content of the file
        """
        pass


# Registry of provider classes - stores mapping of provider names to their implementation classes
_PROVIDER_REGISTRY: dict[str, type[Provider]] = {}

# Built-in providers are loaded lazily: mapping of provider name to
# "module:ClassName". The module is only imported the first time the
# provider is requested via get_provider(), keeping `import onellm` fast
# and avoiding optional dependencies for providers that are never used.
_LAZY_PROVIDER_SPECS: dict[str, str] = {
    "anthropic": "onellm.providers.anthropic:AnthropicProvider",
    "anyscale": "onellm.providers.anyscale:AnyscaleProvider",
    "azure": "onellm.providers.azure:AzureProvider",
    "bedrock": "onellm.providers.bedrock:BedrockProvider",
    "cerebras": "onellm.providers.cerebras:CerebrasProvider",
    "cohere": "onellm.providers.cohere:CohereProvider",
    "deepseek": "onellm.providers.deepseek:DeepSeekProvider",
    "fireworks": "onellm.providers.fireworks:FireworksProvider",
    "glm": "onellm.providers.glm:GLMProvider",
    "google": "onellm.providers.google:GoogleProvider",
    "groq": "onellm.providers.groq:GroqProvider",
    "llama_cpp": "onellm.providers.llama_cpp:LlamaCppProvider",
    "local": "onellm.providers.local:LocalProvider",
    "minimax": "onellm.providers.minimax:MinimaxProvider",
    "mistral": "onellm.providers.mistral:MistralProvider",
    "moonshot": "onellm.providers.moonshot:MoonshotProvider",
    "ollama": "onellm.providers.ollama:OllamaProvider",
    "openai": "onellm.providers.openai:OpenAIProvider",
    "openrouter": "onellm.providers.openrouter:OpenRouterProvider",
    "perplexity": "onellm.providers.perplexity:PerplexityProvider",
    "tinker": "onellm.providers.tinker:TinkerProvider",
    "together": "onellm.providers.together:TogetherProvider",
    "vercel": "onellm.providers.vercel:VercelProvider",
    "vertexai": "onellm.providers.vertexai:VertexAIProvider",
    "xai": "onellm.providers.xai:XAIProvider",
}


def _load_lazy_provider(provider_name: str) -> type[Provider] | None:
    """
    Import and register a built-in provider on first use.

    Returns the provider class, or None if the name has no lazy spec.

    Raises:
        ImportError: If the provider module has a missing optional dependency.
    """
    spec = _LAZY_PROVIDER_SPECS.get(provider_name)
    if spec is None:
        return None

    module_path, class_name = spec.split(":")
    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise ImportError(
            f"Provider '{provider_name}' requires an optional dependency "
            f"that is not installed: {e}"
        ) from e

    provider_class = getattr(module, class_name)
    # Cache in the registry so subsequent lookups skip the import machinery
    _PROVIDER_REGISTRY[provider_name] = provider_class
    return provider_class


# Cache of default (no-kwargs) provider instances: name -> (config_version,
# instance). Provider construction re-reads config and rebuilds retry state
# on every call, so the default instance is memoized and invalidated when
# the configuration version changes (set_api_key, update_provider_config).
_PROVIDER_INSTANCE_CACHE: dict[str, tuple[int, Provider]] = {}


def clear_provider_cache() -> None:
    """Clear all cached provider instances.

    Providers created via get_provider() with no arguments are cached and
    reused. The cache invalidates automatically when configuration changes
    through set_api_key()/update_provider_config(); call this if you mutate
    provider configuration by other means.
    """
    _PROVIDER_INSTANCE_CACHE.clear()


def register_provider(provider_name: str, provider_class: type[Provider]) -> None:
    """
    Register a provider class.

    This function adds a provider implementation to the registry, making it
    available for use throughout the library.

    Args:
        provider_name: Name of the provider (lowercase)
        provider_class: Provider class to register
    """
    # Add the provider class to the registry with the given name as the key
    _PROVIDER_REGISTRY[provider_name] = provider_class
    # Drop any cached instance built from a previously registered class
    _PROVIDER_INSTANCE_CACHE.pop(provider_name, None)


def get_provider(provider_name: str, **kwargs) -> Provider:
    """
    Get a provider instance by name.

    This function instantiates a provider class from the registry based on the
    provided name.

    Args:
        provider_name: Name of the provider (lowercase)
        **kwargs: Additional parameters to pass to the provider constructor

    Returns:
        Provider instance

    Raises:
        ValueError: If the provider is not supported
        ImportError: If the provider's optional dependency is not installed
    """
    # Default instances (no constructor overrides) are memoized; the cache
    # entry is keyed to the config version so set_api_key() and
    # update_provider_config() transparently produce a fresh instance
    if not kwargs:
        version = config_version()
        cached = _PROVIDER_INSTANCE_CACHE.get(provider_name)
        if cached is not None and cached[0] == version:
            return cached[1]

    # Look up the provider class in the registry, importing built-in
    # providers lazily on first use
    provider_class = _PROVIDER_REGISTRY.get(provider_name)
    if provider_class is None:
        provider_class = _load_lazy_provider(provider_name)
    if provider_class is None:
        # If provider not found, generate a helpful error message with available options
        supported = ", ".join(sorted(set(_PROVIDER_REGISTRY) | set(_LAZY_PROVIDER_SPECS)))
        raise ValueError(
            f"Provider '{provider_name}' is not supported. " f"Supported providers: {supported}"
        )

    # Instantiate the provider class with the provided kwargs
    provider = provider_class(**kwargs)
    if not kwargs:
        _PROVIDER_INSTANCE_CACHE[provider_name] = (version, provider)
    return provider


def list_providers() -> list[str]:
    """
    Get a list of registered provider names.

    Returns:
        List of provider names available in the registry
    """
    # Include built-in providers that haven't been imported yet
    return sorted(set(_PROVIDER_REGISTRY) | set(_LAZY_PROVIDER_SPECS))


def get_provider_with_fallbacks(
    primary_model: str,
    fallback_models: list[str] | None = None,
    fallback_config: FallbackConfig | None = None,
) -> tuple[Provider, str]:
    """
    Get a provider with fallback support.

    This function creates either a standard provider or a fallback provider
    that can try multiple models in sequence if the primary model fails.

    Args:
        primary_model: Primary model to use (in 'provider/model' format)
        fallback_models: Optional list of fallback models (in 'provider/model' format)
        fallback_config: Optional configuration for fallback behavior

    Returns:
        Tuple of (provider, model_name)
    """
    # Parse primary model name to extract provider and model
    provider_name, model_name = parse_model_name(primary_model)

    # If no fallbacks specified, just return the normal provider
    if not fallback_models:
        return get_provider(provider_name), model_name

    # Import here to avoid circular imports
    from .fallback import FallbackProviderProxy

    # Create a fallback provider with all models (primary + fallbacks)
    all_models = [primary_model] + fallback_models
    return FallbackProviderProxy(all_models, fallback_config), model_name
