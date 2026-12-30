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
Configuration system for OneLLM.

This module handles configuration from environment variables and runtime settings.
It provides a centralized way to manage API keys, endpoints, and other settings
for various LLM providers.
"""

import copy
import os
from typing import Any

# Default configuration
DEFAULT_CONFIG = {
    "providers": {
        "openai": {
            "api_key": None,
            "api_base": "https://api.openai.com/v1",
            "organization_id": None,
            "timeout": 60,
            "max_retries": 3,
        },
        "anthropic": {
            "api_key": None,
            "api_base": "https://api.anthropic.com/v1",
            "timeout": 60,
            "max_retries": 3,
        },
        "minimax": {
            "api_key": None,
            "api_base": "https://api.minimax.io/anthropic/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "mistral": {
            "api_key": None,
            "api_base": "https://api.mistral.ai/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "groq": {
            "api_key": None,
            "api_base": "https://api.groq.com/openai/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "glm": {
            "api_key": None,
            "api_base": "https://api.z.ai/api/paas/v4",
            "timeout": 60,
            "max_retries": 3,
        },
        "xai": {
            "api_key": None,
            "api_base": "https://api.x.ai/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "openrouter": {
            "api_key": None,
            "api_base": "https://openrouter.ai/api/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "together": {
            "api_key": None,
            "api_base": "https://api.together.xyz/v1",
            "timeout": 60,
            "max_retries": 3,
        },
        "fireworks": {
            "api_key": None,
            "api_base": "https://api.fireworks.ai/inference/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "perplexity": {
            "api_key": None,
            "api_base": "https://api.perplexity.ai",
            "timeout": 30,
            "max_retries": 3,
        },
        "deepseek": {
            "api_key": None,
            "api_base": "https://api.deepseek.com/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "moonshot": {
            "api_key": None,
            "api_base": "https://api.moonshot.ai/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "google": {
            "api_key": None,
            "api_base": "https://generativelanguage.googleapis.com/v1beta",
            "timeout": 30,
            "max_retries": 3,
        },
        "cohere": {
            "api_key": None,
            "api_base": "https://api.cohere.com/v2",
            "timeout": 60,
            "max_retries": 3,
        },
        "vertexai": {
            "service_account_json": None,
            "project_id": None,
            "location": "us-central1",
            "timeout": 60,
            "max_retries": 3,
        },
        "azure": {
            "azure_config_path": None,
            "timeout": 60,
            "max_retries": 3,
            "api_version": "2024-12-01-preview",
        },
        "bedrock": {
            "profile": None,
            "region": "us-east-1",
            "timeout": 60,
            "max_retries": 3,
        },
        "ollama": {
            "api_key": None,  # Not used, but kept for consistency
            "api_base": "http://localhost:11434/v1",
            "timeout": 120,  # Longer timeout for local model inference
            "max_retries": 3,
            "auto_pull": False,  # Whether to auto-pull missing models
        },
        "llama_cpp": {
            "model_dir": None,  # Defaults to ~/llama_models or LLAMA_CPP_MODEL_DIR
            "n_ctx": 2048,  # Context window
            "n_gpu_layers": 0,  # GPU layers (0 = CPU only)
            "n_threads": None,  # Auto-detect CPU cores
            "temperature": 0.7,  # Default temperature
            "timeout": 300,  # 5 minutes for model loading
        },
        "anyscale": {
            "api_key": None,
            "api_base": "https://api.endpoints.anyscale.com/v1",
            "timeout": 60,
            "max_retries": 3,
        },
        "cerebras": {
            "api_key": None,
            "api_base": "https://api.cerebras.ai/v1",
            "timeout": 30,
            "max_retries": 3,
        },
        "tinker": {
            "api_key": None,
            "api_base": "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
            "timeout": 120,  # large models and freshly saved checkpoints can be slow to sample
            "max_retries": 3,
        },
        # Other providers will be added in future phases
    },
    "logging": {
        "level": "INFO",
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    },
}

# Global configuration dictionary that will be populated with settings
config = copy.deepcopy(DEFAULT_CONFIG)

# Monotonic counter bumped whenever provider config changes through the
# public API (set_api_key, update_provider_config, _load_env_vars). Used
# by the provider registry to invalidate cached provider instances.
_config_version = 0


def _bump_config_version() -> None:
    global _config_version
    _config_version += 1


def config_version() -> int:
    """Return the current configuration version.

    Increments whenever provider configuration changes through the public
    API. Callers can compare versions to detect config changes cheaply.
    """
    return _config_version


# Environment variables prefixes
ENV_PREFIX = "ONELLM_"  # Prefix for OneLLM specific environment variables
PROVIDER_API_KEY_ENV_MAP = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    # MINMAX_API_KEY was a typo in earlier releases; it still works.
    "minimax": ("MINIMAX_API_KEY", "MINMAX_API_KEY"),
    "mistral": "MISTRAL_API_KEY",
    "groq": "GROQ_API_KEY",
    "glm": ("GLM_API_KEY", "ZAI_API_KEY"),
    "xai": "XAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "together": "TOGETHER_API_KEY",
    "fireworks": "FIREWORKS_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "google": "GOOGLE_API_KEY",
    "cohere": "COHERE_API_KEY",
    "anyscale": "ANYSCALE_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "tinker": "TINKER_API_KEY",
}


def _cast_env_value(raw: str, current: Any) -> Any:
    """Cast an environment variable string to match the type of the current config value.

    When current is None the type is unknown, so we attempt int -> float -> bool
    inference before falling back to the raw string.
    """
    if isinstance(current, bool):
        return raw.lower() in ("1", "true", "yes")
    if isinstance(current, int):
        try:
            return int(raw)
        except ValueError:
            return raw
    if isinstance(current, float):
        try:
            return float(raw)
        except ValueError:
            return raw
    if current is not None:
        return raw
    # current is None — try to infer a sensible type
    if raw.lower() in ("true", "false", "yes", "no"):
        return raw.lower() in ("true", "yes")
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _load_env_vars() -> None:
    """
    Load configuration from environment variables.

    This function checks for two types of environment variables:
    1. Variables with ONELLM_ prefix for general configuration
    2. Provider-specific API keys using their standard environment variable names

    Environment variables with double underscores (__) are treated as nested configuration.
    Example: ONELLM_PROVIDERS__OPENAI__TIMEOUT would set config["providers"]["openai"]["timeout"].
    """
    # General configuration
    for key in os.environ:
        if key.startswith(ENV_PREFIX):
            # Extract the config key by removing the prefix
            config_key = key[len(ENV_PREFIX) :].lower()

            # Handle nested configuration with double underscores
            segments = config_key.split("__")
            target = config
            for seg in segments[:-1]:
                if isinstance(target, dict) and seg in target:
                    target = target[seg]
                else:
                    target = None
                    break

            if target is not None and isinstance(target, dict) and segments[-1] in target:
                raw = os.environ[key]
                current = target[segments[-1]]
                target[segments[-1]] = _cast_env_value(raw, current)

    # Provider API keys (support both prefixed and provider-standard environment variables)
    # This allows users to use either OPENAI_API_KEY or ONELLM_PROVIDERS__OPENAI__API_KEY
    for provider, env_vars in PROVIDER_API_KEY_ENV_MAP.items():
        if isinstance(env_vars, str):
            env_vars = (env_vars,)

        for env_var in env_vars:
            if env_var in os.environ and provider in config["providers"]:
                config["providers"][provider]["api_key"] = os.environ[env_var]
                break

    # Special handling for Vertex AI service account JSON file
    if "GOOGLE_APPLICATION_CREDENTIALS" in os.environ and "vertexai" in config["providers"]:
        config["providers"]["vertexai"]["service_account_json"] = os.environ[
            "GOOGLE_APPLICATION_CREDENTIALS"
        ]

    _bump_config_version()


def _update_nested_dict(d: dict[str, Any], u: dict[str, Any]) -> dict[str, Any]:
    """
    Update a nested dictionary with values from another dictionary.

    This is a recursive function that merges nested dictionaries rather than
    replacing them entirely. It's used to update configuration while preserving
    the structure.

    Args:
        d: The target dictionary to update
        u: The source dictionary with new values

    Returns:
        The updated dictionary with merged values
    """
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            _update_nested_dict(d[k], v)
        else:
            d[k] = v
    return d


# Load configuration from environment variables on module import
_load_env_vars()


# Public API for configuration
def get_api_key(provider: str) -> str | None:
    """
    Get the API key for the specified provider.

    Args:
        provider: The provider name (e.g., "openai", "anthropic")

    Returns:
        The API key as a string if found, None otherwise
    """
    if provider in config["providers"]:
        return config["providers"][provider].get("api_key")
    return None


def set_api_key(api_key: str, provider: str) -> None:
    """
    Set the API key for the specified provider.

    This function updates both the config dictionary and creates a global
    variable for convenient access to the API key.

    Args:
        api_key: The API key to set
        provider: The provider to set the key for (e.g., "openai", "anthropic")
    """
    if provider in config["providers"]:
        config["providers"][provider]["api_key"] = api_key
        # Set global variable for convenience and backward compatibility
        globals()[f"{provider}_api_key"] = api_key
        _bump_config_version()


def get_provider_config(provider: str) -> dict[str, Any]:
    """
    Get the configuration for the specified provider.

    Args:
        provider: The provider name (e.g., "openai", "anthropic")

    Returns:
        A dictionary containing the provider's configuration settings,
        or an empty dictionary if the provider is not found

    Note:
        Returns a deep copy: providers merge per-call kwargs into the
        returned dict (including nested values), which must not leak into
        the global configuration. Use set_api_key() or
        update_provider_config() to change global config.
    """
    if provider in config["providers"]:
        return copy.deepcopy(config["providers"][provider])
    return {}


def update_provider_config(provider: str, **kwargs) -> None:
    """
    Update the configuration for the specified provider.

    Args:
        provider: The provider name to update (e.g., "openai", "anthropic")
        **kwargs: Key-value pairs of configuration settings to update
    """
    if provider in config["providers"]:
        config["providers"][provider].update(kwargs)
        _bump_config_version()


# Initialize global variables for all providers for easy access
# This creates variables like openai_api_key, anthropic_api_key, etc.
for provider in config["providers"]:
    # Skip providers that don't use API keys
    if provider == "vertexai":
        continue
    globals()[f"{provider}_api_key"] = get_api_key(provider)
