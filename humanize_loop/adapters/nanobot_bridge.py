"""Bridge between nanobot's LLMProvider system and RLCR controller.

This module provides helper functions to create nanobot providers
from simple config strings, making it easy for the CLI to set up
any supported backend.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class ProviderConfig:
    """Simplified provider configuration for RLCR loop."""
    model: str                      # e.g., "gpt-5.5", "claude-sonnet-4.6", "copilot/gpt-4.1"
    api_key: Optional[str] = None   # Override; otherwise from env
    api_base: Optional[str] = None  # For generic/local providers
    effort: str = "high"            # Reasoning effort
    temperature: float = 0.3


def create_provider(config: ProviderConfig):
    """Create a nanobot LLMProvider from config.
    
    Leverages nanobot's full provider registry (20+ providers)
    including Codex, Claude, Copilot, vLLM, Ollama, etc.
    
    Falls back to a lightweight OpenAI-compat client if nanobot
    is not installed.
    """
    try:
        return _create_via_nanobot(config)
    except ImportError:
        return _create_fallback(config)


def _create_via_nanobot(config: ProviderConfig):
    """Use nanobot's provider factory."""
    from nanobot.providers.registry import find_by_name, PROVIDERS
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider
    from nanobot.providers.base import LLMProvider

    model = config.model

    # Check if it's a known provider prefix
    if "/" in model:
        provider_name, actual_model = model.split("/", 1)
    else:
        provider_name = None
        actual_model = model

    # Route to specific provider
    if model.startswith("gpt-") or model.startswith("o"):
        # OpenAI / Codex
        try:
            from nanobot.providers.openai_codex_provider import OpenAICodexProvider
            return OpenAICodexProvider(default_model=model)
        except Exception:
            pass

    if "claude" in model or "sonnet" in model or "opus" in model or "haiku" in model:
        from nanobot.providers.anthropic_provider import AnthropicProvider
        return AnthropicProvider(
            api_key=config.api_key,
            default_model=actual_model,
        )

    if "copilot" in (provider_name or ""):
        from nanobot.providers.github_copilot_provider import GitHubCopilotProvider
        return GitHubCopilotProvider(default_model=actual_model)

    # Default: OpenAI-compatible (covers vLLM, SGLang, Ollama, etc.)
    return OpenAICompatProvider(
        api_key=config.api_key or "not-needed",
        api_base=config.api_base or "http://localhost:8000/v1",
        default_model=actual_model,
    )


def _create_fallback(config: ProviderConfig):
    """Lightweight fallback without nanobot dependency."""
    return FallbackProvider(config)


class FallbackProvider:
    """Minimal OpenAI-compatible provider for when nanobot is not installed."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        self._model = config.model

    async def chat(self, messages: list[dict[str, Any]], **kwargs) -> dict:
        """Simple chat completion call."""
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise RuntimeError("Either nanobot-ai or openai package is required")

        client = AsyncOpenAI(
            base_url=self.config.api_base or "https://api.openai.com/v1",
            api_key=self.config.api_key or "not-set",
        )

        response = await client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=kwargs.get("max_tokens", 8192),
        )

        return {
            "content": response.choices[0].message.content,
            "finish_reason": response.choices[0].finish_reason,
            "usage": response.usage.model_dump() if response.usage else {},
        }


async def provider_chat(provider, messages: list[dict], model: str = "",
                        effort: str = "high", max_tokens: int = 8192) -> str:
    """Unified async chat interface that works with any provider.
    
    Handles the difference between nanobot LLMProvider.chat() and fallback.
    Returns the response content string.
    """
    try:
        # nanobot provider
        from nanobot.providers.base import LLMProvider
        if isinstance(provider, LLMProvider):
            response = await provider.chat(
                messages=messages,
                model=model or None,
                reasoning_effort=effort,
            )
            return response.content or ""
    except (ImportError, AttributeError):
        pass

    # Fallback provider
    if isinstance(provider, FallbackProvider):
        result = await provider.chat(messages, max_tokens=max_tokens)
        return result.get("content", "")

    raise TypeError(f"Unknown provider type: {type(provider)}")
