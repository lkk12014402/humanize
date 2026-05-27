"""Unified LLM client abstraction — built on humanize-loop's provider system.

Uses humanize-loop's ProviderConfig + provider_chat as the foundation,
adding retry logic and token tracking on top.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Optional

# Import humanize-loop's provider infrastructure
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "humanize-loop"))
from humanize_loop.adapters.nanobot_bridge import (
    ProviderConfig,
    create_provider,
    provider_chat,
    FallbackProvider,
)

from .config import ModelConfig

logger = logging.getLogger(__name__)


def model_config_to_provider(config: ModelConfig) -> ProviderConfig:
    """Convert our ModelConfig to humanize-loop's ProviderConfig."""
    return ProviderConfig(
        model=config.model,
        api_key=config.api_key,
        api_base=config.api_base,
        temperature=config.temperature,
    )


class LLMClient:
    """Async LLM client built on humanize-loop's provider system.

    Wraps provider_chat() with retry logic and usage tracking.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self._provider_config = model_config_to_provider(config)
        self._provider = create_provider(self._provider_config)
        self.total_tokens_used = 0
        self.total_calls = 0

    @property
    def provider_config(self) -> ProviderConfig:
        """Expose the underlying humanize-loop ProviderConfig."""
        return self._provider_config

    @property
    def provider(self):
        """Expose the underlying humanize-loop provider instance."""
        return self._provider

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retry_count: int = 3,
        retry_delay: float = 2.0,
    ) -> str:
        """Send a chat completion request via humanize-loop's provider_chat.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            temperature: Override config temperature (used for fallback provider).
            max_tokens: Override config max_tokens.
            retry_count: Number of retries on failure.
            retry_delay: Base delay between retries (exponential backoff).

        Returns:
            The assistant's response content string.
        """
        max_tok = max_tokens or self.config.max_tokens

        for attempt in range(retry_count + 1):
            try:
                start = time.time()

                # Use humanize-loop's unified provider_chat interface
                content = await provider_chat(
                    self._provider,
                    messages,
                    model=self.config.model,
                    max_tokens=max_tok,
                )

                elapsed = time.time() - start
                self.total_calls += 1

                # Estimate tokens (provider_chat doesn't expose usage directly)
                estimated_tokens = len(content.split()) * 2  # rough estimate
                self.total_tokens_used += estimated_tokens

                logger.debug(
                    "LLM call [%s] %.1fs, ~%d tokens",
                    self.config.model, elapsed, estimated_tokens,
                )
                return content

            except Exception as e:
                if attempt < retry_count:
                    delay = retry_delay * (2 ** attempt)
                    logger.warning(
                        "LLM call failed (attempt %d/%d): %s. Retrying in %.1fs",
                        attempt + 1, retry_count + 1, str(e)[:200], delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error("LLM call failed after %d attempts: %s", retry_count + 1, e)
                    raise
