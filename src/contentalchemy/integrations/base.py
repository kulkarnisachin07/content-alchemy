"""Provider-neutral LLM interface.

Agents depend only on `LLMClient` and `LLMResponse`, never on a vendor SDK.
That lets us add Claude / Gemini later and wrap them in a fallback chain
without touching agent code.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from pydantic import BaseModel

logger = logging.getLogger("contentalchemy.llm")


class ProviderNotConfiguredError(RuntimeError):
    """Raised when a provider is used without its API key."""


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float | None = None  # None when the model's price is unknown


class LLMClient(ABC):
    provider: str

    @abstractmethod
    def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        """Send one prompt and return the reply plus usage metadata."""


def log_call(response: LLMResponse) -> None:
    """One log line per call — the raw data for the service comparison doc."""
    cost = f"${response.cost_usd:.6f}" if response.cost_usd is not None else "unknown"
    logger.info(
        "provider=%s model=%s latency_ms=%.0f input_tokens=%d output_tokens=%d cost=%s",
        response.provider, response.model, response.latency_ms,
        response.input_tokens, response.output_tokens, cost,
    )
