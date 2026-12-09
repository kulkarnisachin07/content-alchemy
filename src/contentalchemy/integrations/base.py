"""Provider-neutral LLM interface.

Agents depend only on `LLMClient` and `LLMResponse`, never on a vendor SDK.
That lets us add Claude / Gemini later and wrap them in a fallback chain
without touching agent code.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from pydantic import BaseModel

logger = logging.getLogger("contentalchemy.llm")


class ProviderNotConfiguredError(RuntimeError):
    """Raised when a provider is used without its API key."""


class StructuredOutputError(RuntimeError):
    """Raised when the model refuses or returns no parsable structured output."""


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float | None = None  # None when the model's price is unknown


T = TypeVar("T", bound=BaseModel)


class StructuredResponse(LLMResponse, Generic[T]):
    """An LLM reply parsed into a Pydantic model, plus the usual usage metadata."""

    parsed: T


class LLMClient(ABC):
    provider: str

    @abstractmethod
    def complete(self, prompt: str, system: str | None = None, temperature: float | None = None) -> LLMResponse:
        """Send one prompt and return the reply plus usage metadata.

        temperature=None uses the provider's default. Routing and scoring pass 0
        for repeatable answers; writers can pass a higher value.
        """

    @abstractmethod
    def complete_structured(
        self, prompt: str, schema: type[T], system: str | None = None, temperature: float | None = None
    ) -> StructuredResponse[T]:
        """Send one prompt and return the reply parsed into `schema`.

        Raises StructuredOutputError if the model refuses or returns nothing usable.
        """


def log_call(response: LLMResponse) -> None:
    """One log line per call — the raw data for the service comparison doc."""
    cost = f"${response.cost_usd:.6f}" if response.cost_usd is not None else "unknown"
    logger.info(
        "provider=%s model=%s latency_ms=%.0f input_tokens=%d output_tokens=%d cost=%s",
        response.provider, response.model, response.latency_ms,
        response.input_tokens, response.output_tokens, cost,
    )
