"""OpenAI implementation of `LLMClient` (Chat Completions API)."""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI

from contentalchemy.core.config import Settings, get_settings
from contentalchemy.integrations.base import (
    T,
    LLMClient,
    LLMResponse,
    ProviderNotConfiguredError,
    StructuredOutputError,
    StructuredResponse,
    log_call,
)

# USD per 1M tokens: (input, output). Check https://openai.com/api/pricing
# when changing models — prices here only feed cost estimates in the logs.
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    prices = PRICES_PER_MILLION.get(model)
    if prices is None:
        return None
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(self, settings: Settings | None = None, sdk_client: OpenAI | None = None):
        settings = settings or get_settings()
        self.model = settings.openai_model
        if sdk_client is None:
            if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
                raise ProviderNotConfiguredError("OPENAI_API_KEY is not set")
            sdk_client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
        self._sdk = sdk_client  # injectable so tests never hit the network

    def complete(self, prompt: str, system: str | None = None, temperature: float | None = None) -> LLMResponse:
        start = time.perf_counter()
        completion = self._sdk.chat.completions.create(
            model=self.model, messages=_messages(prompt, system), **_sampling(temperature)
        )
        latency_ms = (time.perf_counter() - start) * 1000

        response = LLMResponse(
            text=completion.choices[0].message.content or "",
            **self._usage_fields(completion, latency_ms),
        )
        log_call(response)
        return response

    def complete_structured(
        self, prompt: str, schema: type[T], system: str | None = None, temperature: float | None = None
    ) -> StructuredResponse[T]:
        start = time.perf_counter()
        # `parse` sends `schema` as a strict JSON schema, so the reply is
        # guaranteed to have the right fields/types — and parses it for us.
        completion = self._sdk.chat.completions.parse(
            model=self.model, messages=_messages(prompt, system), response_format=schema,
            **_sampling(temperature),
        )
        latency_ms = (time.perf_counter() - start) * 1000

        message = completion.choices[0].message
        if message.parsed is None:
            raise StructuredOutputError(message.refusal or "model returned no structured output")
        response = StructuredResponse[schema](
            text=message.content or "",
            parsed=message.parsed,
            **self._usage_fields(completion, latency_ms),
        )
        log_call(response)
        return response

    def _usage_fields(self, completion: Any, latency_ms: float) -> dict[str, Any]:
        usage = completion.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        return {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "cost_usd": estimate_cost(self.model, input_tokens, output_tokens),
        }


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def _sampling(temperature: float | None) -> dict[str, float]:
    # Only sent when set: reasoning models (gpt-5 family) reject any temperature
    # but their default, so None must mean "leave it out", not "send null".
    return {} if temperature is None else {"temperature": temperature}
