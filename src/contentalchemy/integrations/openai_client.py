"""OpenAI implementation of `LLMClient` (Chat Completions API)."""

from __future__ import annotations

import time

from openai import OpenAI

from contentalchemy.core.config import Settings, get_settings
from contentalchemy.integrations.base import LLMClient, LLMResponse, ProviderNotConfiguredError, log_call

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

    def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        completion = self._sdk.chat.completions.create(model=self.model, messages=messages)
        latency_ms = (time.perf_counter() - start) * 1000

        usage = completion.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        response = LLMResponse(
            text=completion.choices[0].message.content or "",
            provider=self.provider,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost(self.model, input_tokens, output_tokens),
        )
        log_call(response)
        return response
