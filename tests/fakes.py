"""Test doubles shared by several test files — no network calls."""

from contentalchemy.integrations.base import LLMClient, StructuredResponse


class RoutingLLM(LLMClient):
    """Answers complete_structured by the latest user message.

    `answers` maps a substring of the new message to the object to return.
    Every prompt is recorded so tests can check what the router was shown.
    """

    provider = "fake"

    def __init__(self, answers: dict):
        self.answers = answers
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        self.prompts.append(prompt)
        new_message = prompt.split("New user message:")[1]
        answer = next((a for key, a in self.answers.items() if key in new_message), None)
        if answer is None:
            raise AssertionError(f"no scripted answer for: {new_message.strip()}")
        return StructuredResponse[schema](
            text="", parsed=answer, provider="fake", model="fake",
            input_tokens=100, output_tokens=20, latency_ms=5.0, cost_usd=0.001,
        )
