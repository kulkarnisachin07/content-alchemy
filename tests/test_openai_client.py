"""OpenAIClient tests with a fake SDK — no network calls."""

import logging
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from contentalchemy.core.config import Settings
from contentalchemy.integrations.base import ProviderNotConfiguredError, StructuredOutputError
from contentalchemy.integrations.openai_client import OpenAIClient, estimate_cost


class FakeCompletions:
    """Stands in for `OpenAI().chat.completions`; records what it was sent."""

    def __init__(self, text="Hello there!", prompt_tokens=12, completion_tokens=5):
        self.calls = []
        self._reply = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        )

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._reply

    def parse(self, **kwargs):
        """Mimics `chat.completions.parse`: message.parsed holds the model instance."""
        self.calls.append(kwargs)
        return self._reply


class Tagline(BaseModel):
    text: str
    words: int


def make_parse_fake(parsed, refusal=None) -> FakeCompletions:
    fake = FakeCompletions(text='{"text": "Brew bold", "words": 2}')
    fake._reply.choices[0].message.parsed = parsed
    fake._reply.choices[0].message.refusal = refusal
    return fake


def make_client(fake: FakeCompletions, model="gpt-5-mini") -> OpenAIClient:
    settings = Settings(_env_file=None, openai_model=model)
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return OpenAIClient(settings=settings, sdk_client=sdk)


def test_complete_returns_text_and_usage():
    fake = FakeCompletions(text="Hi!", prompt_tokens=1000, completion_tokens=500)
    response = make_client(fake).complete("Say hi")

    assert response.text == "Hi!"
    assert response.provider == "openai"
    assert response.model == "gpt-5-mini"
    assert (response.input_tokens, response.output_tokens) == (1000, 500)
    assert response.latency_ms >= 0
    # 1000 * 0.25/1M + 500 * 2.00/1M
    assert response.cost_usd == pytest.approx(0.00125)


def test_system_prompt_is_sent_first():
    fake = FakeCompletions()
    make_client(fake).complete("Write a tagline", system="You are a copywriter.")

    messages = fake.calls[0]["messages"]
    assert messages == [
        {"role": "system", "content": "You are a copywriter."},
        {"role": "user", "content": "Write a tagline"},
    ]


def test_no_system_prompt_sends_only_user_message():
    fake = FakeCompletions()
    make_client(fake).complete("Hello")
    assert [m["role"] for m in fake.calls[0]["messages"]] == ["user"]


def test_unknown_model_has_no_cost():
    response = make_client(FakeCompletions(), model="some-future-model").complete("Hi")
    assert response.cost_usd is None
    assert estimate_cost("some-future-model", 10, 10) is None


def test_every_call_is_logged(caplog):
    with caplog.at_level(logging.INFO, logger="contentalchemy.llm"):
        make_client(FakeCompletions()).complete("Hi")
    assert "provider=openai" in caplog.text
    assert "input_tokens=12" in caplog.text


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderNotConfiguredError):
        OpenAIClient(settings=Settings(_env_file=None))


# --- structured output ------------------------------------------------------ #

def test_complete_structured_returns_parsed_model():
    fake = make_parse_fake(Tagline(text="Brew bold", words=2))
    response = make_client(fake).complete_structured("A tagline", Tagline, system="Be brief.")

    assert response.parsed == Tagline(text="Brew bold", words=2)
    assert fake.calls[0]["response_format"] is Tagline
    assert fake.calls[0]["messages"][0]["role"] == "system"
    assert response.input_tokens == 12 and response.cost_usd is not None


def test_complete_structured_raises_on_refusal():
    fake = make_parse_fake(parsed=None, refusal="I can't help with that.")
    with pytest.raises(StructuredOutputError, match="can't help"):
        make_client(fake).complete_structured("Something bad", Tagline)


def test_temperature_is_sent_only_when_set():
    fake = FakeCompletions()
    client = make_client(fake)
    client.complete("Hi")
    client.complete("Hi", temperature=0)
    assert "temperature" not in fake.calls[0]  # provider default; gpt-5 rejects others
    assert fake.calls[1]["temperature"] == 0


def test_complete_structured_passes_temperature():
    fake = make_parse_fake(Tagline(text="Brew bold", words=2))
    make_client(fake).complete_structured("A tagline", Tagline, temperature=0)
    assert fake.calls[0]["temperature"] == 0
