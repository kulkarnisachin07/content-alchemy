import pytest

from contentalchemy.core.config import API_KEY_FIELDS, Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Make tests independent of the developer's real environment."""
    for field in API_KEY_FIELDS:
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)


def make_settings(**overrides) -> Settings:
    # _env_file=None: ignore any real .env file on disk.
    return Settings(_env_file=None, **overrides)


def test_defaults_when_nothing_is_set():
    s = make_settings()
    assert s.app_env == "development"
    assert s.openai_model == "gpt-5-mini"
    assert not any(s.configured_keys().values())


def test_reads_keys_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    s = make_settings()
    assert s.openai_api_key.get_secret_value() == "sk-test-123"
    assert s.configured_keys()["openai_api_key"] is True
    assert s.configured_keys()["tavily_api_key"] is False


def test_reads_keys_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("TAVILY_API_KEY=tvly-abc\nOPENAI_MODEL=gpt-test\n")
    s = Settings(_env_file=env_file)
    assert s.configured_keys()["tavily_api_key"] is True
    assert s.openai_model == "gpt-test"


def test_blank_key_counts_as_not_configured(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert make_settings().configured_keys()["openai_api_key"] is False


def test_secret_is_hidden_in_repr(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret")
    assert "sk-super-secret" not in repr(make_settings())
