"""Show which API keys are configured (values are never printed).

Usage:  .venv/bin/python scripts/check_config.py
"""

from contentalchemy.core.config import API_KEY_FIELDS, get_settings


def main() -> None:
    settings = get_settings()
    print(f"Environment: {settings.app_env}")
    print(f"OpenAI model: {settings.openai_model}\n")
    for field, is_set in settings.configured_keys().items():
        mark = "✅" if is_set else "—"
        print(f"  {mark}  {API_KEY_FIELDS[field]:<36} {field.upper()}")


if __name__ == "__main__":
    main()
