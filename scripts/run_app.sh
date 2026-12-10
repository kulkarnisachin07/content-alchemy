#!/usr/bin/env bash
# Start the ContentAlchemy web app (Streamlit).
#
# Usage:
#   scripts/run_app.sh              # load .env (incl. LangSmith tracing settings) and start the app
#   scripts/run_app.sh --port 8502  # extra arguments go to `streamlit run`
#
# Loading .env into the environment is what turns on LangSmith tracing
# (LANGSMITH_TRACING=true in .env); the app itself reads its other settings from .env anyway.

set -euo pipefail

# Run from the project root, wherever the script is called from.
cd "$(dirname "$0")/.."

if [[ ! -x .venv/bin/streamlit ]]; then
    echo "No virtualenv found. Set it up first:" >&2
    echo "  python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt" >&2
    exit 1
fi

if [[ -f .env ]]; then
    set -a          # export every variable defined while sourcing
    source .env
    set +a
    echo "Loaded .env (LangSmith tracing: ${LANGSMITH_TRACING:-off})"
else
    echo "No .env found: copy .env.example to .env and add your keys." >&2
fi

exec .venv/bin/streamlit run src/contentalchemy/web_app/streamlit_app.py "$@"
