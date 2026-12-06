# ContentAlchemy — AI Content Marketing Assistant (Capstone)

Capstone project for Interview Kickstart "Applied Agentic AI for SWEs": a multi-agent content marketing assistant (research reports, SEO blogs, LinkedIn posts, images) with a conversational web UI.

## Key documents (read before doing substantive work)
- `Problem Statement - AI Content Marketing Assistant.docx.pdf` — the official brief: requirements, deliverables, grading rubric.
- `PROJECT_PLAN.md` — the agreed plan: scope, architecture, agent specs, roadmap phases, submission checklist, open decisions.

## Current status
- **Phase:** Planning complete. Evaluation datasets created (`evals/`): 3 brand profiles, 37 router cases, 9 guardrail cases, 9 multi-turn conversations, validated by `evals/schema.py`.
- **App code:** not started.
- **Next step:** resolve open decisions in `PROJECT_PLAN.md` §15, then start Phase 0 (setup).
- **Deferred datasets:** content benchmarks and mock API fixtures — create once agent output formats are fixed in Phase 2.

## Environment
- Python 3.14, project virtualenv at `.venv/` (`.venv/bin/python`). Dependencies in `requirements.txt`.
- Validate datasets after any edit: `.venv/bin/python evals/validate.py`
- The intent/step/artifact vocabulary in `evals/schema.py` is the draft for the app; move shared models to `src/core/models.py` in Phase 2.

## Core decisions (so far)
- Orchestration: **LangGraph** — planner/dispatcher pattern; Query Handler produces a `plan`, conditional edges route, parallel fan-out via `Send`.
- Six agents: Query Handler, Deep Research, SEO Blog Writer, LinkedIn Writer, Image Generation, Content Strategist.
- UI: **Streamlit** (chat tab + content dashboard + research tab).
- Memory: LangGraph checkpointer (SQLite locally), `thread_id` per session; artifacts are versioned.
- Providers behind common interfaces with `FallbackChain` (retry → next provider → circuit breaker):
  - LLM: OpenAI → Claude → Gemini (cheap tier for routing/scoring)
  - Search: SerpAPI → Tavily → Perplexity
  - Image: OpenAI images → Stability → Imagen
- Quality gate: deterministic validators + LLM-judge score; revise up to 2× if below threshold.
- Repo layout follows the brief's sample structure (`contentalchemy/src/{agents,core,integrations,utils,workflow,web_app}`).

## Open decisions (pending user input)
Deadline/hours, primary LLM, search provider budget, image fallback key, deployment target, optional extras. See `PROJECT_PLAN.md` §15.

## Working conventions
- Grading weight is heaviest on multi-agent architecture (25%), LangGraph workflow (10%), research quality (10%) — prioritise those.
- Finish must-haves before optional features.
- Never call live APIs in tests — mock or use recorded fixtures.
- Log provider, latency, tokens and cost on every call (feeds the required service comparison doc).
- Keep this file's "Current status" and "Open decisions" sections up to date as work progresses.
