# ContentAlchemy — AI Content Marketing Assistant (Capstone)

Capstone project for Interview Kickstart "Applied Agentic AI for SWEs": a multi-agent content marketing assistant (research reports, SEO blogs, LinkedIn posts, images) with a conversational web UI.

## Key documents (read before doing substantive work)
- `Problem Statement - AI Content Marketing Assistant.docx.pdf` — the official brief: requirements, deliverables, grading rubric.
- `PROJECT_PLAN.md` — the agreed plan: scope, architecture, agent specs, roadmap phases, submission checklist, open decisions.
- Do NOT read or use `project overview.md` as a source — it is a generated summary for human readers only. Use the brief and `PROJECT_PLAN.md` instead.

## Current status
- **Phase:** Planning complete. Evaluation datasets created (`evals/`): 3 brand profiles, 37 router cases, 9 guardrail cases, 9 multi-turn conversations, validated by `evals/schema.py`.
- **Build approach:** small testable steps, one commit each (A. Foundation → B. Router → C. LangGraph skeleton → D. Agents → E. Fallbacks → F. UI/deploy → G. Quality).
- **Done:** Milestone A — package skeleton (`src/contentalchemy`), settings from `.env` (`core/config.py`), `LLMClient` interface + `OpenAIClient` with per-call logging of provider/latency/tokens/cost.
- **Done:** B4 — shared vocabulary (`Intent`, `Step`, `ArtifactType`, `ALLOWED_PARAMS`, plan/id checks) lives in `src/contentalchemy/core/models.py`; `evals/schema.py` imports it.
- **Done:** B5 — `agents/query_handler.py`: `QueryHandler.route(message, context)` → `RouteResult` via OpenAI structured output (`LLMClient.complete_structured`) into `RoutePlan`; deterministic normalisation, rule checks, one retry with feedback, fallback to `clarify`. Try it: `.venv/bin/python scripts/route.py "message" [--artifact id:type:title] [--prior "msg"]`.
- **Known issue (tune in B6):** the router sometimes invents params the user didn't state (e.g. `tone: informative`).
- **Next step:** B6 — router eval runner over `router_cases.yaml` + `guardrail_cases.yaml`, printing accuracy.
- **Deferred datasets:** content benchmarks and mock API fixtures — create once agent output formats are fixed in Phase 2.

## Environment
- Python 3.14, project virtualenv at `.venv/` (`.venv/bin/python`). Dependencies are declared in `pyproject.toml`; install with `.venv/bin/python -m pip install -r requirements.txt` (editable + dev).
- Run tests: `.venv/bin/python -m pytest -q`. Check keys: `.venv/bin/python scripts/check_config.py`. One live LLM call: `.venv/bin/python scripts/try_llm.py "prompt"`.
- Validate datasets after any edit: `.venv/bin/python evals/validate.py`
- The intent/step/artifact vocabulary is defined once in `src/contentalchemy/core/models.py`; `evals/schema.py` imports it. Change it there, then rerun both pytest and `evals/validate.py`.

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
- Repo layout follows the brief's sample structure, as an installable src-layout package: `src/contentalchemy/{agents,core,integrations,utils,workflow,web_app}`.

## Backlog
Ideas agreed but not yet scheduled are tracked in `PROJECT_PLAN.md` §16 (e.g. multi-brand support).

## Open decisions (pending user input)
Deadline/hours, primary LLM, search provider budget, image fallback key, deployment target, optional extras. See `PROJECT_PLAN.md` §15.

## Working conventions
- Grading weight is heaviest on multi-agent architecture (25%), LangGraph workflow (10%), research quality (10%) — prioritise those.
- Finish must-haves before optional features.
- Never call live APIs in tests — mock or use recorded fixtures.
- Log provider, latency, tokens and cost on every call (feeds the required service comparison doc).
- Keep this file's "Current status" and "Open decisions" sections up to date as work progresses.
