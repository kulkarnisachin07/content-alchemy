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
- **Done:** B6 — router eval: `.venv/bin/python evals/run_router_eval.py [--repeat 3] [--only rt_002] [--save]` (live calls, ~$0.06 for `--repeat 3`). Scoring in `evals/scoring.py`. Router runs at temperature 0; use `--repeat 3` to compare changes, since gpt-4o-mini still varies between runs. Result (gpt-4o-mini, 3 runs): router 36/37, guardrail 9/9, no flaky cases. Results JSON in `evals/results/`.
- **Router design:** the LLM proposes a route; `normalise` fixes harmless slips in code (step order, strategist for multi, stray targets, invented word counts/keywords/image settings); `find_problems` sends real rule breaks back for one retry (incl. a refine target whose type the user didn't name); otherwise fall back to `clarify`.
- **Known issue:** the router still invents `tone` / `audience` / `length` in ~10 of 46 cases (reported by the eval as "invented params", doesn't fail cases). Open questions: rt_002 expects `audience` inferred from the topic and rt_003 expects `tone: casual` inferred from the user's writing, both against the "only what's stated" rule.
- **Done:** C1 — LangGraph walking skeleton: `workflow/state.py` (ContentState, versioned `Artifact`, reducers), `workflow/graph.py` (`build_graph(handler, agents=None, checkpointer=None)`: router → dispatch → pending[0] … → respond), `agents/stubs.py` (placeholder agents with the real artifact rules: refine adds a version, series = n_parts, variants). Steps run sequentially for now.
- **Done:** C2 — writers fan out in parallel: `dispatch` runs prep steps (research, strategist) one at a time, then one `Send` per writer; writers edge to `respond`, which waits for all.
- **Done:** C3 + C4 — sessions saved to SQLite (`SESSIONS_DB`, default `data/sessions.sqlite`) via `ChatSession.persistent(handler, db, thread_id)`; `list_sessions(db)`. Chat CLI: `.venv/bin/python scripts/chat.py` (`--thread ID` to resume, `--list`, `--memory`, `--say "msg"`); commands `/artifacts`, `/show ID [N]`, `/history`, `/route`, `/cost`. Live router, stub agents. Models stored in state must be listed in `CHECKPOINT_TYPES` (`workflow/state.py`).
- **Done:** D1 — search layer: `integrations/search.py` (`SearchProvider`, `SearchResult`, `SearchError` with `retryable`), `serp_client.py` (snippets only), `tavily_client.py` (includes page text, capped at 20k chars). Every search is logged with latency/cost. Try: `.venv/bin/python scripts/search.py "query" [--provider tavily]`. Tests use recorded fixtures in `tests/fixtures/search/` (re-record: `scripts/record_search_fixtures.py`; it refuses to save a file containing an API key).
- **Done:** D2 — `integrations/page_fetcher.py`: `PageFetcher.fill_content(results)` downloads pages lacking text in parallel and extracts the article as Markdown (trafilatura); skips 4xx/5xx, non-HTML, >3 MB, timeouts and JS-only pages, keeping the snippet. Honest bot User-Agent; we do NOT imitate a browser to get past bot blocking. Live: ~2 of 5 SerpAPI result pages give text (others 403, mostly Cloudflare). Try: `scripts/search.py "query" --fetch`.
- **Done:** D4 — `agents/research_agent.py`: `ResearchAgent` (graph node for `research`): queries → parallel search → dedupe/pick → fetch pages → one LLM writing call (summary as cited sentences, key points, stats) → deterministic fact check (invalid citations removed, uncited points dropped, a stat dropped unless its numbers appear in a cited source incl. its publish date; all listed in `report.notes`). No sources → no report. Presets via `RESEARCH_MODE` (`lite` default: 1 LLM call, 2 searches, 5×1.5k-char sources, ≈$0.0005 on gpt-4o-mini; `full`: LLM-planned 3 queries, 8×3k sources). SerpAPI Google-redirect links are unwrapped or dropped (`serp_client.real_url`). The stub strategist renders `ResearchReport.to_markdown()` as the research_report artifact. Try: `.venv/bin/python scripts/research.py "topic" [--stats] [--mode full] [--provider tavily] [-v]`; `scripts/chat.py` uses it by default (`--search serpapi|tavily|stub`).
- **Done:** D5 — `integrations/search_cache.py`: `SearchCache` (SQLite, `SEARCH_CACHE_DB`, default `data/search_cache.sqlite`; expiry `SEARCH_CACHE_HOURS`, default 24, 0 = off). `CachedSearch` wraps any `SearchProvider` (key: provider + normalised query + result count; empty results and errors not cached; hits cost 0 and set `SearchResponse.cached`). `PageFetcher(cache=...)` caches page text by URL; failed pages only for 1 hour. `make_research_agent` turns both on. Repeat research: no searches or downloads, only the LLM call. `scripts/research.py --no-cache` / `--clear-cache`.
- **Done:** D3 — `integrations/search_fallback.py`: `FallbackSearch(providers)`: retryable error → retry once (0.5s), permanent error or no results → next provider; circuit breaker skips a provider for 5 min after 3 failures in a row; `SearchResponse.fallback_reason` says why, and the report notes it. Research agent top-up: if fewer than `min_read_sources` (lite 3, full 4) sources have page text, one search with the `topup` provider (Tavily) is added, readable sources ranked first. `make_research_agent` builds chosen provider → others with keys (each cached), Tavily as top-up. Live: thin SerpAPI result 2 sources/1 readable → 5/5 with one Tavily search; bad SerpAPI key → all queries answered by Tavily.
- **Done:** D6 — `agents/content_strategist.py`: `ContentStrategist(llm)` (graph node for `strategist`), one LLM call → `ContentBrief` (angle, audience, tone, key messages with [n] citations, outline, primary/secondary keywords, CTA; `parts` for a series with a bridge to the next part; `content_ideas` for research requests, limited to our formats). Code checks: user-stated audience/tone/keywords override the model; invalid citations removed; key message dropped if a number in it isn't in the research; series gets exactly `n_parts` parts ("Part N:" prefixes stripped). Research request → writes the research_report artifact (research report + content ideas before the sources). Stub writers name series artifacts after the brief's parts. `chat.py` uses it; `/brief` shows it. Live: a research turn ≈ $0.0014, a 3-part series ≈ $0.0015 (router + research + strategist).
- **Done:** D7 — `agents/blog_writer.py`: `BlogWriter(llm)` (graph node `blog`), one LLM call per post → `BlogDraft` (title, meta title/description, body, FAQ, internal-link ideas). Handles new post (from the brief), series (one post per brief part, parallel, with series context) and refine (new version; old sources kept, new research numbered after them). Code assembles the Markdown (H1, FAQ, Sources list of cited sources only, research numbering kept), removes invalid citations, trims meta to 60/155, makes the slug, and stores in `ArtifactVersion.metadata` (new field): meta, slug, keywords, sources, internal links, SEO report. `utils/seo.py`: `analyse()` — headings, meta lengths, keyword placement, density (uses per 100 words, 0.5–2.5%), Flesch, length ±25%; plus clichés and figures (%, $, millions) not found in the research (or, for a refine, in the current post). Length: `word_count` > `length` (short 600 / medium 900 / long 1500) > 900. `chat.py` uses it; `/show` prints the SEO report. Live: a short blog ≈ $0.002 for the turn, refine ≈ $0.001; all checks passed.
- **Next step:** Milestone D continues: LinkedIn writer, then image. Brand profile (Phase 4) not wired yet: strategist and writers have no brand input.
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
Deadline/hours, primary LLM, image fallback key, deployment target, optional extras. See `PROJECT_PLAN.md` §15.
- Decided: search = SerpAPI primary → Tavily backup (keys set); Perplexity optional later.

## Working conventions
- Grading weight is heaviest on multi-agent architecture (25%), LangGraph workflow (10%), research quality (10%) — prioritise those.
- Finish must-haves before optional features.
- Never call live APIs in tests — mock or use recorded fixtures.
- Log provider, latency, tokens and cost on every call (feeds the required service comparison doc).
- Keep this file's "Current status" and "Open decisions" sections up to date as work progresses.
