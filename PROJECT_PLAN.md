# ContentAlchemy — AI Content Marketing Assistant: Project Plan

> Source: `Problem Statement - AI Content Marketing Assistant.docx.pdf` (Interview Kickstart, Applied Agentic AI for SWEs).
> Status: **planning only — nothing built yet.**

---

## 1. What we are building (one paragraph)

A chat-driven, multi-agent web app where a user asks for marketing content in natural language ("Research the state of AI in healthcare and turn it into a blog post, a LinkedIn post and a header image"). A **LangGraph** workflow routes the request through six specialised agents (router, research, SEO blog, LinkedIn, image, content strategist), runs every output through a **quality/brand-voice pipeline**, keeps **conversation memory** so the user can refine ("make it shorter, more casual"), and falls back across **multiple AI providers** when one fails. A **Streamlit** UI provides the chat plus a dashboard to preview, edit and export content.

---

## 2. Grading weights → where effort goes

| Area | Weight | What it means for us |
|---|---|---|
| Multi-agent architecture | **25%** | Clean agent boundaries, smart intent routing. Highest priority. |
| LangGraph workflow | 10% | Typed state, conditional edges, checkpointer memory, error nodes. |
| Research quality | 10% | Real web search, source citations, fact-checking step. |
| Content optimisation | 10% | SEO (keywords, meta, headers), LinkedIn hooks/hashtags. |
| Interface design | 7% | Chat + content dashboard, edit/export. |
| Service integration | 5% | Provider abstraction + fallback chains. |
| Quality pipeline | 5% | Validators + LLM-judge score + auto-revise loop. |
| Performance | 5% | Caching, model tiering, token/cost tracking. |
| Visual content | 5% | Image prompt optimisation before generation. |
| Brand consistency | 5% | Brand profile injected into every writer. |
| Code org / docs / tests | 4 / 3 / 3% | Modular repo, README, tests with mocks. |
| Conversation flow | 3% | Follow-ups and refinements work naturally. |

**Takeaway:** ~45% of the grade sits in architecture + workflow + research. Get the graph and the router right first; polish UI later.

---

## 3. Scope

### Must-have (required for submission)
- All 6 agents operational.
- Intent-aware routing (single-format, multi-format, refinement, research-only, chit-chat/clarify/refuse).
- Research-first workflow: research → strategist → blog / LinkedIn / image.
- Multi-turn refinement with memory (per-session thread).
- Content series generation (e.g., 3-part blog series + matching LinkedIn posts).
- Quality scoring + improvement suggestions; brand voice profile.
- SEO engine: keyword suggestions, meta title/description, H1–H3 structure, readability.
- Provider fallbacks for LLM, search and image, with visible error handling.
- Streamlit chat + content dashboard (preview, edit, export to Markdown/HTML/PNG).
- README, technical design doc, service comparison analysis, demo video.

### Nice-to-have (optional in brief — only if time allows)
- Docker + docker-compose, multi-env YAML config.
- 80%+ test coverage.
- LangSmith tracing dashboards, cost dashboard.
- CMS publish (WordPress/Ghost/Medium), social scheduling (Buffer).
- Deploy to Streamlit Community Cloud / Render / LangGraph Platform.

### Explicitly out of scope
- Video/podcast/infographic generation, fine-tuned brand models, multi-language (listed under "Future Directions").

---

## 4. Technology choices

| Component | Primary | Fallback(s) | Notes |
|---|---|---|---|
| Orchestration | LangGraph | — | Required by rubric (10%). |
| LLM | OpenAI GPT-4-class (e.g. GPT-4o / current) | Claude Sonnet → Gemini | Via a common `LLMClient` interface. Use a cheaper model tier for routing/scoring. |
| Web research | SerpAPI (+ page fetch & LLM synthesis) | Tavily → Perplexity Sonar | Tavily is the easiest cheap backup; Perplexity returns cited answers. |
| Image gen | OpenAI image model (DALL·E 3 / gpt-image) | Stability AI → Imagen | Check current model availability at build time. |
| UI | Streamlit | — | Fastest path to chat + dashboard. |
| Memory | LangGraph checkpointer (SQLite locally) | Postgres/Redis for prod | `thread_id` = session id. |
| Observability | LangSmith | Helicone | Tracing is almost free with LangGraph. |
| Config | Pydantic Settings + YAML | — | `.env` for keys, YAML for model/provider order. |
| Tests | pytest + pytest-mock + respx/vcr | — | Mock every external API. |

---

## 5. Architecture

### 5.1 High-level flow

```
User (Streamlit chat)
        │
        ▼
┌──────────────────┐
│ Query Handler    │  intent + entities + execution plan
└────────┬─────────┘
         │ conditional edges (plan-driven)
   ┌─────┼──────────────┬───────────────┬──────────────┐
   ▼     ▼              ▼               ▼              ▼
Research  Strategist   Blog Writer   LinkedIn Writer  Image Agent
   │     (outline/brief) │               │              │
   └──►──┘               └───────┬───────┴──────────────┘
                                 ▼
                       Quality Gate (score, validate)
                         │ pass          │ fail (≤2 retries)
                         ▼               └──► back to writer w/ feedback
                     Finalize → state.artifacts → UI dashboard
```

Errors at any node route to an **error handler node** that records the failure, tries fallback, or returns a graceful message — the graph never crashes to the user.

### 5.2 Pattern
**Supervisor/planner pattern**: the Query Handler produces a structured `plan` (ordered list of steps). A small dispatcher node pops the next step and routes via `add_conditional_edges`. This gives:
- one graph that handles single-format, multi-format and series requests;
- easy demo of "intelligent routing";
- parallel fan-out (blog + LinkedIn + image) using LangGraph `Send` once research/brief is ready.

### 5.3 Shared state (draft)

```python
class ContentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]   # chat history
    intent: Literal["research","blog","linkedin","image","multi","series","refine","chat","clarify","refuse"]
    topic: str | None
    params: dict              # tone, length, audience, keywords, platform, n_parts...
    plan: list[str]           # e.g. ["research","strategist","blog","linkedin","image"]
    research: ResearchReport | None   # summary, key_points, stats, sources[{title,url,snippet}]
    brief: ContentBrief | None        # outline, angle, target keywords, CTA
    artifacts: dict[str, Artifact]    # id -> {type, version, content, metadata, score}
    active_artifact_id: str | None    # what "make it shorter" refers to
    quality: dict[str, QualityReport]
    retries: dict[str, int]
    brand: BrandProfile
    errors: list[ErrorEvent]
    usage: UsageStats                 # tokens, cost, provider used per call
```

Artifacts are **versioned**, so refinement creates v2 and the UI can show diffs/history.

---

## 6. Agent specifications

| # | Agent | Input | Output | Key techniques |
|---|---|---|---|---|
| 1 | **Query Handler** | latest message + history + existing artifacts | `intent`, `params`, `plan`, `active_artifact_id` | Structured output (Pydantic) on a cheap model; resolves references ("the second post", "that blog"); asks clarifying question when topic missing. |
| 2 | **Deep Research** | topic, params | `ResearchReport` with cited sources | Generate 3–5 sub-queries → search (fallback chain) → fetch/clean top pages → LLM synthesis with inline `[n]` citations → simple fact-check pass (claim must map to a source). Cache by query hash. |
| 3 | **SEO Blog Writer** | brief/research, brand, keywords | Markdown blog + SEO metadata | Outline-first then section writing; primary/secondary keyword placement; meta title (≤60 chars), meta description (≤155), slug, H2/H3 structure, FAQ, internal-link suggestions; keyword density & readability (Flesch) computed in code. |
| 4 | **LinkedIn Writer** | brief/research or blog, brand | 1–N post variants | Hook in first 2 lines, short paragraphs, ≤3000 chars, CTA/question, 3–5 hashtags (mix broad + niche), optional carousel outline. |
| 5 | **Image Generation** | content summary, platform, style | image(s) + optimised prompt | LLM rewrites user ask into detailed prompt (subject, style, composition, lighting, brand colours, "no text"); platform aspect ratios (blog header 16:9, LinkedIn 1.91:1 / 1:1); fallback provider; store prompt for demo. |
| 6 | **Content Strategist** | research report, user goal | `ContentBrief`, research report formatting, series plan | Turns raw research into readable report and a brief (angle, audience, outline, keywords, CTA); for series, produces N briefs with continuity. |

All agents share: a prompt template file, the brand profile, a provider-agnostic LLM client, and a structured-output schema.

---

## 7. Supported workflows (demo-ready)

1. **Single format** — "Write a LinkedIn post about remote work trends." → (light research) → LinkedIn → quality → done.
2. **Research-first multi-format** — "Research X, then create a blog, LinkedIn post and image." → research → strategist → parallel blog/LinkedIn/image → quality → done.
3. **Research only** — "Give me a research report on X with sources." → research → strategist (format report).
4. **Refinement** — "Make the blog more casual and add a section on costs." → router detects `refine` + target artifact → writer with diff instructions → v2.
5. **Content series / campaign** — "Create a 3-part series for a product launch." → strategist builds series plan → loop writers per part.
6. **Image only / image refinement** — "Generate a header image… make it more minimal."
7. **Failure demo** — primary provider key disabled/forced error → fallback provider used, banner shown in UI.

---

## 8. Cross-cutting systems

### 8.1 Provider abstraction & fallback
- Interfaces: `LLMProvider`, `SearchProvider`, `ImageProvider`, each with `name`, `call()`, `health`.
- `FallbackChain` wrapper: retry with exponential backoff (tenacity) on retryable errors (429/5xx/timeouts) → move to next provider → raise typed `AllProvidersFailed`.
- Simple **circuit breaker**: after N consecutive failures, skip a provider for M seconds.
- Provider order comes from `config/services.yaml`; a "force fail" debug flag for the demo.
- Every call logs provider, latency, tokens, cost → feeds the service comparison doc.

### 8.2 Quality pipeline
1. **Deterministic validators** (code): length limits, keyword presence/density, meta lengths, header hierarchy, hashtag count, readability score, citation presence, banned phrases ("in today's fast-paced world", "delve").
2. **LLM judge** (cheap model): rubric scores 1–10 on relevance, clarity, engagement, brand-voice match, factual grounding → overall score + concrete suggestions.
3. **Gate**: if score < threshold (e.g. 7) and retries < 2 → send suggestions back to the writer; otherwise finalise and show score + suggestions in UI.

### 8.3 Brand voice
`BrandProfile` (name, audience, tone sliders e.g. formal↔casual, do/don't words, sample text, colours for images). Editable in the UI sidebar, stored in session; injected into every writer prompt and checked by the judge.

### 8.4 Memory & context
- LangGraph checkpointer keyed by `thread_id` → full state survives turns.
- Message trimming/summarisation when history is long.
- Artifacts list given to router so follow-ups resolve correctly.

### 8.5 Performance & cost
- Model tiering: cheap model for routing, scoring, prompt rewriting; strong model for writing.
- Cache search results and research reports (disk/SQLite, TTL).
- Parallel fan-out for independent writers.
- Token/cost counter displayed in UI.

---

## 9. UI plan (Streamlit)

- **Left sidebar:** session selector/new session, brand profile editor, provider settings (primary/fallback, force-fail toggle), cost/usage meter.
- **Main – Chat tab:** `st.chat_message` history, streaming status ("Researching… 4 sources found"), suggested follow-up chips.
- **Main – Content Dashboard tab:** cards per artifact with type badge, version selector, quality score + suggestions, editable text area, sources list, image gallery, export buttons (Markdown, HTML, copy-to-clipboard, download PNG/ZIP).
- **Research tab:** formatted report with clickable citations.

---

## 10. Repository structure (follows the brief's sample)

```
contentalchemy/
├── src/
│   ├── agents/        query_handler.py, research_agent.py, blog_writer.py,
│   │                  linkedin_writer.py, image_generator.py, content_strategist.py
│   ├── core/          config.py, router.py, workflow.py, models.py (Pydantic schemas)
│   ├── integrations/  base.py, fallback.py, openai_client.py, anthropic_client.py,
│   │                  gemini_client.py, serp_client.py, tavily_client.py,
│   │                  perplexity_client.py, image_clients.py
│   ├── prompts/       *.md / *.yaml prompt templates per agent
│   ├── utils/         content_optimization.py, quality_validation.py, export_tools.py,
│   │                  cache.py, cost_tracker.py
│   ├── workflow/      langgraph_workflow.py, state_management.py
│   └── web_app/       streamlit_app.py, components/, static/
├── tests/             unit/, integration/, e2e/, fixtures/
├── config/            development.yaml, production.yaml, services.yaml
├── docs/              architecture.md, api_documentation.md, deployment_guide.md,
│                      technical_design.md, service_comparison.md
├── evals/             test prompts + expected properties for quality benchmarking
├── requirements.txt / pyproject.toml
├── docker-compose.yml, Dockerfile
├── .env.example
└── README.md
```

---

## 11. Phased roadmap

Effort is shown relative; map to your actual deadline (see Open Decisions).

| Phase | Goal | Key outputs | Exit criteria |
|---|---|---|---|
| **0. Setup** (≈5%) | Foundations | Repo, venv, `pyproject`, `.env.example`, config loader, API keys obtained, LangSmith on | `python -c "import contentalchemy"` works; one test call to each provider succeeds |
| **1. Integrations** (≈10%) | Provider layer | LLM/search/image clients + `FallbackChain` + unit tests with mocks | Forced failure on primary falls through to secondary in tests |
| **2. Graph skeleton** (≈15%) | Walking skeleton | State schema, Query Handler, dispatcher, stub agents, checkpointer, CLI runner | CLI: "write a linkedin post about X" routes correctly end-to-end with stubs |
| **3. Core agents** (≈25%) | Real content | Research (with citations), Strategist, Blog, LinkedIn, Image agents + prompts | Research-first multi-format workflow produces all 4 outputs from CLI |
| **4. Quality & brand** (≈10%) | Enhancement | Validators, LLM judge, revise loop, brand profile, SEO metrics | Each artifact has score + suggestions; low scores trigger revision |
| **5. UI** (≈15%) | Usable product | Streamlit chat, dashboard, edit, versions, export, error banners | All 7 workflows in §7 runnable from the browser |
| **6. Memory & advanced flows** (≈5%) | Conversation | Refinement, reference resolution, series generation, history trimming | Multi-turn demo script passes manually |
| **7. Hardening** (≈10%) | Quality bar | Tests (unit/integration/e2e), caching, cost tracking, Docker, logging | Test suite green; coverage target met |
| **8. Docs & demo** (≈5%) | Submission | README, technical design, service comparison (with benchmark numbers), demo video | Submission checklist (§13) fully ticked |

Tip: start Phase 8's **service comparison** data collection in Phase 1 — log latency/cost per provider from day one.

---

## 12. Testing & evaluation strategy

- **Unit:** validators, SEO metrics, router intent classification (with mocked LLM returning fixed JSON), fallback chain logic, state reducers.
- **Integration:** each agent node with recorded API responses (vcr/respx) — no live calls in CI.
- **E2E:** run the compiled graph on scripted conversations (single, multi-format, refine, series, failure).
- **Router eval set:** ~30 labelled prompts → measure intent accuracy (a nice number for the design doc).
- **Content eval:** small set of topics → record judge scores per provider combination → feeds the service comparison doc.

---

## 13. Submission checklist (from the brief)

**Prototype**
- [ ] Six agents operational
- [ ] Web chat interface
- [ ] Research reports, SEO blogs, LinkedIn posts, images
- [ ] Intent + context-aware routing
- [ ] Quality enhancement pipeline

**Demo video**
- [ ] Multi-turn conversation across content types
- [ ] Research → content workflow
- [ ] Image generation showing prompt optimisation (before/after prompt)
- [ ] SEO blog with keyword optimisation (show metrics)
- [ ] LinkedIn post with hashtag strategy
- [ ] Error handling & fallback (force-fail toggle)

**Docs**
- [ ] README: architecture, setup, API docs, usage examples, troubleshooting, cost tips
- [ ] Technical design doc: decisions/trade-offs, integration & fallback patterns, quality process, scalability
- [ ] Service comparison: providers, cost-benefit, benchmarks, recommendations by budget

**Optional**
- [ ] 80%+ coverage · [ ] Docker · [ ] Multi-env config · [ ] Monitoring/logging · [ ] Benchmarks · [ ] CMS/social publishing

---

## 14. Risks & mitigations

| Risk | Mitigation |
|---|---|
| API cost overruns during dev | Cheap model tier, caching, recorded fixtures in tests, per-session cost cap. |
| Hallucinated facts in research | Citation-required prompts, claim→source check, show sources in UI. |
| Router misclassifies | Structured output + few-shot examples + eval set; "clarify" intent fallback. |
| Generic "AI-sounding" copy | Brand profile, banned-phrase validator, judge rubric for voice. |
| Image model deprecations/changes | Provider abstraction; verify current model names at build time. |
| Scope creep (optional features) | Finish §3 must-haves before touching optional items. |
| Streamlit re-run quirks with long graph runs | Keep graph state in checkpointer, use `st.session_state` only for UI state, stream status updates. |

---

## 15. Open decisions (need your input before building)

1. **Deadline / weekly hours** — to turn the phase percentages into dates.
2. **Primary LLM** — OpenAI (brief's default) vs Claude Sonnet as primary; which API keys you already have.
3. ~~**Search providers**~~ — **Decided (2026-12-08):** SerpAPI primary → Tavily backup (both keys set, free tiers). Perplexity Sonar optional third / last-resort fallback if a paid key is added later.
4. **Image provider** — OpenAI images primary; is a Stability AI key available for fallback?
5. **Deployment** — local + Docker only, or a public URL (Streamlit Cloud / Render) for the demo?
6. **Optional extras** — which, if any, of CMS publishing / scheduling / 80% coverage you want to target.

---

## 16. Backlog (to do next — not yet scheduled)

**Brand support (any brand, not just the 3 eval brands)** — fits into Phase 4 (Quality & brand) / Phase 5 (UI):
- [x] **Generic default profile** — used when no brand is set, so quick requests work without setup. (Done: no brand = neutral voice; `DEFAULT_BRAND` picks one for new sessions.)
- [ ] **Save and switch between multiple brand profiles** — stored as YAML/JSON files or in SQLite; pick one per session.
- [ ] **Bootstrap a profile from existing material** — paste an "About" page or a few past posts; an LLM drafts the `BrandProfile` for the user to review and edit.
- [ ] **Make the limit explicit in the UI** — the profile controls voice/style, not company facts; for facts (products, prices, results) the assistant asks rather than invents.

**Observability (LangSmith)** — future version:
- [x] **Basic tracing works today** (checked 2026-12-10): with `LANGSMITH_*` exported (`set -a; source .env; set +a`), each chat turn is one `LangGraph` trace showing node order, timing, status, each node's state in/out, `dispatch` decisions and `thread_id`. No code needed.
- [ ] **Load `LANGSMITH_*` from `.env` at startup**, so no shell export is needed; force tracing off in tests (today, pytest in a shell with `.env` exported traces the fake-agent graphs).
- [ ] **Trace LLM calls**: `langsmith.wrappers.wrap_openai` on the OpenAI SDK client (prompts, outputs, tokens, cost per call); same for any fallback LLM client.
- [ ] **Trace inside agents**: `@traceable` on search, page fetch, cache and image calls, so `research` / `image` are no longer one opaque box.
- [ ] **Run metadata**: brand, intent, search provider, quality score; useful to show fallbacks in the failure demo.
