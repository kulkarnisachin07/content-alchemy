# Evaluation datasets

Hand-written test data for ContentAlchemy. No API calls, no training — these files describe **inputs** and the **behaviour we expect**, so we can measure the router, test memory/refinement, and script the demo.

| File | What it is | Used for |
|---|---|---|
| `datasets/brand_profiles.yaml` | 3 fictional brands with very different voices (casual B2C, formal B2B, first-person creator) | Brand-voice injection into prompts; showing the same topic in 3 voices |
| `datasets/router_cases.yaml` | 37 single messages (+ optional context) with expected intent, plan, topic, params, target artifact | Router accuracy metrics (Phase 2 onward) |
| `datasets/guardrail_cases.yaml` | 9 safety/robustness cases in the same format, tagged by `guardrail` type (prompt injection, harmful content, invalid reference, impossible constraint, out of scope, malformed input, non-English) | Guardrail pass rate, reported separately from routing accuracy |
| `datasets/conversations.yaml` | 9 multi-turn scripts (27 turns) with expected artifacts and checks per turn | Memory/refinement tests, failure handling, demo script (`use_in_demo: true`) |
| `schema.py` | Pydantic models + rules for all four files | Catches mistakes when editing datasets |
| `validate.py` | Loads and validates everything, prints a summary | Run after every edit |

## Run

```bash
.venv/bin/python evals/validate.py
```

## Key conventions

- **Intents:** `research, blog, linkedin, image, multi, series, refine, chat, clarify, refuse`
- **Plan steps** always in this order: `research → strategist → blog → linkedin → image`. The full routing rules are in the header of `router_cases.yaml`.
- **Artifact ids:** `research_N`, `blog_N`, `linkedin_N`, `image_N`. A refinement keeps the id and creates a new version.
- **Ambiguous cases** list `alternative_plans`; any of them counts as correct.

## Planned additions (after Phase 2 output formats are fixed)

- Content benchmarks: topics with measurable pass/fail checks (for the service comparison doc)
- Mock API responses and error fixtures under `tests/fixtures/`
