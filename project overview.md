# ContentAlchemy — Project Overview

> A summary for readers who are new to the project. The detailed design lives in `PROJECT_PLAN.md`.

## Objective

ContentAlchemy is an AI content marketing assistant. You describe what you need in plain language, for example *"Research the latest remote-work trends, then write an SEO blog and a LinkedIn post about them"*. A team of specialised AI agents then researches the topic, writes the content in your brand's voice and creates matching images.

The goal is to let small businesses, marketers and solo creators produce well-researched, multi-channel content in minutes instead of hours, without a dedicated content team.

It is built as the capstone project for the *Applied Agentic AI for SWEs* course. The engineering goal is just as important as the product goal: a production-style **multi-agent system** with intelligent routing, memory, provider fallbacks and quality checks.

## The problem it addresses

| Pain point | How ContentAlchemy helps |
|---|---|
| Producing a steady stream of content across several channels is overwhelming | One request can produce a research report, a blog, LinkedIn posts and images |
| Good content needs time-consuming research and fact-checking | A research agent gathers current sources and cites them |
| Each channel has its own rules (SEO for blogs, hooks and hashtags for LinkedIn, visual design for images) | Each format has its own specialised agent |
| AI writing often sounds generic | Brand profiles (tone, phrases to use and avoid, visual style) are applied to every output |
| Small teams can't afford specialists or premium tools | The whole workflow runs from a single chat interface |

## What it does

- **Research reports:** web research on a topic, organised into a readable report with sources.
- **SEO blog posts:** long-form articles with keywords, a meta description and a sensible heading structure.
- **LinkedIn posts:** engaging professional posts with a strong hook and hashtag strategy, optionally in several variants.
- **Images:** visuals that match the content, with the image prompt optimised automatically.
- **Conversation and refinement:** follow-ups such as *"make the second post shorter"* or *"turn the blog into a LinkedIn post"* work because the assistant remembers the session.
- **Content series:** related pieces for a campaign, for example a 3-part blog series.

## Architecture

### Six specialised agents

| Agent | Responsibility |
|---|---|
| **Query Handler** | Understands the request and decides which agents to run, and in what order |
| **Deep Research** | Searches the web and analyses the results, keeping track of sources |
| **Content Strategist** | Turns raw research into organised, readable material |
| **SEO Blog Writer** | Writes search-optimised long-form articles |
| **LinkedIn Post Writer** | Writes professional social posts tuned for engagement |
| **Image Generation** | Writes an optimised image prompt and generates the visual |

### How a request flows

```
            User message (chat UI)
                     │
                     ▼
              Query Handler  ── decides the plan, e.g. research → strategist → blog + linkedin + image
                     │
          ┌──────────┴──────────┐
          ▼                     │  (skipped when no research is needed)
    Deep Research               │
          ▼                     │
   Content Strategist           │
          └──────────┬──────────┘
                     ▼
        ┌────────────┼────────────┐      format agents can run in parallel
        ▼            ▼            ▼
   Blog Writer   LinkedIn     Image Gen
        └────────────┼────────────┘
                     ▼
         Quality check (score, revise if needed)
                     ▼
     Results in the chat + content dashboard
```

All of this is orchestrated with **LangGraph**. It keeps a shared state for the conversation, so later messages can refer to earlier outputs.

### Technology stack

| Component | Main choice | Alternatives / fallbacks |
|---|---|---|
| Agent orchestration | LangGraph | CrewAI, AutoGen |
| Language model | OpenAI GPT | Claude, Gemini |
| Web research | SERP API | Tavily, Perplexity |
| Image generation | OpenAI images | Stability AI, Google Imagen |
| User interface | Streamlit | Gradio, React |
| Conversation memory | LangGraph memory (checkpointer) | Postgres, Redis |
| Monitoring | LangSmith | Helicone, Weights & Biases |

Every external service sits behind a common interface. If one provider fails, the system retries and then switches to the next provider, so a single outage doesn't break the app.
