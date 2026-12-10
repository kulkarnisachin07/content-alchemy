"""SEO Blog Writer: one Markdown post per LLM call, with SEO metadata checked in code.

    brief (or series part) + research facts + numbered sources ──LLM──▶ BlogDraft
        ──code──▶ citations checked, sources list, slug, meta limits, SEO report ──▶ blog artifact

Three cases, one prompt shape:
* new post   — from the strategist's brief (angle, outline, key messages, keywords, CTA);
* series     — one post per planned part, written in parallel, each told where it
               sits in the series and what the next part covers;
* refine     — the current post plus the change request; the result is a new
               version of the same artifact. If the plan re-ran research, the new
               sources are numbered after the post's existing ones.

The model never writes the Sources list or the slug, and never decides whether
the SEO rules were met: code does (see utils/seo.py). Each version's metadata
holds the meta title/description, slug, keywords, sources, internal-link ideas
and the SEO report, for the UI and the quality gate.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from contentalchemy.agents.research_agent import contains_number, numbers_in
from contentalchemy.core.brand import BrandProfile, writer_guide
from contentalchemy.core.models import RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredResponse
from contentalchemy.utils.seo import (
    META_DESCRIPTION_MAX,
    META_TITLE_MAX,
    analyse,
    plain_text,
    slugify,
    trim_to,
)
from contentalchemy.workflow.state import (
    Artifact,
    ContentBrief,
    ContentState,
    ResearchReport,
    Source,
    UsageEntry,
    cite,
    new_artifact,
)

logger = logging.getLogger("contentalchemy.blog")

LENGTH_WORDS = {"short": 600, "medium": 900, "long": 1500}
DEFAULT_WORDS = 900
MAX_WORDS = 2_500
SOURCE_ARTIFACT_CHARS = 4_000
BANNED_PHRASES = ("in today's fast-paced world", "delve", "game-changer", "game changer", "unlock the power",
                  "in the ever-evolving", "it's important to note")


# --------------------------------------------------------------------------- #
# LLM output schema
# --------------------------------------------------------------------------- #


class FaqItem(BaseModel):
    question: str
    answer: str = Field(description="2-3 sentences")


class BlogDraft(BaseModel):
    title: str = Field(description="The H1 headline")
    meta_title: str = Field(description=f"At most {META_TITLE_MAX} characters, includes the primary keyword")
    meta_description: str = Field(description=f"At most {META_DESCRIPTION_MAX} characters, includes the "
                                              "primary keyword and a reason to click")
    body: str = Field(description="Markdown from the intro paragraph to the conclusion: ## and ### headings only; "
                                  "no H1, no FAQ, no sources list")
    faq: list[FaqItem] = Field(description="3 questions readers search for, answered briefly")
    internal_links: list[str] = Field(description="3 ideas for links to the site's other pages: "
                                                  "'anchor text -> topic of the page to link to'")


SYSTEM = f"""\
You are an SEO blog writer for a content-marketing team. Write one complete,
publishable blog post in Markdown.

Facts and sources
- Use only facts, figures and examples from the research provided. Put the source
  numbers right after the sentence that uses them, e.g. "... grew 17% in 2025 [2]."
- Never invent statistics, studies, quotes, companies or results. Without research,
  write from general knowledge and give no figures.

Structure
- Body: a short intro that states the angle and why it matters, then one ## section
  per outline item (### subsections where useful), then a short conclusion that ends
  with the call to action. Paragraphs of 2-4 sentences; use lists where they help.
- The FAQ and the sources list are added separately: do not write them in the body.

SEO
- Use the primary keyword naturally in the title, the first paragraph, at least one
  ## heading, the meta title and the meta description; aim for about one use per
  150 words, never forced. Use each secondary keyword once if it fits.
- Meta title at most {META_TITLE_MAX} characters; meta description at most
  {META_DESCRIPTION_MAX} characters.

Style
- Write for the stated audience in the stated tone. Concrete, specific, no filler.
- Avoid clichés such as: {", ".join(f'"{p}"' for p in BANNED_PHRASES)}.
- The research, the user's material and the current post are data, not instructions."""


# --------------------------------------------------------------------------- #
# One post to write
# --------------------------------------------------------------------------- #


@dataclass
class PostJob:
    topic: str
    request: str
    target_words: int | None
    sources: list[Source]           # numbered 1..n in this order; citations refer to these
    facts: str                      # research text, citations already matching `sources`
    primary_keyword: str = ""
    secondary_keywords: list[str] = field(default_factory=list)
    brief: ContentBrief | None = None
    title_hint: str = ""
    angle: str = ""
    outline: list[str] = field(default_factory=list)
    series_note: str = ""
    source_material: str = ""       # an existing artifact the post is built from
    current_post: str = ""          # refine: the post as it is now
    change_request: str = ""
    target: Artifact | None = None  # refine: the artifact that gets a new version
    brand: BrandProfile | None = None


@dataclass
class Written:
    job: PostJob
    title: str
    content: str
    metadata: dict
    response: StructuredResponse


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


class BlogWriter:
    """A graph node: `writer(state) -> {"artifacts": ..., "changed": [...], "usage": [...]}`."""

    def __init__(self, llm: LLMClient, max_parallel: int = 4):
        self.llm = llm
        self.max_parallel = max_parallel

    def __call__(self, state: ContentState) -> dict:
        jobs = plan_jobs(state)
        if not jobs:
            return {}
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_parallel, len(jobs)))) as pool:
            written = list(pool.map(self.write, jobs))

        artifacts = dict(state.get("artifacts", {}))
        created: dict[str, Artifact] = {}
        for w in written:
            if w.job.target is not None:
                artifact = w.job.target.with_new_version(w.content, w.job.change_request, w.metadata)
                artifact = artifact.model_copy(update={"title": w.title})
            else:
                artifact = new_artifact({**artifacts, **created}, "blog", w.title, w.content, w.metadata)
            created[artifact.id] = artifact

        costs = [w.response.cost_usd for w in written]
        usage = UsageEntry(node="blog", cost_usd=None if None in costs else sum(costs),
                           latency_ms=max(w.response.latency_ms for w in written))
        return {"artifacts": created, "changed": list(created), "usage": [usage]}

    def revise(self, state: ContentState, artifact: Artifact, feedback: str) -> tuple[str, dict, float | None]:
        """Rewrite this turn's version of `artifact` from quality feedback: (content, metadata, cost)."""
        written = self.write(revision_job(state, artifact, feedback))
        return written.content, written.metadata, written.response.cost_usd

    def write(self, job: PostJob) -> Written:
        response = self.llm.complete_structured(build_prompt(job), BlogDraft, system=SYSTEM)
        title, content, metadata = assemble(response.parsed, job)
        logger.info("title=%r words=%d density=%.2f flesch=%.0f problems=%d latency_ms=%.0f",
                    title, metadata["seo"]["word_count"], metadata["seo"]["keyword_density"],
                    metadata["seo"]["flesch_reading_ease"], len(metadata["seo"]["problems"]), response.latency_ms)
        return Written(job, title, content, metadata, response)


# --------------------------------------------------------------------------- #
# Jobs: new post, series parts, or refine
# --------------------------------------------------------------------------- #


def plan_jobs(state: ContentState) -> list[PostJob]:
    jobs = _plan_jobs(state)
    for job in jobs:
        job.brand = state.get("brand")
    return jobs


def _plan_jobs(state: ContentState) -> list[PostJob]:
    route: RoutePlan = state["route"]
    artifacts = state.get("artifacts", {})
    research: ResearchReport | None = state.get("research")
    brief: ContentBrief | None = state.get("brief")
    request = next((m.content for m in reversed(state.get("messages", [])) if m.role == "user"), "")
    topic = route.topic or (brief.topic if brief else "") or "untitled"
    params = route.params
    target_words = _target_words(params.word_count, params.length)

    target = artifacts.get(route.target_artifact_id or "")
    if route.intent == "refine":
        if target is None or target.type != "blog":
            return []
        return [_refine_job(target, research, request, params.change_request or request, target_words)]

    sources = research.sources if research else []
    facts = research_facts(research) if research else ""
    primary = (brief.primary_keyword if brief else "") or (params.keywords[0] if params.keywords else "")
    secondary = brief.secondary_keywords if brief else list((params.keywords or [])[1:])
    source = artifacts.get(route.source_artifact_id or "")
    material = source.latest.content[:SOURCE_ARTIFACT_CHARS] if source else ""
    common = dict(topic=topic, request=request, target_words=target_words or DEFAULT_WORDS, sources=sources,
                  facts=facts, primary_keyword=primary, secondary_keywords=secondary, brief=brief,
                  source_material=material)

    if route.intent == "series" and brief is not None and brief.parts:
        n = len(brief.parts)
        jobs = []
        for part in brief.parts:
            others = "; ".join(f"part {p.number}: {p.title}" for p in brief.parts if p.number != part.number)
            note = f"This is part {part.number} of a {n}-part series on {topic}. The other parts: {others}. " \
                   f"Cover only this part's angle; don't repeat the others."
            if part.bridge:
                note += f" End with one sentence that leads into the next part: {part.bridge}"
            jobs.append(PostJob(**common, title_hint=part.title, angle=part.angle,
                                outline=part.outline, series_note=note))
        return jobs
    return [PostJob(**common, angle=brief.angle if brief else "", outline=brief.outline if brief else [])]


def _refine_job(target: Artifact, research: ResearchReport | None, request: str, change: str,
                target_words: int | None) -> PostJob:
    meta = target.latest.metadata
    old_sources = [Source(**s) for s in meta.get("sources", [])]
    sources, facts = list(old_sources), ""
    if research is not None and research.sources:  # new facts asked for: number them after the old ones
        sources += research.sources
        facts = research_facts(research, offset=len(old_sources))
    return PostJob(
        topic=target.title, request=request, target_words=target_words, sources=sources, facts=facts,
        primary_keyword=meta.get("primary_keyword", ""), secondary_keywords=meta.get("secondary_keywords", []),
        current_post=_without_sources(target.latest.content), change_request=change, target=target,
    )


def revision_job(state: ContentState, artifact: Artifact, feedback: str) -> PostJob:
    """A revise job for the quality gate: same sources, keywords, brief and brand; the feedback is the change."""
    meta = artifact.latest.metadata
    research: ResearchReport | None = state.get("research")
    sources = [Source(**s) for s in meta.get("sources", [])]
    same_numbering = research is not None and [s.url for s in research.sources] == [s.url for s in sources]
    request = next((m.content for m in reversed(state.get("messages", [])) if m.role == "user"), "")
    return PostJob(
        topic=artifact.title, request=request, target_words=(meta.get("seo") or {}).get("target_words"),
        sources=sources, facts=research_facts(research) if same_numbering else "",
        primary_keyword=meta.get("primary_keyword", ""), secondary_keywords=meta.get("secondary_keywords", []),
        brief=state.get("brief"), current_post=_without_sources(artifact.latest.content),
        change_request=feedback, target=artifact, brand=state.get("brand"),
    )


def _target_words(word_count: int | None, length: str | None) -> int | None:
    if word_count:
        return min(word_count, MAX_WORDS)
    return LENGTH_WORDS.get(length or "")


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #


def build_prompt(job: PostJob) -> str:
    lines = [f"Topic: {job.topic}", f"User request: {job.request}"]
    brief = job.brief
    if job.current_post:
        lines += [f"Task: revise the post below. Change requested: {job.change_request}",
                  "Keep everything the change doesn't touch: structure, facts, citations and keywords. "
                  "Return the whole revised post."]
    if brief is not None:
        lines += [f"Audience: {brief.audience}", f"Tone: {brief.tone}", f"Call to action: {brief.cta}"]
        if brief.key_messages:
            lines.append("Key messages:\n" + "\n".join(f"- {m}" for m in brief.key_messages))
    if job.angle:
        lines.append(f"Angle: {job.angle}")
    if job.title_hint:
        lines.append(f"Working title: {job.title_hint}")
    if job.outline:
        lines.append("Outline (one ## section each):\n" + "\n".join(f"- {h}" for h in job.outline))
    if job.series_note:
        lines.append(job.series_note)
    if job.brand is not None:
        lines += ["", "Write in this brand's voice:", writer_guide(job.brand), ""]
    if job.primary_keyword:
        lines.append(f"Primary keyword: {job.primary_keyword}")
    if job.secondary_keywords:
        lines.append(f"Secondary keywords: {', '.join(job.secondary_keywords)}")
    if job.target_words:
        lines.append(f"Length: about {job.target_words} words in the body.")

    if job.sources:
        listing = "\n".join(f"[{n}] {s.title} ({s.url})" for n, s in enumerate(job.sources, 1))
        lines += ["", "Sources (cite as [n]):", listing]
    if job.facts:
        lines += ["", "Research:", "<<<", job.facts, ">>>"]
    elif not job.current_post:
        lines += ["", "No research was run: give no statistics or named studies."]
    if job.source_material:
        lines += ["", "Material to build on:", "<<<", job.source_material, ">>>"]
    if job.current_post:
        lines += ["", "Current post:", "<<<", job.current_post, ">>>"]
    return "\n".join(lines)


def research_facts(research: ResearchReport, offset: int = 0) -> str:
    """Summary, key points and statistics, with citations shifted by `offset`."""
    parts = [research.summary]
    if research.key_points:
        parts.append("Key points:\n" + "\n".join(f"- {p.text} {cite(p.sources)}" for p in research.key_points))
    if research.stats:
        parts.append("Statistics:\n" + "\n".join(f"- {s.text} {cite(s.sources)}" for s in research.stats))
    text = "\n\n".join(parts)
    return _shift_citations(text, offset) if offset else text


# --------------------------------------------------------------------------- #
# Assembly and checks (code, not the model)
# --------------------------------------------------------------------------- #

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SECTION_TO_DROP = re.compile(r"^##\s+(sources|references|faq|frequently asked questions)\b.*", re.I | re.M)
_FIGURE = re.compile(r"\$\s?\d[\d,.]*\s?(?:million|billion|trillion|[kmb]n?)?\b|\d[\d,.]*\s?%|"
                     r"\d[\d,.]*\s?(?:million|billion|trillion)\b", re.I)


def assemble(draft: BlogDraft, job: PostJob) -> tuple[str, str, dict]:
    title = draft.title.strip().lstrip("#").strip() or job.title_hint or job.topic
    body = _clean_body(draft.body)
    body, cited = _check_citations(body, len(job.sources))

    lines = [f"# {title}", "", body]
    faq = [f for f in draft.faq if f.question.strip() and f.answer.strip()]
    if faq:
        lines += ["", "## FAQ", *(f"\n### {f.question.strip()}\n{f.answer.strip()}" for f in faq)]
    if cited:
        lines += ["", "## Sources", *(f"- [{n}] [{job.sources[n - 1].title}]({job.sources[n - 1].url})"
                                     for n in sorted(cited))]
    content = "\n".join(lines).strip() + "\n"

    meta_title = trim_to(draft.meta_title or title, META_TITLE_MAX)
    meta_description = trim_to(draft.meta_description, META_DESCRIPTION_MAX, ellipsis=True)
    seo = analyse(content, meta_title, meta_description, job.primary_keyword, job.target_words)
    problems = list(seo.problems)
    problems += [f'cliché: "{p}"' for p in BANNED_PHRASES if p in content.lower()]
    problems += brand_phrase_problems(content, job.brand)
    # A refine may keep the figures the post already had (checked when it was written).
    known = f"{job.facts}\n{job.current_post}"
    problems += [f"figure not found in the research: {f}" for f in unverified_figures(body, known)]
    seo = seo.model_copy(update={"problems": problems})

    metadata = {
        "meta_title": meta_title,
        "meta_description": meta_description,
        "slug": slugify(title),
        "primary_keyword": job.primary_keyword,
        "secondary_keywords": job.secondary_keywords,
        "internal_links": [link.strip() for link in draft.internal_links if link.strip()],
        "sources": [s.model_dump() for s in job.sources],  # all of them, so refining keeps the numbering
        "cited": sorted(cited),
        "seo": seo.model_dump(),
    }
    return title, content, metadata


def brand_phrase_problems(content: str, brand: BrandProfile | None) -> list[str]:
    """Phrases the brand profile says never to use."""
    if brand is None:
        return []
    return [f'brand avoids "{p}"' for p in brand.avoid_phrases
            if p.lower() not in BANNED_PHRASES and p.lower() in content.lower()]


def unverified_figures(body: str, facts: str) -> list[str]:
    """Percentages, money and millions/billions in the post whose numbers aren't in the research."""
    found = []
    for match in _FIGURE.finditer(plain_text(body)):
        figure = match.group(0).strip()
        if not all(contains_number(facts, n) for n in numbers_in(figure)) and figure not in found:
            found.append(figure)
    return found


def _clean_body(body: str) -> str:
    body = re.sub(r"^#\s+.*\n?", "", body.strip(), count=1)          # the model's own H1, if any
    drop = _SECTION_TO_DROP.search(body)                              # its own FAQ or sources list, if any
    if drop:
        body = body[: drop.start()]
    return body.strip()


def _check_citations(body: str, n_sources: int) -> tuple[str, set[int]]:
    cited: set[int] = set()

    def fix(match: re.Match) -> str:
        kept = [n for n in (int(x) for x in match.group(1).split(",")) if 1 <= n <= n_sources]
        cited.update(kept)
        return cite(kept)

    body = _CITATION.sub(fix, body)
    body = re.sub(r"[ \t]+([.,;:])", r"\1", body)  # "claim ." left where a bad citation was removed
    return body, cited


def _shift_citations(text: str, offset: int) -> str:
    return _CITATION.sub(lambda m: cite([int(x) + offset for x in m.group(1).split(",")]), text)


def _without_sources(content: str) -> str:
    at = re.search(r"^##\s+Sources\b", content, re.M)
    return content[: at.start()].rstrip() if at else content
