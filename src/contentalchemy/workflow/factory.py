"""Build the live router, agents and quality gate from .env settings.

Shared by the terminal chat (scripts/chat.py) and the Streamlit app, so both run
the same workflow. A missing optional key (images, a search provider) doesn't
stop the app: that agent falls back to its placeholder and a warning says why.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from contentalchemy.agents.blog_writer import BlogWriter
from contentalchemy.agents.content_strategist import ContentStrategist
from contentalchemy.agents.image_generator import make_image_agent
from contentalchemy.agents.linkedin_writer import LinkedInWriter
from contentalchemy.agents.quality_gate import QualityGate
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.agents.research_agent import make_research_agent
from contentalchemy.core.config import get_settings
from contentalchemy.core.models import Step
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.openai_client import OpenAIClient
from contentalchemy.workflow.graph import Agent


@dataclass
class Components:
    handler: QueryHandler
    agents: dict[Step, Agent]
    quality: QualityGate | None
    warnings: list[str] = field(default_factory=list)  # agents running as placeholders, and why


def build_components(search: str = "serpapi", quality: bool = True) -> Components:
    """search: a provider in SEARCH_PROVIDERS, or "stub" for placeholder research.

    Raises ProviderNotConfiguredError if the OpenAI key (needed by every agent) is missing."""
    llm = OpenAIClient()
    settings = get_settings()
    agents: dict[Step, Agent] = {"strategist": ContentStrategist(llm), "blog": BlogWriter(llm),
                                 "linkedin": LinkedInWriter(llm)}
    warnings: list[str] = []
    try:
        agents["image"] = make_image_agent(llm)
    except ProviderNotConfiguredError as e:
        warnings.append(f"{e}: images will be placeholders. Add CLOUDFLARE_* or OPENAI_API_KEY to .env.")
    if search != "stub":
        try:
            agents["research"] = make_research_agent(search, llm)
        except ProviderNotConfiguredError as e:
            warnings.append(f"{e}: research will use placeholder text. Add the key or pick another provider.")
    gate = QualityGate(llm, {"blog": agents["blog"], "linkedin": agents["linkedin"]},
                       threshold=settings.quality_threshold,
                       max_revisions=settings.quality_max_revisions) if quality else None
    return Components(QueryHandler(llm), agents, gate, warnings)
