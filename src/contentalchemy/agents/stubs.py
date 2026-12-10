"""Stub agents: no LLM or API calls, placeholder text only.

They let the graph run end to end before the real agents exist (Milestone D).
Each agent is a function `state -> partial state update`, the same signature
the real agents will have, so swapping one in is a one-line change in
`build_graph(agents=...)`.

The writers already implement the artifact rules the real ones must follow:
refine adds a version to the target, series writes n_parts artifacts,
num_variants writes that many LinkedIn posts.
"""

from __future__ import annotations

from contentalchemy.core.models import ArtifactType, Step
from contentalchemy.workflow.state import (
    Artifact,
    ContentBrief,
    ContentState,
    ResearchReport,
    Source,
    new_artifact,
)

STEP_ARTIFACT: dict[Step, ArtifactType] = {"blog": "blog", "linkedin": "linkedin_post", "image": "image"}


def research(state: ContentState) -> dict:
    topic = _topic(state)
    report = ResearchReport(
        topic=topic,
        summary=f"[stub] research summary on {topic}",
        sources=[Source(title="[stub] example source", url="https://example.com")],
    )
    return {"research": report}


def strategist(state: ContentState) -> dict:
    route, topic = state["route"], _topic(state)
    brief = ContentBrief(topic=topic, angle=f"[stub] angle on {topic}", outline=["[stub] intro", "[stub] body"])
    update: dict = {"brief": brief}
    if route.intent == "research":  # a research request ends with a formatted report
        report = state.get("research")
        # Until the real strategist exists, the report is shown as the research agent wrote it.
        content = report.to_markdown() if report else f"[stub] research report on {topic}"
        artifact = new_artifact(state.get("artifacts", {}), "research_report", f"Research: {topic}", content)
        update |= {"artifacts": {artifact.id: artifact}, "changed": [artifact.id]}
    return update


def make_writer(step: Step):
    """A stub writer for blog / linkedin / image."""
    artifact_type = STEP_ARTIFACT[step]

    def write(state: ContentState) -> dict:
        route, artifacts = state["route"], state.get("artifacts", {})
        target = artifacts.get(route.target_artifact_id or "")

        if route.intent == "refine" and target is not None and target.type == artifact_type:
            change = route.params.change_request
            updated = target.with_new_version(f"{target.latest.content}\n[stub] revised: {change}", change)
            return {"artifacts": {updated.id: updated}, "changed": [updated.id]}

        created: dict[str, Artifact] = {}
        for title in _titles(state, step):
            source = f" (from {route.source_artifact_id})" if route.source_artifact_id else ""
            artifact = new_artifact({**artifacts, **created}, artifact_type, title, f"[stub] {step}{source}: {title}")
            created[artifact.id] = artifact
        return {"artifacts": created, "changed": list(created)}

    write.__name__ = step
    return write


def default_agents() -> dict[Step, callable]:
    return {
        "research": research,
        "strategist": strategist,
        "blog": make_writer("blog"),
        "linkedin": make_writer("linkedin"),
        "image": make_writer("image"),
    }


def _topic(state: ContentState) -> str:
    route = state["route"]
    if route.topic:
        return route.topic
    source = state.get("artifacts", {}).get(route.source_artifact_id or "")
    return source.title if source else "untitled"


def _titles(state: ContentState, step: Step) -> list[str]:
    """One title per artifact to create: n_parts for a series, num_variants for LinkedIn."""
    route, topic, brief = state["route"], _topic(state), state.get("brief")
    if route.intent == "series" and brief is not None and brief.parts:  # the strategist's series plan
        return [part.title for part in brief.parts]
    if route.intent == "series" and route.params.n_parts:
        return [f"{topic} (part {i})" for i in range(1, route.params.n_parts + 1)]
    if step == "linkedin" and route.params.num_variants:
        return [f"{topic} (option {i})" for i in range(1, route.params.num_variants + 1)]
    return [topic]
