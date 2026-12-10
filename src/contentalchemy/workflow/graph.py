"""The ContentAlchemy LangGraph workflow.

    START -> router -> dispatch -> research -> dispatch -> strategist -> dispatch ─┬─> blog ─────┐
                          │                                                         ├─> linkedin ─┼─> quality -> respond -> END
                          │                                                         └─> image ────┘
                          └─> respond   (no plan: chat / clarify / refuse)

`quality` (the quality gate: judge + revise) is optional; without it writers go
straight to respond.

The router turns the latest user message into a RoutePlan; its `plan` becomes
`pending`. After the router and after each prep step, `dispatch` looks at
`pending`:

* a prep step first (research, strategist): run it next; it removes itself
  from `pending`, and dispatch runs again. Prep steps run in order because
  each needs the one before (the strategist briefs from the research).
* only writers left (blog, linkedin, image): fan out with one `Send` per
  writer. They run in parallel in one superstep; `respond` waits for all.
* nothing left: respond.

Writers never touch `pending` (parallel nodes may not all write a plain
field); `respond` clears it.
"""

from __future__ import annotations

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import ARTIFACT_PREFIX, STEP_ORDER, RouteContext, Step
from contentalchemy.workflow.state import ChatMessage, ContentState, UsageEntry

Agent = Callable[[ContentState], dict]

MAX_PRIOR_MESSAGES = 6  # earlier user messages the router sees; enough to resolve "it"
STEPS: list[Step] = list(STEP_ORDER)
PREP_STEPS: tuple[Step, ...] = ("research", "strategist")
WRITER_STEPS: tuple[Step, ...] = ("blog", "linkedin", "image")


def build_graph(handler: QueryHandler, agents: dict[Step, Agent] | None = None, checkpointer=None,
                quality: Agent | None = None):
    """Compile the workflow. `agents` defaults to the stubs; pass real agents to replace them.
    With a `quality` node (the quality gate), writers go to it and it goes to respond."""
    from contentalchemy.agents.stubs import default_agents

    agents = {**default_agents(), **(agents or {})}
    graph = StateGraph(ContentState)

    graph.add_node("router", make_router_node(handler))
    for step in PREP_STEPS:
        graph.add_node(step, _consume_step(step, agents[step]))
    for step in WRITER_STEPS:
        graph.add_node(step, agents[step])
    graph.add_node("respond", respond)
    after_writers = "respond"
    if quality is not None:
        graph.add_node("quality", quality)
        graph.add_edge("quality", "respond")
        after_writers = "quality"

    graph.add_edge(START, "router")
    for node in ("router", *PREP_STEPS):
        graph.add_conditional_edges(node, dispatch, [*STEPS, "respond"])
    for step in WRITER_STEPS:
        graph.add_edge(step, after_writers)  # runs once, after every writer sent has finished
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


def make_router_node(handler: QueryHandler) -> Agent:
    def router(state: ContentState) -> dict:
        user_messages = [m.content for m in state.get("messages", []) if m.role == "user"]
        if not user_messages:
            raise ValueError("router needs a user message in state['messages']")
        context = RouteContext(
            prior_messages=user_messages[:-1][-MAX_PRIOR_MESSAGES:],
            artifacts=[a.as_ref() for a in state.get("artifacts", {}).values()],
        )
        result = handler.route(user_messages[-1], context)
        return {
            "route": result.route,
            "pending": list(result.route.plan),
            # reset the turn fields left over from the previous message
            "research": None,
            "brief": None,
            "changed": None,
            "notices": None,
            "usage": [UsageEntry(node="router", cost_usd=result.cost_usd, latency_ms=result.latency_ms)],
        }

    return router


def dispatch(state: ContentState) -> str | list[Send]:
    """Conditional edge: the next prep step, all writers in parallel, or respond."""
    pending = state.get("pending", [])
    if not pending:
        return "respond"
    if pending[0] in PREP_STEPS:
        return pending[0]
    # Plans are in canonical order, so once the first pending step is a writer, all are.
    return [Send(step, state) for step in pending]


def _consume_step(step: Step, agent: Agent) -> Agent:
    """Run a prep agent, then mark its step done so dispatch moves on."""

    def node(state: ContentState) -> dict:
        update = agent(state)
        return {**update, "pending": [s for s in state.get("pending", []) if s != step]}

    node.__name__ = step
    return node


def respond(state: ContentState) -> dict:
    """The assistant's chat message for this turn."""
    route = state["route"]
    if route.reply:  # chat / clarify / refuse
        text = route.reply
    else:
        artifacts = state.get("artifacts", {})
        lines = []
        for artifact_id in sorted(state.get("changed", []), key=_display_order):
            a = artifacts[artifact_id]
            verb = "Created" if a.latest.version == 1 else f"Updated to v{a.latest.version}:"
            lines.append(f"- {verb} {a.id} ({a.type.replace('_', ' ')}): {a.title}{_quality_note(a)}")
        lines += [f"⚠️ {notice}" for notice in state.get("notices", [])]
        text = "\n".join(lines) if lines else "Done, but nothing new was produced."
    return {"messages": [ChatMessage(role="assistant", content=text)], "pending": []}


def _quality_note(artifact) -> str:
    quality = artifact.latest.metadata.get("quality")
    if not quality:
        return ""
    revised = {0: "", 1: ", revised once"}.get(quality["revisions"], f", revised {quality['revisions']}×")
    flag = "" if quality["passed"] else " ⚠ below the quality bar — see /show for suggestions"
    return f" — quality {quality['score']}/10{revised}{flag}"


_PREFIX_ORDER = {prefix: n for n, prefix in enumerate(ARTIFACT_PREFIX.values())}


def _display_order(artifact_id: str) -> tuple[int, int]:
    """research, blog, linkedin, image; then by number. Parallel writers finish in any order."""
    prefix, number = artifact_id.rsplit("_", 1)
    return _PREFIX_ORDER[prefix], int(number)
