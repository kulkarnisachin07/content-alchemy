"""The ContentAlchemy LangGraph workflow.

    START -> router -> dispatch -> research -> dispatch -> strategist -> ... -> respond -> END
                          \\______________________________________________/
                                    (no plan: chat / clarify / refuse)

The router turns the latest user message into a RoutePlan; its `plan` becomes
`pending`. After the router and after every agent, `dispatch` sends the graph
to `pending[0]`, or to `respond` once nothing is left. Each agent removes its
own step from `pending`.

Steps run one after another for now; writers fan out in parallel in C2.
"""

from __future__ import annotations

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import STEP_ORDER, RouteContext, Step
from contentalchemy.workflow.state import ChatMessage, ContentState, UsageEntry

Agent = Callable[[ContentState], dict]

MAX_PRIOR_MESSAGES = 6  # earlier user messages the router sees; enough to resolve "it"
STEPS: list[Step] = list(STEP_ORDER)


def build_graph(handler: QueryHandler, agents: dict[Step, Agent] | None = None, checkpointer=None):
    """Compile the workflow. `agents` defaults to the stubs; pass real agents to replace them."""
    from contentalchemy.agents.stubs import default_agents

    agents = {**default_agents(), **(agents or {})}
    graph = StateGraph(ContentState)

    graph.add_node("router", make_router_node(handler))
    for step in STEPS:
        graph.add_node(step, _consume_step(step, agents[step]))
    graph.add_node("respond", respond)

    graph.add_edge(START, "router")
    for node in ("router", *STEPS):
        graph.add_conditional_edges(node, dispatch, [*STEPS, "respond"])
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
            "usage": [UsageEntry(node="router", cost_usd=result.cost_usd, latency_ms=result.latency_ms)],
        }

    return router


def dispatch(state: ContentState) -> str:
    """Conditional edge: the next plan step, or respond when the plan is done."""
    pending = state.get("pending", [])
    return pending[0] if pending else "respond"


def _consume_step(step: Step, agent: Agent) -> Agent:
    """Run the agent, then mark its step done so dispatch moves on."""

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
        for artifact_id in state.get("changed", []):
            a = artifacts[artifact_id]
            verb = "Created" if a.latest.version == 1 else f"Updated to v{a.latest.version}:"
            lines.append(f"- {verb} {a.id} ({a.type.replace('_', ' ')}): {a.title}")
        text = "\n".join(lines) if lines else "Done, but nothing new was produced."
    return {"messages": [ChatMessage(role="assistant", content=text)]}
