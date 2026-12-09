"""One conversation with the workflow, remembered by the checkpointer.

The CLI (scripts/chat.py) and later the Streamlit app both talk to the graph
through ChatSession, so neither needs to know about LangGraph config,
thread ids or streaming.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass

from langgraph.checkpoint.memory import InMemorySaver

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import RoutePlan, Step
from contentalchemy.workflow.graph import Agent, build_graph
from contentalchemy.workflow.state import Artifact, ChatMessage, checkpoint_serializer


@dataclass
class TurnResult:
    reply: str
    steps: list[str]          # nodes that ran, in order: ["router", "research", ..., "respond"]
    route: RoutePlan
    changed: list[str]        # artifact ids created or updated this turn
    cost_usd: float | None    # this turn's LLM cost; None if any call's price is unknown


class ChatSession:
    """Send messages one at a time; state carries over between them."""

    def __init__(self, graph, thread_id: str | None = None):
        self.graph = graph
        self.thread_id = thread_id or uuid.uuid4().hex[:8]

    @classmethod
    def in_memory(cls, handler: QueryHandler, agents: dict[Step, Agent] | None = None) -> ChatSession:
        """A session whose memory lasts as long as this process."""
        checkpointer = InMemorySaver(serde=checkpoint_serializer())
        return cls(build_graph(handler, agents, checkpointer=checkpointer))

    @property
    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}}

    @property
    def state(self) -> dict:
        return self.graph.get_state(self._config).values

    @property
    def artifacts(self) -> dict[str, Artifact]:
        return self.state.get("artifacts", {})

    def send(self, text: str, on_step: Callable[[str], None] | None = None) -> TurnResult:
        """Run one turn. `on_step(node)` is called as each node finishes."""
        usage_before = len(self.state.get("usage", []))
        steps: list[str] = []
        message = ChatMessage(role="user", content=text)
        for update in self.graph.stream({"messages": [message]}, self._config, stream_mode="updates"):
            for node in update:
                steps.append(node)
                if on_step:
                    on_step(node)

        state = self.state
        turn_costs = [u.cost_usd for u in state.get("usage", [])[usage_before:]]
        return TurnResult(
            reply=state["messages"][-1].content,
            steps=steps,
            route=state["route"],
            changed=list(state.get("changed", [])),
            cost_usd=None if None in turn_costs else sum(turn_costs),
        )
