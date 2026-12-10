"""One conversation with the workflow, remembered by the checkpointer.

The CLI (scripts/chat.py) and later the Streamlit app both talk to the graph
through ChatSession, so neither needs to know about LangGraph config,
thread ids or streaming.

Memory: `ChatSession.persistent` saves every step to SQLite, so a session can
be resumed after a restart by its thread id; `ChatSession.in_memory` forgets
everything when the process ends (used by tests).
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.brand import BrandProfile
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

    def __init__(self, graph, thread_id: str | None = None, connection: sqlite3.Connection | None = None):
        self.graph = graph
        self.thread_id = thread_id or uuid.uuid4().hex[:8]
        self._connection = connection
        self._brand_change: list[BrandProfile | None] = []  # applied with the next message

    @property
    def brand(self) -> BrandProfile | None:
        """The brand in use: one set since the last message, else the saved one."""
        return self._brand_change[-1] if self._brand_change else self.state.get("brand")

    def set_brand(self, brand: BrandProfile | None) -> None:
        """Write as this brand from the next message on (None = neutral voice). Saved with the session."""
        self._brand_change = [brand]

    @classmethod
    def in_memory(cls, handler: QueryHandler, agents: dict[Step, Agent] | None = None,
                  quality: Agent | None = None) -> ChatSession:
        """A session whose memory lasts as long as this process."""
        checkpointer = InMemorySaver(serde=checkpoint_serializer())
        return cls(build_graph(handler, agents, checkpointer=checkpointer, quality=quality))

    @classmethod
    def persistent(
        cls,
        handler: QueryHandler,
        db_path: str | Path,
        thread_id: str | None = None,
        agents: dict[Step, Agent] | None = None,
        quality: Agent | None = None,
    ) -> ChatSession:
        """A session saved to SQLite. Pass the thread_id of an earlier session to resume it."""
        connection = open_db(db_path)
        checkpointer = SqliteSaver(connection, serde=checkpoint_serializer())
        return cls(build_graph(handler, agents, checkpointer=checkpointer, quality=quality), thread_id, connection)

    @property
    def is_new(self) -> bool:
        """True until the first message of this thread is saved."""
        return not self.state.get("messages")

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @property
    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}}

    @property
    def state(self) -> dict:
        return self.graph.get_state(self._config).values

    @property
    def artifacts(self) -> dict[str, Artifact]:
        return self.state.get("artifacts", {})

    def save_edit(self, artifact_id: str, content: str, note: str = "edited by hand") -> Artifact:
        """Save the user's own edit as a new version of an artifact (nothing is overwritten).

        Metadata (sources, image path, ...) is carried over, minus the reports that described
        the old text (quality, SEO, LinkedIn checks), since they no longer apply."""
        artifact = self.artifacts.get(artifact_id)
        if artifact is None:
            raise KeyError(f"no artifact {artifact_id}")
        if content == artifact.latest.content:
            return artifact
        stale = {"quality", "seo", "report"}
        metadata = {k: v for k, v in artifact.latest.metadata.items() if k not in stale}
        updated = artifact.with_new_version(content, note, metadata)
        self.graph.update_state(self._config, {"artifacts": {artifact_id: updated}}, as_node="respond")
        return updated

    def send(self, text: str, on_step: Callable[[str], None] | None = None) -> TurnResult:
        """Run one turn. `on_step(node)` is called as each node finishes."""
        usage_before = len(self.state.get("usage", []))
        steps: list[str] = []
        message = ChatMessage(role="user", content=text)
        turn_input: dict = {"messages": [message]}
        if self._brand_change:
            turn_input["brand"] = self._brand_change.pop()
        for update in self.graph.stream(turn_input, self._config, stream_mode="updates"):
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


# --------------------------------------------------------------------------- #
# Saved sessions
# --------------------------------------------------------------------------- #


@dataclass
class SessionInfo:
    thread_id: str
    updated: str            # ISO timestamp of the latest checkpoint
    turns: int              # user messages
    artifacts: int
    last_message: str       # latest user message, for picking the right session


def open_db(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # LangGraph runs parallel nodes in worker threads, so the connection is shared across threads.
    return sqlite3.connect(path, check_same_thread=False)


def list_sessions(db_path: str | Path) -> list[SessionInfo]:
    """Saved sessions, most recently used first."""
    if not Path(db_path).exists():
        return []
    connection = open_db(db_path)
    try:
        checkpointer = SqliteSaver(connection, serde=checkpoint_serializer())
        latest: dict[str, SessionInfo] = {}
        for saved in checkpointer.list(None):
            thread_id = saved.config["configurable"]["thread_id"]
            updated = saved.checkpoint["ts"]
            if thread_id in latest and latest[thread_id].updated >= updated:
                continue
            values = saved.checkpoint["channel_values"]
            user_messages = [m.content for m in values.get("messages", []) if m.role == "user"]
            latest[thread_id] = SessionInfo(
                thread_id=thread_id,
                updated=updated,
                turns=len(user_messages),
                artifacts=len(values.get("artifacts", {})),
                last_message=user_messages[-1] if user_messages else "",
            )
        return sorted(latest.values(), key=lambda info: info.updated, reverse=True)
    finally:
        connection.close()
