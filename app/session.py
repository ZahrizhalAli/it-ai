"""Session lifecycle: the seam where the two memories meet.

Creating a session does three things, in this order:

1. Mint a session id, which doubles as the LangGraph thread id.
2. Read Memory 2 (this user's facts from Pinecone) and render them into a
   system message.
3. Write that system message into the thread as its first entry, so it is
   checkpointed to PostgreSQL immediately and forms the default context window
   for every turn that follows.

If no user id is supplied, step 2 is skipped entirely: no Pinecone call is
made, the prompt says the session is anonymous, and no memory tool is exposed.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage

from app import db
from app.agent import build_agent, build_system_message
from app.knowledge import Fact, load_user_facts


@dataclass(frozen=True)
class StreamEvent:
    """One thing that happened while the agent produced a reply."""

    kind: Literal["token", "tool_start", "tool_end"]
    text: str = ""
    tool_name: str = ""


@dataclass
class ChatSession:
    session_id: str
    user_id: str | None
    facts: list[Fact] = field(default_factory=list)
    _agent: Any = field(default=None, repr=False)

    # -- construction ------------------------------------------------------

    @classmethod
    def create(cls, user_id: str | None) -> ChatSession:
        """Start a new session, loading personalized knowledge if identified."""
        db.init_schema()
        user_id = (user_id or "").strip() or None
        session_id = str(uuid.uuid4())

        facts = load_user_facts(user_id) if user_id else []

        session = cls(
            session_id=session_id,
            user_id=user_id,
            facts=facts,
            _agent=build_agent(user_id, checkpointer=db.get_checkpointer()),
        )

        # The session is not written to the registry yet; that happens on the
        # first turn, so abandoned sessions never reach the sidebar.
        # Seed the thread. From here on the system message is part of the
        # checkpointed history and needs no special handling per turn.
        session._agent.update_state(
            session.config,
            {"messages": [build_system_message(user_id, facts)]},
        )
        return session

    @classmethod
    def resume(cls, session_id: str) -> ChatSession | None:
        """Reopen an existing session with the context it was created with.

        Memory 2 is not re-read here. The facts this session started with are
        already in its checkpointed system message, and reloading them would
        silently change the context of an in-flight conversation.
        """
        db.init_schema()
        record = db.get_session(session_id)
        if record is None:
            return None
        return cls(
            session_id=record.session_id,
            user_id=record.user_id,
            facts=[],
            _agent=build_agent(record.user_id, checkpointer=db.get_checkpointer()),
        )

    # -- state -------------------------------------------------------------

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.session_id}}

    @property
    def is_personalized(self) -> bool:
        return self.user_id is not None

    def history(self) -> list[tuple[str, str]]:
        """Return the visible conversation as (role, text) pairs.

        System messages, tool calls, and tool results are part of the thread but
        are not conversation, so they are filtered out here.
        """
        state = self._agent.get_state(self.config)
        messages = state.values.get("messages", []) if state.values else []

        visible: list[tuple[str, str]] = []
        for message in messages:
            text = _message_text(message)
            if not text:
                continue
            if isinstance(message, HumanMessage):
                visible.append(("user", text))
            elif isinstance(message, AIMessage):
                visible.append(("assistant", text))
        return visible

    def system_prompt(self) -> str:
        """Return the seeded system message, for inspection in the UI."""
        state = self._agent.get_state(self.config)
        messages = state.values.get("messages", []) if state.values else []
        for message in messages:
            if message.type == "system":
                return _message_text(message)
        return ""

    # -- turn --------------------------------------------------------------

    def stream(self, user_input: str) -> Iterator[StreamEvent]:
        """Run one turn, yielding tokens and tool activity as they happen."""
        db.record_turn(self.session_id, self.user_id, len(self.facts), user_input)

        stream = self._agent.stream(
            {"messages": [HumanMessage(content=user_input)]},
            self.config,
            stream_mode=["messages", "updates"],
        )

        for mode, payload in stream:
            if mode == "messages":
                chunk, metadata = payload
                if metadata.get("langgraph_node") != "model":
                    continue
                text = _message_text(chunk)
                if text:
                    yield StreamEvent(kind="token", text=text)

            elif mode == "updates":
                for node, update in (payload or {}).items():
                    if not isinstance(update, dict):
                        continue
                    for message in update.get("messages", []) or []:
                        if node == "model":
                            for call in getattr(message, "tool_calls", []) or []:
                                yield StreamEvent(
                                    kind="tool_start", tool_name=call.get("name", "tool")
                                )
                        elif node == "tools":
                            yield StreamEvent(
                                kind="tool_end",
                                tool_name=getattr(message, "name", "tool"),
                                text=_message_text(message),
                            )


def _message_text(message: Any) -> str:
    """Extract plain text from a message or chunk, whatever its content shape."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""
