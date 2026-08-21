"""Tests for the two memories, exercised through a real PostgreSQL.

The chat model is scripted and Pinecone is stubbed, so these assert our wiring
rather than any provider's behaviour.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from app import db
from app.session import ChatSession
from tests.conftest import needs_postgres

pytestmark = needs_postgres


def _reply(session: ChatSession, text: str) -> str:
    return "".join(event.text for event in session.stream(text) if event.kind == "token")


# -- Memory 2: personalized knowledge --------------------------------------


def test_creating_a_session_loads_the_users_facts(use_model, stub_memory, facts):
    use_model("hello")
    session = ChatSession.create("cal")
    assert len(session.facts) == len(facts)


def test_loaded_facts_reach_the_model_on_the_first_turn(use_model, stub_memory):
    model = use_model("hello")
    session = ChatSession.create("cal")
    _reply(session, "hi")

    system_messages = [m for m in model.seen[0] if m.type == "system"]
    assert any("allergic to peanuts" in m.content for m in system_messages)


def test_anonymous_session_never_reads_pinecone(use_model, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("anonymous session must not read Memory 2")

    monkeypatch.setattr("app.session.load_user_facts", explode)
    use_model("hello")
    session = ChatSession.create(None)
    assert session.facts == []


def test_facts_stay_fixed_for_the_life_of_a_session(use_model, stub_memory, monkeypatch):
    use_model("a", "b")
    session = ChatSession.create("cal")
    baseline = session.system_prompt()

    # Memory changes underneath us; the running session must not notice.
    monkeypatch.setattr("app.session.load_user_facts", lambda uid, limit=None: [])
    _reply(session, "hi")
    assert session.system_prompt() == baseline


# -- Memory 1: chat history -------------------------------------------------


def test_history_round_trips_through_postgres(use_model, stub_memory):
    use_model("first reply", "second reply")
    session = ChatSession.create("cal")
    _reply(session, "one")
    _reply(session, "two")

    assert session.history() == [
        ("user", "one"),
        ("assistant", "first reply"),
        ("user", "two"),
        ("assistant", "second reply"),
    ]


def test_resuming_recovers_history_and_context(use_model, stub_memory):
    use_model("hello")
    session = ChatSession.create("cal")
    _reply(session, "hi")

    resumed = ChatSession.resume(session.session_id)
    assert resumed is not None
    assert resumed.user_id == "cal"
    assert resumed.history() == session.history()
    assert "allergic to peanuts" in resumed.system_prompt()


def test_resuming_an_unknown_session_returns_none(use_model, stub_memory):
    use_model("hello")
    assert ChatSession.resume("00000000-0000-0000-0000-000000000000") is None


def test_history_hides_system_and_tool_messages(use_model, stub_memory):
    call = AIMessage(
        content="",
        tool_calls=[{"name": "remember_information", "args": {"fact": "X"}, "id": "c1"}],
    )
    use_model(call, "Done.")
    session = ChatSession.create("cal")
    _reply(session, "remember X")

    roles = [role for role, _ in session.history()]
    assert roles == ["user", "assistant"]


# -- The remember tool ------------------------------------------------------


def test_tool_writes_to_the_session_owners_memory(use_model, stub_memory):
    call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "remember_information",
                "args": {"fact": "The user lives in Jakarta"},
                "id": "c1",
            }
        ],
    )
    use_model(call, "Saved.")
    session = ChatSession.create("cal")
    _reply(session, "remember I live in Jakarta")

    assert stub_memory == [("cal", "The user lives in Jakarta")]


def test_tool_activity_is_reported_to_the_ui(use_model, stub_memory):
    call = AIMessage(
        content="",
        tool_calls=[{"name": "remember_information", "args": {"fact": "X"}, "id": "c1"}],
    )
    use_model(call, "Saved.")
    session = ChatSession.create("cal")
    events = [(e.kind, e.tool_name) for e in session.stream("remember X") if e.kind != "token"]

    assert ("tool_start", "remember_information") in events
    assert ("tool_end", "remember_information") in events


# -- Session registry -------------------------------------------------------


def test_sessions_are_listed_for_their_owner(use_model, stub_memory):
    use_model("hello")
    session = ChatSession.create("cal")
    _reply(session, "what a nice day")

    records = db.list_sessions("cal")
    assert session.session_id in {record.session_id for record in records}
    match = next(r for r in records if r.session_id == session.session_id)
    assert match.title == "what a nice day"


def test_anonymous_sessions_are_never_listed(use_model, stub_memory):
    use_model("hello")
    ChatSession.create(None)
    assert db.list_sessions(None) == []


def test_deleting_a_session_removes_it_and_its_history(use_model, stub_memory):
    use_model("hello")
    session = ChatSession.create("cal")
    _reply(session, "hi")

    db.delete_session(session.session_id)
    assert db.get_session(session.session_id) is None
    assert ChatSession.resume(session.session_id) is None
