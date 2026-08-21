"""End-to-end tests that drive the real Streamlit app headlessly.

These exercise the app exactly as a browser would: they run the script, type
into the chat box, click sidebar buttons, and read the rendered output. Only
the chat model and Pinecone are stubbed.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app.knowledge import Fact
from tests.conftest import needs_postgres, scripted

pytestmark = [needs_postgres, pytest.mark.usefixtures("stub_streamlit_services")]

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
TIMEOUT = 30


@pytest.fixture
def stub_streamlit_services(monkeypatch, facts):
    """Stub the two external services the UI reads on load."""
    monkeypatch.setattr("app.session.load_user_facts", lambda uid, limit=None: list(facts))
    monkeypatch.setattr("app.knowledge.load_user_facts", lambda uid, limit=None: list(facts))
    monkeypatch.setattr("app.agent.build_model", lambda: scripted("Hello from the assistant."))
    # Streamlit's data cache is global and would otherwise leak between tests.
    import streamlit as st

    st.cache_data.clear()


def run_app() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=TIMEOUT)
    app.run()
    return app


def sidebar_text(app: AppTest) -> str:
    parts = []
    for element in app.sidebar:
        for attribute in ("value", "body", "label"):
            value = getattr(element, attribute, None)
            if isinstance(value, str):
                parts.append(value)
    return "\n".join(parts)


def test_app_starts_anonymous(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("the default anonymous session must not read Pinecone")

    monkeypatch.setattr("app.session.load_user_facts", explode)

    app = run_app()
    assert not app.exception
    assert "Anonymous session" in sidebar_text(app)


def test_chatting_anonymously_renders_the_reply():
    app = run_app()
    app.chat_input[0].set_value("hello there").run()

    assert not app.exception
    rendered = [m.value for m in app.markdown]
    assert "hello there" in rendered
    assert "Hello from the assistant." in rendered


def test_entering_a_user_id_loads_personalized_knowledge():
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()

    assert not app.exception
    assert "2 fact(s) loaded into the context window." in sidebar_text(app)


def test_personalized_facts_are_visible_in_the_system_prompt():
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()

    prompts = [element.value for element in app.sidebar.code]
    assert any("allergic to peanuts" in prompt for prompt in prompts)


def test_conversation_survives_a_rerun():
    app = run_app()
    app.chat_input[0].set_value("first question").run()
    app.run()  # a plain rerun, as any widget interaction would cause

    assert not app.exception
    rendered = [m.value for m in app.markdown]
    assert "first question" in rendered
    assert "Hello from the assistant." in rendered


def test_switching_user_starts_a_fresh_conversation():
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()
    app.chat_input[0].set_value("remember this chat").run()
    assert "remember this chat" in [m.value for m in app.markdown]

    app.sidebar.text_input[0].set_value("dana").run()

    assert not app.exception
    assert "remember this chat" not in [m.value for m in app.markdown]


def test_new_chat_button_clears_the_transcript():
    app = run_app()
    app.chat_input[0].set_value("something old").run()
    assert "something old" in [m.value for m in app.markdown]

    app.sidebar.button[0].click().run()

    assert not app.exception
    assert "something old" not in [m.value for m in app.markdown]


def test_past_conversations_are_listed_for_an_identified_user():
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()
    app.chat_input[0].set_value("a memorable question").run()
    app.run()

    labels = [button.label for button in app.sidebar.button]
    assert any("a memorable question" in label for label in labels)


def test_unused_sessions_never_reach_the_sidebar():
    """Switching user or clicking New chat must not leave empty entries behind."""
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()

    for _ in range(3):
        app.sidebar.button[0].click().run()  # New chat

    assert not app.exception
    assert not any("New chat" == button.label for button in app.sidebar.button[1:])


def test_a_new_conversation_appears_immediately_after_its_first_message():
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()
    app.chat_input[0].set_value("brand new topic").run()

    assert not app.exception
    labels = [button.label for button in app.sidebar.button]
    assert any("brand new topic" in label for label in labels)


def test_memory_panel_lists_stored_facts():
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()

    text = sidebar_text(app)
    assert "allergic to peanuts" in text
    assert "prefers Python over Go" in text


def test_tool_use_is_surfaced_and_writes_memory(monkeypatch, stub_memory):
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
    monkeypatch.setattr("app.agent.build_model", lambda: scripted(call, "Noted."))

    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()
    app.chat_input[0].set_value("remember I live in Jakarta").run()

    assert not app.exception
    assert stub_memory == [("cal", "The user lives in Jakarta")]
    assert "Noted." in [m.value for m in app.markdown]


def test_a_failing_turn_shows_an_error_instead_of_crashing(monkeypatch):
    def explode(self, *args, **kwargs):
        raise RuntimeError("provider is down")

    monkeypatch.setattr("app.session.ChatSession.stream", explode)

    app = run_app()
    app.chat_input[0].set_value("hello").run()

    assert not app.exception, "a provider failure must not take the page down"
    assert any("provider is down" in error.value for error in app.error)


def test_pinecone_being_down_does_not_take_the_page_down(monkeypatch):
    """Entering a user ID reads Pinecone. An outage must not crash the app."""

    def explode(*args, **kwargs):
        raise RuntimeError("pinecone is unreachable")

    monkeypatch.setattr("app.session.load_user_facts", explode)

    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()

    assert not app.exception
    assert any("pinecone is unreachable" in error.value for error in app.error)


def test_missing_configuration_is_reported_not_raised(monkeypatch):
    from app.config import ConfigError

    def explode():
        raise ConfigError("Missing required environment variable 'OPENAI_API_KEY'.")

    # Patch the source module: AppTest re-executes the script, so it rebinds
    # its own names from app.config on every run.
    monkeypatch.setattr("app.config.get_settings", explode)

    app = run_app()
    assert not app.exception
    assert any("OPENAI_API_KEY" in error.value for error in app.error)


def test_forgetting_a_fact_calls_through_to_pinecone(monkeypatch):
    forgotten: list[str] = []
    monkeypatch.setattr(
        "app.knowledge.forget_fact", lambda fact_id: forgotten.append(fact_id)
    )

    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()

    forget_buttons = [b for b in app.sidebar.button if (b.key or "").startswith("forget-")]
    assert forget_buttons, "expected a forget button per stored fact"
    forget_buttons[0].click().run()

    assert not app.exception
    assert forgotten == ["fact-1"]


def test_deleting_a_conversation_removes_it_from_the_sidebar():
    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()
    app.chat_input[0].set_value("delete me later").run()
    app.run()

    delete_buttons = [b for b in app.sidebar.button if (b.key or "").startswith("del-")]
    assert delete_buttons
    delete_buttons[0].click().run()

    assert not app.exception
    labels = [button.label for button in app.sidebar.button]
    assert not any("delete me later" in label for label in labels)


def test_facts_are_read_once_per_session_not_once_per_turn(monkeypatch):
    calls: list[str] = []

    def counting_load(user_id, limit=None):
        calls.append(user_id)
        return [Fact("f1", "The user is allergic to peanuts", datetime.now(tz=UTC))]

    monkeypatch.setattr("app.session.load_user_facts", counting_load)

    app = run_app()
    app.sidebar.text_input[0].set_value("cal").run()
    assert len(calls) == 1

    app.chat_input[0].set_value("one").run()
    app.chat_input[0].set_value("two").run()

    assert not app.exception
    assert len(calls) == 1, f"Memory 2 should load once per session, loaded {len(calls)} times"
