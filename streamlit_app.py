"""Streamlit front end.

    streamlit run streamlit_app.py

This entrypoint lives at the project root rather than inside `app/` on purpose.
`streamlit run` puts the *script's own directory* on `sys.path`, so an
entrypoint at `app/streamlit_app.py` could not import the `app` package it
belongs to. Keeping it here also matches what Streamlit Community Cloud looks
for by default.
"""

from __future__ import annotations

import streamlit as st

from app import db, knowledge
from app.config import ConfigError, get_settings
from app.session import ChatSession

st.set_page_config(page_title="Airawata", page_icon="🐘", layout="centered")

TOOL_LABELS = {"remember_information": "long-term memory"}


# --------------------------------------------------------------------------
# Cached reads
# --------------------------------------------------------------------------


@st.cache_data(ttl=60, show_spinner=False)
def cached_facts(user_id: str) -> list[knowledge.Fact]:
    """Pinecone reads are a network round trip, so they are worth caching.

    The session list is deliberately *not* cached: it changes on every turn,
    and a stale list means a conversation the user just started is missing from
    their sidebar.
    """
    return knowledge.load_user_facts(user_id)


def refresh_caches() -> None:
    cached_facts.clear()


# --------------------------------------------------------------------------
# Session wiring
# --------------------------------------------------------------------------


def current_session() -> ChatSession:
    return st.session_state.chat


def start_session(user_id: str | None) -> None:
    st.session_state.chat = ChatSession.create(user_id)
    refresh_caches()


def start_session_or_report(user_id: str | None) -> None:
    """Start a session, or explain why it could not start and halt the render.

    Creating a personalized session reads Pinecone, so this is the one place a
    memory outage reaches the user directly. On failure the previous session is
    left intact and the page stops here rather than unwinding into a traceback.
    """
    try:
        start_session(user_id)
    except Exception as exc:
        st.error(
            f"Could not start a session for {user_id!r}: {exc}\n\n"
            "Long-term memory is unreachable. Check PINECONE_API_KEY, or clear "
            "the User ID to carry on with an anonymous chat."
        )
        st.stop()
    st.rerun()


def open_session(session_id: str) -> None:
    resumed = ChatSession.resume(session_id)
    if resumed is None:
        st.warning("That conversation no longer exists.")
        return
    st.session_state.chat = resumed


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------


def render_sidebar() -> None:
    session = current_session()

    with st.sidebar:
        st.subheader("Who are you?")
        user_id = st.text_input(
            "User ID",
            value=session.user_id or "",
            placeholder="leave empty for an anonymous chat",
            help=(
                "Personalized knowledge is stored in Pinecone under this ID. "
                "Leave it empty and the session gets no long-term memory."
            ),
        ).strip()

        # Changing identity always starts a fresh session: the personalized
        # context is fixed for the life of a session, so it cannot be swapped
        # underneath an ongoing conversation.
        if (user_id or None) != session.user_id:
            start_session_or_report(user_id or None)

        if st.button("New chat", use_container_width=True, type="primary"):
            start_session_or_report(session.user_id)

        st.divider()
        render_context_panel(session)

        if session.user_id:
            st.divider()
            render_history_panel(session)
            st.divider()
            render_memory_panel(session)


def render_context_panel(session: ChatSession) -> None:
    st.subheader("This session")
    if not session.user_id:
        st.info(
            "Anonymous session. No personalized knowledge was loaded, and "
            "nothing said here will be remembered after the conversation ends."
        )
    else:
        loaded = db.get_session(session.session_id)
        count = loaded.fact_count if loaded else len(session.facts)
        if count:
            st.success(f"{count} fact(s) loaded into the context window.")
        else:
            st.info("No stored knowledge for this user yet. Ask me to remember something.")

    with st.expander("Inspect system prompt"):
        st.code(session.system_prompt() or "(empty)", language="markdown")
    st.caption(f"Session `{session.session_id[:8]}`")


def render_history_panel(session: ChatSession) -> None:
    st.subheader("Past conversations")
    records = db.list_sessions(session.user_id)
    if not records:
        st.caption("Nothing yet.")
        return

    for record in records:
        is_current = record.session_id == session.session_id
        label = f"{'▸ ' if is_current else ''}{record.title}"
        columns = st.columns([5, 1])
        if columns[0].button(
            label,
            key=f"open-{record.session_id}",
            use_container_width=True,
            disabled=is_current,
            help=record.last_active_at.strftime("Last active %Y-%m-%d %H:%M"),
        ):
            open_session(record.session_id)
            st.rerun()
        if columns[1].button("🗑", key=f"del-{record.session_id}", help="Delete"):
            db.delete_session(record.session_id)
            refresh_caches()
            if is_current:
                start_session(session.user_id)
            st.rerun()


def render_memory_panel(session: ChatSession) -> None:
    st.subheader("Long-term memory")
    st.caption(
        "Everything stored for this user right now. New sessions start with this."
    )

    if st.button("Refresh", use_container_width=True):
        refresh_caches()
        st.rerun()

    try:
        facts = cached_facts(session.user_id)
    except Exception as exc:
        st.error(f"Could not read Pinecone: {exc}")
        return

    if not facts:
        st.caption("Empty.")
        return

    for fact in facts:
        columns = st.columns([6, 1])
        columns[0].markdown(f"{fact.text}  \n:gray[:small[{fact.created_at_label}]]")
        if columns[1].button("🗑", key=f"forget-{fact.id}", help="Forget this"):
            knowledge.forget_fact(fact.id)
            refresh_caches()
            st.rerun()


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------


def render_conversation(session: ChatSession) -> None:
    for role, text in session.history():
        with st.chat_message(role):
            st.markdown(text)


def handle_turn(session: ChatSession, prompt: str) -> None:
    # The sidebar has already been drawn by the time we get here, so note
    # whether this turn is the one that puts the conversation on the record.
    is_first_turn = db.get_session(session.session_id) is None

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        tool_slot = st.empty()
        text_slot = st.empty()
        answer = ""
        used_memory = False

        try:
            for event in session.stream(prompt):
                if event.kind == "token":
                    answer += event.text
                    text_slot.markdown(answer + "▌")
                elif event.kind == "tool_start":
                    label = TOOL_LABELS.get(event.tool_name, event.tool_name)
                    tool_slot.caption(f"Writing to {label}...")
                elif event.kind == "tool_end":
                    used_memory = True
                    tool_slot.caption(event.text)
        except Exception as exc:
            text_slot.empty()
            st.error(f"The agent failed on this turn: {exc}")
            return

        text_slot.markdown(answer)

    if used_memory:
        refresh_caches()

    # Either the conversation list or the memory list in the sidebar is now out
    # of date, and the sidebar was rendered before this turn ran.
    if used_memory or is_first_turn:
        st.rerun()


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def main() -> None:
    st.title("🐘 Airawata")
    st.caption("A chatbot that remembers the conversation, and remembers you.")

    try:
        get_settings()
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()

    if "chat" not in st.session_state:
        try:
            start_session(None)
        except Exception as exc:
            st.error(
                f"Could not reach PostgreSQL or Pinecone: {exc}\n\n"
                "Check DATABASE_URL and PINECONE_API_KEY in your .env, then reload."
            )
            st.stop()

    render_sidebar()

    session = current_session()
    render_conversation(session)

    prompt = st.chat_input("Ask something, or tell me what to remember")
    if prompt:
        handle_turn(session, prompt)


main()
