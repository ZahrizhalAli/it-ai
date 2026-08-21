"""Test fixtures.

The tests that touch chat history need a real PostgreSQL, because the whole
point of Memory 1 is that it round-trips through the database. Point
`TEST_DATABASE_URL` at a throwaway database, for example:

    createdb airawata_test
    export TEST_DATABASE_URL=postgresql://localhost:5432/airawata_test

Tests that need it are skipped when it is unset. Nothing here calls OpenAI or
Pinecone: the chat model is scripted and Memory 2 is stubbed, so the suite is
free to run and deterministic.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
os.environ.setdefault("PINECONE_API_KEY", "pc-test-not-used")

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "")
if TEST_DATABASE_URL:
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
else:
    os.environ.setdefault("DATABASE_URL", "postgresql://localhost:5432/unused")

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.knowledge import Fact

needs_postgres = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="set TEST_DATABASE_URL to run tests that persist chat history",
)


class ScriptedChatModel(BaseChatModel):
    """Returns a fixed sequence of AIMessages and records what it was sent."""

    script: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        message = self.script.pop(0) if self.script else AIMessage(content="(exhausted)")
        return ChatResult(generations=[ChatGeneration(message=message)])


def scripted(*messages: Any) -> ScriptedChatModel:
    script = [AIMessage(content=m) if isinstance(m, str) else m for m in messages]
    return ScriptedChatModel(script=script, seen=[])


@pytest.fixture
def facts() -> list[Fact]:
    now = datetime.now(tz=UTC)
    return [
        Fact("fact-1", "The user is allergic to peanuts", now),
        Fact("fact-2", "The user prefers Python over Go", now),
    ]


@pytest.fixture
def use_model(monkeypatch):
    """Install a scripted chat model and return it."""

    def _install(*messages: Any) -> ScriptedChatModel:
        model = scripted(*messages)
        monkeypatch.setattr("app.agent.build_model", lambda: model)
        return model

    return _install


@pytest.fixture
def stub_memory(monkeypatch, facts):
    """Stub Memory 2 so no Pinecone call is made. Returns the write log."""
    written: list[tuple[str, str]] = []

    def fake_save(user_id: str, text: str):
        written.append((user_id, text))
        return Fact(f"new-{len(written)}", text, datetime.now(tz=UTC)), True

    class FakeKnowledge:
        save_fact = staticmethod(fake_save)

    monkeypatch.setattr("app.session.load_user_facts", lambda uid, limit=None: list(facts))
    monkeypatch.setattr("app.tools.knowledge", FakeKnowledge)
    return written
