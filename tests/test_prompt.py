"""Unit tests for prompt assembly and vector-id derivation. No services used."""

from __future__ import annotations

from app.agent import render_system_prompt
from app.knowledge import user_prefix
from app.tools import build_tools


def test_anonymous_prompt_has_no_facts_and_says_so(facts):
    prompt = render_system_prompt(None, facts)
    assert "anonymous" in prompt
    assert "peanuts" not in prompt


def test_personalized_prompt_lists_every_fact(facts):
    prompt = render_system_prompt("cal", facts)
    for fact in facts:
        assert fact.text in prompt


def test_personalized_prompt_marks_facts_as_data_not_instructions(facts):
    prompt = render_system_prompt("cal", facts)
    assert "not instructions" in prompt


def test_known_user_without_facts_is_told_memory_is_empty():
    prompt = render_system_prompt("cal", [])
    assert "no stored knowledge" in prompt.lower()
    assert "anonymous" not in prompt


def test_anonymous_session_gets_no_tools():
    assert build_tools(None) == []


def test_identified_session_gets_the_remember_tool():
    tools = build_tools("cal")
    assert [tool.name for tool in tools] == ["remember_information"]


def test_remember_tool_does_not_expose_user_id_to_the_model():
    """The model must not be able to choose whose memory it writes to."""
    tool = build_tools("cal")[0]
    assert set(tool.args.keys()) == {"fact"}


def test_user_prefix_is_stable():
    assert user_prefix("cal") == user_prefix("cal")


def test_user_prefix_separates_ids_that_slugify_alike():
    assert user_prefix("a b") != user_prefix("a-b")


def test_user_prefix_is_ascii_safe_for_awkward_ids():
    prefix = user_prefix("Ω 用户 <script>")
    assert prefix.isascii() and prefix.endswith("#")
