"""Agent tools.

The only tool is `remember_information`, which writes a fact to Memory 2.

`user_id` is deliberately *not* a parameter of the tool. If the model filled it
in, then a hallucination or a prompt injection carried in conversation text
could write into another person's memory. Instead the identity is captured in a
closure when the agent is built for a session, so the model can choose *what*
to remember but never *whose* memory to write.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from app import knowledge

REMEMBER_DESCRIPTION = """\
Save a durable fact about the user to long-term memory.

Use this when the user explicitly asks you to remember something, or when they
share a stable preference, personal detail, or working constraint that would be
useful in future conversations.

Do not use it for passing context that only matters in this conversation, for
questions, or for anything the user has asked you to keep private.

Write the fact as a single self-contained sentence in the third person, because
future sessions will read it without any surrounding conversation. For example,
write "The user is allergic to peanuts" rather than "allergic to peanuts".\
"""


def build_remember_tool(user_id: str) -> BaseTool:
    """Return a `remember_information` tool bound to one user's memory."""

    @tool("remember_information", description=REMEMBER_DESCRIPTION)
    def remember_information(fact: str) -> str:
        """Save a durable fact about the user to long-term memory."""
        try:
            stored, is_new = knowledge.save_fact(user_id, fact)
        except ValueError as exc:
            return f"Could not save that: {exc}"
        except Exception as exc:  # surface the failure to the model, do not crash the turn
            return (
                f"Memory is unavailable right now ({exc.__class__.__name__}). "
                "The fact was not saved."
            )

        if not is_new:
            return f"Already in long-term memory, nothing to add: {stored.text!r}"
        return (
            f"Saved to long-term memory: {stored.text!r}. "
            "It will be part of the context in future sessions."
        )

    return remember_information


def build_tools(user_id: str | None) -> list[BaseTool]:
    """Return the toolset for a session.

    An anonymous session gets no memory tool at all. Offering a tool that can
    only ever fail wastes tokens and invites the model to promise the user
    something it cannot deliver.
    """
    if not user_id:
        return []
    return [build_remember_tool(user_id)]
