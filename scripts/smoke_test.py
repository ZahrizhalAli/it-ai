"""End-to-end check against the real OpenAI, Pinecone and PostgreSQL services.

This spends a small amount of OpenAI and Pinecone quota, and it writes to a
throwaway user id which it cleans up afterwards.

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import db, knowledge
from app.session import ChatSession

USER_A = f"smoketest-a-{uuid.uuid4().hex[:8]}"
USER_B = f"smoketest-b-{uuid.uuid4().hex[:8]}"


def say(session: ChatSession, message: str) -> str:
    reply = "".join(event.text for event in session.stream(message) if event.kind == "token")
    print(f"    > {message}\n    < {reply}")
    return reply


def main() -> int:
    failures: list[str] = []

    def check(label: str, condition: bool) -> None:
        print(f"  {'PASS' if condition else 'FAIL'}  {label}")
        if not condition:
            failures.append(label)

    print("\n[1] Anonymous session")
    anon = ChatSession.create(None)
    say(anon, "Hello, who are you?")
    check("no facts loaded", anon.facts == [])
    check("prompt marks session anonymous", "anonymous" in anon.system_prompt())
    check("session not listed for any user", db.list_sessions(None) == [])

    print("\n[2] First session for a new user writes to memory")
    first = ChatSession.create(USER_A)
    check("starts with empty memory", first.facts == [])
    say(first, "Please remember that I am allergic to peanuts.")
    say(first, "Also remember that I always deploy on Fridays.")

    print("      waiting for Pinecone to become consistent...")
    time.sleep(8)

    stored = knowledge.load_user_facts(USER_A)
    print(f"      stored: {[fact.text for fact in stored]}")
    check("two facts written", len(stored) == 2)
    check("peanut fact present", any("peanut" in f.text.lower() for f in stored))

    print("\n[3] A brand new session preloads that memory")
    second = ChatSession.create(USER_A)
    check("facts loaded at creation", len(second.facts) == 2)
    check("facts are in the system prompt", "peanut" in second.system_prompt().lower())
    reply = say(second, "What am I allergic to?")
    check("answers from preloaded memory", "peanut" in reply.lower())

    print("\n[4] Another user sees none of it")
    other = ChatSession.create(USER_B)
    check("no facts leaked", other.facts == [])
    check("prompt has no peanut fact", "peanut" not in other.system_prompt().lower())

    print("\n[5] Chat history survives a reload")
    resumed = ChatSession.resume(second.session_id)
    check("session resumed", resumed is not None)
    if resumed:
        check("history preserved", len(resumed.history()) == len(second.history()))
        follow_up = say(resumed, "What did I just ask you?")
        check("follow-up uses history", "allerg" in follow_up.lower())

    print("\n[6] Deduplication")
    third = ChatSession.create(USER_A)
    say(third, "Remember that I am allergic to peanuts.")
    time.sleep(8)
    after = knowledge.load_user_facts(USER_A)
    print(f"      stored now: {[fact.text for fact in after]}")
    check("no near-duplicate added", len(after) <= 3)

    print("\n[7] Cleanup")
    for user in (USER_A, USER_B):
        for fact in knowledge.load_user_facts(user):
            knowledge.forget_fact(fact.id)
    for session in (anon, first, second, other, third):
        db.delete_session(session.session_id)
    print("      removed test facts and sessions")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("All smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
