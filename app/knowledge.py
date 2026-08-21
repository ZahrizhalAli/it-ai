"""Pinecone layer: Memory 2, the user's personalized long-term knowledge.

Every fact is one vector. Its metadata always carries `user_id`, which is what
scopes reads and writes to a single person.

Vector ids are additionally prefixed with a stable, ASCII-safe slug derived
from the user id. That prefix is what lets us *enumerate* a user's facts
exactly (`index.list(prefix=...)`) instead of approximating the set with a
similarity search against an arbitrary query. Loading personalized knowledge at
session start is a "give me everything I know about this person" operation, not
a semantic lookup, so enumeration is the right primitive. The `user_id`
metadata filter is still used for the similarity searches that do happen, such
as the duplicate check on write.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

from app.config import get_settings

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_PREFIX_SEPARATOR = "#"


@dataclass(frozen=True)
class Fact:
    """One remembered statement about a user."""

    id: str
    text: str
    created_at: datetime

    @property
    def created_at_label(self) -> str:
        # Timestamps are stored in UTC, so say so rather than letting a reader
        # in another timezone assume it is local.
        return self.created_at.strftime("%Y-%m-%d %H:%M UTC")


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """Return the embedding client, shortened to match the index if configured.

    `dimensions` is only sent when it differs from the model's native width,
    because models that cannot be shortened reject the argument outright.
    """
    settings = get_settings()
    extra = {}
    if settings.embedding_dimensions != settings.native_embedding_dimensions:
        extra["dimensions"] = settings.embedding_dimensions
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        **extra,
    )


@lru_cache(maxsize=1)
def get_client() -> Pinecone:
    return Pinecone(api_key=get_settings().pinecone_api_key)


@lru_cache(maxsize=1)
def get_index():
    """Return the Pinecone index handle, creating the index if it is absent."""
    settings = get_settings()
    client = get_client()

    if not client.has_index(settings.pinecone_index):
        client.create_index(
            name=settings.pinecone_index,
            dimension=settings.embedding_dimensions,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )
        # Index creation is asynchronous; block until it accepts traffic.
        while not client.describe_index(settings.pinecone_index).status["ready"]:
            time.sleep(1)

    return client.Index(settings.pinecone_index)


def user_prefix(user_id: str) -> str:
    """Return the vector-id prefix that identifies one user's facts.

    The readable slug keeps the Pinecone console browsable; the hash suffix
    guarantees two different user ids can never collapse onto the same prefix
    after slugification (`a b` and `a-b` would otherwise collide).
    """
    slug = _SLUG_RE.sub("-", user_id).strip("-")[:48] or "user"
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:8]
    return f"{slug}-{digest}{_PREFIX_SEPARATOR}"


def load_user_facts(user_id: str, limit: int | None = None) -> list[Fact]:
    """Load a user's remembered facts, newest first.

    This is the call that populates the default context window when a session
    is created. Returns an empty list for a user with no stored knowledge.
    """
    if not user_id:
        return []

    limit = limit or get_settings().max_facts_in_context
    index = get_index()
    prefix = user_prefix(user_id)

    ids: list[str] = []
    for page in index.list(prefix=prefix, limit=100):
        # Depending on client version a page is a list of ids or a single id.
        if isinstance(page, str):
            ids.append(page)
        else:
            ids.extend(page)

    if not ids:
        return []

    facts: list[Fact] = []
    for batch in _chunked(ids, 100):
        response = index.fetch(ids=batch)
        for vector_id, vector in (response.vectors or {}).items():
            metadata = vector.metadata or {}
            text = (metadata.get("text") or "").strip()
            if not text:
                continue
            facts.append(
                Fact(
                    id=vector_id,
                    text=text,
                    created_at=datetime.fromtimestamp(
                        float(metadata.get("created_at", 0)), tz=UTC
                    ),
                )
            )

    facts.sort(key=lambda fact: fact.created_at, reverse=True)
    return facts[:limit]


def save_fact(user_id: str, text: str) -> tuple[Fact, bool]:
    """Store one fact for a user.

    Returns the stored fact and whether it was newly written. A fact whose
    embedding is near-identical to something the user already has is treated as
    a duplicate and skipped, so repeated "remember that I like X" does not
    accumulate near-copies that crowd out the context window.
    """
    if not user_id:
        raise ValueError("save_fact requires a user_id; anonymous sessions cannot write memory.")

    text = " ".join(text.split()).strip()
    if not text:
        raise ValueError("Cannot remember an empty fact.")

    settings = get_settings()
    index = get_index()

    # Embed once, then reuse the vector for both the duplicate check and the
    # write. This keeps a save at exactly one embedding call.
    vector = get_embeddings().embed_query(text)

    existing = index.query(
        vector=vector,
        top_k=1,
        include_metadata=True,
        filter={"user_id": {"$eq": user_id}},
    )
    matches = existing.get("matches") or []
    if matches and matches[0]["score"] >= settings.fact_dedupe_threshold:
        match = matches[0]
        metadata = match.get("metadata") or {}
        return (
            Fact(
                id=match["id"],
                text=metadata.get("text", text),
                created_at=datetime.fromtimestamp(
                    float(metadata.get("created_at", 0)), tz=UTC
                ),
            ),
            False,
        )

    created_at = datetime.now(tz=UTC)
    vector_id = f"{user_prefix(user_id)}{uuid.uuid4()}"
    index.upsert(
        vectors=[
            {
                "id": vector_id,
                "values": vector,
                "metadata": {
                    "user_id": user_id,
                    "text": text,
                    "created_at": created_at.timestamp(),
                    "created_at_iso": created_at.isoformat(),
                },
            }
        ]
    )
    return Fact(id=vector_id, text=text, created_at=created_at), True


def search_user_facts(user_id: str, query: str, k: int = 5) -> list[Fact]:
    """Semantic search across one user's facts, scoped by the user_id filter."""
    if not user_id:
        return []

    response = get_index().query(
        vector=get_embeddings().embed_query(query),
        top_k=k,
        include_metadata=True,
        filter={"user_id": {"$eq": user_id}},
    )
    facts = []
    for match in response.get("matches") or []:
        metadata = match.get("metadata") or {}
        facts.append(
            Fact(
                id=match["id"],
                text=metadata.get("text", ""),
                created_at=datetime.fromtimestamp(
                    float(metadata.get("created_at", 0)), tz=UTC
                ),
            )
        )
    return facts


def forget_fact(fact_id: str) -> None:
    get_index().delete(ids=[fact_id])


def _chunked(items: list[str], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]
