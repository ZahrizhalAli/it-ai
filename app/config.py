"""Environment-backed configuration.

Values are read once at import time. Anything missing that is genuinely
required raises at first use rather than at import, so that tooling which only
imports the package (linters, tests) does not need a populated `.env`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    """Raised when a required environment variable is absent."""


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(
            f"Missing required environment variable {name!r}. "
            "Copy .env.example to .env and fill it in."
        )
    return value


@dataclass(frozen=True)
class Settings:
    # OpenAI
    openai_api_key: str
    chat_model: str
    embedding_model: str
    embedding_dimensions: int
    native_embedding_dimensions: int

    # Pinecone
    pinecone_api_key: str
    pinecone_index: str
    pinecone_cloud: str
    pinecone_region: str

    # PostgreSQL
    database_url: str

    # Tuning
    max_facts_in_context: int
    fact_dedupe_threshold: float


# Native output width per model, and whether the model supports being asked for
# a shorter vector. The v3 models are trained so that a truncated vector is
# still meaningful, so OpenAI accepts a `dimensions` argument for them.
# ada-002 has no such property and rejects the argument.
_EMBEDDING_MODELS = {
    "text-embedding-3-small": (1536, True),
    "text-embedding-3-large": (3072, True),
    "text-embedding-ada-002": (1536, False),
}


def _resolve_dimensions(model: str, native: int, shortenable: bool) -> int:
    """Resolve the vector width, honouring an explicit override.

    A Pinecone index cannot be resized after creation, so this is the setting
    that has to match an index you already have.
    """
    raw = os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "").strip()
    if not raw:
        return native

    try:
        dimensions = int(raw)
    except ValueError:
        raise ConfigError(
            f"OPENAI_EMBEDDING_DIMENSIONS must be a whole number, got {raw!r}."
        ) from None

    if dimensions == native:
        return native
    if not shortenable:
        raise ConfigError(
            f"{model} always returns {native} dimensions and cannot be shortened. "
            "Remove OPENAI_EMBEDDING_DIMENSIONS, or switch to text-embedding-3-small."
        )
    if not 0 < dimensions < native:
        raise ConfigError(
            f"OPENAI_EMBEDDING_DIMENSIONS must be between 1 and {native} for "
            f"{model}, got {dimensions}. A model cannot be asked for more "
            "dimensions than it produces."
        )
    return dimensions


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    if embedding_model not in _EMBEDDING_MODELS:
        raise ConfigError(
            f"Unknown embedding model {embedding_model!r}. "
            f"Known models: {', '.join(sorted(_EMBEDDING_MODELS))}. "
            "Add it to _EMBEDDING_MODELS in app/config.py with its width."
        )
    native, shortenable = _EMBEDDING_MODELS[embedding_model]

    return Settings(
        openai_api_key=_require("OPENAI_API_KEY"),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o"),
        embedding_model=embedding_model,
        embedding_dimensions=_resolve_dimensions(embedding_model, native, shortenable),
        native_embedding_dimensions=native,
        pinecone_api_key=_require("PINECONE_API_KEY"),
        pinecone_index=os.getenv("PINECONE_INDEX", "airawata-memory"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        database_url=_require("DATABASE_URL"),
        max_facts_in_context=int(os.getenv("MAX_FACTS_IN_CONTEXT", "50")),
        fact_dedupe_threshold=float(os.getenv("FACT_DEDUPE_THRESHOLD", "0.95")),
    )
