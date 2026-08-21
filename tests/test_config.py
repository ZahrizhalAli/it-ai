"""Tests for embedding-width resolution.

A Pinecone index cannot be resized after creation, so this setting is the one
that has to line up with an index that already exists. Getting it wrong should
fail loudly at startup rather than at the first write.
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_to_the_models_native_width(monkeypatch):
    monkeypatch.delenv("OPENAI_EMBEDDING_DIMENSIONS", raising=False)
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    settings = get_settings()
    assert settings.embedding_dimensions == 1536
    assert settings.native_embedding_dimensions == 1536


def test_shortening_is_honoured(monkeypatch):
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("OPENAI_EMBEDDING_DIMENSIONS", "512")

    settings = get_settings()
    assert settings.embedding_dimensions == 512
    assert settings.native_embedding_dimensions == 1536


def test_cannot_ask_for_more_dimensions_than_the_model_produces(monkeypatch):
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("OPENAI_EMBEDDING_DIMENSIONS", "3072")

    with pytest.raises(ConfigError, match="between 1 and 1536"):
        get_settings()


def test_zero_and_negative_widths_are_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    for value in ("0", "-1"):
        get_settings.cache_clear()
        monkeypatch.setenv("OPENAI_EMBEDDING_DIMENSIONS", value)
        with pytest.raises(ConfigError):
            get_settings()


def test_non_numeric_width_is_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_EMBEDDING_DIMENSIONS", "512d")
    with pytest.raises(ConfigError, match="whole number"):
        get_settings()


def test_ada_002_refuses_shortening(monkeypatch):
    """ada-002 has no truncation property, so the API would reject the argument."""
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
    monkeypatch.setenv("OPENAI_EMBEDDING_DIMENSIONS", "512")

    with pytest.raises(ConfigError, match="cannot be shortened"):
        get_settings()


def test_ada_002_accepts_its_own_native_width(monkeypatch):
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
    monkeypatch.setenv("OPENAI_EMBEDDING_DIMENSIONS", "1536")

    assert get_settings().embedding_dimensions == 1536


def test_unknown_embedding_model_is_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-9-imaginary")

    with pytest.raises(ConfigError, match="Unknown embedding model"):
        get_settings()


def test_dimensions_argument_is_sent_only_when_shortening(monkeypatch):
    """Models that cannot be shortened reject the argument, so never send it."""
    from app import knowledge

    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    monkeypatch.setenv("OPENAI_EMBEDDING_DIMENSIONS", "512")
    knowledge.get_embeddings.cache_clear()
    assert knowledge.get_embeddings().dimensions == 512

    monkeypatch.delenv("OPENAI_EMBEDDING_DIMENSIONS")
    get_settings.cache_clear()
    knowledge.get_embeddings.cache_clear()
    assert knowledge.get_embeddings().dimensions is None
    knowledge.get_embeddings.cache_clear()
