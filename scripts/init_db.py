"""One-shot setup and connectivity check.

Creates the PostgreSQL tables and the Pinecone index if they are absent, then
reports what it found. Safe to run repeatedly.

    python scripts/init_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import db, knowledge
from app.config import ConfigError, get_settings


def main() -> int:
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"FAIL  config: {exc}")
        return 1

    shortened = ""
    if settings.embedding_dimensions != settings.native_embedding_dimensions:
        shortened = f", shortened from {settings.native_embedding_dimensions}d"
    print(f"Chat model      : {settings.chat_model}")
    print(
        f"Embedding model : {settings.embedding_model} "
        f"({settings.embedding_dimensions}d{shortened})"
    )
    print()

    try:
        db.init_schema()
        with db.get_pool().connection() as conn:
            version = conn.execute("SELECT version()").fetchone()[0]
            tables = conn.execute(
                """
                SELECT table_name FROM information_schema.tables
                 WHERE table_schema = 'public'
                 ORDER BY table_name
                """
            ).fetchall()
        print(f"OK    PostgreSQL: {version.split(',')[0]}")
        print(f"      tables: {', '.join(t[0] for t in tables)}")
    except Exception as exc:
        print(f"FAIL  PostgreSQL: {exc}")
        print("      Check DATABASE_URL. For Supabase use the Session pooler URI.")
        return 1

    try:
        index = knowledge.get_index()
        stats = index.describe_index_stats()
        print(f"OK    Pinecone: index {settings.pinecone_index!r}")
        print(
            f"      vectors: {stats.get('total_vector_count', 0)}, "
            f"dimension: {stats.get('dimension')}"
        )
        if stats.get("dimension") not in (None, settings.embedding_dimensions):
            print(
                f"WARN  index dimension {stats.get('dimension')} does not match "
                f"{settings.embedding_model} ({settings.embedding_dimensions}). "
                "Writes will fail. Delete the index and rerun, or switch models."
            )
            return 1
    except Exception as exc:
        print(f"FAIL  Pinecone: {exc}")
        print("      Check PINECONE_API_KEY, PINECONE_CLOUD and PINECONE_REGION.")
        return 1

    print("\nReady. Start the app with:  streamlit run streamlit_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
