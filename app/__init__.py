"""Airawata: a conversational agent with two memories.

Memory 1 is chat history, persisted per session in PostgreSQL.
Memory 2 is personalized knowledge, persisted per user in Pinecone and loaded
into the context window once when a session is created.
"""

__all__ = ["agent", "config", "db", "knowledge", "session", "tools"]
