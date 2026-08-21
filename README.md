# Airawata

A conversational agent with two memories.

1. **Chat history**, scoped to a session, persisted in PostgreSQL.
2. **Personalized knowledge**, scoped to a user, stored in Pinecone and loaded into the context window once when a session is created.

The agent also has one tool, `remember_information`, which writes new facts into the second memory when the user asks it to remember something.

Setup instructions for Supabase, Pinecone and OpenAI are in [docs/SETUP.md](docs/SETUP.md).

## How the two memories differ

|  | Memory 1: chat history | Memory 2: personalized knowledge |
| --- | --- | --- |
| Scope | One session | One user, across all their sessions |
| Store | PostgreSQL | Pinecone |
| Written | Automatically, every turn | Only when the agent calls `remember_information` |
| Read | Every turn | Once, when the session is created |
| Without a user ID | Still works | Does not exist |

## Architecture

```
                    Streamlit UI  (token streaming)
                          |
                    ChatSession            app/session.py
                          |
              +-----------+-----------+
              |                       |
     LangGraph agent          Memory 2 loader        app/agent.py
     (ChatOpenAI + tools)     (Pinecone read)        app/knowledge.py
              |                       |
              |                 facts rendered into
              |                 the system message
              |                       |
              +-----------+-----------+
                          |
                 thread seeded with:
                 [SystemMessage(base prompt + facts)]
                          |
              PostgresSaver checkpointer               app/db.py
                          |
                    PostgreSQL
```

## Key design decisions

**Memory 2 is loaded once, not retrieved per turn.**
When a session starts, the user's facts are read from Pinecone, rendered into a system message, and written into the conversation thread as its first entry.
Because the thread is checkpointed to PostgreSQL, that system message is persisted with the conversation and replayed on every later turn at no extra cost.
There is no per-turn vector search and no per-turn latency.

The consequence is that a session's personalized context is fixed for its lifetime.
A fact saved mid-conversation is not added to the system message, though the model still knows about it through chat history, and every future session picks it up.
This is deliberate: it keeps the model's view of the user stable within a conversation, and it is what makes resuming a session reproducible.

**The tool cannot choose whose memory it writes to.**
`user_id` is not a parameter of `remember_information`.
It is captured in a closure when the agent is built for a session, so a hallucination or a prompt injection carried in conversation text cannot redirect a write to another person's memory.
An anonymous session is given no memory tool at all rather than one that always fails.

**A user's facts are enumerated, not searched.**
Loading personalized knowledge is a "give me everything I know about this person" operation, so it uses exact enumeration by vector-ID prefix rather than a similarity search against an arbitrary query.
The `user_id` metadata filter still scopes the similarity searches that do happen, such as the duplicate check on write.

**Sessions are registered lazily.**
A session row is written on its first message, not at creation, so switching user or clicking New chat does not litter the sidebar with empty conversations.

## Project layout

```
streamlit_app.py    UI and entrypoint
app/
  config.py         Environment-backed settings
  db.py             Connection pool, chat-history checkpointer, session registry
  knowledge.py      Pinecone reads and writes for personalized knowledge
  tools.py          The remember_information tool
  agent.py          System prompt assembly and agent construction
  session.py        Session lifecycle, where the two memories meet
scripts/
  init_db.py        Create tables and index, check connectivity
  smoke_test.py     End-to-end check against the real services
tests/              Test suite, no external services required
```

The entrypoint sits at the root because `streamlit run` puts the script's own
directory on `sys.path`. From `app/streamlit_app.py` it could not have imported
the `app` package it lives in.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then fill it in, see docs/SETUP.md
python scripts/init_db.py
streamlit run streamlit_app.py
```

## Using it

Leave the **User ID** box empty for an anonymous chat.
The conversation works normally, nothing is loaded from Pinecone, and nothing is written to it.

Enter a user ID to get a personalized session.
Anything that user previously asked the agent to remember is loaded into the context window before the first message.
Try this to see both memories working:

1. Enter a user ID, then say `Remember that I am allergic to peanuts.`
2. Click **New chat**.
3. Ask `What am I allergic to?` as the very first message of the new session.

The answer comes from Memory 2, since the new session has no chat history to draw on.
The sidebar's **Inspect system prompt** expander shows exactly what was loaded.

## Testing

The suite scripts the chat model and stubs Pinecone, so it needs no API keys and makes no network calls.
Tests that exercise chat history need a real PostgreSQL, and are skipped without one.

```bash
createdb airawata_test
TEST_DATABASE_URL=postgresql://localhost:5432/airawata_test pytest
```

`tests/test_ui.py` drives the actual Streamlit app headlessly, typing into the chat box and clicking sidebar buttons, so the UI paths are covered rather than only the library ones.

To check the real services end to end, including OpenAI and Pinecone, run the smoke test.
It writes to a throwaway user ID and cleans up afterwards.

```bash
python scripts/smoke_test.py
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | required | OpenAI credentials |
| `OPENAI_CHAT_MODEL` | `gpt-4o` | Chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model, fixes the index width |
| `OPENAI_EMBEDDING_DIMENSIONS` | model's native width | Shorten vectors to match an existing index |
| `PINECONE_API_KEY` | required | Pinecone credentials |
| `PINECONE_INDEX` | `airawata-memory` | Index name, created if absent |
| `PINECONE_CLOUD` | `aws` | Serverless cloud |
| `PINECONE_REGION` | `us-east-1` | Serverless region |
| `DATABASE_URL` | required | PostgreSQL connection string |
| `MAX_FACTS_IN_CONTEXT` | `50` | Cap on facts injected at session start |
| `FACT_DEDUPE_THRESHOLD` | `0.95` | Cosine similarity above which a new fact is a duplicate |
