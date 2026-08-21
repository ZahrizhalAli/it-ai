# Setup

Everything needed to get Airawata running: PostgreSQL on Supabase, a Pinecone index, an OpenAI key, and the app itself.
Budget about fifteen minutes.

## Contents

1. [Prerequisites](#1-prerequisites)
2. [Install the project](#2-install-the-project)
3. [PostgreSQL on Supabase](#3-postgresql-on-supabase)
4. [Pinecone](#4-pinecone)
5. [OpenAI](#5-openai)
6. [Initialize and verify](#6-initialize-and-verify)
7. [Run the app](#7-run-the-app)
8. [Running the tests](#8-running-the-tests)
9. [Troubleshooting](#9-troubleshooting)
10. [Deploying](#10-deploying)

## 1. Prerequisites

- Python 3.11 or newer.
- A [Supabase](https://supabase.com) account, free tier is enough.
- A [Pinecone](https://www.pinecone.io) account, free tier is enough.
- An [OpenAI](https://platform.openai.com) account with billing enabled.

Check your Python version:

```bash
python3 --version
```

## 2. Install the project

```bash
cd airawata
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows the activation command is `.venv\Scripts\activate` instead.

Create your environment file from the template:

```bash
cp .env.example .env
```

Leave it open. The next three sections each fill in part of it.

## 3. PostgreSQL on Supabase

This is Memory 1. Chat history lives here, one row set per conversation thread.

### 3.1 Create the project

1. Sign in at [supabase.com/dashboard](https://supabase.com/dashboard) and click **New project**.
2. Give it a name, for example `airawata`.
3. Set a database password. Generate a strong one and **save it now**, because Supabase will not show it again.
4. Pick the region closest to you, then click **Create new project**.

Provisioning takes a minute or two.

### 3.2 Get the connection string

1. Open your project, then go to **Project Settings** (the gear icon) and choose **Database**.
2. Find the **Connection string** section and select the **URI** tab.
3. You will see three options. Choose **Session pooler**.

Which one to pick matters, so here is the difference.

| Option | Port | Use it when |
| --- | --- | --- |
| Direct connection | 5432 | Your network has IPv6. Supabase direct connections are IPv6-only unless you buy the IPv4 add-on. |
| **Session pooler** | 5432 | **Recommended here.** Works over IPv4, and holds connections for the life of the client, which is what a long-running app with a connection pool wants. |
| Transaction pooler | 6543 | Serverless and edge functions that open a connection per request. Workable here, but see the note below. |

The Session pooler URI looks like this:

```
postgresql://postgres.abcdefghijklmnop:[YOUR-PASSWORD]@aws-0-us-east-1.pooler.supabase.com:5432/postgres
```

### 3.3 Put it in your .env

Replace `[YOUR-PASSWORD]` with the password from step 3.1 and append `?sslmode=require`:

```bash
DATABASE_URL=postgresql://postgres.abcdefghijklmnop:your-password-here@aws-0-us-east-1.pooler.supabase.com:5432/postgres?sslmode=require
```

If your password contains any of `@ : / ? # [ ] %`, URL-encode it or the connection string will not parse.
For example `p@ss:word` becomes `p%40ss%3Aword`.
A quick way to encode it:

```bash
python3 -c "import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1], safe=''))" 'your-password-here'
```

You do not need to create any tables by hand.
`scripts/init_db.py` creates both LangGraph's checkpoint tables and the app's `chat_sessions` table on first run.

> **Note on the transaction pooler.**
> Connection poolers in transaction mode do not support prepared statements.
> The app already disables them (`prepare_threshold=0` in `app/db.py`), so port 6543 will work, but session mode is the better fit for a persistent app and is what these instructions assume.

### 3.4 Using a local PostgreSQL instead

Supabase is not required. Any PostgreSQL 12 or newer works:

```bash
createdb airawata
```

```bash
DATABASE_URL=postgresql://localhost:5432/airawata
```

## 4. Pinecone

This is Memory 2. One vector per remembered fact, scoped to a user by metadata.

### 4.1 Get an API key

1. Sign in at [app.pinecone.io](https://app.pinecone.io).
2. Open **API keys** in the left sidebar and click **Create API key**.
3. Copy the key, which starts with `pcsk_`. It is shown only once.

Add it to `.env`:

```bash
PINECONE_API_KEY=pcsk_your_key_here
```

### 4.2 The index

You do not need to create the index yourself.
`scripts/init_db.py` creates it with the right dimension and metric if it does not exist.
The defaults in `.env.example` are fine:

```bash
PINECONE_INDEX=airawata-memory
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

The free tier only supports serverless indexes, and `aws` with `us-east-1` is the safe choice there.

If you prefer to create it by hand in the console, these settings must match:

| Setting | Value |
| --- | --- |
| Dimension | `1536` for `text-embedding-3-small` |
| Metric | `cosine` |
| Type | Serverless |

The dimension is fixed by the embedding model and cannot be changed after creation.
If you switch to `text-embedding-3-large` you need a new index at dimension `3072`.

### 4.3 Matching an index you already have

If you already created the index at a different width, you have two choices.
Delete it and let `scripts/init_db.py` recreate it at the model's native width, which is the better option when the index is empty.
Or keep it and shorten the vectors to fit:

```bash
OPENAI_EMBEDDING_DIMENSIONS=512
```

This works because the v3 embedding models are trained so that a truncated vector is still meaningful, so OpenAI accepts a request for fewer dimensions.
Retrieval quality drops a little as the width shrinks, which is the trade for not rebuilding the index.
`text-embedding-ada-002` has no such property, and the app refuses the setting for it rather than sending an argument the API would reject.

Leave the variable unset to use the model's native width, which is what you want for a new index.

## 5. OpenAI

1. Go to [platform.openai.com/api-keys](https://platform.openai.com/api-keys).
2. Click **Create new secret key** and copy it.
3. Confirm you have credit at **Settings > Billing**. A new key with no billing set up will fail on the first call.

```bash
OPENAI_API_KEY=sk-proj-your_key_here
OPENAI_CHAT_MODEL=gpt-4o
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

Any OpenAI chat model that supports tool calling will work for `OPENAI_CHAT_MODEL`.

## 6. Initialize and verify

Your `.env` should now have all three services filled in. Run:

```bash
python scripts/init_db.py
```

This creates the PostgreSQL tables and the Pinecone index, then reports what it found:

```
Chat model      : gpt-4o
Embedding model : text-embedding-3-small (1536d)

OK    PostgreSQL: PostgreSQL 15.1
      tables: chat_sessions, checkpoint_blobs, checkpoint_writes, checkpoints
OK    Pinecone: index 'airawata-memory'
      vectors: 0, dimension: 1536

Ready. Start the app with:  streamlit run streamlit_app.py
```

Any line starting with `FAIL` tells you which service is misconfigured.
See [Troubleshooting](#9-troubleshooting).

## 7. Run the app

```bash
streamlit run streamlit_app.py
```

It opens at [http://localhost:8501](http://localhost:8501).

### Check that both memories work

The two memories are easiest to tell apart with this sequence.

1. Leave **User ID** empty and send a message.
   The sidebar says the session is anonymous.
   Nothing is read from or written to Pinecone.
2. Type `cal` into **User ID**.
   A fresh session starts. The sidebar reports how many facts were loaded, which is zero for a new user.
3. Send `Remember that I am allergic to peanuts.`
   The agent calls its tool and confirms. The fact appears under **Long-term memory** in the sidebar.
4. Click **New chat**.
   The sidebar now says `1 fact(s) loaded into the context window.`
5. Ask `What am I allergic to?` as the first message.
   The answer comes from Memory 2, because this session has no chat history yet.
6. Open **Inspect system prompt** to see exactly what was injected.
7. Change **User ID** to `dana` and ask the same question.
   Nothing leaks between users.

Pinecone is eventually consistent, so a fact written seconds ago may take a moment to appear in the sidebar list.
Click **Refresh** if it has not shown up.

### Optional: check the real services end to end

```bash
python scripts/smoke_test.py
```

This runs the whole flow against live OpenAI, Pinecone and PostgreSQL, then deletes everything it created.
It spends a small amount of quota.

## 8. Running the tests

The test suite needs no API keys.
The chat model is scripted and Pinecone is stubbed, so it is deterministic and free to run.

Tests that exercise chat history need a real PostgreSQL, and are skipped when `TEST_DATABASE_URL` is unset.
Point it at a throwaway database, never your development one, since the tests write and delete rows.

```bash
pip install -r requirements-dev.txt
createdb airawata_test
TEST_DATABASE_URL=postgresql://localhost:5432/airawata_test pytest
```

Linting:

```bash
ruff check app scripts tests
```

## 9. Troubleshooting

### `No route to host`, or `could not translate host name ... to address`

The full error names an address full of colons, like `2406:da1a:314:7100:...`, and reads:

```
connection to server at "2406:da1a:...", port 5432 failed: No route to host
```

That is an IPv6 address.
You used the direct connection string, whose hostname `db.<ref>.supabase.co` publishes **only** an IPv6 address, and your network has no IPv6 route.
Switch to the Session pooler URI as described in [3.2](#32-get-the-connection-string).
It is IPv4 and needs no other change.

You can confirm the diagnosis in one command. An empty first result and a non-empty second is exactly this problem:

```bash
dig +short A db.YOUR_PROJECT_REF.supabase.co; dig +short AAAA db.YOUR_PROJECT_REF.supabase.co
```

Two things change when you move to the pooler, and missing either causes a different error.
The username gains your project reference, becoming `postgres.<ref>` instead of `postgres`.
The host gains a region, and the region must be the one your project runs in, so copy the URI from the dashboard rather than guessing.

### `Tenant or user not found`

You are on a pooler host for the wrong region, or the username is still plain `postgres`.
Copy the Session pooler URI directly from **Project Settings > Database**, which has both correct.

### `password authentication failed for user "postgres"`

Either the password is wrong, or it contains characters that need URL-encoding.
See [3.3](#33-put-it-in-your-env).
Note that the Session pooler username includes your project reference, in the form `postgres.abcdefghijklmnop`, not plain `postgres`.

### `prepared statement "_pg3_0" already exists`

You are connected through a transaction-mode pooler with prepared statements enabled.
The app sets `prepare_threshold=0` to prevent this, so if you see it, check that nothing else in your environment is opening its own connection, and prefer the Session pooler on port 5432.

### `Vector dimension 1536 does not match the dimension of the index`

The index was created at a different width from the one your embedding model produces.
`scripts/init_db.py` warns about this before you ever hit it at runtime, so run that first after any change.

You have three ways out.
Delete the index in the Pinecone console and rerun `python scripts/init_db.py` to recreate it correctly, which is the cleanest option when the index is empty.
Keep the index and set `OPENAI_EMBEDDING_DIMENSIONS` to its width, as described in [4.3](#43-matching-an-index-you-already-have).
Or point `PINECONE_INDEX` at a new name and leave the old index alone.

### The agent says it saved a fact but the sidebar does not show it

Pinecone is eventually consistent, and newly written vectors take a few seconds to become visible to reads.
Click **Refresh** in the sidebar.
If it never appears, check the terminal for a Pinecone error on the write.

### A new session does not see facts saved moments ago

Same cause as above. Wait a few seconds and start the session again.

### `Missing required environment variable`

`.env` is missing a value, or the app is not being run from the project root.
Run `streamlit run streamlit_app.py` from the directory containing `.env`.

### Facts from an old session are not in a resumed conversation

This is intended.
A session's personalized context is fixed when the session is created, so resuming one reproduces the context it originally had.
Start a new chat to pick up everything currently in memory.

## 10. Deploying

### Streamlit Community Cloud

1. Push the repository to GitHub. Confirm `.env` is not committed; `.gitignore` already excludes it.
2. Create an app at [share.streamlit.io](https://share.streamlit.io) pointing at `streamlit_app.py`.
3. Open **Advanced settings > Secrets** and paste your configuration in TOML form:

   ```toml
   OPENAI_API_KEY = "sk-proj-..."
   PINECONE_API_KEY = "pcsk_..."
   PINECONE_INDEX = "airawata-memory"
   DATABASE_URL = "postgresql://postgres.abc:pass@aws-0-us-east-1.pooler.supabase.com:5432/postgres?sslmode=require"
   ```

Streamlit exposes secrets as environment variables, so `app/config.py` reads them without any change.

### Anywhere else

The app is a plain Streamlit process.
Set the same environment variables and run:

```bash
streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
```

Two things to keep in mind at scale.
The connection pool is sized at ten connections per process in `app/db.py`, so raise Supabase's pooler limit or lower that number if you run many replicas.
The user ID field is an identity claim with no authentication behind it, which is fine for a prototype but must be replaced with real auth before anyone other than you can reach it, since anyone could type another person's ID and read their stored knowledge.
