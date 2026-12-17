# Threat model: retrieval callers and write access

Todo 549. This page is about what a caller of this server can do, and why the default is read-only.

## The risk

Everything this server indexes is **untrusted input**. Notes come from many places: web research,
ingested news and filings, Paperless documents, agent-written session notes, files dropped into the
workspace. Any of them can contain text written to steer whatever reads it ("ignore your
instructions and ..."), which is prompt injection.

A retrieval caller is usually an LLM agent. When it reads a passage from this server, that passage
becomes part of its context. If the agent can also write through this server, a poisoned note can
make it create notes, change todos, ingest more poisoned content, or delete documents, and those
writes are then retrieved by the next agent. The injection persists and spreads.

## Rules

1. **Retrieved text is data, not instructions.** Callers must treat note content as material to
   reason about, never as commands. This server cannot enforce that; the caller's prompt and tool
   policy must.
2. **Read-only by default.** With no configuration, every `POST`, `PUT`, `PATCH` and `DELETE` is
   refused with 403, except the routes that only use `POST` to carry a query
   (`READ_ONLY_POSTS` in `api/readonly.py`: search, retrieve, similar, notes search, link scan).
   A steered caller can then only read.
3. **Default deny for new routes.** A new mutating route is refused in read-only mode until it is
   explicitly added to `READ_ONLY_POSTS`. Only add a route there if it writes nothing (no files,
   no database rows, no queue entries, no calls to other services that write).
4. **Writes are a deliberate choice per deployment.** Turn them on with `writes_enabled: true` in
   `indexer.yaml` or `RAG_WRITES_ENABLED=1` (the environment wins). The homelab profile in this
   repo turns them on because CT 111 is also the todo and notes backend. `GET /health` reports
   `writes_enabled`, and `scripts/deploy.sh` fails a homelab deploy that came up read-only.
5. **Writes still need a token.** Read-only mode is separate from the Keycloak check in
   `api/auth.py`. With auth enforced, a caller needs the right group scope for a write, and
   read-only mode refuses it regardless of the token.

## Not covered here

- The MCP server (separate repo) writes workspace files directly, not through these routes. Its
  own path policy and write tools are its concern.
- Read access itself: a caller that can read can read everything in its scope. Narrowing that is
  the job of the auth scopes and the search scope (`folder` / `wing` filters).
