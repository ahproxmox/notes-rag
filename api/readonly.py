"""Read-only default for the API (todo 549).

A retrieval agent does not need write power, so the server refuses every mutating request unless
writes are switched on explicitly.

Switch:
  indexer.yaml  `writes_enabled: true`       (the homelab profile in this repo sets it)
  environment   RAG_WRITES_ENABLED=1|0       (overrides the file; also true/false, yes/no, on/off)
  neither       read-only                    (the default for any other build)

What counts as a write: every POST, PUT, PATCH and DELETE, except the routes in READ_ONLY_POSTS,
which use POST only to carry a query body. This is default deny, like api/auth.py: a new mutating
route is refused in read-only mode until someone decides otherwise, so adding a handler can never
silently give a read-only deployment write power. GET routes are never refused.

Threat model, briefly (see docs/threat-model.md): indexed notes are untrusted input. Anything a
retrieval caller reads may contain text written to steer an agent (prompt injection), so retrieved
text is data, not instructions. Read-only mode limits what a steered caller can do with this
server to reading.
"""
import logging
import os

from fastapi import Request
from fastapi.responses import JSONResponse

log = logging.getLogger('rag-readonly')

MUTATING_METHODS = {'POST', 'PUT', 'PATCH', 'DELETE'}

# POST routes that only read: the body carries a query, nothing is written.
READ_ONLY_POSTS = {
    '/api/search', '/api/search/stream', '/api/retrieve', '/api/similar',
    # Legacy root aliases of the same handlers (app.add_api_route), still used by older callers.
    '/search', '/search/stream', '/retrieve', '/similar',
    '/api/notes/search',
    '/api/links/scan',  # proposes link candidates; /links/confirm and /links/reject write
}

_TRUE = {'1', 'true', 'yes', 'on'}
_FALSE = {'0', 'false', 'no', 'off', ''}


def parse_flag(value) -> bool:
    """Bool from a config or env value. Anything unrecognised stops the service (fail loud)."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f'writes_enabled / RAG_WRITES_ENABLED: expected true or false, got {value!r}')


def writes_enabled_from(cfg: dict | None, env: dict | None = None) -> bool:
    """Environment overrides the config file; neither set means read-only."""
    env = os.environ if env is None else env
    if 'RAG_WRITES_ENABLED' in env:
        return parse_flag(env['RAG_WRITES_ENABLED'])
    if cfg and 'writes_enabled' in cfg:
        return parse_flag(cfg['writes_enabled'])
    return False


def is_write(method: str, path: str) -> bool:
    return method.upper() in MUTATING_METHODS and path not in READ_ONLY_POSTS


class WriteGate:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def refuse(self, method: str, path: str) -> JSONResponse:
        return JSONResponse({
            'detail': 'read-only mode: writes are disabled on this server',
            'method': method, 'path': path,
            'enable': 'set writes_enabled: true in indexer.yaml or RAG_WRITES_ENABLED=1, then restart',
        }, 403)

    async def middleware(self, request: Request, call_next):
        if self.enabled or not is_write(request.method, request.url.path):
            return await call_next(request)
        log.warning('[rag-readonly] refused %s %s', request.method, request.url.path)
        return self.refuse(request.method, request.url.path)
