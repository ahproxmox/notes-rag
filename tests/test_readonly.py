"""Read-only default (todo 549): every mutating route refused unless writes are on."""
import sys

import pytest
from fastapi.testclient import TestClient

from api import readonly


@pytest.fixture
def client(monkeypatch):
    from api import app  # noqa: F401  (api/__init__ re-exports the FastAPI instance)
    app_mod = sys.modules['api.app']
    monkeypatch.setattr(app_mod._auth, 'mode', 'off')

    def make(enabled):
        monkeypatch.setattr(app_mod._writes, 'enabled', enabled)
        return TestClient(app_mod.app)
    return make


def _app_routes():
    from api import app  # noqa: F401
    for r in sys.modules['api.app'].app.routes:
        for m in getattr(r, 'methods', None) or ():
            yield m, r.path


def _probe(path):
    return (path.replace('{filename:path}', 'x.md').replace('{note_id:path}', 'x.md')
            .replace('{todo_id}', '1').replace('{slug}', 'x').replace('{name}', 'x')
            .replace('{paperless_id}', '1').replace('{session_id}', 'x').replace('{service}', 'x'))


# ── config ────────────────────────────────────────────────────────────────────

def test_default_is_read_only():
    assert readonly.writes_enabled_from({}, env={}) is False
    assert readonly.writes_enabled_from(None, env={}) is False


def test_config_enables_writes():
    assert readonly.writes_enabled_from({'writes_enabled': True}, env={}) is True
    assert readonly.writes_enabled_from({'writes_enabled': False}, env={}) is False


@pytest.mark.parametrize('value,expected', [('1', True), ('true', True), ('ON', True), ('yes', True),
                                            ('0', False), ('false', False), ('off', False), ('', False)])
def test_env_overrides_config(value, expected):
    assert readonly.writes_enabled_from({'writes_enabled': not expected},
                                        env={'RAG_WRITES_ENABLED': value}) is expected


def test_unrecognised_value_fails_loud():
    with pytest.raises(ValueError, match='RAG_WRITES_ENABLED'):
        readonly.writes_enabled_from({}, env={'RAG_WRITES_ENABLED': 'maybe'})
    with pytest.raises(ValueError):
        readonly.writes_enabled_from({'writes_enabled': 'sometimes'}, env={})


def test_homelab_profile_has_writes_on():
    from core.indexer import load_config
    assert load_config().get('writes_enabled') is True


# ── classification ────────────────────────────────────────────────────────────

def test_query_posts_are_not_writes():
    for p in readonly.READ_ONLY_POSTS:
        assert not readonly.is_write('POST', p), p


def test_gets_are_never_writes():
    for method, path in _app_routes():
        if method in ('GET', 'HEAD'):
            assert not readonly.is_write(method, path), path


def test_every_read_only_post_is_a_real_route():
    """A typo in the allowlist would leave a query route refused, or worse, mask a rename."""
    posts = {p for m, p in _app_routes() if m == 'POST'}
    assert readonly.READ_ONLY_POSTS <= posts, readonly.READ_ONLY_POSTS - posts


# ── both modes, end to end ────────────────────────────────────────────────────

def test_read_only_refuses_every_mutating_route(client):
    c = client(False)
    writes = [(m, p) for m, p in _app_routes() if readonly.is_write(m, p)]
    assert len(writes) > 20  # sanity: the route table was really walked
    for method, path in writes:
        r = c.request(method, _probe(path), json={})
        assert r.status_code == 403, (method, path, r.status_code)
        body = r.json()
        assert 'read-only' in body['detail'] and 'RAG_WRITES_ENABLED' in body['enable']


@pytest.mark.parametrize('method,path', [
    ('POST', '/api/notes/create'), ('PATCH', '/api/kanban/todos/1'), ('POST', '/api/todos/create'),
    ('POST', '/api/ingest'), ('DELETE', '/api/ingest/paperless/1'), ('POST', '/api/queue/stash'),
    ('DELETE', '/api/kanban/swimlanes/x'), ('PATCH', '/api/notes/x.md'),
])
def test_named_routes_from_the_spec_are_refused(client, method, path):
    assert client(False).request(method, path, json={}).status_code == 403


def test_writes_enabled_lets_mutating_routes_through(client):
    c = client(True)
    # Not refused by the gate: the handler runs (422 for an empty body, 404 for a missing todo, ...).
    r = c.request('PATCH', '/api/kanban/todos/999999', json={'status': 'bogus'})
    assert r.status_code == 400 and 'Invalid status' in r.json()['detail']
    assert c.post('/api/notes/create', json={}).status_code == 422


def test_reads_work_in_read_only_mode(client):
    c = client(False)
    assert c.get('/health').status_code == 200
    # A query POST reaches its handler (422 for the empty body), not the gate's 403.
    assert c.post('/api/retrieve', json={}).status_code == 422
    assert c.post('/api/notes/search', json={}).status_code == 422


def test_health_reports_the_mode(client):
    assert client(False).get('/health').json()['writes_enabled'] is False
    assert client(True).get('/api/health').json()['writes_enabled'] is True


@pytest.mark.parametrize('path', ['/search', '/search/stream', '/retrieve', '/similar'])
def test_legacy_query_aliases_are_not_writes(client, path):
    assert not readonly.is_write('POST', path)
    # Reaches the handler (422 for the empty body), not the gate's 403.
    assert client(False).post(path, json={}).status_code == 422
