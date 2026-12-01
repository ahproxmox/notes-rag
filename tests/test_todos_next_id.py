"""next-id from todo filenames, with the CT 122 indexer as a cross-check (slow-indexer timeout fix)."""
import sys
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def app_mod(tmp_path, monkeypatch):
    from api import app  # noqa: F401  (loads api.app)
    mod = sys.modules['api.app']
    monkeypatch.setattr(mod, '_todos_dir', tmp_path / 'todos')
    return mod


def _indexer(monkeypatch, mod, ids=None, exc=None):
    calls = []

    def fake_get(url, timeout):
        calls.append(timeout)
        if exc:
            raise exc
        r = MagicMock()
        r.json.return_value = [{'id': i} for i in ids]
        r.raise_for_status.return_value = None
        return r
    monkeypatch.setattr(mod.http_requests, 'get', fake_get)
    return calls


def _touch(d, *names):
    d.mkdir(exist_ok=True)
    for n in names:
        (d / n).write_text('x')


def test_filenames_win_when_indexer_down(app_mod, monkeypatch):
    _touch(app_mod._todos_dir, '001-a.md', '644-b.md', '010-c.md', 'index.json', 'list.sh', 'notes.md')
    calls = _indexer(monkeypatch, app_mod, exc=TimeoutError('read timed out'))
    assert app_mod._next_todo_id() == 645
    assert calls == [2]  # short cross-check only, no long retries


def test_indexer_can_raise_but_not_lower(app_mod, monkeypatch):
    _touch(app_mod._todos_dir, '005-a.md')
    _indexer(monkeypatch, app_mod, ids=[3, 9])
    assert app_mod._next_todo_id() == 10
    _indexer(monkeypatch, app_mod, ids=[2])
    assert app_mod._next_todo_id() == 6


def test_empty_dir_starts_at_one(app_mod, monkeypatch):
    app_mod._todos_dir.mkdir()
    _indexer(monkeypatch, app_mod, ids=[])
    assert app_mod._next_todo_id() == 1


def test_missing_dir_falls_back_to_indexer_with_retry(app_mod, monkeypatch):
    calls = _indexer(monkeypatch, app_mod, ids=[41])
    assert app_mod._next_todo_id() == 42
    assert calls == [10]
    calls = _indexer(monkeypatch, app_mod, exc=TimeoutError('down'))
    with pytest.raises(RuntimeError):
        app_mod._next_todo_id()
    assert calls == [10, 10]


def test_endpoint_returns_502_when_nothing_answers(app_mod, monkeypatch):
    _indexer(monkeypatch, app_mod, exc=TimeoutError('down'))
    r = TestClient(sys.modules['api'].app).get('/api/todos/next-id')
    assert r.status_code == 502
