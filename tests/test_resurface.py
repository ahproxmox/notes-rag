"""Stale-note resurfacing (todo 551): candidates, outcomes, indexer effects, API."""
import os
from datetime import date, timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault('OPENROUTER_API_KEY', 'test')

from core import search as search_mod
from core.indexer import ARCHIVED_MARKER, index_file
from core.store import Store
from features import links, resurface


class FakeEmbed:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


def ago(days):
    return (date.today() - timedelta(days=days)).isoformat()


def note(updated=None, body='Some fact that may no longer hold.', **fm):
    lines = [f'updated: {updated}'] if updated else []
    lines += [f'{k}: {v}' for k, v in fm.items()]
    return '---\n' + '\n'.join(lines) + '\n---\n\n# Note\n\n' + body + '\n'


@pytest.fixture
def env(tmp_path, monkeypatch):
    ws = tmp_path / 'ws'
    for d in ('context', 'inbox', 'sessions', 'todos', 'memory'):
        (ws / d).mkdir(parents=True)
    cfg = {'workspace': str(ws), 'exclude': [], 'chunk_size': 500, 'chunk_overlap': 100,
           'embedding_model': 'fake'}
    emb = FakeEmbed()
    store = Store(str(tmp_path / 'rag.db'), embed_fn=emb)
    monkeypatch.setattr(search_mod, '_store', store)

    def add(rel, text):
        p = ws / rel
        p.write_text(text, encoding='utf-8')
        index_file(str(p), cfg, emb, store)
        return p

    def reindex(p):
        index_file(str(p), cfg, emb, store)

    return type('Env', (), {'ws': ws, 'store': store, 'add': staticmethod(add), 'reindex': staticmethod(reindex)})


def sources(cands):
    return {os.path.basename(c['source']) for c in cands}


# ── candidate selection ───────────────────────────────────────────────────────

def test_old_note_is_a_candidate_and_fresh_one_is_not(env):
    env.add('context/old.md', note(ago(400)))
    env.add('context/fresh.md', note(ago(10)))
    cands = resurface.select_candidates(env.store)
    assert sources(cands) == {'old.md'}
    assert cands[0]['reason'] == 'past retention window'


def test_low_confidence_note_surfaces_earlier(env):
    env.add('inbox/idea.md', note(ago(90)))      # inbox confidence 0.70, decay ≈ 0.77
    env.add('context/decision.md', note(ago(90)))  # context confidence 1.0: not yet
    cands = resurface.select_candidates(env.store)
    assert sources(cands) == {'idea.md'}
    assert cands[0]['reason'] == 'low confidence'


def test_records_and_todos_are_never_resurfaced(env):
    env.add('sessions/2025-01-01-old-session.md', note(ago(700)))
    env.add('todos/001-old.md', note(ago(700)))
    assert resurface.select_candidates(env.store) == []


def test_superseded_and_archived_notes_are_skipped(env):
    env.add('context/replaced.md', note(ago(400), superseded_by='new.md'))
    env.add('context/shelved.md', note(ago(400), archived=ago(5)))
    assert resurface.select_candidates(env.store) == []


def test_stalest_first_and_limit(env):
    env.add('memory/a.md', note(ago(200)))
    env.add('memory/b.md', note(ago(600)))
    env.add('memory/c.md', note(ago(400)))
    cands = resurface.select_candidates(env.store, limit=2)
    assert [os.path.basename(c['source']) for c in cands] == ['b.md', 'c.md']


# ── indexer reads the outcome fields ──────────────────────────────────────────

def test_last_verified_refreshes_decay(env):
    p = env.add('context/old.md', note(ago(400), last_verified=ago(1)))
    row = env.store._conn.execute('SELECT last_updated, decay_factor FROM chunks WHERE source = ?',
                                  (str(p),)).fetchone()
    assert row[0] == ago(1) and row[1] > 0.99


def test_older_last_verified_does_not_age_a_recent_edit(env):
    p = env.add('context/n.md', note(ago(5), last_verified=ago(300)))
    assert env.store._conn.execute('SELECT last_updated FROM chunks WHERE source = ?',
                                   (str(p),)).fetchone()[0] == ago(5)


def test_archived_note_hidden_from_default_search(env):
    p = env.add('context/shelved.md', note(ago(400), archived=ago(1)))
    marker = env.store._conn.execute('SELECT DISTINCT superseded_by FROM chunks WHERE source = ?',
                                     (str(p),)).fetchone()[0]
    assert marker == ARCHIVED_MARKER
    hits = env.store.search_vector('fact', k=5, include_superseded=False)
    assert not any(h.metadata['source'] == str(p) for h in hits)


# ── outcomes ──────────────────────────────────────────────────────────────────

def test_confirm_writes_frontmatter_and_leaves_the_queue(env):
    p = env.add('context/old.md', note(ago(400), title='"Keep me"'))
    changed = resurface.apply_outcome(p, 'confirm')
    fm, body = links.load_note(p)
    assert changed == [p]
    assert str(fm['last_verified']) == date.today().isoformat() and fm['verified_count'] == 1
    assert fm['title'] == 'Keep me' and 'no longer hold' in body
    env.reindex(p)
    assert resurface.select_candidates(env.store) == []
    resurface.apply_outcome(p, 'confirm')
    assert links.load_note(p)[0]['verified_count'] == 2


def test_archive_keeps_the_file_and_leaves_the_queue(env):
    p = env.add('context/old.md', note(ago(400)))
    resurface.apply_outcome(p, 'archive')
    assert p.exists() and str(links.load_note(p)[0]['archived']) == date.today().isoformat()
    env.reindex(p)
    assert resurface.select_candidates(env.store) == []


def test_supersede_links_both_notes(env):
    old = env.add('context/old.md', note(ago(400)))
    new = env.add('context/new.md', note(ago(1)))
    changed = resurface.apply_outcome(old, 'supersede', newer=new)
    assert set(changed) == {old, new}
    assert links.load_note(old)[0]['superseded_by'] == 'new.md'
    assert links.load_note(new)[0]['supersedes'] == ['old.md']
    env.reindex(old)
    assert resurface.select_candidates(env.store) == []


def test_supersede_errors(env):
    old = env.add('context/old.md', note(ago(400)))
    with pytest.raises(resurface.ResurfaceError, match='newer note'):
        resurface.apply_outcome(old, 'supersede')
    with pytest.raises(resurface.ResurfaceError, match='itself'):
        resurface.apply_outcome(old, 'supersede', newer=old)
    with pytest.raises(resurface.ResurfaceError, match='unknown outcome'):
        resurface.apply_outcome(old, 'delete')


# ── API ───────────────────────────────────────────────────────────────────────

@pytest.fixture
def client(env):
    from api import app
    with patch('api.app._reindex_paths'):
        yield TestClient(app)


def test_api_lists_candidates(env, client):
    env.add('context/old.md', note(ago(400)))
    r = client.get('/api/review/resurface')
    assert r.status_code == 200 and sources(r.json()['candidates']) == {'old.md'}


def test_api_confirm(env, client):
    p = env.add('context/old.md', note(ago(400)))
    r = client.post('/api/review/resurface', json={'source': str(p), 'outcome': 'confirm'})
    assert r.status_code == 200, r.text
    assert r.json()['frontmatter']['verified_count'] == 1


def test_api_supersede_by_filename(env, client):
    old = env.add('context/old.md', note(ago(400)))
    env.add('context/new.md', note(ago(1)))
    r = client.post('/api/review/resurface',
                    json={'source': str(old), 'outcome': 'supersede', 'superseded_by': 'new.md'})
    assert r.status_code == 200, r.text
    assert r.json()['frontmatter']['superseded_by'] == 'new.md'
    again = client.post('/api/review/resurface',
                        json={'source': str(old), 'outcome': 'supersede', 'superseded_by': 'new.md'})
    assert again.status_code == 409


def test_api_refuses_paths_the_index_does_not_know(env, client, tmp_path):
    stray = tmp_path / 'stray.md'
    stray.write_text(note(ago(400)))
    r = client.post('/api/review/resurface', json={'source': str(stray), 'outcome': 'archive'})
    assert r.status_code == 404
    assert 'archived' not in stray.read_text()


def test_api_bad_requests(env, client):
    p = env.add('context/old.md', note(ago(400)))
    assert client.post('/api/review/resurface', json={'source': str(p), 'outcome': 'delete'}).status_code == 422
    assert client.post('/api/review/resurface', json={'source': str(p), 'outcome': 'supersede'}).status_code == 400
    assert client.post('/api/review/resurface', json={'source': str(p), 'outcome': 'supersede',
                                                      'superseded_by': 'nope.md'}).status_code == 404


def test_review_queue_includes_resurfaced(env, client, tmp_path):
    env.add('context/old.md', note(ago(400)))
    with patch('api.app._review_notes_dir', str(tmp_path / 'empty')):
        body = client.get('/api/review/queue').json()
    assert sources(body['resurfaced']) == {'old.md'}


# ── indexer, directly (chunk_file) ─────────────────────────────────────────────

def _chunks(tmp_path, text):
    from core.indexer import chunk_file
    ws = tmp_path / 'cw'
    (ws / 'context').mkdir(parents=True, exist_ok=True)
    p = ws / 'context' / 'n.md'
    p.write_text(text, encoding='utf-8')
    cfg = {'workspace': str(ws), 'chunk_size': 500, 'chunk_overlap': 100}
    return chunk_file(p, ws, cfg)


def test_chunk_file_last_verified_extends_last_updated(tmp_path):
    meta = _chunks(tmp_path, note(ago(400), last_verified=ago(2)))[0].metadata
    assert meta['last_updated'] == ago(2) and meta['decay_factor'] > 0.99
    quoted = _chunks(tmp_path, note(ago(400), last_verified=f"'{ago(3)}'"))[0].metadata
    assert quoted['last_updated'] == ago(3)


def test_chunk_file_archived_sets_marker_without_overriding_superseded(tmp_path):
    assert _chunks(tmp_path, note(ago(5), archived=ago(1)))[0].metadata['superseded_by'] == ARCHIVED_MARKER
    assert _chunks(tmp_path, note(ago(5), archived='true'))[0].metadata['superseded_by'] == ARCHIVED_MARKER
    both = _chunks(tmp_path, note(ago(5), archived=ago(1), superseded_by='new.md'))[0].metadata
    assert both['superseded_by'] == 'new.md'
    assert _chunks(tmp_path, note(ago(5)))[0].metadata['superseded_by'] is None


def test_typed_chunks_do_not_make_a_note_stale(env):
    """With todo 546's obs_type column, a fast-decaying typed chunk must not flag the whole note."""
    p = env.add('context/fresh.md', note(ago(20)))
    try:
        env.store._conn.execute('ALTER TABLE chunks ADD COLUMN obs_type TEXT')
    except Exception:
        pass  # already there (546 merged)
    env.store._conn.execute(
        "INSERT INTO chunks (source, filename, folder, headers, content, confidence, last_updated, decay_factor, obs_type) "
        "VALUES (?, 'fresh.md', 'context', 'Observations > open-question', 'q?', 1.0, ?, 0.2, 'open-question')",
        (str(p), ago(20)))
    assert resurface.select_candidates(env.store) == []
