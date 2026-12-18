"""Typed observations (todo 546): extraction, typed chunks, type filter, typed lifecycle."""
import os
from datetime import date, timedelta

import pytest

os.environ.setdefault('OPENROUTER_API_KEY', 'test')

from core import search as search_mod
from core.indexer import extract_observations, index_file
from core.store import Store
from features import lifecycle


def topic_vec(text):
    """Same vector for the same topic word, so similarity is 1.0 within a topic and low across."""
    for i, word in enumerate(('postgres', 'caddy', 'vault')):
        if word in text.lower():
            v = [0.0] * 384
            v[i] = 1.0
            return v
    v = [0.0] * 384
    v[383] = 1.0
    return v


class TopicEmbed:
    def embed_documents(self, texts):
        return [topic_vec(t) for t in texts]

    def embed_query(self, text):
        return topic_vec(text)


def ago(days):
    return (date.today() - timedelta(days=days)).isoformat()


SESSION = """---
date: {day}
project: {project}
---
## Summary
Moved the database.

## Observations
- decision: {decision}
- fix: Caddy reload failed on a stale env file; restart instead of reload.
  The unit needs a restart for env changes.
- config-change: Vault audit log now ships to Loki.
- open-question: Should backups move off-host?
- a plain note that stays in the body

## Next Steps
- Watch it for a week.
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    ws = tmp_path / 'ws'
    (ws / 'sessions').mkdir(parents=True)
    cfg = {'workspace': str(ws), 'exclude': [], 'chunk_size': 500, 'chunk_overlap': 100, 'embedding_model': 'fake'}
    emb = TopicEmbed()
    store = Store(str(tmp_path / 'rag.db'), embed_fn=emb)
    monkeypatch.setattr(search_mod, '_store', store)
    monkeypatch.setattr(search_mod, '_reranker', None)

    def write(name, day, decision='Use Postgres 16 for the notes database.', project='notes-rag'):
        p = ws / 'sessions' / name
        p.write_text(SESSION.format(day=day, decision=decision, project=project), encoding='utf-8')
        return p

    def add(name, day, decision='Use Postgres 16 for the notes database.', project='notes-rag'):
        p = write(name, day, decision, project)
        index_file(str(p), cfg, emb, store)
        return p
    return type('Env', (), {'store': store, 'cfg': cfg,
                            'add': staticmethod(add), 'write': staticmethod(write)})


def rows(store, source):
    return store._conn.execute('SELECT obs_type, content, headers, superseded_by, id FROM chunks '
                               'WHERE source = ? ORDER BY id', (str(source),)).fetchall()


# ── extraction ────────────────────────────────────────────────────────────────

def test_extract_typed_bullets_and_keep_the_rest():
    body = SESSION.format(day='x', project='p', decision='Pick A.').split('---\n', 2)[2]
    rest, obs = extract_observations(body)
    assert [t for t, _ in obs] == ['decision', 'fix', 'config-change', 'open-question']
    assert obs[1][1].endswith('The unit needs a restart for env changes.')  # continuation joined
    assert 'a plain note that stays in the body' in rest
    assert '- decision:' not in rest and '## Next Steps' in rest and 'Watch it for a week.' in rest


def test_section_with_only_typed_bullets_disappears():
    rest, obs = extract_observations('## Summary\nx\n\n## Observations\n- Fix: done\n\n## Next\ny\n')
    assert obs == [('fix', 'done')] and '## Observations' not in rest and '## Next' in rest


def test_no_section_no_change():
    body = '## Summary\n- decision: not in an observations section\n'
    assert extract_observations(body) == (body, [])


# ── indexing ──────────────────────────────────────────────────────────────────

def test_each_observation_is_its_own_typed_chunk(env):
    p = env.add('2026-12-17-01-db.md', ago(1))
    typed = [(t, c, h) for t, c, h, _, _ in rows(env.store, p) if t]
    assert [t for t, _, _ in typed] == ['decision', 'fix', 'config-change', 'open-question']
    assert typed[0][1] == 'Use Postgres 16 for the notes database.'
    assert typed[0][2] == 'Observations > decision'
    untyped = ' '.join(c for t, c, *_ in rows(env.store, p) if not t)
    assert 'Use Postgres 16' not in untyped  # not duplicated into the body chunks


# ── type filter ───────────────────────────────────────────────────────────────

def test_store_filters_by_type(env):
    env.add('2026-12-17-01-db.md', ago(1))
    hits = env.store.search_vector('postgres', k=10, obs_type='decision')
    assert [h.metadata['obs_type'] for h in hits] == ['decision']
    bm = env.store.search_bm25('caddy restart', k=10, obs_type='fix')
    assert bm and all(h.metadata['obs_type'] == 'fix' for h in bm)


def test_retrieve_and_search_filtered_take_a_type(env, monkeypatch):
    env.add('2026-12-17-01-db.md', ago(1))
    chunks = search_mod.retrieve('backups off-host', k=5, rerank=False, obs_type='open-question')
    assert chunks and {c['type'] for c in chunks} == {'open-question'}
    monkeypatch.setattr(search_mod, '_synthesise', lambda q, docs: 'answer')
    _, _, found = search_mod.search_filtered('vault audit', [], obs_type='config-change')
    assert found and {c['type'] for c in found} == {'config-change'}


def test_api_type_field(env, monkeypatch):
    from fastapi.testclient import TestClient
    from api import app
    env.add('2026-12-17-01-db.md', ago(1))
    c = TestClient(app)
    r = c.post('/api/retrieve', json={'query': 'postgres', 'type': 'decision', 'rerank': False})
    assert r.status_code == 200 and {x['type'] for x in r.json()['chunks']} == {'decision'}
    assert c.post('/api/retrieve', json={'query': 'q', 'type': 'gossip'}).status_code == 422


# ── typed lifecycle ───────────────────────────────────────────────────────────

def test_fix_decays_slower_and_open_question_faster():
    d = ago(180)
    base = lifecycle.compute_decay_factor(d)
    assert lifecycle.compute_decay_factor(d, 'fix') > base > lifecycle.compute_decay_factor(d, 'open-question')
    assert lifecycle.compute_decay_factor(d, 'decision') == base
    assert 0.58 <= lifecycle.compute_decay_factor(ago(540), 'fix') <= 0.62


def test_recalculate_applies_typed_decay(env):
    p = env.add('2025-06-01-01-db.md', ago(180))
    env.store._conn.execute('UPDATE chunks SET decay_factor = 1.0')
    lifecycle.recalculate_lifecycle(env.store)
    got = dict(env.store._conn.execute(
        'SELECT COALESCE(obs_type, "-"), MIN(decay_factor) FROM chunks WHERE source = ? GROUP BY 1',
        (str(p),)).fetchall())
    assert got['fix'] > got['-'] > got['open-question']
    assert got['decision'] == got['-']


def test_lifecycle_multiplier_in_search_uses_type(env):
    env.add('2025-06-01-01-db.md', ago(180))
    hits = {c['type']: c['lifecycle_score'] for c in search_mod.retrieve('caddy', k=20, rerank=False)}
    assert hits['fix'] > hits[None]


# ── decision supersession ─────────────────────────────────────────────────────

def test_newer_decision_supersedes_older_one_only(env):
    old = env.add('2026-10-01-01-db.md', ago(70), decision='Use Postgres 15 for the notes database.')
    new = env.add('2026-12-17-01-db.md', ago(1), decision='Use Postgres 16 for the notes database.')
    marked = lifecycle.decision_supersession_sweep(env.store, str(new))
    assert len(marked) == 1
    old_rows = rows(env.store, old)
    assert [s for t, _, _, s, _ in old_rows if t == 'decision'] == ['2026-12-17-01-db.md']
    assert all(not s for t, _, _, s, _ in old_rows if t != 'decision')  # rest of the old note stays live
    assert all(not s for *_, s, _ in [r[:5] for r in rows(env.store, new)])
    hits = env.store.search_vector('postgres', k=10, obs_type='decision')
    assert [h.metadata['source'] for h in hits] == [str(new)]


def test_reindexing_the_old_note_restores_the_mark(env):
    old = env.add('2026-10-01-01-db.md', ago(70), decision='Use Postgres 15 for the notes database.')
    env.add('2026-12-17-01-db.md', ago(1), decision='Use Postgres 16 for the notes database.')
    old = env.add('2026-10-01-01-db.md', ago(70), decision='Use Postgres 15 for the notes database.')  # rewrite
    lifecycle.decision_supersession_sweep(env.store, str(old))
    assert [s for t, _, _, s, _ in rows(env.store, old) if t == 'decision'] == ['2026-12-17-01-db.md']


def test_other_projects_and_other_topics_are_left_alone(env):
    env.add('2026-10-01-01-db.md', ago(70), project='trading')
    new = env.add('2026-12-17-01-db.md', ago(1))
    env.add('2026-12-16-01-caddy.md', ago(2), decision='Keep Caddy on CT 126.')
    assert lifecycle.decision_supersession_sweep(env.store, str(new)) == []


def test_decisions_without_a_project_are_skipped(env):
    env.add('2026-10-01-01-db.md', ago(70), project='""')
    new = env.add('2026-12-17-01-db.md', ago(1), project='""')
    assert lifecycle.decision_supersession_sweep(env.store, str(new)) == []


def test_same_day_decisions_break_the_tie_by_filename(env):
    # Todo 652: two decisions from the same day used to go to whichever note was swept last.
    later = env.add('2026-12-17-09-db.md', ago(1), decision='Use Postgres 16 for the notes database.')
    earlier = env.add('2026-12-17-01-db.md', ago(1), decision='Use Postgres 15 for the notes database.')
    for swept in (earlier, later):  # same outcome whichever note is swept
        lifecycle.decision_supersession_sweep(env.store, str(swept))
        assert [s for t, _, _, s, _ in rows(env.store, earlier) if t == 'decision'] == ['2026-12-17-09-db.md']
        assert all(not s for t, _, _, s, _ in rows(env.store, later) if t == 'decision')


def test_search_time_reindex_runs_the_decision_sweep(env):
    # Todo 652: notes indexed by the freshness check skipped the sweep.
    from core import freshness
    old = env.add('2026-10-01-01-db.md', ago(70), decision='Use Postgres 15 for the notes database.')
    env.write('2026-12-17-01-db.md', ago(1), decision='Use Postgres 16 for the notes database.')
    assert freshness.sync(env.store, {**env.cfg, 'watcher': False})['indexed'] == 1
    assert [s for t, _, _, s, _ in rows(env.store, old) if t == 'decision'] == ['2026-12-17-01-db.md']


def test_api_reindex_runs_the_decision_sweep(env, monkeypatch):
    # Todo 652: link confirm and resurface outcomes reindex through _reindex_paths.
    import importlib
    app_mod = importlib.import_module('api.app')
    from core import indexer
    monkeypatch.setattr(indexer, 'load_config', lambda: env.cfg)
    old = env.add('2026-10-01-01-db.md', ago(70), decision='Use Postgres 15 for the notes database.')
    new = env.write('2026-12-17-01-db.md', ago(1), decision='Use Postgres 16 for the notes database.')
    app_mod._reindex_paths([str(new)])
    assert [s for t, _, _, s, _ in rows(env.store, old) if t == 'decision'] == ['2026-12-17-01-db.md']


# ── review follow-ups ─────────────────────────────────────────────────────────

def test_reembed_keeps_a_decision_mark_on_its_chunk_only(env, tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        'reembed_script', Path(__file__).resolve().parent.parent / 'scripts' / 'reembed.py')
    reembed_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reembed_script)

    env.add('2026-10-01-01-db.md', ago(70), decision='Use Postgres 15 for the notes database.')
    env.add('2026-12-17-01-db.md', ago(1), decision='Use Postgres 16 for the notes database.')
    old = lifecycle.decision_supersession_sweep(env.store, str(env.store.list_sources()[-1]))
    assert len(old) == 1
    old_db = env.store._conn.execute('PRAGMA database_list').fetchone()[2]
    ws = Path(env.store.list_sources()[0]).parent.parent
    cfg = {'workspace': str(ws), 'exclude': [], 'chunk_size': 500, 'chunk_overlap': 100, 'embedding_model': 'fake'}
    new_path = str(tmp_path / 'new.db')
    counts = reembed_script.reembed(old_db, new_path, cfg, TopicEmbed(), log=lambda *_: None)
    assert counts['failed'] == 0
    new = Store(new_path)
    marked = new._conn.execute("SELECT filename, obs_type, superseded_by FROM chunks "
                               "WHERE superseded_by IS NOT NULL AND superseded_by != ''").fetchall()
    assert marked == [('2026-10-01-01-db.md', 'decision', '2026-12-17-01-db.md')]


def test_search_rejects_type_with_custom_weights(env):
    from fastapi.testclient import TestClient
    from api import app
    r = TestClient(app).post('/api/search', json={'query': 'q', 'type': 'fix',
                                                  'bm25_weight': 0.5, 'vector_weight': 0.5})
    assert r.status_code == 400 and 'type cannot be combined' in r.json()['detail']


def test_stream_filters_by_type(env, monkeypatch):
    import asyncio
    import json as _json
    env.add('2026-12-17-01-db.md', ago(1))

    class NoLLM:
        async def astream(self, _):
            return
            yield
    monkeypatch.setattr(search_mod, '_get_llm', lambda: NoLLM())

    async def collect():
        return [e async for e in search_mod.search_stream('caddy restart', obs_type='fix')]
    events = [_json.loads(e[len('data: '):]) for e in asyncio.run(collect())]
    retrieved = next(e for e in events if e['type'] == 'retrieved')
    assert retrieved['chunks'] and {c['type'] for c in retrieved['chunks']} == {'fix'}
