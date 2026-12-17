"""Todo 547: compact search results, then expand the chosen hits."""
import os
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

os.environ.setdefault('OPENROUTER_API_KEY', 'test')

import core.search as search_mod
from api import app
from core.store import Store


class FlatEmbed:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


def _doc(text, **meta):
    return Document(page_content=text, metadata={'filename': 'f.md', 'folder': 'context', **meta})


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = Store(str(tmp_path / 'rag.db'), embed_fn=FlatEmbed())
    monkeypatch.setattr(search_mod, 'get_store', lambda: s)
    monkeypatch.setattr(search_mod, '_get_reranker', lambda: None)
    (tmp_path / 'ws').mkdir()
    (tmp_path / 'indexer.yaml').write_text(f'workspace: {tmp_path}/ws\n')
    monkeypatch.setattr(search_mod, 'CONFIG_PATH', str(tmp_path / 'indexer.yaml'))
    return s


@pytest.fixture
def note(tmp_path, store):
    path = tmp_path / 'ws' / 'backup.md'
    path.write_text('---\ntitle: Backups\n---\n# Backup\nintro\n## Schedule\nThe zebra job runs nightly.\n')
    store.upsert_file(str(path), [
        _doc('# Backup\nintro zebra', filename='backup.md', headers='Backup'),
        _doc('## Schedule\nFiller line here.\nThe zebra job runs nightly.', filename='backup.md',
             headers='Backup > Schedule'),
    ])
    return str(path)


def test_compact_lists_the_same_hits_in_the_same_order(store, note):
    store.upsert_file('/w/other.md', [_doc('zebra ' + 'long text ' * 60, filename='other.md')])
    full = search_mod.retrieve('zebra nightly job', k=5)
    compact = search_mod.retrieve('zebra nightly job', k=5, mode='compact')
    assert len(full) == 3
    assert [c['id'] for c in compact] == [c['id'] for c in full]
    assert [c['score'] for c in compact] == [c['score'] for c in full]
    assert all(set(c) == {'id', 'title', 'path', 'snippet', 'score'} for c in compact)
    assert all(isinstance(c['id'], int) for c in compact)


def test_ids_come_from_either_retriever(store, note):
    assert all(d.metadata['chunk_id'] for d in store.search_bm25('zebra'))
    assert all(d.metadata['chunk_id'] for d in store.search_vector('zebra'))


def test_title_falls_back_to_filename(store):
    store.upsert_file('/w/plain.md', [_doc('zebra', filename='plain.md')])
    assert search_mod.retrieve('zebra', mode='compact')[0]['title'] == 'plain.md'


def test_snippet_is_the_best_matching_line_without_headings():
    text = '## Nightly zebra job\n---\nFiller line.\n  The zebra   job runs nightly.\n'
    assert search_mod._snippet('nightly zebra job', text) == 'The zebra job runs nightly.'


def test_snippet_is_one_line_and_bounded():
    s = search_mod._snippet('x', 'word ' * 200)
    assert len(s) <= search_mod.SNIPPET_CHARS and s.endswith('…')
    assert '\n' not in search_mod._snippet('x', '# Only\n## Headings')


def test_expand_chunks_keeps_the_requested_order(store, note):
    ids = [c['id'] for c in search_mod.retrieve('zebra', mode='compact')]
    items, missing = search_mod.expand(list(reversed(ids)))
    assert [i['id'] for i in items] == list(reversed(ids))
    assert missing == []
    assert any('runs nightly' in i['content'] for i in items)


def test_expand_note_returns_the_file_once(store, note):
    ids = [c['id'] for c in search_mod.retrieve('zebra', mode='compact')]
    items, _ = search_mod.expand(ids, detail='note')
    assert len(items) == 1
    assert items[0]['ids'] == ids and items[0]['path'] == note
    assert items[0]['content'] == open(note).read()


def test_expand_note_without_a_file_uses_stored_chunks(store):
    store.upsert_file('news/a.md', [_doc('part one'), _doc('part two')])
    ids = [r[0] for r in store._conn.execute('SELECT id FROM chunks')]
    items, _ = search_mod.expand(ids[:1], detail='note')
    assert items[0]['content'] == 'part one\n\npart two'


@pytest.mark.parametrize('name', ['secret.md', 'ws/../secret.md', 'ws/link.md', 'ws/secret.env'])
def test_expand_note_never_reads_outside_the_notes(store, tmp_path, name):
    # An ingest caller chooses the source name, so it can point at any file.
    (tmp_path / 'secret.md').write_text('TOP SECRET')
    (tmp_path / 'ws' / 'secret.env').write_text('TOP SECRET')
    (tmp_path / 'ws' / 'link.md').symlink_to(tmp_path / 'secret.md')
    store.upsert_file(f'{tmp_path}/{name}', [_doc('ingested text')])
    ids = [r[0] for r in store._conn.execute('SELECT id FROM chunks')]
    assert search_mod.expand(ids, detail='note')[0][0]['content'] == 'ingested text'


def test_reindexed_ids_are_reported_missing(store, note):
    old = search_mod.retrieve('zebra', mode='compact')[0]['id']
    store.upsert_file(note, [_doc('zebra rewritten')])
    assert search_mod.expand([old]) == ([], [old])


def test_endpoint_two_step(store, note):
    c = TestClient(app)
    hits = c.post('/retrieve', json={'query': 'zebra', 'mode': 'compact'}).json()['chunks']
    r = c.post('/api/retrieve', json={'ids': [hits[0]['id'], 999999]})
    assert r.status_code == 200
    assert [i['id'] for i in r.json()['chunks']] == [hits[0]['id']]
    assert r.json()['missing'] == [999999]


def test_endpoint_default_is_unchanged_chunks(store, note):
    chunk = TestClient(app).post('/retrieve', json={'query': 'zebra'}).json()['chunks'][0]
    assert {'content', 'source', 'path', 'headers', 'folder', 'score', 'lifecycle_score'} <= set(chunk)


@pytest.mark.parametrize('body', [
    {}, {'query': 'q', 'ids': [1]}, {'ids': []}, {'ids': list(range(21))},
    {'query': 'q', 'mode': 'bogus'}, {'ids': [1], 'detail': 'bogus'},
])
def test_endpoint_rejects_bad_requests(body):
    with patch.object(sys.modules['api.app'], 'retrieve', side_effect=AssertionError('must not search')):
        assert TestClient(app).post('/retrieve', json=body).status_code == 422
