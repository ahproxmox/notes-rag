"""Todo 550: without the watcher, searches re-index changed files first."""
import json
import os
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

os.environ.setdefault('OPENROUTER_API_KEY', 'test')

import core.freshness as fresh
import core.indexer as indexer
import core.search as search_mod
from api import app
from core.store import Store


class CountingEmbed:
    def __init__(self):
        self.docs = 0

    def embed_documents(self, texts):
        self.docs += len(texts)
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


@pytest.fixture
def env(tmp_path, monkeypatch):
    ws, extra = tmp_path / 'ws', tmp_path / 'vault'
    (ws / 'context').mkdir(parents=True)
    (ws / 'trash').mkdir()
    extra.mkdir()
    cfg = {'workspace': str(ws), 'exclude': ['trash'], 'watch_extra': [str(extra)], 'watcher': False,
           'chunk_size': 500, 'chunk_overlap': 100, 'embedding_model': 'fake', 'rerank': False}
    cfg_path = tmp_path / 'indexer.yaml'

    def configure(**changes):
        cfg.update(changes)
        cfg_path.write_text(yaml.safe_dump(cfg))
    configure()
    monkeypatch.setattr(indexer, 'CONFIG_PATH', str(cfg_path))
    monkeypatch.setattr(search_mod, 'CONFIG_PATH', str(cfg_path))
    monkeypatch.setattr(fresh, '_failed', {})
    embed = CountingEmbed()
    store = Store(str(tmp_path / 'rag.db'), embed_fn=embed)
    monkeypatch.setattr(search_mod, '_store', store)
    monkeypatch.setattr(search_mod, '_reranker', None)

    def write(rel, text, root=ws):
        path = root / rel
        path.write_text(text, encoding='utf-8')
        return str(path)
    write('keep.md', 'vault anchor', extra)
    return SimpleNamespace(ws=ws, extra=extra, cfg=cfg, configure=configure, store=store, embed=embed, write=write)


def retrieve(query):
    r = TestClient(app).post('/retrieve', json={'query': query})
    assert r.status_code == 200, r.text
    return r.json()


def contents(body):
    return ' '.join(c['content'] for c in body['chunks'])


def test_search_follows_edits_without_a_watcher(env):
    env.write('context/other.md', 'unrelated')
    path = env.write('context/a.md', '# Note\nthe colour is zebra')
    assert 'zebra' in contents(retrieve('zebra'))

    env.write('context/a.md', '# Note\nthe colour is now giraffe')
    body = retrieve('giraffe')
    assert 'giraffe' in contents(body) and 'zebra' not in contents(body)
    assert body['index'] == {'indexed': 1, 'removed': 0, 'behind': 0, 'failed': 0}

    os.unlink(path)
    body = retrieve('giraffe')
    assert body['index']['removed'] == 1 and 'giraffe' not in contents(body)


def test_only_changed_files_are_embedded_again(env):
    for i in range(5):
        env.write(f'context/{i}.md', f'note {i}')
    fresh.ensure_fresh()
    before = env.embed.docs
    assert fresh.ensure_fresh()['indexed'] == 0
    assert env.embed.docs == before
    env.write('context/3.md', 'note three, edited')
    assert fresh.ensure_fresh()['indexed'] == 1
    assert env.embed.docs == before + 1


def test_touched_file_with_same_content_is_not_embedded(env):
    path = env.write('context/a.md', 'same')
    fresh.ensure_fresh()
    before = env.embed.docs
    os.utime(path, (1, 1))
    assert fresh.ensure_fresh()['indexed'] == 0
    assert env.embed.docs == before
    assert env.store.file_states()[path][0] == 1_000_000_000


def test_limit_reports_what_is_left_and_catches_up(env):
    fresh.ensure_fresh()
    for i in range(5):
        path = env.write(f'context/{i}.md', f'note {i}')
        os.utime(path, (1000 + i, 1000 + i))
    env.configure(reindex_max_files=2)
    assert retrieve('note')['index'] == {'indexed': 2, 'removed': 0, 'behind': 3, 'failed': 0}
    names = {os.path.basename(s) for s in env.store.file_states()}
    assert {'4.md', '3.md'} <= names and '0.md' not in names  # newest edits first
    assert fresh.ensure_fresh()['behind'] == 1
    assert fresh.ensure_fresh()['behind'] == 0


def test_time_limit(env):
    env.write('context/a.md', 'x')
    env.configure(reindex_max_seconds=0)
    assert fresh.ensure_fresh() == {'indexed': 0, 'removed': 0, 'behind': 2, 'failed': 0}


def test_extra_roots_excludes_and_empty_files(env):
    env.write('v.md', 'vault zebra', env.extra)
    env.write('trash/t.md', 'binned')
    empty = env.write('context/empty.md', '')
    fresh.ensure_fresh()
    assert {os.path.basename(s) for s in env.store.list_sources()} == {'keep.md', 'v.md'}
    assert empty in env.store.file_states()
    assert fresh.ensure_fresh()['indexed'] == 0  # an empty file isn't indexed again every time


def test_moving_into_an_excluded_folder_removes_it(env):
    env.write('context/other.md', 'y')
    path = env.write('context/a.md', 'x')
    fresh.ensure_fresh()
    os.rename(path, env.ws / 'trash' / 'a.md')
    assert fresh.ensure_fresh()['removed'] == 1


def test_unavailable_root_keeps_its_chunks(env):
    path = env.write('context/a.md', 'x')
    fresh.ensure_fresh()
    os.rename(env.ws, str(env.ws) + '-gone')
    result = fresh.ensure_fresh()
    assert result['removed'] == 0 and result['unavailable_roots'] == [str(env.ws)]
    env.ws.mkdir()  # an unmounted share leaves an empty folder
    assert fresh.ensure_fresh()['removed'] == 0
    assert path in env.store.list_sources()


def test_non_file_sources_are_left_alone(env):
    from langchain_core.documents import Document
    env.store.upsert_file('news/a.md', [Document(page_content='n', metadata={'filename': 'a.md', 'folder': 'news'})])
    fresh.ensure_fresh()
    assert 'news/a.md' in env.store.list_sources()


def test_failing_file_is_reported_once_and_retried_after_a_change(env, monkeypatch):
    bad = env.write('context/bad.md', 'bad')
    real, calls = indexer.chunk_file, []

    def chunk(path, *a):
        if str(path) == bad:
            calls.append(1)
            if len(calls) == 1:
                raise ValueError('boom')
        return real(path, *a)
    monkeypatch.setattr(indexer, 'chunk_file', chunk)
    assert fresh.ensure_fresh()['failed'] == 1
    assert fresh.ensure_fresh()['failed'] == 1 and len(calls) == 1
    env.write('context/bad.md', 'fixed now')
    assert fresh.ensure_fresh() == {'indexed': 1, 'removed': 0, 'behind': 0, 'failed': 0}


def test_passing_error_heals_without_an_edit(env, monkeypatch):
    env.write('context/a.md', 'x')
    real = env.embed.embed_documents
    monkeypatch.setattr(env.embed, 'embed_documents', lambda t: (_ for _ in ()).throw(RuntimeError('down')))
    assert fresh.ensure_fresh()['failed'] == 2
    monkeypatch.setattr(env.embed, 'embed_documents', real)
    assert fresh.ensure_fresh()['indexed'] == 0  # not hammered on every search
    monkeypatch.setattr(fresh, 'RETRY_FAILED_AFTER', 0)
    assert fresh.ensure_fresh() == {'indexed': 2, 'removed': 0, 'behind': 0, 'failed': 0}


def test_unreadable_folder_removes_nothing(env, monkeypatch):
    env.write('root.md', 'r')
    path = env.write('context/a.md', 'x')
    fresh.ensure_fresh()
    real = os.scandir

    def scandir(p):
        if str(p).endswith('context'):
            raise PermissionError(13, 'denied', str(p))
        return real(p)
    monkeypatch.setattr(os, 'scandir', scandir)
    result = fresh.ensure_fresh()
    assert result['removed'] == 0 and result['unavailable_roots'] == [str(env.ws)]
    assert path in env.store.list_sources()


def test_unreadable_file_does_not_break_search(env, monkeypatch):
    path = env.write('context/a.md', 'zebra')
    fresh.ensure_fresh()
    real = os.stat

    def stat(p, *a, **k):
        if str(p) == path:
            raise PermissionError(13, 'denied', path)
        return real(p, *a, **k)
    monkeypatch.setattr(os, 'stat', stat)
    assert 'zebra' in contents(retrieve('zebra'))


def test_indexed_file_the_scan_skips_is_kept(env):
    env.write('context/a.md', 'x')
    hidden = env.write('context/.hidden.md', 'x')  # a full index build includes these
    indexer.index_file(hidden, env.cfg, env.embed, env.store)
    assert fresh.ensure_fresh()['removed'] == 0
    assert hidden in env.store.list_sources()


def test_database_from_before_this_feature_is_caught_up(env):
    env.write('context/a.md', 'x')
    fresh.ensure_fresh()
    env.store._conn.execute('DELETE FROM index_files')
    env.store._conn.commit()
    assert fresh.sync(env.store, env.cfg)['indexed'] == 2
    assert fresh.ensure_fresh()['indexed'] == 0


def test_watcher_installs_do_no_check_and_keep_the_old_response(env, monkeypatch):
    env.configure(watcher=True)
    monkeypatch.setattr(fresh, 'sync', lambda *a, **k: pytest.fail('must not scan'))
    env.write('context/a.md', 'zebra')
    assert retrieve('zebra') == {'chunks': []}


def test_repo_config_keeps_the_watcher():
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'indexer.yaml')))
    assert fresh.watcher_enabled(cfg) and not fresh.enabled(cfg)


def test_stream_reports_the_index(env):
    (env.ws / 'todos').mkdir()
    env.write('todos/007-x.md', 'a todo')  # a todo lookup answers without an LLM
    r = TestClient(app).post('/search/stream', json={'query': 'todo 7'})
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith('data: ')]
    assert events[0]['type'] == 'retrieved' and events[0]['index']['indexed'] == 2
    assert all('index' not in e for e in events[1:])
