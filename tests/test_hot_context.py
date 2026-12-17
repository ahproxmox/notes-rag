"""Hot context (todo 548): sources, size cap and overflow rule, output, API."""
import sqlite3
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api import auth as auth_mod
from features import hot_context as hc

TODAY = date(2026, 12, 17)
NOW = datetime(2026, 12, 17, 3, 0, tzinfo=timezone.utc)


def ago(days):
    return (TODAY - timedelta(days=days)).isoformat()


def fm(**kv):
    return '---\n' + '\n'.join(f'{k}: {v}' for k, v in kv.items()) + '\n---\n'


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / 'ws'
    for d in ('todos', 'projects', 'sessions', 'context'):
        (w / d).mkdir(parents=True)
    db = tmp_path / 'rag.db'
    conn = sqlite3.connect(db)
    conn.execute('CREATE TABLE chunks (source TEXT, superseded_by TEXT, folder TEXT)')
    conn.commit()
    conn.close()

    def write(rel, text):
        p = w / rel
        p.write_text(text, encoding='utf-8')
        return p

    def supersede(rel, newer, when):
        p = write(rel, fm(title='Old', superseded_by=newer, superseded_at=when) + '\nold\n')
        c = sqlite3.connect(db)
        c.execute('INSERT INTO chunks VALUES (?, ?, ?)', (str(p), newer, rel.split('/')[0]))
        c.commit()
        c.close()

    cfg = {'workspace': str(w), 'db_path': str(db)}
    return type('WS', (), {'root': w, 'cfg': cfg, 'write': staticmethod(write), 'supersede': staticmethod(supersede)})


def build(ws, **cfg):
    return hc.build(ws.cfg | cfg, today=TODAY, now=NOW)


# ── sections ──────────────────────────────────────────────────────────────────

def test_in_progress_and_waiting_todos(ws):
    ws.write('todos/580-vm.md', fm(id=580, title='"Migrate to the VM"', status='in_progress', project='identity',
                                   created=ago(50)) + '\nbody\n')
    ws.write('todos/650-trading.md', fm(id=650, title='Decommission trading', status='pending', created=ago(1))
             + '\n## Decisions for Angelo\n\n1. Data to keep.\n')
    ws.write('todos/100-done.md', fm(id=100, title='Done thing', status='completed') + '\n## Decision needed\n')
    ws.write('todos/101-plain.md', fm(id=101, title='Plain pending', status='pending') + '\nnothing to decide\n')
    text, errors = build(ws)
    assert errors == []
    assert '## In progress\n- 580: Migrate to the VM (identity)' in text
    assert '## Waiting on a decision\n- 650: Decommission trading' in text
    assert 'Done thing' not in text and 'Plain pending' not in text


def test_decision_heading_in_body_text_only_not_prose(ws):
    ws.write('todos/1-a.md', fm(id=1, title='Mentions', status='pending') + '\nWe discussed decisions needed later.\n')
    assert 'Waiting on a decision' not in build(ws)[0]


def test_active_projects_only(ws):
    ws.write('projects/home.md', fm(title='"Proxmox Home"', status='active', goal='"An editable directory"'))
    ws.write('projects/old.md', fm(title='Old thing', status='archived'))
    text = build(ws)[0]
    assert '- Proxmox Home: An editable directory' in text and 'Old thing' not in text


def test_recent_sessions_first_sentence_newest_first(ws):
    ws.write('sessions/2026-12-16-01-a.md', fm(date=ago(1), project='identity')
             + '\n## Summary\nClosed 543. Lots more detail here.\n')
    ws.write('sessions/2026-12-15-01-b.md', fm(date=ago(2)) + '\n## Summary\nFixed the parser.\n')
    ws.write('sessions/2026-11-01-01-old.md', fm(date=ago(46)) + '\n## Summary\nAncient.\n')
    text = build(ws)[0]
    a = text.index('Closed 543.')
    b = text.index('Fixed the parser.')
    assert a < b and 'Lots more detail' not in text and 'Ancient' not in text
    assert '[identity]' in text


def test_recent_context_skips_old_superseded_archived(ws):
    ws.write('context/new.md', fm(title='Access model', created=ago(6)))
    ws.write('context/old.md', fm(title='Ancient model', created=ago(200)))
    ws.write('context/gone.md', fm(title='Replaced', created=ago(3), superseded_by='new.md'))
    ws.write('context/shelf.md', fm(title='Shelved', created=ago(3), archived=ago(1)))
    text = build(ws)[0]
    assert 'Access model (new.md)' in text
    assert not any(t in text for t in ('Ancient model', 'Replaced', 'Shelved'))


def test_recent_supersessions(ws):
    ws.supersede('context/a.md', 'b.md', ago(3))
    ws.supersede('context/c.md', 'd.md', ago(90))
    text = build(ws)[0]
    assert '- a.md → b.md' in text and 'c.md' not in text


# ── cap and overflow rule ─────────────────────────────────────────────────────

def test_cap_drops_lowest_confidence_then_oldest(ws):
    # todos (0.85) go before sessions (0.90) before context (1.0); oldest first within a folder.
    for i in range(30):
        ws.write(f'todos/{i}-t.md', fm(id=i, title=f'Todo number {i} ' + 'x' * 60, status='in_progress',
                                       created=ago(i)))
    ws.write('context/keep.md', fm(title='Precious decision', created=ago(29)))
    text = build(ws, hot_context_max_chars=1200)[0]
    assert len(text) <= 1200
    assert 'Precious decision' in text            # highest confidence survives
    assert 'Todo number 0 ' in text                # newest todo survives ...
    assert 'Todo number 29 ' not in text           # ... oldest went first
    assert 'dropped to stay under the size cap' in text


def test_default_cap_holds_for_a_big_workspace(ws):
    for i in range(400):
        ws.write(f'todos/{i}-t.md', fm(id=i, title=f'Todo {i} ' + 'y' * 150, status='in_progress', created=ago(i % 40)))
    text = build(ws)[0]
    assert len(text) <= hc.DEFAULT_MAX_CHARS


def test_long_items_cut_to_one_line(ws):
    ws.write('todos/1-long.md', fm(id=1, title='"' + 'word ' * 100 + '"', status='in_progress'))
    line = next(l for l in build(ws)[0].splitlines() if l.startswith('- 1:'))
    assert len(line) <= hc.ITEM_MAX_CHARS + 2 and line.endswith('…')


# ── failures are loud ─────────────────────────────────────────────────────────

def test_missing_index_is_reported_not_hidden(ws):
    ws.write('todos/1-a.md', fm(id=1, title='Still listed', status='in_progress'))
    text, errors = build(ws, db_path='/nonexistent/rag.db')
    assert errors and errors[0].startswith('supersessions:')
    assert '**Source failed:** supersessions' in text and 'Still listed' in text


def test_main_writes_file_and_exit_code(ws, monkeypatch):
    out = ws.root / hc.GENERATED_DIR / 'hot-context.md'
    monkeypatch.setattr('core.indexer.load_config', lambda: ws.cfg)
    assert hc.main() == 0 and out.read_text().startswith('# Current state')
    monkeypatch.setattr('core.indexer.load_config', lambda: ws.cfg | {'db_path': '/nonexistent/rag.db'})
    assert hc.main() == 1 and 'Source failed' in out.read_text()


def test_generated_folder_is_excluded_from_indexing():
    from core.indexer import load_config
    cfg = load_config()
    assert hc.GENERATED_DIR in cfg['exclude'] and 'generated' not in cfg['exclude']
    assert hc.output_path({'workspace': '/w'}).parts[-2] == hc.GENERATED_DIR


# ── API ───────────────────────────────────────────────────────────────────────

def test_api_serves_file_and_404s_before_first_build(ws, monkeypatch):
    from api import app
    monkeypatch.setattr('core.indexer.load_config', lambda: ws.cfg)
    c = TestClient(app)
    r = c.get('/api/hot-context')
    assert r.status_code == 404 and 'not built yet' in r.json()['detail']
    hc.write(ws.cfg, '# Current state\n')
    r = c.get('/api/hot-context')
    assert r.status_code == 200 and r.text == '# Current state\n'
    assert r.headers['content-type'].startswith('text/markdown')


def test_api_needs_the_index_read_scope():
    assert auth_mod.classify('GET', '/api/hot-context') == 'protected'
