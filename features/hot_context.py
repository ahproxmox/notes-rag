"""Hot context (todo 548): a small, always-loaded "current state" file in front of the searchable store.

A new session reads this one file to get oriented instead of running ad hoc searches. It is rebuilt
hourly by deploy/rag-hot-context.timer (`python -m features.hot_context`) and served at
GET /api/hot-context.

Sections, from the workspace files (and the index for supersessions):
  In progress         todos with status in_progress
  Waiting on a decision  open todos (pending / in_progress) whose body has a heading like
                      "Decision needed", "Decisions for Angelo" or "Open question(s)"
  Active projects     projects/*.md with status: active (title + goal)
  Recent sessions     sessions/*.md from the last SESSION_DAYS days (date, project, first line of Summary)
  Recent context      context/*.md created or updated in the last CONTEXT_DAYS days
  Recent supersessions  notes with superseded_at in the last SUPERSESSION_DAYS days (old -> new)

Size cap: the rendered file never exceeds `hot_context_max_chars` (indexer.yaml, default
DEFAULT_MAX_CHARS). Overflow rule: while over the cap, drop the item with the lowest confidence
(features/lifecycle.py, by folder), and among equals the oldest. A footer says how many were dropped.
Every item is one line, cut to ITEM_MAX_CHARS.

Output: `hot_context_path` (default <workspace>/notes-rag-generated/hot-context.md). `notes-rag-generated` is in the
indexer's exclude list, so the file is never indexed and never echoes back into search results.
A source that fails to load is named in the file and makes the command exit 1 (fail loud), after
the rest has been written.
"""
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

from core.store import ARCHIVED_MARKER
from features.lifecycle import confidence_for_folder

DEFAULT_MAX_CHARS = 6000
# Excludes match any path component by name, so the folder needs a name no real notes folder has.
GENERATED_DIR = 'notes-rag-generated'
ITEM_MAX_CHARS = 220
SESSION_DAYS = 7
SESSION_LIMIT = 10
CONTEXT_DAYS = 30
SUPERSESSION_DAYS = 30
DECISION_HEADING = re.compile(r'^#{2,4}\s*(decisions? (needed|for angelo|to make|pending)|open questions?)\b',
                              re.IGNORECASE | re.MULTILINE)
# 'todo' is not a valid status to write, but the kanban parser shows it as pending, so match the board.
OPEN_STATUSES = {'pending', 'in_progress', 'todo'}
SECTIONS = ['In progress', 'Waiting on a decision', 'Active projects', 'Recent sessions',
            'Recent context', 'Recent supersessions']


@dataclass
class Item:
    section: str
    text: str
    day: str          # YYYY-MM-DD, '' if unknown (treated as oldest)
    confidence: float


def _split(text: str) -> tuple[dict, str]:
    m = re.match(r'^---\s*\n(.*?)\n---\s*\n?', text, re.DOTALL)
    if not m:
        return {}, text
    try:
        fm = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        fm = {}
    return (fm if isinstance(fm, dict) else {}), text[m.end():]


def _read(path: Path) -> tuple[dict, str]:
    return _split(path.read_text(encoding='utf-8', errors='replace'))


def _day(value) -> str:
    s = str(value or '')[:10]
    return s if re.match(r'^\d{4}-\d{2}-\d{2}$', s) else ''


def _one_line(s: str) -> str:
    s = re.sub(r'\s+', ' ', str(s)).strip()
    return s if len(s) <= ITEM_MAX_CHARS else s[:ITEM_MAX_CHARS - 1].rstrip() + '…'


def _todo_title(path: Path, fm: dict, body: str) -> str:
    if fm.get('title'):
        return str(fm['title'])
    m = re.search(r'^#\s+(.+)', body, re.MULTILINE)
    return m.group(1) if m else path.stem.lstrip('0123456789-')


def todo_items(ws: Path) -> list[Item]:
    out = []
    conf = confidence_for_folder('todos')
    for p in sorted((ws / 'todos').glob('*.md')):
        fm, body = _read(p)
        status = str(fm.get('status') or 'pending')
        if status not in OPEN_STATUSES:
            continue
        tid = fm.get('id') or (re.match(r'^(\d+)', p.name) or [None, '?'])[1]
        proj = f" ({fm['project']})" if fm.get('project') else ''
        line = f'{tid}: {_todo_title(p, fm, body)}{proj}'
        day = _day(fm.get('updated') or fm.get('created'))
        if status == 'in_progress':
            out.append(Item('In progress', line, day, conf))
        if DECISION_HEADING.search(body):
            out.append(Item('Waiting on a decision', line, day, conf))
    return out


def project_items(ws: Path) -> list[Item]:
    out = []
    conf = confidence_for_folder('projects')
    for p in sorted((ws / 'projects').glob('*.md')):
        fm, _ = _read(p)
        if str(fm.get('status', '')).lower() != 'active':
            continue
        goal = f": {fm['goal']}" if fm.get('goal') else ''
        out.append(Item('Active projects', f"{fm.get('title') or p.stem}{goal}",
                        _day(fm.get('updated') or fm.get('created')), conf))
    return out


def session_items(ws: Path, today: date) -> list[Item]:
    cutoff = (today - timedelta(days=SESSION_DAYS)).isoformat()
    conf = confidence_for_folder('sessions')
    found = []
    for p in (ws / 'sessions').glob('*.md'):
        fm, body = _read(p)
        day = _day(fm.get('date')) or _day(p.name)
        if not day or day < cutoff:
            continue
        m = re.search(r'^##\s*Summary\s*\n+(.+)', body, re.MULTILINE)
        summary = m.group(1) if m else p.stem
        first = re.split(r'(?<=[.!?])\s', summary.strip(), maxsplit=1)[0]
        proj = f" [{fm['project']}]" if fm.get('project') else ''
        found.append(Item('Recent sessions', f'{day}{proj} {first} ({p.name})', day, conf))
    found.sort(key=lambda i: (i.day, i.text), reverse=True)
    return found[:SESSION_LIMIT]


def context_items(ws: Path, today: date) -> list[Item]:
    cutoff = (today - timedelta(days=CONTEXT_DAYS)).isoformat()
    conf = confidence_for_folder('context')
    out = []
    for p in sorted((ws / 'context').glob('*.md')):
        fm, _ = _read(p)
        if fm.get('superseded_by') or fm.get('archived'):
            continue
        day = _day(fm.get('updated') or fm.get('last_verified') or fm.get('created') or fm.get('date'))
        if not day:
            day = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).date().isoformat()
        if day < cutoff:
            continue
        out.append(Item('Recent context', f"{fm.get('title') or p.stem} ({p.name})", day, conf))
    return out


def supersession_items(db_path: str, today: date) -> list[Item]:
    """Human-confirmed supersessions (frontmatter superseded_at), found through the index."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f'index database not found: {db_path}')
    cutoff = (today - timedelta(days=SUPERSESSION_DAYS)).isoformat()
    conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    try:
        rows = conn.execute("SELECT DISTINCT source, superseded_by, folder FROM chunks "
                            "WHERE superseded_by IS NOT NULL AND superseded_by NOT IN ('', ?)",
                            (ARCHIVED_MARKER,)).fetchall()
    finally:
        conn.close()
    out = []
    for source, newer, folder in rows:
        p = Path(source)
        if not p.is_file():
            continue
        fm, _ = _read(p)
        day = _day(fm.get('superseded_at'))
        if not day or day < cutoff:
            continue
        out.append(Item('Recent supersessions', f'{p.name} → {newer}', day,
                        confidence_for_folder(folder or 'root')))
    return out


def render(items: list[Item], generated: str, errors: list[str], dropped: int) -> str:
    lines = ['# Current state', '',
             f'Generated {generated} by notes-rag (todo 548). Read-only snapshot; search for detail.', '']
    for err in errors:
        lines.append(f'> **Source failed:** {err}')
    if errors:
        lines.append('')
    for section in SECTIONS:
        sec = [i for i in items if i.section == section]
        if not sec:
            continue
        sec.sort(key=lambda i: (i.day, i.text), reverse=True)
        lines.append(f'## {section}')
        lines.extend(f'- {_one_line(i.text)}' for i in sec)
        lines.append('')
    if dropped:
        lines.append(f'_{dropped} lower-confidence or older item(s) dropped to stay under the size cap._')
    return '\n'.join(lines).rstrip() + '\n'


def fit(items: list[Item], max_chars: int, generated: str, errors: list[str]) -> tuple[str, int]:
    """Render, dropping the lowest-confidence then oldest item until the text fits."""
    keep = sorted(items, key=lambda i: (i.confidence, i.day or '0000-00-00'))  # drop order: front first
    dropped = 0
    text = render(keep, generated, errors, dropped)
    while len(text) > max_chars and keep:
        keep.pop(0)
        dropped += 1
        text = render(keep, generated, errors, dropped)
    if len(text) > max_chars:  # only the header and error lines left
        text = text[:max_chars]
    return text, dropped


def build(cfg: dict, today: date | None = None, now: datetime | None = None) -> tuple[str, list[str]]:
    today = today or date.today()
    now = now or datetime.now(timezone.utc)
    ws = Path(cfg['workspace'])
    db_path = cfg.get('db_path') or os.path.join(os.path.dirname(cfg.get('chroma_path', '')), 'rag.db')
    items: list[Item] = []
    errors: list[str] = []
    for name, load in [('todos', lambda: todo_items(ws)), ('projects', lambda: project_items(ws)),
                       ('sessions', lambda: session_items(ws, today)), ('context', lambda: context_items(ws, today)),
                       ('supersessions', lambda: supersession_items(db_path, today))]:
        try:
            items.extend(load())
        except Exception as e:
            errors.append(f'{name}: {e}')
    max_chars = int(cfg.get('hot_context_max_chars') or DEFAULT_MAX_CHARS)
    text, _ = fit(items, max_chars, now.strftime('%Y-%m-%d %H:%M UTC'), errors)
    return text, errors


def output_path(cfg: dict) -> Path:
    return Path(cfg.get('hot_context_path') or Path(cfg['workspace']) / GENERATED_DIR / 'hot-context.md')


def write(cfg: dict, text: str) -> Path:
    out = output_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'.tmp_{os.getpid()}_{out.name}')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, out)
    return out


def main() -> int:
    from core.indexer import load_config
    cfg = load_config()
    text, errors = build(cfg)
    out = write(cfg, text)
    print(f'[hot-context] wrote {out} ({len(text)} chars)', flush=True)
    for err in errors:
        print(f'[hot-context] ERROR source failed: {err}', file=sys.stderr, flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
