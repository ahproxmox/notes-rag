"""Stale-note resurfacing (todo 551): bring old or low-confidence notes back for a "still true?" check.

Candidates come from the lifecycle values already on every chunk (features/lifecycle.py):

* past the retention window: decay_factor <= STALE_DECAY (about 180 days since last update or
  last confirmation), or
* low confidence and getting old: confidence < LOW_CONFIDENCE and decay_factor <= LOW_CONF_DECAY
  (about 60 days, e.g. unprocessed inbox notes),

and never a note that is already superseded or archived, or that lives in a folder where "is
this still true?" is the wrong question (session logs, todos, reports, news are records of their
moment, and todos have their own status).

Outcomes, each written to the note's frontmatter and then re-indexed:

* confirm    `last_verified: <today>`, `verified_count` += 1. The indexer treats last_verified
             like an edit date, so decay restarts and the note leaves the queue.
* supersede  links.commit_supersedes(newer, note): the usual supersession commit, both notes
             updated. The indexer hides the old note from default search.
* archive    `archived: <today>`. The note stays on disk (archive, not delete) and the indexer
             hides it from default search with the same filter as superseded notes. Removing the
             field restores it.
"""
from datetime import date
from pathlib import Path

from core.indexer import ARCHIVED_MARKER
from features import links

STALE_DECAY = 0.60        # e^(-λ·180): see lifecycle.DECAY_LAMBDA
LOW_CONFIDENCE = 0.80
LOW_CONF_DECAY = 0.85     # about 57 days
SKIP_FOLDERS = frozenset({'sessions', 'todos', 'reports', 'news', 'filings', 'trash', 'docs-archive'})
OUTCOMES = ('confirm', 'supersede', 'archive')


class ResurfaceError(ValueError):
    """Bad request for an outcome (unknown outcome, missing newer note, not a candidate source)."""


def _reason(confidence: float, decay: float) -> str:
    if decay <= STALE_DECAY:
        return 'past retention window'
    return 'low confidence'


def select_candidates(store, limit: int = 10) -> list[dict]:
    """Stalest notes first, by confidence × decay (the same multiplier search applies)."""
    marks = ','.join('?' * len(SKIP_FOLDERS))
    # Typed observation chunks (todo 546) decay at their own rate; an open question going stale
    # fast must not make its whole note look stale, so judge the note by its untyped chunks.
    cols = {r[1] for r in store._conn.execute('PRAGMA table_info(chunks)')}
    untyped = 'AND obs_type IS NULL' if 'obs_type' in cols else ''
    rows = store._conn.execute(
        f"""SELECT source, MAX(filename), MAX(folder), MIN(confidence), MIN(decay_factor), MAX(last_updated)
            FROM chunks
            WHERE (superseded_by IS NULL OR superseded_by = '')
              AND COALESCE(folder, '') NOT IN ({marks}) {untyped}
            GROUP BY source""",
        sorted(SKIP_FOLDERS),
    ).fetchall()
    out = []
    for source, filename, folder, confidence, decay, last_updated in rows:
        confidence = 1.0 if confidence is None else confidence
        decay = 1.0 if decay is None else decay
        if decay <= STALE_DECAY or (confidence < LOW_CONFIDENCE and decay <= LOW_CONF_DECAY):
            out.append({
                'source': source, 'filename': filename or Path(source).name, 'folder': folder,
                'confidence': confidence, 'decay_factor': decay, 'last_updated': last_updated,
                'score': round(confidence * decay, 4), 'reason': _reason(confidence, decay),
            })
    out.sort(key=lambda c: (c['score'], c['last_updated'] or ''))
    return out[:limit]


def is_indexed_source(store, source: str) -> bool:
    """Outcomes only touch files the index already knows, never an arbitrary path from a request."""
    return store._conn.execute('SELECT 1 FROM chunks WHERE source = ? LIMIT 1', (source,)).fetchone() is not None


def apply_outcome(path: Path, outcome: str, newer: Path | None = None, today: date | None = None) -> list[Path]:
    """Write the outcome to frontmatter. Returns the files that changed (to re-index)."""
    today = today or date.today()
    if outcome not in OUTCOMES:
        raise ResurfaceError(f'unknown outcome {outcome!r}; expected one of {", ".join(OUTCOMES)}')
    if outcome == 'supersede':
        if newer is None:
            raise ResurfaceError('supersede needs the newer note (superseded_by)')
        if newer.resolve() == path.resolve():
            raise ResurfaceError('a note cannot supersede itself')
        links.commit_supersedes(newer, path)  # raises links.ConflictError if already superseded
        return [newer, path]

    fm, body = links.load_note(path)
    if outcome == 'confirm':
        fm['last_verified'] = today.isoformat()
        fm['verified_count'] = int(fm.get('verified_count') or 0) + 1
    else:  # archive
        fm['archived'] = today.isoformat()
    links.atomic_write_single(path, links.serialise_note(fm, body))
    return [path]


__all__ = ['select_candidates', 'apply_outcome', 'is_indexed_source', 'ResurfaceError', 'OUTCOMES',
           'ARCHIVED_MARKER']
