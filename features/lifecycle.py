"""Memory lifecycle: confidence scoring, retention decay, and supersession detection.

All three features feed a lifecycle multiplier applied post-retrieval:
    final_score = rrf_score × confidence × decay_factor

Superseded chunks are filtered at the query layer (include_superseded=False by default).
"""

import math
from datetime import date
from pathlib import Path
from core.store import Store


# ---------------------------------------------------------------------------
# Confidence by source folder
# ---------------------------------------------------------------------------

CONFIDENCE_BY_FOLDER: dict[str, float] = {
    'context':   1.00,  # deliberate decisions and preferences
    'memory':    0.95,  # curated memory files
    'sessions':  0.90,  # recorded work sessions
    'plans':     0.90,  # deliberate plans
    'reference': 0.90,  # reference material
    'proposals': 0.85,
    'todos':     0.85,  # task descriptions (may be stale if completed)
    'reports':   0.80,
    'inbox':     0.70,  # unprocessed / unreviewed notes
}
CONFIDENCE_DEFAULT = 0.80


def confidence_for_folder(folder: str) -> float:
    """Return the confidence weight for a given source folder."""
    return CONFIDENCE_BY_FOLDER.get(folder, CONFIDENCE_DEFAULT)


# ---------------------------------------------------------------------------
# Retention decay
# ---------------------------------------------------------------------------

# Decay constant: 180 days → decay_factor ≈ 0.6
# Derived from: 0.6 = e^(-λ × 180) → λ = -ln(0.6) / 180
DECAY_LAMBDA = -math.log(0.6) / 180  # ≈ 0.002837

# Typed observations (todo 546) decay at their own rate: days until the factor reaches 0.6.
# A fix log stays useful long after the session ("how did we fix X last time?"); an open question
# is stale within weeks (answered or abandoned). Decisions and config changes use the default.
OBS_TYPES = ('decision', 'fix', 'config-change', 'open-question')
DECAY_DAYS_BY_TYPE: dict[str, int] = {'fix': 540, 'open-question': 60}


def decay_lambda(obs_type: str | None = None) -> float:
    days = DECAY_DAYS_BY_TYPE.get(obs_type or '', 180)
    return -math.log(0.6) / days


def compute_decay_factor(last_updated: str | None, obs_type: str | None = None) -> float:
    """Compute retention decay factor from a YYYY-MM-DD date string.

    Returns 1.0 for unknown or future dates, decays exponentially with age.
    Untyped: at 30 days ≈ 0.92; at 180 days ≈ 0.60; at 365 days ≈ 0.36.
    Typed observations use DECAY_DAYS_BY_TYPE.
    """
    if not last_updated:
        return 1.0
    try:
        updated = date.fromisoformat(str(last_updated)[:10])
        days = (date.today() - updated).days
        if days <= 0:
            return 1.0
        return round(math.exp(-decay_lambda(obs_type) * days), 4)
    except (ValueError, TypeError):
        return 1.0


# ---------------------------------------------------------------------------
# Lifecycle recalculation (startup + on-demand)
# ---------------------------------------------------------------------------

def recalculate_lifecycle(store: Store) -> dict:
    """Recompute confidence and decay_factor for all chunks from current date.

    Batches updates per source file rather than per chunk for efficiency.
    Returns a summary dict with 'sources_updated'.
    """
    rows = store._conn.execute(
        'SELECT DISTINCT source, folder, last_updated FROM chunks'
    ).fetchall()

    # One UPDATE per source; typed observation chunks get their own decay rate (todo 546).
    typed = sorted(DECAY_DAYS_BY_TYPE)
    case = ' '.join('WHEN ? THEN ?' for _ in typed)
    updated = 0
    for source, folder, last_updated in rows:
        new_confidence = confidence_for_folder(folder or 'root')
        new_decay = compute_decay_factor(last_updated)
        typed_params = [x for t in typed for x in (t, compute_decay_factor(last_updated, t))]
        store._conn.execute(
            f'UPDATE chunks SET confidence = ?, decay_factor = CASE obs_type {case} ELSE ? END WHERE source = ?',
            (new_confidence, *typed_params, new_decay, source),
        )
        updated += 1

    store._conn.commit()
    print(f'[lifecycle] recalculated {updated} sources', flush=True)
    return {'sources_updated': updated}


# ---------------------------------------------------------------------------
# Supersession sweep (triggered per-file after indexing)
# ---------------------------------------------------------------------------

SUPERSESSION_THRESHOLD = 0.92


def supersession_sweep(store: Store, source: str) -> list[tuple[str, str]]:
    """Detect if a newly indexed file supersedes (or is superseded by) similar notes.

    Uses the first chunk of `source` as a representative query, searches for
    similar chunks in the same wing/room, and marks the older file as
    superseded_by the newer one when cosine similarity > SUPERSESSION_THRESHOLD.

    Only compares within the same wing+room to avoid false positives across topics.
    Returns list of (superseded_source, superseding_source) pairs.
    """
    row = store._conn.execute(
        'SELECT wing, room, last_updated FROM chunks WHERE source = ? LIMIT 1',
        (source,),
    ).fetchone()
    if not row or not row[0] or not row[1]:
        # Skip if wing/room not classified — too risky without topic scope
        return []

    wing, room, source_updated = row

    first_chunk = store._conn.execute(
        'SELECT content FROM chunks WHERE source = ? LIMIT 1',
        (source,),
    ).fetchone()
    if not first_chunk:
        return []

    # Search for similar chunks in same wing/room, excluding already-superseded notes
    similar_docs = store.search_vector(
        first_chunk[0], k=20, wing=wing, room=room, include_superseded=False,
    )

    # Deduplicate by source, keep highest similarity score
    candidates: dict[str, tuple[float, str | None]] = {}
    for doc in similar_docs:
        other_source = doc.metadata.get('source', '')
        if not other_source or other_source == source:
            continue
        sim = float(doc.metadata.get('similarity', 0.0))
        if sim < SUPERSESSION_THRESHOLD:
            continue
        if other_source not in candidates or candidates[other_source][0] < sim:
            other_row = store._conn.execute(
                'SELECT last_updated FROM chunks WHERE source = ? LIMIT 1',
                (other_source,),
            ).fetchone()
            candidates[other_source] = (sim, other_row[0] if other_row else None)

    if not candidates:
        return []

    superseded_pairs: list[tuple[str, str]] = []
    source_date = (source_updated or '')[:10] or '0000-01-01'

    for other_source, (sim, other_updated) in candidates.items():
        other_date = (other_updated or '')[:10] or '0000-01-01'

        if source_date >= other_date:
            # source is newer → mark other as superseded by source
            store._conn.execute(
                'UPDATE chunks SET superseded_by = ? WHERE source = ?',
                (Path(source).name, other_source),
            )
            superseded_pairs.append((other_source, source))
            print(
                f'[lifecycle] {Path(other_source).name} superseded by'
                f' {Path(source).name} (sim={sim:.3f})',
                flush=True,
            )
        else:
            # other is newer → mark source as superseded by other
            store._conn.execute(
                'UPDATE chunks SET superseded_by = ? WHERE source = ?',
                (Path(other_source).name, source),
            )
            superseded_pairs.append((source, other_source))
            print(
                f'[lifecycle] {Path(source).name} superseded by'
                f' {Path(other_source).name} (sim={sim:.3f})',
                flush=True,
            )

    if superseded_pairs:
        store._conn.commit()

    return superseded_pairs


# ---------------------------------------------------------------------------
# Decision supersession (todo 546): a newer decision replaces an older one
# ---------------------------------------------------------------------------

DECISION_SUPERSESSION_THRESHOLD = 0.92


def sweep_decisions_quietly(store: Store, source: str) -> None:
    """Decision sweep for reindex paths outside the watcher (todo 652). Logs and records failures."""
    try:
        decision_supersession_sweep(store, str(source))
    except Exception as e:  # noqa: BLE001 - the note is indexed; a failed sweep must not undo that
        from core.health import health
        print(f'[lifecycle] decision sweep failed for {source}: {e}', flush=True)
        health.record_failure(str(source), f'decision_supersession_sweep: {e}')


def decision_supersession_sweep(store: Store, source: str) -> list[tuple[int, str]]:
    """Mark older decision observations superseded by near-identical newer ones, chunk by chunk.

    Only decisions are compared, only with decisions, and only within the same project (a decision
    with no project is skipped: too risky without a topic scope). The whole note is never marked,
    just the decision chunk, so the rest of an old session note stays searchable.

    Symmetric like supersession_sweep: when an old note is re-indexed (which rewrites its chunks
    and clears chunk-level marks), sweeping it marks its decision superseded again by the newer one.
    Returns [(superseded_chunk_id, superseding_filename)].
    """
    rows = store._conn.execute(
        "SELECT id, content, project, last_updated FROM chunks "
        "WHERE source = ? AND obs_type = 'decision' AND project IS NOT NULL AND project != ''",
        (source,),
    ).fetchall()
    marked: list[tuple[int, str]] = []
    for chunk_id, content, project, updated in rows:
        # Same-day ties go to the later filename: notes start with date and hour (todo 652).
        mine = ((updated or '')[:10] or '0000-01-01', Path(source).name, source)
        for doc in store.search_vector(content, k=10, project=project, obs_type='decision',
                                       include_superseded=False):
            other_source = doc.metadata.get('source', '')
            if not other_source or other_source == source:
                continue
            if float(doc.metadata.get('similarity', 0.0)) < DECISION_SUPERSESSION_THRESHOLD:
                continue
            theirs = ((doc.metadata.get('last_updated') or '')[:10] or '0000-01-01',
                      Path(other_source).name, other_source)
            if mine > theirs:
                older_id, newer_name = doc.metadata.get('chunk_id'), Path(source).name
            else:
                older_id, newer_name = chunk_id, Path(other_source).name
            store._conn.execute('UPDATE chunks SET superseded_by = ? WHERE id = ?', (newer_name, older_id))
            marked.append((older_id, newer_name))
            print(f'[lifecycle] decision chunk {older_id} superseded by {newer_name}', flush=True)
            if older_id == chunk_id:
                break  # this decision is the old one; nothing more to compare it against
    if marked:
        store._conn.commit()
    return marked
