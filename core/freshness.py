"""Bring the index up to date at search time, for installs that don't run the watcher (todo 550).

Every indexed file has its mtime, size and content hash recorded (store.index_files). Before a
search, ensure_fresh() stats the markdown files under the watched roots and re-embeds only the
ones that changed, up to a file count and a time limit, so one search can't turn into a full
index build. Whatever is left over is reported in the response and picked up by later searches.

indexer.yaml:
  watcher: true              run infra/watcher.py (always-fresh index; nothing is checked here)
  reindex_on_search: ...     defaults to the opposite of `watcher`
  reindex_max_files: 20      most files re-embedded by one search
  reindex_max_seconds: 5     stop starting new files after this long
"""
import os
import threading
import time
from pathlib import Path

DEFAULT_MAX_FILES = 20
DEFAULT_MAX_SECONDS = 5.0

# One check at a time: a second search waits for the first one's (bounded) work, then finds it done.
_lock = threading.Lock()
# path -> (mtime_ns, size) of files that failed to index; retried only once they change.
_failed: dict[str, tuple[int, int]] = {}


def watcher_enabled(cfg) -> bool:
    return bool(cfg.get('watcher', True))


def enabled(cfg) -> bool:
    return bool(cfg.get('reindex_on_search', not watcher_enabled(cfg)))


def _scan(cfg) -> tuple[dict[str, tuple[str, int, int]], list[str]]:
    """({path: (root, mtime_ns, size)} of every indexable markdown file, roots with no files).

    A missing or empty root is most likely a share that isn't mounted, so the caller must not
    read it as "every note was deleted".
    """
    from core.indexer import watched_roots
    found, unavailable = {}, []
    for root, exclude in watched_roots(cfg):
        before = len(found)
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in exclude]
            for name in files:
                if not name.endswith('.md') or name.startswith('.') or name in exclude:
                    continue
                path = os.path.join(folder, name)
                try:
                    st = os.stat(path)
                except FileNotFoundError:
                    continue  # deleted since the listing, or a dangling link
                found[path] = (root, st.st_mtime_ns, st.st_size)
        if len(found) == before:
            unavailable.append(root)
    return found, unavailable


def sync(store, cfg, max_files: int | None = None, max_seconds: float | None = None) -> dict:
    """Index new and changed files and drop deleted ones. None means no limit.

    Returns {'indexed', 'removed', 'behind', 'failed'}: `behind` files are known to be out of
    date but were over the limit; `failed` ones could not be indexed and need a look.
    `unavailable_roots` is added when a watched folder is missing or empty; its chunks are kept.
    """
    from core.indexer import file_hash, index_file, watched_roots
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    with _lock:
        files, unavailable = _scan(cfg)
        known = store.file_states()
        prefixes = tuple(os.path.join(root, '') for root, _ in watched_roots(cfg) if root not in unavailable)

        removed = 0
        indexed_sources = {*store.list_sources(), *known}
        for source in {s for s in indexed_sources if s.startswith(prefixes)} - files.keys():
            store.delete_file(source)
            removed += 1
        for path in _failed.keys() - files.keys():
            del _failed[path]

        stale = [p for p, (_, mtime, size) in files.items() if known.get(p, (None, None))[:2] != (mtime, size)]
        stale.sort(key=lambda p: files[p][1], reverse=True)  # newest edits first

        indexed = behind = 0
        for path in stale:
            root, mtime, size = files[path]
            if _failed.get(path) == (mtime, size):
                continue
            if (max_files is not None and indexed >= max_files) or \
                    (deadline is not None and time.monotonic() >= deadline):
                behind += 1
                continue
            try:
                if path in known and known[path][2] == file_hash(path):
                    store.set_file_state(path, mtime, size, known[path][2])  # touched, same content
                    continue
                index_file(path, {**cfg, 'workspace': root}, store.embed_fn, store)
                _failed.pop(path, None)
                indexed += 1
            except Exception as e:  # noqa: BLE001 - one bad note must not break search; it is reported
                print(f'[freshness] could not index {Path(path).name}: {e}', flush=True)
                _failed[path] = (mtime, size)
        result = {'indexed': indexed, 'removed': removed, 'behind': behind, 'failed': len(_failed)}
        if unavailable:
            result['unavailable_roots'] = unavailable
    if any(result.values()):
        print(f'[freshness] {result}', flush=True)
    return result


def ensure_fresh() -> dict | None:
    """Bounded sync before a search. None when the watcher keeps the index current."""
    from core.indexer import load_config
    from core.search import get_store
    cfg = load_config()
    if not enabled(cfg):
        return None
    return sync(get_store(), cfg,
                max_files=int(cfg.get('reindex_max_files', DEFAULT_MAX_FILES)),
                max_seconds=float(cfg.get('reindex_max_seconds', DEFAULT_MAX_SECONDS)))
