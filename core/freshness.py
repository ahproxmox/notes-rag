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
RETRY_FAILED_AFTER = 60.0  # seconds

# One check at a time: a second search waits for the first one's (bounded) work, then finds it done.
_lock = threading.Lock()
# path -> (mtime_ns, size, when) of files that failed to index. Retried when they change or after
# RETRY_FAILED_AFTER, so a broken note doesn't slow every search and a passing error heals itself.
_failed: dict[str, tuple[int, int, float]] = {}


def watcher_enabled(cfg) -> bool:
    return bool(cfg.get('watcher', True))


def enabled(cfg) -> bool:
    return bool(cfg.get('reindex_on_search', not watcher_enabled(cfg)))


def _scan(cfg) -> tuple[dict[str, tuple[str, int, int]], list[str]]:
    """({path: (root, mtime_ns, size)} of every indexable markdown file, unavailable roots).

    A root is unavailable when it is missing, empty (most likely a share that isn't mounted) or
    could not be read completely. The caller must not take its absent files for deleted ones.
    """
    from core.indexer import watched_roots
    found, unavailable = {}, []
    for root, exclude in watched_roots(cfg):
        before, errors = len(found), []
        for folder, dirs, files in os.walk(root, onerror=errors.append):
            dirs[:] = [d for d in dirs if d not in exclude]
            for name in files:
                if not name.endswith('.md') or name.startswith('.') or name in exclude:
                    continue
                path = os.path.join(folder, name)
                try:
                    st = os.stat(path)
                except FileNotFoundError:
                    continue  # deleted since the listing, or a dangling link
                except OSError as e:
                    errors.append(e)
                    continue
                found[path] = (root, st.st_mtime_ns, st.st_size)
        if errors:
            print(f'[freshness] could not read all of {root}: {errors[0]}', flush=True)
        if errors or len(found) == before:
            unavailable.append(root)
    return found, unavailable


def _is_gone(source: str, root: str, exclude: set[str]) -> bool:
    """Same rule as indexer.reconcile: deleted, or now under an excluded folder."""
    return not os.path.exists(source) or any(p in exclude for p in Path(source).relative_to(root).parts)


def sync(store, cfg, max_files: int | None = None, max_seconds: float | None = None) -> dict:
    """Index new and changed files and drop deleted ones. None means no limit.

    Returns {'indexed', 'removed', 'behind', 'failed'}: `behind` files are known to be out of
    date but were over the limit; `failed` ones could not be indexed and need a look.
    `unavailable_roots` is added when a watched folder is missing, empty or not fully readable;
    nothing is removed from the index for it.
    """
    from core.indexer import file_hash, index_file, watched_roots
    from features.lifecycle import sweep_decisions_quietly
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    with _lock:
        files, unavailable = _scan(cfg)
        known = store.file_states()

        removed = 0
        absent = {*store.list_sources(), *known} - files.keys()
        for root, exclude in watched_roots(cfg):
            if root in unavailable:
                continue
            for source in [s for s in absent if s.startswith(os.path.join(root, ''))]:
                if _is_gone(source, root, exclude):
                    store.delete_file(source)
                    removed += 1
        for path in _failed.keys() - files.keys():
            del _failed[path]

        stale = [p for p, (_, mtime, size) in files.items() if known.get(p, (None, None))[:2] != (mtime, size)]
        stale.sort(key=lambda p: files[p][1], reverse=True)  # newest edits first

        indexed = behind = 0
        for path in stale:
            root, mtime, size = files[path]
            failed = _failed.get(path)
            if failed and failed[:2] == (mtime, size) and time.monotonic() - failed[2] < RETRY_FAILED_AFTER:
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
                sweep_decisions_quietly(store, path)
                _failed.pop(path, None)
                indexed += 1
            except Exception as e:  # noqa: BLE001 - one bad note must not break search; it is reported
                print(f'[freshness] could not index {Path(path).name}: {e}', flush=True)
                _failed[path] = (mtime, size, time.monotonic())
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
