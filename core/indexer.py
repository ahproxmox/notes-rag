import hashlib
import os
import re
import yaml
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from .embeddings import ONNXEmbeddings, build_embed_text, EMBED_PREFIX_VERSION
from .store import Store, NEWS_FOLDERS
from .wings import classify_document
from .health import health

# superseded_by value for archived notes; not a filename (todo 551).
ARCHIVED_MARKER = '(archived)'

CONFIG_PATH = os.environ.get('RAG_CONFIG_PATH', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'indexer.yaml'))

def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)

def embedding_model_id(cfg):
    """Full model id; bare names (all-MiniLM-L6-v2) default to sentence-transformers/."""
    name = cfg['embedding_model']
    return name if '/' in name else f'sentence-transformers/{name}'

def get_embeddings(cfg):
    return ONNXEmbeddings(model_name=embedding_model_id(cfg),
                          query_prefix=cfg.get('embedding_query_prefix', ''))

def embedding_meta(cfg):
    """Values compared against the store's meta table at startup."""
    return {
        'embedding_model': embedding_model_id(cfg),
        'embed_prefix_version': EMBED_PREFIX_VERSION if cfg.get('embed_prefix') else '0',
    }

def get_store(cfg, embeddings) -> Store:
    # `db_path` is canonical; `chroma_path` (legacy) only supplies the directory.
    db_path = cfg.get('db_path') or os.path.join(os.path.dirname(cfg['chroma_path']), 'rag.db')
    return Store(db_path, embed_fn=embeddings)

def get_md_files(workspace, exclude):
    files = []
    for path in Path(workspace).rglob('*.md'):
        parts = path.relative_to(workspace).parts
        if any(part in exclude for part in parts):
            continue
        files.append(path)
    return files

OBS_SECTION = re.compile(r'^##[ \t]+Observations[ \t]*\n(.*?)(?=^#{1,2}[ \t]|\Z)', re.MULTILINE | re.DOTALL | re.IGNORECASE)
OBS_BULLET = re.compile(r'^[-*][ \t]+(decision|fix|config-change|open-question)[ \t]*:[ \t]*(.+)$', re.IGNORECASE)


def extract_observations(body: str) -> tuple[str, list[tuple[str, str]]]:
    """Pull typed bullets out of a `## Observations` section (todo 546).

    Returns (body without the typed bullets, [(type, text)]). A bullet's indented continuation
    lines belong to it. Untyped lines stay in the body, so nothing written in the section is lost;
    a section left with only its heading is dropped.
    """
    m = OBS_SECTION.search(body)
    if not m:
        return body, []
    observations: list[tuple[str, str]] = []
    keep: list[str] = []
    current = None
    for line in m.group(1).splitlines():
        b = OBS_BULLET.match(line.strip()) if not line.startswith((' ', '\t')) else None
        if b:
            current = [b.group(1).lower(), b.group(2).strip()]
            observations.append(current)
        elif current is not None and line.startswith((' ', '\t')) and line.strip():
            current[1] += ' ' + line.strip()
        else:
            current = None
            keep.append(line)
    rest = '\n'.join(keep).strip()
    section = f'## Observations\n\n{rest}\n\n' if rest else ''
    new_body = body[:m.start()] + section + body[m.end():]
    return new_body, [tuple(o) for o in observations]


def chunk_file(path, workspace, cfg):
    """Split a markdown file into chunks, preserving header context.

    Two-pass strategy:
    1. MarkdownHeaderTextSplitter splits on #/##/### boundaries, keeping
       each section together and recording the header hierarchy in metadata.
    2. RecursiveCharacterTextSplitter sub-splits any section that exceeds
       chunk_size, so we never send oversized chunks to the embedding model.
    """
    from features.lifecycle import confidence_for_folder, compute_decay_factor
    import datetime as _dt

    loader = TextLoader(str(path), encoding='utf-8', autodetect_encoding=True)
    raw = loader.load()
    text = raw[0].page_content

    # Classify document into wing/room once — all chunks inherit these tags.
    # rel_path is the workspace-relative path used by path_pattern rules.
    rel_path_str = str(path.relative_to(workspace)) if isinstance(workspace, Path) else str(path.relative_to(Path(workspace)))
    wing, room = classify_document(rel_path_str, path.name, text)

    # Extract frontmatter fields we index as metadata columns.
    project = None
    superseded_by = None
    last_updated = None
    fm_match = re.match(r'^---\s*\n(.*?)\n---', text, re.DOTALL)
    if fm_match:
        pm = re.search(r'^project:\s*([^\n]+)', fm_match.group(1), re.MULTILINE)
        if pm:
            project = pm.group(1).strip().strip('"').strip("'")
        sm = re.search(r'^superseded_by:\s*([^\n]+)', fm_match.group(1), re.MULTILINE)
        if sm:
            superseded_by = sm.group(1).strip().strip('"').strip("'")
        # Extract date for lifecycle decay (priority: updated > date > created > date_created)
        for date_field in ('updated', 'date', 'created', 'date_created'):
            dm = re.search(rf'^{date_field}:\s*([^\n]+)', fm_match.group(1), re.MULTILINE)
            if dm:
                candidate = dm.group(1).strip().strip('"').strip("'")
                if re.match(r'^\d{4}-\d{2}-\d{2}', candidate):
                    last_updated = candidate[:10]
                    break
        # A "still true?" confirmation (todo 551) counts as fresh as an edit, so decay restarts.
        vm = re.search(r'^last_verified:\s*["\']?(\d{4}-\d{2}-\d{2})', fm_match.group(1), re.MULTILINE)
        if vm and (not last_updated or vm.group(1) > last_updated):
            last_updated = vm.group(1)
        # Archived from the resurfacing queue (todo 551): kept on disk, hidden from default search
        # through the same filter as superseded notes.
        am = re.search(r'^archived:\s*["\']?(\d{4}-\d{2}-\d{2}|true)', fm_match.group(1), re.MULTILINE)
        if am and not superseded_by:
            superseded_by = ARCHIVED_MARKER

    # Frontmatter is already parsed into metadata columns; as chunk text it is
    # embedding noise. Everything below chunks the body only.
    body = text[fm_match.end():].lstrip('\n') if fm_match else text
    body, observations = extract_observations(body)

    # Fall back to file mtime if no date found in frontmatter
    if not last_updated:
        last_updated = _dt.date.fromtimestamp(path.stat().st_mtime).isoformat()

    rel = path.relative_to(workspace)
    folder = rel.parts[0] if len(rel.parts) > 1 else 'root'
    confidence = confidence_for_folder(folder)
    decay_factor = compute_decay_factor(last_updated)

    # Pass 1: split on markdown headers
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ('#', 'h1'),
            ('##', 'h2'),
            ('###', 'h3'),
            ('####', 'h4'),
        ],
        strip_headers=False,
    )
    header_chunks = md_splitter.split_text(body)

    # Pass 2: sub-split oversized sections
    sub_splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg['chunk_size'],
        chunk_overlap=cfg['chunk_overlap'],
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []

    for section in header_chunks:
        # Build header breadcrumb for context (e.g. "## Setup > ### DNS")
        headers = ' > '.join(
            f"{section.metadata[k]}"
            for k in ('h1', 'h2', 'h3', 'h4')
            if k in section.metadata
        )

        base_meta = {
            'source': str(path),
            'folder': folder,
            'filename': path.name,
            'headers': headers,
            'wing': wing,
            'room': room,
            'project': project,
            'superseded_by': superseded_by,
            'last_updated': last_updated,
            'confidence': confidence,
            'decay_factor': decay_factor,
        }

        if len(section.page_content) > cfg['chunk_size']:
            sub_chunks = sub_splitter.split_text(section.page_content)
            for sc in sub_chunks:
                chunks.append(Document(page_content=sc, metadata=dict(base_meta)))
        else:
            chunks.append(Document(page_content=section.page_content, metadata=dict(base_meta)))

    # Fallback: if header splitting produced nothing (e.g. no headers in file),
    # fall back to simple recursive splitting
    if not chunks:
        fallback = RecursiveCharacterTextSplitter(
            chunk_size=cfg['chunk_size'],
            chunk_overlap=cfg['chunk_overlap'],
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = fallback.create_documents([body]) if body.strip() else []
        for chunk in chunks:
            chunk.metadata.update({
                'source': str(path),
                'folder': folder,
                'filename': path.name,
                'headers': '',
                'wing': wing,
                'room': room,
                'project': project,
                'superseded_by': superseded_by,
                'last_updated': last_updated,
                'confidence': confidence,
                'decay_factor': decay_factor,
            })

    # Typed observations (todo 546): one chunk each, so search can ask for "decisions about X".
    for obs_type, obs_text in observations:
        chunks.append(Document(page_content=obs_text, metadata={
            'source': str(path), 'folder': folder, 'filename': path.name,
            'headers': f'Observations > {obs_type}', 'wing': wing, 'room': room, 'project': project,
            'superseded_by': superseded_by, 'last_updated': last_updated, 'confidence': confidence,
            'decay_factor': compute_decay_factor(last_updated, obs_type), 'obs_type': obs_type,
        }))

    if cfg.get('embed_prefix'):
        for chunk in chunks:
            m = chunk.metadata
            m['embed_text'] = build_embed_text(chunk.page_content, m['filename'], m['headers'], m['project'])

    return chunks

def file_hash(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()

def _store_file(path, cfg, store):
    """Chunk and store one file, then record what it looked like. Returns the chunk count."""
    # Taken before reading the text: an edit made meanwhile leaves a stale record, so it is noticed.
    st = os.stat(path)
    digest = file_hash(path)
    chunks = chunk_file(Path(path), Path(cfg['workspace']), cfg)
    if chunks:
        store.upsert_file(str(path), chunks)
    else:
        # File exists but is now empty — drop its stale chunks.
        store.delete_file(str(path))
    store.set_file_state(str(path), st.st_mtime_ns, st.st_size, digest)
    return len(chunks)

def index_file(path, cfg=None, embeddings=None, store=None):
    if cfg is None:
        cfg = load_config()
    if embeddings is None:
        embeddings = get_embeddings(cfg)
    if store is None:
        store = get_store(cfg, embeddings)
    try:
        count = _store_file(path, cfg, store)
        print(f'[indexer] {path} -> {count} chunks', flush=True)
        health.record_success(path)
    except Exception as e:
        # Fail loud: record for /health + Pushgateway, then let the caller see it.
        print(f'[indexer] error {path}: {e}', flush=True)
        health.record_failure(path, e)
        raise

def watched_roots(cfg):
    """Return [(root, exclude_set)] for the primary workspace and watch_extra dirs.

    Extra dirs use the same fixed exclude set the watcher applies to them.
    """
    roots = [(str(cfg['workspace']), set(cfg.get('exclude', [])))]
    for extra in cfg.get('watch_extra', []):
        roots.append((str(extra), {'.trash', 'trash'}))
    return roots

def reconcile(store, cfg):
    """Delete chunks whose source file is gone or now sits under an excluded dir.

    Only sources under a watched root are considered — `news/…`, `paperless:…`
    and other non-file sources are never touched. Returns the number of
    files removed.
    """
    roots = watched_roots(cfg)
    prefixes = tuple(os.path.join(root, '') for root, _ in roots)
    removed = 0
    for source in store.list_sources(prefixes):
        for root, exclude in roots:
            if not source.startswith(os.path.join(root, '')):
                continue
            parts = Path(source).relative_to(root).parts
            if not os.path.exists(source) or any(p in exclude for p in parts):
                store.delete_file(source)
                removed += 1
            break
    print(f'[indexer] reconcile: removed {removed} stale file(s)', flush=True)
    return removed

def news_retention_days(cfg):
    """Days to keep ingested news/filings, or None when retention is off."""
    raw = os.environ.get('RAG_NEWS_RETENTION_DAYS') or cfg.get('news_retention_days')
    return int(raw) if raw else None

def maintenance(store, cfg):
    """Reconcile deleted/moved files and, if configured, expire old news."""
    reconcile(store, cfg)
    days = news_retention_days(cfg)
    if days:
        removed = store.prune_older_than(NEWS_FOLDERS, days)
        print(f'[indexer] news retention ({days}d): removed {removed} source(s)', flush=True)

def build_index():
    cfg = load_config()
    workspace = cfg['workspace']
    exclude = set(cfg.get('exclude', []))
    print(f'[indexer] scanning {workspace}...', flush=True)
    md_files = get_md_files(workspace, exclude)
    print(f'[indexer] found {len(md_files)} .md files', flush=True)

    embeddings = get_embeddings(cfg)
    store = get_store(cfg, embeddings)

    for i, path in enumerate(md_files):
        try:
            _store_file(path, cfg, store)
            if (i + 1) % 50 == 0:
                print(f'[indexer] {i + 1}/{len(md_files)} files indexed...', flush=True)
        except Exception as e:
            print(f'[indexer] skipping {path}: {e}', flush=True)
            health.record_failure(path, e)

    reconcile(store, cfg)
    store.rebuild_fts()
    total = store.count()
    print(f'[indexer] done. {total} chunks in store.', flush=True)
    return store

if __name__ == '__main__':
    build_index()
