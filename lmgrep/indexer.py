from __future__ import annotations

import contextlib
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Iterable

import hnswlib
import numpy as np

from lmgrep.chunking import ChunkData, chunk_file
from lmgrep.config import Config, load_config
from lmgrep.embed import embed_texts, embedding_dim, get_embedding_model
from lmgrep.ignore import build_ignore_spec, should_ignore
from lmgrep.repo_id import canonical_repo_root
from lmgrep.store import (
    connect_db,
    ensure_model_compat,
    get_store_info,
    init_store,
    load_store_meta,
    save_store_meta,
)
from lmgrep.util import (
    file_hash,
    file_lock,
    is_binary_file,
    now_iso,
    text_hash,
)

DEFAULT_SKIP_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".webp"}
HNSW_SPACE = "cosine"
HNSW_EF_CONSTRUCTION = 200
HNSW_M = 16
HNSW_EF_QUERY = 50


def _extension_allowed(path: Path, config: Config) -> bool:
    ext = path.suffix.lower()
    if config.include_extensions and ext not in config.include_extensions:
        return False
    if ext in config.exclude_extensions:
        return False
    if ext in DEFAULT_SKIP_EXTENSIONS and ext not in config.include_extensions:
        return False
    return True


def _iter_files(repo_root: Path, config: Config) -> Iterable[Path]:
    spec = build_ignore_spec(repo_root, config)
    for root, dirs, files in os.walk(repo_root):
        root_path = Path(root)
        rel_dir = root_path.relative_to(repo_root)
        dirs[:] = [d for d in dirs if not should_ignore(rel_dir / d, spec, is_dir=True)]
        for file_name in files:
            rel_path = rel_dir / file_name
            if should_ignore(rel_path, spec, is_dir=False):
                continue
            if not _extension_allowed(rel_path, config):
                continue
            yield rel_path


def _extract_text(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except Exception:
            return None
        try:
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return None
    if is_binary_file(path):
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


def _get_next_label(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key = 'next_label'").fetchone()
    if row:
        return int(row["value"])
    row = conn.execute("SELECT MAX(hnsw_label) AS max_label FROM vectors").fetchone()
    max_label = row["max_label"] if row and row["max_label"] is not None else -1
    next_label = int(max_label) + 1
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('next_label', ?)",
        (str(next_label),),
    )
    conn.commit()
    return next_label


def _set_next_label(conn: sqlite3.Connection, value: int) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('next_label', ?)",
        (str(value),),
    )
    conn.commit()


def _stale_ratio(conn: sqlite3.Connection) -> float:
    total_row = conn.execute("SELECT COUNT(*) AS total FROM vectors").fetchone()
    total = total_row["total"] if total_row else 0
    if not total:
        return 0.0
    stale_row = conn.execute(
        "SELECT COUNT(*) AS stale FROM vectors WHERE is_stale = 1"
    ).fetchone()
    stale = stale_row["stale"] if stale_row else 0
    return float(stale) / float(total)


def _maybe_rebuild(conn: sqlite3.Connection, config: Config, repo_root: Path) -> None:
    if _stale_ratio(conn) > config.rebuild_stale_threshold:
        rebuild_index(repo_root, use_lock=False)


def _load_index(index_path: Path, dim: int) -> hnswlib.Index | None:
    if not index_path.exists():
        return None
    index = hnswlib.Index(space=HNSW_SPACE, dim=dim)
    index.load_index(str(index_path))
    index.set_ef(HNSW_EF_QUERY)
    return index


def _ensure_index_capacity(index: hnswlib.Index, needed: int) -> None:
    max_elements = index.get_max_elements()
    if needed <= max_elements:
        return
    new_size = max(needed, int(max_elements * 1.5) + 1)
    index.resize_index(new_size)


def _init_new_index(dim: int, max_elements: int) -> hnswlib.Index:
    index = hnswlib.Index(space=HNSW_SPACE, dim=dim)
    index.init_index(
        max_elements=max_elements, ef_construction=HNSW_EF_CONSTRUCTION, M=HNSW_M
    )
    index.set_ef(HNSW_EF_QUERY)
    return index


def _mark_path_deleted(conn: sqlite3.Connection, rel_path: str) -> None:
    chunk_rows = conn.execute(
        "SELECT chunk_id FROM chunks WHERE path = ?", (rel_path,)
    ).fetchall()
    chunk_ids = [row["chunk_id"] for row in chunk_rows]
    if chunk_ids:
        conn.executemany(
            "UPDATE vectors SET is_stale = 1 WHERE chunk_id = ?",
            [(chunk_id,) for chunk_id in chunk_ids],
        )
        conn.executemany(
            "DELETE FROM chunks WHERE chunk_id = ?",
            [(chunk_id,) for chunk_id in chunk_ids],
        )
    conn.execute("DELETE FROM files WHERE path = ?", (rel_path,))


def _insert_chunks(
    conn: sqlite3.Connection,
    rel_path: str,
    chunks: list[ChunkData],
    embeddings: np.ndarray,
    labels: list[int],
) -> None:
    chunk_rows = []
    vector_rows = []
    for chunk, embedding, label in zip(chunks, embeddings, labels):
        chunk_id = str(uuid.uuid4())
        chunk_rows.append(
            (
                chunk_id,
                rel_path,
                int(chunk.start_line),
                int(chunk.end_line),
                chunk.text,
                text_hash(chunk.text),
            )
        )
        vector_rows.append(
            (chunk_id, int(label), embedding.astype(np.float32).tobytes(), 0)
        )
    conn.executemany(
        """
        INSERT INTO chunks (chunk_id, path, start_line, end_line, text, text_hash)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        chunk_rows,
    )
    conn.executemany(
        """
        INSERT INTO vectors (chunk_id, hnsw_label, embedding, is_stale)
        VALUES (?, ?, ?, ?)
        """,
        vector_rows,
    )


def _upsert_file_row(
    conn: sqlite3.Connection, rel_path: str, mtime: float, size: int, digest: str
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO files (path, mtime, size, hash)
        VALUES (?, ?, ?, ?)
        """,
        (rel_path, mtime, size, digest),
    )


def index_repo(root: str | Path | None = None) -> tuple[int, int]:
    repo_root = canonical_repo_root(root)
    info = get_store_info(repo_root)
    config = load_config(repo_root, info.store_dir)
    model = get_embedding_model(config.embedding_model_name)
    dim = embedding_dim(model)
    info = init_store(repo_root, config, dim)
    ensure_model_compat(info.store_dir, config, dim)

    lock_path = info.store_dir / ".lock"
    with file_lock(lock_path):
        conn = connect_db(info.store_dir)
        try:
            index = _load_index(info.index_path, dim)
            files_indexed = 0
            chunks_indexed = 0

            current_paths = []
            for rel_path in _iter_files(repo_root, config):
                full_path = repo_root / rel_path
                try:
                    stat = full_path.stat()
                except OSError:
                    continue
                if stat.st_size > config.max_file_size_mb * 1024 * 1024:
                    continue
                current_paths.append(rel_path)

                rel_path_str = rel_path.as_posix()
                row = conn.execute(
                    "SELECT mtime, size, hash FROM files WHERE path = ?",
                    (rel_path_str,),
                ).fetchone()
                if (
                    row
                    and float(row["mtime"]) == stat.st_mtime
                    and int(row["size"]) == stat.st_size
                ):
                    continue
                digest = file_hash(full_path)
                if row and row["hash"] == digest:
                    _upsert_file_row(
                        conn, rel_path_str, stat.st_mtime, stat.st_size, digest
                    )
                    continue

                _mark_path_deleted(conn, rel_path_str)
                text = _extract_text(full_path)
                if text is None:
                    conn.commit()
                    continue
                chunks = chunk_file(full_path, text, config)
                if not chunks:
                    _upsert_file_row(
                        conn, rel_path_str, stat.st_mtime, stat.st_size, digest
                    )
                    conn.commit()
                    continue
                embeddings = embed_texts(model, [chunk.text for chunk in chunks])
                next_label = _get_next_label(conn)
                labels = list(range(next_label, next_label + len(chunks)))
                _set_next_label(conn, next_label + len(chunks))
                if index is None:
                    index = _init_new_index(dim, max_elements=max(len(chunks), 64))
                _ensure_index_capacity(index, next_label + len(chunks))
                index.add_items(embeddings, np.array(labels))
                _upsert_file_row(
                    conn, rel_path_str, stat.st_mtime, stat.st_size, digest
                )
                _insert_chunks(conn, rel_path_str, chunks, embeddings, labels)
                conn.commit()
                files_indexed += 1
                chunks_indexed += len(chunks)

            db_paths = {
                row["path"] for row in conn.execute("SELECT path FROM files").fetchall()
            }
            current_set = {path.as_posix() for path in current_paths}
            deleted_paths = db_paths - current_set
            for path in deleted_paths:
                _mark_path_deleted(conn, path)
            conn.commit()

            if index is not None:
                index.save_index(str(info.index_path))
            meta = load_store_meta(info.store_dir)
            meta["last_indexed_at"] = now_iso()
            save_store_meta(info.store_dir, meta)

            if _stale_ratio(conn) > config.rebuild_stale_threshold:
                rebuild_index(repo_root, use_lock=False)

            return files_indexed, chunks_indexed
        finally:
            conn.close()


def update_file(root: str | Path, rel_path: Path) -> tuple[int, int]:
    repo_root = canonical_repo_root(root)
    info = get_store_info(repo_root)
    config = load_config(repo_root, info.store_dir)
    model = get_embedding_model(config.embedding_model_name)
    dim = embedding_dim(model)
    info = init_store(repo_root, config, dim)
    ensure_model_compat(info.store_dir, config, dim)

    lock_path = info.store_dir / ".lock"
    with file_lock(lock_path):
        conn = connect_db(info.store_dir)
        try:
            index = _load_index(info.index_path, dim)
            full_path = repo_root / rel_path
            if not full_path.exists():
                _mark_path_deleted(conn, rel_path.as_posix())
                conn.commit()
                _maybe_rebuild(conn, config, repo_root)
                return 0, 0
            if not _extension_allowed(rel_path, config):
                _mark_path_deleted(conn, rel_path.as_posix())
                conn.commit()
                _maybe_rebuild(conn, config, repo_root)
                return 0, 0
            try:
                stat = full_path.stat()
            except OSError:
                return 0, 0
            if stat.st_size > config.max_file_size_mb * 1024 * 1024:
                _mark_path_deleted(conn, rel_path.as_posix())
                conn.commit()
                _maybe_rebuild(conn, config, repo_root)
                return 0, 0

            digest = file_hash(full_path)
            row = conn.execute(
                "SELECT mtime, size, hash FROM files WHERE path = ?",
                (rel_path.as_posix(),),
            ).fetchone()
            if row and row["hash"] == digest:
                _upsert_file_row(
                    conn, rel_path.as_posix(), stat.st_mtime, stat.st_size, digest
                )
                conn.commit()
                return 0, 0

            _mark_path_deleted(conn, rel_path.as_posix())
            text = _extract_text(full_path)
            if text is None:
                conn.commit()
                _maybe_rebuild(conn, config, repo_root)
                return 0, 0
            chunks = chunk_file(full_path, text, config)
            if not chunks:
                _upsert_file_row(
                    conn, rel_path.as_posix(), stat.st_mtime, stat.st_size, digest
                )
                conn.commit()
                _maybe_rebuild(conn, config, repo_root)
                return 0, 0
            embeddings = embed_texts(model, [chunk.text for chunk in chunks])
            next_label = _get_next_label(conn)
            labels = list(range(next_label, next_label + len(chunks)))
            _set_next_label(conn, next_label + len(chunks))
            if index is None:
                index = _init_new_index(dim, max_elements=max(len(chunks), 64))
            _ensure_index_capacity(index, next_label + len(chunks))
            index.add_items(embeddings, np.array(labels))
            _upsert_file_row(
                conn, rel_path.as_posix(), stat.st_mtime, stat.st_size, digest
            )
            _insert_chunks(conn, rel_path.as_posix(), chunks, embeddings, labels)
            conn.commit()
            index.save_index(str(info.index_path))
            meta = load_store_meta(info.store_dir)
            meta["last_indexed_at"] = now_iso()
            save_store_meta(info.store_dir, meta)

            if _stale_ratio(conn) > config.rebuild_stale_threshold:
                rebuild_index(repo_root, use_lock=False)
            return 1, len(chunks)
        finally:
            conn.close()


def rebuild_index(root: str | Path | None = None, use_lock: bool = True) -> None:
    repo_root = canonical_repo_root(root)
    info = get_store_info(repo_root)
    if not info.store_dir.exists():
        return
    meta = load_store_meta(info.store_dir)
    if not meta:
        return
    dim = int(meta.get("dim", 0))
    if dim <= 0:
        return
    lock_path = info.store_dir / ".lock"
    lock_ctx = file_lock(lock_path) if use_lock else contextlib.nullcontext()
    with lock_ctx:
        conn = connect_db(info.store_dir)
        try:
            rows = conn.execute(
                """
                SELECT vectors.chunk_id, vectors.embedding
                FROM vectors
                JOIN chunks ON vectors.chunk_id = chunks.chunk_id
                WHERE vectors.is_stale = 0
                """
            ).fetchall()
            if not rows:
                if info.index_path.exists():
                    info.index_path.unlink()
                conn.execute("DELETE FROM vectors")
                conn.execute("DELETE FROM meta WHERE key = 'next_label'")
                conn.commit()
                return

            embeddings = []
            chunk_ids = []
            for row in rows:
                chunk_ids.append(row["chunk_id"])
                embeddings.append(np.frombuffer(row["embedding"], dtype=np.float32))
            vectors = np.vstack(embeddings)
            labels = list(range(len(chunk_ids)))
            index = _init_new_index(dim, max_elements=len(chunk_ids))
            index.add_items(vectors, np.array(labels))
            index.save_index(str(info.index_path))

            conn.executemany(
                "UPDATE vectors SET hnsw_label = ?, is_stale = 0 WHERE chunk_id = ?",
                [(label, chunk_id) for label, chunk_id in zip(labels, chunk_ids)],
            )
            conn.execute("DELETE FROM vectors WHERE is_stale = 1")
            _set_next_label(conn, len(chunk_ids))
            conn.commit()
            meta["last_indexed_at"] = now_iso()
            save_store_meta(info.store_dir, meta)
        finally:
            conn.close()
