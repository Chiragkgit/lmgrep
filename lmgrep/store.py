from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from lmgrep.config import Config
from lmgrep.repo_id import compute_repo_id
from lmgrep.util import ensure_dir, now_iso


@dataclass(frozen=True)
class StoreInfo:
    repo_root: Path
    repo_id: str
    store_dir: Path
    db_path: Path
    index_path: Path
    meta_path: Path


def get_store_dir(repo_root: Path) -> Path:
    repo_id = compute_repo_id(repo_root)
    return Path.home() / ".lmgrep" / "stores" / repo_id


def get_store_info(repo_root: Path) -> StoreInfo:
    repo_id = compute_repo_id(repo_root)
    store_dir = get_store_dir(repo_root)
    db_path = store_dir / "meta.sqlite"
    index_path = store_dir / "hnsw.index"
    meta_path = store_dir / "store.json"
    return StoreInfo(
        repo_root=repo_root,
        repo_id=repo_id,
        store_dir=store_dir,
        db_path=db_path,
        index_path=index_path,
        meta_path=meta_path,
    )


def init_store(repo_root: Path, config: Config, dim: int) -> StoreInfo:
    info = get_store_info(repo_root)
    ensure_dir(info.store_dir)
    if not info.meta_path.exists():
        store_meta = {
            "repo_root": str(repo_root),
            "repo_id": info.repo_id,
            "embedding_model_name": config.embedding_model_name,
            "dim": dim,
            "created_at": now_iso(),
            "last_indexed_at": None,
        }
        info.meta_path.write_text(json.dumps(store_meta, indent=2), encoding="utf-8")
    return info


def load_store_meta(store_dir: Path) -> dict:
    meta_path = store_dir / "store.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def save_store_meta(store_dir: Path, data: dict) -> None:
    meta_path = store_dir / "store.json"
    meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def connect_db(store_dir: Path) -> sqlite3.Connection:
    ensure_dir(store_dir)
    db_path = store_dir / "meta.sqlite"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            mtime REAL,
            size INTEGER,
            hash TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            path TEXT,
            start_line INTEGER,
            end_line INTEGER,
            text TEXT,
            text_hash TEXT,
            FOREIGN KEY(path) REFERENCES files(path)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS vectors (
            chunk_id TEXT PRIMARY KEY,
            hnsw_label INTEGER UNIQUE,
            embedding BLOB,
            is_stale INTEGER DEFAULT 0,
            FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )
    conn.commit()


def ensure_model_compat(store_dir: Path, config: Config, dim: int) -> None:
    meta = load_store_meta(store_dir)
    if not meta:
        return
    model_name = meta.get("embedding_model_name")
    stored_dim = meta.get("dim")
    if model_name and model_name != config.embedding_model_name:
        raise ValueError(
            f"Store uses embedding model '{model_name}'. Use rebuild or clear to switch models."
        )
    if stored_dim and int(stored_dim) != int(dim):
        raise ValueError("Store embedding dimension mismatch; rebuild the store.")
