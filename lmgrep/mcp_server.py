from __future__ import annotations

import shutil
from typing import Any

from mcp.server.fastmcp import FastMCP

from lmgrep.indexer import index_repo, rebuild_index
from lmgrep.repo_id import canonical_repo_root
from lmgrep.search import query_repo
from lmgrep.store import connect_db, get_store_info, load_store_meta
from lmgrep.util import file_lock

mcp = FastMCP("lmgrep")


@mcp.tool()
def lmgrep_docs() -> dict[str, Any]:
    return {
        "name": "lmgrep",
        "description": "Local-only semantic grep for codebases.",
        "tools": [
            {
                "name": "lmgrep_index",
                "description": "Index a repo and build the vector store.",
                "args": {"repo_root": "Path to the repository root."},
                "returns": {"files_indexed": "int", "chunks_indexed": "int"},
                "example": {
                    "tool": "lmgrep_index",
                    "args": {"repo_root": "/path/to/repo"},
                },
            },
            {
                "name": "lmgrep_query",
                "description": "Run a semantic query against an indexed repo.",
                "args": {
                    "repo_root": "Path to the repository root.",
                    "query": "Natural language query.",
                    "topk": "Optional max number of results (default 10).",
                },
                "returns": "List of {path, start_line, end_line, snippet}.",
                "example": {
                    "tool": "lmgrep_query",
                    "args": {
                        "repo_root": "/path/to/repo",
                        "query": "where is auth initialized?",
                        "topk": 10,
                    },
                },
            },
            {
                "name": "lmgrep_status",
                "description": "Get index status and store metadata.",
                "args": {"repo_root": "Path to the repository root."},
                "returns": "Status info, store_dir, repo_id, embedding details, counts.",
                "example": {
                    "tool": "lmgrep_status",
                    "args": {"repo_root": "/path/to/repo"},
                },
            },
            {
                "name": "lmgrep_rebuild",
                "description": "Rebuild the index for a repository.",
                "args": {"repo_root": "Path to the repository root."},
                "returns": {"status": "ok"},
                "example": {
                    "tool": "lmgrep_rebuild",
                    "args": {"repo_root": "/path/to/repo"},
                },
            },
            {
                "name": "lmgrep_clear",
                "description": "Delete the index store for a repository.",
                "args": {"repo_root": "Path to the repository root."},
                "returns": {"status": "ok"},
                "example": {
                    "tool": "lmgrep_clear",
                    "args": {"repo_root": "/path/to/repo"},
                },
            },
        ],
        "notes": [
            "Run lmgrep_index once per repo before querying.",
            "If you change embedding settings, use lmgrep_rebuild or lmgrep_clear.",
        ],
    }


@mcp.tool()
def lmgrep_index(repo_root: str) -> dict[str, int]:
    root = canonical_repo_root(repo_root)
    files, chunks = index_repo(root)
    return {"files_indexed": files, "chunks_indexed": chunks}


@mcp.tool()
def lmgrep_query(repo_root: str, query: str, topk: int = 10) -> list[dict[str, Any]]:
    root = canonical_repo_root(repo_root)
    results = query_repo(root, query, topk)
    return [
        {
            "path": result.path,
            "start_line": result.start_line,
            "end_line": result.end_line,
            "snippet": result.snippet,
        }
        for result in results
    ]


@mcp.tool()
def lmgrep_status(repo_root: str) -> dict[str, Any]:
    root = canonical_repo_root(repo_root)
    info = get_store_info(root)
    if not info.store_dir.exists():
        return {"status": "missing"}
    meta = load_store_meta(info.store_dir)
    lock_path = info.store_dir / ".lock"
    with file_lock(lock_path):
        conn = connect_db(info.store_dir)
        try:
            files = conn.execute("SELECT COUNT(*) AS count FROM files").fetchone()[
                "count"
            ]
            chunks = conn.execute("SELECT COUNT(*) AS count FROM chunks").fetchone()[
                "count"
            ]
        finally:
            conn.close()
    return {
        "status": "ok",
        "store_dir": str(info.store_dir),
        "repo_id": info.repo_id,
        "embedding_model": meta.get("embedding_model_name"),
        "dim": meta.get("dim"),
        "files": files,
        "chunks": chunks,
        "last_indexed_at": meta.get("last_indexed_at"),
    }


@mcp.tool()
def lmgrep_rebuild(repo_root: str) -> dict[str, str]:
    root = canonical_repo_root(repo_root)
    rebuild_index(root)
    return {"status": "ok"}


@mcp.tool()
def lmgrep_clear(repo_root: str) -> dict[str, str]:
    root = canonical_repo_root(repo_root)
    info = get_store_info(root)
    if info.store_dir.exists():
        lock_path = info.store_dir / ".lock"
        with file_lock(lock_path):
            shutil.rmtree(info.store_dir)
    return {"status": "ok"}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
