from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import typer

from lmgrep.indexer import index_repo, rebuild_index
from lmgrep.repo_id import canonical_repo_root
from lmgrep.search import query_repo
from lmgrep.store import connect_db, get_store_info, load_store_meta
from lmgrep.watch import watch_repo

app = typer.Typer(add_completion=False)


@app.command()
def index(root: Optional[Path] = typer.Option(None, "--root", "-r")) -> None:
    files, chunks = index_repo(root)
    typer.echo(f"indexed_files={files} indexed_chunks={chunks}")


@app.command("q")
def query(
    query: str,
    topk: Optional[int] = typer.Option(None, "--topk", "-k"),
    root: Optional[Path] = typer.Option(None, "--root", "-r"),
) -> None:
    results = query_repo(root, query, topk)
    if not results:
        return
    for idx, result in enumerate(results):
        if idx:
            typer.echo()
        typer.echo(f"{result.path}:{result.start_line}-{result.end_line}")
        typer.echo(result.snippet)


@app.command()
def watch(root: Optional[Path] = typer.Option(None, "--root", "-r")) -> None:
    watch_repo(root)


@app.command()
def status(root: Optional[Path] = typer.Option(None, "--root", "-r")) -> None:
    repo_root = canonical_repo_root(root)
    info = get_store_info(repo_root)
    if not info.store_dir.exists():
        typer.echo("store not found")
        raise typer.Exit(code=1)
    meta = load_store_meta(info.store_dir)
    conn = connect_db(info.store_dir)
    try:
        files = conn.execute("SELECT COUNT(*) AS count FROM files").fetchone()["count"]
        chunks = conn.execute("SELECT COUNT(*) AS count FROM chunks").fetchone()[
            "count"
        ]
    finally:
        conn.close()
    typer.echo(f"store_dir={info.store_dir}")
    typer.echo(f"embedding_model={meta.get('embedding_model_name')}")
    typer.echo(f"dim={meta.get('dim')}")
    typer.echo(f"files={files}")
    typer.echo(f"chunks={chunks}")
    typer.echo(f"last_indexed_at={meta.get('last_indexed_at')}")


@app.command()
def rebuild(root: Optional[Path] = typer.Option(None, "--root", "-r")) -> None:
    rebuild_index(root)
    typer.echo("ok")


@app.command()
def clear(root: Optional[Path] = typer.Option(None, "--root", "-r")) -> None:
    repo_root = canonical_repo_root(root)
    info = get_store_info(repo_root)
    if info.store_dir.exists():
        lock_path = info.store_dir / ".lock"
        from lmgrep.util import file_lock

        with file_lock(lock_path):
            shutil.rmtree(info.store_dir)
    typer.echo("ok")
