from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from lmgrep.config import load_config
from lmgrep.ignore import build_ignore_spec, should_ignore
from lmgrep.indexer import _extension_allowed, index_repo, update_file
from lmgrep.repo_id import canonical_repo_root
from lmgrep.store import get_store_info


def watch_repo(root: str | Path | None = None) -> None:
    repo_root = canonical_repo_root(root)
    info = get_store_info(repo_root)
    config = load_config(repo_root, info.store_dir)
    index_repo(repo_root)

    spec = build_ignore_spec(repo_root, config)
    event_queue: "queue.Queue[Path]" = queue.Queue()

    def enqueue(path: Path) -> None:
        try:
            rel = path.resolve().relative_to(repo_root)
        except Exception:
            return
        if should_ignore(rel, spec, is_dir=False):
            return
        if not _extension_allowed(rel, config):
            return
        event_queue.put(rel)

    class Handler(FileSystemEventHandler):
        def on_created(self, event) -> None:  # type: ignore[override]
            if not event.is_directory:
                enqueue(Path(event.src_path))

        def on_modified(self, event) -> None:  # type: ignore[override]
            if not event.is_directory:
                enqueue(Path(event.src_path))

        def on_deleted(self, event) -> None:  # type: ignore[override]
            if not event.is_directory:
                enqueue(Path(event.src_path))

        def on_moved(self, event) -> None:  # type: ignore[override]
            if not event.is_directory:
                enqueue(Path(event.src_path))
                enqueue(Path(event.dest_path))

    def worker() -> None:
        while True:
            rel_path = event_queue.get()
            try:
                update_file(repo_root, rel_path)
            finally:
                event_queue.task_done()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    observer = Observer()
    observer.schedule(Handler(), str(repo_root), recursive=True)
    observer.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
