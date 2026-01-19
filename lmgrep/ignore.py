from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pathspec

from lmgrep.config import Config

DEFAULT_IGNORES = [
    ".git/",
    ".idea/",
    ".venv/",
    "venv/",
    "node_modules/",
    "dist/",
    "build/",
    "__pycache__/",
    ".DS_Store",
]


def _load_gitignore(repo_root: Path) -> Iterable[str]:
    path = repo_root / ".gitignore"
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def build_ignore_spec(repo_root: Path, config: Config) -> pathspec.PathSpec:
    patterns = list(DEFAULT_IGNORES)
    patterns.extend(_load_gitignore(repo_root))
    return pathspec.PathSpec.from_lines("gitwildmatch", patterns)


def should_ignore(
    rel_path: Path, spec: pathspec.PathSpec, is_dir: bool = False
) -> bool:
    path = rel_path.as_posix()
    if is_dir and not path.endswith("/"):
        path = f"{path}/"
    if spec.match_file(path):
        return True
    if not is_dir:
        parent = rel_path.parent
        while parent != parent.parent and parent.as_posix() != ".":
            parent_path = parent.as_posix()
            if not parent_path.endswith("/"):
                parent_path = f"{parent_path}/"
            if spec.match_file(parent_path):
                return True
            parent = parent.parent
    return False
