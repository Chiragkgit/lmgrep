from __future__ import annotations

import hashlib
from pathlib import Path


def canonical_repo_root(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else Path.cwd()
    return base.expanduser().resolve()


def compute_repo_id(repo_root: Path) -> str:
    digest = hashlib.sha256(str(repo_root).encode("utf-8")).hexdigest()
    return digest[:16]
