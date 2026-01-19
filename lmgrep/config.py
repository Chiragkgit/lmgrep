from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lmgrep.util import read_yaml


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_file_size_mb: float = 2.0
    include_extensions: list[str] = Field(default_factory=list)
    exclude_extensions: list[str] = Field(default_factory=list)
    use_rerank: bool = False
    topk_default: int = 10
    chunk_window_lines: int = 200
    chunk_overlap_lines: int = 40
    rebuild_stale_threshold: float = 0.2
    rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


DEFAULT_CONFIG_DIR = Path.home() / ".lmgrep"


def _normalize_extensions(values: Any) -> list[str]:
    if not values:
        return []
    if isinstance(values, str):
        raw = [v.strip() for v in values.split(",") if v.strip()]
    elif isinstance(values, list):
        raw = [str(v).strip() for v in values if str(v).strip()]
    else:
        return []
    normalized = []
    for ext in raw:
        if not ext.startswith("."):
            ext = f".{ext}"
        normalized.append(ext.lower())
    return normalized


def load_config(repo_root: Path, store_dir: Path | None = None) -> Config:
    base: dict[str, Any] = {}
    global_path = DEFAULT_CONFIG_DIR / "config.yaml"
    base.update(read_yaml(global_path))
    if store_dir is not None:
        store_path = store_dir / "config.yaml"
        base.update(read_yaml(store_path))
    config = Config(**base)
    config.include_extensions = _normalize_extensions(config.include_extensions)
    config.exclude_extensions = _normalize_extensions(config.exclude_extensions)
    return config
