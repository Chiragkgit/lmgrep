from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import hnswlib

from lmgrep.config import load_config
from lmgrep.embed import embed_texts, get_embedding_model, get_reranker
from lmgrep.repo_id import canonical_repo_root
from lmgrep.store import connect_db, get_store_info, load_store_meta
from lmgrep.util import file_lock


@dataclass(frozen=True)
class SearchResult:
    path: str
    start_line: int
    end_line: int
    snippet: str


HNSW_EF_QUERY = 50


def _load_index(index_path: Path, dim: int) -> hnswlib.Index | None:
    if not index_path.exists():
        return None
    index = hnswlib.Index(space="cosine", dim=dim)
    index.load_index(str(index_path))
    index.set_ef(HNSW_EF_QUERY)
    return index


def query_repo(
    root: str | Path | None, query: str, topk: int | None = None
) -> list[SearchResult]:
    repo_root = canonical_repo_root(root)
    info = get_store_info(repo_root)
    if not info.store_dir.exists():
        return []
    meta = load_store_meta(info.store_dir)
    if not meta:
        return []
    dim = int(meta.get("dim", 0))
    if dim <= 0:
        return []

    config = load_config(repo_root, info.store_dir)
    if topk is None:
        topk = config.topk_default
    lock_path = info.store_dir / ".lock"
    with file_lock(lock_path):
        conn = connect_db(info.store_dir)
        try:
            index = _load_index(info.index_path, dim)
            if index is None:
                return []
            model = get_embedding_model(
                meta.get("embedding_model_name", config.embedding_model_name)
            )
            query_vec = embed_texts(model, [query])
            count = index.get_current_count()
            if count <= 0:
                return []
            k = min(count, max(50, int(topk) * 5))
            index.set_ef(max(HNSW_EF_QUERY, k))
            labels, _ = index.knn_query(query_vec, k=k)
            seen: set[int] = set()
            label_list: list[int] = []
            for label in labels[0]:
                label_int = int(label)
                if label_int < 0 or label_int in seen:
                    continue
                seen.add(label_int)
                label_list.append(label_int)
            if not label_list:
                return []
            placeholders = ",".join("?" for _ in label_list)
            rows = conn.execute(
                f"""
                SELECT vectors.hnsw_label, chunks.path, chunks.start_line, chunks.end_line, chunks.text
                FROM vectors
                JOIN chunks ON vectors.chunk_id = chunks.chunk_id
                WHERE vectors.hnsw_label IN ({placeholders}) AND vectors.is_stale = 0
                """,
                label_list,
            ).fetchall()
            row_map = {int(row["hnsw_label"]): row for row in rows}
            results: list[SearchResult] = []
            for label in label_list:
                row = row_map.get(label)
                if not row:
                    continue
                snippet = row["text"][:300].replace("\n", " ").strip()
                results.append(
                    SearchResult(
                        path=row["path"],
                        start_line=int(row["start_line"]),
                        end_line=int(row["end_line"]),
                        snippet=snippet,
                    )
                )
            if config.use_rerank and results:
                reranker = get_reranker(config.rerank_model_name)
                pairs = [
                    (query, row_map[int(label)]["text"])
                    for label in label_list
                    if int(label) in row_map
                ]
                scores = reranker.predict(pairs)
                ranked = sorted(
                    zip(scores, results),
                    key=lambda item: item[0],
                    reverse=True,
                )
                results = [result for _, result in ranked]
            return results[: int(topk)]
        finally:
            conn.close()
