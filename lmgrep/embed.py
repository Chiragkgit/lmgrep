from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np


_MODEL_CACHE: dict[str, object] = {}
_RERANK_CACHE: dict[str, object] = {}


class DummyEmbeddingModel:
    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    def encode(self, texts: Iterable[str], batch_size: int = 32, **_: object) -> np.ndarray:
        values = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
            vec = np.zeros(self._dim, dtype=np.float32)
            for i in range(self._dim):
                vec[i] = digest[i % len(digest)] / 255.0
            values.append(vec)
        return np.vstack(values) if values else np.zeros((0, self._dim), dtype=np.float32)

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim


class DummyCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]], **_: object) -> list[float]:
        scores = []
        for query, text in pairs:
            digest = hashlib.sha256(f"{query}::{text}".encode("utf-8", errors="replace")).digest()
            scores.append(digest[0] / 255.0)
        return scores


def get_embedding_model(model_name: str) -> object:
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    if model_name in {"__test__", "test"}:
        model = DummyEmbeddingModel()
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def embedding_dim(model: object) -> int:
    dim = getattr(model, "get_sentence_embedding_dimension", None)
    if callable(dim):
        return int(dim())
    raise ValueError("Embedding model does not expose dimension")


def embed_texts(model: object, texts: list[str], batch_size: int = 64) -> np.ndarray:
    if not texts:
        return np.zeros((0, embedding_dim(model)), dtype=np.float32)
    vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=False)
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def get_reranker(model_name: str) -> object:
    if model_name in _RERANK_CACHE:
        return _RERANK_CACHE[model_name]
    if model_name in {"__test__", "test"}:
        model = DummyCrossEncoder()
    else:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name)
    _RERANK_CACHE[model_name] = model
    return model
