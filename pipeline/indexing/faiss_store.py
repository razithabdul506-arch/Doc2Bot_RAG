from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger("ogmp_rag.faiss")

_EMBEDDER_SINGLETON: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER_SINGLETON
    if _EMBEDDER_SINGLETON is None:
        logger.info("Loading embedding model %s on CPU...", settings.embedding_model)
        _EMBEDDER_SINGLETON = SentenceTransformer(settings.embedding_model, device="cpu")
    return _EMBEDDER_SINGLETON


class FaissVectorStore:
    """Persisted FAISS IndexFlatIP store with aligned JSONL metadata sidecar."""

    def __init__(self, strategy: str, base_dir: Path | None = None) -> None:
        self.strategy = strategy
        self.index_dir = (base_dir or settings.indices_dir) / f"faiss_{strategy}"
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "metadata.jsonl"
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: List[Dict[str, Any]] = []

    def build_from_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not chunks:
            raise ValueError(f"No chunks provided for strategy '{self.strategy}'")

        embedder = get_embedder()
        texts = [c["text"] for c in chunks]
        vectors = embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        self.metadata = chunks
        self.save()

        return {
            "strategy": self.strategy,
            "num_vectors": self.index.ntotal,
            "dimension": dim,
            "index_dir": str(self.index_dir),
        }

    def add_chunks(self, new_chunks: List[Dict[str, Any]]) -> int:
        """Incrementally append new document chunks and persist."""
        if not new_chunks:
            return 0
        if self.index is None:
            if self.index_path.exists():
                self.load()
            else:
                self.build_from_chunks(new_chunks)
                return len(new_chunks)

        embedder = get_embedder()
        vectors = embedder.encode(
            [c["text"] for c in new_chunks],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        self.index.add(vectors)
        self.metadata.extend(new_chunks)
        self.save()
        return len(new_chunks)

    def save(self) -> None:
        if self.index is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            for item in self.metadata:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def load(self) -> None:
        if not self.index_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found for strategy '{self.strategy}' at {self.index_dir}"
            )
        self.index = faiss.read_index(str(self.index_path))
        self.metadata = [
            json.loads(line)
            for line in self.meta_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_id: str | None = None,
        content_type: str | None = None,
    ) -> List[Dict[str, Any]]:
        if self.index is None:
            self.load()

        embedder = get_embedder()
        # BGE models benefit slightly from standard retrieval query encoding
        q_vec = embedder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype=np.float32)

        has_filter = bool(doc_id or content_type)
        fetch_k = min(self.index.ntotal, top_k * 6 if has_filter else top_k)
        scores, indices = self.index.search(q_vec, fetch_k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            if doc_id and item.get("doc_id") != doc_id:
                continue
            if content_type and item.get("content_type") != content_type:
                continue
            item["similarity_score"] = round(float(score), 4)
            results.append(item)
            if len(results) >= top_k:
                break

        return results