"""Hybrid retrieval: BM25 keywords + Gemini embeddings, fused with Reciprocal Rank Fusion (RRF).

Why hybrid:
  * embeddings find passages by meaning, and work across languages (a question in Indonesian still
    finds an English speech);
  * BM25 is exact on names and rare words, and keeps the bot working if the embedding API fails.
RRF only uses ranks, so the two very different score scales never have to be calibrated.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .bm25 import BM25


@dataclass
class Hit:
    chunk: dict
    score: float
    bm25_rank: int | None
    dense_rank: int | None


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chunk_fingerprint(chunks: list[dict]) -> str:
    return hashlib.sha1("|".join(c["chunk_id"] for c in chunks).encode()).hexdigest()[:16]


def load_embeddings(path: Path, chunks: list[dict]) -> np.ndarray | None:
    """Embeddings are only used if they were built for exactly this list of chunks."""
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("fingerprint") != chunk_fingerprint(chunks):
        return None
    return np.load(path)


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray | None = None,
                 embed_query: Callable[[str], list[float]] | None = None, candidates: int = 40):
        self.chunks = chunks
        self.bm25 = BM25([f"{c.get('title', '')} {c['text']}" for c in chunks])
        self.embeddings = normalize(embeddings) if embeddings is not None else None
        self.embed_query = embed_query
        self.candidates = candidates
        self.last_mode = "bm25"

    def search(self, query: str, k: int = 6, max_per_doc: int = 2) -> list[Hit]:
        bm25_ranking = [i for i, _ in self.bm25.top(query, self.candidates)]
        dense_ranking: list[int] = []
        self.last_mode = "bm25"
        if self.embeddings is not None and self.embed_query is not None:
            try:
                q = normalize(np.asarray(self.embed_query(query), dtype=np.float32))
                sims = self.embeddings @ q
                dense_ranking = list(np.argsort(-sims)[: self.candidates])
                self.last_mode = "hybrid"
            except Exception:
                dense_ranking = []  # embedding API down or out of quota: keyword search still works
        fused = rrf([r for r in (bm25_ranking, dense_ranking) if r])
        ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)

        hits: list[Hit] = []
        per_doc: dict[str, int] = {}
        for idx, score in ordered:
            doc = self.chunks[idx]["doc_id"]
            if per_doc.get(doc, 0) >= max_per_doc:
                continue  # breadth: several speeches instead of five chunks of one speech
            per_doc[doc] = per_doc.get(doc, 0) + 1
            hits.append(Hit(self.chunks[idx], score,
                            bm25_ranking.index(idx) + 1 if idx in bm25_ranking else None,
                            dense_ranking.index(idx) + 1 if idx in dense_ranking else None))
            if len(hits) >= k:
                break
        return hits
