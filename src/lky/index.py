"""Chunking, BM25 index, optional dense embeddings, and hybrid retrieval with reciprocal rank fusion."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

STOP = set("""a an and are as at be but by for from has have he her his i in is it its of on or our
that the their there they this to was we were what when which who will with you your do does did
not no so if than then them these those would could should about into over also can just very""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def chunk_docs(docs: list[dict], target_words: int, overlap_words: int) -> list[dict]:
    """Sliding word windows per document (target size, fixed overlap)."""
    if overlap_words >= target_words:
        raise ValueError("overlap_words must be smaller than target_words")
    step = target_words - overlap_words
    chunks: list[dict] = []
    for d in docs:
        words = d["text"].split()
        starts = range(0, max(len(words) - overlap_words, 1), step)
        for n, s in enumerate(starts):
            piece = words[s:s + target_words]
            if not piece:
                continue
            chunks.append({"chunk_id": f"{d['doc_id']}#{n}", "doc_id": d["doc_id"], "title": d["title"],
                           "year": d["year"], "url": d["url"], "text": " ".join(piece)})
    return chunks


class HybridIndex:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray | None = None):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"] + " " + c["title"]) for c in chunks])
        self.emb = None
        if embeddings is not None and len(embeddings):
            self.emb = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)

    # persistence ----------------------------------------------------------
    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in self.chunks), encoding="utf-8")
        if self.emb is not None:
            np.save(d / "embeddings.npy", self.emb)

    @classmethod
    def load(cls, d: Path) -> "HybridIndex":
        chunks = [json.loads(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        emb = np.load(d / "embeddings.npy") if (d / "embeddings.npy").exists() else None
        return cls(chunks, emb)

    # retrieval --------------------------------------------------------------
    def bm25_rank(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:n]
        return [int(i) for i in order if scores[i] > 0]

    def dense_rank(self, qvec: np.ndarray, n: int) -> list[int]:
        q = qvec / (np.linalg.norm(qvec) + 1e-12)
        return [int(i) for i in np.argsort(-(self.emb @ q))[:n]]

    def search(self, queries: list[str], top_k: int, n_cand: int, rrf_k: int, embed_fn=None) -> list[dict]:
        """Reciprocal rank fusion over BM25 (and dense, when available) for every query variant."""
        fused: dict[int, float] = {}
        rankings: list[list[int]] = [self.bm25_rank(q, n_cand) for q in queries]
        if self.emb is not None and embed_fn is not None:
            for vec in embed_fn(queries):
                rankings.append(self.dense_rank(np.asarray(vec, dtype=np.float32), n_cand))
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [{**self.chunks[i], "score": round(fused[i], 5)} for i in best]
