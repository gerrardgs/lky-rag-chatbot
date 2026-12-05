"""Download the speeches listed in data/manifest.csv, extract text, chunk, and build the hybrid index.

Everything this script produces stays in data/ (gitignored) because the archive text is
not licensed for redistribution.

Embeddings are cached per chunk in data/index/emb_cache.npz, so an interrupted run (for example a
free-tier rate limit) resumes where it stopped. Set EMBED_RPM to stay under your per-minute quota.

Usage:
  python scripts/build_index.py              # download + extract + BM25 (+ embeddings if EMBED_MODEL is set)
  python scripts/build_index.py --limit 10   # quick trial with the first 10 speeches
  python scripts/build_index.py --no-embed   # BM25 only
"""
import argparse
import json
import os
import re

import numpy as np

import _bootstrap  # noqa: F401
from lky.config import load_config, p
from lky.index import HybridIndex, chunk_docs
from lky.ingest import download, extract, load_docs, read_manifest


def embed_with_cache(chunks: list[dict], cache_path) -> np.ndarray:
    from lky.llm import embed

    cache: dict[str, np.ndarray] = {}
    if cache_path.exists():
        with np.load(cache_path) as z:
            cache = {k: z[k] for k in z.files}
    todo = [c for c in chunks if c["chunk_id"] not in cache]
    print(f"embeddings cached: {len(cache)}, to do: {len(todo)}", flush=True)

    def save(start, vecs):
        for c, v in zip(todo[start:start + len(vecs)], vecs):
            cache[c["chunk_id"]] = np.asarray(v, dtype=np.float32)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **cache)
        print(f"  embedded {len(cache)}/{len(chunks)}", flush=True)

    if todo:
        embed([f"{c['title']}\n{c['text']}" for c in todo], on_batch=save, kind="passage")
    return np.stack([cache[c["chunk_id"]] for c in chunks])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    rows = read_manifest(p(cfg, "manifest"))[: args.limit]
    index_dir = p(cfg, "index_dir")

    download(rows, p(cfg, "raw_dir"), cfg["ingest"]["request_delay_sec"], cfg["ingest"]["user_agent"])
    stats = extract(rows, p(cfg, "raw_dir"), p(cfg, "docs_jsonl"), cfg["ingest"]["min_chars"])
    docs = load_docs(p(cfg, "docs_jsonl"))
    chunks = chunk_docs(docs, cfg["chunking"]["target_words"], cfg["chunking"]["overlap_words"])
    print(f"docs={len(docs)} chunks={len(chunks)} extract={stats}", flush=True)

    emb = None
    if not args.no_embed and os.getenv("EMBED_MODEL"):
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", os.getenv("EMBED_MODEL"))
        emb = embed_with_cache(chunks, index_dir / f"emb_cache_{slug}.npz")
    HybridIndex(chunks, emb).save(index_dir)

    summary = {"manifest_rows": len(rows), **stats, "chunks": len(chunks), "words": sum(len(d["text"].split()) for d in docs),
               "dense_embeddings": emb is not None, "embed_model": os.getenv("EMBED_MODEL") if emb is not None else None,
               "years": [min(d["year"] for d in docs), max(d["year"] for d in docs)] if docs else []}
    (index_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
