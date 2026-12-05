"""Build a ready agent from config, index on disk and the configured LLM provider."""
from __future__ import annotations

import os

from .agent import LKYAgent
from .config import load_config, p
from .index import HybridIndex


def make_agent(cfg: dict | None = None) -> LKYAgent:
    cfg = cfg or load_config()
    from .llm import chat, chat_json, embed

    index = HybridIndex.load(p(cfg, "index_dir"))
    use_dense = index.emb is not None and bool(os.getenv("EMBED_MODEL"))
    query_embed = (lambda qs: embed(qs, kind="query")) if use_dense else None
    return LKYAgent(index, cfg, chat=chat, chat_json=chat_json, embed=query_embed)
