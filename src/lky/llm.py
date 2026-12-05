"""OpenAI-compatible client for chat and embeddings (OpenAI, or Gemini via LLM_BASE_URL)."""
from __future__ import annotations

import json
import os
import threading
import time

from openai import OpenAI

_lock = threading.Lock()
_last_call = [0.0]


def _client() -> OpenAI:
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set LLM_API_KEY in .env")
    return OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None, max_retries=6, timeout=90.0)


def _pace() -> None:
    """Optional spacing between calls for free-tier rate limits (LLM_MIN_INTERVAL_SEC)."""
    gap = float(os.getenv("LLM_MIN_INTERVAL_SEC", "0") or 0)
    if gap <= 0:
        return
    with _lock:
        wait = _last_call[0] + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()


def chat(messages: list[dict], temperature: float = 0.3, json_mode: bool = False, model: str | None = None) -> str:
    _pace()
    kwargs = {"model": model or os.getenv("LLM_MODEL", "gpt-4o-mini"), "messages": messages, "temperature": temperature}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return _client().chat.completions.create(**kwargs).choices[0].message.content or ""


def chat_json(messages: list[dict], temperature: float = 0.0) -> dict:
    """Router and judge calls. LLM_MODEL_FAST lets them use a separate model (and a separate free-tier quota)."""
    raw = chat(messages, temperature=temperature, json_mode=True, model=os.getenv("LLM_MODEL_FAST") or None).strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    return json.loads(raw)


_local_models: dict = {}


def _local_embed(name: str, texts: list[str], kind: str) -> list[list[float]]:
    """Local sentence-transformers model, no API quota. E5 models expect 'query: ' / 'passage: ' prefixes."""
    from sentence_transformers import SentenceTransformer

    if name not in _local_models:
        _local_models[name] = SentenceTransformer(name)
    if "e5" in name.lower():
        texts = [f"{kind}: {t}" for t in texts]
    return _local_models[name].encode(texts, batch_size=32, normalize_embeddings=True).tolist()


def embed(texts: list[str], batch: int = 50, on_batch=None, kind: str = "passage") -> list[list[float]]:
    """Embeds in batches. EMBED_MODEL='local:<hf-model>' runs locally; otherwise the API model is used.
    EMBED_RPM caps texts per minute for API models (Gemini free tier counts each text as a request).
    on_batch(start_index, vectors) lets callers checkpoint progress."""
    model = os.getenv("EMBED_MODEL", "")
    if not model:
        raise RuntimeError("EMBED_MODEL is not set")
    if model.startswith("local:"):
        out_local: list[list[float]] = []
        for i in range(0, len(texts), 128):
            vecs = _local_embed(model[len("local:"):], texts[i:i + 128], kind)
            out_local.extend(vecs)
            if on_batch:
                on_batch(i, vecs)
        return out_local
    rpm = float(os.getenv("EMBED_RPM", "0") or 0)
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        t0 = time.time()
        _pace()
        resp = _client().embeddings.create(model=model, input=part)
        vecs = [d.embedding for d in resp.data]
        out.extend(vecs)
        if on_batch:
            on_batch(i, vecs)
        if rpm > 0 and i + batch < len(texts):
            time.sleep(max(0.0, 60.0 * len(part) / rpm - (time.time() - t0)))
    return out
