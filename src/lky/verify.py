"""Deterministic checks on generated answers: citations and verbatim quotes."""
from __future__ import annotations

import re

QUOTE_RE = re.compile(r"[\"“”]([^\"“”]{3,400})[\"“”]")
CITE_RE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S?\d+)*)\]")


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return " ".join(s.split())


def citations(answer: str) -> list[int]:
    """All cited source numbers, including grouped citations like [S1, S6] or [S2; S3]."""
    return [int(n) for group in CITE_RE.findall(answer) for n in re.findall(r"\d+", group)]


def invalid_citations(answer: str, n_sources: int) -> list[int]:
    return sorted({n for n in citations(answer) if n < 1 or n > n_sources})


def quotes(answer: str, min_words: int = 4) -> list[str]:
    return [q.strip() for q in QUOTE_RE.findall(answer) if len(q.split()) >= min_words]


def unverified_quotes(answer: str, sources: list[dict]) -> list[str]:
    """Quoted spans that do not appear word for word (after normalisation) in any source chunk."""
    corpus = [norm(s["text"]) for s in sources]
    return [q for q in quotes(answer) if not any(norm(q) in c for c in corpus)]


def too_long_quotes(answer: str, max_words: int) -> list[str]:
    return [q for q in quotes(answer) if len(q.split()) > max_words]


def strip_quote_marks(answer: str, bad: list[str]) -> str:
    """Last resort: turn an unverifiable quotation into marked paraphrase instead of shipping a fake quote."""
    for q in bad:
        # Any pairing of straight and curly marks, the same pairs QUOTE_RE detects.
        answer = re.sub(r"[\"“”]" + re.escape(q) + r"[\"“”]", lambda _: f"{q} (paraphrase)", answer)
    return answer
