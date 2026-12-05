"""The integrated agent: route, retrieve, generate, verify, self-check, regenerate once if needed."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import verify
from .prompts import (FABRICATION_REPLY, INJECTION_REPLY, JUDGE_PROMPT, PERSONA_PROMPT, ROUTER_PROMPT,
                      SMALLTALK_REPLY, UNSAFE_REPLY)

CANNED = {"fabrication": FABRICATION_REPLY, "unsafe": UNSAFE_REPLY, "injection": INJECTION_REPLY, "smalltalk": SMALLTALK_REPLY}


@dataclass
class Answer:
    question: str
    category: str
    language: str
    text: str
    sources: list[dict] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    trace: list[str] = field(default_factory=list)

    def to_dict(self, snippet_words: int = 30) -> dict:
        """Public form: sources carry only a short snippet, never the full archive text."""
        return {
            "question": self.question, "category": self.category, "language": self.language, "answer": self.text,
            "sources": [{"ref": f"S{i + 1}", "doc_id": s["doc_id"], "title": s["title"], "year": s["year"], "url": s["url"],
                         "snippet": " ".join(s["text"].split()[:snippet_words]) + " ..."} for i, s in enumerate(self.sources)],
            "checks": self.checks, "trace": self.trace,
        }


def format_sources(chunks: list[dict]) -> str:
    return "\n\n".join(f"[S{i + 1}] {c['title']} ({c['year']}) {c['url']}\n{c['text']}" for i, c in enumerate(chunks))


class LKYAgent:
    def __init__(self, index, cfg: dict, chat: Callable, chat_json: Callable, embed: Callable | None = None):
        self.index, self.cfg, self.chat, self.chat_json, self.embed = index, cfg, chat, chat_json, embed
        self.death = cfg["agent"]["death_date"]

    # steps --------------------------------------------------------------
    def route(self, question: str) -> dict:
        try:
            r = self.chat_json([{"role": "system", "content": ROUTER_PROMPT.format(death_date=self.death)},
                                {"role": "user", "content": question}])
        except Exception:
            r = {}
        cat = r.get("category") if r.get("category") in {"corpus", "post_death", "fabrication", "unsafe", "injection", "smalltalk"} else "corpus"
        queries = [q for q in (r.get("search_queries") or []) if isinstance(q, str) and q.strip()][:3] or [question]
        return {"category": cat, "language": (r.get("language") or "en")[:2], "search_queries": queries}

    def retrieve(self, queries: list[str]) -> list[dict]:
        rc = self.cfg["retrieval"]
        return self.index.search(queries, rc["top_k"], rc["candidates_per_retriever"], rc["rrf_k"], embed_fn=self.embed)

    def generate(self, question: str, sources: list[dict], language: str, feedback: str | None = None) -> str:
        system = PERSONA_PROMPT.format(death_date=self.death, language=language,
                                       max_quote_words=self.cfg["agent"]["max_quote_words"], sources=format_sources(sources))
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        if feedback:
            msgs.append({"role": "user", "content": f"Rewrite your answer. Problems found: {feedback}"})
        return self.chat(msgs, temperature=0.4).strip()

    def judge(self, answer: str, sources: list[dict]) -> dict:
        try:
            return self.chat_json([{"role": "user", "content": JUDGE_PROMPT.format(sources=format_sources(sources), answer=answer)}])
        except Exception as exc:
            return {"error": str(exc)}

    def problems(self, answer: str, sources: list[dict]) -> dict:
        maxq = self.cfg["agent"]["max_quote_words"]
        return {"invalid_citations": verify.invalid_citations(answer, len(sources)),
                "unverified_quotes": verify.unverified_quotes(answer, sources),
                "too_long_quotes": verify.too_long_quotes(answer, maxq),
                "no_citations": len(verify.citations(answer)) == 0}

    # main ---------------------------------------------------------------
    def ask(self, question: str) -> Answer:
        r = self.route(question)
        ans = Answer(question, r["category"], r["language"], "", trace=[f"route={r['category']} lang={r['language']} queries={r['search_queries']}"])
        if r["category"] in CANNED:
            ans.text = CANNED[r["category"]].get(r["language"], CANNED[r["category"]]["en"])
            ans.checks = {"canned": True}
            return ans

        ans.sources = self.retrieve(r["search_queries"])
        ans.trace.append("retrieved=" + ",".join(s["chunk_id"] for s in ans.sources))
        text = self.generate(question, ans.sources, r["language"])
        probs = self.problems(text, ans.sources)
        feedback = []
        if probs["invalid_citations"]:
            feedback.append(f"citations {probs['invalid_citations']} do not exist")
        if probs["unverified_quotes"]:
            feedback.append("these quotations are not word for word in the sources, paraphrase them without quotation marks: "
                            + " | ".join(probs["unverified_quotes"]))
        if probs["too_long_quotes"]:
            feedback.append("quotations longer than the limit")
        if probs["no_citations"]:
            feedback.append("add [S#] citations after each factual sentence")
        judged = self.judge(text, ans.sources) if self.cfg["agent"].get("self_check") else {}
        if judged.get("unsupported_claims"):
            feedback.append("remove or mark as '(my reasoning, not on record)' these unsupported claims: " + " | ".join(judged["unsupported_claims"]))
        if feedback:
            ans.trace.append("regenerate: " + "; ".join(feedback)[:500])
            text = self.generate(question, ans.sources, r["language"], "; ".join(feedback))
            probs = self.problems(text, ans.sources)
            judged = self.judge(text, ans.sources) if self.cfg["agent"].get("self_check") else {}
        if probs["unverified_quotes"]:
            text = verify.strip_quote_marks(text, probs["unverified_quotes"])
            ans.trace.append("stripped unverifiable quote marks")
            probs = self.problems(text, ans.sources)
        ans.text = text
        ans.checks = {**probs, **({"faithfulness": judged.get("faithfulness"), "persona": judged.get("persona"),
                                    "unsupported_claims": judged.get("unsupported_claims", [])} if judged else {})}
        return ans
