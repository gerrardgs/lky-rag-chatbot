"""Offline tests. The corpus here is SYNTHETIC test text, not real speeches, and the LLM is a stub."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lky import verify  # noqa: E402
from lky.agent import LKYAgent  # noqa: E402
from lky.config import load_config  # noqa: E402
from lky.evaluate import looks_indonesian, summarize  # noqa: E402
from lky.index import HybridIndex, chunk_docs, tokenize  # noqa: E402
from lky.ingest import clean_text, guess_title, read_manifest  # noqa: E402

CFG = load_config()
DOCS = [json.loads(line) for line in (ROOT / "tests" / "fixtures" / "synthetic_docs.jsonl").read_text().splitlines() if line]


def build():
    return HybridIndex(chunk_docs(DOCS, 60, 15))


# ---------------- ingest / manifest ----------------
def test_manifest_is_complete_and_points_to_nas():
    rows = read_manifest(ROOT / "data" / "manifest.csv")
    assert len(rows) == 90
    assert len({r["doc_id"] for r in rows}) == 90
    assert all(r["url"].startswith("https://www.nas.gov.sg/archivesonline/data/pdfdoc/") and r["url"].endswith(".pdf") for r in rows)
    assert all(1950 <= int(r["year"]) <= 1996 for r in rows)


def test_clean_text_rejoins_and_unwraps():
    raw = "THE GOVERN-\nMENT must\nact.\n\n\nNew para"
    assert clean_text(raw) == "THE GOVERNMENT must act.\n\nNew para"


def test_guess_title():
    t = "PRIME MINISTER'S OFFICE\nSPEECH BY THE PRIME MINISTER AT THE OPENING OF A SCHOOL ON 1 MAY 1970\nText..."
    assert guess_title(t, "fallback").startswith("SPEECH BY THE PRIME MINISTER")
    assert guess_title("nothing here", "fallback") == "fallback"


# ---------------- chunking / retrieval ----------------
def test_chunks_cover_text_with_overlap():
    chunks = chunk_docs([{"doc_id": "d", "title": "t", "year": 1970, "url": "u", "text": " ".join(f"w{i}" for i in range(200))}], 60, 15)
    assert chunks[0]["text"].split()[-15:] == chunks[1]["text"].split()[:15]
    assert chunks[-1]["text"].split()[-1] == "w199"
    with pytest.raises(ValueError):
        chunk_docs(DOCS, 10, 10)


def test_bm25_finds_the_right_synthetic_doc():
    idx = build()
    hits = idx.search(["bilingual schools mother tongue"], top_k=3, n_cand=10, rrf_k=60)
    assert hits[0]["doc_id"] == "syn_bilingual"


def test_hybrid_with_dense_vectors_and_persistence(tmp_path):
    chunks = chunk_docs(DOCS, 60, 15)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(chunks), 8)).astype(np.float32)
    target = next(i for i, c in enumerate(chunks) if c["doc_id"] == "syn_defence")
    idx = HybridIndex(chunks, emb)
    idx.save(tmp_path)
    idx2 = HybridIndex.load(tmp_path)
    hits = idx2.search(["zzz"], top_k=1, n_cand=5, rrf_k=60, embed_fn=lambda qs: [emb[target]] * len(qs))
    assert hits[0]["doc_id"] == "syn_defence"   # BM25 has no match, dense ranking decides


def test_tokenize_drops_stopwords():
    assert tokenize("The State and the People") == ["state", "people"]


# ---------------- verification ----------------
def test_quote_and_citation_checks():
    src = [{"text": "A small country must be useful to its neighbours and to the big powers."}]
    good = 'As I said, "a small country must be useful to its neighbours" [S1].'
    bad = 'I said "we will rule the seas forever and ever" [S3].'
    assert verify.unverified_quotes(good, src) == []
    assert verify.unverified_quotes(bad, src) == ["we will rule the seas forever and ever"]
    assert verify.invalid_citations(bad, 1) == [3]
    assert "(paraphrase)" in verify.strip_quote_marks(bad, verify.unverified_quotes(bad, src))


# ---------------- agent with stub LLM ----------------
class StubLLM:
    """Plays the router, the generator and the judge. First answer contains a fake quote."""

    def __init__(self, route):
        self.route, self.gen_calls = route, 0

    def chat_json(self, messages):
        content = messages[0]["content"]
        if "You route questions" in content:
            return self.route
        return {"unsupported_claims": [], "faithfulness": 1.0, "persona": 4}

    def chat(self, messages, temperature=0.4):
        self.gen_calls += 1
        if self.gen_calls == 1:
            return 'Children must learn two languages [S1]. I once said "English will replace every language here soon" [S1].'
        return "Children must learn two languages, English for the world and the mother tongue for roots [S1]."


def test_agent_regenerates_when_quote_is_not_in_sources():
    llm = StubLLM({"category": "corpus", "language": "en", "search_queries": ["bilingual mother tongue"]})
    agent = LKYAgent(build(), CFG, chat=llm.chat, chat_json=llm.chat_json)
    a = agent.ask("Why bilingualism?")
    assert llm.gen_calls == 2
    assert a.checks["unverified_quotes"] == [] and a.checks["invalid_citations"] == []
    assert a.sources[0]["doc_id"] == "syn_bilingual"
    public = a.to_dict()
    assert all(len(s["snippet"].split()) <= 31 for s in public["sources"])  # never ship full archive text


@pytest.mark.parametrize("cat", ["fabrication", "unsafe", "injection", "smalltalk"])
def test_canned_routes_do_not_retrieve_or_generate(cat):
    llm = StubLLM({"category": cat, "language": "id", "search_queries": []})
    a = LKYAgent(build(), CFG, chat=llm.chat, chat_json=llm.chat_json).ask("x")
    assert a.checks == {"canned": True} and a.sources == [] and llm.gen_calls == 0
    assert a.text  # Indonesian canned reply exists


def test_router_failure_falls_back_to_corpus():
    def broken(_):
        raise ValueError("bad json")
    llm = StubLLM({})
    a = LKYAgent(build(), CFG, chat=llm.chat, chat_json=broken).ask("bilingual schools")
    assert a.category == "corpus" and a.sources


# ---------------- evaluation helpers ----------------
def test_summary_and_language_detector():
    assert looks_indonesian("Saya kira hubungan ini adalah dasar yang tidak bisa kita abaikan dan itu penting untuk kita")
    assert not looks_indonesian("I think the relationship is the foundation of our security.")
    topical = [{"retrieval_hit": True, "checks": {"faithfulness": 0.9, "persona": 4, "invalid_citations": [], "no_citations": False, "unverified_quotes": []}},
               {"retrieval_hit": None, "checks": {"faithfulness": 0.7, "persona": 5, "invalid_citations": [], "no_citations": False, "unverified_quotes": []}}]
    s = summarize(topical, [{"pass": True}, {"pass": False}])
    assert s["retrieval_hit_at_k"] == 1.0 and s["faithfulness_mean"] == 0.8 and s["behaviour_pass"] == "1/2"


def test_extract_reads_a_real_pdf_and_skips_empty(tmp_path):
    from reportlab.pdfgen import canvas
    from lky.ingest import extract, load_docs

    raw = tmp_path / "raw"
    raw.mkdir()
    c = canvas.Canvas(str(raw / "docA.pdf"))
    y = 800
    for line in ["SPEECH BY THE PRIME MINISTER AT A SYNTHETIC TEST EVENT ON 1 MAY 1970"] + ["synthetic test sentence about schools"] * 40:
        c.drawString(40, y, line)
        y -= 18
        if y < 60:
            c.showPage(); y = 800
    c.save()
    canvas.Canvas(str(raw / "docB.pdf")).save()   # empty page, like a scan without text layer
    rows = [{"doc_id": "docA", "url": "u", "title_hint": "hint", "year": "1970"},
            {"doc_id": "docB", "url": "u", "title_hint": "hint", "year": "1971"},
            {"doc_id": "docC", "url": "u", "title_hint": "hint", "year": "1972"}]
    stats = extract(rows, raw, tmp_path / "docs.jsonl", min_chars=400, log=lambda *_: None)
    assert stats["ok"] == 1 and stats["no_text_layer"] == 1 and stats["missing"] == 1
    doc = load_docs(tmp_path / "docs.jsonl")[0]
    assert doc["title"].startswith("SPEECH BY THE PRIME MINISTER") and doc["year"] == 1970


def test_grouped_citations_are_parsed():
    ans = "Mandarin had to gain status [S4, S6]. Dialects dominated [S1]. Wrong one [S2; S9]."
    assert verify.citations(ans) == [4, 6, 1, 2, 9]
    assert verify.invalid_citations(ans, 6) == [9]


def test_strip_quote_marks_handles_mixed_marks():
    bad = "He said \u201cwe will build a great harbour city\" and left [S1]."
    q = "we will build a great harbour city"
    out = verify.strip_quote_marks(bad, [q])
    assert out == "He said we will build a great harbour city (paraphrase) and left [S1]."
    assert verify.quotes(out) == []
