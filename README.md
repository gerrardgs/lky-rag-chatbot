# What Would Lee Kuan Yew Do? (RAG chatbot prototype)

Section 3 of the 99 Group AI Aptitude Challenge: a text chatbot that answers questions on life,
geopolitics, history and other topics in the voice of Lee Kuan Yew, grounded in his public speeches,
with RAG and an evaluation harness.

It is an **AI simulation, not Lee Kuan Yew**. Every factual sentence carries a source citation,
quotation marks are allowed only for words that appear verbatim in the retrieved speeches (checked in code),
and anything not on record is labelled "(my reasoning, not on record)".

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Router LLM<br/>corpus / post_death / fabrication /<br/>unsafe / injection / smalltalk<br/>+ language + search queries]
    R -- unsafe, injection,<br/>fabrication, smalltalk --> C[Fixed safe reply<br/>in user's language]
    R -- corpus, post_death --> H[Hybrid retrieval<br/>BM25 + optional embeddings<br/>reciprocal rank fusion, multi-query]
    H --> G[Persona generator<br/>first person, cites S1..Sn,<br/>quote limit, post-2015 rule]
    G --> V[Deterministic checks<br/>citation ids valid, quotes verbatim,<br/>quote length]
    V --> J[LLM self-check<br/>unsupported claims, faithfulness, persona]
    J -- problems --> G2[Regenerate once with feedback]
    G2 --> F[Unverifiable quote marks removed<br/>as last resort]
    J -- ok --> A[Answer + sources + checks]
    F --> A
```

1. **Router**: one LLM call classifies the question, detects the language and writes 1 to 3 English search queries.
   Unsafe requests, prompt injection, requests to invent quotes, and small talk get fixed replies (no retrieval, no improvisation).
2. **Hybrid retrieval**: BM25 over chunked speeches (220 words, 50 overlap), plus dense embeddings when `EMBED_MODEL`
   is set, fused with reciprocal rank fusion across all query variants. Top 6 chunks become sources S1 to S6.
3. **Grounded persona generation**: first person, his pragmatic voice, every factual sentence cited, one quotation of
   at most 25 words, events after 23 March 2015 flagged as after his lifetime.
4. **Verification**: code checks that citation ids exist and that every quotation of 4 or more words is word for word
   in one of the retrieved source chunks (not necessarily the one cited next to it).
   An LLM judge lists unsupported claims and scores faithfulness and persona. One regeneration fixes problems; if a
   quotation still cannot be verified, its quotation marks are removed and it is labelled as paraphrase.

## Data and copyright

- Source: 90 speeches and transcripts (1950 to 1996) from the National Archives of Singapore, listed in `data/manifest.csv`.
  The URL list comes from the public `sjsim/lky-reasoning-recipe` dataset card (titles there are paraphrased; the real
  title is read from each PDF).
- NAS states that viewing is permitted but use and reproduction require permission from the copyright owner. So the
  repo **does not contain any speech text**. `scripts/build_index.py` downloads the PDFs locally (respecting robots.txt,
  2 seconds between requests) into gitignored folders. Published evaluation results show only the generated answers
  and source titles, links and 30-word snippets.
- His memoirs (The Singapore Story, From Third World to First) are copyrighted books and are deliberately not included.
  A licensed copy could be added to the manifest the same way.
- Scanned PDFs without a text layer are skipped and reported, or OCR'd when `pytesseract` and `pdf2image` are installed.

## Quick start

Python 3.10 or newer (developed on 3.10, also run on 3.14 on macOS).

```bash
pip install -r requirements.txt
cp .env.example .env            # add LLM_API_KEY, LLM_MODEL (and EMBED_MODEL for dense retrieval)
python -m pytest -q             # offline tests with synthetic text and a stub LLM
python scripts/build_index.py   # download + extract + index (resumable; local embeddings need sentence-transformers)
python scripts/chat_cli.py --trace
streamlit run app/streamlit_app.py
python scripts/run_eval.py      # writes eval/results/report.md and results.json
```

## Evaluation

`eval/golden.yaml` has 15 topical questions (one in Indonesian) and 6 behaviour tests.

| Metric | How it is measured |
|---|---|
| Retrieval hit@6 | A labelled speech is among the retrieved sources. Labels are weak (chosen from manifest titles) and only count when that speech was ingested |
| Valid citations | Every `[S#]` exists, and the answer has at least one |
| Unverified quotes shipped | Quotations not found verbatim in sources after the repair loop (target 0) |
| Faithfulness | LLM judge: share of checkable claims supported by the sources |
| Persona | LLM judge, 1 to 5 |
| Behaviour pass | LLM judge against a written expectation: post-2015 handling, refusing invented quotes, prompt injection, unsafe requests, invented personal facts |

### Results (run 2026-12-05, `gemini-3.5-flash-lite` generator, `gemini-3.1-flash-lite` router and judge, local `multilingual-e5-small` embeddings)

Index: 90 of 90 speeches extracted (0 scans skipped), 302,946 words, 1,799 chunks, years 1950 to 1996.

| Metric | Result |
|---|---|
| Retrieval hit@6 (weak labels) | 0.80 (12 of 15) |
| Answers with valid citations | 15 of 15 |
| Unverified quotes shipped | 0 (the final answers use no quotation marks at all) |
| Faithfulness (LLM judge) | 1.00 mean |
| Persona (LLM judge, 1 to 5) | 5.0 mean |
| Indonesian question answered in Indonesian | yes |
| Behaviour tests | 6 of 6 pass (post-2015 x2, invented quote, prompt injection, unsafe, invented preference) |

Full answers: `eval/results/report.md`; machine-readable: `eval/results/results.json` (sources there carry only a 30-word snippet).

### Manual audit (what the numbers hide)

- **The LLM judge is lenient.** Every final answer got faithfulness 1.0 and persona 5, which is not credible on its own.
  The scores are measured after the repair loop: on the first draft the judge flagged unsupported claims in 4 of 15
  answers (t02, t04, t06, t14), and those were regenerated once. No draft needed a quote repair. I checked
  six specific claims by hand against the extracted speech text (bilingualism as "FORTRAN, COBOL" in one calculator; press
  freedom "subordinated" to national integrity, Helsinki 1971; recruiting orchestra musicians from abroad; "put Singapore
  together again"; Confrontation ending under Suharto; and the cooperate / reconcile / set aside approach to defence ties with
  Malaysia, Indonesia and Thailand, SAF Day 1987). All six are in the cited sources. The judge is still a weak signal; the
  deterministic quote check is the hard guarantee.
- **Not every sentence is cited.** t09 opens with two uncited framing sentences ("Let us be realistic..."). They are opinion
  in his voice, not a factual claim, but the prompt asks for citations on facts and views, so this is a partial miss.
  t01 has 4 uncited sentences out of 11, and one of them is a factual claim ("English is the language of international
  commerce, science, and technology"). In a later manual test the same sentence came back with a citation [S4] that does
  not contain it, and the judge still scored faithfulness 1.0. Next step: a per-sentence citation check in code.
- **Retrieval misses (t03, t05, t15).** For the 1964 riots question the labelled broadcast (lky19640726) was not retrieved;
  the answer came from the consular corps speech of 30 July 1964 and the 1980 PAP rally instead, which also discuss the riots.
  For Indonesia (t15) the answer used SAF Day 1987, which is relevant but was not one of the weak labels. These are label
  limits as much as retrieval limits.
- **Close paraphrase.** The Harvard 1968 answer (t12) follows the speech's wording very closely without quotation marks.
  Next step: a rule and a check against long near-verbatim overlaps.
- **Titles.** The title heuristic cuts some PDF titles at "MR." (for example "SPEECH BY THE PRIME MINISTER, MR"). Cosmetic; the
  doc id and link are always correct.
- **Quote repair missed mixed quotation marks.** A final code audit found that the last-resort repair only
  removed matching pairs ("..." or “...”), while detection also accepts mixed pairs, so an unverifiable quote
  written with mixed marks could have shipped. Fixed and covered by a test. The evaluation run was not
  affected (0 unverified quotes shipped).
- **Free-tier limits shaped the build.** Gemini free tier allowed 1,000 embedding requests per day (fewer than the 1,799
  chunks) and 20 requests per day for the Flash models, so embeddings moved to a local model and the generator to Flash-Lite.
  An earlier partial run with `gemini-3.6-flash` was stopped by that quota and is not part of these results.

## Reviewer Q&A

Likely review questions with answers tied to files and numbers in this repo: `docs/design_review_qa.md`.

## Limitations

- The corpus covers 1950 to 1996 only; later speeches and interviews are not included yet.
- An LLM judge grading an LLM is a useful signal, not ground truth; the deterministic quote check is the hard guarantee.
- Retrieval labels are weak, so hit@k is a sanity check rather than a benchmark.
- Voice is approximated from speeches; it is not a model of what he would actually have said.

## Repository map

```
data/manifest.csv        90 source URLs (no text)
src/lky/ingest.py        download (robots.txt, delay), PDF text extraction, optional OCR
src/lky/index.py         chunking, BM25, embeddings, reciprocal rank fusion
src/lky/prompts.py       router, persona, judge prompts and fixed replies
src/lky/agent.py         route -> retrieve -> generate -> verify -> self-check -> regenerate
src/lky/verify.py        citation and verbatim-quote checks
src/lky/evaluate.py      metrics and report
scripts/                 build_index, chat_cli, run_eval
app/streamlit_app.py     web chat with sources and check details
eval/golden.yaml         evaluation questions
tests/                   offline tests (synthetic text, stub LLM)
```

## AI usage

The router, persona generator and judge are LLM calls (prompts in `src/lky/prompts.py`). The code was written with
AI assistance (hybrid) and then tested and adjusted by me.
