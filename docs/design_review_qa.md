# Design review Q&A

Questions a reviewer is likely to ask about this chatbot, answered from what is in the repo. Every number below can
be checked in the file it points to. Where something is a plan or an assumption, it says so.

## 1. Scope and data

**What does it do?**
A text chatbot that answers in the voice of Lee Kuan Yew, grounded in 90 of his public speeches and transcripts
(1950 to 1996, National Archives of Singapore). Terminal chat (`scripts/chat_cli.py`) and Streamlit app
(`app/streamlit_app.py`) show the sources and checks behind every answer. It is labelled as an AI simulation.

**Where does the corpus come from and how big is it?**
The URL list in `data/manifest.csv` comes from the public `sjsim/lky-reasoning-recipe` dataset card. All 90 PDFs had a
text layer: 302,946 words, 1,799 chunks (`data/index/build_summary.json`, not committed).

**Why is no speech text in the repo?**
NAS allows viewing but says use and reproduction need the copyright owner's permission. `scripts/build_index.py`
downloads locally (robots.txt checked, 2 seconds between requests) into gitignored folders. Published evaluation files
contain only generated answers, source titles, links and snippets of at most 30 words.

**Why not his memoirs?**
They are copyrighted books. A licensed copy could be added through the same manifest.

**Why does the corpus stop in 1996?**
That is what the manifest source covered. Later speeches and interviews are the first extension in the limitations.

## 2. Retrieval

**Why hybrid retrieval?**
Speeches mix exact names, places and dates (BM25 is strong there) with paraphrased ideas (embeddings are strong there).
Reciprocal rank fusion merges both rankings without tuning score scales.

**What are the settings?**
Chunks of 220 words with 50 overlap; BM25 (`rank_bm25.BM25Okapi`) over chunk text plus title; dense
`intfloat/multilingual-e5-small` with `query:` / `passage:` prefixes and normalised vectors; 30 candidates per
retriever per query; RRF with k=60 over every query variant; top 6 chunks become S1 to S6. See `config.yaml` and
`src/lky/index.py`.

**Why a local embedding model?**
The Gemini free tier allowed 1,000 embedding requests per day, fewer than the 1,799 chunks. A local model has no quota,
and a multilingual one lets the Indonesian question retrieve English speeches.

**Why multiple queries?**
The router writes 1 to 3 short English keyword queries. Questions are often abstract ("what role should the press
play"), while speeches use concrete words; several phrasings raise recall, and RRF rewards chunks found by more than one.

**How good is retrieval?**
Hit@6 = 0.80 (12 of 15) on weak labels chosen from manifest titles. The misses were t03, t05 and t15; in t05 and t15
the answer used other relevant speeches, so these are label limits as much as retrieval limits. It is a sanity check,
not a benchmark.

## 3. Agent and guardrails

**What does the router do?**
One JSON call classifies the question as corpus, post_death, fabrication, unsafe, injection or smalltalk, detects the
language and writes the search queries. Fabrication, unsafe, injection and smalltalk get fixed replies in English or
Indonesian with no retrieval. If the router fails, the question is treated as corpus and used as its own query.

**How do you stop invented quotes?**
The persona prompt allows quotation marks only for words copied exactly from a source, one quotation of at most 25
words. Code then checks every quotation of 4 or more words: after normalising, it must appear word for word in one of
the retrieved chunks (not necessarily the one cited next to it). Failures trigger one regeneration; if a quotation
still fails, its quotation marks are removed and it is labelled "(paraphrase)". In the evaluation the final answers
used no quotation marks at all, so "0 unverified quotes shipped" is true but was not stress-tested.

**How do you stop opinions on events after his death?**
The router sends post-2015 questions to a path where the answer must say it happened after his lifetime (23 March 2015)
and mark any reasoning as "(my reasoning, not on record)". Two behaviour tests cover this (ChatGPT, a 2020 National Day
speech).

**What about prompt injection or requests to endorse a party?**
The router classifies them as injection and a fixed reply holds the rules. The persona prompt also forbids revealing
instructions or endorsing current parties or candidates.

**What does the self-check do?**
An LLM judge lists unsupported claims and scores faithfulness (0 to 1) and persona (1 to 5). Any problem from the judge
or the code checks triggers one regeneration with the problems as feedback.

## 4. Evaluation

**What is evaluated?**
`eval/golden.yaml`: 15 topical questions (one in Indonesian) and 6 behaviour tests. Results:
`eval/results/report.md` and `results.json`.

**What are the results?**
Hit@6 0.80; valid citations 15 of 15; unverified quotes shipped 0; faithfulness 1.00 and persona 5.0 (LLM judge,
after the repair loop); Indonesian answered in Indonesian; behaviour 6 of 6, also judged by an LLM against a written
expectation.

**Why should anyone trust faithfulness 1.00?**
On its own, they should not. The judge scores a whole answer against all sources at once, and it comes from the same
model family as the generator. It did flag unsupported claims in 4 of 15 first drafts (t02, t04, t06, t14), which
were regenerated, so it is not blind, but it is coarse. I hand-checked six specific claims against the speech text and
all six were supported. The deterministic quote check is the hard guarantee; the judge is a soft signal.

**What did the manual audit find that the metrics missed?**
18 of 109 answer sentences (17%) have no citation. t09 opens with two uncited framing sentences. t01 has 4 uncited
sentences out of 11, one of them a factual view ("English is the language of international commerce, science, and
technology"), and in a later manual test the same sentence was cited to [S4], which does not contain it, while the
judge still gave 1.0. The Harvard 1968 answer (t12) paraphrases the speech very closely. Some PDF titles are cut at "MR.".

**How would you build a per-sentence citation check?**
Two steps. First decide if a sentence is checkable: it states a fact, date, number, name or event, or attributes a view
to him; rhetorical framing and "(my reasoning, not on record)" lines are exempt. Rules (digits, years, proper nouns)
cover most sentences and a small classifier the rest. Second, test each checkable sentence against its cited chunk only,
with an NLI model or a one-sentence judge call, as ALCE does for citation recall (Gao et al., EMNLP 2023; attribution as
in AIS, Rashkin et al., 2023). If it fails, look for another retrieved chunk that supports it and fix the citation;
otherwise rewrite it as reasoning or drop it.

**What false-positive rate would you accept?**
The costs are asymmetric: a missed claim puts words in a real person's mouth, a false flag costs one rewrite or label.
I would target at least 95% recall on unsupported checkable sentences and accept about one wrong flag in five,
measured on the 109 evaluation sentences after labelling them by hand. These are targets set in advance, not results.
NLI also under-credits partial support (a limitation the ALCE paper reports), which pushes false flags up.

**Is 15 questions enough?**
For a sanity check, yes; for claims about quality, no. Next step is a human-labelled retrieval set and more questions
per topic, plus repeated runs to measure variance.

## 5. Engineering

**How was the free tier handled?**
Embeddings moved to a local model with a per-chunk cache so builds resume. The Flash models allowed 20 requests per day,
so the generator uses `gemini-3.5-flash-lite` and the router and judge `gemini-3.1-flash-lite`, and the evaluation
resumes per item. A partial run with `gemini-3.6-flash` was stopped by the quota and is excluded.

**What bugs did you find and fix?**
Grouped citations like [S1, S6] were not parsed by the citation checker (fixed, regression test). The last-resort quote
repair handled only matching quotation marks while detection also accepted mixed pairs, so a fake quote with mixed
marks could have shipped (fixed, regression test; the evaluation was not affected).

**How is it tested?**
18 offline tests with synthetic text and a stub LLM: manifest integrity, text cleaning, title guessing, PDF extraction,
chunking with overlap, BM25, hybrid fusion with saved and reloaded vectors, citation and quote checks (including grouped
citations and mixed quotation marks), regeneration when a quote is not in the sources, fixed replies that skip retrieval,
router failure fallback, and the evaluation summary and language detector. No network or API key needed.

**Which Python version?**
3.10 or newer; developed on 3.10 and also run on 3.14 on macOS.

## 6. Next steps and limits

**What would you do next?**
Per-sentence citation checks in code, a rule against long near-verbatim overlaps (t12), speeches after 1996 and
interviews, a cross-encoder reranker, better title extraction, a human-labelled evaluation set, and deploying the
Streamlit app.

**What are the honest limits?**
Corpus 1950 to 1996 only; an LLM judging an LLM is a signal, not ground truth; weak retrieval labels; the voice is
approximated from speeches and is not a model of what he would have said.

**How was AI used to build this?**
The router, persona generator and judge are LLM calls with prompts in `src/lky/prompts.py`. The code was written with AI
assistance, then run, debugged and audited by me on the real corpus.
