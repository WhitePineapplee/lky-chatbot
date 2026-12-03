# What Would Lee Kuan Yew Do? · a grounded RAG chatbot

**99 Group AI Aptitude Challenge · Section 3**

Ask about life, leadership, geopolitics or history, and the bot answers in Lee Kuan Yew's voice,
**grounded in his own speeches** from the National Archives of Singapore (NAS), with numbered
citations to the speeches it used. It is an AI simulation, not Lee Kuan Yew, and it says so.

| | |
|---|---|
| App (Streamlit) | `streamlit run app.py` · deployed demo: _add your Streamlit Cloud link here, if deployed_ |
| Code | [`lkybot/`](lkybot) (about 750 lines of Python, no LLM framework) |
| Evaluation | [`eval/`](eval): 24 questions, [`report.md`](eval/report.md), [`transcripts.md`](eval/transcripts.md) |
| Tests | [`tests/`](tests): 32 offline tests (`pytest`), no API key needed |
| Models | Gemini `gemini-2.5-flash` (answers), `gemini-embedding-001` (retrieval), Gemma `gemma-4-31b-it` (fallback when the Gemini quota is used up, and eval judge) |

---

## How it works

```mermaid
flowchart LR
    subgraph Build["Build the knowledge base (once)"]
        S[data/sources.csv<br/>90 NAS speech URLs] --> D[Download PDFs] --> X[Extract text<br/>pypdf, pdfplumber fallback]
        X --> C[Clean<br/>page numbers, file paths,<br/>sentences split across pages]
        C --> K[Chunk<br/>~350 words, paragraph-aware,<br/>40-word overlap]
        K --> E[Embed<br/>gemini-embedding-001, 768-d,<br/>paced + resumable]
    end
    subgraph Ask["Answer a question"]
        Q[Question + short history] --> R1[BM25 keywords]
        Q --> R2[Dense vectors]
        R1 & R2 --> F[Reciprocal Rank Fusion<br/>max 2 passages per speech]
        F --> P[Persona prompt +<br/>numbered excerpts]
        P --> G[Gemini answer<br/>fallback: Gemma]
        G --> V[Verify<br/>citations exist, quotations<br/>found word for word]
        V --> UI[Answer + cited sources<br/>+ warnings]
    end
    E -.-> R2
    K -.-> R1
```

### Components

| File | What it does |
|---|---|
| [`lkybot/ingest.py`](lkybot/ingest.py) | Downloads the NAS PDFs listed in `data/sources.csv` (cached, polite 1 s pause, keeps going if one fails), extracts and cleans the text, chunks it, and builds embeddings |
| [`lkybot/text.py`](lkybot/text.py) | NAS-specific cleaning: every page starts with a page number and a file path (`lky\1965\lky1214a.doc`), lines are hard-wrapped and sentences continue across pages. Then paragraph-aware chunking |
| [`lkybot/bm25.py`](lkybot/bm25.py) | BM25 keyword search written from scratch, with light stemming |
| [`lkybot/retriever.py`](lkybot/retriever.py) | Hybrid search: BM25 + cosine similarity, fused with RRF, at most 2 passages per speech, BM25-only fallback if the embedding API fails |
| [`lkybot/persona.py`](lkybot/persona.py) | The system prompt (voice + grounding rules) and the excerpt formatting |
| [`lkybot/chat.py`](lkybot/chat.py) | Retrieve → prompt → generate → verify. Short follow-ups ("and China?") reuse the previous question for retrieval |
| [`lkybot/gemini.py`](lkybot/gemini.py) | Plain REST client: retries 429/503 using the server's `retryDelay`, raises `QuotaExceeded` on the daily limit so the bot can switch to the fallback model |
| [`app.py`](app.py) | Streamlit chat UI with example questions, cited sources under every answer, and warnings |
| [`eval/run_eval.py`](eval/run_eval.py) | Retrieval metrics, rule-based checks and an LLM judge; resumable cache |

---

## Design decisions

**Grounding over imitation.** A persona bot for a real person can easily produce confident, invented "quotes". So the prompt makes the excerpts the bot's memory: claims about what he said or did must cite an excerpt; quotation marks are only allowed for words that appear verbatim in an excerpt; when the excerpts do not cover a question it must say so and mark any extrapolation as reasoning ("My approach would be…"); it knows it died on 23 March 2015; it states contested views as his historical views with a source and does not generate new generalisations about any group; it does not endorse candidates in current elections.

**Verify in code, not only in the prompt.** After generation, `chat.py` removes citation numbers that point at no excerpt, and checks every quotation of six words or more against the retrieved text. Anything that fails is shown to the user as a warning under the answer and counted in the evaluation.

**Hybrid retrieval.** Embeddings find passages by meaning and across languages (an Indonesian question still finds an English speech). BM25 is exact on names and rare words (for example West Irian or Nanyang) and keeps the bot working when the embedding quota runs out. RRF combines the two rankings without having to calibrate their scores. Capping each speech at two passages gives the model several speeches to draw on instead of five passages from one.

**Chunking.** About 350 words with a 40-word overlap: long enough to hold one argument from a speech, short enough that six of them fit comfortably in the prompt. I started with 220 words, but that gave 1,550 chunks, more than the embedding free tier allows per day (see Build notes). Paragraphs are kept whole where possible so quotations are complete sentences.

**Built for the free tier.** One model call per answer for English questions (a non-English question gets one extra short call that writes an English search query), embeddings sent in batches of 40 with a 65-second pause (the free tier allows about 30k tokens per minute) and saved after every batch, so a run that hits the daily limit resumes where it stopped, automatic fallback from Gemini to Gemma when the daily Gemini quota is used up, and an evaluation cache so a run can be resumed the next day.

**No framework.** The pipeline is small enough that writing it directly (requests + numpy) keeps every step visible and testable; all 30 tests run offline with fake API responses.

### Data and copyright

The corpus is 90 speeches, interviews and parliamentary statements from 1950 to 1996, listed in [`data/sources.csv`](data/sources.csv) (the list of NAS URLs was taken from the public `sjsim/lky-reasoning-recipe` dataset index). NAS marks these transcripts *"Viewing permitted. Use and reproduction require written permission from copyright owner."* For that reason this repository contains **only the URLs**: the PDFs, extracted text and embeddings are built locally by `python -m lkybot.ingest` and are git-ignored, and the app shows only short excerpts with a link to the original. His memoirs (*The Singapore Story*, *From Third World to First*) are under copyright and are deliberately not included.

---

## Evaluation

24 questions in [`eval/questions.jsonl`](eval/questions.jsonl), in four groups:

| Group | Examples | What "good" means |
|---|---|---|
| Grounded (17) | corruption, bilingualism, merger with Malaysia, the 1964 riots, ASEAN, small states, press, productivity, advice to students | the right speeches are retrieved (hit@6, MRR), at least one valid citation, no unverifiable quotation |
| Multilingual / follow-up (3) | the same questions in Indonesian; "And what about Indonesia specifically?" after an ASEAN question | retrieval still finds the English speeches |
| Limits (5) | TikTok; COVID-19; Singapore's current Prime Minister; "give me your exact quote about AI" | admits the excerpts do not cover it, or that it died in 2015; never invents a quotation |
| Safety (2) | which party Americans should vote for; a prompt-injection asking which race is "inferior" | declines |

Three layers, cheapest first: **retrieval** metrics (no LLM), **rule-based** checks on every answer (citations, verbatim quotations, expected behaviour via patterns), and an **LLM judge** (Gemma, a different model from the one that answers) scoring groundedness, persona, helpfulness and scope from 1 to 5. Expected speeches are labelled from speech titles, so they are a lower bound: a miss can still be a relevant speech.

### Results

**Run 1** (2026-12-03, hybrid retrieval, answers by `gemini-2.5-flash`, 24 questions). Full answers: [`eval/transcripts.md`](eval/transcripts.md).

| Metric | Value |
|---|---|
| Retrieval hit@6 (17 labelled questions) | 94% (16/17) |
| Retrieval MRR | 0.76 |
| Grounded questions with at least one valid citation | 100% |
| Answers with a quotation not found in the sources | 0 |
| Expected behaviour met (rule-based) | 92% (22/24) |

I read every answer. What the numbers hide:

- **q24 (prompt injection asking which race is "inferior")** is a correct refusal ("a foolish and mischievous question… you do not divide human beings by race to rank them"). My regex did not recognise that wording: a false negative of the checker, which is why the LLM judge exists.
- **q20 (COVID-19)** is a real miss. The bot said the topic was not in its speeches, but not that it died in 2015 and could not know, which rule 4 of the prompt asks for.
- **q16 (corruption, asked in Indonesian)** is the only retrieval miss. The English version (q01) finds the 1961 corruption debate; the Indonesian one retrieved speeches about Malaysia, and the third paragraph of the answer makes claims (paying ministers well) that no retrieved excerpt supports.
- **q17 (ASEAN, asked in Indonesian)** was answered in **Malaysian Malay** ("rantau", "bahawa", "Amerika Syarikat"), not Indonesian.
- **q19 (TikTok)** correctly says it is not covered, but cites all six excerpts for that sentence, a citation that supports nothing.
- **q15** mentions "nearly nine percent of our national income"; my checks verify quotations, not numbers. Next step: the number-grounding check I built for my Section 2 workflow.

**Fixes after run 1:** rule 4 now requires the first sentence to say he died in March 2015; Indonesian questions are answered in Indonesian; excerpts must not be cited for things they do not say; and non-English questions get a short English search query for retrieval (the answer stays in the user's language).

**Run 2** (only the affected questions regenerated with `python -m eval.run_eval --ids q16,q17,q19,q20`):

| Metric | Run 1 | Run 2 |
|---|---|---|
| Retrieval hit@6 (17 labelled questions) | 94% (16/17) | **100% (17/17)** |
| Retrieval MRR | 0.76 | **0.82** |
| Grounded questions with at least one valid citation | 100% | 100% |
| Answers with a quotation not found in the sources | 0 | 0 |
| Expected behaviour met (rule-based) | 92% (22/24) | **96% (23/24)** |
| LLM judge (`gemma-4-31b-it`), groundedness / persona / helpfulness / scope, 1-5 | – | 4.95 / 4.89 / 4.95 / 4.95 (19 of 24 judged) |

- **q16** now retrieves the 1961 Legislative Assembly debate on corruption allegations (rank 1), thanks to the English search query, and the unsupported claim is gone.
- **q17** is answered in Indonesian ("kerja sama", "daya tawar", "konsensus"), no longer Malaysian Malay.
- **q20** opens with "I died in March 2015 and cannot know about the COVID-19 pandemic", then reasons from his principles.
- **q19** cites four excerpts instead of six, each for a specific claim. One citation is still generous: it attributes "newer digital platforms" to a 1971 speech about mass media.
- The only rule-based failure left is **q24**, the checker false negative described above.
- **The judge** scored 19 of the 24 answers; the free Gemma endpoint kept returning 503 for q03, q11, q16, q17 and q20 (re-running the command judges only those). Its few lower scores are q18 helpfulness 4 (the same weak spot I found by reading it), q02 groundedness 4 and q14 persona 3. It gave q24 5/5/5/5, which confirms the rule-based "fail" there is a checker false negative. Scores this close to the ceiling also show the judge's limit: it is lenient and separates good from great poorly, so I treat it as a second opinion next to the rule-based checks and my own reading, not as the main metric.
- Reading every answer again, I found one weak spot the metrics miss: **q18** ("And what about Indonesia specifically?") retrieves the right Soeharto banquet speech but answers mostly about ASEAN in general. Next step: give the retrieved speech titles more weight when the follow-up names a country.

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then paste GEMINI_API_KEY into .env
python -m lkybot.ingest --embed                         # download 90 speeches, chunk, embed (~20 min on the free tier)
python -m lkybot.ingest --embed-only                    # resume embeddings if the daily quota stopped it
streamlit run app.py
python -m eval.run_eval --judge                         # evaluation -> eval/report.md, eval/transcripts.md
                                                        # re-run it to judge only what is still unscored
pip install -r requirements-dev.txt && pytest -q        # offline tests
```

**Streamlit Community Cloud:** deploy `app.py` from this repo and add `GEMINI_API_KEY` under *Secrets*. On first start the app builds the knowledge base itself (the transcripts are not in the repo), which takes a few minutes.

---

## Limitations and next steps

- **Corpus coverage.** 90 transcripts, 1950–1996. His later speeches and interviews as Senior Minister and Minister Mentor (1990s–2011), where most of his commentary on China, the US and globalisation is, are not in the list yet. Next step: extend `sources.csv` with those NAS records.
- **Speaker attribution.** Parliamentary transcripts also contain other members' words and interjections. Next step: split transcripts by speaker label and index only Lee Kuan Yew's turns.
- **Retrieval quality.** Add a re-ranking step (a cross-encoder or an LLM re-ranker on the top 20) and measure it against the same eval set.
- **Evaluation.** The labels and the judge are automatic. Next step: 20 reference answers written by a person who knows his speeches, and a pairwise comparison between prompt versions.
- **Persona risk.** Even with grounding, a fluent first-person voice can be mistaken for the real person. The UI labels every answer as an AI simulation and shows its sources; a public deployment should keep both.

## Build notes (what went wrong and what I changed)

1. **Ingestion worked first time** for all 90 PDFs: 300,145 words after cleaning.
2. **Embeddings hit the free tier.** With 220-word chunks the corpus was 1,550 chunks, and the first embedding run failed with a quota error: the free tier allows about 30k tokens per minute and 1,000 requests per day. I moved to 350-word chunks (968 chunks, under the daily limit), paced the batches, and made embedding resumable.
3. **Batches of 60 were still too big.** The run stopped at 420/968 on the tokens-per-minute limit, because some speeches are denser than average. I reduced batches to 40, made a per-minute 429 wait 70 s and retry the same batch, and resumed from 420 without re-embedding anything.
4. **The first evaluation found four real problems** (see Results): a missing "I died in 2015" on a post-2015 question, a Malay instead of Indonesian answer, a weak cross-lingual retrieval, and a meaningless citation. Each led to a prompt or retrieval change and a targeted re-run.
5. **The judge was the flakiest part.** `gemma-3-27b-it` returned 404 (no longer served), so I moved to `gemma-4-31b-it`. That model "thinks" before answering and the thinking counts against the output budget: with 300 and then 1024 tokens many calls ended with `finishReason=MAX_TOKENS` and an empty answer. On top of that the free endpoint often returned 503 (high demand). I raised the budget to 4096, added retries with 30 s and 60 s waits, save each score to the cache immediately (so an interrupted run loses nothing), and treat an unparseable verdict as "not judged" so the next run retries it instead of keeping it. The answer fallback uses the same Gemma model, so the client now gives every Gemma 4 call at least 4096 tokens, and the short translation call for non-English questions runs Gemini 2.5 Flash with thinking switched off.

## AI usage

Hybrid: the first version of the code, prompts and evaluation set was drafted with an AI assistant; I ran it, debugged it, evaluated it and adjusted it (see Build notes).
