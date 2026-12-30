# Financial Intelligence Agent

A question-answering system over real SEC filings that answers with numbered citations, declines when the filings do not contain the answer, and is evaluated honestly against hand-graded questions.

**Levels 1 and 2 are complete.** Level 1 is a RAG pipeline over the filings. Level 2 adds a structured database, tested query templates, a guarded SQL fallback and a router. Levels 3 to 5 add a full tool-calling agent, a financial calculator and a verifier agent. See `PROJECT_BRIEF.md` for the plan.

## What it does

Level 2 routes each question; the RAG pipeline of Level 1 is one of the routes.

```
question
  -> decline: another company, or a request to predict
  -> template   fixed, tested queries over the SEC's structured data (arithmetic done in code)
  -> SQL        model-written query with guardrails, shown with a warning (fallback)
  -> split      one part from the filings, one from the database, answers joined
  -> RAG        the Level 1 pipeline below
```

The RAG route:

```
question
  -> detect company and fiscal periods
  -> guard: decline if every year asked about is outside FY2023 to FY2025
  -> vector search in Qdrant (100 candidates, metadata filters)
  -> cross-encoder rerank, best 10 passages
  -> Mistral 7B writes a cited answer
  -> code checks citations, refusals and numbers
```

Example:

```
Question: What was Simon Property Group's diluted FFO per share in 2025?
Answer:   ... 12.34 [6]
Sources:  [6] SPG 10-K FY2025, <section>
```

## Data

36 real filings (10-K and 10-Q, fiscal years 2023 to 2025) from JPMorgan Chase, General Electric and Simon Property Group, chosen because a bank, an industrial company and a REIT have very different statement structures. Tables are parsed separately from narrative text. The corpus becomes 17,172 chunks (11,436 narrative, 5,736 table), each tagged with company, filing type, fiscal period, section and item number.

## Results (Level 1)

Hand-graded, strict (only Correct or Correct refusal passes), 34 questions:

| Category | Passed | Bar |
|---|---|---|
| Factual lookup | 8 of 9 (89%) | 90% |
| Table-based | 9 of 9 (100%) | 80% |
| Cross-period | 3 of 8 (38%) | 70% |
| Adversarial (decline correctly) | 8 of 8 (100%) | 90% |

A separate held-out set of 12 questions, written before the improvement round, gives 8 of 12, so part of the gain on the 34 questions reflects tuning against them. Cross-period comparison is the clear weak spot, and it motivates the calculator and verifier levels.

The evaluation process is part of the project: every miss has a documented cause, negative results (keyword search, rank fusion, a second generator model) are reported, and the held-out set is used to check for overfitting. Details are in `TECHNICAL_DOCUMENTATION.md` and `EVALUATION.md`.

## Results (Level 2)

Two sets of 30 hand-graded questions across all routes, graded strictly. Run 1 is the system as built before the set was seen; run 2 is after the failures found in run 1 were fixed.

| Set | Run 1 | Run 2 |
|---|---|---|
| Set 1: 16 template, 4 SQL, 6 RAG, 4 decline | 28 of 30 | 30 of 30 |
| Set 2 (harder): messy wording, traps, multi-step, adversarial | 18 of 30 | 27 of 30 |

The cross-period questions that Level 1 answered poorly (3 of 8) are now answered by templates, with every number computed in code and traceable to a filing. The run 2 results are tuned to the questions they were fixed on, so the run 1 scores are the fair indication for new questions. The model-written SQL fallback is correct about two times in three on fresh questions, which is why it is the last route and is always labelled. Three failures remain and are documented with their causes (a SQL ranking over a company that uses a different concept name, a split that loses context for the filings search, and a false premise that the generator accepts).

## Results (Levels 3 to 5)

| Test | Result |
|---|---|
| Set 3, SQL fallback (16 agent-routed questions) | 8 of 16 |
| Set 3, tool-calling agent | 4 of 16 (5 of 20 overall) |
| Set 3, agent with calculator tool | 13 of 20 |
| Set 3, rules and calculator | 19 of 20 (tuned to the set) |
| False-premise set, verifier off, then on | 7 of 12, then 10 of 12 |

The agent did worse than the plain SQL fallback, so it is optional (`--agent`). Moving all arithmetic into an exact calculator is what improved results. The verifier corrects questions that assume a wrong direction (for example "why did net income fall" when it rose). It does not check the figures inside long explanations taken from the filings, and two such questions still fail. Details are in `TECHNICAL_DOCUMENTATION.md`, Part 3.

## Chat interface

A chat page runs the whole system in the browser: example questions to click, the answer, how it was answered (database lookup, filings search, premise check, refusal) and expandable sources. A filings question that names no year searches the latest annual filing and says so in a note.

```
pip install -r requirements.txt
streamlit run scripts/app.py
```

Number questions work with only the database built (`python3 scripts/build_xbrl_db.py`). Questions about the content of the filings also need Qdrant (`docker compose up -d`) and Ollama running; the sidebar shows which services are up. The tool-calling agent is a switch in the sidebar and is off by default.

## Local and API versions

The system runs fully local (Ollama) or through a hosted, OpenAI-compatible API (Groq, gpt-oss-20b). The API version is a separate set of scripts; retrieval, the database, the calculator and the verifier are shared.

| Test | Local | API |
|---|---|---|
| Level 1 held-out set (12 questions) | 8 of 12 | 11 of 12 |
| Level 2 hard set (30 questions) | 27 of 30 | 29 of 30 |
| Set 3, agent (20 questions) | 13 of 20 | 20 of 20 |

The local hard-set result is from the Level 2 system; the API run used the current system. Details are in `TECHNICAL_DOCUMENTATION.md`, Part 4.

To run the API version, set `GROQ_API_KEY` in the terminal (`read -s GROQ_API_KEY; export GROQ_API_KEY`), start Qdrant (`docker compose up -d`), then:

```
streamlit run scripts/api_app.py
```

## Stack

| Part | Choice |
|---|---|
| Parsing | BeautifulSoup, pandas |
| Embeddings | BAAI/bge-base-en-v1.5 (local) |
| Vector database | Qdrant (Docker) |
| Reranker | BAAI/bge-reranker-base |
| Generator | Mistral 7B via Ollama (a Llama 3.1 8B comparison is documented) |
| Structured data | SEC XBRL company facts in SQLite |
| SQL fallback and router backup | Llama 3.1 8B via Ollama |

Everything runs locally.

## Setup

Requirements: Python 3.10 or later, Docker, and [Ollama](https://ollama.com) with the `mistral` and `llama3.1:8b` models.

```
pip install -r requirements.txt
ollama pull mistral
ollama pull llama3.1:8b
docker compose up -d                # starts Qdrant
```

Build the index (the raw filings and generated files are not stored in the repository):

```
export SEC_USER_AGENT="Financial-Intelligence-Agent-Project (Your Name, you@example.com)"
python3 scripts/download_filings.py
python3 scripts/run_full_corpus.py
python3 scripts/reparse_tables_only.py
python3 scripts/run_chunk_corpus.py
python3 scripts/embed_corpus.py --reembed ALL
```

Build the structured database (Level 2):

```
python3 scripts/download_xbrl.py       # needs SEC_USER_AGENT, see above
python3 scripts/build_xbrl_db.py
python3 scripts/check_xbrl_db.py       # 17 checks against known filing figures
```

Ask a question through the router (Level 2):

```
python3 scripts/router.py "How did GE's total revenue change from 2024 to 2025?"
python3 scripts/router.py --route-only "..."     # show only the routing decision
```

Ask a question through the RAG pipeline only (Level 1):

```
python3 scripts/ask.py "What was JPMorgan's total assets at December 31, 2025?"
python3 scripts/ask.py --show-chunks "..."
```

The dependencies are listed in `requirements.txt` (versions are not pinned).

## Running the evaluation

The evaluation can run in two phases to keep memory use low: retrieval first (needs Docker), then generation (needs only Ollama).

```
python3 scripts/run_eval.py --phase retrieve --questions data/eval/test_questions.json --out data/eval/results_x.jsonl
python3 scripts/run_eval.py --phase generate --questions data/eval/test_questions.json --out data/eval/results_x.jsonl
python3 scripts/make_grading_sheet.py data/eval/results_x.jsonl data/eval/grading_x.xlsx
```

## Tests

The tests need neither Docker nor a language model:

```
python3 scripts/test_structured_tools.py
python3 scripts/test_sql_guardrails.py
python3 scripts/test_router.py
python3 scripts/test_calculator.py
python3 scripts/test_agent.py
python3 scripts/test_verifier.py
python3 scripts/test_api_version.py
```

## Repository layout

| Path | Contents |
|---|---|
| `scripts/app.py` | Chat interface (Streamlit) |
| `scripts/api_*.py`, `llm_api.py` | API version: model client, switch, evaluation runners and chat interface |
| `scripts/` | Parsing, chunking, embedding, retrieval, generation, structured data, SQL, router, pipeline, evaluation and test code |
| `data/filing_manifest.csv` | The 36 filings in scope (CIK, form, period, accession number) |
| `data/eval/` | Question sets, saved results and grading sheets |
| `data/probes/` | Retrieval and generation test cases from development |
| `docker-compose.yml` | Qdrant service |
| `TECHNICAL_DOCUMENTATION.md` | Full design, process and results |
| `EVALUATION.md` | First (Level 1) evaluation write-up |
| `PROJECT_BRIEF.md` | Plan and decisions |

## Limitations

Level 1: Cross-period questions are the weak spot. The model often states both figures but not the change, or computes the change itself and gets it wrong. A few answerable questions are still not retrieved, such as a firm-wide total across three years. The test sets are small (34 and 12 questions), so all rates are indicative. Each RAG answer takes about two minutes with a local model on a CPU-based setup.

Level 2: the structured data holds consolidated standard concepts only (no segments, FFO, headcount or occupancy), the metric dictionary has 17 metrics, the router is rule-based and can misroute unusual wording or companies outside its blocklist, and the SQL fallback is unverified. Both Level 2 question sets are small (30 questions each). Levels 3 to 5: the agent is slow and less accurate than the rules, the verifier checks direction, single figures and citations only, and the question sets are small. Details are in `TECHNICAL_DOCUMENTATION.md`, sections 23, 24 and 33.

## Data source

Filings come from SEC EDGAR, which asks automated clients to identify themselves and to stay under 10 requests per second. The download script follows both rules.
