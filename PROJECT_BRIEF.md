# Financial Intelligence Agent: Project Brief

## What this project is

A tool that answers questions about company financial filings and cites its sources. It combines retrieval-augmented generation (RAG) over the filings, a structured database with tested query templates, and a router that chooses between them; an optional tool-calling agent, an exact calculator and a verifier. It uses real SEC filings, not synthetic data, and treats evaluation as a core deliverable: every answer is hand-graded against the filing text and every miss is traced to a cause.

The full design and results are in `TECHNICAL_DOCUMENTATION.md`. The first (Level 1) evaluation write-up is in `EVALUATION.md`.

## Build plan

| Level | Content | Status |
|---|---|---|
| 1 | Basic RAG: ingest filings, chunk, embed, store in a vector database, answer with citations. No agent. | Complete |
| 2 | Add a SQL tool for structured financial data, alongside RAG, with a router that chooses the route per question. | Complete |
| 3 | Turn the router into a full agent: the model chooses between tools, can call several and combine the results. | Complete (measured worse than the baseline, kept optional) |
| 4 | Add a financial calculator tool (growth rates, margins, debt to equity, return on equity) so ratios and changes are computed in code, not by the language model. | Complete |
| 5 | Add a second verifier agent that independently checks the first agent's calculations and citations before the answer is shown. | Complete (rule-based verifier) |
| API version | The same system through a hosted, OpenAI-compatible API (Groq, gpt-oss-20b), as separate scripts. | Complete |

## Data

36 real SEC filings from three companies chosen for structural variety: JPMorgan Chase (a bank, with net interest income and dense instrument tables), General Electric (an industrial conglomerate with segments, restatements and a spin-off) and Simon Property Group (a REIT that reports FFO next to GAAP net income). For each company: the 10-K and the three 10-Qs of fiscal years 2023, 2024 and 2025. The list is in `data/filing_manifest.csv`.

## Level 1 design decisions

| Area | Choice | Reason |
|---|---|---|
| Parsing | Structure-aware, tables extracted separately from narrative | Flattening tables to text loses row and column relationships |
| Chunking | Section-aware, sentence-aware, 500 tokens at most, 15% overlap on narrative; tables kept whole or split between rows with repeated headers | The embedding model reads at most 512 tokens |
| Embeddings | BAAI/bge-base-en-v1.5, local | Makes the embedding mechanics visible, no hosted API |
| Vector store | Qdrant in Docker | Metadata filtering by company, filing type and period |
| Retrieval | Rule-based filters, 100 vector candidates, cross-encoder reranking, best 10 passages | Filters stop answers coming from the wrong company or year |
| Generator | Mistral 7B through Ollama, temperature 0 | Keeps the pipeline local and free, and runs are repeatable |
| Checks | Citation validation, refusal detection, number grounding, out-of-range guard | The model cannot be trusted to check itself |

## Level 1 "done" criteria and outcome

About 30 to 35 hand-written questions in four categories, each with its own bar, graded strictly (only Correct or Correct refusal passes).

| Category | Bar | Final result (34 questions) |
|---|---|---|
| Factual lookup | 90% | 8 of 9 (89%) |
| Table-based | 80% | 9 of 9 (100%) |
| Cross-period | 70% | 3 of 8 (38%) |
| Adversarial (decline correctly) | 90% | 8 of 8 (100%) |

A separate held-out set of 12 questions, written before the improvement round, was used to check that gains generalise. The final configuration passes 8 of 12 there, so the improvement seen on the 34 questions is partly specific to them. Cross-period questions remain the weak spot: the model often states both figures but omits the change, or computes the change and gets it wrong. That is the reason for the calculator and verifier levels.

## Level 2 design decisions

| Area | Choice | Reason |
|---|---|---|
| Data source | SEC XBRL company facts | Figures already tagged by concept and period, no table parsing |
| Database | SQLite | No server, read-only access, easy to inspect |
| Scope | Everything the SEC holds for the three companies, with an `in_corpus` flag | Years outside the 36 filings can still be answered, and are labelled |
| Restatements | Keep every filing's value, report restatements in the answer | The original and the restated figure can both be correct |
| Query generation | Tested templates first, model-written SQL as a guarded fallback | A template cannot return a wrong concept; the fallback covers the rest and is labelled unverified |
| Arithmetic | Always in code, never by the language model | The main Level 1 failure |
| Routing | Rules first, a constrained model backup for the question shape only | Predictable and testable; the model cannot invent a metric |

## Level 2 "done" criteria and outcome

Whole-system evaluation on fresh, hand-graded questions (strict grading), with failures reported with their causes.

| Set | Run 1 (before fixes) | Run 2 (after fixes) |
|---|---|---|
| Set 1 (30 questions, all routes) | 28 of 30 | 30 of 30 |
| Set 2, harder (30 questions: messy wording, traps, multi-step, adversarial) | 18 of 30 | 27 of 30 |

The model-written SQL fallback is correct about two times in three on fresh questions (6 of 9 held out), so it is the last route and shows its query. Run 2 scores are tuned to the questions they were fixed on, so the run 1 scores are the fair measure for new questions. Three failures remain: a SQL ranking where one company uses a different concept name, a split question whose filings half loses context, and a false premise accepted by the generator.

## Levels 3 to 5 outcome

| Level | Result |
|---|---|
| 3 | The tool-calling agent (Llama 3.1 8B) passed 4 of 16 agent-routed questions against 8 of 16 for the SQL fallback, so it stays optional. Causes: arithmetic errors, malformed tool calls, very slow calls. |
| 4 | With a calculator the same agent passed 13 of 20 (5 of 20 before). Rules plus calculator pass 19 of 20 on that set, tuned to the set. |
| 5 | A rule-based verifier corrects false premises, checks single figures and citations. On a 12-question set it raised 7 of 12 to 10 of 12. The two misses are filings explanations with unrelated figures. |

## Chat interface

A Streamlit page (`streamlit run scripts/app.py`) runs the whole system in the browser: example questions, the answer, how it was answered and its sources. Using it exposed a filings question with no year that mixed filings from different years; the router now searches the latest annual filing when no period is named (4 question check, S01 fixed, others unchanged).

## API version

The same system also runs through a hosted, OpenAI-compatible API, as separate scripts that leave the local code unchanged. All three language model jobs (answers from the filings, the SQL fallback and the agent) use gpt-oss-20b through Groq.

| Test | Local | API |
|---|---|---|
| Level 1 held-out set (12) | 8 of 12 | 11 of 12 |
| Level 2 hard set (30) | 27 of 30 | 29 of 30 |
| Set 3, agent (20) | 13 of 20 | 20 of 20 |

The local hard-set result is from the Level 2 system; the API run used the current system.

## Status

All five levels are built and evaluated, a chat interface runs on top, and the system runs either locally or through a hosted API. Remaining weaknesses are documented in `TECHNICAL_DOCUMENTATION.md`, section 33: open-ended explanations from the filings are not verified, the agent is slow, and the Level 4 and 5 sets were seen when the rules were written.

## Working principles

- Step by step: each stage is verified before the next one starts.
- Decisions are made with the trade-offs explained, not assumed.
- Scope is not simplified to look better: weak results are reported with their causes.
