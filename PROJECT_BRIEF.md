# Financial Intelligence Agent: Project Brief

## What this project is

A tool that answers questions about company financial filings and cites its sources. It is built with retrieval-augmented generation (RAG) and, in later levels, agentic tool use. It uses real SEC filings, not synthetic data, and treats evaluation as a core deliverable: every answer is hand-graded against the filing text and every miss is traced to a cause.

The full design and results are in `TECHNICAL_DOCUMENTATION.md`. The first evaluation write-up is in `EVALUATION.md`.

## Build plan

| Level | Content | Status |
|---|---|---|
| 1 | Basic RAG: ingest filings, chunk, embed, store in a vector database, answer with citations. No agent. | Complete |
| 2 | Add a SQL tool for structured financial data, alongside RAG. | Planned |
| 3 | Add an agent layer so the model chooses between the RAG and SQL tools per question. | Planned |
| 4 | Add a financial calculator tool (growth rates, margins, debt to equity, return on equity) so ratios and changes are computed in code, not by the language model. | Planned |
| 5 | Add a second verifier agent that independently checks the first agent's calculations and citations before the answer is shown. | Planned |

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

## Status

Level 1 is complete and frozen. The next step is Level 2, a SQL tool over structured financial data. The cross-period and firm-wide total questions, which retrieval alone does not answer reliably, are the target for Levels 2 to 4.

## Working principles

- Step by step: each stage is verified before the next one starts.
- Decisions are made with the trade-offs explained, not assumed.
- Scope is not simplified to look better: weak results are reported with their causes.
