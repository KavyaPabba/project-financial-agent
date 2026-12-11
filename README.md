# Financial Intelligence Agent

A question-answering system over real SEC filings that answers with numbered citations, declines when the filings do not contain the answer, and is evaluated honestly against hand-graded questions.

**Level 1 (basic RAG) is complete.** Levels 2 to 5 add a SQL tool, an agent that routes between tools, a financial calculator and a verifier agent. See `PROJECT_BRIEF.md` for the plan.

## What it does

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

## Stack

| Part | Choice |
|---|---|
| Parsing | BeautifulSoup, pandas |
| Embeddings | BAAI/bge-base-en-v1.5 (local) |
| Vector database | Qdrant (Docker) |
| Reranker | BAAI/bge-reranker-base |
| Generator | Mistral 7B via Ollama (a Llama 3.1 8B comparison is documented) |

Everything runs locally.

## Setup

Requirements: Python 3.10 or later, Docker, and [Ollama](https://ollama.com) with the `mistral` model.

```
pip install -r requirements.txt
ollama pull mistral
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

Ask a question:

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

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Parsing, chunking, embedding, retrieval, generation, pipeline and evaluation code |
| `data/filing_manifest.csv` | The 36 filings in scope (CIK, form, period, accession number) |
| `data/eval/` | Question sets, saved results and grading sheets |
| `data/probes/` | Retrieval and generation test cases from development |
| `docker-compose.yml` | Qdrant service |
| `TECHNICAL_DOCUMENTATION.md` | Full design, process and results |
| `EVALUATION.md` | First evaluation write-up |
| `PROJECT_BRIEF.md` | Plan and decisions |

## Limitations

Cross-period questions are the weak spot. The model often states both figures but not the change, or computes the change itself and gets it wrong. A few answerable questions are still not retrieved, such as a firm-wide total across three years. The test sets are small (34 and 12 questions), so all rates are indicative. Each answer takes about two minutes with a local model on a CPU-based setup.

## Data source

Filings come from SEC EDGAR, which asks automated clients to identify themselves and to stay under 10 requests per second. The download script follows both rules.
