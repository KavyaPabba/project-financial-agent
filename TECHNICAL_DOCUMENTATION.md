# Financial Intelligence Agent: Technical Documentation (Levels 1 and 2)

This document describes the system in full: what was built, why each design choice was made, how it was measured, what changed during the improvement rounds, and what the results show. Sections 1 to 16 cover Level 1 (retrieval-augmented generation over the filings). Sections 17 to 28 cover Level 2 (a structured database, a SQL tool and a router that chooses between tools). It is written for a technical reader who wants to judge both the engineering and the evaluation. Companion files are `PROJECT_BRIEF.md` (the original plan and ground rules) and `EVALUATION.md` (the first evaluation write-up).

## 1. Goal and scope

The goal is a question-answering system over real SEC filings that answers with citations, declines when the filings do not contain the answer, and can be evaluated honestly. The project is meant as a portfolio-grade piece of AI engineering, so it deliberately uses real, messy documents instead of clean synthetic data, and it treats the evaluation as a first-class deliverable, not an afterthought.

The work is organised in five levels. Level 1, documented here, is a plain retrieval-augmented generation (RAG) pipeline with no agent. Levels 2 to 5 add a SQL tool for structured data, an agent that routes between tools, a financial calculator, and a second agent that verifies the first one's calculations and citations.

Level 1 was defined as finished when a hand-graded test set meets a separate accuracy bar for each of four question categories:

| Category | Example | Bar |
|---|---|---|
| Factual lookup | "What was JPM's total assets at December 31, 2025?" | 90% |
| Table-based | "What was GE's total revenue for the first quarter of 2025?" | 80% |
| Cross-period | "How did SPG's FFO change between 2023 and 2024?" | 70% |
| Adversarial (no answer in the filings) | "What was Apple's iPhone revenue in fiscal 2024?" | 90% (correctly declining) |

Failures in the adversarial category are treated as more serious than misses elsewhere, because a confident invented answer is worse than an honest refusal.

## 2. Data

The corpus is 36 SEC filings from three companies, chosen for structural variety rather than convenience:

| Company | Type | Why it was chosen |
|---|---|---|
| JPMorgan Chase (JPM) | Bank | Different statement structure (net interest income, provisions for credit losses instead of revenue and cost of sales), very large and dense instrument tables |
| General Electric (GE) | Industrial conglomerate | Several business segments, pension liabilities, restated figures after the GE Vernova spin-off |
| Simon Property Group (SPG) | Real estate investment trust | Reports FFO (funds from operations) next to GAAP net income, a real non-GAAP versus GAAP complication |

For each company the corpus holds the 10-K and the three 10-Qs of fiscal years 2023, 2024 and 2025, which makes 12 filings per company. The exact list, with CIK numbers, filing dates and accession numbers, is in `data/filing_manifest.csv` and was cross-checked for consistency (filing cadence, no duplicate accession numbers). The filings were downloaded as raw HTML from SEC EDGAR.

## 3. System overview

```
question
  -> detect company and fiscal periods                 (query_filters.py)
  -> guard: decline if every year asked about is outside FY2023 to FY2025
  -> embed the question                                (bge-base-en-v1.5)
  -> vector search in Qdrant with metadata filters, 100 candidates
  -> cross-encoder rerank, keep the best 10 passages   (bge-reranker-base)
  -> Mistral 7B writes a cited answer                  (Ollama, temperature 0)
  -> code checks citations, refusals and numbers
  -> answer + numbered sources
```

Offline, before any question is asked, each filing goes through parsing, chunking and embedding:

```
raw HTML -> narrative sections + tables -> chunks with metadata -> vectors in Qdrant
```

The main components and where they live:

| Stage | Choice | Script |
|---|---|---|
| Parsing | BeautifulSoup and pandas, structure-aware, tables handled separately | `parse_narrative.py`, `parse_tables.py` |
| Chunking | Section-aware, sentence-aware, 500-token limit | `chunk_narrative.py`, `chunk_tables.py`, `run_chunk_corpus.py` |
| Embeddings | BAAI/bge-base-en-v1.5, 768 dimensions, local | `embed_store.py`, `embed_corpus.py` |
| Vector store | Qdrant in Docker, cosine distance, keyword payload indexes | `docker-compose.yml` |
| Retrieval | Rule-based filters, vector search, cross-encoder reranking | `query_filters.py`, `retrieval.py` |
| Generation | Mistral 7B through Ollama | `generate.py` |
| Pipeline | Retrieve step and generate step, usable together or separately | `ask.py` |
| Evaluation | Resumable runner, grading sheets | `run_eval.py`, `make_grading_sheet.py` |

All models run locally. This keeps the system free to run end to end and makes the mechanics visible, which was a deliberate learning goal. It also means all the engineering constraints described in section 10 come from working with a limited-memory single machine.

## 4. Parsing

Filings arrive as large HTML files (the JPM FY2025 10-K is about 12.9 MB). Two properties of this material drive the design. First, the front of each file is dense XBRL tagging data mixed in before the readable report, so extracting all text produces noise. Hidden elements are therefore stripped before anything else. Second, tables carry the numbers, and flattening a table into running text destroys the row and column relationships a financial question depends on. Tables are therefore extracted separately from narrative text.

**Narrative.** The parser finds headings, merges headings that wrap across several elements, drops running page headers (a heading repeated more than a threshold is a page header, not a section), and splits the text along the filing's real section boundaries. Each section keeps its company, filing type, fiscal period, section title and item number. Heading detection has per-company settings because the three companies format headings differently. The parser produced 4,057 narrative sections.

**Tables.** A table in an SEC filing is often layout, not data: of 679 table tags in one JPM filing, 409 had only two to five rows, and page numbers and the table of contents are themselves tables. Eligibility is therefore decided in two ways. For JPM, a location rule keeps tables only inside real content sections. For GE and SPG, a structural rule is used instead (at least two rows, a minimum share of numeric cells, a minimum number of non-empty cells), plus a rule that discards any table mentioning "Item" more than a few times, which catches cross-reference indexes. The location rule was kept for JPM unchanged because its output was already verified. Cleanup then removes spacer columns, columns that hold only a currency symbol, duplicated columns caused by column spans, and sparse footnote-marker columns. The parser produced 4,401 tables.

**Table context fields.** During the improvement round (section 9) each table also gained two fields taken from the raw HTML: `title_text`, the one or two text lines immediately above the table that are not part of another table (often a sentence such as "The following table presents ..."), and `unit`, the phrase "in millions", "in thousands" or "in billions" when it appears in the table or that text. Coverage is high for JPM and SPG titles and for JPM units, and lower for GE and SPG units, because those companies place the unit inside a header row that the extraction does not always read. Re-parsing all 36 filings produced exactly the same set of tables as before, which was enforced by a count check per filing.

## 5. Chunking

Chunk size is bounded by what the embedding model can read: bge-base-en-v1.5 has a hard limit of 512 tokens, so any longer chunk would be silently truncated at embedding time and part of it would become unsearchable. All chunks are therefore limited to 500 tokens, measured with the real tokenizer of the embedding model, not an approximation.

**Narrative chunks.** A section is never split across a section boundary. A section that fits in 500 tokens stays whole. A longer section is split on sentence boundaries by packing sentences greedily up to the limit, and about 15% of each chunk (its last one or two sentences) is carried into the next chunk as overlap, so a fact near a boundary is not cut off from its context. A fallback splits on words for the rare single sentence that exceeds the limit.

**Table chunks.** Each table is written as plain text, one row per line with cells separated by " | ", beginning with a label line "COMPANY | FILING TYPE | FISCAL PERIOD | SECTION". The header rows are part of every piece: a table too large for one chunk is split between rows, never inside a row, and the header rows are repeated at the top of each piece so every piece is readable alone. If the header rows alone would use more than 40% of the budget, later pieces repeat only the last header row. Light cleanup normalises numbers (for example "182447.0" becomes "182447"), removes zero-width characters, and blanks cells that hold only a currency symbol. Contents and page-number tables are written to a separate excluded file.

After the improvement round each table chunk's label also contains an "About this table:" line (the text above the table) and a "Units:" line when known, so a chunk states what it is and in which unit its numbers are expressed.

Final corpus: 17,172 chunks, of which 11,436 are narrative and 5,736 are tables. No chunk exceeds 500 tokens, and every chunk carries company, filing type, fiscal period, section, item number and content type.

## 6. Embedding and storage

Chunks are embedded with BAAI/bge-base-en-v1.5 (768 dimensions, normalised vectors) and stored in a Qdrant collection named `financial_filings` with cosine distance. The complete chunk, including its text and metadata, is stored as the point payload, so a search result is self-contained. Point identifiers are derived from the chunk identifier, so re-running the embedding step overwrites instead of duplicating. The fields `company`, `filing_type`, `fiscal_period` and `content_type` have keyword indexes so metadata filters are fast. Progress is recorded per filing, so an interrupted embedding run can be restarted and skips finished filings.

The decision to use Qdrant, rather than a simpler store, was made for realistic metadata filtering by company, filing type and period. That filtering turned out to matter a great deal, because without it a question about one company or year retrieves near-identical passages from the other companies and years.

## 7. Retrieval

Retrieval has four steps.

**Filters.** `query_filters.py` reads the question with plain rules (no model) and returns a company, a list of fiscal periods and a filing type. A year alone means that year's 10-K. A year with "Q1", "first quarter", "three months ended March", or a quarter-end date such as "as of March 31, 2025" means that quarter's 10-Q. Q4 maps to the 10-K, since no Q4 10-Q exists. Several years produce several periods, which is how cross-period questions are handled. A year outside FY2023 to FY2025 is dropped with a warning, and a FY2023 10-K still covers 2022 comparatives, so "2022 to 2023" maps to FY2023. If every year named is outside the corpus, a guard declines the question before any search runs. Rules were chosen over a model because their behaviour is deterministic and easy to debug.

**Vector search.** The question is embedded with the bge search-query prefix and Qdrant returns the 100 closest chunks inside the filters. For cross-period questions the search runs once per period and the results are interleaved, so every period is represented in the final set.

**Reranking.** A cross-encoder (BAAI/bge-reranker-base) reads the question together with each of the 100 candidates and re-scores them. This judges whether a passage answers the question, which the vector comparison cannot do, because a chunk's vector is computed without ever seeing the question. In early probes the reranker raised the share of answers found in the top five passages from 5 of 9 to 7 of 9. The best 10 passages go to the generator.

**Device choice.** The embedding model and the reranker run on the CPU on purpose. Running them on the GPU at the same time as the language model produced out-of-memory errors that silently corrupted the reranker scores and therefore the answers. The CPU path is slower and was found to be reliable.

## 8. Generation and output checks

Generation uses Mistral 7B through Ollama at temperature 0, so the same input gives the same answer, which makes grading and debugging repeatable. The context window is 8,192 tokens, enough for ten passages of up to 500 tokens plus the instructions.

The passages are shown as numbered excerpts with their source (company, filing type, period, section). The system prompt allows only facts stated in the excerpts, requires a bracketed excerpt number after every fact, requires numbers to be copied exactly with their unit and period, forbids doing arithmetic (a change between periods is reported only if an excerpt states it), asks the model to cite the right excerpt when two filings give different values for the same item (for example after a restatement), and defines one fixed refusal sentence for when the excerpts do not contain the answer. A worked example with an invented company is given as a prior exchange, because a small model follows a demonstration more reliably than a written rule.

After generation, plain code checks the result, because the model cannot be trusted to check itself:

| Check | What it does |
|---|---|
| Citation tags | Extracts the cited excerpt numbers (handles `[2]`, `[1, 5]`, `[1][3]` and `[4(b)]`), flags any tag that does not exist, and builds the source list only from valid tags |
| Refusal detection | Treats an answer as a refusal if it opens with the refusal sentence or a close paraphrase, or says it cannot find or provide the information without citing any excerpt |
| Number grounding | Flags every number in the answer that appears in none of the excerpts (years and single digits are ignored). A flagged number is either invented or computed by the model |
| Out-of-range guard | Returns a fixed message when all years asked about are outside the corpus |

The number-grounding check is useful but noisy. It correctly flagged real invented numbers, and it also flags harmless unit conversions (a figure given as "$14.643 billion" when the filing says "14,643" million).

## 9. Evaluation method

**Test set.** The main set has 34 questions drafted from verified filing text: 9 factual, 9 table-based, 8 cross-period and 8 adversarial. Adversarial questions cover a wrong company, a wrong metric, a false premise, a forecast year, a year outside the corpus and a request for live data. Every answerable question has an expected answer and the exact figure strings that should appear in a correct answer.

**Held-out set.** Because the 34 questions were studied while fixing problems, improving the system against them alone risks overfitting. A separate set of 12 fresh questions (three per category) was written before the improvement round and used to check that gains generalise.

**Grading.** Every answer is graded by hand against the filing, not against the expected answer alone. Verdicts are Correct, Partially correct, Incorrect, Correct refusal, and Should have refused, and a question passes only if it is Correct or Correct refusal. Partially correct, for example a right figure with a dropped unit or a missing requested change, counts as not passing. Each miss is given a failure reason: bad retrieval, bad chunking, bad table parsing, language model ignored good context, language model invented or miscalculated, wrong filter or guard, or other. The grading sheet also carries automatic hints (whether the expected figure appears in the answer and in the retrieved passages, ungrounded numbers, and a suggested label) so that a failure can be traced to retrieval or to generation, but the human grade decides.

**Corrections made during grading.** Two expected answers were wrong and were corrected openly: Q16 listed an average balance instead of the period-end balance the question asked for, and two questions first labelled "should have refused" were relabelled Incorrect because they were answerable and the system wrongly declined. A later check found that some adversarial rows had been graded against the wrong reference, which was corrected before any numbers were reported. Where grading decisions are borderline, the stricter reading was used.

**Reproducible runs.** The pipeline is split into a retrieve step (needs Qdrant, the embedding model and the reranker) and a generate step (needs only the language model). The evaluation runner can run them in two phases and saves the retrieved passages, so a generate run uses exactly the same evidence as a retrieve run, and a different generator can later be tested on identical passages. Progress is saved after every question, so an interrupted run resumes where it stopped.

## 10. Process and results

### 10.1 First evaluation

The first complete run of the 34 questions gave:

| Category | Passed | Rate | Bar |
|---|---|---|---|
| Factual | 5 of 9 | 56% | 90% |
| Table | 7 of 9 | 78% | 80% |
| Cross-period | 3 of 8 | 38% | 70% |
| Adversarial | 8 of 8 | 100% | 90% |

Overall 23 of 34 passed, and 15 of 26 answerable questions (58%). The system declined correctly every time it should have, but it was not accurate enough on lookups and cross-period questions. The eleven misses were traced to specific causes, and the pattern mattered more than the score:

1. A date rule was incomplete. "As of March 31, 2025" was read as the full-year 10-K, so every passage came from the wrong filing and the system answered confidently and wrongly.
2. Only the best 8 passages reached the model, and in one case the right passage ranked ninth.
3. Vocabulary mismatch: the question said "headcount" and the filing says "employees", so the passage was not retrieved and the system declined.
4. Table chunks were labelled only by section heading, so a segment table could be mistaken for a firm-wide one, and average balances could be confused with period-end balances.
5. The language model misread good evidence: it swapped years, flipped "increased" to "decreased", or turned a figure in thousands into a per-share value.

### 10.2 Engineering problems found along the way

| Problem | Effect | Fix |
|---|---|---|
| GPU memory contention between the retrieval models and the language model | Reranker scores were silently corrupted, producing wrong answers | Embedding model and reranker run on the CPU with a small batch size |
| Whole-system memory pressure while the language model, the retrieval models and Docker were all active | The machine froze during evaluation runs | Two-phase evaluation: retrieval and generation run in separate processes, and Docker is closed during generation |
| Disk space exhausted | Qdrant refused to create a collection, and a later generation run failed | Freed space and kept a safety margin before large runs |
| Zero-width characters in the SPG filings | Noise in chunk text and cells that looked empty but were not | Removed at parse and chunk time, SPG re-embedded |
| A header-heavy table chunk exceeded the token limit | Risk of silent truncation | Repeat only the last header row when headers use too much of the budget |
| Mistral ignored the no-arithmetic rule | Invented or wrong differences | A worked example in the prompt and a number-grounding check |
| Citation parser missed `[1, 5]` and later `[4(b)]` | Sources dropped from the report | Parser extended |
| Refusal detector too strict | Real refusals counted as failures to refuse | Detector widened (see section 8) |

### 10.3 Improvement round

Every change was measured on both the 34 questions and the held-out set. The changes were:

1. **Date rule.** Quarter-end dates such as "March 31, 2025", "June 30, 2024" or "September 30" now map to the matching 10-Q. December 31 still maps to the 10-K.
2. **Ten passages instead of eight.** The context window was raised to 8,192 tokens to hold them.
3. **Table titles and units in table chunks,** described in sections 4 and 5. This required re-parsing, re-chunking and re-embedding the whole corpus.
4. **Keyword (BM25) search next to vector search,** tested in two forms and then not adopted, as described below.
5. **Generator comparison:** Llama 3.1 8B against Mistral 7B on identical passages.

Retrieval quality was measured directly by checking whether the expected figure appears in the passages given to the model, across the 35 answerable questions of both sets:

| Retrieval setup | Expected figure in the passages |
|---|---|
| Original index, ten passages | 31 of 35 |
| New table text plus 30 appended keyword candidates | 30 of 35 |
| New table text plus reciprocal rank fusion of keyword and vector lists | 30 of 35 |
| **New table text, vector search and reranking only** | **32 of 35** |

The new table text helped: two questions (Q20 and H02) became retrievable and one (H07) was lost, a net gain of one. Keyword search did not help in either form. It lost two questions that were otherwise retrievable (Q17 and H06) and did not fix the headcount question it was designed for, because BM25 ranked generic employee text above the passage with the figures. Fusing the two lists at a fixed pool size gave the same result as appending, which means the harm came from the keyword candidates themselves outranking the correct passages in the reranker, not from enlarging the candidate pool. Keyword search is therefore switched off, and the code is kept behind a setting so it can be revisited.

The generator comparison used the same saved passages for both models. Both reached the same pass counts (26 of 34 and 10 of 12 under the strict grading), with a similar median time of about two minutes per question. They fail differently: Mistral computes changes and sometimes gets them wrong or picks a figure from the wrong passage, while Llama follows the no-arithmetic rule more strictly and therefore more often states both figures but omits the change the question asked for. Neither is clearly better, so Mistral stays as the default.

### 10.4 Final results

Final configuration: filters with the date fix, vector search with the new table text, reranking, ten passages, Mistral 7B, keyword search off.

| Category (34 questions) | First run | Final | Bar |
|---|---|---|---|
| Factual | 5 of 9 (56%) | 8 of 9 (89%) | 90% |
| Table | 7 of 9 (78%) | 9 of 9 (100%) | 80% |
| Cross-period | 3 of 8 (38%) | 3 of 8 (38%) | 70% |
| Adversarial | 8 of 8 (100%) | 8 of 8 (100%) | 90% |
| **Total** | **23 of 34 (68%)** | **28 of 34 (82%)** | |

Answerable questions only: 15 of 26 (58%) at the start and 20 of 26 (77%) at the end.

Held-out set (12 questions), graded with the same rules:

| Stage | Passed |
|---|---|
| Original pipeline | 9 of 12 |
| After date rule and ten passages | 10 of 12 |
| Final configuration | 8 of 12 |

The held-out result does not confirm the gain seen on the 34 questions. Three held-out answers got worse in the final run: two table questions (H04 and H05), where the right figure was retrieved but the model chose a figure from a different passage, and one comparison (H07), where the right figures were no longer among the passages. H02 was fixed. On the combined 46 questions the original and final configurations pass the same number (36). The honest reading is that the retrieval changes moved individual questions in both directions with no net gain, that the 34-question improvement is partly the effect of having studied those questions, and that retrieval is no longer the main bottleneck: the weakest part is how the generator selects and compares figures among passages that contain many similar numbers.

With 34 and 12 questions, one question moves a category by 8 to 33 percentage points, so all rates are indicative.

## 11. Limitations

Cross-period questions are the clear weak spot (3 of 8 against a bar of 70%). The two usual failures are that the model states both figures but not the change, or that it computes the change itself and gets it wrong. Retrieval still misses three answerable questions: the headcount comparison (the figures sit in a passage that is not retrieved), JPM firm-wide total assets across three years (the firm-wide balance sheet is not ranked high enough, and the table has no descriptive text above it), and a GE quarter-over-quarter revenue comparison. The table title text is the sentence above a table, which is sometimes a cross-reference or a date line, not a clean title. Unit coverage is incomplete for GE and SPG. The reranker scores are compressed near their maximum for most candidates, which makes the ranking sensitive to small changes in the candidate set. Mistral 7B sometimes drops a unit ("in thousands"), converts a unit, or picks a figure from the wrong period. The test sets are small, and the 34-question set was used to guide fixes. Each answer takes about two minutes on a CPU-based setup with a local model.

## 12. Roadmap

The limits above point to the next levels, which were part of the plan from the start. A SQL tool over structured financial data (Level 2, sections 17 to 28) addresses questions where the answer lives in a table better queried than retrieved, such as figures across several years. A calculator tool (Level 4) would compute changes and ratios in code, which addresses the arithmetic and omitted-change failures. An agent that chooses between tools (Level 3) and a verifier agent (Level 5), which checks each calculation and citation before the answer is shown, complete the plan.

## 13. Final configuration

| Setting | Value |
|---|---|
| Corpus | 36 filings (JPM, GE, SPG; 10-K and 10-Q; FY2023 to FY2025) |
| Chunks | 17,172 (11,436 narrative, 5,736 table), 500 tokens at most, 15% overlap on narrative |
| Embedding model | BAAI/bge-base-en-v1.5, 768 dimensions, CPU |
| Vector store | Qdrant in Docker, collection `financial_filings`, cosine |
| Candidates | 100 per period group |
| Reranker | BAAI/bge-reranker-base, CPU, batch size 8 |
| Passages to the generator | 10 |
| Generator | Mistral 7B (Ollama), temperature 0, context 8,192 |
| Keyword search | Off (`KEYWORD_MODE=off`) |
| Guard | Questions entirely outside FY2023 to FY2025 are declined before search |

## 14. Running the system

Start the vector database, then ask a question:

```
docker compose up -d
python3 scripts/ask.py "What was JPMorgan's total assets at December 31, 2025?"
python3 scripts/ask.py --show-chunks "..."      # also list the retrieved passages
```

Build the index from scratch:

```
export SEC_USER_AGENT="Financial-Intelligence-Agent-Project (Your Name, you@example.com)"
python3 scripts/download_filings.py             # raw filings (SEC asks clients to identify themselves)
python3 scripts/run_full_corpus.py              # parse all 36 filings
python3 scripts/reparse_tables_only.py          # tables only, with title and unit fields
python3 scripts/run_chunk_corpus.py             # chunk everything
python3 scripts/embed_corpus.py --reembed ALL   # embed into Qdrant
```

Run an evaluation in two phases, which keeps memory use low:

```
python3 scripts/run_eval.py --phase retrieve --questions data/eval/test_questions.json --out data/eval/results_x.jsonl
# close Docker, keep only Ollama running
python3 scripts/run_eval.py --phase generate --questions data/eval/test_questions.json --out data/eval/results_x.jsonl
python3 scripts/make_grading_sheet.py data/eval/results_x.jsonl data/eval/grading_x.xlsx
```

Useful options: `--only Q01 Q10` runs chosen questions, `--redo Q05` runs one again, `--model llama3.1:8b` chooses the generator in the generate phase, `--retrieved FILE` reuses saved passages, and the environment variable `KEYWORD_MODE` selects `off`, `append` or `rrf` for keyword search.

## 15. Repository layout

| Path | Contents |
|---|---|
| `data/*.htm`, `data/filing_manifest.csv` | Raw filings and the verified list of filings |
| `data/parsed/` | Narrative sections and tables as JSON, one pair per filing |
| `data/chunks/` | Chunks per filing, plus the embedding progress file |
| `data/eval/` | Question sets, saved retrieval and generation results, grading sheets |
| `data/probes/` | Retrieval probes and generation test cases used during development |
| `data/runs/pipeline_log.jsonl` | Log of every question answered through `ask.py` |
| `scripts/` | All code (see the table in section 3, plus `keyword_search.py`, `probe_retrieval.py`, `diagnose_probe.py`, `search.py` and test scripts) |
| `docker-compose.yml` | Qdrant service definition |
| `qdrant_storage/` | Stored vectors (not committed) |
| `PROJECT_BRIEF.md`, `EVALUATION.md` | The plan and the first evaluation write-up |

## 16. Level 1 summary

Level 1 is a complete, locally run RAG system over 36 real filings with metadata-filtered vector search, cross-encoder reranking, a cited generator, output checks and an honest evaluation process. Its measured strengths are lookups, table questions and declining questions it cannot answer. Its measured weakness is comparison across periods, which no retrieval change in this round fixed, and which is the motivation for the calculator and verifier levels. The documented negative results (keyword search, fusion, a second generator) are part of the finding: they show where the next gains are not.

---

# Part 2: Level 2, structured data and routing

## 17. Level 2 goal and scope

Level 1 showed that a language model reading retrieved passages is weak at questions that need several numbers from different periods, or arithmetic on them (3 of 8 cross-period questions). Level 2 answers such questions from structured data instead: figures are looked up in a database, and every calculation (change, percentage, ratio, average, count, difference, compound growth rate) is done in code, not by the language model.

Level 2 consists of four parts: a database built from the SEC's structured XBRL data, a set of fixed and tested query templates, a model-written SQL fallback with guardrails for questions the templates do not cover, and a router that decides per question whether to use a template, the SQL fallback, the Level 1 RAG pipeline, a combination, or a decline.

The definition of done is an evaluation of the whole system on fresh, hand-graded questions that mix all routes, reported honestly, including the failures. The goal is also a property, not only a score: when the system cannot answer correctly it should say so or fail visibly, and a confident wrong number is the worst outcome.

## 18. Structured data

### 18.1 Source

The structured data is the SEC's XBRL "company facts" API (`data.sec.gov/api/xbrl/companyfacts`), one JSON file per company (JPM about 8.2 MB, GE 6.2 MB, SPG 3.3 MB). It holds every value the company has tagged in its filings, with the period, the unit and the accession number of the filing that reported it. It was chosen over parsing the statement tables again because the figures are already tagged by concept and period, which removes the unit and label ambiguity that hurt Level 1.

### 18.2 Database

The files are loaded into SQLite (`data/structured/financials.db`, built by `scripts/build_xbrl_db.py`, 118,657 facts). SQLite was chosen because it needs no server, is read-only friendly and is easy to inspect.

| Table or view | Contents |
|---|---|
| `companies` | The three tickers and their CIK numbers |
| `filings` | One row per filing: accession, form, fiscal year and period, filing date, and `in_corpus` (true for the 36 filings that the RAG side searches) |
| `concepts` | XBRL concept names with labels and descriptions |
| `facts` | Ticker, taxonomy, concept, unit, period start and end, `period_type`, value, accession, frame |
| `latest_facts`, `original_facts` | Views: for each ticker, concept, unit and period, the value from the most recent filing, and the value from the first filing that reported it |

Design decisions:

- **Scope.** The database keeps everything the SEC has for these companies (JPM goes back to 2007), not only fiscal years 2023 to 2025. The `in_corpus` flag marks which filings the document search covers. This lets a question about a year outside the filings be answered from the database, with a note saying so.
- **Restatements.** Every filing's value is kept. Views choose the latest and the original value, and answers mention a restatement when the two differ (for example GE's 2023 revenue, first reported as $67,954 million and later restated to $35,348 million after the GE Vernova spin-off).
- **Period type.** The fiscal year and fiscal period fields in XBRL describe the filing, not the period of the value. A value's `period_type` is therefore derived from its start and end dates (instant, annual, quarter, ytd6, ytd9, other), and queries never filter on the filing's fiscal fields.
- **Forms.** The views are restricted to 10-K, 10-K/A, 10-Q and 10-Q/A. A proxy statement (DEF 14A) also reports net income, rounded, and had overwritten the exact value in an early version.

### 18.3 Validation

`scripts/check_xbrl_db.py` runs 17 checks against figures known from the filings (JPM net income $57,048 million for 2025 and $14,643 million for Q1 2025, total assets for three year-ends, EPS, GE revenue and the restated 2023 value, Simon's net income to common, the count of 36 in-corpus filings, and that no non-statement form enters the views). All 17 pass.

### 18.4 What the structured data cannot hold

The company facts API contains consolidated, non-dimensional values for standard concepts. It has no segment revenue, no FFO and no operating statistics (property counts, occupancy, headcount, backlog, regulatory capital ratios). Those questions stay with the RAG pipeline.

## 19. Query templates

`scripts/structured_tools.py` holds fixed queries for the common question shapes. A model-written query can run without error and still return the wrong number (wrong concept, wrong period, annual mixed with quarterly), so the model's job is only to choose a shape and fill in a company, a metric and a period.

**Metric dictionary.** 15 everyday metrics (revenue, net income, net income to common, diluted and basic EPS, total assets, liabilities, stockholders' equity, deposits, operating cash flow, noninterest income and expense, net interest income, provision for credit losses, income tax expense) are mapped to the XBRL concept each company actually uses. Where companies differ the answer says so: Simon does not tag a plain net income, so the template uses `ProfitLoss` (consolidated, including noncontrolling interests) and says so; deposits exist for JPM only, and asking for GE's deposits returns "GE does not report total deposits as a tagged figure" rather than a guess.

**Templates.**

| Shape | Function | Example |
|---|---|---|
| value, series | `get_metric`, `metric_series` | Net income in each of the first three quarters of 2024 |
| change | `metric_change` | Total assets from 2023 to 2025: difference and percent |
| compare, rank | `compare_companies`, `rank_companies` | Which company had the largest total assets |
| difference | `company_difference` | How much higher was JPM's net income than GE's |
| combined | `combined_total` | Combined revenue of the three companies |
| ratio | `metric_ratio` | Net income as a percentage of total assets |
| average | `metric_average` | Average annual net income over three years |
| count | `count_periods_above` | In how many years did revenue exceed $40 billion |
| best period | `best_period` | Which year had the highest diluted EPS |
| growth rate | `metric_cagr` | Compound annual growth rate between two years |
| fourth quarter | `derived_fourth_quarter` | Full year minus the nine months ended September 30 |

Rules common to all templates: arithmetic uses `Decimal` in code; every result carries its source (concept, accession number, form, filing date and whether the filing is one of the 36 searched by RAG); a restated figure is flagged; a value that does not exist returns an explicit message. The fourth quarter is derived only for dollar amounts and is labelled "Derived, not reported as a standalone figure" with the full-year and nine-month sources, because no 10-Q covers it and per-share amounts do not add up across periods.

## 20. Model-written SQL fallback

For questions that no template covers, `scripts/sql_agent.py` asks a local model to write one SQLite query.

**Guardrails.**

| Guardrail | How |
|---|---|
| Read-only | The database is opened in read-only mode |
| Allowlist | A SQLite authorizer permits only SELECT on `latest_facts`, `original_facts`, `concepts`, `filings`, `companies` and a short list of functions |
| Single statement | One SELECT only; comments, semicolons and write or administration keywords are rejected |
| Time and size | 5 second limit through a progress handler, 200 rows at most |
| Concept candidates | The prompt includes the 12 concepts most similar to the question, from labels and the metric dictionary |
| Semantic validators | Reject queries that filter on the filing's fiscal fields, omit `period_type`, filter on period start, count distinct accessions, compare dollar amounts to small numbers, scale by 1e6 oddly, answer a percentage question without a factor of 100, or use concept names or tickers that do not exist |
| Result validators | Reject results that are all NULL, have a NULL column or have two identical columns; an empty result is reported as "no rows", not as an answer |
| Repair loop | A rejected or failing query is sent back to the model with the reason, up to 3 attempts; the model may also reply `NO_SQL` with a reason |

**Choosing the model and measuring the fallback.** The first question set (S01 to S10 answerable, S11 to S14 should decline) was run with different models and prompts. The generated queries were read, because the automatic number check produced false positives (a duplicate column, a right answer for the wrong reason, a lucky match).

| Version | Answerable questions truly correct |
|---|---|
| Mistral 7B, first prompt | 2 of 10 |
| Llama 3.1 8B, first prompt | 5 of 10 |
| Llama 3.1 8B, schema rules added | 6 of 10 |
| Llama 3.1 8B, schema rules and validators | 8 of 10 |
| Same configuration on 12 new held-out questions | 6 of 9, declines 3 of 3 |

Llama 3.1 8B was chosen as the default. The first-set improvement is partly the effect of writing the rules after seeing those failures, so the held-out result is the fair measure: about two answers in three are correct. The held-out failures were a per-share value divided by 1e6, a ranking that did not name the company, and an inverted ratio (303.7% instead of 32.93%). The validators turn many wrong answers into safe failures but handle arithmetic details poorly. The conclusion was to stop tuning the fallback and to make it the last route, always shown with its query and a warning that it has not been verified.

## 21. The router

`scripts/router.py` reads a question and chooses a route.

```
question
  -> forecast request, other company, unknown company  -> decline
  -> wording the database cannot hold (segments, FFO, headcount, occupancy, risks ...)
       -> one filings-only figure next to database figures  -> split
       -> otherwise                                          -> RAG
  -> rules read company, metric, periods and shape
       -> shape unclear but the rest found: model chooses a shape from a fixed list
  -> complete plan                                           -> template
  -> a calculation outside the templates                     -> SQL fallback (query shown, warning)
  -> anything else (no period, no metric, descriptive)       -> RAG
```

**Extraction: rules first, model as backup.** Plain rules read company names, metric aliases (longest phrase first, plural-tolerant), years, quarters, year-to-date wording and the question shape. If the rules find company, metric and period but not the shape, Llama returns a shape from a fixed list; every value it returns is checked against the dictionary, and company and periods always come from the question text. The model cannot invent a metric. This choice favours predictability and testability over coverage of unusual wording.

**Guards and special cases.**

- Another company is named (a blocklist, and a possessive proper noun such as "Truist's" when no known company is named): decline. GE Vernova and GE HealthCare are on the blocklist so that "GE" is not read into them.
- A request for a prediction ("Will JPMorgan raise its dividend") is declined, because the filings report history.
- Years outside FY2023 to FY2025 are answered from the database when a template can, with a note that the figure comes from the structured data and not from the 36 filings. The RAG side keeps its own out-of-range refusal.
- A three-month Q4 figure is derived for a single dollar amount and refused otherwise.
- A mixed question (for example "CET1 ratio, total assets and net income at the end of 2025") is split into one sub-question per figure when exactly one figure needs the filings and every other is a database metric; each part is answered by its own route and labelled.
- A question with no company, no metric or no period goes to RAG instead of a guess.

The rules were designed from general question shapes and checked against the earlier Level 1 and SQL question sets, which led to a few adjustments (for example, a bare "how many" no longer counts as a calculation, so that property-count questions stay with RAG). They were not tuned on Set 1 or Set 2 before the first run of each. Fixes made afterwards are reported as such (section 23).

## 22. Level 2 evaluation method

Two question sets were written for the whole system, each with 30 questions and expected answers computed from the database or checked in the filings.

- **Set 1** (`level2_questions.json`): 16 template questions, 4 for the SQL fallback, 6 for RAG (including one mixed question) and 4 that should decline.
- **Set 2, the harder set** (`level2_hard_questions.json`): messy wording and typos (6), traps that produce a confident wrong number if routed badly (8), multi-step questions (6), filings-only questions (6) and adversarial questions (4).

Grading is strict as in Level 1: only Correct and Correct refusal pass; an answer that misses one part is Partially correct; a confident wrong number is Incorrect. The runner (`run_level2_eval.py`) works in two phases (retrieval needs Docker, answering needs Ollama) and gives automatic labels as hints only; the final grade is by hand. For each set, run 1 is the system as built before the set was seen, and run 2 is after the router-level failures from run 1 were fixed. Run 1 is the fair measure; run 2 shows whether the fixes work.

## 23. Level 2 results

### 23.1 Set 1

| Expected route | Run 1 | Run 2 |
|---|---|---|
| Template (16) | 16 of 16 | 16 of 16 |
| SQL fallback (4) | 3 of 4 | 4 of 4 |
| RAG (6) | 5 of 6 | 6 of 6 |
| Decline (4) | 4 of 4 | 4 of 4 |
| **Total** | **28 of 30** | **30 of 30** |

The question types that Level 1 handled worst (changes across periods, percentages, ratios, counts, rankings) are all answered correctly by templates. The two run 1 misses were router problems. "Noninterest expenses" (plural) was not recognised, so the question went to RAG, which answered it correctly anyway. "How much higher was A's net income than B's" returned both values without the difference. A mixed question (CET1 ratio and total assets) went to RAG, which found the first figure and missed the second. These were fixed by plural-tolerant matching, a difference template and the question split.

### 23.2 Set 2 (harder)

| Group | Run 1 | Run 2 |
|---|---|---|
| Messy wording (6) | 4 | 6 |
| Traps (8) | 6 | 8 |
| Multi-step (6) | 3 | 5 |
| Filings-only (6) | 4 | 5 |
| Adversarial (4) | 1 | 3 |
| **Total (30)** | **18 (60%)** | **27 (90%)** |

Run 1 exposed these problems, all at router level: "GE Vernova" was read as GE and answered with GE's revenue, a confident wrong number; "compound annual growth rate" was answered as plain growth; "every year" compared only the endpoints; "NI" and "bring in" were not recognised; a forecast question went to RAG, which discussed trends; Q4 questions went to RAG, which returned a continuing-operations figure or a figure in the wrong unit; a company outside the blocklist (Truist) reached RAG with no company filter; and a SQL answer showed raw numbers without units. Run 2 fixed them with the guards, the CAGR and yearly-change templates, the derived Q4, the forecast decline, the split extended to three parts, a NULL check in the SQL validators and unit formatting.

The run 2 score is not an estimate for new questions. The fixes were made after seeing these failures, and two of them ("NI", "bring in") are partly specific to these questions. The result shows that the failure types are understood and fixable. The 60% from run 1 is the better indication of how a router written in advance behaves on varied wording.

### 23.3 Remaining failures

| Question | What happened | Cause |
|---|---|---|
| Highest net income as a percent of total assets (X17) | The SQL fallback could not find Simon's net income (Simon tags `ProfitLoss`), so it returned no rows | The fallback guesses concept names; a ranking-by-ratio template would solve it |
| Simon's ending occupancy and total revenue (X25) | The split worked, but the filings half lost the phrase "U.S. Malls and Premium Outlets" and RAG did not find the figure | Splitting removes context that the filings search relies on |
| Why did GE's revenue decline in 2025 (X27) | The answer accepted a false premise (revenue rose from $38.7 billion to $45.9 billion) | The generator does not check the premise; this needs the Level 5 verifier |

### 23.4 Reading the results

The Level 1 and Level 2 numbers are not directly comparable: the sets differ, and Set 1 was written for the new routes. What the comparison does show is a change in kind. Level 1's misses on cross-period questions were wrong or incomplete arithmetic by a language model. In Level 2 every number from a template is computed in code and traceable to a filing, the hard-set failures were almost all about routing and wording, and the fallback and the RAG side mostly fail visibly (no rows, a refusal, a labelled unverified query), although RAG did return wrong figures for Q4 questions in run 1. The confident-wrong-number failures that remained after run 1 were found by the hard set and fixed.

## 24. Limitations of Level 2

- The database holds consolidated, non-dimensional standard concepts only. It cannot answer segment, FFO, headcount or occupancy questions, which fall back to RAG and inherit Level 1's behaviour, including false premises and long answer times.
- The metric dictionary has 15 metrics. A question about any other metric works only through the SQL fallback, which is correct about two times in three.
- The router relies on rules. Unusual wording, typos inside metric names and companies outside the blocklist can be misrouted. The unknown-company guard catches possessives ("Truist's") but not every phrasing.
- Splitting mixed questions removes context from the filings half.
- Ranking by a ratio across companies, a sum over periods and other derived shapes still go to the SQL fallback.
- Both question sets are small (30 each) and were written by the developer, so all rates are indicative. Run 2 results on the hard set are tuned to those questions.
- A Q4 figure is derived by subtraction; a later restatement could make the full-year and nine-month figures inconsistent. The answer shows both sources.

## 25. Tests

| Script | Checks | Covers |
|---|---|---|
| `check_xbrl_db.py` | 17 | Database values against known filing figures |
| `test_structured_tools.py` | 38 | Template values, restatement notes, errors, periods |
| `test_sql_guardrails.py` | 53 | Blocked dangerous SQL, valid queries, time limit, semantic validators, repair loop with a stand-in model |
| `test_router.py` | 84 | Routing and plans for about 40 questions, answers computed from the database, guards, derived Q4, CAGR, yearly changes, splits, model-backup safety, SQL formatting |

None of these tests needs the language model, Qdrant or Docker: the model, the SQL fallback and RAG are replaced by stand-ins, and the templates run against the real database.

## 26. Running Level 2

```
export SEC_USER_AGENT="Financial-Intelligence-Agent-Project (Your Name, you@example.com)"
python3 scripts/download_xbrl.py                 # three company-facts files into data/xbrl/
python3 scripts/build_xbrl_db.py                 # builds data/structured/financials.db
python3 scripts/check_xbrl_db.py                 # 17 checks against known figures
python3 scripts/router.py "How did GE's total revenue change from 2024 to 2025?"
python3 scripts/router.py --route-only "..."     # show the routing decision and plan only
python3 scripts/router.py                        # interactive
```

The router starts Qdrant and Ollama only when a question needs RAG, the SQL fallback or the model backup. The test scripts can be run directly (`python3 scripts/test_router.py`).

Evaluate the whole system in two phases, as in Level 1:

```
python3 scripts/run_level2_eval.py --phase prepare --questions data/eval/level2_hard_questions.json --out data/eval/level2_hard_results.jsonl
# close Docker, keep Ollama running
python3 scripts/run_level2_eval.py --phase finish --questions data/eval/level2_hard_questions.json --out data/eval/level2_hard_results.jsonl
python3 scripts/run_level2_eval.py --sheet data/eval/level2_hard_grading.xlsx --questions data/eval/level2_hard_questions.json --out data/eval/level2_hard_results.jsonl
```

`--redo X02 X05` runs chosen questions again. The environment variable `FINANCIALS_DB_PATH` points the code at a database in another location.

## 27. Level 2 repository layout

| Path | Contents |
|---|---|
| `scripts/download_xbrl.py`, `build_xbrl_db.py`, `inspect_xbrl.py`, `check_xbrl_db.py` | Get, build, inspect and verify the database |
| `scripts/structured_tools.py` | Metric dictionary and query templates |
| `scripts/sql_agent.py` | Model-written SQL with guardrails |
| `scripts/router.py` | Routing, plans, rendering and the command-line tool |
| `scripts/run_sql_eval.py`, `run_level2_eval.py` | Evaluation runners for the fallback alone and for the whole system |
| `scripts/test_structured_tools.py`, `test_sql_guardrails.py`, `test_router.py` | Tests |
| `data/eval/sql_*.json*` | SQL fallback question sets and results (first and held-out) |
| `data/eval/level2_*` | Whole-system question sets, saved results (run 1 and run 2) and grading sheets |
| `data/xbrl/`, `data/structured/` | Downloaded XBRL files and the SQLite database (not committed; rebuilt with the scripts) |

## 28. Summary (Levels 1 and 2)

Level 1 is a locally run RAG system over 36 real filings that answers lookups and table questions well and declines what it cannot answer, but is weak at comparing figures across periods. Level 2 adds a SQLite database of the SEC's structured data, 13 question shapes with deterministic query templates in which all arithmetic is done in code, a guarded model-written SQL fallback that is correct about two times in three and is labelled as unverified, and a rule-based router with a constrained model backup that sends each question to the right route, splits mixed questions and declines what it should. On 60 hand-graded questions the system passes 28 of 30 (30 of 30 after fixes) on the first set and 18 of 30 (27 of 30 after fixes) on the harder set. The three remaining failures are a SQL fallback that guesses concept names, a split that loses context, and a generator that accepts a false premise. The last needs the Level 5 verifier, and the first two are candidates for further templates and a smarter split. The measured result is less a single accuracy number than a change in how the system fails: arithmetic is now exact and traceable, and the failures that remain are visible ones.


# Part 3: Levels 3, 4 and 5, agent, calculator and verifier

## 29. Goal and approach

Level 2 left three visible weaknesses: questions that needed a calculation no template covered went to a model-written SQL query that was correct about two times in three, cross-period and cross-company arithmetic was limited to the templates, and false premises were accepted by the answer generator. Part 3 addresses them in order. Level 3 tests whether a tool-calling language model can handle the questions the rules cannot. Level 4 moves every calculation into exact code. Level 5 adds checks that run around each answer.

All three levels were evaluated with the same method as before: fresh questions, strict hand grading (only Correct or Correct refusal passes), a run before and a run after each change, and failures reported with their causes.

## 30. Level 3: the tool-calling agent

`agent.py` gives a local model (Llama 3.1 8B through Ollama) a set of tools and lets it choose which to call, up to six calls per question. The tools wrap the Level 2 functions: `get_metric`, `metric_series`, `metric_change`, `metric_ratio`, `compare_companies`, `search_filings` (the RAG pipeline) and `sql_query` (the guarded SQL fallback). The loop stops on a repeated failing call, treats a raw JSON final answer as unfinished, and checks that every number in the final answer appears in a tool result. When the agent does not finish, the router falls back to the route it would have used without the agent.

The router hands a question to the agent only when it would otherwise use the SQL fallback, or when it found a company, metric and period but no complete plan. The agent is off by default and is switched on with `--agent`.

### 30.1 Result

The set has 20 questions (A01 to A20). Sixteen of them were routed to the agent. A first run exposed a bug in the tool layer (list arguments sent as text) and was used for diagnosis only, not graded.

| Version | Passed |
|---|---|
| Level 2 baseline (SQL fallback) on the 16 agent-routed questions | 8 of 16 |
| Level 3 agent on the same 16 | 4 of 16 |
| Level 3 agent on all 20 | 5 of 20 |

The agent did worse than the baseline. The causes were specific: the 8B model did arithmetic and comparisons itself and often got them wrong, it sent malformed tool arguments, individual calls took from one to thirty minutes on a local CPU setup, and many answers were hard to read because they carried queries and boilerplate. The decision was not to tune the agent further but to remove the part it was worst at, which is arithmetic. That is Level 4.

## 31. Level 4: the calculator

`calculator.py` does exact decimal arithmetic for addition, averages, differences, percent change, ratio as a percent, multiples, shares of a total, compound annual growth rate, counts above a threshold or another series, and ranking. Every result carries its formula and unit.

`derived.py` builds on it for calculations over several companies or periods: totals, averages across companies, a company's share of a combined total, multiples of an earlier period, ranking companies by change (dollars or percent), counting companies whose figure rose or fell, ratios across companies or years, and counting the periods in which one metric exceeded another.

Four named ratios are defined in `structured_tools.RATIOS` with their formula and a note: net margin (net income over revenue), return on equity (net income over year-end equity), return on assets (net income over year-end assets) and debt to equity (total liabilities over equity, shown as a multiple). Two metrics were added (dividends per share, and research and development for GE), giving 17.

The router has new question shapes for these (sum, average across companies, share, multiple, rank by change, count of companies, ratio table, count of periods exceeding), and a guard that declines or hands over questions needing a calculation with no template (median, standard deviation, variance, correlation, weighted averages and similar). The calculator is also available to the agent as a `calculate` tool that takes numbers directly.

### 31.1 Results

| Version | Passed (Set 3, 20 questions) |
|---|---|
| Level 3 agent, no calculator | 5 of 20 |
| Level 3 agent with the `calculate` tool | 13 of 20 |
| Level 4 rules and calculator | 19 of 20 |

For the agent with the calculator, 3 of the 13 passes came from the router's fallback after the agent failed to finish, and one (A20) came from the Level 5 verifier. The agent itself finished and was correct on 9. Remaining agent failures: a tool name passed into `calculate` instead of numbers (A04, A13), a question that should have been refused (A19), and run times from 40 seconds to 45 minutes per question. The "ungrounded numbers" warning also fires on correct answers when numbers pass through the calculator, so it is noisy.

The rules and calculator pass 19 of 20 (18 Correct and 1 Correct refusal). The rules were written after the 20 questions were seen, so this score is tuned and is not a measure of performance on new questions. As a regression check, only 5 of 132 routes from the earlier sets changed (from SQL fallback to a template) and the new answers are correct.

## 32. Level 5: the verifier

`verifier.py` is rule-based, with no model, so it is fast and repeatable. It runs inside `router.answer` and does three checks.

1. Premise check, before answering. A question that asks "why" and assumes a direction (fell, rose, grew, declined and similar) for one company, one metric and one period is compared with the database. If the direction is wrong, the question is answered with the correct change and both values, and the filings search is not used.
2. Figure check, after answering. For a question about a single value, a figure in a model-written answer (SQL fallback, agent or filings search) is compared with the database value, in millions or billions. A mismatch adds a visible correction.
3. Citation check. Every `[n]` tag in a filings answer must match a source that was retrieved.

Template answers are not re-checked: they are computed from the database by the calculator and carry their own sources. The check can be turned off for evaluation (`--verify off`).

### 32.1 Results

The Level 5 set has 12 questions: 7 with a false premise, 2 with a true premise, and 3 ordinary or declined.

| Run | Passed |
|---|---|
| Verifier off (Level 4 behaviour) | 7 of 12 |
| Verifier on | 10 of 12 |

All 7 false-premise questions are corrected with the verifier on. Three of them (V02, V04 and V06) were answered with an invented explanation without it. The two misses are the true-premise questions V08 and V09, where the filings search wrote explanations containing unrelated figures (for example "$4.5 billion" for JPMorgan's 2025 net income, which was $57,048 million). The figure check does not apply to open "why" answers, so the verifier does not catch them. The false-premise questions were written after the verifier was built, so the 7 of 7 reflects design for those cases. The previous failures X27 (Level 2 hard set) and A20 (Set 3) are both now handled.

### 32.2 Filings questions with no period (found through the chat interface)

Trying the interface exposed a fault the question sets had not: asked "What are the main business segments of GE?", the filings search mixed filings from different years and answered with segments from the FY2023 filing (Power, Renewable Energy) next to Aerospace, which became the company itself after the GE Vernova separation in April 2024. The current filing says GE Aerospace has two segments, Commercial Engines & Services and Defense & Propulsion Technologies. The cause was that a question naming no year searched all 36 filings.

The fix is in the router, and Level 1's retrieval code is unchanged. `default_to_latest` checks a filings question that names no year, quarter or filing type and does not ask about change over time (words such as over time, change, compare, since). For those, it adds "in FY2025" to the text sent to the search, which the existing period filter then reads, so only the latest annual filing is searched. The answer carries a note saying so. Setting `RAG_SCOPE=all` restores the earlier behaviour for evaluation.

| Question | Before | After |
|---|---|---|
| S01 GE segments, no year | Incorrect | Correct |
| S02 GE segments, other wording | Correct | Correct |
| S03 JPMorgan segments, no year | Correct | Correct |
| S04 GE segments in 2023 (control) | Correct | Correct |

Four questions is too few to give a rate, and S01 is the question that revealed the fault, so the result shows the fix works on that case and leaves year-specific questions unchanged. It does not help V08 and V09, which already name a year.

## 33. Limitations of Levels 3 to 5

- Questions that name a year but ask for an explanation (V08, V09) can still produce unrelated figures from the filings search; the scope fix does not address them.
- The 8B agent is slow and unreliable even with a calculator, so it is optional and not part of the default path.
- The rule-based router and verifier cover the 17 metrics and the question shapes listed above. Questions outside them go to the filings search, whose long explanations are not verified.
- The verifier checks direction and single figures. It does not check the reasoning or every number inside a long filings answer (V08, V09).
- Median, standard deviation and similar statistics are declined or sent to the unverified SQL fallback.
- Question sets are small (20, 20 and 12 questions), and the Level 4 and 5 sets were seen when the rules were written, so those scores are indicative.

## 34. Tests

| Script | Checks | Covers |
|---|---|---|
| `test_calculator.py` | 30 | Exact arithmetic, every operation, errors |
| `test_structured_tools.py` | 38 | Templates, restatements, periods |
| `test_sql_guardrails.py` | 53 | SQL safety and repair loop |
| `test_router.py` | 116 | Routing, plans, derived shapes, named ratios, guards, answers |
| `test_agent.py` | 59 | Tools including `calculate`, parsing, grounding, loop, handoff |
| `test_verifier.py` | 19 | Premise, figure and citation checks, hook in the router |
| `check_xbrl_db.py` | 17 | Database against known figures |
| `test_api_version.py` | 38 | API client, model switch, error handling, local scripts unchanged (Part 4) |

None needs Docker or a language model.

## 35. Running Levels 3 to 5

```
python3 scripts/router.py "Which company had the highest net income as a percentage of total assets in 2024?"
python3 scripts/router.py --agent "..."                  # let the agent take questions the rules cannot finish
python3 scripts/verifier.py "Why did Simon Property Group's net income fall in 2025?"
python3 scripts/run_level2_eval.py --phase live --agent off --verify on --questions data/eval/level5_questions.json --out data/eval/level5_results_on.jsonl
python3 scripts/run_level2_eval.py --phase live --agent all --questions data/eval/level3_questions.json --out data/eval/level4_results_agent_calc.jsonl
```

`--agent all` sends every answerable question to the agent, for evaluation only. `--verify off` gives the Level 4 behaviour.

## 36. Repository layout (Part 3)

| Path | Contents |
|---|---|
| `scripts/agent.py` | Tool-calling agent and its tools |
| `scripts/calculator.py`, `derived.py` | Exact arithmetic and derived calculations |
| `scripts/verifier.py` | Premise, figure and citation checks |
| `scripts/app.py`, `.streamlit/config.toml` | Chat interface and its settings (file watcher off) |
| `scripts/test_calculator.py`, `test_agent.py`, `test_verifier.py` | Tests |
| `data/eval/level3_*` | Set 3 questions, baseline and agent results and grading sheets |
| `data/eval/level4_*` | Rules and agent-with-calculator results and grading sheets |
| `data/eval/level5_*` | Level 5 questions, results with the verifier off and on, grading sheets |
| `scripts/llm_api.py`, `api_mode.py`, `api_run_eval.py`, `api_run_level1.py`, `api_app.py`, `test_api_version.py` | API version (Part 4) |
| `data/eval/api_oss_*` | API version results and grading sheets |

## 37. Chat interface

`scripts/app.py` is a Streamlit page over `router.answer`. It adds no logic: it passes the question to the same function the command line uses and shows the answer, a label for the route taken (with premise corrections labelled separately), the routing reason and the sources. Dollar signs are escaped so amounts are not read as formulas. It shows whether Qdrant and Ollama are running, turns a stopped service into a plain message, and keeps the agent behind a switch that is off by default. It was checked with Streamlit's built-in app test runner against a lookup, a calculation, a false premise and a refusal, and then by hand on the filings search, which is how the missing-period fault in section 32.2 was found. Start it with `streamlit run scripts/app.py`.

## 38. Summary (Levels 1 to 5)

The system answers questions about three companies from 36 filings and the SEC's structured data. Facts and arithmetic come from the database and exact code, descriptive questions come from retrieval over the filings, and a verifier checks premises, single figures and citations. The measured story is a chain of honest comparisons. A model-driven agent was worse than a plain SQL fallback (4 of 16 against 8 of 16). Giving the arithmetic to code lifted the same agent to 13 of 20, and answering with rules and the calculator reaches 19 of 20, though that score is tuned to the set. The verifier raised the false-premise set from 7 of 12 to 10 of 12. A chat interface (Streamlit) puts the whole system in a browser with example questions, a label for how each answer was produced, and its sources. Using it found one more fault, a filings question with no year that mixed filings from different years, which was fixed in the router. What remains weak is open-ended explanation from the filings, where a local 7B model sometimes writes unrelated figures, and that part is reported rather than hidden. The same system also runs through a hosted API (Part 4): with gpt-oss-20b it passed 11 of 12, 29 of 30 and 20 of 20 on the three repeated evaluations, against 8 of 12, 27 of 30 and 13 of 20 locally.

# Part 4: The API version

## 39. Design

Every language model call in the system can run through a hosted, OpenAI-compatible chat completions API instead of local Ollama. The API version is built as separate scripts. The local scripts are unchanged and remain the reference implementation, so all results in Parts 1 to 3 can be reproduced exactly.

| File | Role |
|---|---|
| `scripts/llm_api.py` | API client: converts messages between the Ollama and OpenAI formats (tool calls, call ids, arguments), keeps the first tool call of a response, retries rate limits and server errors after the wait the server asks for, and separates service errors from model errors |
| `scripts/api_mode.py` | Switches the model calls to the API for the current process only, by replacing `generate.call_ollama`, `agent.call_model` and `ask.preflight` in memory and wrapping `agent.run_agent` |
| `scripts/api_run_eval.py` | The Level 2 to 5 evaluation runner (`run_level2_eval.py`) with the API models; records the models used with each result |
| `scripts/api_run_level1.py` | The Level 1 evaluation runner (`run_eval.py`) with the API models |
| `scripts/api_app.py` | The chat interface (`app.py`) with the API models |
| `scripts/test_api_version.py` | Offline tests for the client and the switch, including a check that no local script is changed |

Configuration:

| Job | Local version | API version |
|---|---|---|
| Answers from the filings | Mistral 7B (Ollama) | gpt-oss-20b (Groq) |
| SQL fallback and router backup | Llama 3.1 8B (Ollama) | gpt-oss-20b (Groq) |
| Tool-calling agent | Llama 3.1 8B (Ollama) | gpt-oss-20b (Groq) |

Retrieval (Qdrant, the embedding model and the reranker), the database, the templates, the calculator, the verifier and the router rules are the same in both versions.

The provider and models are set by environment variables: `GROQ_API_KEY` (or `API_KEY`), `API_BASE_URL`, `API_ANSWER_MODEL`, `API_SQL_MODEL`, `API_AGENT_MODEL` and `API_MAX_TOKENS` (default 2,048, which leaves room for the model's reasoning as well as the answer). Any OpenAI-compatible provider works by changing the address, the key and the model names. The key is read from the environment only and is never written to a file.

Error handling distinguishes two cases:

- **Service errors** (rejected key, request limits, network or certificate problems) stop the run. Results saved so far are kept, and the same command continues from the next question. The system never falls back to a local model.
- **Model errors** (a tool call the provider rejects as malformed or not matching the tool's definition) end the agent's attempt at that question. The router then answers it, exactly as when the local agent does not finish.

## 40. Results

The three evaluations were repeated with the API version and graded with the same strict rules.

| Test | What it measures | Local | API |
|---|---|---|---|
| Level 1 held-out set (12) | Answers written from the filings, from identical saved passages | 8 of 12 | 11 of 12 |
| Level 2 hard set (30) | The whole system, end to end | 27 of 30 | 29 of 30 |
| Set 3 (20) | The tool-calling agent, with the calculator and verifier | 13 of 20 | 20 of 20 |

The held-out comparison reuses the passages of the local final run (`heldout_results_v3nokw_retrieved.jsonl`), so only the model that writes the answer differs. The local hard-set result is from the Level 2 system; the API run used the current system, with the Level 4 rules, the verifier and the latest-filing default.

How the agent-set passes were reached:

| | Local | API |
|---|---|---|
| Answered correctly by the agent | 9 | 11 |
| Answered by the router after the agent did not finish | 3 | 8 |
| Answered by the verifier (A20) | 1 | 1 |
| Total | 13 of 20 | 20 of 20 |

Differences by question:

- Held-out: the API version answered H04, H05 and H09 correctly. Both versions miss H07.
- Hard set: the API version answered X17 and X27 correctly. Both versions miss X25.
- Set 3: the API version answered A03, A04, A05, A13, A17, A18 and A19 correctly. A19, a question about a figure the filings do not report, is now declined correctly.

## 41. Observations

- The provider checks every tool call against the tool's definition before it reaches the tool. Locally, a call with wrong arguments reaches the tool, which returns an error the agent can correct on its next step; through the API the call is rejected and the agent's attempt ends. This happened on five agent questions (A01, A12, A13, A14, A15), all of which the router then answered correctly. It explains why the router answered more agent-set questions in the API version.
- Most hard-set questions (18 of 30) are answered by templates and the calculator, with no model, and give identical answers in both versions. The versions differ only on questions that need a model: answers from the filings, the SQL fallback and the agent.
- In the chat interface, "What are the main segments of Simon Property Group?" retrieved the right passage (the segments note, which reports one reportable segment combining malls, Premium Outlets, The Mills and international operations), but gpt-oss-20b answered with the refusal sentence instead of explaining that there is one segment.
- All three question sets were used earlier in the project, so the scores are indicative of the difference between the two versions rather than of performance on new questions.

## 42. Running the API version

```
read -s GROQ_API_KEY; export GROQ_API_KEY
docker compose up -d
python3 scripts/llm_api.py                     # one test question
streamlit run scripts/api_app.py               # chat interface
```

Evaluations:

```
python3 scripts/api_run_level1.py --phase generate --questions data/eval/heldout_questions.json \
    --retrieved data/eval/heldout_results_v3nokw_retrieved.jsonl --out data/eval/api_oss_heldout_results.jsonl
python3 scripts/api_run_eval.py --phase live --agent off --verify on \
    --questions data/eval/level2_hard_questions.json --out data/eval/api_oss_level2_hard_results.jsonl
python3 scripts/api_run_eval.py --phase live --agent all --verify on \
    --questions data/eval/level3_questions.json --out data/eval/api_oss_level4_results_agent.jsonl
```

Grading sheets are made as for the local version (`make_grading_sheet.py` for Level 1, `--sheet` for the others). Results and sheets are in `data/eval/api_oss_*`.
