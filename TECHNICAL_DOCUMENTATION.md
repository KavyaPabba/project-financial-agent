# Financial Intelligence Agent: Technical Documentation (Level 1)

This document describes the Level 1 system in full: what was built, why each design choice was made, how the system was measured, what changed during the improvement round, and what the results show. It is written for a technical reader who wants to judge both the engineering and the evaluation. Companion files are `PROJECT_BRIEF.md` (the original plan and ground rules) and `EVALUATION.md` (the first evaluation write-up).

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

The limits above point to the next levels, which were part of the plan from the start. A calculator tool (Level 4) would compute changes and ratios in code from figures that were retrieved, which addresses the arithmetic and omitted-change failures directly. A verifier agent (Level 5) would check each calculation and citation against the passages before the answer is shown. A SQL tool over structured financial data (Level 2) and an agent that chooses between tools (Level 3) address questions where the answer lives in a table better queried than retrieved, such as firm-wide totals across several years.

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

## 16. Summary

Level 1 is a complete, locally run RAG system over 36 real filings with metadata-filtered vector search, cross-encoder reranking, a cited generator, output checks and an honest evaluation process. Its measured strengths are lookups, table questions and declining questions it cannot answer. Its measured weakness is comparison across periods, which no retrieval change in this round fixed, and which is the motivation for the calculator and verifier levels. The documented negative results (keyword search, fusion, a second generator) are part of the finding: they show where the next gains are not.
