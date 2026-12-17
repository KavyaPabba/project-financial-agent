# Level 1 Evaluation: Financial Intelligence Agent

This file covers Level 1. Results for Levels 2 to 5 are in `TECHNICAL_DOCUMENTATION.md` (sections 23, 30, 31 and 32).

> This file is the first Level 1 evaluation write-up. The final Level 1 results and the Level 2 evaluation (60 questions across two sets) are in `TECHNICAL_DOCUMENTATION.md`, sections 10 and 22 to 23.

This is the Stage 6 write-up for Level 1 (basic RAG, no agent). It reports how the system performed on 34 hand-graded questions, what went wrong in every miss, and what the results say about where to improve next.

## System under test

| Part | Choice |
|---|---|
| Corpus | 36 real SEC filings: JPMorgan Chase, GE, Simon Property Group; 10-K and 10-Q for FY2023 to FY2025 |
| Chunks | 16,961 (11,436 narrative, 5,525 table), up to 500 tokens, tagged with company, filing type, period, section |
| Embeddings | BAAI/bge-base-en-v1.5 (768 dimensions, local) |
| Vector store | Qdrant (Docker), metadata filtering |
| Retrieval | Rule-based filters for company and period, 100 vector candidates, reranked with BAAI/bge-reranker-base, best 8 passed on |
| Generator | Mistral 7B (Ollama, temperature 0), numbered citations, fixed refusal sentence |
| Checks after generation | Citation tags validated; every number in the answer checked against the retrieved passages |
| Guard | Questions whose years are all outside FY2023 to FY2025 are declined before any search |

## Method

34 questions across four categories were drafted from verified filing text, run through the full pipeline in one session (average about two minutes per question on a laptop CPU), and graded by hand against the filings. A question passes only if it was graded Correct (or Correct refusal for adversarial questions). Partially correct counts as not passing.

One correction made during grading, stated openly: the draft expected answer for Q16 (Consumer & Community Banking deposits at December 31, 2025) was wrong. It listed the 2025 average balance ($1,057,232 million) instead of the period-end balance ($1,072,792 million) that the question asks for. The system's answer was right, the grade was changed to Correct, and the test set was fixed. Two further verdicts were changed after review: Q25 became Incorrect because the answer reversed the direction of the change, and Q20 and Q23 were relabelled Incorrect (answerable questions the system wrongly declined) instead of "Should have refused".

## Results

| Category | Passed | Pass rate | Bar from the brief | Met? |
|---|---|---|---|---|
| Factual / direct lookup | 5 of 9 | 56% | 90% | No |
| Table-based | 7 of 9 | 78% | 80% | No (just short) |
| Cross-period | 3 of 8 | 38% | 70% | No |
| Adversarial / no answer | 8 of 8 | 100% | 90% | Yes |

Level 1 therefore did not meet its "done" criteria in three of four categories. Answerable questions overall: 15 of 26 (58%).

Sensitivity to grading strictness: three answers were Partially correct for presentation reasons rather than wrong facts (Q04 omitted the breakdown of the 194 properties, Q09 dropped the "in thousands" unit, Q14 rounded 14,212 million to "$14.2 billion"). If those counted as passes, the rates would be factual 7 of 9 (78%), table 8 of 9 (89%), cross-period unchanged at 3 of 8. Table would then meet its bar, factual and cross-period still would not. The strict figures above are the headline.

With only 34 questions, one question moves a category by 11 to 13 points, so these rates are indicative, not precise.

## What worked

- **Declining correctly (8 of 8).** Wrong company (Apple, Goldman Sachs), wrong metric (FFO for GE, "Aerospace" for Simon), a false premise (Credit Suisse), a forecast year, and a year outside the corpus were all declined. Two were stopped by the year guard before any search. One small flaw: on the share-price question Mistral declined correctly but then added advice about where to look it up, which goes beyond "use only the excerpts".
- **Clean single-figure lookups with a precise question.** Seven of nine table questions and most direct lookups were right, with the right citation.
- **The invented-number check is useful but noisy.** It flagged four answers. Two were real errors (Q12 and Q19), two were false alarms (Q02 was a unit conversion, Q24 was a correctly computed difference).
- **Reranking matters.** In the earlier retrieval probes, adding the reranker raised answers found in the top 5 from 5 of 9 to 7 of 9.

## Failure analysis (11 misses)

Reasons were assigned from the retrieval logs: whether the expected figure was among the 8 passages given to Mistral, and what Mistral did with them.

| ID | Question (short) | What happened | Failure reason |
|---|---|---|---|
| Q03 | JPM CET1 requirement, 12/31/2023 | Right passage ranked first, but Mistral cited a different excerpt and answered 17.7% instead of 11.4% | LLM ignored good context |
| Q05 | Simon occupancy, March 31, 2025 | "As of March 31, 2025" was read as the full-year FY2025 10-K instead of the Q1 10-Q, so every retrieved passage came from the wrong filing. Answered 96.4% confidently, wrongly | Wrong filter (a bug in my date rules) |
| Q12 | Simon diluted FFO per share, 2023 | The passage with $12.51 was just outside the top 8 (it ranked 9th in an earlier test). Mistral read "Dilutive FFO ... 4,088,139" (thousands) as $4.088 per share | Bad retrieval, then misreading |
| Q19 | JPM net income 2024 vs 2025 | Right passages retrieved. Mistral swapped the years and invented "$4.5 billion" | LLM invented or miscalculated |
| Q20 | Simon FFO of the Operating Partnership, 2023 to 2024 | Retrieved passages were about debt and equity, so the system declined. The same question in different words had worked earlier | Bad retrieval (wording sensitivity) |
| Q23 | JPM headcount 2024 to 2025 | The filing says "employees", the question said "headcount"; the passage was not retrieved and the system declined | Bad retrieval (vocabulary mismatch) |
| Q25 | GE revenue 2024 to 2025 | The cited passage says revenue increased $7.2 billion; Mistral wrote "decreased" | LLM ignored good context |
| Q26 | JPM total assets 2023 to 2025 | Firmwide balance sheet not retrieved; Mistral presented a business segment's assets as the firm's total | Bad retrieval, compounded by the model not noticing |
| Q04 | Simon property count | Right total (194), breakdown omitted | Other (completeness) |
| Q09 | Simon net income 2024 | Right figure, "in thousands" dropped | Other (units) |
| Q14 | JPM provision for credit losses 2025 | Right figure shown as "$14.2 billion" | Other (rounding and units) |

Counts by reason: bad retrieval 4, LLM ignored good context 2, LLM invented or miscalculated 1, wrong filter 1, other 3. No miss was traced to chunking or table parsing, although several retrieval misses involve tables whose label is only a section heading.

## Root causes and patterns

1. **Retrieval depends on exact wording more than expected.** Q20 and Q23 failed on a synonym ("headcount") and a longer company name, while near-identical questions had succeeded. Dense vector search plus reranking is not enough for financial jargon (FFO, "Operating Partnership").
2. **Only the top 8 passages reach the model.** Q12's answer sat at rank 9. Context window and memory on the test laptop set this limit.
3. **Table chunks are labelled only by the section heading.** Q26 retrieved segment tables where the firm total was needed, and Q16's draft answer mixed average and period-end balances in a single table. Titles and column meaning are not carried into the chunk.
4. **Mistral 7B misreads good evidence.** Q03, Q19 and Q25 had the right passage and still produced a wrong number or a flipped direction. Arithmetic and direction ("increased" vs "decreased") are weak points even with a rule against calculating.
5. **A date-parsing rule was incomplete.** Q05 is a plain bug and is the cheapest to fix.

## Candidate improvements (not yet chosen)

Ordered roughly by cost and by how many misses each would address:

1. Map phrases like "as of March 31, 2025" to the right quarter (fixes Q05; very small change).
2. Hand Mistral 10 passages instead of 8, or pass fewer but better ones (Q12; needs memory headroom).
3. Add keyword (BM25) search alongside vectors, plus a small synonym list such as headcount and employees (Q20, Q23, Q12).
4. Put the real table title and unit line in every table chunk, and keep firmwide and segment tables clearly distinguishable (Q26, and fewer unit slips such as Q09, Q14).
5. Add a verification step after generation that checks direction and arithmetic against the passages (Q19, Q25, and partly Q03). This is the planned Level 5 verifier.
6. Try a stronger generator model, which the brief already flagged as a risk for a 7B local model.

## Honest summary

Level 1 works end to end on real filings and is strong at declining questions it cannot answer, but it is not yet accurate enough on lookups and cross-period comparisons to meet the targets. The misses are specific and explainable, and most of them point to retrieval and chunk labelling rather than to the parsing or the embedding model, which is useful for deciding what to build next.
