"""
retrieval.py

Stage 5a: the retrieval step of the pipeline (no answer generation).

retrieve(question) does four things:
  1. detect_filters(): work out the company and fiscal periods the
     question is about (see query_filters.py)
  2. embed the question with the bge search-question prefix
  3. ask Qdrant for the `fetch` closest chunks inside those filters
     (fast, meaning-based, but fairly rough ranking)
  4. optional rerank: a cross-encoder model (BAAI/bge-reranker-base)
     reads the question together with each candidate chunk and re-scores
     it, and only the best `top` are returned. This judges "does this
     passage answer this question", which the vector comparison alone
     cannot, because the vector of a chunk is computed without ever
     seeing the question.

Cross-period questions name several periods ("2023 and 2024"). With
per_period=True (default) steps 3 and 4 run once per period and the
results are interleaved, so every period is represented in the output.

Each returned hit has:
    .score         the ranking score (reranker score if reranking, else
                   the vector similarity)
    .vector_score  the original vector similarity
    .payload       the chunk text and metadata
"""

import math
import os
from dataclasses import dataclass
from itertools import zip_longest

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from sentence_transformers import CrossEncoder, SentenceTransformer

import keyword_search
from query_filters import detect_filters

KEYWORD_FETCH = 30  # BM25 candidates added per period group in "append" mode
RRF_K = 60          # standard constant for reciprocal rank fusion

QDRANT_URL = "http://localhost:6333"
COLLECTION = "financial_filings"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_FETCH = 100  # chosen in Stage 5a: 9/9 probe answers in top 10 (50 gave 8/9)


@dataclass
class Hit:
    score: float
    vector_score: float
    payload: dict


# The embedding model and reranker run on the CPU on purpose. On an Apple
# Silicon Mac the GPU shares one memory pool with Ollama (Mistral), and
# running both on the GPU gave "Insufficient Memory" errors that silently
# corrupted the reranking. CPU is slower but safe. Override with
# RETRIEVAL_DEVICE=mps only if Ollama is not running.
DEVICE = os.environ.get("RETRIEVAL_DEVICE", "cpu")
RERANK_BATCH_SIZE = 8


def load_resources():
    return SentenceTransformer(EMBEDDING_MODEL, device=DEVICE), QdrantClient(url=QDRANT_URL)


def load_reranker():
    return CrossEncoder(RERANKER_MODEL, max_length=512, device=DEVICE)


def _filter(company, periods, filing_type):
    must = []
    if company:
        must.append(FieldCondition(key="company", match=MatchValue(value=company)))
    if periods:
        must.append(FieldCondition(key="fiscal_period", match=MatchAny(any=periods)))
    if filing_type:
        must.append(FieldCondition(key="filing_type", match=MatchValue(value=filing_type)))
    return Filter(must=must) if must else None


def _search(client, vector, flt, limit):
    points = client.query_points(
        collection_name=COLLECTION, query=vector, query_filter=flt,
        limit=limit, with_payload=True,
    ).points
    return [Hit(score=p.score, vector_score=p.score, payload=p.payload) for p in points]


def _rerank(reranker, question, hits):
    if not hits:
        return hits
    scores = reranker.predict([(question, h.payload["text"]) for h in hits],
                              batch_size=RERANK_BATCH_SIZE)
    for h, s in zip(hits, scores):
        h.score = float(s)
    return sorted(hits, key=lambda h: h.score, reverse=True)


def retrieve(question, model, client, top=10, per_period=True,
             reranker=None, fetch=DEFAULT_FETCH):
    """Return (hits, filters)."""
    filters = detect_filters(question)
    vector = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    company, periods = filters["company"], filters["fiscal_periods"]

    if per_period and len(periods) > 1:
        groups = [([p], math.ceil(top / len(periods)), math.ceil(fetch / len(periods)))
                  for p in periods]
    else:
        groups = [(periods, top, fetch)]

    per_group = []
    for group_periods, group_top, group_fetch in groups:
        flt = _filter(company, group_periods, None if periods else filters["filing_type"])
        hits = _search(client, vector, flt, group_fetch if reranker else group_top)
        kw_mode = keyword_search.mode() if reranker else "off"
        if kw_mode == "append":
            # add the best keyword (BM25) matches that the vector search missed;
            # the reranker then judges all candidates together (pool grows)
            have = {h.payload.get("chunk_id") for h in hits}
            for chunk, _ in keyword_search.keyword_candidates(
                    question, company, group_periods,
                    None if periods else filters["filing_type"], KEYWORD_FETCH):
                if chunk.get("chunk_id") not in have:
                    hits.append(Hit(score=0.0, vector_score=0.0, payload=chunk))
        elif kw_mode == "rrf":
            # reciprocal rank fusion: each list gives 1 / (60 + rank) to its
            # chunks; the best group_fetch fused chunks go to the reranker, so
            # the pool keeps the same size as with vectors alone
            scores, items = {}, {}
            for rank, h in enumerate(hits):
                cid = h.payload.get("chunk_id")
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
                items[cid] = h
            kw = keyword_search.keyword_candidates(
                question, company, group_periods,
                None if periods else filters["filing_type"], group_fetch)
            for rank, (chunk, _) in enumerate(kw):
                cid = chunk.get("chunk_id")
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
                items.setdefault(cid, Hit(score=0.0, vector_score=0.0, payload=chunk))
            best = sorted(scores, key=scores.get, reverse=True)[:group_fetch]
            hits = [items[c] for c in best]
        if reranker:
            hits = _rerank(reranker, question, hits)
        per_group.append(hits[:group_top])

    # interleave by rank: best of period 1, best of period 2, second best of 1, ...
    merged = [h for rank_group in zip_longest(*per_group) for h in rank_group if h is not None]
    return merged[:top], filters
