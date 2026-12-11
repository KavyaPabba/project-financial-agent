"""
search.py

Retrieval only (no answer generation yet): embed a question and show the
closest chunks stored in Qdrant.

The question is embedded with the bge search-question prefix, which the
model was trained to expect on queries (stored chunks have no prefix).
Optional filters narrow the search to certain metadata before ranking.

Usage:
    python3 scripts/search.py "What are the main regulatory risks JPMorgan faces?"
    python3 scripts/search.py "net income" --company JPM --fiscal-period FY2025 --top 5
    python3 scripts/search.py "total assets" --content-type table
"""

import argparse

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

QDRANT_URL = "http://localhost:6333"
COLLECTION = "financial_filings"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def build_filter(company, filing_type, fiscal_period, item_number, content_type):
    wanted = {
        "company": company, "filing_type": filing_type, "fiscal_period": fiscal_period,
        "item_number": item_number, "content_type": content_type,
    }
    conditions = [
        FieldCondition(key=k, match=MatchValue(value=v)) for k, v in wanted.items() if v
    ]
    return Filter(must=conditions) if conditions else None


def search(question, model, client, top=5, **filters):
    vector = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    return client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=build_filter(**filters),
        limit=top,
        with_payload=True,
    ).points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--company")
    ap.add_argument("--filing-type")
    ap.add_argument("--fiscal-period")
    ap.add_argument("--item-number")
    ap.add_argument("--content-type", choices=["narrative", "table"])
    args = ap.parse_args()

    model = SentenceTransformer(EMBEDDING_MODEL)
    client = QdrantClient(url=QDRANT_URL)
    hits = search(
        args.question, model, client, top=args.top,
        company=args.company, filing_type=args.filing_type,
        fiscal_period=args.fiscal_period, item_number=args.item_number,
        content_type=args.content_type,
    )

    print(f"\nQuestion: {args.question}\n")
    for rank, h in enumerate(hits, 1):
        p = h.payload
        print(f"#{rank}  score={h.score:.3f}  {p['company']} {p['filing_type']} {p['fiscal_period']}"
              f"  | {p['content_type']} | item {p['item_number']} | {p['section']}")
        print("    " + p["text"][:350].replace("\n", " ") + " ...\n")


if __name__ == "__main__":
    main()
