"""
embed_store.py

Stage 4b: embed one filing's chunks with BAAI/bge-base-en-v1.5 and store
them in Qdrant.

What happens, in order:
  1. Load data/chunks/<stub>_chunks.json (narrative + table chunks).
  2. Turn each chunk's text into a 768-number vector with the embedding
     model. Chunks are embedded as plain text. (The bge search-question
     prefix is only added to queries, see search.py.)
  3. Store each chunk in the Qdrant collection as one "point":
        vector   the 768 numbers, used for similarity search
        payload  the chunk text plus metadata (company, filing_type,
                 fiscal_period, section, item_number, content_type, ...)
        id       a UUID derived from chunk_id, so re-running this script
                 overwrites the same points instead of creating duplicates

Setup: docker compose up -d, and pip install sentence-transformers qdrant-client

Run (default is JPM FY2025 10-K):
    python3 scripts/embed_store.py
    python3 scripts/embed_store.py spg-20250331x10q
"""

import json
import os
import sys
import time
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_DIR = os.path.join(SCRIPT_DIR, "..", "data", "chunks")

QDRANT_URL = "http://localhost:6333"
COLLECTION = "financial_filings"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
VECTOR_SIZE = 768
BATCH_SIZE = 32

# Fields we will filter on, so Qdrant indexes them for fast filtering.
FILTER_FIELDS = ["company", "filing_type", "fiscal_period", "item_number", "content_type"]


def point_id(chunk_id):
    """Qdrant ids must be integers or UUIDs; derive a stable UUID from chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def ensure_collection(client):
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        for field in FILTER_FIELDS:
            client.create_payload_index(COLLECTION, field, PayloadSchemaType.KEYWORD)
        print(f"Created collection '{COLLECTION}' with filter indexes on {FILTER_FIELDS}")
    else:
        print(f"Collection '{COLLECTION}' already exists, adding to it")


def main(stub):
    chunks_path = os.path.join(CHUNKS_DIR, f"{stub}_chunks.json")
    with open(chunks_path) as f:
        chunks = json.load(f)
    # empty-text chunks (empty sections) carry no meaning to search for
    chunks = [c for c in chunks if c["text"].strip()]
    print(f"{len(chunks)} chunks to embed from {stub}")

    print(f"Loading embedding model {EMBEDDING_MODEL} (first run downloads ~420 MB) ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    model.max_seq_length = 512
    print(f"Model loaded. Vector size: {model.get_sentence_embedding_dimension()}")

    client = QdrantClient(url=QDRANT_URL)
    ensure_collection(client)

    start = time.time()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        vectors = model.encode(
            [c["text"] for c in batch],
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
        )
        points = [
            PointStruct(id=point_id(c["chunk_id"]), vector=v.tolist(), payload=c)
            for c, v in zip(batch, vectors)
        ]
        client.upsert(collection_name=COLLECTION, points=points)
        done = i + len(batch)
        elapsed = time.time() - start
        print(f"  embedded and stored {done}/{len(chunks)}  ({elapsed:.0f}s elapsed)")

    total = client.count(COLLECTION, exact=True).count
    print(f"\nDone in {time.time() - start:.0f}s. Collection '{COLLECTION}' now holds {total} points.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "jpm-20251231")
