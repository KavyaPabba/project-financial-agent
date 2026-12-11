"""
embed_corpus.py

Stage 4c: embed and store the chunks of all 36 filings in Qdrant, then
verify the stored counts and the metadata filters.

Reuses the logic from embed_store.py (same model, same collection, same
point ids). Because ids are derived from chunk_id, running this twice
overwrites instead of duplicating. Each finished filing is recorded in
data/chunks/embed_progress.json, so if the run is interrupted you can
start it again and it skips filings that are already done.

Run (about 20 to 25 minutes on a laptop CPU):
    python3 scripts/embed_corpus.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct
from sentence_transformers import SentenceTransformer

from embed_store import (
    BATCH_SIZE, CHUNKS_DIR, COLLECTION, EMBEDDING_MODEL, QDRANT_URL,
    ensure_collection, point_id,
)

PROGRESS_PATH = os.path.join(CHUNKS_DIR, "embed_progress.json")
REEMBED_COMPANY = None  # set from the command line: --reembed SPG


def load_progress():
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    return {}


def count_where(client, **conditions):
    flt = Filter(must=[FieldCondition(key=k, match=MatchValue(value=v)) for k, v in conditions.items()])
    return client.count(COLLECTION, count_filter=flt, exact=True).count


def main():
    stubs = sorted(
        f[: -len("_chunks.json")]
        for f in os.listdir(CHUNKS_DIR)
        if f.endswith("_chunks.json")
    )
    print(f"Found {len(stubs)} chunk files.")

    model = SentenceTransformer(EMBEDDING_MODEL)
    model.max_seq_length = 512
    client = QdrantClient(url=QDRANT_URL)
    ensure_collection(client)

    progress = load_progress()
    if REEMBED_COMPANY == "ALL":
        # every chunk was rebuilt: start from an empty collection and an empty
        # progress file (the skip rule "same chunk count" would otherwise skip
        # filings whose table chunks changed text but not count)
        before = client.count(COLLECTION, exact=True).count
        client.delete_collection(COLLECTION)
        ensure_collection(client)
        progress = {}
        with open(PROGRESS_PATH, "w") as f:
            json.dump(progress, f, indent=2)
        print(f"Deleted the collection ({before} old points); everything will be embedded again.")
    elif REEMBED_COMPANY:
        # chunks were rebuilt for this company: delete its old points first
        # (a rebuilt filing can have fewer chunks, which would leave stale
        # points behind) and forget its progress so it is embedded again
        before = count_where(client, company=REEMBED_COMPANY)
        client.delete(
            collection_name=COLLECTION,
            points_selector=Filter(must=[FieldCondition(key="company", match=MatchValue(value=REEMBED_COMPANY))]),
        )
        prefix = REEMBED_COMPANY.lower() + "-"
        progress = {k: v for k, v in progress.items() if not k.startswith(prefix)}
        with open(PROGRESS_PATH, "w") as f:
            json.dump(progress, f, indent=2)
        print(f"Deleted {before} old {REEMBED_COMPANY} points; they will be re-embedded.")
    expected_total = 0
    errors = []
    run_start = time.time()

    for n, stub in enumerate(stubs, 1):
        with open(os.path.join(CHUNKS_DIR, f"{stub}_chunks.json")) as f:
            chunks = [c for c in json.load(f) if c["text"].strip()]
        expected_total += len(chunks)

        if progress.get(stub) == len(chunks):
            print(f"[{n}/{len(stubs)}] {stub}: already done ({len(chunks)} chunks), skipping")
            continue

        try:
            t0 = time.time()
            for i in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[i:i + BATCH_SIZE]
                vectors = model.encode(
                    [c["text"] for c in batch],
                    batch_size=BATCH_SIZE,
                    normalize_embeddings=True,
                )
                client.upsert(
                    collection_name=COLLECTION,
                    points=[
                        PointStruct(id=point_id(c["chunk_id"]), vector=v.tolist(), payload=c)
                        for c, v in zip(batch, vectors)
                    ],
                )
            progress[stub] = len(chunks)
            with open(PROGRESS_PATH, "w") as f:
                json.dump(progress, f, indent=2)
            print(f"[{n}/{len(stubs)}] {stub}: {len(chunks)} chunks in {time.time() - t0:.0f}s "
                  f"({(time.time() - run_start) / 60:.1f} min total)")
        except Exception as e:
            errors.append((stub, f"{type(e).__name__}: {e}"))
            print(f"[{n}/{len(stubs)}] {stub}: ERROR {type(e).__name__}: {e}")

    print("\n--- Verification ---")
    stored = client.count(COLLECTION, exact=True).count
    print(f"Points stored: {stored}   expected: {expected_total}   "
          f"{'MATCH' if stored == expected_total else 'MISMATCH'}")
    for company in ("JPM", "GE", "SPG"):
        print(f"  {company}: {count_where(client, company=company)}")
    for ft in ("10-K", "10-Q"):
        print(f"  {ft}: {count_where(client, filing_type=ft)}")
    for ct in ("narrative", "table"):
        print(f"  {ct}: {count_where(client, content_type=ct)}")
    print(f"  JPM FY2024 10-K: {count_where(client, company='JPM', fiscal_period='FY2024', filing_type='10-K')}")
    print(f"\n{len(errors)} errors.")
    for stub, msg in errors:
        print(f"  {stub}: {msg}")


if __name__ == "__main__":
    # optional: python3 scripts/embed_corpus.py --reembed SPG
    if len(sys.argv) == 3 and sys.argv[1] == "--reembed":
        REEMBED_COMPANY = sys.argv[2].upper()
    main()
