"""
test_qdrant.py

Stage 4a: trivial connectivity test for the local Qdrant container.
It does not use the embedding model or any filing data. It only proves
that Python can talk to Qdrant and that the basic cycle works:

    create a collection -> insert 3 tiny vectors -> search -> delete

Setup (once):
    pip install qdrant-client
    docker compose up -d        (from the project root)

Run:
    python3 scripts/test_qdrant.py
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

URL = "http://localhost:6333"
COLLECTION = "connectivity_test"


def main():
    client = QdrantClient(url=URL)
    print(f"Connected to {URL}")

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    # 4 dimensions only to keep the test readable; the real model uses 768
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )
    print(f"Created collection '{COLLECTION}'")

    client.upsert(
        collection_name=COLLECTION,
        points=[
            PointStruct(id=1, vector=[1.0, 0.0, 0.0, 0.0], payload={"label": "points along axis A"}),
            PointStruct(id=2, vector=[0.0, 1.0, 0.0, 0.0], payload={"label": "points along axis B"}),
            PointStruct(id=3, vector=[0.9, 0.1, 0.0, 0.0], payload={"label": "almost axis A"}),
        ],
    )
    print("Inserted 3 points")

    query = [1.0, 0.0, 0.0, 0.0]
    result = client.query_points(COLLECTION, query=query, limit=3).points
    print(f"\nSearch for {query} (closest first):")
    for p in result:
        print(f"  id={p.id}  score={p.score:.3f}  payload={p.payload}")

    expected = [1, 3, 2]
    got = [p.id for p in result]
    assert got == expected, f"expected order {expected}, got {got}"
    print("\nOrder is correct. Qdrant is working.")

    client.delete_collection(COLLECTION)
    print(f"Deleted collection '{COLLECTION}'")


if __name__ == "__main__":
    main()
