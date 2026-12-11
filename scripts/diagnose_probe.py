"""
diagnose_probe.py

Stage 5a: explain WHY a probe question misses. For one probe it shows
  1. the top 10 chunks that were returned (what outranked the answer)
  2. where the chunks that DO contain the answer actually rank among the
     300 best matches, with their score and a preview

Usage:
    python3 scripts/diagnose_probe.py T3
    python3 scripts/diagnose_probe.py F3 F1
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval import load_reranker, load_resources, retrieve

PROBES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "probes", "retrieval_probes.json")
DEPTH = 100  # candidates reranked (CPU time grows with this)


def normalize(text):
    return text.replace(",", "").replace("​", "")


def main(ids):
    with open(PROBES_PATH) as f:
        probes = {p["id"]: p for p in json.load(f)}
    model, client = load_resources()
    reranker = load_reranker()

    for pid in ids:
        p = probes[pid]
        # rerank the 100 closest vector matches and rank all of them
        hits, filters = retrieve(p["question"], model, client, top=DEPTH,
                                 reranker=reranker, fetch=DEPTH)
        print("=" * 100)
        print(f"{pid}: {p['question']}")
        print(f"filters: {filters['company']} {filters['fiscal_periods']}   searched depth: {len(hits)}")

        print("\nTop 10 returned:")
        for rank, h in enumerate(hits[:10], 1):
            pl = h.payload
            has = any(n in normalize(pl["text"]) for n in p["must_find"])
            print(f"  #{rank:<3} {h.score:.3f} {pl['fiscal_period']:10} {pl['content_type']:9} {'<-- HAS ANSWER' if has else '':15} | {pl['section'][:50]}")

        print("\nChunks that contain the answer:")
        found = False
        for rank, h in enumerate(hits, 1):
            pl = h.payload
            matched = [n for n in p["must_find"] if n in normalize(pl["text"])]
            if matched:
                found = True
                print(f"  rank {rank:<4} score {h.score:.3f} {pl['fiscal_period']} {pl['content_type']} {pl['token_count']} tokens | {pl['section'][:50]} | has {matched}")
                print("     starts: " + pl["text"][:230].replace("\n", " / "))
        if not found:
            print(f"  none in the top {len(hits)}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:] or ["T3"])
