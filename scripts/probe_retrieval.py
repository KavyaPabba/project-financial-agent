"""
probe_retrieval.py

Stage 5a: measure retrieval on the probe questions in
data/probes/retrieval_probes.json.

For each question it checks:
  - filters: did detect_filters() pick the expected company and periods?
  - answer: do the top 5 / top 10 chunks contain the expected answer
    strings (must_find)? Commas and zero-width spaces are ignored when
    matching, so "4,424,900" in prose matches "4424900" in a table.
  - for adversarial questions (no answer exists): it shows the top score
    and the best-matching chunk, so we can see whether a score threshold
    could tell "no answer" from a real answer.

Usage:
    python3 scripts/probe_retrieval.py                  # per-period search (default)
    python3 scripts/probe_retrieval.py --no-per-period  # one search over all periods
    python3 scripts/probe_retrieval.py --verbose        # also show the top 5 chunks
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval import load_reranker, load_resources, retrieve

PROBES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "probes", "retrieval_probes.json")


def normalize(text):
    return text.replace(",", "").replace("​", "")


def first_rank(hits, needle):
    for rank, h in enumerate(hits, 1):
        if needle in normalize(h.payload["text"]):
            return rank
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-per-period", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-rerank", action="store_true", help="vector search only, as in the first run")
    ap.add_argument("--fetch", type=int, default=100, help="candidates fetched before reranking")
    args = ap.parse_args()

    with open(PROBES_PATH) as f:
        probes = json.load(f)

    model, client = load_resources()
    reranker = None if args.no_rerank else load_reranker()
    mode = "one search over all periods" if args.no_per_period else "per-period search"
    mode += ", vector search only" if args.no_rerank else f", reranked from top {args.fetch}"
    print(f"\nRetrieval probes ({mode})\n")

    summary = {}
    for p in probes:
        hits, filters = retrieve(p["question"], model, client, top=10,
                                 per_period=not args.no_per_period,
                                 reranker=reranker, fetch=args.fetch)
        filters_ok = (filters["company"] == p["expected_company"]
                      and filters["fiscal_periods"] == p["expected_periods"])

        print(f"{p['id']} [{p['category']}] {p['question']}")
        print(f"   filters: company={filters['company']} periods={filters['fiscal_periods']}"
              f"  {'OK' if filters_ok else 'DIFFERS FROM EXPECTED ' + str((p['expected_company'], p['expected_periods']))}"
              + (f"  warnings={filters['warnings']}" if filters["warnings"] else ""))

        if p["must_find"]:
            ranks = {n: first_rank(hits, n) for n in p["must_find"]}
            in5 = all(r is not None and r <= 5 for r in ranks.values())
            in10 = all(r is not None for r in ranks.values())
            print(f"   answer strings -> first rank: {ranks}   top5={'PASS' if in5 else 'fail'}  top10={'PASS' if in10 else 'fail'}")
            summary.setdefault(p["category"], []).append((in5, in10))
        else:
            top = hits[0] if hits else None
            if top:
                print(f"   top score {top.score:.3f} (vector similarity {top.vector_score:.3f}): "
                      f"{top.payload['company']} {top.payload['fiscal_period']} | {top.payload['section'][:50]}")
            else:
                print("   no chunks returned")

        if args.verbose:
            for rank, h in enumerate(hits[:5], 1):
                pl = h.payload
                print(f"     #{rank} {h.score:.3f} {pl['company']} {pl['fiscal_period']} {pl['content_type']} | {pl['section'][:45]}")
                print("        " + pl["text"][:160].replace("\n", " "))
        print()

    print("Summary (answerable questions)")
    for cat, rows in summary.items():
        n = len(rows)
        print(f"  {cat:13} top5: {sum(r[0] for r in rows)}/{n}   top10: {sum(r[1] for r in rows)}/{n}")


if __name__ == "__main__":
    main()
