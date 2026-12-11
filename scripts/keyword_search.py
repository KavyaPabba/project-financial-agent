"""
keyword_search.py

Level 1 improvement: keyword (BM25) search next to the vector search.

Vector search finds passages with a similar MEANING, but misses exact terms
that matter in finance: "headcount" vs "employees", "FFO", "Operating
Partnership". BM25 ranks passages by how many of the question's words they
contain (rare words count more). Retrieval then gives the reranker both
lists, so a passage found by either method gets a chance.

How it works
  - The index is built in memory from data/chunks/*_chunks.json when first
    used (about 17,000 chunks, a few seconds, well under 200 MB).
  - Only chunks that pass the same company / period / filing-type filters as
    the vector search are ranked.
  - A small synonym table (QUERY_SYNONYMS below) adds the filing's own wording
    to the question, e.g. "headcount" also searches "employees".

Everything the rest of the pipeline needs is one function:
    keyword_candidates(question, company, periods, filing_type, limit)
returns a list of (chunk_dict, bm25_score). The planned later move to
Qdrant sparse vectors only has to replace the inside of that function.

Switch off for comparison runs:  KEYWORD_SEARCH=off python3 scripts/ask.py ...
"""

import json
import math
import os
import re
from collections import Counter

CHUNKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "chunks")
K1, B = 1.5, 0.75

# Everyday wording -> the wording the filings use. Edit freely; every entry is
# plain text added to the question before keyword search (not before the
# vector search, which already handles meaning).
QUERY_SYNONYMS = {
    "headcount": "employees",
    "workforce": "employees",
    "staff": "employees",
    "ffo": "funds from operations",
    "revenue": "revenues net revenue",
    "profit": "net income",
    "earnings per share": "eps diluted",
    "eps": "earnings per share",
    "cet1": "common equity tier 1",
    "assets": "total assets",
    "debt": "borrowings",
    "occupancy": "occupancy leased",
    "properties": "properties owned",
}

STOPWORDS = set(
    "a an the of in on at to for from by with and or is are was were be been what which who how did do does "
    "as it its that this these those than then their his her between across during over under into out up "
    "change changed compare compared total".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text):
    text = text.lower().replace("​", "").replace("\xa0", " ")
    tokens = []
    for t in _TOKEN_RE.findall(text):
        tokens.append(t)
        if "," in t:                      # 4,088,139 also searchable as 4088139
            tokens.append(t.replace(",", ""))
    return tokens


def expand_query(question):
    q = question.lower()
    extra = [add for key, add in QUERY_SYNONYMS.items() if re.search(r"\b" + re.escape(key) + r"\b", q)]
    return question + " " + " ".join(extra) if extra else question


class _Index:
    def __init__(self):
        self.chunks, self.tf, self.lengths, self.df = [], [], [], Counter()
        stubs = sorted(f for f in os.listdir(CHUNKS_DIR) if f.endswith("_chunks.json"))
        for stub in stubs:
            with open(os.path.join(CHUNKS_DIR, stub)) as f:
                for c in json.load(f):
                    if not c["text"].strip():
                        continue
                    toks = tokenize(c["text"])
                    counts = Counter(toks)
                    self.chunks.append(c)
                    self.tf.append(counts)
                    self.lengths.append(len(toks))
                    self.df.update(counts.keys())
        self.n = len(self.chunks)
        self.avg_len = sum(self.lengths) / max(self.n, 1)

    def idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.n - n + 0.5) / (n + 0.5))


_index = None


def _get_index():
    global _index
    if _index is None:
        _index = _Index()
    return _index


def mode():
    """off (default) | append (add BM25 candidates to the vector pool) |
    rrf (merge both ranked lists by reciprocal rank fusion, same pool size)."""
    m = os.environ.get("KEYWORD_MODE", "off").lower()
    return m if m in ("off", "append", "rrf") else "off"


def keyword_candidates(question, company=None, periods=None, filing_type=None, limit=30):
    """Top `limit` chunks by BM25 inside the given filters: [(chunk, score)]."""
    idx = _get_index()
    terms = [t for t in dict.fromkeys(tokenize(expand_query(question))) if t not in STOPWORDS]
    scored = []
    for i, c in enumerate(idx.chunks):
        if company and c["company"] != company:
            continue
        if periods and c["fiscal_period"] not in periods:
            continue
        if filing_type and c["filing_type"] != filing_type:
            continue
        tf, norm = idx.tf[i], K1 * (1 - B + B * idx.lengths[i] / idx.avg_len)
        s = 0.0
        for t in terms:
            f = tf.get(t)
            if f:
                s += idx.idf(t) * f * (K1 + 1) / (f + norm)
        if s > 0:
            scored.append((s, i))
    scored.sort(reverse=True)
    return [(idx.chunks[i], s) for s, i in scored[:limit]]


if __name__ == "__main__":
    import sys
    from query_filters import detect_filters
    q = " ".join(sys.argv[1:]) or "How many employees did JPMorgan have in 2024?"
    f = detect_filters(q)
    print(q, f["company"], f["fiscal_periods"])
    for c, s in keyword_candidates(q, f["company"], f["fiscal_periods"], f["filing_type"], 8):
        print(f"{s:6.1f} {c['company']} {c['fiscal_period']} {c['content_type']} | {c['section'].strip()[:50]}")
