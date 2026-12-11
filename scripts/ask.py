"""
ask.py

Stage 5c: the full Level 1 pipeline, end to end.

    question
      -> detect company / fiscal periods         (query_filters.py)
      -> guard: refuse if every year asked about is outside the corpus
      -> embed + Qdrant search, 100 candidates   (retrieval.py)
      -> rerank, keep the best 8
      -> Mistral writes a cited answer           (generate.py)
      -> our code checks citations and numbers

The pipeline is split into two steps so they can also run separately and
with less memory (see run_eval.py --phase):
    retrieve_step()  needs Qdrant (Docker), the embedding model, the reranker
    generate_step()  needs only Ollama (Mistral)
answer_question() simply runs both, which is what interactive use does.

Every question answered here is appended to data/runs/pipeline_log.jsonl.

Usage:
    python3 scripts/ask.py "What was JPMorgan's total assets at December 31, 2025?"
    python3 scripts/ask.py                  # interactive: models stay loaded between questions
    python3 scripts/ask.py --show-chunks "..."   # also list the retrieved chunks
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The heavy modules (retrieval pulls in PyTorch) are imported only where they
# are needed, so the generate step can run without loading them.
from generate import format_sources, generate
from query_filters import detect_filters

TOP_CHUNKS = 10
NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))  # room for 10 chunks + instructions
LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "runs", "pipeline_log.jsonl")

OUT_OF_RANGE_MESSAGE = (
    "These filings cover fiscal years 2023 to 2025 only (JPMorgan, GE and Simon Property Group). "
    "The period you asked about is not covered, so I cannot answer from them."
)


def out_of_corpus(filters):
    """True when the question names years but none of them are in the corpus."""
    return not filters["fiscal_periods"] and any("outside the corpus" in w for w in filters["warnings"])


def load_models():
    """Embedding model, Qdrant client and reranker (the memory-heavy part)."""
    from retrieval import load_reranker, load_resources
    model, client = load_resources()
    return model, client, load_reranker()


# ----------------------------------------------------------------- step 1
def retrieve_step(question, model, client, reranker):
    """Filters, guard and passage search. Returns a plain dict that can be
    saved to a file and handed to generate_step() later."""
    from retrieval import retrieve

    filters = detect_filters(question)
    out = {"question": question, "filters": filters, "guard": None, "passages": []}
    if out_of_corpus(filters):
        out["guard"] = "out_of_corpus"  # nothing in the corpus can answer this
        return out
    hits, _ = retrieve(question, model, client, top=TOP_CHUNKS, reranker=reranker)
    out["passages"] = [
        {**h.payload, "rerank_score": round(h.score, 3), "vector_score": round(h.vector_score, 3)}
        for h in hits
    ]
    return out


# ----------------------------------------------------------------- step 2
def generate_step(retrieved, num_ctx=NUM_CTX, model="mistral"):
    """Mistral answer plus our checks, from the output of retrieve_step()."""
    question = retrieved["question"]
    record = {
        "question": question,
        "filters": retrieved["filters"],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if retrieved.get("guard"):
        record.update({"guard": retrieved["guard"], "answer": OUT_OF_RANGE_MESSAGE, "refused": True})
        return record

    passages = retrieved["passages"]
    chunks = [{k: v for k, v in p.items() if k not in ("rerank_score", "vector_score")} for p in passages]
    record["retrieved"] = [
        {"chunk_id": p.get("chunk_id"), "rerank_score": p["rerank_score"], "vector_score": p["vector_score"]}
        for p in passages
    ]
    result = generate(question, chunks, model=model, num_ctx=num_ctx)
    record["model"] = model
    record.update({k: result[k] for k in (
        "answer", "refused", "cited_tags", "invalid_tags", "ungrounded_numbers",
        "sources", "prompt_tokens", "answer_tokens")})
    return record


# ------------------------------------------------------- both, with output
def print_record(record, retrieved=None, show_chunks=False):
    filters = record["filters"]
    print(f"\nQuestion: {record['question']}")
    print(f"Filters: company={filters['company']} periods={filters['fiscal_periods']}"
          + (f" warnings={filters['warnings']}" if filters["warnings"] else ""))
    if show_chunks and retrieved:
        print("\nRetrieved chunks (best first):")
        for n, p in enumerate(retrieved["passages"], 1):
            print(f"  [{n}] {p['rerank_score']:.3f} {p['company']} {p['fiscal_period']} "
                  f"{p['content_type']} | {p['section'].strip()[:50]}")
    print(f"\nAnswer: {record['answer']}")
    if record.get("sources"):
        print("\nSources:\n" + format_sources(record))
    checks = []
    if record.get("refused") and not record.get("guard"):
        checks.append("answer is a refusal")
    if record.get("invalid_tags"):
        checks.append(f"invalid citation tags {record['invalid_tags']}")
    if record.get("ungrounded_numbers"):
        checks.append(f"numbers not found in the sources {record['ungrounded_numbers']}")
    if not record.get("refused") and not record.get("cited_tags"):
        checks.append("no citations")
    if checks:
        print("\nChecks: " + "; ".join(checks))


def log_record(record):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def answer_question(question, model, client, reranker, show_chunks=False):
    start = time.time()
    retrieved = retrieve_step(question, model, client, reranker)
    record = generate_step(retrieved)
    record["seconds"] = round(time.time() - start, 1)
    print_record(record, retrieved, show_chunks)
    log_record(record)
    print(f"\n({record['seconds']}s)")
    return record


def preflight(qdrant=True, ollama=True, model="mistral"):
    """Check that the services a step needs are reachable before loading models."""
    ok = True
    if qdrant:
        try:
            with urllib.request.urlopen("http://localhost:6333/collections/financial_filings", timeout=5) as r:
                points = json.loads(r.read())["result"]["points_count"]
            print(f"Qdrant is running ({points} chunks stored).")
        except (urllib.error.URLError, OSError, KeyError, ValueError):
            print("Cannot reach Qdrant on port 6333. Open Docker Desktop, then run: docker compose up -d")
            ok = False
    if ollama:
        try:
            with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as r:
                names = [m["name"] for m in json.loads(r.read())["models"]]
            if any(n.startswith(model) for n in names):
                print(f"Ollama is running with {model}.")
            else:
                print(f"Ollama is running but {model} is not installed. Run: ollama pull {model}")
                ok = False
        except (urllib.error.URLError, OSError, KeyError, ValueError):
            print("Cannot reach Ollama on port 11434. Open the Ollama app (or run: ollama serve).")
            ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--show-chunks", action="store_true")
    args = ap.parse_args()

    if not preflight():
        return

    print("Loading embedding model and reranker ...")
    model, client, reranker = load_models()

    if args.question:
        answer_question(args.question, model, client, reranker, args.show_chunks)
        return
    print("Interactive mode. Type a question, or press Enter on an empty line to quit.")
    while True:
        try:
            q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        answer_question(q, model, client, reranker, args.show_chunks)


if __name__ == "__main__":
    main()
