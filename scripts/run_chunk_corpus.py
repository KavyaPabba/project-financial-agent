"""
run_chunk_corpus.py

Stage 3c: run narrative chunking (chunk_narrative.py) and table chunking
(chunk_tables.py) across every filing parsed in Stage 2d.

Reads, per filing, from data/parsed/:
    <stub>_narrative.json   (from Stage 2)
    <stub>_tables.json      (from Stage 2)
Writes, per filing, to data/chunks/:
    <stub>_chunks.json            narrative chunks + table chunks together
    <stub>_excluded_tables.json   contents/page-number tables set aside
and one summary: data/chunks/run_chunk_corpus_report.json

Each chunk gets two extra fields added here:
    content_type  "narrative" or "table"
    chunk_id      unique id, "<stub>|<content_type>|<n>", used as the
                  point id when chunks are stored in Qdrant in Stage 4

Errors are caught per filing so one bad file does not stop the run. Like
the single-filing scripts, this needs the real bge-base-en-v1.5
tokenizer (downloaded on first use; the run takes a few minutes):
    python3 scripts/run_chunk_corpus.py
"""

import json
import os
import statistics
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoTokenizer

from chunk_narrative import (
    EMBEDDING_MODEL,
    OVERLAP_FRACTION,
    TARGET_MAX_TOKENS,
    chunk_narrative_file,
)
from chunk_tables import chunk_tables_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
PARSED_DIR = os.path.join(SCRIPT_DIR, "..", "data", "parsed")
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "data", "chunks")
os.makedirs(OUT_DIR, exist_ok=True)


ONLY_PREFIX = None  # set from the command line: --only spg


def main():
    print(f"Loading tokenizer for {EMBEDDING_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

    stubs = sorted(
        f[: -len("_narrative.json")]
        for f in os.listdir(PARSED_DIR)
        if f.endswith("_narrative.json") and not f.endswith("_chunks.json")
        and not f.endswith("_narrative_chunks.json")
        # only stubs that match a downloaded filing; skips leftovers from
        # earlier single-file test runs (e.g. spg-20251231 vs
        # spg-20251231x10k, which would otherwise be chunked twice)
        and os.path.exists(os.path.join(DATA_DIR, f[: -len("_narrative.json")] + ".htm"))
    )
    if ONLY_PREFIX:
        stubs = [s for s in stubs if s.startswith(ONLY_PREFIX.lower())]
        print(f"--only {ONLY_PREFIX}: restricting to {len(stubs)} filings")
    print(f"Found {len(stubs)} parsed filings.\n")

    report = []
    for stub in stubs:
        entry = {"stub": stub}
        try:
            narrative = chunk_narrative_file(
                os.path.join(PARSED_DIR, f"{stub}_narrative.json"),
                tokenizer, TARGET_MAX_TOKENS, OVERLAP_FRACTION,
            )
            for n, c in enumerate(narrative):
                c["content_type"] = "narrative"
                c["chunk_id"] = f"{stub}|narrative|{n}"

            tables, excluded, tstats = [], [], {}
            tables_path = os.path.join(PARSED_DIR, f"{stub}_tables.json")
            if os.path.exists(tables_path):
                tables, excluded, tstats = chunk_tables_file(
                    tables_path, tokenizer, TARGET_MAX_TOKENS
                )
            for n, c in enumerate(tables):
                c["chunk_id"] = f"{stub}|table|{n}"

            all_chunks = narrative + tables
            with open(os.path.join(OUT_DIR, f"{stub}_chunks.json"), "w") as f:
                json.dump(all_chunks, f, indent=2)
            with open(os.path.join(OUT_DIR, f"{stub}_excluded_tables.json"), "w") as f:
                json.dump(excluded, f, indent=2)

            tokens = [c["token_count"] for c in all_chunks]
            first = all_chunks[0] if all_chunks else {}
            entry.update({
                "company": first.get("company"),
                "filing_type": first.get("filing_type"),
                "fiscal_period": first.get("fiscal_period"),
                "narrative_chunks": len(narrative),
                "table_chunks": len(tables),
                "excluded_table_chunks": len(excluded),
                "tables_messy": tstats.get("messy", 0),
                "median_tokens": statistics.median(tokens) if tokens else 0,
                "max_tokens": max(tokens) if tokens else 0,
                "over_target": sum(1 for t in tokens if t > TARGET_MAX_TOKENS),
                "missing_metadata": sum(
                    1 for c in all_chunks
                    if not (c.get("company") and c.get("filing_type") and c.get("fiscal_period"))
                ),
            })
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()

        status = "ERROR" if "error" in entry else (
            "WARN" if entry.get("over_target") or entry.get("missing_metadata") else "OK"
        )
        print(f"{status:6} {stub:28} narrative={entry.get('narrative_chunks','-'):<5} "
              f"tables={entry.get('table_chunks','-'):<5} max_tok={entry.get('max_tokens','-')}")
        report.append(entry)

    report_path = os.path.join(OUT_DIR, "run_chunk_corpus_report.json")
    if ONLY_PREFIX and os.path.exists(report_path):
        # partial run: keep the earlier entries for the other filings
        with open(report_path) as f:
            old = {e["stub"]: e for e in json.load(f)}
        old.update({e["stub"]: e for e in report})
        report = [old[k] for k in sorted(old)]
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    ok = [e for e in report if "error" not in e]
    print(f"\n{len(report)} filings processed, {len(report) - len(ok)} errors.")
    print(f"Total narrative chunks: {sum(e['narrative_chunks'] for e in ok)}")
    print(f"Total table chunks:     {sum(e['table_chunks'] for e in ok)}")
    print(f"Chunks over {TARGET_MAX_TOKENS} tokens: {sum(e['over_target'] for e in ok)}")
    print(f"Chunks missing metadata: {sum(e['missing_metadata'] for e in ok)}")
    for e in report:
        if "error" in e:
            print(f"  {e['stub']}: {e['error']}")
    print(f"\nReport saved to {os.path.join(OUT_DIR, 'run_chunk_corpus_report.json')}")


if __name__ == "__main__":
    # optional: python3 scripts/run_chunk_corpus.py --only spg
    if len(sys.argv) == 3 and sys.argv[1] == "--only":
        ONLY_PREFIX = sys.argv[2]
    main()
