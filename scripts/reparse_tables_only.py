"""
reparse_tables_only.py

Re-extract the tables of every filing so each table record also carries
title_text and unit (see parse_tables._table_context). Narrative files are
not touched. Safety check: the number of tables per filing must match the
existing *_tables.json; if it does not, that filing is NOT overwritten.

    python3 scripts/reparse_tables_only.py              # all 36 filings
    python3 scripts/reparse_tables_only.py --only jpm   # filenames starting with jpm
"""

import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parse_tables import extract_tables
from run_full_corpus import DATA_DIR, OUT_DIR, _identify_filing, _out_stub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="only filenames starting with this text, e.g. jpm")
    args = ap.parse_args()

    filenames = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".htm"))
    if args.only:
        filenames = [f for f in filenames if f.startswith(args.only)]
    start = time.time()
    for filename in filenames:
        company, filing_type, fiscal_period = _identify_filing(filename)
        out_path = os.path.join(OUT_DIR, f"{_out_stub(filename)}_tables.json")
        tables = extract_tables(os.path.join(DATA_DIR, filename), company=company,
                                filing_type=filing_type, fiscal_period=fiscal_period)
        old_count = None
        if os.path.exists(out_path):
            with open(out_path) as f:
                old_count = len(json.load(f))
        if old_count is not None and old_count != len(tables):
            print(f"SKIPPED {filename}: {len(tables)} tables now, {old_count} before. Not overwritten.")
            continue
        records = []
        for t in tables:
            df = t["dataframe"]
            records.append({
                "company": t["company"], "filing_type": t["filing_type"],
                "fiscal_period": t["fiscal_period"], "section": t["section"],
                "item_number": t["item_number"],
                "title_text": t["title_text"], "unit": t["unit"],
                "n_rows": df.shape[0], "n_cols": df.shape[1],
                "rows": df.where(pd.notna(df), None).values.tolist(),
            })
        with open(out_path, "w") as f:
            json.dump(records, f, indent=2, default=str)
        with_title = sum(bool(r["title_text"]) for r in records)
        with_unit = sum(bool(r["unit"]) for r in records)
        print(f"OK {filename:30} tables={len(records):<4} with title={with_title:<4} with unit={with_unit:<4} "
              f"({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
