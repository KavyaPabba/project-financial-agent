"""
run_full_corpus.py

Stage 2d: run the narrative parser (and, for the three companies whose
table-extraction eligibility rules exist, the table parser too) across
all 36 filings in the corpus. Each file is processed independently and
errors are caught per-file rather than aborting the whole run, since
the point of this pass is to find out what breaks across the full
corpus, not just to succeed on the files we already tuned against.

Filing type (10-K vs 10-Q) and fiscal period are derived from the
filename rather than re-parsing the manifest CSV:
  - JPM/GE files are named <ticker>-<period-end-date>.htm. A period
    ending 12-31 is a 10-K (fiscal year = that year); anything else is
    a 10-Q (quarter derived from the month).
  - SPG files spell out the form type in the filename itself
    (...x10k.htm / ...x10q.htm).

Output: one narrative JSON and (where supported) one tables JSON per
filing under data/parsed/, plus a single run_full_corpus_report.json
summarizing section/table counts and any errors, for review.
"""

import json
import os
import re
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parse_narrative import parse_10k_narrative
from parse_tables import extract_tables

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_DIR = os.path.join(DATA_DIR, "parsed")
os.makedirs(OUT_DIR, exist_ok=True)

QUARTER_END_TO_LABEL = {"0331": "Q1", "0630": "Q2", "0930": "Q3"}

TABLE_SUPPORTED_COMPANIES = {"JPM", "GE", "SPG"}


def _identify_filing(filename):
    """Derive (company, filing_type, fiscal_period) from a filename."""
    if filename.startswith("spg-"):
        m = re.match(r"spg-(\d{4})(\d{2})(\d{2})x10(k|q)\.htm", filename)
        year, month, day, form = m.group(1), m.group(2), m.group(3), m.group(4)
        if form == "k":
            return "SPG", "10-K", f"FY{year}"
        quarter = QUARTER_END_TO_LABEL[month + day]
        return "SPG", "10-Q", f"FY{year} {quarter}"

    m = re.match(r"(jpm|ge)-(\d{4})(\d{2})(\d{2})\.htm", filename)
    ticker, year, month, day = m.group(1), m.group(2), m.group(3), m.group(4)
    company = ticker.upper()
    if month == "12" and day == "31":
        return company, "10-K", f"FY{year}"
    quarter = QUARTER_END_TO_LABEL[month + day]
    return company, "10-Q", f"FY{year} {quarter}"


def _out_stub(filename):
    return re.sub(r"\.htm$", "", filename)


def main():
    filenames = sorted(
        f for f in os.listdir(DATA_DIR)
        if f.endswith(".htm")
    )
    print(f"Found {len(filenames)} filings to process.\n")

    report = []
    for filename in filenames:
        company, filing_type, fiscal_period = _identify_filing(filename)
        stub = _out_stub(filename)
        entry = {
            "filename": filename, "company": company,
            "filing_type": filing_type, "fiscal_period": fiscal_period,
        }
        filepath = os.path.join(DATA_DIR, filename)

        try:
            front_matter, sections = parse_10k_narrative(
                filepath, company=company, filing_type=filing_type, fiscal_period=fiscal_period
            )
            with open(os.path.join(OUT_DIR, f"{stub}_narrative.json"), "w") as f:
                json.dump({"front_matter": front_matter, "sections": sections}, f, indent=2)
            entry["narrative_sections"] = len(sections)
            entry["front_matter_chars"] = len(front_matter)
            entry["empty_sections"] = [s["section"] for s in sections if not s["text"].strip()]
            entry["sections_with_item_number"] = sum(1 for s in sections if s["item_number"])
        except Exception as e:
            entry["narrative_error"] = f"{type(e).__name__}: {e}"
            entry["narrative_traceback"] = traceback.format_exc()

        if company in TABLE_SUPPORTED_COMPANIES:
            try:
                tables = extract_tables(filepath, company=company, filing_type=filing_type, fiscal_period=fiscal_period)
                import pandas as pd
                serializable = []
                for t in tables:
                    df = t["dataframe"]
                    serializable.append({
                        "company": t["company"], "filing_type": t["filing_type"],
                        "fiscal_period": t["fiscal_period"], "section": t["section"],
                        "item_number": t["item_number"], "n_rows": df.shape[0], "n_cols": df.shape[1],
                        "rows": df.where(pd.notna(df), None).values.tolist(),
                    })
                with open(os.path.join(OUT_DIR, f"{stub}_tables.json"), "w") as f:
                    json.dump(serializable, f, indent=2, default=str)
                entry["tables_extracted"] = len(tables)
            except Exception as e:
                entry["tables_error"] = f"{type(e).__name__}: {e}"
                entry["tables_traceback"] = traceback.format_exc()

        status = "OK"
        if "narrative_error" in entry or "tables_error" in entry:
            status = "ERROR"
        elif entry.get("empty_sections"):
            status = "WARN (empty sections)"
        print(f"{status:22} {filename:28} sections={entry.get('narrative_sections','-'):<5} "
              f"item_num={entry.get('sections_with_item_number','-'):<4} "
              f"tables={entry.get('tables_extracted','-')}")

        report.append(entry)

    report_path = os.path.join(OUT_DIR, "run_full_corpus_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report saved to {report_path}")

    errors = [e for e in report if "narrative_error" in e or "tables_error" in e]
    warns = [e for e in report if e.get("empty_sections")]
    print(f"\n{len(report)} filings processed. {len(errors)} errors. {len(warns)} with empty sections.")
    if errors:
        print("\nFilings with errors:")
        for e in errors:
            print(f"  {e['filename']}: {e.get('narrative_error') or e.get('tables_error')}")


if __name__ == "__main__":
    main()
