"""
build_xbrl_db.py

Level 2, steps 2 and 3: load the XBRL company facts (data/xbrl/*.json) into a
SQLite database, data/structured/financials.db.

Schema
------
companies   one row per company
filings     one row per SEC filing that reported at least one fact
              (accession number, form, fiscal year/period as the filing states
              them, filing date, and in_corpus = 1 if the filing is one of the
              36 documents the RAG side searches)
concepts    one row per (taxonomy, concept) with the label and description the
              company or the taxonomy gives it, which also helps the model
              that writes SQL later
facts       one row per reported value: the company, concept, unit, the period
              it refers to, the value, and the filing that reported it

A fact keeps the filing that reported it, because the same period is often
reported several times (comparative columns) and sometimes with different
values after a restatement. Example: GE's 2023 revenue is 67,954 million in
the FY2023 10-K and 35,348 million in the FY2024 10-K.

Period types are derived from the dates, not from the fy and fp fields (those
describe the filing, not the period):
    instant   balance-sheet date, no start
    annual    about 12 months
    quarter   about 3 months
    ytd6      about 6 months, year to date
    ytd9      about 9 months, year to date
    other     anything else

Two views make everyday queries simple and safe. Both look only at
financial-statement filings (10-K, 10-Q and their amendments), because other
forms such as proxy statements (DEF 14A) report the same figures rounded.
The facts table still holds every form, so nothing is lost:
    latest_facts      for each (company, concept, unit, start, end) the value from
                      the most recently filed filing (the restated value)
    original_facts    the value from the earliest filing that reported it
                      (the value as first reported)

Run:  python3 scripts/build_xbrl_db.py        (rebuilds the file from scratch)
"""

import csv
import json
import os
import sqlite3
from datetime import date

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
XBRL_DIR = os.path.join(ROOT, "data", "xbrl")
DB_PATH = os.environ.get("FINANCIALS_DB_PATH") or os.path.join(ROOT, "data", "structured", "financials.db")
MANIFEST_PATH = os.path.join(ROOT, "data", "filing_manifest.csv")

SCHEMA = """
CREATE TABLE companies (
    ticker TEXT PRIMARY KEY,
    cik    TEXT NOT NULL,
    name   TEXT NOT NULL
);

CREATE TABLE filings (
    accession     TEXT PRIMARY KEY,
    ticker        TEXT NOT NULL REFERENCES companies(ticker),
    form          TEXT,
    fiscal_year   INTEGER,
    fiscal_period TEXT,
    filed         TEXT,
    in_corpus     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE concepts (
    taxonomy    TEXT NOT NULL,
    concept     TEXT NOT NULL,
    label       TEXT,
    description TEXT,
    PRIMARY KEY (taxonomy, concept)
);

CREATE TABLE facts (
    id           INTEGER PRIMARY KEY,
    ticker       TEXT NOT NULL REFERENCES companies(ticker),
    taxonomy     TEXT NOT NULL,
    concept      TEXT NOT NULL,
    unit         TEXT NOT NULL,
    period_start TEXT,
    period_end   TEXT NOT NULL,
    period_type  TEXT NOT NULL,
    value        REAL NOT NULL,
    accession    TEXT NOT NULL REFERENCES filings(accession),
    frame        TEXT
);

CREATE INDEX idx_facts_lookup ON facts (ticker, concept, period_end);
CREATE INDEX idx_facts_filing ON facts (accession);

CREATE VIEW latest_facts AS
SELECT ticker, taxonomy, concept, unit, period_start, period_end, period_type, value,
       accession, form, fiscal_year, fiscal_period, filed, in_corpus
FROM (
    SELECT f.ticker, f.taxonomy, f.concept, f.unit, f.period_start, f.period_end, f.period_type, f.value,
           f.accession, fl.form, fl.fiscal_year, fl.fiscal_period, fl.filed, fl.in_corpus,
           ROW_NUMBER() OVER (
               PARTITION BY f.ticker, f.taxonomy, f.concept, f.unit, f.period_start, f.period_end
               ORDER BY fl.filed DESC, f.accession DESC
           ) AS rn
    FROM facts f JOIN filings fl ON fl.accession = f.accession
    WHERE fl.form IN ('10-K', '10-K/A', '10-Q', '10-Q/A')
)
WHERE rn = 1;

CREATE VIEW original_facts AS
SELECT ticker, taxonomy, concept, unit, period_start, period_end, period_type, value,
       accession, form, fiscal_year, fiscal_period, filed, in_corpus
FROM (
    SELECT f.ticker, f.taxonomy, f.concept, f.unit, f.period_start, f.period_end, f.period_type, f.value,
           f.accession, fl.form, fl.fiscal_year, fl.fiscal_period, fl.filed, fl.in_corpus,
           ROW_NUMBER() OVER (
               PARTITION BY f.ticker, f.taxonomy, f.concept, f.unit, f.period_start, f.period_end
               ORDER BY fl.filed ASC, f.accession ASC
           ) AS rn
    FROM facts f JOIN filings fl ON fl.accession = f.accession
    WHERE fl.form IN ('10-K', '10-K/A', '10-Q', '10-Q/A')
)
WHERE rn = 1;
"""


def _days(start, end):
    y1, m1, d1 = map(int, start.split("-"))
    y2, m2, d2 = map(int, end.split("-"))
    return (date(y2, m2, d2) - date(y1, m1, d1)).days


def period_type(start, end):
    if not start:
        return "instant"
    n = _days(start, end)
    if 350 <= n <= 380:
        return "annual"
    if 80 <= n <= 100:
        return "quarter"
    if 170 <= n <= 195:
        return "ytd6"
    if 260 <= n <= 285:
        return "ytd9"
    return "other"


def main():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    corpus = {}
    with open(MANIFEST_PATH) as f:
        for row in csv.DictReader(f):
            corpus[row["accession_number"]] = row["ticker"]

    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)

    for fname in sorted(os.listdir(XBRL_DIR)):
        if not fname.endswith("_companyfacts.json"):
            continue
        ticker = fname.split("_")[0].upper()
        with open(os.path.join(XBRL_DIR, fname)) as f:
            data = json.load(f)
        con.execute("INSERT INTO companies VALUES (?,?,?)",
                    (ticker, str(data["cik"]).zfill(10), data.get("entityName", ticker)))

        filings, concepts, facts = {}, [], []
        for taxonomy, cs in data["facts"].items():
            for concept, c in cs.items():
                concepts.append((taxonomy, concept, c.get("label"), c.get("description")))
                for unit, entries in c["units"].items():
                    for e in entries:
                        accn = e["accn"]
                        filings.setdefault(accn, (accn, ticker, e.get("form"), e.get("fy"), e.get("fp"),
                                                  e.get("filed"), 1 if accn in corpus else 0))
                        facts.append((ticker, taxonomy, concept, unit, e.get("start"), e["end"],
                                      period_type(e.get("start"), e["end"]), float(e["val"]), accn, e.get("frame")))

        con.executemany("INSERT OR IGNORE INTO filings VALUES (?,?,?,?,?,?,?)", filings.values())
        con.executemany("INSERT OR IGNORE INTO concepts VALUES (?,?,?,?)", concepts)
        con.executemany(
            "INSERT INTO facts (ticker, taxonomy, concept, unit, period_start, period_end, period_type, value, accession, frame) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)", facts)
        con.commit()
        in_corpus = sum(1 for v in filings.values() if v[6])
        print(f"{ticker}: {len(filings)} filings ({in_corpus} in corpus), {len(concepts)} concepts, {len(facts)} facts")

    total = con.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    print(f"Done. {total} facts in {os.path.relpath(DB_PATH, ROOT)}")
    con.close()


if __name__ == "__main__":
    main()
