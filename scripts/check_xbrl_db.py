"""
check_xbrl_db.py

Level 2, step 3: verify the structured database against figures that were
checked by hand against the filings in the Level 1 test sets. Each check
prints PASS or FAIL. Run after build_xbrl_db.py:

    python3 scripts/check_xbrl_db.py
"""

import os
import sqlite3
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB_PATH = os.environ.get("FINANCIALS_DB_PATH") or os.path.join(ROOT, "data", "structured", "financials.db")

# (description, SQL returning one number, expected value, tolerance)
CHECKS = [
    ("JPM net income 2025 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
     "AND period_type='annual' AND period_end='2025-12-31'", 57048, 0.5),
    ("JPM net income 2024 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
     "AND period_type='annual' AND period_end='2024-12-31'", 58471, 0.5),
    ("JPM net income Q1 2025 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
     "AND period_type='quarter' AND period_end='2025-03-31'", 14643, 0.5),
    ("JPM total assets 12/31/2023 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='Assets' AND period_end='2023-12-31'", 3875393, 0.5),
    ("JPM total assets 12/31/2024 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='Assets' AND period_end='2024-12-31'", 4002814, 0.5),
    ("JPM total assets 12/31/2025 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='Assets' AND period_end='2025-12-31'", 4424900, 0.5),
    ("JPM diluted EPS 2023",
     "SELECT value FROM latest_facts WHERE ticker='JPM' AND concept='EarningsPerShareDiluted' "
     "AND period_type='annual' AND period_end='2023-12-31'", 16.23, 0.001),
    ("JPM diluted EPS 2024",
     "SELECT value FROM latest_facts WHERE ticker='JPM' AND concept='EarningsPerShareDiluted' "
     "AND period_type='annual' AND period_end='2024-12-31'", 19.75, 0.001),
    ("GE revenue 2024 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='GE' AND concept='Revenues' "
     "AND period_type='annual' AND period_end='2024-12-31'", 38702, 0.5),
    ("GE revenue 2023, latest (restated, USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='GE' AND concept='Revenues' "
     "AND period_type='annual' AND period_end='2023-12-31'", 35348, 0.5),
    ("GE revenue 2023, as first reported (USD millions)",
     "SELECT value/1e6 FROM original_facts WHERE ticker='GE' AND concept='Revenues' "
     "AND period_type='annual' AND period_end='2023-12-31'", 67954, 0.5),
    ("GE revenue Q1 2025 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='GE' AND concept='Revenues' "
     "AND period_type='quarter' AND period_end='2025-03-31'", 9935, 0.5),
    ("GE revenue Q1 2024 (USD millions)",
     "SELECT value/1e6 FROM latest_facts WHERE ticker='GE' AND concept='Revenues' "
     "AND period_type='quarter' AND period_end='2024-03-31'", 8955, 0.5),
    ("SPG net income attributable to common stockholders 2024 (USD thousands)",
     "SELECT value/1e3 FROM latest_facts WHERE ticker='SPG' AND concept='NetIncomeLossAvailableToCommonStockholdersBasic' "
     "AND period_type='annual' AND period_end='2024-12-31'", 2367559, 0.5),
    ("SPG net income attributable to common stockholders 2025 (USD thousands)",
     "SELECT value/1e3 FROM latest_facts WHERE ticker='SPG' AND concept='NetIncomeLossAvailableToCommonStockholdersBasic' "
     "AND period_type='annual' AND period_end='2025-12-31'", 4624275, 0.5),
    ("Filings flagged in_corpus (36 expected)",
     "SELECT COUNT(*) FROM filings WHERE in_corpus=1", 36, 0),
]


def main():
    if not os.path.exists(DB_PATH):
        sys.exit(f"No database at {DB_PATH}. Run scripts/build_xbrl_db.py first.")
    con = sqlite3.connect(DB_PATH)
    failed = 0
    for desc, sql, expected, tol in CHECKS:
        row = con.execute(sql).fetchone()
        got = row[0] if row else None
        ok = got is not None and abs(got - expected) <= tol
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {desc}: expected {expected:,}, got {got if got is None else f'{got:,.2f}'}")
    # the default views must never return a value from a non-statement form (such as a proxy statement)
    bad = con.execute("SELECT COUNT(*) FROM latest_facts WHERE form NOT IN ('10-K','10-K/A','10-Q','10-Q/A')").fetchone()[0]
    print(f"{'PASS' if bad == 0 else 'FAIL'}  latest_facts rows from non-statement forms: {bad}")
    failed += bad != 0
    print(f"\n{len(CHECKS) + 1 - failed} of {len(CHECKS) + 1} checks passed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
