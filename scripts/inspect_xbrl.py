"""
inspect_xbrl.py

Level 2, step 1b: look at what the downloaded XBRL company facts contain,
before designing the database. Read-only; prints a report.

    python3 scripts/inspect_xbrl.py

It answers four questions for each company:
  1. How many concepts and facts are there, and in which taxonomies?
  2. Which filings (form type, fiscal year, period) do the facts come from,
     and do they cover our 36 filings (10-K and 10-Q, FY2023 to FY2025)?
  3. For a list of headline concepts (revenue, net income, total assets,
     diluted EPS, ...): is the concept present, and what values does it have
     for fiscal 2025 and 2024?
  4. Known check values from our test sets, so we can see the raw numbers
     the database will have to reproduce.

Background on the data: every fact is {start?, end, val, accn, fy, fp, form,
filed, frame?}. "end" is the date the fact refers to. fy and fp describe the
FILING the fact was reported in, not the period of the fact itself, so a
10-K for fiscal 2025 also reports 2024 and 2023 values with fy=2025. The
database design has to handle this.
"""

import json
import os
from collections import Counter

XBRL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "xbrl")

HEADLINE = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "InterestAndDividendIncomeOperating",
    "InterestIncomeExpenseNet", "NoninterestIncome", "NoninterestExpense", "ProvisionForLoanLeaseAndOtherLosses",
    "NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic",
    "ProfitLoss", "EarningsPerShareDiluted", "EarningsPerShareBasic",
    "Assets", "Liabilities", "StockholdersEquity", "Deposits", "LongTermDebt",
    "OperatingIncomeLoss", "CashAndCashEquivalentsAtCarryingValue",
    "NetCashProvidedByUsedInOperatingActivities", "CommonStockSharesOutstanding",
]


def load(ticker):
    path = os.path.join(XBRL_DIR, f"{ticker.lower()}_companyfacts.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fiscal_label(entry):
    fp = entry.get("fp")
    return f"FY{entry.get('fy')}" + ("" if fp == "FY" else f" {fp}")


def main():
    for ticker in ("JPM", "GE", "SPG"):
        data = load(ticker)
        print("=" * 100)
        if not data:
            print(f"{ticker}: no file in data/xbrl. Run scripts/download_xbrl.py first.")
            continue
        facts = data["facts"]
        print(f"{ticker} ({data.get('entityName')}), CIK {data.get('cik')}")

        # 1. size
        for taxonomy, concepts in facts.items():
            n_facts = sum(len(v) for c in concepts.values() for v in c["units"].values())
            print(f"  taxonomy {taxonomy:10} concepts={len(concepts):5}  facts={n_facts}")

        # 2. coverage of filings
        filings = {}
        for concepts in facts.values():
            for c in concepts.values():
                for entries in c["units"].values():
                    for e in entries:
                        filings.setdefault(e["accn"], (e.get("form"), e.get("fy"), e.get("fp"), e.get("filed")))
        wanted = sorted((v for v in filings.values() if v[0] in ("10-K", "10-Q") and v[1] in (2023, 2024, 2025)),
                        key=lambda v: v[3])
        print(f"  filings with facts: {len(filings)} in total; 10-K/10-Q for fiscal 2023 to 2025: {len(wanted)} (we expect 12)")
        for form, fy, fp, filed in wanted:
            print(f"     {form:5} FY{fy} {fp:3} filed {filed}")

        # 3. headline concepts
        us = facts.get("us-gaap", {})
        print("  headline concepts (us-gaap):")
        for name in HEADLINE:
            c = us.get(name)
            if not c:
                print(f"     {name:60} -")
                continue
            units = list(c["units"])
            entries = [e for u in c["units"].values() for e in u if e.get("form") == "10-K" and e.get("fy") in (2024, 2025)
                       and e.get("fp") == "FY"]
            ends = sorted({e["end"] for e in entries})
            print(f"     {name:60} units={units}  10-K period ends (FY2024/25 filings)={ends[-4:]}")

        # 4. most common concepts in the latest 10-K (to see what exists beyond the headline list)
        latest = max((e for c in us.values() for u in c["units"].values() for e in u if e.get("form") == "10-K"),
                     key=lambda e: e.get("filed", ""), default=None)
        if latest:
            accn = latest["accn"]
            names = [n for n, c in us.items() if any(e["accn"] == accn for u in c["units"].values() for e in u)]
            print(f"  latest 10-K ({latest.get('filed')}, {accn}) reports {len(names)} us-gaap concepts")

    print("=" * 100)
    print("Check values from our test sets (JPM net income FY2025 = 57,048 million; JPM total assets FY2025 = 4,424,900 million;")
    print("GE total revenue FY2024 = 38,702 million):")
    for ticker, concept, want in [("JPM", "NetIncomeLoss", 57048e6), ("JPM", "Assets", 4424900e6),
                                  ("GE", "Revenues", 38702e6), ("GE", "RevenueFromContractWithCustomerExcludingAssessedTax", 38702e6)]:
        data = load(ticker)
        if not data:
            continue
        c = data["facts"].get("us-gaap", {}).get(concept)
        if not c:
            print(f"  {ticker} {concept}: concept not present")
            continue
        hits = [e for u in c["units"].values() for e in u if abs(e["val"] - want) < 1e6]
        print(f"  {ticker} {concept}: {len(hits)} facts equal {want:,.0f}: "
              + "; ".join(sorted({f"{e['form']} {fiscal_label(e)} end={e['end']}" for e in hits}))[:300])


if __name__ == "__main__":
    main()
