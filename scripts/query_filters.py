"""
query_filters.py

Stage 5a: rule-based detection of metadata filters from a question.

Vector search only sees meaning, so "GE aerospace revenue Q2 2023" can
match the wrong company or year. This module reads the question text
and works out which company and fiscal periods it is about, so the
search can be restricted to those filings first. Plain rules, no model:
the result is deterministic and easy to debug.

detect_filters(question) returns:
    company          "JPM" / "GE" / "SPG" / None (None = no company named)
    fiscal_periods   list like ["FY2023", "FY2024 Q2"], or []
    filing_type      "10-K" / "10-Q" / None (only set when no period is)
    warnings         notes such as "year 2019 is outside the corpus"

Period rules (the corpus is FY2023 to FY2025):
  - a year with no quarter  -> that year's 10-K, e.g. "FY2024"
  - a year with Q1/Q2/Q3, "first/second/third quarter", or a
    "three months ended March/June/September" phrase -> "FY2024 Q2"
  - Q4 -> the 10-K, since there is no Q4 10-Q
  - several years -> several periods (cross-period questions)
  - years outside 2023-2025 are dropped with a warning (a FY2023 10-K
    contains 2022 comparatives, so "2022 to 2023" still maps to FY2023)
"""

import re

CORPUS_YEARS = (2023, 2024, 2025)

COMPANY_PATTERNS = {
    "JPM": re.compile(r"\bJPM\b|J\.?P\.? ?Morgan|JPMorgan|Chase", re.IGNORECASE),
    "GE": re.compile(r"\bGE\b|General Electric"),
    "SPG": re.compile(r"\bSPG\b|Simon Property|\bSimon\b", re.IGNORECASE),
}

YEAR_RE = re.compile(r"\b(?:FY ?)?'?(20\d{2})\b|\bFY ?(\d{2})\b", re.IGNORECASE)
QUARTER_RES = [
    (re.compile(r"\bQ([1-4])\b", re.IGNORECASE), lambda m: int(m.group(1))),
    (re.compile(r"\b(first|second|third|fourth) quarter\b", re.IGNORECASE),
     lambda m: ["first", "second", "third", "fourth"].index(m.group(1).lower()) + 1),
    (re.compile(r"months ended (March|June|September)", re.IGNORECASE),
     lambda m: {"march": 1, "june": 2, "september": 3}[m.group(1).lower()]),
    # a quarter-end date ("as of March 31, 2025", "at June 30, 2024") points to the 10-Q;
    # December 31 is deliberately absent because it means the 10-K
    (re.compile(r"\b(March 31|June 30|September 30)\b", re.IGNORECASE),
     lambda m: {"march": 1, "june": 2, "september": 3}[m.group(1).split()[0].lower()]),
]


def _find_years(question):
    years = []
    for m in YEAR_RE.finditer(question):
        y = int(m.group(1)) if m.group(1) else 2000 + int(m.group(2))
        if y not in years:
            years.append(y)
    return years


def _find_quarters(question):
    quarters = []
    for regex, to_q in QUARTER_RES:
        for m in regex.finditer(question):
            q = to_q(m)
            if q not in quarters:
                quarters.append(q)
    return quarters


def detect_filters(question):
    warnings = []

    companies = [name for name, rx in COMPANY_PATTERNS.items() if rx.search(question)]
    company = companies[0] if len(companies) == 1 else None
    if len(companies) > 1:
        warnings.append(f"several companies named {companies}; no company filter applied")

    years = _find_years(question)
    in_corpus = [y for y in years if y in CORPUS_YEARS]
    outside = [y for y in years if y not in CORPUS_YEARS]
    for y in outside:
        warnings.append(f"year {y} is outside the corpus (FY2023 to FY2025)")

    quarters = _find_quarters(question)
    periods = []
    for y in sorted(in_corpus):
        if quarters:
            for q in sorted(quarters):
                periods.append(f"FY{y} Q{q}" if q <= 3 else f"FY{y}")
        else:
            periods.append(f"FY{y}")
    periods = list(dict.fromkeys(periods))

    filing_type = None
    if not periods:
        if re.search(r"10-K|annual report", question, re.IGNORECASE):
            filing_type = "10-K"
        elif re.search(r"10-Q|quarterly report", question, re.IGNORECASE) or quarters:
            filing_type = "10-Q"

    return {
        "company": company,
        "fiscal_periods": periods,
        "filing_type": filing_type,
        "warnings": warnings,
    }


if __name__ == "__main__":
    tests = [
        "What was JPMorgan's total assets at December 31, 2025?",
        "What were GE's Aerospace segment revenues for the three months ended June 30, 2023?",
        "How did SPG's FFO change between 2023 and 2024?",
        "How did JPMorgan's net income change from 2022 to 2023?",
        "What was Apple's iPhone revenue in fiscal 2024?",
        "What was JPMorgan's net income in 2019?",
        "Simon Property Group Q1 2025 occupancy",
        "What are the main regulatory risks JPMorgan faces?",
    ]
    for t in tests:
        print(t)
        print("   ", detect_filters(t))
