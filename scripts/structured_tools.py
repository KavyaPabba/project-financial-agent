"""
structured_tools.py

Level 2, step 4: the "template" half of the SQL tool. Fixed, tested queries
against data/structured/financials.db for the question shapes that cover most
financial lookups:

    get_metric(company, metric, period)                one value
    metric_series(company, metric, periods)            several periods
    metric_change(company, metric, from_period, to_period)   difference and percent
    compare_companies(metric, period, companies)       the same metric across companies

Why templates: a model-written query can run without error and still return
the wrong number (wrong concept, wrong period, annual mixed with quarterly).
A template is written and tested once, and the model's only job is to pick the
shape and fill in the company, metric and period.

Design rules
  * A metric (for example "revenue") is mapped to the XBRL concept each company
    actually uses (METRICS below). If a company has no such concept the result
    says so instead of guessing.
  * Every result carries its source: the concept, the accession number, form,
    filing date and whether that filing is one of the 36 the RAG side searches.
  * Arithmetic (change, percent) is done here in code, never by the language
    model.
  * Values come from latest_facts (the most recent 10-K or 10-Q that reports a
    period). If the first-reported value differs (a restatement) the result
    includes it, so the answer can say so.

Periods are strings such as "FY2025", "FY2025 Q1", "2025" or "Q1 2025". All
three companies have fiscal years ending December 31. A quarter such as Q2
means the three months ended June 30. Add basis="ytd" for the six or nine
months year to date.
"""

import os
import re
import sqlite3
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB_PATH = os.environ.get("FINANCIALS_DB_PATH") or os.path.join(ROOT, "data", "structured", "financials.db")

# ----------------------------------------------------------------------------
# Metric dictionary
#   kind      "duration" (a flow over a period, such as revenue) or "instant"
#             (a balance at a date, such as total assets)
#   unit      the XBRL unit the values are stored in
#   concepts  per company, the XBRL concept names in order of preference
#   aliases   everyday phrases that mean this metric (used when reading a question)
#   note      per company, a plain-language caveat shown with the answer
# ----------------------------------------------------------------------------
METRICS = {
    "revenue": {
        "label": "Total revenue", "kind": "duration", "unit": "USD",
        "aliases": ["revenue", "revenues", "total revenue", "total net revenue", "net revenue", "sales"],
        "concepts": {"JPM": ["Revenues"], "GE": ["Revenues"], "SPG": ["Revenues"]},
        "note": {"JPM": "Total net revenue (net of interest expense)."},
    },
    "net_income": {
        "label": "Net income", "kind": "duration", "unit": "USD",
        "aliases": ["net income", "net profit", "profit", "earnings", "net earnings"],
        "concepts": {"JPM": ["NetIncomeLoss"], "GE": ["NetIncomeLoss"], "SPG": ["ProfitLoss"]},
        "note": {"SPG": "Consolidated net income including noncontrolling interests "
                        "(Simon does not tag a plain net income attributable to the company)."},
    },
    "net_income_common": {
        "label": "Net income attributable to common stockholders", "kind": "duration", "unit": "USD",
        "aliases": ["net income attributable to common stockholders", "net income to common",
                    "income available to common stockholders"],
        "concepts": {c: ["NetIncomeLossAvailableToCommonStockholdersBasic"] for c in ("JPM", "GE", "SPG")},
        "note": {},
    },
    "eps_diluted": {
        "label": "Diluted earnings per share", "kind": "duration", "unit": "USD/shares",
        "aliases": ["diluted eps", "diluted earnings per share", "earnings per share", "eps"],
        "concepts": {c: ["EarningsPerShareDiluted"] for c in ("JPM", "GE", "SPG")},
        "note": {},
    },
    "eps_basic": {
        "label": "Basic earnings per share", "kind": "duration", "unit": "USD/shares",
        "aliases": ["basic eps", "basic earnings per share"],
        "concepts": {c: ["EarningsPerShareBasic"] for c in ("JPM", "GE", "SPG")},
        "note": {},
    },
    "total_assets": {
        "label": "Total assets", "kind": "instant", "unit": "USD",
        "aliases": ["total assets", "assets"],
        "concepts": {c: ["Assets"] for c in ("JPM", "GE", "SPG")},
        "note": {},
    },
    "total_liabilities": {
        "label": "Total liabilities", "kind": "instant", "unit": "USD",
        "aliases": ["total liabilities", "liabilities"],
        "concepts": {c: ["Liabilities"] for c in ("JPM", "GE", "SPG")},
        "note": {},
    },
    "stockholders_equity": {
        "label": "Total stockholders' equity", "kind": "instant", "unit": "USD",
        "aliases": ["stockholders equity", "shareholders equity", "total equity", "equity"],
        "concepts": {"JPM": ["StockholdersEquity"], "GE": ["StockholdersEquity"], "SPG": ["StockholdersEquity"]},
        "note": {"GE": "Equity attributable to GE, excluding noncontrolling interests.",
                 "SPG": "Equity attributable to Simon, excluding noncontrolling interests."},
    },
    "deposits": {
        "label": "Total deposits", "kind": "instant", "unit": "USD",
        "aliases": ["deposits", "total deposits"],
        "concepts": {"JPM": ["Deposits"]},
        "note": {},
    },
    "operating_cash_flow": {
        "label": "Net cash provided by operating activities", "kind": "duration", "unit": "USD",
        "aliases": ["operating cash flow", "cash from operations", "cash flow from operating activities",
                    "net cash provided by operating activities"],
        "concepts": {c: ["NetCashProvidedByUsedInOperatingActivities"] for c in ("JPM", "GE", "SPG")},
        "note": {},
    },
    "noninterest_income": {
        "label": "Noninterest revenue", "kind": "duration", "unit": "USD",
        "aliases": ["noninterest income", "non-interest income", "noninterest revenue"],
        "concepts": {"JPM": ["NoninterestIncome"]},
        "note": {},
    },
    "noninterest_expense": {
        "label": "Noninterest expense", "kind": "duration", "unit": "USD",
        "aliases": ["noninterest expense", "non-interest expense"],
        "concepts": {"JPM": ["NoninterestExpense"]},
        "note": {},
    },
    "net_interest_income": {
        "label": "Net interest income", "kind": "duration", "unit": "USD",
        "aliases": ["net interest income", "nii"],
        "concepts": {"JPM": ["InterestIncomeExpenseNet"]},
        "note": {},
    },
    "provision_for_credit_losses": {
        "label": "Provision for credit losses", "kind": "duration", "unit": "USD",
        "aliases": ["provision for credit losses", "credit loss provision", "provision for loan losses"],
        "concepts": {"JPM": ["ProvisionForLoanLeaseAndOtherLosses"]},
        "note": {},
    },
    "dividends_per_share": {
        "label": "Dividends per common share", "kind": "duration", "unit": "USD/shares",
        "aliases": ["dividends per share", "dividend per share", "dividends declared per share", "dividends declared",
                    "dividends"],
        "concepts": {"JPM": ["CommonStockDividendsPerShareDeclared"], "GE": ["CommonStockDividendsPerShareDeclared"],
                     "SPG": ["CommonStockDividendsPerShareCashPaid"]},
        "note": {"SPG": "Dividends paid per share (Simon does not tag dividends declared per share)."},
    },
    "research_and_development": {
        "label": "Research and development expense", "kind": "duration", "unit": "USD",
        "aliases": ["research and development expense", "research and development", "r&d expense", "r&d"],
        "concepts": {"GE": ["ResearchAndDevelopmentExpense"]},
        "note": {},
    },
    "income_tax_expense": {
        "label": "Income tax expense", "kind": "duration", "unit": "USD",
        "aliases": ["income tax expense", "income taxes", "tax expense"],
        "concepts": {c: ["IncomeTaxExpenseBenefit"] for c in ("JPM", "GE", "SPG")},
        "note": {},
    },
}

COMPANIES = {"JPM", "GE", "SPG"}

# Named financial ratios, each a numerator metric over a denominator metric.
#   unit "percent" is shown as a percentage, "multiple" as a number of times.
RATIOS = {
    "net_margin": {
        "label": "Net margin", "num": "net_income", "den": "revenue", "unit": "percent",
        "aliases": ["net income margin", "net profit margin", "net margin", "profit margin"],
        "note": "Net income divided by total revenue for the same period.",
    },
    "return_on_equity": {
        "label": "Return on equity", "num": "net_income", "den": "stockholders_equity", "unit": "percent",
        "aliases": ["return on stockholders equity", "return on shareholders equity", "return on equity", "roe"],
        "note": "Net income divided by year-end stockholders' equity, not an average over the year.",
    },
    "return_on_assets": {
        "label": "Return on assets", "num": "net_income", "den": "total_assets", "unit": "percent",
        "aliases": ["return on assets", "roa"],
        "note": "Net income divided by year-end total assets, not an average over the year.",
    },
    "debt_to_equity": {
        "label": "Debt to equity", "num": "total_liabilities", "den": "stockholders_equity", "unit": "multiple",
        "aliases": ["debt-to-equity", "debt to equity", "liabilities to equity"],
        "note": "Total liabilities (all of them, not only borrowings) divided by stockholders' equity.",
    },
}


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------
@dataclass
class Fact:
    company: str
    metric: str
    label: str
    period: str                 # the period as asked, for example "FY2025"
    value: Optional[Decimal] = None
    unit: str = "USD"
    concept: Optional[str] = None
    period_start: Optional[str] = None
    period_end: Optional[str] = None
    accession: Optional[str] = None
    form: Optional[str] = None
    filed: Optional[str] = None
    filing_period: Optional[str] = None     # fiscal period the source filing states, e.g. "FY2025 Q3"
    in_corpus: bool = False
    original_value: Optional[Decimal] = None
    original_accession: Optional[str] = None
    note: Optional[str] = None
    error: Optional[str] = None             # set when no value could be returned

    @property
    def restated(self):
        return (self.original_value is not None and self.value is not None
                and self.original_value != self.value)

    def display(self):
        """The value in the form a reader expects: USD millions, or per share."""
        if self.value is None:
            return "n/a"
        return format_value(self.value, self.unit)


@dataclass
class Change:
    company: str
    metric: str
    label: str
    start: Fact
    end: Fact
    difference: Optional[Decimal] = None
    percent: Optional[Decimal] = None
    error: Optional[str] = None
    notes: list = field(default_factory=list)

    def display(self):
        if self.difference is None:
            return "n/a"
        sign = "+" if self.difference >= 0 else "-"
        pct = f" ({sign}{abs(self.percent):.1f}%)" if self.percent is not None else ""
        return f"{sign}{format_value(abs(self.difference), self.end.unit)}{pct}"


def format_value(value, unit):
    if unit == "USD":
        millions = value / Decimal(1_000_000)
        text = f"{millions:,.3f}".rstrip("0").rstrip(".")
        return f"${text} million"
    if unit == "USD/shares":
        return f"${value:,.2f} per share"
    return f"{value:,.0f} {unit}"


# ----------------------------------------------------------------------------
# Periods
# ----------------------------------------------------------------------------
_QUARTER_END = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}


@dataclass
class Period:
    year: int
    quarter: Optional[int]      # None means the full fiscal year
    basis: str = "quarter"      # "quarter" (three months) or "ytd" (year to date), used when quarter is 1..3

    @property
    def end(self):
        return f"{self.year}-{_QUARTER_END[self.quarter or 4]}"

    def duration_type(self):
        if self.quarter is None or self.quarter == 4:
            return "annual"
        if self.basis == "ytd":
            return {1: "quarter", 2: "ytd6", 3: "ytd9"}[self.quarter]
        return "quarter"

    def __str__(self):
        return f"FY{self.year}" + (f" Q{self.quarter}" if self.quarter and self.quarter < 4 else "")


def parse_period(text, basis="quarter"):
    """'FY2025', '2025', 'FY2025 Q1', 'Q1 2025', 'first quarter of 2025' -> Period."""
    t = str(text).strip()
    year = re.search(r"(20\d{2})", t)
    if not year:
        raise ValueError(f"Cannot find a year in period {text!r}")
    q = re.search(r"\bQ([1-4])\b", t, re.IGNORECASE)
    if not q:
        word = re.search(r"\b(first|second|third|fourth) quarter\b", t, re.IGNORECASE)
        quarter = ["first", "second", "third", "fourth"].index(word.group(1).lower()) + 1 if word else None
    else:
        quarter = int(q.group(1))
    if quarter == 4:
        quarter = None   # there is no Q4 10-Q; Q4 values come from the 10-K annual figures
    return Period(int(year.group(1)), quarter, basis)


# ----------------------------------------------------------------------------
# Database access
# ----------------------------------------------------------------------------
def connect(path=None):
    path = path or DB_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"No database at {path}. Run scripts/build_xbrl_db.py first.")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _decimal(x):
    return Decimal(repr(float(x))) if not float(x).is_integer() else Decimal(int(x))


def get_metric(company, metric, period, con=None, basis="quarter"):
    company = company.upper()
    spec = METRICS.get(metric)
    p = period if isinstance(period, Period) else parse_period(period, basis)
    fact = Fact(company=company, metric=metric, label=spec["label"] if spec else metric, period=str(p))
    if spec is None:
        fact.error = f"Unknown metric {metric!r}."
        return fact
    fact.unit = spec["unit"]
    fact.note = spec["note"].get(company)
    if company not in COMPANIES:
        fact.error = f"Company {company!r} is not in the database (JPM, GE and SPG only)."
        return fact
    concepts = spec["concepts"].get(company)
    if not concepts:
        fact.error = f"{company} does not report {spec['label'].lower()} as a tagged figure."
        return fact

    own = con is None
    con = con or connect()
    try:
        ptype = "instant" if spec["kind"] == "instant" else p.duration_type()
        for concept in concepts:
            row = con.execute(
                "SELECT value, concept, period_start, period_end, accession, form, filed, fiscal_year, fiscal_period, in_corpus "
                "FROM latest_facts WHERE ticker=? AND taxonomy='us-gaap' AND concept=? AND unit=? "
                "AND period_type=? AND period_end=?",
                (company, concept, spec["unit"], ptype, p.end)).fetchone()
            if row:
                (value, concept, start, end, accn, form, filed, fy, fp, in_corpus) = row
                fact.value, fact.concept = _decimal(value), concept
                fact.period_start, fact.period_end = start, end
                fact.accession, fact.form, fact.filed = accn, form, filed
                fact.filing_period = f"FY{fy}" + ("" if fp == "FY" else f" {fp}")
                fact.in_corpus = bool(in_corpus)
                orig = con.execute(
                    "SELECT value, accession FROM original_facts WHERE ticker=? AND taxonomy='us-gaap' AND concept=? "
                    "AND unit=? AND period_type=? AND period_end=?",
                    (company, concept, spec["unit"], ptype, p.end)).fetchone()
                if orig:
                    fact.original_value, fact.original_accession = _decimal(orig[0]), orig[1]
                return fact
        fact.error = (f"No {spec['label'].lower()} value for {company} in {p} "
                      f"(period ending {p.end}) was found in the 10-K and 10-Q filings.")
        return fact
    finally:
        if own:
            con.close()


def metric_series(company, metric, periods, basis="quarter"):
    con = connect()
    try:
        return [get_metric(company, metric, p, con, basis) for p in periods]
    finally:
        con.close()


def metric_change(company, metric, from_period, to_period, basis="quarter"):
    con = connect()
    try:
        a = get_metric(company, metric, from_period, con, basis)
        b = get_metric(company, metric, to_period, con, basis)
    finally:
        con.close()
    ch = Change(company=a.company, metric=metric, label=a.label, start=a, end=b)
    if a.error or b.error:
        ch.error = a.error or b.error
        return ch
    ch.difference = b.value - a.value
    if a.value != 0:
        ch.percent = (ch.difference / abs(a.value)) * 100
    for f in (a, b):
        if f.restated:
            ch.notes.append(
                f"{f.period} was first reported as {format_value(f.original_value, f.unit)} and later restated to "
                f"{format_value(f.value, f.unit)}; the restated value is used.")
    return ch


def compare_companies(metric, period, companies=("JPM", "GE", "SPG"), basis="quarter"):
    con = connect()
    try:
        return [get_metric(c, metric, period, con, basis) for c in companies]
    finally:
        con.close()


# ----------------------------------------------------------------------------
# Derived templates: ratios, counts, extremes, averages and totals
# ----------------------------------------------------------------------------
@dataclass
class Aggregate:
    """Result of a template that combines several facts into one number."""
    kind: str
    label: str
    value: Optional[Decimal] = None     # the number (a percent for ratios, a count for counts)
    unit: str = "USD"                   # "USD", "USD/shares", "percent" or "count"
    facts: list = field(default_factory=list)   # the facts it was computed from, with their sources
    winner: Optional[Fact] = None       # for best_period and rank_companies
    error: Optional[str] = None
    notes: list = field(default_factory=list)
    headline: str = ""                  # for derived calculations (derived.py): the one-line answer
    rows: list = field(default_factory=list)   # for derived calculations: detail lines

    def display(self):
        if self.value is None:
            return "n/a"
        if self.unit == "multiple":
            return f"{self.value:.2f}x"
        if self.unit == "percent":
            return f"{self.value:.2f}%"
        if self.unit == "count":
            return f"{int(self.value)}"
        return format_value(self.value, self.unit)


def _first_error(facts):
    for f in facts:
        if f.error:
            return f.error
    return None


def _threshold_raw(spec_unit, threshold):
    """Thresholds are given the way a reader says them: USD millions for dollar
    amounts, dollars per share for per-share amounts."""
    t = Decimal(str(threshold))
    return t * Decimal(1_000_000) if spec_unit == "USD" else t


def metric_ratio(company, numerator, denominator, period, basis="quarter"):
    """numerator / denominator as a percent, for example net income over total assets."""
    con = connect()
    try:
        n = get_metric(company, numerator, period, con, basis)
        d = get_metric(company, denominator, period, con, basis)
    finally:
        con.close()
    agg = Aggregate(kind="ratio", label=f"{n.label} as a percent of {d.label.lower()}", unit="percent", facts=[n, d])
    err = _first_error([n, d])
    if err:
        agg.error = err
    elif d.value == 0:
        agg.error = "The denominator is zero."
    else:
        agg.value = n.value / d.value * 100
    return agg


def count_periods_above(company, metric, periods, threshold, basis="quarter"):
    """How many of the periods have a value above the threshold."""
    con = connect()
    try:
        facts = [get_metric(company, metric, p, con, basis) for p in periods]
    finally:
        con.close()
    spec = METRICS[metric]
    agg = Aggregate(kind="count", label=f"periods with {spec['label'].lower()} above the threshold", unit="count", facts=facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    limit = _threshold_raw(spec["unit"], threshold)
    agg.value = Decimal(sum(1 for f in facts if f.value > limit))
    for f in facts:
        if f.restated:
            agg.notes.append(f"{f.period} was first reported as {format_value(f.original_value, f.unit)} and later "
                             f"restated to {format_value(f.value, f.unit)}; the restated value is used.")
    return agg


def best_period(company, metric, periods, highest=True, basis="quarter"):
    """The period with the highest (or lowest) value."""
    con = connect()
    try:
        facts = [get_metric(company, metric, p, con, basis) for p in periods]
    finally:
        con.close()
    agg = Aggregate(kind="best_period", label=f"{'highest' if highest else 'lowest'} {METRICS[metric]['label'].lower()}",
                    unit=METRICS[metric]["unit"], facts=facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    agg.winner = (max if highest else min)(facts, key=lambda f: f.value)
    agg.value = agg.winner.value
    return agg


def metric_average(company, metric, periods, basis="quarter"):
    con = connect()
    try:
        facts = [get_metric(company, metric, p, con, basis) for p in periods]
    finally:
        con.close()
    agg = Aggregate(kind="average", label=f"average {METRICS[metric]['label'].lower()}", unit=METRICS[metric]["unit"], facts=facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    agg.value = sum((f.value for f in facts), Decimal(0)) / len(facts)
    return agg


def combined_total(metric, period, companies=("JPM", "GE", "SPG"), basis="quarter"):
    """The same metric summed across companies. Companies that do not report
    it are named in the notes and left out of the sum."""
    facts = compare_companies(metric, period, companies, basis)
    agg = Aggregate(kind="total", label=f"combined {METRICS[metric]['label'].lower()}", unit=METRICS[metric]["unit"], facts=facts)
    have = [f for f in facts if f.value is not None]
    if not have:
        agg.error = _first_error(facts)
        return agg
    agg.value = sum((f.value for f in have), Decimal(0))
    for f in facts:
        if f.value is None:
            agg.notes.append(f"{f.company} is not included: {f.error}")
    return agg


def rank_companies(metric, period, companies=("JPM", "GE", "SPG"), highest=True, basis="quarter"):
    facts = compare_companies(metric, period, companies, basis)
    agg = Aggregate(kind="rank", label=f"{'largest' if highest else 'smallest'} {METRICS[metric]['label'].lower()}",
                    unit=METRICS[metric]["unit"], facts=facts)
    have = [f for f in facts if f.value is not None]
    if not have:
        agg.error = _first_error(facts)
        return agg
    agg.winner = (max if highest else min)(have, key=lambda f: f.value)
    agg.value = agg.winner.value
    for f in facts:
        if f.value is None:
            agg.notes.append(f"{f.company} is not ranked: {f.error}")
    return agg


def derived_fourth_quarter(company, metric, year):
    """The fourth quarter of a flow metric: the full year minus the nine months
    ended September 30. No filing reports it directly (the 10-K gives the year),
    so the result says it is derived. Per-share amounts cannot be derived this
    way because they do not add up across periods."""
    company = company.upper()
    spec = METRICS.get(metric)
    fact = Fact(company=company, metric=metric, label=spec["label"] if spec else metric, period=f"FY{year} Q4 (derived)")
    if spec is None or spec["kind"] != "duration" or spec["unit"] != "USD":
        fact.error = "A fourth-quarter figure can only be derived for dollar amounts over a period, not for balances or per-share amounts."
        return fact
    con = connect()
    try:
        full = get_metric(company, metric, Period(year, None), con)
        nine = get_metric(company, metric, Period(year, 3, "ytd"), con)
    finally:
        con.close()
    fact.unit, fact.note = spec["unit"], spec["note"].get(company)
    if full.error or nine.error:
        fact.error = full.error or nine.error
        return fact
    fact.value = full.value - nine.value
    fact.concept, fact.period_end = full.concept, full.period_end
    fact.accession, fact.form, fact.filed = full.accession, full.form, full.filed
    fact.filing_period, fact.in_corpus = full.filing_period, full.in_corpus
    derivation = (f"Derived, not reported as a standalone figure: full-year {full.display()} minus the nine months "
                  f"ended September 30 ({nine.display()}, accession {nine.accession}).")
    fact.note = derivation if not fact.note else fact.note + " " + derivation
    return fact


def metric_cagr(company, metric, from_period, to_period, basis="quarter"):
    """Compound annual growth rate between two annual periods, in percent per year."""
    con = connect()
    try:
        a = get_metric(company, metric, from_period, con, basis)
        b = get_metric(company, metric, to_period, con, basis)
    finally:
        con.close()
    agg = Aggregate(kind="cagr", label=f"compound annual growth rate of {a.label.lower()}", unit="percent", facts=[a, b])
    err = _first_error([a, b])
    pa = from_period if isinstance(from_period, Period) else parse_period(from_period, basis)
    pb = to_period if isinstance(to_period, Period) else parse_period(to_period, basis)
    years = pb.year - pa.year
    if err:
        agg.error = err
    elif pa.quarter or pb.quarter:
        agg.error = "A compound annual growth rate needs full fiscal years, not quarters."
    elif years < 1:
        agg.error = "The end year must be later than the start year."
    elif a.value <= 0 or b.value <= 0:
        agg.error = "A compound growth rate is not defined when a value is zero or negative."
    else:
        agg.value = Decimal(str((float(b.value / a.value) ** (1.0 / years) - 1) * 100))
        agg.notes.append(f"Computed over {years} year{'s' if years > 1 else ''}: (end / start) ^ (1 / {years}) - 1.")
    return agg


def company_difference(metric, period, first, second, basis="quarter"):
    """first minus second for the same metric and period, for example how much
    larger one company's net income was than another's."""
    con = connect()
    try:
        a = get_metric(first, metric, period, con, basis)
        b = get_metric(second, metric, period, con, basis)
    finally:
        con.close()
    agg = Aggregate(kind="difference", label=f"{METRICS[metric]['label'].lower()}: {first.upper()} minus {second.upper()}",
                    unit=METRICS[metric]["unit"], facts=[a, b])
    err = _first_error([a, b])
    if err:
        agg.error = err
    else:
        agg.value = a.value - b.value
    return agg


def citation(fact):
    """A one-line source for a value, in the same spirit as the RAG citations."""
    if fact.error:
        return fact.error
    where = "also searchable in the RAG corpus" if fact.in_corpus else "outside the RAG corpus"
    return (f"{fact.company} {fact.form} {fact.filing_period}, XBRL concept us-gaap:{fact.concept}, "
            f"accession {fact.accession}, filed {fact.filed} ({where})")
