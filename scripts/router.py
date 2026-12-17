"""
router.py

Level 2, step 6: decide how a question is answered.

    question
      -> rules read the company, metric, periods and question shape
      -> if the rules are unsure about the shape, a small model fills it in
         from a fixed list; every field it returns is checked against the
         dictionary and against the question text
      -> route:
           template   fixed, tested queries (structured_tools.py)
           sql        model-written SQL with guardrails (sql_agent.py), shown with its query
           rag        passage search over the 36 filings (ask.py)
           decline    the question names something we do not cover

Routing policy
  * Another company is named              -> decline (only JPM, GE and SPG are covered)
  * Wording the structured data cannot hold (segments, FFO, headcount,
    occupancy, risk discussion ...)       -> rag
  * Company, metric, periods and shape all found -> template
  * A calculation over periods or companies on a metric outside the
    dictionary                            -> sql
  * Everything else (no period, descriptive questions) -> rag

Years outside FY2023 to FY2025 are answered from the structured data when a
template can do it, and the answer says so. The RAG side keeps its own
out-of-range refusal.

Usage:
    python3 scripts/router.py "What was GE's revenue growth from 2024 to 2025?"
    python3 scripts/router.py --route-only "..."     # show the decision, run nothing
    python3 scripts/router.py                        # interactive
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import derived
import structured_tools as st
from query_filters import COMPANY_PATTERNS, CORPUS_YEARS, _find_quarters, _find_years

ALL_COMPANIES = ("JPM", "GE", "SPG")
SHAPES = ("value", "series", "change", "compare", "rank", "best_period",
          "average", "combined", "ratio", "count", "difference", "cagr", "yearly",
          "sum", "avg_companies", "share", "multiple", "rank_change", "count_companies", "ratio_table", "count_exceeding")
LLM_MODEL = "llama3.1:8b"

# Everyday phrases that the metric dictionary does not list.
EXTRA_ALIASES = {
    "operating_cash_flow": ["net cash from operating activities", "cash provided by operating activities",
                            "operating cash"],
    "revenue": ["total net revenue", "net sales", "top line", "bring in", "brought in"],
    "net_income": ["ni", "bottom line"],
    "eps_diluted": ["diluted net income per share", "net income per diluted share", "diluted net income per common share"],
    "eps_basic": ["basic net income per share", "net income per basic share"],
    "stockholders_equity": ["total stockholders equity", "total shareholders equity"],
}

OTHER_COMPANIES = re.compile(
    r"\b(apple|microsoft|amazon|alphabet|google|meta|tesla|nvidia|netflix|walmart|boeing|honeywell|siemens|"
    r"goldman sachs|morgan stanley|bank of america|citigroup|citi|wells fargo|blackrock|berkshire|"
    r"general motors|ford|exxon|chevron|prologis|realty income|public storage|macerich|kimco|"
    r"vornado|boston properties|ge vernova|vernova|ge healthcare|ge appliances|truist|pnc|u\.?s\.? bancorp|"
    r"capital one|american express|charles schwab|state street|fifth third)\b", re.IGNORECASE)

# A possessive proper noun ("Truist's total assets") that is not one of the three companies.
_POSSESSIVE_NAME = re.compile(r"\b([A-Z][A-Za-z&\.\-]*(?: [A-Z][A-Za-z&\.\-]*){0,2})[’']s\b")
_NOT_A_COMPANY = {"what", "who", "how", "where", "when", "there", "here", "it", "that", "company", "corporation", "registrant", "bank", "firm", "year", "today", "december", "march", "june",
                  "september", "january", "february", "april", "may", "july", "august", "october", "november"}

# A request for a prediction: the filings only report what has happened.
FORECAST = re.compile(r"^\s*(?:will|what will|how much will|how will|who will|when will|would)\b|"
                      r"\b(?:forecast|predict)\w*\b", re.IGNORECASE)
FORECAST_MESSAGE = ("This agent reports what the filings and structured data show. It cannot predict or forecast "
                    "future results, dividends or prices.")

# Wording that points to content the structured data does not hold.
RAG_ONLY = re.compile(
    r"\b(segments?|ffo|funds from operations|employees?|headcount|occupancy|square f\w+|backlog|"
    r"charge-?offs?|net interest margin|margin|cet1|tier 1|return on|efficiency ratio|"
    r"employ\w*|properties|risks?|why|explain|describe|summari[sz]e|discuss\w*|strategy|outlook|guidance|"
    r"according|mention\w*|legal|litigation|regulat\w+|will|forecast\w*|predict\w*|projected|today)\b", re.IGNORECASE)

COMPUTATIONAL = re.compile(
    r"\b(average|mean|percent|percentage|growth|grow|grew|change|changed|increase\w*|decrease\w*|decline\w*|"
    r"highest|lowest|largest|smallest|total|combined|difference|how many (?:years|quarters|periods|times)|"
    r"ratio|compare|rank|"
    r"which (?:company|year|quarter)|exceed\w*|higher|lower|sum|median|standard deviation|variance|correlat\w*|"
    r"minus|subtract\w*|percentage points?)\b", re.IGNORECASE)

SUPERLATIVE_HIGH = re.compile(r"\b(highest|largest|greatest|biggest|most|top|maximum)\b")
SUPERLATIVE_LOW = re.compile(r"\b(lowest|smallest|least|fewest|minimum|bottom)\b")


# ----------------------------------------------------------------------------
# The plan
# ----------------------------------------------------------------------------
@dataclass
class Plan:
    shape: Optional[str] = None
    companies: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    periods: list = field(default_factory=list)       # list of st.Period
    basis: str = "quarter"
    highest: bool = True
    threshold: Optional[float] = None                 # millions for USD metrics, dollars for per share
    numerator: Optional[str] = None
    denominator: Optional[str] = None
    notes: list = field(default_factory=list)
    problems: list = field(default_factory=list)     # why the plan is not usable
    extraction: str = "rules"
    derived_q4: bool = False                          # fourth quarter = full year minus nine months
    ratio_name: Optional[str] = None                  # a named ratio such as net_margin (structured_tools.RATIOS)
    ratio_unit: str = "percent"                       # "percent" or "multiple"
    select: Optional[str] = None                      # "highest" or "lowest" for a ratio table
    by: str = "dollars"                               # rank_change: rank by "dollars" or "percent"
    direction: str = "increase"                       # count_companies: companies whose figure rose or fell

    @property
    def complete(self):
        return self.shape in SHAPES and not self.problems

    def describe(self):
        return {"shape": self.shape, "companies": self.companies, "metrics": self.metrics,
                "periods": [str(p) for p in self.periods], "basis": self.basis,
                "highest": self.highest, "threshold": self.threshold,
                "numerator": self.numerator, "denominator": self.denominator,
                "extraction": self.extraction, "derived_q4": self.derived_q4, "ratio_name": self.ratio_name,
                "select": self.select, "by": self.by, "direction": self.direction, "problems": self.problems}


@dataclass
class Routed:
    question: str
    route: str                      # template, sql, rag, decline
    reason: str
    plan: Optional[Plan] = None
    answer: Optional[str] = None
    sources: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    detail: object = None           # the template results, SqlResult or RAG record
    parts: list = field(default_factory=list)   # for a split question: [(sub_question, route), ...]
    fallback: str = ""              # for an agent question: the route used if the agent does not finish
    agent_result: object = None     # the agent's attempt when it was used (finished or not)
    verification: list = field(default_factory=list)   # what the Level 5 verifier checked


# ----------------------------------------------------------------------------
# Reading the question
# ----------------------------------------------------------------------------
def _normalise(text):
    t = text.lower().replace("’", "'")
    t = re.sub(r"'s\b", "", t)
    return t.replace("'", "")


def find_companies(question):
    """Companies in order of first mention; all three when the question says 'each company'."""
    found = []
    for name, rx in COMPANY_PATTERNS.items():
        m = rx.search(question)
        if m:
            found.append((m.start(), name))
    names = [n for _, n in sorted(found)]
    if re.search(r"\b(all three|each of the three|three companies|each company|every company|"
                 r"the companies|these companies|all companies|which company|which of the)\b", question, re.IGNORECASE):
        return list(ALL_COMPANIES) if not names else names + [c for c in ALL_COMPANIES if c not in names]
    return names


def find_ratio_name(question):
    """A named ratio (net margin, return on equity ...) in the question, as (key, matched text) or None."""
    text = _normalise(question)
    best = None
    for key, spec in st.RATIOS.items():
        for alias in spec["aliases"]:
            m = re.search(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", text)
            if m and (best is None or len(alias) > len(best[1])):
                best = (key, alias)
    return best


RATIO_PHRASE = re.compile(r"(?<![A-Za-z])(?:" + "|".join(sorted((re.escape(a) for spec in st.RATIOS.values() for a in spec["aliases"]),
                                                                  key=len, reverse=True)) + r")(?![A-Za-z])", re.IGNORECASE)


def find_metrics(question):
    """Metrics in order of first mention. Longest phrases are matched first so
    'earnings per share' is not read as 'earnings'."""
    text = _normalise(question)
    phrases = []
    for key, spec in st.METRICS.items():
        for alias in spec["aliases"] + EXTRA_ALIASES.get(key, []):
            phrases.append((alias, key))
    phrases.sort(key=lambda p: -len(p[0]))
    taken = [False] * len(text)
    hits = []
    for alias, key in phrases:
        for m in re.finditer(r"(?<![a-z])" + re.escape(alias) + r"s?(?![a-z])", text):
            if not any(taken[m.start():m.end()]):
                for i in range(m.start(), m.end()):
                    taken[i] = True
                hits.append((m.start(), key))
    ordered = []
    for _, key in sorted(hits):
        if key not in ordered:
            ordered.append(key)
    return ordered


def _year_range(text, years):
    """Expand 'from 2023 to 2025', 'between 2023 and 2025' and '2023-2025' to every year."""
    m = re.search(r"\b(20\d{2})\s*(?:to|through|thru|-|and)\s*(20\d{2})\b", text)
    if m and re.search(r"from|between|through|thru|-|to", text[max(0, m.start() - 12):m.end()]):
        a, b = int(m.group(1)), int(m.group(2))
        if a < b and (b - a) <= 15:
            return list(range(a, b + 1))
    return years


def find_periods(question, shape_hint=None):
    """Returns (periods, basis, notes). Periods are st.Period objects."""
    text = _normalise(question)
    notes = []
    years = _find_years(question)
    quarters = _find_quarters(question)

    if re.search(r"first (?:three|3) quarters|each of the (?:first )?(?:three|3) quarters", text):
        quarters = [1, 2, 3]
    elif re.search(r"\b(each|every) quarter\b|\bby quarter\b|\bquarterly\b", text):
        quarters = [1, 2, 3]
        notes.append("Quarters 1 to 3 come from the 10-Q filings; the fourth quarter has no 10-Q of its own.")

    if not years and re.search(r"\b(last|past|previous) (?:three|3) (?:fiscal )?years\b|\beach year\b|\bevery year\b|"
                               r"\ball three years\b|\bthree years\b", text):
        years = [2023, 2024, 2025]
        notes.append("'Last three years' is read as fiscal 2023 to 2025, the years in the filings.")

    basis = "quarter"
    if re.search(r"six months|nine months|year.to.date|\bytd\b|first half", text):
        basis = "ytd"
        if not quarters:
            quarters = [2] if re.search(r"six months|first half", text) else [3]

    if shape_hint in ("series", "average", "count", "best_period", "yearly", "sum", "ratio_table", "count_exceeding"):
        years = _year_range(text, years)
    if not years:
        return [], basis, notes
    years = sorted(set(years)) if shape_hint != "change" else years

    periods = []
    if len(quarters) > 1 and len(years) > 1:
        return [], basis, notes + ["several quarters and several years in one question"]
    if quarters:
        for y in years:
            for q in quarters:
                periods.append(st.Period(y, None if q == 4 else q, basis))
    else:
        periods = [st.Period(y, None, basis) for y in years]
    return periods, basis, notes


def find_threshold(text):
    m = re.search(r"(?:exceed\w*|above|more than|over|greater than|higher than|at least)\s*\$?\s*([\d][\d,\.]*)\s*"
                  r"(trillion|billion|million|thousand|per share)?", text)
    if not m:
        return None, None
    num = float(m.group(1).replace(",", "").rstrip("."))
    unit = (m.group(2) or "").lower()
    return num, unit


def detect_shape(question, companies, metrics, periods, text, named_ratio=False):
    """The question shape according to the rules, or None when they cannot tell."""
    superl = SUPERLATIVE_HIGH.search(text) or SUPERLATIVE_LOW.search(text)
    ratio_phrase = re.search(r"what (?:percent|percentage|share|fraction) of|as an? (?:percent|percentage|share) of|"
                             r"\bratio of\b", text)
    if re.search(r"\bhow many of the (?:three )?companies\b", text) and len(periods) >= 2:
        return "count_companies"
    if re.search(r"\bin how many\b|\bhow many (?:of the )?(?:fiscal )?(?:years|quarters|periods)\b", text) \
            and re.search(r"exceed|above|more than|over|greater than|higher than|at least", text):
        return "count_exceeding" if len(metrics) >= 2 else "count"
    if len(companies) >= 2 and len(periods) == 1 and len(metrics) == 1 and re.search(
            r"\b(?:share|portion|fraction|percent\w*)\b[^?]*\bcombined\b", text):
        return "share"
    if len(periods) >= 2 and re.search(
            r"\btotal of\b|\bsum of\b|\bin total\b|\baltogether\b|\bcumulative\b|\bcombined\b|\badd up\b", text):
        return "sum"
    if len(periods) >= 2 and re.search(r"compound(?:ed)? annual|\bcagr\b", text):
        return "cagr"
    if len(periods) >= 2 and len(companies) <= 1 and re.search(r"\b(?:every|each) (?:fiscal )?(?:year|quarter)\b", text) \
            and re.search(r"\bgrow\w*|\bgrew\b|\bincrease\w*|\bdecrease\w*|\bdecline\w*|\brise\b|\brose\b|\bfall\w*|\bfell\b|"
                          r"\bdrop\w*|\bimprove\w*|\bhigher\b|\blower\b|\bchange\w*", text):
        return "yearly"
    if named_ratio or (ratio_phrase and len(metrics) >= 2):
        if len(companies) <= 1 and len(periods) == 1 and not named_ratio:
            return "ratio"
        return "ratio_table"
    if re.search(r"\bwhich (?:fiscal )?(?:year|quarter|period)\b", text) and superl:
        return "best_period"
    if len(periods) >= 2 and len(companies) <= 1 and re.search(
            r"as an? multiple of|\bmultiple of\b|\bhow many times\b|\btimes (?:its|the|their)\b", text):
        return "multiple"
    if re.search(r"\baverage\b|\bmean\b", text) and len(periods) > 1:
        return "average"
    if re.search(r"\baverage\b|\bmean\b", text) and len(periods) == 1 and len(companies) >= 2:
        return "avg_companies"
    if re.search(r"\bcombined\b|\btogether\b|\bsum of\b|\baggregate\b", text) and len(companies) >= 2:
        return "combined"
    if len(companies) == 2 and len(periods) == 1 and re.search(
            r"how much (?:higher|more|greater|larger|bigger|lower|less|smaller)|by how (?:much|many)|"
            r"\bdifference between\b|\bexceed\w*", text):
        return "difference"
    if len(companies) >= 2 and len(periods) == 1:
        return "rank" if superl else "compare"
    if re.search(r"\bwhich (?:company|of the)\b", text) and superl and len(periods) == 1:
        return "rank"
    if len(periods) >= 2 and re.search(
            r"\bgrow\w*|\bgrew\b|\bincrease\w*|\bdecrease\w*|\bdecline\w*|\bchange\w*|\bdiffer\w*|\bhigher\b|\blower\b|"
            r"\brise\b|\brose\b|\bfell\b|\bdrop\w*|\bversus\b|\bvs\b|compare[sd]? (?:to|with)|\bup from\b|\bdown from\b", text):
        if len(companies) >= 2 and (superl or re.search(r"\bfastest\b|\bslowest\b|\bmost\b", text)):
            return "rank_change"
        return "change"
    if len(periods) >= 2 and re.search(r"\beach\b|\blist\b|\bevery\b|\bby year\b|\bover time\b|\btrend\b|"
                                       r"\bfor (?:fiscal )?(?:20\d{2}|q\d)", text):
        return "series"
    if len(periods) == 1:
        return "value"
    if len(periods) >= 2 and len(companies) == 1 and len(metrics) == 1:
        return "series"
    return None


def build_plan(question, shape_override=None, metrics_override=None, extraction="rules"):
    text = _normalise(question)
    plan = Plan(extraction=extraction)
    plan.companies = find_companies(question)
    plan.metrics = metrics_override or find_metrics(question)
    superl_low = SUPERLATIVE_LOW.search(text) is not None
    plan.highest = not superl_low

    named = None if metrics_override else find_ratio_name(question)
    if named:
        spec = st.RATIOS[named[0]]
        plan.ratio_name, plan.ratio_unit = named[0], spec["unit"]
        plan.numerator, plan.denominator = spec["num"], spec["den"]
        plan.metrics = [spec["num"], spec["den"]]
        plan.notes.append(f"{spec['label']}: {spec['note']}")

    first = shape_override or detect_shape(
        question, plan.companies, plan.metrics, find_periods(question, None)[0], text, bool(named))
    periods, plan.basis, notes = find_periods(question, shape_override or first)
    plan.periods, plan.notes = periods, plan.notes + notes
    plan.shape = shape_override or detect_shape(question, plan.companies, plan.metrics, periods, text, bool(named))

    # --- completeness checks: any problem keeps the plan from running a template
    if not plan.metrics:
        plan.problems.append("no metric from the dictionary was found")
    if not plan.periods:
        plan.problems.append("no period was found")
    if plan.shape is None:
        plan.problems.append("the question shape is unclear")
    elif plan.shape not in SHAPES:
        plan.problems.append("this question shape has no template")
    if plan.shape in ("value", "series", "change", "average", "best_period", "count", "ratio", "sum", "multiple",
                      "count_exceeding", "ratio_table") and not plan.companies:
        plan.problems.append("no company was named")
    if plan.shape in ("avg_companies", "share", "rank_change", "count_companies") and not plan.companies:
        plan.companies = list(ALL_COMPANIES)
    if plan.shape in ("rank", "compare", "combined") and not plan.companies:
        plan.companies = list(ALL_COMPANIES)
    if plan.shape in ("rank", "compare", "combined", "average", "best_period", "count", "difference", "sum",
                      "avg_companies", "share", "multiple", "rank_change", "count_companies") and len(plan.metrics) != 1:
        plan.problems.append("this shape needs exactly one metric")
    if plan.shape in ("sum", "multiple", "avg_companies", "share", "rank_change", "count_companies", "count_exceeding"):
        need = {"sum": 2, "multiple": 2, "rank_change": 2, "count_companies": 2, "count_exceeding": 2}.get(plan.shape, 1)
        if plan.shape in ("avg_companies", "share"):
            if len(plan.periods) != 1:
                plan.problems.append("this shape needs one period")
        elif len(plan.periods) < need:
            plan.problems.append(f"this shape needs at least {need} periods")
        if plan.shape in ("avg_companies", "share", "rank_change", "count_companies") and len(plan.companies) < 2:
            plan.problems.append("this shape needs at least two companies")
        if plan.shape in ("multiple", "count_exceeding") and len(plan.companies) != 1:
            plan.problems.append("this shape works on one company")
        if plan.shape == "multiple" and len(plan.periods) != 2:
            plan.problems.append("a multiple compares exactly two periods")
        if plan.shape == "count_exceeding" and len(plan.metrics) != 2:
            plan.problems.append("this shape needs exactly two metrics")
        if plan.shape == "rank_change":
            plan.by = "percent" if re.search(r"percent|%|\brate\b|fastest|slowest|relative", text) else "dollars"
            plan.highest = not re.search(r"\bfell\b|declin\w*|shrank|dropped|decreas\w*|lowest|slowest|smallest|least", text)
        if plan.shape == "count_companies":
            plan.direction = "decrease" if re.search(r"\blower\b|\bfell\b|declin\w*|decreas\w*|dropped|\bless\b", text) else "increase"
    if plan.shape in ("ratio", "ratio_table") and not plan.ratio_name and len(plan.metrics) == 2:
        a, b = plan.metrics
        if re.search(r"what (?:percent|percentage|share|fraction) of", text):
            plan.numerator, plan.denominator = b, a
        else:
            plan.numerator, plan.denominator = a, b
        if re.search(r"as an? multiple|\btimes\b", text):
            plan.ratio_unit = "multiple"
    if plan.shape == "ratio_table":
        if len(plan.metrics) != 2:
            plan.problems.append("a ratio needs exactly two metrics")
        if re.search(r"highest|largest|greatest|biggest|\bmost\b|\btop\b|maximum|higher|greater|larger|bigger|better", text):
            plan.select = "highest"
        elif re.search(r"lowest|smallest|least|fewest|minimum|bottom|lower|smaller|worse", text):
            plan.select = "lowest"
        if plan.select and len(plan.companies) * len(plan.periods) < 2:
            plan.select = None
    if plan.shape == "difference" and len(plan.companies) != 2:
        plan.problems.append("a difference needs exactly two companies")
    if plan.shape == "ratio":
        if len(plan.metrics) != 2:
            plan.problems.append("a ratio needs exactly two metrics")
        else:
            a, b = plan.metrics
            if re.search(r"what (?:percent|percentage|share|fraction) of", text):
                plan.numerator, plan.denominator = b, a          # "what percentage of revenue was net income"
            else:
                plan.numerator, plan.denominator = a, b          # "net income as a percentage of assets"
        if len(plan.periods) != 1:
            plan.problems.append("a ratio needs one period")
    if plan.shape in ("value", "compare", "rank", "combined", "difference") and len(plan.periods) != 1:
        plan.problems.append("this shape needs one period")
    if plan.shape == "change" and len(plan.periods) < 2:
        plan.problems.append("a change needs two periods")
    if plan.shape in ("rank", "compare", "combined") and len(plan.companies) > 1 and len(plan.metrics) != 1:
        plan.problems.append("this shape needs exactly one metric")
    if plan.shape == "count":
        num, unit = find_threshold(text)
        spec = st.METRICS.get(plan.metrics[0]) if plan.metrics else None
        if num is None or spec is None:
            plan.problems.append("no threshold was found")
        elif spec["unit"] == "USD":
            factor = {"trillion": 1e6, "billion": 1e3, "million": 1.0, "thousand": 1e-3}.get(unit)
            if factor is None:
                plan.problems.append("the threshold has no unit (million or billion)")
            else:
                plan.threshold = num * factor
        else:
            plan.threshold = num
        if re.search(r"\b(below|under|less than|fewer)\b", text):
            plan.problems.append("only 'above' thresholds are supported")
    # Wording a single template would answer only in part, or answer with the wrong figure. These questions
    # are left to the agent (or the SQL fallback) instead of a template that returns something else.
    if plan.shape not in ("ratio", "ratio_table", "share", "multiple") and len(plan.metrics) < 2 and re.search(
            r"what (?:percent|percentage|share|fraction) of|as an? (?:percent|percentage|share|multiple|fraction) of|"
            r"\bratio of\b|\brelative to\b", text):
        plan.problems.append("a ratio against a figure outside the metric dictionary")
    if plan.shape in ("compare", "rank", "combined") and re.search(r"\baverage\b|\bmean\b", text):
        plan.problems.append("an average across companies has no template")
    if plan.shape == "change" and len(plan.companies) > 1 and (SUPERLATIVE_HIGH.search(text) or SUPERLATIVE_LOW.search(text)
                                                                or re.search(r"\bfastest\b|\bslowest\b|\bmost\b", text)):
        plan.problems.append("ranking companies by a change has no template")
    if plan.shape != "count_companies" and re.search(r"\bhow many of the (?:three )?companies\b", text):
        plan.problems.append("counting companies needs two periods to compare")
    if plan.shape in ("cagr", "yearly"):
        if len(plan.companies) != 1 or len(plan.metrics) != 1:
            plan.problems.append("this shape needs one company and one metric")
        if any(p.quarter for p in plan.periods):
            plan.problems.append("this shape works on full fiscal years")
    # No 10-Q covers the fourth quarter, so a three-month figure is derived (full year minus nine months).
    # That works for one dollar figure in one quarter; anything else about Q4 is left to the other routes.
    if re.search(r"\bq4\b|fourth quarter", text):
        durations = [m for m in plan.metrics if st.METRICS[m]["kind"] == "duration"]
        if durations:
            if plan.shape == "value" and len(plan.periods) == 1 and len(durations) == len(plan.metrics) \
                    and all(st.METRICS[m]["unit"] == "USD" for m in durations) and len(plan.companies) == 1:
                plan.derived_q4 = True
            else:
                plan.problems.append("a fourth-quarter figure can only be derived for one dollar amount at a time")
    if plan.shape in ("best_period", "count", "ratio", "average") and len(plan.companies) > 1:
        plan.problems.append("this shape works on one company at a time")
    if re.search(r"\bmedian\b|standard deviation|\bvariance\b|correlat\w*|volatil\w*|\bminus\b|\bsubtract\w*|"
                 r"percentage points?|\bweighted\b|moving average|regression", text):
        plan.problems.append("a calculation without a template")
    return plan


# ----------------------------------------------------------------------------
# Mixed questions: "<filings-only figure> and <database figure>"
# ----------------------------------------------------------------------------
_PREPOSITION = re.compile(r"\s+(?:at|in|for|as of|during|over|from|on|by|across)\s+", re.IGNORECASE)
_PERIOD_WORD = re.compile(r"20\d{2}|\bQ[1-4]\b|quarter|March|June|September|December", re.IGNORECASE)
_POSSESSIVE = re.compile(r"^(?:\s+(?:Chase|Group|Property Group|Electric|Aerospace))*[\u2019']s\s+")
_DETERMINER = re.compile(r"^(?:its|their|his|her|the)\s+", re.IGNORECASE)


def _period_tail(body):
    """The trailing period phrase ('at December 31, 2025', 'in 2025'), or ''."""
    for m in reversed(list(_PREPOSITION.finditer(body))):
        rest = body[m.end():]
        if _PERIOD_WORD.search(rest) and len(rest) < 60 and not re.search(r",\s|\sand\s", rest.replace(", 20", " 20")):
            return body[m.start():]
    return ""


def split_question(question):
    """Split "<company>'s <A>, <B> and <C> <period>" into one question per figure when
    exactly one figure needs the filings and every other figure is a database metric.
    Returns [(sub_question, expected_route)] or None. Anything the rules cannot place
    with confidence is left whole."""
    companies = find_companies(question)
    if len(companies) != 1:
        return None
    m = COMPANY_PATTERNS[companies[0]].search(question)
    poss = _POSSESSIVE.match(question[m.end():]) if m else None
    if not poss:
        return None
    head = question[:m.end() + poss.end()].rstrip()
    body = question[m.end() + poss.end():].rstrip("?. ")
    tail = _period_tail(body)
    core = body[:len(body) - len(tail)] if tail else body
    phrases = [_DETERMINER.sub("", p.strip()) for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", core) if p.strip()]
    if len(phrases) < 2:
        return None
    kinds = []
    for phrase in phrases:
        has_metric, needs_filings = bool(find_metrics(phrase)), bool(RAG_ONLY.search(phrase))
        kinds.append("database" if has_metric and not needs_filings else "filings" if needs_filings and not has_metric else None)
    if None in kinds or kinds.count("filings") != 1 or "database" not in kinds:
        return None
    subs = [f"{head} {p}{tail}?" for p in phrases]
    wanted = ["template" if k == "database" else "rag" for k in kinds]
    if all(route(sq, use_model=False).route == w for sq, w in zip(subs, wanted)):
        return list(zip(subs, wanted))
    return None


# ----------------------------------------------------------------------------
# Model backup: choose the shape only
# ----------------------------------------------------------------------------
BACKUP_PROMPT = f"""You classify questions about company financial figures. Reply with one JSON object only:
{{"shape": one of {list(SHAPES)}, "metrics": [metric keys from the list], "highest": true or false}}

Shapes:
 value: one figure for one period.  series: the same figure for several periods.
 change: difference or growth between two periods.  compare: one figure for several companies.
 difference: how much larger one company's figure is than another's.
 cagr: compound annual growth rate between two years.  yearly: the change in every year of a range.
 rank: which company is highest or lowest.  best_period: which year or quarter is highest or lowest.
 average: mean over several periods.  combined: sum over several companies.
 ratio: one figure as a percent of another.  count: in how many periods a figure exceeds a threshold.

Metric keys: {list(st.METRICS)}
If the question does not fit, use {{"shape": null}}."""


def model_backup(question, ask_model=None, model=LLM_MODEL):
    """Returns (shape, metrics) or (None, None). Anything outside the fixed lists is discarded."""
    try:
        if ask_model is None:
            from generate import call_ollama
            payload_messages = [{"role": "system", "content": BACKUP_PROMPT}, {"role": "user", "content": question}]
            raw = call_ollama(payload_messages, model=model, num_ctx=2048)["message"]["content"]
        else:
            raw = ask_model([{"role": "system", "content": BACKUP_PROMPT}, {"role": "user", "content": question}])
        data = json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group(0))
    except Exception:
        return None, None, True
    shape = data.get("shape")
    metrics = [m for m in (data.get("metrics") or []) if m in st.METRICS]
    if shape not in SHAPES:
        return None, None, bool(data.get("highest", True))
    return shape, metrics or None, bool(data.get("highest", True))


# ----------------------------------------------------------------------------
# Running a template
# ----------------------------------------------------------------------------
def run_plan(plan):
    """Runs the template for a complete plan. Returns a list of result objects."""
    s, ms, cs, ps, basis = plan.shape, plan.metrics, plan.companies, plan.periods, plan.basis
    out = []
    if s == "value":
        for c in cs:
            for m in ms:
                if plan.derived_q4:
                    out.append(st.derived_fourth_quarter(c, m, ps[0].year))
                else:
                    out.append(st.get_metric(c, m, ps[0], basis=basis))
    elif s == "cagr":
        ordered = sorted(ps, key=lambda p: p.year)
        out.append(st.metric_cagr(cs[0], ms[0], ordered[0], ordered[-1], basis))
    elif s == "yearly":
        ordered = sorted(ps, key=lambda p: (p.year, p.quarter or 4))
        for a, b in zip(ordered, ordered[1:]):
            out.append(st.metric_change(cs[0], ms[0], a, b, basis=basis))
    elif s == "series":
        for c in cs:
            for m in ms:
                out.extend(st.metric_series(c, m, ps, basis=basis))
    elif s == "change":
        for c in cs:
            for m in ms:
                if len(ps) > 2:     # show every period, then the change from the first to the last
                    out.extend(st.metric_series(c, m, ps, basis=basis))
                out.append(st.metric_change(c, m, ps[0] if ps[0].year <= ps[-1].year else ps[-1],
                                            ps[-1] if ps[0].year <= ps[-1].year else ps[0], basis=basis))
    elif s == "difference":
        out.append(st.company_difference(ms[0], ps[0], cs[0], cs[1], basis))
    elif s in ("sum", "avg_companies", "share", "multiple", "rank_change", "count_companies", "ratio_table", "count_exceeding"):
        ordered = sorted(ps, key=lambda p: (p.year, p.quarter or 4))
        if s == "sum":
            out.append(derived.total(cs, ms[0], ps, basis))
        elif s == "avg_companies":
            out.append(derived.average_companies(cs, ms[0], ps[0], basis))
        elif s == "share":
            out.append(derived.share_of_total(cs[0], cs, ms[0], ps[0], basis))
        elif s == "multiple":
            out.append(derived.multiple_of(cs[0], ms[0], ordered[0], ordered[-1], basis))
        elif s == "rank_change":
            out.append(derived.rank_by_change(cs, ms[0], ordered[0], ordered[-1], plan.by, plan.highest, basis))
        elif s == "count_companies":
            out.append(derived.count_companies(cs, ms[0], ordered[0], ordered[-1], plan.direction, basis))
        elif s == "ratio_table":
            label = st.RATIOS[plan.ratio_name]["label"] if plan.ratio_name else ""
            out.append(derived.ratio_table(cs, plan.numerator, plan.denominator, ordered, plan.ratio_unit, plan.select, label, basis))
        elif s == "count_exceeding":
            out.append(derived.count_exceeding(cs[0], ms[0], ms[1], ordered, basis))
    elif s == "compare":
        out.extend(st.compare_companies(ms[0], ps[0], cs, basis))
    elif s == "rank":
        out.append(st.rank_companies(ms[0], ps[0], cs, plan.highest, basis))
    elif s == "best_period":
        out.append(st.best_period(cs[0], ms[0], ps, plan.highest, basis))
    elif s == "average":
        out.append(st.metric_average(cs[0], ms[0], ps, basis))
    elif s == "combined":
        out.append(st.combined_total(ms[0], ps[0], cs, basis))
    elif s == "ratio":
        out.append(st.metric_ratio(cs[0], plan.numerator, plan.denominator, ps[0], basis))
    elif s == "count":
        out.append(st.count_periods_above(cs[0], ms[0], ps, plan.threshold, basis))
    return out


def _facts_of(result):
    if isinstance(result, st.Fact):
        return [result]
    if isinstance(result, st.Change):
        return [result.start, result.end]
    return list(result.facts)


def render_template(plan, results):
    """Answer text and source lines for the template results."""
    lines, notes, facts = [], [], []
    for r in results:
        if isinstance(r, st.Fact):
            facts.append(r)
            if r.error:
                lines.append(f"{r.company} {r.label.lower()}, {r.period}: {r.error}")
            else:
                lines.append(f"{r.company} {r.label.lower()}, {r.period}: {r.display()}")
                if r.note:
                    notes.append(f"{r.company}: {r.note}")
                if r.restated:
                    notes.append(f"{r.company} {r.period} was first reported as "
                                 f"{st.format_value(r.original_value, r.unit)} and later restated; the restated value is shown.")
        elif isinstance(r, st.Change):
            facts += [r.start, r.end]
            if r.error:
                lines.append(f"{r.company} {r.label.lower()}: {r.error}")
            else:
                lines.append(f"{r.company} {r.label.lower()} from {r.start.period} ({r.start.display()}) "
                             f"to {r.end.period} ({r.end.display()}): {r.display()}")
                notes.extend(r.notes)
                if r.start.note:
                    notes.append(f"{r.company}: {r.start.note}")
        else:
            facts += r.facts
            if r.error:
                lines.append(f"{r.label}: {r.error}")
                continue
            if getattr(r, "headline", ""):
                lines.append(r.headline)
                lines.extend("  " + x for x in r.rows)
                notes.extend(r.notes)
                continue
            if r.kind == "ratio":
                n, d = r.facts
                lines.append(f"{plan.companies[0]} {n.label.lower()} as a percent of {d.label.lower()}, {n.period}: "
                             f"{r.display()} ({n.display()} over {d.display()})")
            elif r.kind == "count":
                shown = ", ".join(f"{f.period}: {f.display()}" for f in r.facts)
                lines.append(f"{r.display()} of {len(r.facts)} periods above the threshold ({shown})")
            elif r.kind in ("best_period",):
                lines.append(f"{plan.companies[0]} {r.label}: {r.winner.period}, {r.winner.display()}")
                lines.append("All values: " + "; ".join(f"{f.period} {f.display()}" for f in r.facts))
            elif r.kind == "rank":
                lines.append(f"{r.label.capitalize()} in {r.winner.period}: {r.winner.company}, {r.winner.display()}")
                lines.append("All values: " + "; ".join(f"{f.company} {f.display()}" for f in r.facts if f.value is not None))
            elif r.kind == "difference":
                a, b = r.facts
                sign = "+" if r.value >= 0 else "-"
                lines.append(f"{a.company} minus {b.company}, {a.label.lower()}, {a.period}: "
                             f"{sign}{st.format_value(abs(r.value), r.unit)} "
                             f"({a.company} {a.display()}, {b.company} {b.display()})")
            elif r.kind == "cagr":
                a, b = r.facts
                lines.append(f"{plan.companies[0]} {r.label}, {a.period} to {b.period}: {r.display()} per year "
                             f"({a.display()} to {b.display()})")
            elif r.kind == "average":
                lines.append(f"{plan.companies[0]} {r.label}: {r.display()} "
                             f"(over {', '.join(f.period for f in r.facts)})")
            elif r.kind == "total":
                lines.append(f"{r.label.capitalize()}, {plan.periods[0]}: {r.display()} "
                             f"({'; '.join(f'{f.company} {f.display()}' for f in r.facts if f.value is not None)})")
            notes.extend(r.notes)
            for f in r.facts:
                if f.restated:
                    notes.append(f"{f.company} {f.period} was first reported as "
                                 f"{st.format_value(f.original_value, f.unit)} and later restated; the restated value is shown.")
    if plan.shape == "yearly":
        diffs = [r.difference for r in results if isinstance(r, st.Change) and r.difference is not None]
        if diffs and len(diffs) == len(results):
            word = {True: "higher than the period before in every period",
                    False: "lower than the period before in every period"}
            if all(d > 0 for d in diffs):
                lines.append("Summary: each period was " + word[True] + ".")
            elif all(d < 0 for d in diffs):
                lines.append("Summary: each period was " + word[False] + ".")
            else:
                lines.append(f"Summary: not every period rose; {sum(d > 0 for d in diffs)} of {len(diffs)} "
                             "changes were increases.")
    outside = sorted({p.year for p in plan.periods if p.year not in CORPUS_YEARS})
    if outside:
        notes.append(f"FY{', FY'.join(map(str, outside))} is outside the FY2023 to FY2025 filings that the document "
                     "search covers; the figure comes from the SEC structured data.")
    notes.extend(plan.notes)
    sources, seen = [], set()
    for f in facts:
        if f.value is not None:
            c = st.citation(f)
            if c not in seen:
                seen.add(c)
                sources.append(c)
    text = "\n".join(lines)
    if notes:
        text += "\n\nNotes:\n" + "\n".join(dict.fromkeys(notes))
    return text, sources


# ----------------------------------------------------------------------------
# The router
# ----------------------------------------------------------------------------
DECLINE_OTHER = ("This agent covers JPMorgan, GE and Simon Property Group only. "
                 "The company you named is not in the filings or the database.")
SQL_WARNING = ("Note: this result comes from a generated database query that has not been verified "
               "(such queries were correct about two times in three on fresh questions). Check the query.")


def _route(question, use_model=True, ask_model=None, use_agent=False):
    """Decide the route and build the plan. Runs nothing heavy. With use_agent, questions that would
    otherwise go to the SQL fallback, or that have a company, metric and period but no finished plan,
    go to the tool-calling agent (agent.py) instead."""
    if OTHER_COMPANIES.search(question):
        return Routed(question, "decline", "another company is named", flags=["not covered"], answer=DECLINE_OTHER)

    if FORECAST.search(question):
        return Routed(question, "decline", "a request for a prediction", flags=["forecast"], answer=FORECAST_MESSAGE)
    if not find_companies(question):
        for m in _POSSESSIVE_NAME.finditer(question):
            name = m.group(1)
            if name.lower() not in _NOT_A_COMPANY and m.start() > 0:
                return Routed(question, "decline", f"{name} is not one of the three companies",
                              flags=["not covered"], answer=DECLINE_OTHER)

    if RAG_ONLY.search(RATIO_PHRASE.sub(" ", question)):
        parts = split_question(question)
        if parts:
            return Routed(question, "split", "two figures, one from the filings and one from the database; "
                                             "each part is answered by its own route", parts=parts)
        return Routed(question, "rag", "wording points to content outside the structured data (segments, FFO, "
                                       "headcount, risk discussion and similar)")

    plan = build_plan(question)
    if plan.shape is None and plan.metrics and plan.periods and plan.companies and use_model:
        shape, metrics, highest = model_backup(question, ask_model)
        if shape:
            retry = build_plan(question, shape_override=shape, metrics_override=metrics or plan.metrics,
                               extraction="model")
            retry.highest = plan.highest if SUPERLATIVE_HIGH.search(_normalise(question)) or \
                SUPERLATIVE_LOW.search(_normalise(question)) else highest
            plan = retry
    if plan.complete:
        return Routed(question, "template", f"{plan.shape} question; company, metric and period found "
                                            f"({plan.extraction})", plan=plan)

    text = _normalise(question)
    has_scope = bool(_find_years(question) or _find_quarters(question) or plan.periods)
    if COMPUTATIONAL.search(text) and has_scope and (plan.companies or re.search(r"\bwhich company\b", text)):
        reason = "a calculation the templates do not cover: " + "; ".join(plan.problems or ["no template"])
        if use_agent:
            return Routed(question, "agent", reason, plan=plan, flags=["agent"], fallback="sql")
        return Routed(question, "sql", reason, plan=plan, flags=["generated query"])
    reason = "no complete structured plan: " + "; ".join(plan.problems)
    if use_agent and plan.metrics and plan.companies and plan.periods:
        return Routed(question, "agent", "the rules found company, metric and period but could not finish the plan: "
                      + "; ".join(plan.problems), plan=plan, flags=["agent"], fallback="rag")
    return Routed(question, "rag", reason, plan=plan)


def _trim(value, places):
    text = f"{value:,.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def format_sql_rows(columns, rows, max_rows=12):
    """Rows as 'column: value' lines, with units taken from the column name
    (a name with 'millions' is shown as $ million, 'percent' as %, 'per_share' as $ per share)."""
    lines = []
    for row in rows[:max_rows]:
        cells = []
        for name, v in zip(columns, row):
            low = str(name).lower()
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if "million" in low and abs(v) >= 1e8:
                    shown = f"${_trim(v / 1e6, 3)} million (the query returned dollars, not millions)"
                elif "million" in low:
                    shown = f"${_trim(v, 3)} million"
                elif "percent" in low or "pct" in low:
                    shown = f"{_trim(v, 2)}%"
                elif "per_share" in low or "eps" in low or "dividend" in low:
                    shown = f"${_trim(v, 2)} per share"
                elif abs(v) >= 1e6:
                    shown = f"{_trim(v, 0)} (in dollars as stored; about ${_trim(v / 1e6, 3)} million)"
                else:
                    shown = _trim(v, 4)
            else:
                shown = str(v)
            cells.append(f"{name}: {shown}")
        lines.append("  " + " | ".join(cells))
    if len(rows) > max_rows:
        lines.append(f"  ... {len(rows)} rows in total")
    return "\n".join(lines)


_rag_cache = {}


MULTI_PERIOD = re.compile(
    r"\b(over time|trend\w*|chang\w+|histor\w+|since|compar\w+|across|each year|every year|evolv\w+|"
    r"between|versus|vs\.?|year over year|from (?:one|the)\b)\b", re.IGNORECASE)
LATEST_YEAR = 2025
LATEST_NOTE = ("No period was named, so only the latest annual filing (FY2025 10-K) was searched. "
               "Name a year or quarter to search other filings.")


def default_to_latest(question):
    """A question that names no period and does not ask about change over time is about the present.
    Searching every filing mixes years (a 2023 answer next to a 2025 one), so the search is scoped to the
    latest annual filing by adding the year to the question text. The Level 1 retrieval code is not changed:
    it already filters by the year it finds in the question. Returns (question_for_search, note or None)."""
    from query_filters import detect_filters
    if os.environ.get("RAG_SCOPE") == "all":      # evaluation only: the behaviour before this change
        return question, None
    f = detect_filters(question)
    if f["fiscal_periods"] or f["filing_type"] or f["warnings"] or MULTI_PERIOD.search(question):
        return question, None
    return f"{question.rstrip(' ?.')} in FY{LATEST_YEAR}?", LATEST_NOTE


def run_rag(question, show_chunks=False):
    import ask
    if "models" not in _rag_cache:
        if not ask.preflight():
            raise RuntimeError("Qdrant or Ollama is not running")
        _rag_cache["models"] = ask.load_models()
    model, client, reranker = _rag_cache["models"]
    search_question, note = default_to_latest(question)
    retrieved = ask.retrieve_step(search_question, model, client, reranker)
    retrieved["question"] = search_question
    record = ask.generate_step(retrieved)
    record["question"] = question
    if note:
        record["scope_note"] = note
        if record.get("answer") and not record.get("refused"):
            record["answer"] = f"{record['answer']}\n\nNote: {note}"
    return record


def agent_sources(steps):
    """Source lines found in the agent's tool results."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "source" and isinstance(v, str):
                    out.append(v)
                elif k == "sources" and isinstance(v, list):
                    out.extend(str(i) for i in v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for i in x:
                walk(i)
    for st_ in steps:
        try:
            walk(json.loads(st_["result_text"]))
        except ValueError:
            pass
    return list(dict.fromkeys(out))


AGENT_WARNING = ("Note: this answer was written by a tool-calling agent (a model chose the tools). "
                 "Its numbers should come from tool results; the steps are listed.")


def route(question, use_model=True, ask_model=None, use_agent=False):
    """use_agent=\"all\" (evaluation only) sends every answerable question that names a company to the agent,
    so the agent with its calculator can be measured on questions the rules now answer themselves."""
    r = _route(question, use_model, ask_model, use_agent)
    if use_agent == "all" and r.route in ("template", "sql", "rag") and r.plan and r.plan.companies:
        return Routed(question, "agent", "evaluation: every answerable question goes to the agent",
                      plan=r.plan, flags=["agent"], fallback=r.route)
    return r


def _answer(question, use_model, ask_model, rag_fn, sql_fn, use_agent, agent_fn):
    r = route(question, use_model, ask_model, use_agent)
    if r.route == "agent":
        import agent
        run = agent_fn or (lambda q: agent.run_agent(q, rag_fn=rag_fn or run_rag, sql_fn=sql_fn))
        res = run(question)
        r.detail = res
        r.agent_result = res
        if res.finished and res.answer:
            steps = "\n".join(f"  {i}. {s['tool']}({json.dumps(s['args'])})" for i, s in enumerate(res.steps, 1))
            r.answer = f"{res.answer}\n\n{AGENT_WARNING}\nSteps:\n{steps}"
            if res.ungrounded:
                r.answer += f"\n\nWarning: these numbers were not found in any tool result: {res.ungrounded}."
                r.flags.append("ungrounded numbers")
            r.sources = agent_sources(res.steps)
        else:
            # the agent did not finish: use the route the router would have used without it
            fb = _answer(question, use_model, ask_model, rag_fn, sql_fn, False, agent_fn)
            fb.flags = fb.flags + ["agent did not finish; fallback used"]
            fb.agent_result = res
            return fb
    elif r.route == "split":
        subs = [answer(sq, use_model, ask_model, rag_fn, sql_fn, use_agent, agent_fn, True) for sq, _ in r.parts]
        r.detail = subs
        r.answer = "\n\n".join(f"Part {i} ({s.route}): {s.question}\n{s.answer}" for i, s in enumerate(subs, 1))
        r.sources = [x for s in subs for x in s.sources]
        r.flags = ["split question"] + [f for s in subs for f in s.flags]
    elif r.route == "template":
        results = run_plan(r.plan)
        r.detail = results
        r.answer, r.sources = render_template(r.plan, results)
        if all(getattr(x, "error", None) for x in results):
            r.flags.append("no value found")
    elif r.route == "sql":
        if sql_fn is None:
            import sql_agent
            sql_fn = sql_agent.answer_with_sql
        res = sql_fn(question)
        r.detail = res
        import sql_agent
        if res.declined:
            r.answer = f"The database cannot answer this: {res.reason}"
        elif res.reason:
            r.answer = f"The generated query could not be completed safely: {res.reason}"
        elif not res.rows:
            r.answer = ("The generated query ran but returned no rows, so the database gives no answer to this "
                        f"question.\n\nQuery: {res.sql}")
            r.flags.append("no rows")
        else:
            r.answer = (format_sql_rows(res.columns, res.rows).strip() + "\n\n" + SQL_WARNING
                        + f"\nQuery ({res.attempts} attempt{'s' if res.attempts != 1 else ''}): {res.sql}")
            r.sources = ["SEC XBRL company facts (generated query)"]
    elif r.route == "rag":
        record = (rag_fn or run_rag)(question)
        r.detail = record
        r.answer = record["answer"]
        r.sources = [f"[{s['tag']}] {s['company']} {s['filing_type']}" for s in record.get("sources", [])] \
            if record.get("sources") else []
    return r


def answer(question, use_model=True, ask_model=None, rag_fn=None, sql_fn=None, use_agent=False, agent_fn=None, verify=True):
    """Route, answer, then verify (Level 5). verify=False gives the Level 4 behaviour."""
    if verify:
        import verifier
        pv = verifier.check_premise(question)
        if pv.status == "contradicted":
            r = Routed(question, "template", "verifier: the question's premise contradicts the database")
            r.answer = pv.corrected_answer
            r.flags = ["false premise corrected"]
            r.sources = []
            r.verification = pv.checks
            return r
    r = _answer(question, use_model, ask_model, rag_fn, sql_fn, use_agent, agent_fn)
    if verify:
        _verify(r)
    return r


def _verify(r):
    """Figure and citation checks on model-written answers (not on templates or splits)."""
    import verifier
    checks = []
    if r.route in ("sql", "rag", "agent") and r.answer:
        v = verifier.check_figure(r.question, r.answer)
        checks += v.checks
        if v.status == "mismatch":
            r.answer = f"{r.answer}\n\nVerification: {v.message}"
            r.flags.append("figure contradicts database")
    if r.route == "rag" and r.answer and r.sources:
        v = verifier.check_citations(r.answer, r.sources)
        checks += v.checks
        if v.status == "mismatch":
            r.answer = f"{r.answer}\n\nVerification: {v.message}"
            r.flags.append("unmatched citation")
    r.verification = checks


def print_routed(r, route_only=False):
    print(f"\nQuestion: {r.question}")
    print(f"Route: {r.route.upper()} ({r.reason})")
    if r.plan:
        print("Plan: " + json.dumps(r.plan.describe()))
    if route_only:
        return
    if r.answer:
        print(f"\nAnswer:\n{r.answer}")
    if r.sources:
        print("\nSources:")
        for s in r.sources:
            print("  - " + s)
    if r.flags:
        print("\nFlags: " + ", ".join(r.flags))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--route-only", action="store_true", help="show the routing decision and run nothing")
    ap.add_argument("--no-model", action="store_true", help="rules only, no model backup")
    ap.add_argument("--agent", action="store_true", help="use the tool-calling agent for questions the rules cannot finish (off by default)")
    args = ap.parse_args()

    def one(q):
        r = (route(q, use_model=not args.no_model, use_agent=args.agent) if args.route_only
             else answer(q, use_model=not args.no_model, use_agent=args.agent))
        print_routed(r, args.route_only)

    if args.question:
        one(args.question)
        return
    print("Interactive mode. Type a question, or press Enter on an empty line to quit.")
    while True:
        try:
            q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        one(q)


if __name__ == "__main__":
    main()
