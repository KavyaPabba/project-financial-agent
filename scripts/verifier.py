"""
verifier.py  (Level 5)

Rule-based checks that run around every answer. No model is used, so the checks
are fast, repeatable and testable. Three checks:

  1. Premise check (before answering). A question such as "Why did Simon's net
     income fall in 2025?" asserts a direction. If the database shows the
     opposite, the question is answered with the correct fact instead of an
     explanation of something that did not happen.
  2. Figure check (after answering). For a question about one company, one
     metric and one period, a figure written by a model (database fallback,
     agent, or the filings search) is compared with the database value.
  3. Citation check. Every [n] tag in a filings answer must match a source
     that was actually retrieved.

Template answers are not re-checked here: they are computed from the database
with the exact calculator and carry their own sources.

    python3 scripts/verifier.py "Why did Simon Property Group's net income fall in 2025?"
"""

import os
import re
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import structured_tools as st

TOL = 0.005
ASKS_WHY = re.compile(r"\b(why|what caused|what drove|what led to|reason for|reasons for|explain)\b|"
                      r"\b(given|since|because|after|despite) (?:the fact )?that\b", re.IGNORECASE)
DOWN = re.compile(r"\b(fall|falls|fell|fallen|drop|dropped|decline[sd]?|declining|decrease[sd]?|"
                  r"shrank|shrink|shrunk|dip|dipped|slump\w*|plunge[sd]?)\b", re.IGNORECASE)
UP = re.compile(r"\b(rise|rises|rose|risen|grow|grew|grown|growth|increase[sd]?|jump\w*|climb\w*|surge[sd]?)\b",
                re.IGNORECASE)
SCALE_WORDS = {"million": 1.0, "billion": 1e3, "trillion": 1e6}


@dataclass
class Verdict:
    status: str                      # "ok", "contradicted", "mismatch", "unverified", "not applicable"
    message: str = ""
    corrected_answer: str = ""       # set when the premise is wrong
    checks: list = field(default_factory=list)


def _direction(question):
    d, u = DOWN.search(question), UP.search(question)
    if d and not u:
        return "fell"
    if u and not d:
        return "rose"
    return None


def _single_target(question):
    """(company, metric, Period) when the question names exactly one of each, else None."""
    import router
    plan = router.build_plan(question)
    if len(plan.companies) != 1 or len(plan.metrics) != 1 or len(plan.periods) != 1:
        return None
    return plan.companies[0], plan.metrics[0], plan.periods[0]


def check_premise(question):
    """Does the direction the question assumes match the database?"""
    if not ASKS_WHY.search(question):
        return Verdict("not applicable")
    claimed = _direction(question)
    target = _single_target(question) if claimed else None
    if not target:
        return Verdict("not applicable")
    company, metric, period = target
    prior = st.Period(period.year - 1, period.quarter, period.basis)
    ch = st.metric_change(company, metric, prior, period, basis=period.basis)
    if ch.error or ch.difference is None or ch.difference == 0:
        return Verdict("unverified", "The database could not confirm the direction the question assumes.")
    actual = "rose" if ch.difference > 0 else "fell"
    if actual == claimed:
        return Verdict("ok", f"The database agrees that {ch.label} {actual}.",
                       checks=[f"premise confirmed: {company} {ch.label} {actual} ({ch.display()})"])
    label = ch.label.lower()
    text = (f"The question assumes that {company}'s {label} {claimed}, but the database shows that it {actual}: "
            f"{ch.start.display()} in {ch.start.period} to {ch.end.display()} in {ch.end.period} "
            f"({ch.display().replace(' (', ', ').rstrip(')')}). A {'decline' if claimed == 'fell' else 'rise'} did not happen, "
            f"so there is nothing for the filings to explain. To see what drove the actual change, ask why it {actual}.")
    return Verdict("contradicted", text, corrected_answer=text,
                   checks=[f"premise contradicted: {company} {label} {actual}, not {claimed}"])


def _numbers(text):
    """(value in USD millions or raw, raw number) for every figure in the text."""
    out = []
    for m in re.finditer(r"\$?\s?(-?\d[\d,]*\.?\d*)\s*(million|billion|trillion)?", text or "", re.IGNORECASE):
        s = m.group(1).replace(",", "").rstrip(".")
        try:
            n = float(s)
        except ValueError:
            continue
        scale = SCALE_WORDS.get((m.group(2) or "").lower(), 1.0)
        out.append((n * scale, n))
    return out


def _close(a, b):
    return abs(a - b) <= TOL * max(abs(b), 1e-9)


def check_figure(question, answer):
    """Compare the figure in a model-written answer with the database."""
    target = _single_target(question)
    if not target:
        return Verdict("not applicable")
    company, metric, period = target
    import router
    plan = router.build_plan(question)
    if plan.shape != "value":
        return Verdict("not applicable")
    fact = st.get_metric(company, metric, period, basis=period.basis)
    if fact.error or fact.value is None:
        return Verdict("unverified", "The database has no value to compare with.")
    expected = float(fact.value) / (1e6 if fact.unit == "USD" else 1)
    nums = _numbers(answer)
    if not nums:
        return Verdict("unverified", "The answer states no figure to check.")
    if any(_close(v, expected) or _close(raw, expected) or _close(abs(v), abs(expected)) for v, raw in nums):
        return Verdict("ok", checks=[f"figure matches the database ({fact.display()})"])
    msg = (f"The figure in this answer does not match the database. The database gives "
           f"{fact.display()} for {company} {fact.label} in {fact.period}.")
    return Verdict("mismatch", msg, checks=[f"figure mismatch: database {fact.display()}"])


def check_citations(answer, sources):
    """Every [n] tag in the answer must match a retrieved source."""
    tags = set(re.findall(r"\[(\d+)\]", answer or ""))
    if not tags:
        return Verdict("unverified", "The answer carries no citation tags.")
    have = set()
    for s in sources or []:
        m = re.match(r"\[(\d+)\]", s)
        if m:
            have.add(m.group(1))
    missing = sorted(tags - have, key=int)
    if missing:
        return Verdict("mismatch", f"Citation tags {missing} do not match any retrieved source.",
                       checks=[f"unmatched citation tags {missing}"])
    return Verdict("ok", checks=[f"{len(tags)} citation tag(s) match retrieved sources"])


def main():
    q = " ".join(sys.argv[1:]) or "Why did Simon Property Group's net income fall in 2025?"
    v = check_premise(q)
    print(v.status, "|", v.message)


if __name__ == "__main__":
    main()
