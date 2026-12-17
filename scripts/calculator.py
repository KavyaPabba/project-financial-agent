"""
calculator.py

Level 4: the financial calculator. Every sum, average, change, ratio, share,
multiple, growth rate, count and ranking in the project is computed here, in
exact decimal arithmetic, never by the language model.

The router's derived templates (derived.py) call these functions directly. The
agent reaches them through the `calculate` tool (agent.py), which passes the
numbers it read from earlier tool results.

Each function returns a CalcResult: the value, its unit, and a one-line formula
that shows the inputs, so an answer can show how a number was produced.

Units of the result:
    "same"      the unit of the inputs (a sum of dollar amounts is dollars)
    "percent"   a percentage (12.5 means 12.5%)
    "multiple"  a ratio shown as "x" (1.14 means 1.14 times)
    "count"     a whole number
    "label"     the result is a label (the winner of a ranking)
"""

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Optional


class CalcError(ValueError):
    """Raised for input the calculator will not compute (wrong count, zero denominator ...)."""


@dataclass
class CalcResult:
    operation: str
    value: Optional[Decimal] = None
    unit: str = "same"
    formula: str = ""
    label: Optional[str] = None            # for rankings: the winning label
    detail: list = field(default_factory=list)   # for rankings and counts: (label, value) pairs or labels

    def number(self):
        return None if self.value is None else float(self.value)


def D(x):
    """A number as Decimal. Accepts ints, floats, Decimals and numeric strings such as '1,234.5'."""
    if isinstance(x, Decimal):
        return x
    if isinstance(x, bool):
        raise CalcError("A yes or no value is not a number.")
    if isinstance(x, (int, float)):
        return Decimal(repr(x)) if isinstance(x, float) else Decimal(x)
    if isinstance(x, str):
        t = x.strip().replace(",", "").replace("$", "").rstrip("%").strip()
        try:
            return Decimal(t)
        except InvalidOperation:
            pass
    raise CalcError(f"{x!r} is not a number.")


def _values(values, minimum=1, what="values"):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise CalcError(f"{what} must be a list of numbers.")
    out = [D(v) for v in values]
    if len(out) < minimum:
        raise CalcError(f"{what} needs at least {minimum} number{'s' if minimum > 1 else ''}.")
    return out


def _fmt(d):
    text = f"{d:,.4f}".rstrip("0").rstrip(".")
    return text


def add(values):
    v = _values(values, 1)
    return CalcResult("add", sum(v, Decimal(0)), "same", " + ".join(_fmt(x) for x in v) + f" = {_fmt(sum(v, Decimal(0)))}")


def subtract(a, b):
    a, b = D(a), D(b)
    return CalcResult("subtract", a - b, "same", f"{_fmt(a)} - {_fmt(b)} = {_fmt(a - b)}")


def average(values):
    v = _values(values, 1)
    r = sum(v, Decimal(0)) / len(v)
    return CalcResult("average", r, "same", f"({' + '.join(_fmt(x) for x in v)}) / {len(v)} = {_fmt(r)}")


def percent_change(old, new):
    old, new = D(old), D(new)
    if old == 0:
        raise CalcError("A percent change from zero is not defined.")
    r = (new - old) / abs(old) * 100
    return CalcResult("percent_change", r, "percent", f"({_fmt(new)} - {_fmt(old)}) / {_fmt(abs(old))} * 100 = {_fmt(r)}%")


def ratio_percent(numerator, denominator):
    n, d = D(numerator), D(denominator)
    if d == 0:
        raise CalcError("The denominator is zero.")
    r = n / d * 100
    return CalcResult("ratio_percent", r, "percent", f"{_fmt(n)} / {_fmt(d)} * 100 = {_fmt(r)}%")


def multiple(new, old):
    new, old = D(new), D(old)
    if old == 0:
        raise CalcError("The base value is zero.")
    r = new / old
    return CalcResult("multiple", r, "multiple", f"{_fmt(new)} / {_fmt(old)} = {_fmt(r)}x")


def share_percent(part, total_values):
    """part as a percent of the sum of total_values (the part should be one of them)."""
    p = D(part)
    t = sum(_values(total_values, 1, "total_values"), Decimal(0))
    if t == 0:
        raise CalcError("The total is zero.")
    r = p / t * 100
    return CalcResult("share_percent", r, "percent", f"{_fmt(p)} / {_fmt(t)} * 100 = {_fmt(r)}%")


def cagr_percent(start, end, years):
    start, end, years = D(start), D(end), D(years)
    if years < 1:
        raise CalcError("years must be at least 1.")
    if start <= 0 or end <= 0:
        raise CalcError("A compound growth rate is not defined when a value is zero or negative.")
    r = Decimal(str((float(end / start) ** (1.0 / float(years)) - 1) * 100))
    return CalcResult("cagr_percent", r, "percent", f"({_fmt(end)} / {_fmt(start)}) ^ (1 / {_fmt(years)}) - 1 = {_fmt(r)}% per year")


def count_above(values, threshold):
    v = _values(values, 1)
    t = D(threshold)
    n = sum(1 for x in v if x > t)
    return CalcResult("count_above", Decimal(n), "count", f"{n} of {len(v)} values are above {_fmt(t)}")


def count_greater(first_values, second_values):
    """How many positions have first > second (for example the years in which one figure exceeded another)."""
    a, b = _values(first_values, 1, "first_values"), _values(second_values, 1, "second_values")
    if len(a) != len(b):
        raise CalcError("The two lists must have the same length.")
    n = sum(1 for x, y in zip(a, b) if x > y)
    return CalcResult("count_greater", Decimal(n), "count", f"{n} of {len(a)} positions have the first value above the second")


def rank(labels, values, highest=True):
    """The label with the highest (or lowest) value."""
    v = _values(values, 1)
    labels = [str(x) for x in labels]
    if len(labels) != len(v):
        raise CalcError("labels and values must have the same length.")
    pairs = list(zip(labels, v))
    best = (max if highest else min)(pairs, key=lambda p: p[1])
    return CalcResult("rank", best[1], "same", f"{'highest' if highest else 'lowest'}: {best[0]} ({_fmt(best[1])})",
                      label=best[0], detail=pairs)


def maximum(values):
    v = _values(values, 1)
    return CalcResult("maximum", max(v), "same", f"max of {len(v)} values = {_fmt(max(v))}")


def minimum(values):
    v = _values(values, 1)
    return CalcResult("minimum", min(v), "same", f"min of {len(v)} values = {_fmt(min(v))}")


# ----------------------------------------------------------------------------
# One entry point for the agent's `calculate` tool
# ----------------------------------------------------------------------------
OPERATIONS = {
    "add": ("values", "The sum of the numbers."),
    "average": ("values", "The mean of the numbers."),
    "subtract": ("a, b", "a minus b."),
    "percent_change": ("old, new", "The percent change from old to new."),
    "ratio_percent": ("numerator, denominator", "numerator as a percent of denominator."),
    "multiple": ("new, old", "new divided by old, shown as a multiple (times)."),
    "share_percent": ("part, values", "part as a percent of the sum of values (include part among values)."),
    "cagr_percent": ("start, end, years", "Compound annual growth rate in percent per year."),
    "count_above": ("values, threshold", "How many values are above the threshold."),
    "count_greater": ("values, other_values", "How many positions have values above other_values."),
    "rank": ("labels, values, highest", "The label with the highest (or lowest) value."),
}


def calculate(operation, **a):
    """Run one operation by name with the argument names listed in OPERATIONS."""
    try:
        if operation == "add":
            return add(a["values"])
        if operation == "average":
            return average(a["values"])
        if operation == "subtract":
            return subtract(a["a"], a["b"])
        if operation == "percent_change":
            return percent_change(a["old"], a["new"])
        if operation == "ratio_percent":
            return ratio_percent(a["numerator"], a["denominator"])
        if operation == "multiple":
            return multiple(a["new"], a["old"])
        if operation == "share_percent":
            return share_percent(a["part"], a["values"])
        if operation == "cagr_percent":
            return cagr_percent(a["start"], a["end"], a["years"])
        if operation == "count_above":
            return count_above(a["values"], a["threshold"])
        if operation == "count_greater":
            return count_greater(a["values"], a["other_values"])
        if operation == "rank":
            hi = a.get("highest", True)
            if isinstance(hi, str):
                hi = hi.strip().lower() not in ("false", "no", "0", "lowest")
            return rank(a["labels"], a["values"], bool(hi))
    except KeyError as e:
        raise CalcError(f"{operation} needs the argument {e.args[0]!r} ({OPERATIONS.get(operation, ('', ''))[0]}).")
    raise CalcError(f"Unknown operation {operation!r}. Valid operations: {', '.join(OPERATIONS)}.")
