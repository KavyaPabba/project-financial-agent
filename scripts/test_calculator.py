"""
test_calculator.py

Checks for calculator.py. No database or model needed.

    python3 scripts/test_calculator.py
"""

import os
import sys
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import calculator as c

failures = []


def check(name, condition, detail=""):
    print(("PASS  " if condition else "FAIL  ") + name + ("" if condition else f"   {detail}"))
    if not condition:
        failures.append(name)


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except c.CalcError:
        return True
    return False


r = c.add([3930.793, 3814.655, 4136.551])
check("add is exact (no float drift)", r.value == Decimal("11881.999"), str(r.value))
check("add shows its formula", "3,930.793 + 3,814.655 + 4,136.551 = 11,881.999" in r.formula, r.formula)
check("add accepts numbers as text", c.add(["1,000", "$2.5"]).value == Decimal("1002.5"))
check("average of two values", c.average([4424900, 130169]).value == Decimal("2277534.5"))
check("subtract", c.subtract(57048, 8704).value == 48344)
r = c.percent_change(5189, 8537)
check("percent change GE operating cash flow 2023 to 2025 is 64.52", round(r.number(), 2) == 64.52, str(r.value))
check("percent change uses the absolute base", round(c.percent_change(-100, -50).number(), 2) == 50.0)
check("percent change from zero is refused", raises(c.percent_change, 0, 5))
check("ratio percent: JPM net income over total assets is 1.29", round(c.ratio_percent(57048, 4424900).number(), 2) == 1.29)
check("ratio with a zero denominator is refused", raises(c.ratio_percent, 5, 0))
r = c.multiple(4424900, 3875393)
check("multiple is 1.1418 and its unit is 'multiple'", round(r.number(), 4) == 1.1418 and r.unit == "multiple")
check("share: JPM's part of the combined total assets is 96.28", round(c.share_percent(4424900, [4424900, 130169, 40606.466]).number(), 2) == 96.28)
check("CAGR for JPM net income 2023 to 2025 is 7.30", round(c.cagr_percent(49552, 57048, 2).number(), 2) == 7.30)
check("CAGR with a negative value is refused", raises(c.cagr_percent, -5, 10, 2))
check("CAGR needs at least one year", raises(c.cagr_percent, 5, 10, 0))
check("count_above counts strictly above", c.count_above([35348, 38702, 45855], 40000).value == 1)
check("count_greater counts positions", c.count_greater([2617, 2729, 5364], [3930, 3814, 4136]).value == 1)
check("count_greater needs equal lengths", raises(c.count_greater, [1, 2], [1]))
r = c.rank(["JPM", "GE", "SPG"], [1.46, 5.32, 8.42])
check("rank returns the highest label", r.label == "SPG" and r.number() == 8.42)
check("rank can return the lowest", c.rank(["JPM", "GE", "SPG"], [1.46, 5.32, 8.42], highest=False).label == "JPM")
check("rank needs matching lengths", raises(c.rank, ["a"], [1, 2]))
check("max and min", c.maximum([1, 5, 3]).value == 5 and c.minimum([1, 5, 3]).value == 1)
check("a non-number is refused", raises(c.add, ["abc"]))
check("a yes/no value is refused", raises(c.add, [True]))
check("a single number is not a list", raises(c.add, 5))
check("empty list is refused", raises(c.add, []))

check("calculate dispatches by name", c.calculate("percent_change", old=100, new=150).value == 50)
check("calculate accepts a text 'highest' flag", c.calculate("rank", labels=["a", "b"], values=[1, 2], highest="false").label == "a")
check("calculate reports a missing argument by name", raises(c.calculate, "ratio_percent", numerator=5))
check("calculate refuses an unknown operation", raises(c.calculate, "square_root", values=[4]))

print()
if failures:
    print(f"{len(failures)} check(s) failed.")
    sys.exit(1)
print("All checks passed.")
