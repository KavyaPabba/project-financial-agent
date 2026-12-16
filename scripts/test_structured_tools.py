"""
test_structured_tools.py

Level 2, step 4: tests for structured_tools.py. Each case is a question from
the Level 1 test sets (or a close variant) with the figure checked by hand
against the filings. Run after build_xbrl_db.py:

    python3 scripts/test_structured_tools.py
"""

import os
import sys
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import structured_tools as st

failures = 0


def check(name, got, expected, tol=Decimal("0.0005")):
    global failures
    ok = got is not None and abs(Decimal(str(got)) - Decimal(str(expected))) <= tol
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: expected {expected}, got {got}")


def check_true(name, cond, detail=""):
    global failures
    failures += not cond
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")


def millions(fact):
    return None if fact.value is None else fact.value / Decimal(1_000_000)


# Q02 / one value
check("JPM net income FY2024 (USD millions)", millions(st.get_metric("JPM", "net_income", "FY2024")), 58471)
# H04 quarter
check("JPM net income Q1 2025 (USD millions)", millions(st.get_metric("JPM", "net_income", "FY2025 Q1")), 14643)
# H06 / H07 quarter of GE
check("GE revenue Q1 2025 (USD millions)", millions(st.get_metric("GE", "revenue", "Q1 2025")), 9935)
check("GE revenue Q1 2024 (USD millions)", millions(st.get_metric("GE", "revenue", "first quarter of 2024")), 8955)
# H09 SPG net income to common (thousands in the filing)
check("SPG net income to common 2024 (USD thousands)",
      st.get_metric("SPG", "net_income_common", "FY2024").value / 1000, 2367559)
check("SPG net income to common 2025 (USD thousands)",
      st.get_metric("SPG", "net_income_common", "2025").value / 1000, 4624275)
# H08 EPS series
series = st.metric_series("JPM", "eps_diluted", ["FY2023", "FY2024"])
check("JPM diluted EPS 2023", series[0].value, "16.23")
check("JPM diluted EPS 2024", series[1].value, "19.75")
# Q26 total assets three years (point-in-time balances)
assets = st.metric_series("JPM", "total_assets", ["FY2023", "FY2024", "FY2025"])
check("JPM total assets 2023 (USD millions)", millions(assets[0]), 3875393)
check("JPM total assets 2024 (USD millions)", millions(assets[1]), 4002814)
check("JPM total assets 2025 (USD millions)", millions(assets[2]), 4424900)
# Q19 change in net income, computed in code
ch = st.metric_change("JPM", "net_income", "FY2024", "FY2025")
check("JPM net income change 2024 to 2025 (USD millions)", ch.difference / Decimal(1_000_000), -1423)
check("JPM net income change percent", round(ch.percent, 1), "-2.4", Decimal("0.05"))
# Q25 GE revenue change
ch = st.metric_change("GE", "revenue", "FY2024", "FY2025")
check("GE revenue change 2024 to 2025 (USD millions)", ch.difference / Decimal(1_000_000), 7153)
# Q21 restatement: 2023 revenue first reported 67,954, restated 35,348
ch = st.metric_change("GE", "revenue", "FY2023", "FY2024")
check("GE revenue change 2023 to 2024, restated base (USD millions)", ch.difference / Decimal(1_000_000), 3354)
check_true("restatement is reported in the notes",
           any("first reported as $67,954 million" in n for n in ch.notes), f"notes={ch.notes}")
# Q24 quarter vs same quarter last year
ch = st.metric_change("JPM", "net_income", "Q2 2023", "Q2 2024")
check("JPM Q2 net income change (USD millions)", ch.difference / Decimal(1_000_000), 3677)
check("JPM Q2 net income change percent", round(ch.percent, 1), "25.4", Decimal("0.05"))
# year-to-date basis is different from the quarter
q2 = st.get_metric("JPM", "net_income", "Q2 2025", basis="quarter")
h1 = st.get_metric("JPM", "net_income", "Q2 2025", basis="ytd")
check_true("six months differs from the quarter", q2.value is not None and h1.value is not None and h1.value > q2.value,
           f"(quarter {q2.display()}, six months {h1.display()})")
# a metric a company does not report must not be guessed
dep = st.get_metric("GE", "deposits", "FY2025")
check_true("GE deposits are reported as unavailable, not guessed", dep.error is not None and dep.value is None, dep.error or "")
# a period with no data
far = st.get_metric("JPM", "net_income", "FY2031")
check_true("a period without data gives an error", far.error is not None, far.error or "")
# comparison across companies
cmp_ = st.compare_companies("total_assets", "FY2025", ["JPM", "GE", "SPG"])
check_true("three companies compared", all(f.value is not None for f in cmp_))
# citations carry the filing
c = st.get_metric("JPM", "net_income", "FY2025")
check_true("citation names the filing", "10-K" in st.citation(c) and "NetIncomeLoss" in st.citation(c), st.citation(c))
check_true("display format", st.get_metric("JPM", "net_income", "FY2025").display() == "$57,048 million",
           st.get_metric("JPM", "net_income", "FY2025").display())

# ---- derived templates (the shapes the model-written SQL got wrong)
rank = st.rank_companies("total_assets", "FY2025")                                    # S01
check_true("largest total assets is JPM", rank.winner.company == "JPM" and millions(rank.winner) == 4424900,
           f"({rank.winner.company} {rank.display()})")
avg = st.metric_average("JPM", "net_income", ["FY2023", "FY2024", "FY2025"])             # S02
check("JPM average annual net income (USD millions)", avg.value / Decimal(1_000_000), "55023.6667", Decimal("0.001"))
cnt = st.count_periods_above("GE", "revenue", ["FY2023", "FY2024", "FY2025"], 40000)     # S03
check("GE years with revenue above $40 billion", cnt.value, 1)
check_true("count uses restated 2023 revenue (35,348, not 67,954)",
           millions(cnt.facts[0]) == 35348, f"(2023 value {millions(cnt.facts[0])})")
gr = st.metric_change("JPM", "total_assets", "FY2023", "FY2025")                          # S04
check("JPM total assets growth percent 2023 to 2025", round(gr.percent, 2), "14.18", Decimal("0.005"))
roa = st.metric_ratio("JPM", "net_income", "total_assets", "FY2025")                      # S05
check("JPM net income over total assets, percent", round(roa.value, 2), "1.29", Decimal("0.005"))
best = st.best_period("JPM", "eps_diluted", ["FY2023", "FY2024", "FY2025"])               # S07
check_true("JPM highest diluted EPS is FY2025 at 20.02", best.winner.period == "FY2025" and best.value == Decimal("20.02"),
           f"({best.winner.period} {best.value})")
tot = st.combined_total("revenue", "FY2025")                                              # S09
check("combined 2025 revenue (USD millions)", tot.value / Decimal(1_000_000), "234666.505", Decimal("0.001"))
two = [st.get_metric("JPM", m, "FY2025") for m in ("noninterest_income", "noninterest_expense")]   # S06
check("JPM noninterest income 2025 (USD millions)", millions(two[0]), 87004)
check("JPM noninterest expense 2025 (USD millions)", millions(two[1]), 95640)
qs = st.metric_series("JPM", "net_income", ["Q1 2024", "Q2 2024", "Q3 2024"])             # S10
check_true("JPM quarterly net income 2024", [millions(f) for f in qs] == [13419, 18149, 12898], str([millions(f) for f in qs]))
ge_ch = st.metric_change("GE", "operating_cash_flow", "FY2024", "FY2025")                 # S08
check("GE operating cash flow increase (USD millions)", ge_ch.difference / Decimal(1_000_000), 3827)
miss = st.combined_total("deposits", "FY2025")
check_true("a total skips companies without the metric and says so",
           miss.value is not None and len(miss.notes) == 2, str(miss.notes))
nothing = st.metric_ratio("GE", "net_income", "deposits", "FY2025")
check_true("a ratio with a missing metric gives an error", nothing.error is not None, nothing.error or "")

print(f"\n{'All checks passed.' if not failures else str(failures) + ' check(s) failed.'}")
sys.exit(1 if failures else 0)
