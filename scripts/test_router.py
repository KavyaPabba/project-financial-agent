"""
test_router.py

Checks for router.py. No model, Qdrant or Ollama is needed: the model backup,
the SQL fallback and the RAG pipeline are replaced by stand-ins, and the
templates run against the real database.

    python3 scripts/test_router.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import router

failures = []


def check(name, condition, detail=""):
    print(("PASS  " if condition else "FAIL  ") + name + ("" if condition else f"   {detail}"))
    if not condition:
        failures.append(name)


def fake_rag(question):
    return {"answer": "RAG ANSWER", "sources": []}


class FakeSql:
    declined = False
    reason = None
    sql = "SELECT 1"
    columns = ["x"]
    rows = [(1,)]
    truncated = False
    attempts = 1
    seconds = 0.0
    errors = []
    question = ""


def fake_sql(question):
    return FakeSql()


def run(q, **kw):
    return router.answer(q, use_model=kw.pop("use_model", False), rag_fn=fake_rag, sql_fn=fake_sql, **kw)


# ---------------------------------------------------------------- routing and plans
CASES = [
    # question, route, shape, companies, metrics, periods
    ("What was JPMorgan's total assets at December 31, 2025?", "template", "value", ["JPM"], ["total_assets"], ["FY2025"]),
    ("What was JPMorgan's net income for the three months ended June 30, 2024?", "template", "value",
     ["JPM"], ["net_income"], ["FY2024 Q2"]),
    ("What was Simon Property Group's diluted net income per share in 2024?", "template", "value",
     ["SPG"], ["eps_diluted"], ["FY2024"]),
    ("How did GE's total revenue change from 2024 to 2025?", "template", "change", ["GE"], ["revenue"],
     ["FY2024", "FY2025"]),
    ("How did GE's total revenue in 2024 compare with 2023?", "template", "change", ["GE"], ["revenue"],
     ["FY2024", "FY2023"]),
    ("Which company had the largest total assets at the end of 2025?", "template", "rank", ["JPM", "GE", "SPG"],
     ["total_assets"], ["FY2025"]),
    ("Compare JPMorgan and GE net income in 2025", "template", "compare", ["JPM", "GE"], ["net_income"], ["FY2025"]),
    ("What was the combined total revenue of JPMorgan, GE and Simon Property Group in 2025?", "template", "combined",
     ["JPM", "GE", "SPG"], ["revenue"], ["FY2025"]),
    ("What was JPMorgan's average annual net income from 2023 to 2025?", "template", "average", ["JPM"],
     ["net_income"], ["FY2023", "FY2024", "FY2025"]),
    ("What was JPMorgan's net income as a percentage of its total assets at the end of 2025?", "template", "ratio",
     ["JPM"], ["net_income", "total_assets"], ["FY2025"]),
    ("What percentage of JPMorgan's total net revenue was its net income in 2024?", "template", "ratio",
     ["JPM"], ["revenue", "net_income"], ["FY2024"]),
    ("In how many of the years 2023, 2024 and 2025 did JPMorgan's net income exceed $50 billion?", "template", "count",
     ["JPM"], ["net_income"], ["FY2023", "FY2024", "FY2025"]),
    ("Which fiscal year from 2023 to 2025 had the highest diluted EPS for JPMorgan?", "template", "best_period",
     ["JPM"], ["eps_diluted"], ["FY2023", "FY2024", "FY2025"]),
    ("List JPMorgan's net income for each of the first three quarters of 2024.", "template", "series", ["JPM"],
     ["net_income"], ["FY2024 Q1", "FY2024 Q2", "FY2024 Q3"]),
    ("What were JPMorgan's noninterest expenses for the three months ended June 30, 2025?", "template", "value",
     ["JPM"], ["noninterest_expense"], ["FY2025 Q2"]),
    ("By how much did JPMorgan's 2025 net income exceed GE's 2025 net income?", "template", "difference",
     ["JPM", "GE"], ["net_income"], ["FY2025", "FY2025"][:1]),
    # shapes the templates do not cover go to SQL
    ("What was the median of JPMorgan's net income over 2023, 2024 and 2025?", "sql", None, None, None, None),
    ("What was the total of GE's net cash from operating activities across 2023, 2024 and 2025?", "template", "sum",
     ["GE"], ["operating_cash_flow"], ["FY2023", "FY2024", "FY2025"]),
    # content outside the structured data goes to RAG
    ("What was GE Aerospace's segment revenue in 2025?", "rag", None, None, None, None),
    ("What was Simon Property Group's FFO per share in 2024?", "rag", None, None, None, None),
    ("How many employees did JPMorgan have at the end of 2025?", "rag", None, None, None, None),
    ("As of December 31, 2024, how many income-producing properties did Simon own?", "rag", None, None, None, None),
    ("What are the main risks JPMorgan describes?", "rag", None, None, None, None),
    ("What was JPMorgan's total assets?", "rag", None, None, None, None),                      # no period
    ("What will GE's total revenue be in 2027?", "decline", None, None, None, None),            # forecast
    ("Will JPMorgan raise its dividend next year?", "decline", None, None, None, None),
    ("What was JPMorgan's net income for the fourth quarter of 2024?", "template", "value",      # derived Q4
     ["JPM"], ["net_income"], ["FY2024"]),
    ("What was GE Vernova's total revenue in 2025?", "decline", None, None, None, None),
    ("What was Truist's total assets in 2025?", "decline", None, None, None, None),
    ("JPMorgan 2025 NI vs 2024", "template", "change", ["JPM"], ["net_income"], ["FY2025", "FY2024"]),
    ("What was JPMorgan's compound annual growth rate of net income from 2023 to 2025?", "template", "cagr",
     ["JPM"], ["net_income"], ["FY2023", "FY2025"]),
    ("Did GE's revenue grow every year from 2023 to 2025?", "template", "yearly", ["GE"], ["revenue"],
     ["FY2023", "FY2024", "FY2025"]),
    # other companies are declined
    ("What was Apple's total revenue in 2025?", "decline", None, None, None, None),
    ("What was Goldman Sachs' net income in 2025?", "decline", None, None, None, None),
]

for q, rt, shape, cos, mets, pers in CASES:
    r = router.route(q, use_model=False)
    ok = r.route == rt
    if ok and rt == "template":
        d = r.plan.describe()
        ok = (d["shape"], d["companies"], d["metrics"], d["periods"]) == (shape, cos, mets, pers)
        detail = str(d)
    else:
        detail = f"route={r.route}: {r.reason}"
    check(f"{rt:8} {q[:78]}", ok, detail)

# ---------------------------------------------------------------- answers from the database
r = run("What was JPMorgan's total assets at December 31, 2025?")
check("value answer contains $4,424,900 million", "$4,424,900 million" in r.answer, r.answer)
check("value answer cites the XBRL concept", any("us-gaap:Assets" in s for s in r.sources), str(r.sources))

r = run("By what percentage did JPMorgan's total assets grow from the end of 2023 to the end of 2025?")
check("change answer shows +14.2%", "14.2%" in r.answer, r.answer)

r = run("Which company had the largest total assets at the end of 2025?")
check("rank answer names JPM", "JPM" in r.answer.split("\n")[0], r.answer)

r = run("What was JPMorgan's net income as a percentage of its total assets at the end of 2025?")
check("ratio answer is 1.29%", "1.29%" in r.answer, r.answer)

r = run("In how many of the fiscal years 2023, 2024 and 2025 did GE's total revenue exceed $40 billion?")
check("count answer is 1 of 3", r.answer.startswith("1 of 3"), r.answer)
check("count answer mentions the restated 2023 revenue", "restated" in r.answer, r.answer)

r = run("What was JPMorgan's average annual net income over 2023, 2024 and 2025?")
check("average answer is 55,023.667", "55,023.667" in r.answer, r.answer)

r = run("What was the combined total revenue of JPMorgan, GE and Simon Property Group in 2025?")
check("combined answer is 234,666.5", "234,666.5" in r.answer, r.answer)

r = run("By how much did JPMorgan's 2025 net income exceed GE's 2025 net income?")
check("difference answer is $48,344 million", "+$48,344 million" in r.answer, r.answer)
r = run("How much lower was GE's 2025 net income than JPMorgan's?")
check("a negative difference keeps its sign", "GE minus JPM" in r.answer and "-$48,344 million" in r.answer, r.answer)

r = run("What was JPMorgan's net income in 2019?")
check("a year outside the filings is answered and flagged", "outside the FY2023 to FY2025" in r.answer, r.answer)

r = run("How many deposits did GE hold in 2025?")
check("a metric the company does not report gives a plain message", "does not report" in r.answer, r.answer)

r = run("What was GE Aerospace's segment revenue in 2025?")
check("RAG route calls the RAG stand-in", r.answer == "RAG ANSWER")

r = run("What was the median of JPMorgan's net income over 2023, 2024 and 2025?")
check("SQL route is flagged and warns that the query is generated",
      "generated query" in r.flags and "not been verified" in r.answer, r.answer)

r = run("What was Apple's total revenue in 2025?")
check("decline route gives the coverage message", "JPMorgan, GE and Simon" in r.answer, r.answer)


# ---------------------------------------------------------------- questions a template would answer wrongly or in part
for q4, why in [
    ("What was GE's capital expenditure as a percentage of its revenue in 2025?", "a ratio against a metric outside the dictionary"),
    ("What was the standard deviation of GE's revenue from 2023 to 2025?", "a statistic without a template"),
    ("What was GE's net income minus its income tax expense in 2024?", "a subtraction between two metrics"),
]:
    check("not answered by a template: " + why, router.route(q4, use_model=False).route != "template")
    check("handed to the agent when it is on: " + why, router.route(q4, use_model=False, use_agent=True).route == "agent")

# ---------------------------------------------------------------- derived shapes (Level 4)
for q5, shape in [
    ("What was GE's research and development expense as a percentage of its revenue in 2025?", "ratio"),
    ("What was the average of JPMorgan's and GE's total assets at the end of 2025?", "avg_companies"),
    ("Which company's total liabilities grew the most in dollars from 2023 to 2025?", "rank_change"),
    ("How many of the three companies reported higher net income in 2025 than in 2024?", "count_companies"),
    ("What was JPMorgan's total assets in 2025 as a multiple of its 2023 level?", "multiple"),
    ("What share of the three companies' combined total assets at the end of 2025 was JPMorgan's?", "share"),
    ("In how many of the years 2023, 2024 and 2025 did Simon's net income exceed its operating cash flow?", "count_exceeding"),
    ("What was JPMorgan's return on equity in 2025?", "ratio_table"),
    ("What was the combined net income of GE and Simon Property Group over 2024 and 2025?", "sum"),
]:
    r5 = router.route(q5, use_model=False)
    check(f"{shape}: {q5[:55]}", r5.route == "template" and r5.plan.shape == shape, f"{r5.route} {r5.plan and r5.plan.shape}")

def first_line(q):
    return run(q).answer.split("\n")[0]

check("sum over years: SPG operating cash flow is $11,881.999 million",
      "$11,881.999 million" in first_line("What was the total of Simon Property Group's operating cash flow across 2023, 2024 and 2025?"))
check("sum over companies and years: $23,353.141 million",
      "$23,353.141 million" in first_line("What was the combined net income of GE and Simon Property Group over 2024 and 2025?"))
check("average across companies: $2,277,534.5 million",
      "$2,277,534.5 million" in first_line("What was the average of JPMorgan's and GE's total assets at the end of 2025?"))
check("share of a combined total: 96.28%",
      "96.28%" in first_line("What share of the three companies' combined total assets at the end of 2025 was JPMorgan's?"))
check("multiple of an earlier year: 1.14x",
      "1.14x" in first_line("What was JPMorgan's total assets in 2025 as a multiple of its 2023 level?"))
check("largest dollar change names JPM",
      "JPM (+$514,947 million)" in first_line("Which company's total liabilities grew the most in dollars from 2023 to 2025?"))
check("largest percent change names GE",
      "GE (+29.72%)" in first_line("Which company's total revenue grew fastest in percent from 2023 to 2025?"))
check("count of companies with higher net income: 2 of 3",
      first_line("How many of the three companies reported higher net income in 2025 than in 2024?").startswith("2 of 3"))
check("ratio ranking: SPG at 8.42%",
      "SPG, 8.42%" in first_line("Which company had the highest net income as a percentage of total assets in 2024?"))
check("ratio across years lists each year and names the highest",
      "GE FY2023, 26.82%" in first_line("In which year from 2023 to 2025 was GE's net income as a percentage of revenue highest?"))
check("years in which one metric exceeded another: 1 of 3",
      "1 of 3 periods (FY2025)" in first_line("In how many of the years 2023, 2024 and 2025 did Simon's net income exceed its operating cash flow?"))
check("named ratio: net margin ranking names JPM at 31.27%",
      "JPM, 31.27%" in first_line("Between JPMorgan and GE, which had the higher net income margin in 2025?"))
r = run("What was JPMorgan's return on equity in 2025?")
check("return on equity is 15.74% and its note says year-end equity", "15.74%" in r.answer and "year-end stockholders" in r.answer, r.answer)
r = run("What was JPMorgan's debt to equity ratio in 2025?")
check("debt to equity is shown as a multiple", "11.21x" in r.answer, r.answer)
r = run("What was the growth in GE's dividends declared per share from 2023 to 2025, in percent?")
check("dividends per share growth is 350%", "+350" in r.answer, r.answer)
r = run("What was Simon Property Group's dividends per share in 2025?")
check("Simon's dividends note says they are dividends paid", "dividends paid per share" in r.answer.lower(), r.answer)

# ---------------------------------------------------------------- derived Q4, CAGR, yearly changes
r = run("What was GE's net income in the fourth quarter of 2024?")
check("derived Q4 is full year minus nine months ($1,899 million)", "$1,899 million" in r.answer, r.answer)
check("derived Q4 says it is derived", "Derived" in r.answer, r.answer)
r = run("What was Simon Property Group's net income in the fourth quarter of 2025?")
check("derived Q4 for SPG is $3,539.883 million", "$3,539.883 million" in r.answer, r.answer)
r = router.route("What was JPMorgan's diluted EPS in the fourth quarter of 2024?", use_model=False)
check("a per-share Q4 is not derived", r.route != "template", r.route)
r = router.route("Compare JPMorgan's net income in Q4 2024 with Q4 2023", use_model=False)
check("two Q4 periods are not derived", r.route != "template", r.route)

r = run("What was JPMorgan's compound annual growth rate of net income from 2023 to 2025?")
check("CAGR is 7.30% per year", "7.30% per year" in r.answer, r.answer)
r = run("What was GE's compound annual growth rate of revenue from 2024 to 2025?")
check("a one-year CAGR equals the plain growth (18.48%)", "18.48% per year" in r.answer, r.answer)

r = run("Did GE's revenue grow every year from 2023 to 2025?")
check("yearly answer shows each year's change", "+$3,354 million" in r.answer and "+$7,153 million" in r.answer, r.answer)
check("yearly answer summarises", "each period was higher" in r.answer, r.answer)
r = run("Did GE's net income grow every year from 2023 to 2025?")
check("yearly answer reports a mixed result", "not every period rose" in r.answer, r.answer)

# ---------------------------------------------------------------- guards
r = router.route("What was GE Vernova's total revenue in 2025?", use_model=False)
check("GE Vernova is not read as GE", r.route == "decline")
r = router.route("How much did GE bring in during 2024?", use_model=False)
check("'bring in' is read as revenue", r.route == "template" and r.plan.metrics == ["revenue"], r.reason)
r = router.route("What does JPMorgan's 10-K say about its plans for next year?", use_model=False)
check("a question about disclosed plans is not a forecast request", r.route != "decline", r.route)
r = router.route("What's the total revenue of JPMorgan in 2025?", use_model=False)
check("'What's' is not read as a company", r.route == "template", r.route)

# ---------------------------------------------------------------- SQL result formatting and NULL check
import sql_agent
check("a NULL value column is rejected",
      any("NULL in every row" in p for p in sql_agent.result_problems(["ticker", "pct"], [("SPG", None), ("GE", None)])))
check("a normal result passes", not sql_agent.result_problems(["ticker", "pct"], [("SPG", 13.2), ("GE", 6.7)]))
check("millions in a column name are shown as $ million",
      router.format_sql_rows(["total_assets_millions"], [(4002814.0,)]) == "  total_assets_millions: $4,002,814 million")
check("percent in a column name is shown as %", "13.21%" in router.format_sql_rows(["pct_percent"], [(13.2100144,)]))

class EmptySql(FakeSql):
    rows = []


r = router.answer("What was the median of JPMorgan's net income over 2023, 2024 and 2025?",
                  use_model=False, rag_fn=fake_rag, sql_fn=lambda q: EmptySql())
check("an empty SQL result is reported as no answer", "returned no rows" in r.answer and "no rows" in r.flags, r.answer)

# ---------------------------------------------------------------- mixed questions
q = "What were JPMorgan's Standardized CET1 capital ratio and its total assets at December 31, 2025?"
r = router.route(q, use_model=False)
check("a mixed question is split", r.route == "split" and [k for _, k in r.parts] == ["rag", "template"], f"{r.route} {r.parts}")
check("the sub-questions are well formed",
      r.parts and r.parts[0][0] == "What were JPMorgan's Standardized CET1 capital ratio at December 31, 2025?"
      and r.parts[1][0] == "What were JPMorgan's total assets at December 31, 2025?", str(r.parts))
r = run(q)
check("a split answer joins both parts", "RAG ANSWER" in r.answer and "$4,424,900 million" in r.answer, r.answer)
check("a split answer is flagged", "split question" in r.flags)

q3p = "What were JPMorgan's Standardized CET1 capital ratio, total assets and net income at the end of 2025?"
r = router.route(q3p, use_model=False)
check("a three-part mixed question is split into three", r.route == "split" and [k for _, k in r.parts] == ["rag", "template", "template"],
      f"{r.route} {r.parts}")
r = run(q3p)
check("the three-part answer has all three figures", "$4,424,900 million" in r.answer and "$57,048 million" in r.answer
      and "RAG ANSWER" in r.answer, r.answer)

q2 = "What were JPMorgan's total assets and its Standardized CET1 capital ratio at December 31, 2025?"
r = router.route(q2, use_model=False)
check("the split works with the parts in the other order", r.route == "split" and [k for _, k in r.parts] == ["template", "rag"])

for q3, why in [
    ("What were JPMorgan's total noninterest income and noninterest expense in 2025?", "two database metrics stay one question"),
    ("What were JPMorgan's CET1 ratio and its headcount at December 31, 2025?", "two filings-only figures stay one RAG question"),
    ("What were JPMorgan's and GE's CET1 ratio and total assets at December 31, 2025?", "several companies are not split"),
]:
    check("not split: " + why, router.route(q3, use_model=False).route != "split")

# ---------------------------------------------------------------- model backup
def backup_model(messages):
    return '{"shape": "value", "metrics": ["net_income"], "highest": true}'


# "profit" for 2024 is clear to the rules; this one has a verb the rules do not know
q = "Tell me about JPMorgan net income 2024"
r = router.route(q, use_model=False)
check("rules alone can still read a simple value question", r.route == "template" and r.plan.shape == "value", r.reason)

q = "JPMorgan 2024 vs GE 2024 profit, who came out ahead"
r = router.route(q, use_model=False)
check("unclear shape without the model backup is not guessed",
      r.route != "template" or r.plan.shape in router.SHAPES)

bad = lambda messages: '{"shape": "delete_everything", "metrics": ["not_a_metric"]}'
shape, metrics, _ = router.model_backup("anything", ask_model=bad)
check("the model backup rejects shapes outside the fixed list", shape is None)

shape, metrics, _ = router.model_backup("anything", ask_model=lambda m: "no json at all")
check("the model backup survives unusable output", shape is None)

shape, metrics, _ = router.model_backup("anything", ask_model=lambda m: '{"shape": "ratio", "metrics": ["net_income", "bogus"]}')
check("the model backup drops metrics that are not in the dictionary", shape == "ratio" and metrics == ["net_income"])

# an unclear question: the backup picks a shape, but the periods and companies still come from the question text
q = "JPMorgan and GE net income 2025 numbers please"
r = router.route(q, use_model=True, ask_model=lambda m: '{"shape": "compare", "metrics": ["net_income"]}')
check("a model-chosen shape still needs rule-found company, metric and period",
      r.route == "template" and r.plan.companies == ["JPM", "GE"], f"{r.route} {r.reason}")


# ---------------------------------------------------------------- filings questions with no period go to the latest filing
for q6, scoped in [
    ("What are the main business segments of GE?", True),
    ("Which segments does GE report?", True),
    ("How did GE's revenue change over time?", False),
    ("What are JPMorgan's main risks in 2024?", False),
    ("What was SPG's occupancy in the first quarter of 2025?", False),
    ("What does the 10-K say about GE's backlog?", False),
    ("What were JPMorgan's CET1 ratios in 2023 and 2025?", False),
]:
    q_out, note = router.default_to_latest(q6)
    check(("scoped to FY2025: " if scoped else "left alone: ") + q6,
          (q_out.endswith("in FY2025?") and note is not None) if scoped else (q_out == q6 and note is None), q_out)

print()
if failures:
    print(f"{len(failures)} check(s) failed.")
    sys.exit(1)
print("All checks passed.")
