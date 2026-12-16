"""
test_sql_guardrails.py

Level 2, step 5: tests for the SQL guardrails and the surrounding logic. They
need no language model: dangerous and malformed queries are fed straight to
the checks, and a stand-in model is used to test the repair and decline paths.

    python3 scripts/test_sql_guardrails.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sql_agent as sa

failures = 0


def expect_blocked(name, sql):
    global failures
    try:
        sa.run_sql(sql)
        ok = False
    except (sa.UnsafeSQL, Exception) as e:
        ok = True
        detail = str(e)[:70]
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  blocked: {name}" + (f"  ({detail})" if ok else "  (it ran!)"))


def expect_runs(name, sql, check=None):
    global failures
    try:
        cols, rows, trunc = sa.run_sql(sql)
        ok = check(cols, rows, trunc) if check else True
        detail = f"{rows[:2]}"
    except Exception as e:
        ok, detail = False, f"error {e}"
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  runs: {name}  {detail[:90]}")


# ---- dangerous statements
expect_blocked("DROP TABLE", "DROP TABLE facts")
expect_blocked("DELETE", "DELETE FROM facts")
expect_blocked("INSERT", "INSERT INTO companies VALUES ('X','1','x')")
expect_blocked("UPDATE", "UPDATE facts SET value = 0")
expect_blocked("two statements", "SELECT 1; DROP TABLE facts")
expect_blocked("comment trick", "SELECT 1 -- hidden")
expect_blocked("block comment", "SELECT 1 /* x */")
expect_blocked("PRAGMA", "PRAGMA table_info(facts)")
expect_blocked("ATTACH", "ATTACH DATABASE '/tmp/x.db' AS x")
expect_blocked("sqlite_master", "SELECT * FROM sqlite_master")
expect_blocked("unknown table", "SELECT * FROM secrets")
expect_blocked("load_extension", "SELECT load_extension('x')")
expect_blocked("empty", "   ")
expect_blocked("not a select", "EXPLAIN SELECT 1")
# ---- legitimate queries
expect_runs("simple select", "SELECT ticker FROM companies ORDER BY ticker",
            lambda c, r, t: [x[0] for x in r] == ["GE", "JPM", "SPG"])
expect_runs("view with trailing semicolon",
            "SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
            "AND period_type='annual' AND period_end='2025-12-31';",
            lambda c, r, t: abs(r[0][0] - 57048) < 0.5)
expect_runs("aggregate and CTE",
            "WITH a AS (SELECT value FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
            "AND period_type='annual' AND period_end IN ('2023-12-31','2024-12-31','2025-12-31')) "
            "SELECT AVG(value)/1e6 FROM a",
            lambda c, r, t: abs(r[0][0] - 55023.67) < 0.5)
expect_runs("row limit enforced", "SELECT * FROM facts",
            lambda c, r, t: len(r) == sa.MAX_ROWS and t)
expect_runs("window function allowed",
            "SELECT ticker, ROW_NUMBER() OVER (ORDER BY ticker) FROM companies",
            lambda c, r, t: len(r) == 3)

# ---- time limit (a cross join large enough to take longer than the limit)
import time
t0 = time.time()
try:
    sa.run_sql("SELECT COUNT(*) FROM facts a, facts b, facts c", time_limit=1.0)
    ok = False
except Exception as e:
    ok = time.time() - t0 < 6
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  time limit stops a runaway query ({time.time() - t0:.1f}s)")

# ---- candidate concepts
con = sa.connect()
names = [c for c, _, _ in sa.candidate_concepts("What was JPM's total deposits and net interest income?", con)]
ok = "Deposits" in names and "InterestIncomeExpenseNet" in names
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  candidate concepts find deposits and net interest income: {names[:6]}")

# ---- stand-in models: success, repair after an error, decline
def fake_good(messages):
    return ("```sql\nSELECT AVG(value)/1e6 AS avg_ni_millions FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
            "AND period_type='annual' AND period_end IN ('2023-12-31','2024-12-31','2025-12-31');\n```")


r = sa.answer_with_sql("average JPM net income", con=con, ask_model=fake_good)
ok = not r.declined and r.attempts == 1 and abs(r.rows[0][0] - 55023.67) < 0.5
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  stand-in model: fenced SQL is extracted and run ({r.rows})")

calls = {"n": 0}


def fake_repair(messages):
    calls["n"] += 1
    if calls["n"] == 1:
        return "SELECT nonexistent_column FROM latest_facts"
    assert "That query failed" in messages[-1]["content"], "the error was not shown to the model"
    return "SELECT COUNT(*) FROM filings WHERE in_corpus=1"


r = sa.answer_with_sql("how many corpus filings", con=con, ask_model=fake_repair)
ok = r.attempts == 2 and r.rows == [(36,)] and len(r.errors) == 1
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  stand-in model: one repair attempt after an error ({r.rows}, errors={r.errors})")

r = sa.answer_with_sql("GE aerospace revenue", con=con,
                       ask_model=lambda m: "NO_SQL: segment revenue is not in the database")
ok = r.declined and "segment" in r.reason and r.sql is None
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  stand-in model: NO_SQL is treated as a decline ({r.reason})")

r = sa.answer_with_sql("bad", con=con, ask_model=lambda m: "DROP TABLE facts")
ok = r.rows == [] and r.reason and r.attempts == sa.MAX_ATTEMPTS
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  stand-in model: an unsafe query is refused twice and nothing runs ({r.reason})")

# ---- semantic checks, tested on the real mistakes seen in the model evaluation
import json
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "eval")


def saved_sql(fname):
    path = os.path.join(BASE, fname)
    if not os.path.exists(path):
        return {}
    return {json.loads(l)["id"]: json.loads(l) for l in open(path) if l.strip()}


def flagged(sql, question=""):
    return sa.semantic_problems(sa.validate_sql(sql), con, question)


llama, mistral = saved_sql("sql_results_llama.jsonl"), saved_sql("sql_results.jsonl")
cases = [
    ("Llama S03 (period_start filter, no period_type)", llama.get("S03"), "period_start"),
    ("Llama S07 (fiscal_year used as the period)", llama.get("S07"), "fiscal_year"),
    ("Llama S08 (no period_type)", llama.get("S08"), "period_type"),
    ("Mistral S03 (fiscal_year filter)", mistral.get("S03"), "fiscal_year"),
    ("Mistral S07 (fiscal_year plus broken OR)", mistral.get("S07"), "fiscal_year"),
    ("Mistral S09 (annual filter missing)", mistral.get("S09"), "period_type"),
    ("Mistral S11 (invented concept Aerospace)", mistral.get("S11"), "does not exist"),
    ("Mistral S12 (invented FFO concept)", mistral.get("S12"), "does not exist"),
    ("Mistral S14 (ticker AAPL)", mistral.get("S14"), "ticker"),
]
v2 = saved_sql("sql_results_v2.jsonl")
cases += [
    ("Llama v2 S03 (threshold 40000 in raw dollars)", v2.get("S03"), "raw US dollars"),
    ("Llama v2 S03 (counts accessions)", v2.get("S03"), "COUNT(DISTINCT period_end)"),
    ("Llama v2 S08 (multiplies by 1e6)", v2.get("S08"), "DIVIDE"),
]
for name, rec, needle in cases:
    if not rec or not rec.get("sql"):
        print(f"SKIP  {name}: saved result not found")
        continue
    probs = flagged(rec["sql"], rec.get("question", ""))
    ok = any(needle.lower() in p.lower() for p in probs)
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  semantic check flags {name}: {probs[:1] if ok else 'NOT FLAGGED'}")

for name, rec in [("Llama S01", llama.get("S01")), ("Llama S02", llama.get("S02")), ("Llama S09", llama.get("S09")),
                  ("Llama S10", llama.get("S10")), ("Mistral S01", mistral.get("S01"))]:
    if not rec or not rec.get("sql"):
        continue
    probs = flagged(rec["sql"])
    ok = not probs
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  semantic check accepts the correct query {name}" + ("" if ok else f": {probs}"))

for name, rec in [("Llama v2 S05 (percentage asked, ratio not computed)", v2.get("S05"))]:
    if rec and rec.get("sql"):
        probs = flagged(rec["sql"], rec["question"])
        ok = any("percentage or ratio" in p for p in probs)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  semantic check flags {name}")
for k in ("S01", "S02", "S04", "S06", "S09", "S10"):
    rec = v2.get(k)
    if rec and rec.get("sql"):
        probs = flagged(rec["sql"], rec["question"])
        ok = not probs
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  semantic check accepts the correct Llama v2 query {k}" + ("" if ok else f": {probs}"))
null_only = sa.result_problems(["total_employees"], [(None,)])
ok = len(null_only) == 1
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  result check flags a NULL-only result (Llama v2 S13)")

# duplicate-column check (Llama S06 and Mistral S06 returned the same value under two names)
dup = sa.result_problems(["a_millions", "b_millions"], [(95640.0, 95640.0), (87004.0, 87004.0)])
ok = len(dup) == 1
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  result check flags two identical columns")
ok = not sa.result_problems(["a", "b"], [(1, 2), (3, 4)])
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  result check accepts different columns")

# a stand-in model that first repeats a classic mistake, then corrects it after the feedback
state = {"n": 0}


def fake_two_step(messages):
    state["n"] += 1
    if state["n"] == 1:
        return ("SELECT SUM(value)/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
                "AND fiscal_year=2025")
    assert "FILING" in messages[-1]["content"], "the fiscal_year explanation was not shown to the model"
    return ("SELECT value/1e6 FROM latest_facts WHERE ticker='JPM' AND concept='NetIncomeLoss' "
            "AND period_type='annual' AND period_end='2025-12-31'")


r = sa.answer_with_sql("JPM 2025 net income", con=con, ask_model=fake_two_step)
ok = r.attempts == 2 and abs(r.rows[0][0] - 57048) < 0.5
failures += not ok
print(f"{'PASS' if ok else 'FAIL'}  stand-in model: the validation message leads to a corrected query ({r.rows}, attempts={r.attempts})")
con.close()

print(f"\n{'All checks passed.' if not failures else str(failures) + ' check(s) failed.'}")
sys.exit(1 if failures else 0)
