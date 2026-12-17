"""
test_agent.py

Checks for agent.py and the router's handoff to it. No Ollama, Qdrant or Docker
is needed: the model is replaced by a scripted stand-in, and the filings search
and the SQL fallback by simple stand-ins. The tools run against the real database.

    python3 scripts/test_agent.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent
import router

failures = []


def check(name, condition, detail=""):
    print(("PASS  " if condition else "FAIL  ") + name + ("" if condition else f"   {detail}"))
    if not condition:
        failures.append(name)


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def say(text):
    return {"role": "assistant", "content": text}


def scripted(*messages):
    """A stand-in model that replies with the given messages in order."""
    it = iter(messages)
    return lambda msgs: next(it)


def rag_stub(q):
    return {"answer": "Occupancy was 96.4% [1]", "refused": False, "sources": [{"tag": 1, "company": "SPG", "filing_type": "10-K"}]}


class SqlStub:
    declined, reason, truncated, attempts, seconds, errors, question = False, None, False, 1, 0.0, [], ""
    sql = "SELECT 1"
    columns = ["research_millions"]
    rows = [(1580.0,)]


# ---------------------------------------------------------------- tools
res, text = agent.execute_tool("get_metric", {"company": "JPM", "metric": "total_assets", "period": "FY2025"})
check("get_metric returns the value and its source", res["value"] == "$4,424,900 million" and "us-gaap:Assets" in res["source"], text)
check("get_metric gives a numeric value in millions", abs(res["value_numeric"] - 4424900) < 1e-6)

res, _ = agent.execute_tool("get_metric", {"company": "APPLE", "metric": "revenue", "period": "FY2025"})
check("an unknown company comes back as an error naming the valid ones", "Valid companies" in res["error"])
res, _ = agent.execute_tool("get_metric", {"company": "JPM", "metric": "ebitda", "period": "FY2025"})
check("an unknown metric comes back as an error naming the valid keys", "Valid metric keys" in res["error"])
res, _ = agent.execute_tool("get_metric", {"company": "JPM", "metric": "revenue", "period": "last year"})
check("an unreadable period comes back as an error", "error" in res and "FY2025" in res["error"], str(res))
res, _ = agent.execute_tool("calculate", {"operation": "add", "values": [3930.793, 3814.655, 4136.551]})
check("calculate adds exactly", res.get("result") == 11881.999, res)
res, _ = agent.execute_tool("calculate", {"operation": "average", "values": "[10, 20, 30]"})
check("calculate accepts a list sent as text", res.get("result") == 20, res)
res, _ = agent.execute_tool("calculate", {"operation": "percent_change", "old": 100, "new": 150})
check("calculate percent change", res.get("result") == 50, res)
res, _ = agent.execute_tool("calculate", {"operation": "percent_change", "old": 100})
check("calculate names a missing argument", "error" in res and "new" in res["error"], res)
res, _ = agent.execute_tool("calculate", {"operation": "median", "values": [1, 2]})
check("calculate rejects an unknown operation", "error" in res and "Choose one of" in res["error"], res)
check("calculate is among the tools", "calculate" in [t["function"]["name"] for t in agent.TOOLS])
res, _ = agent.execute_tool("delete_everything", {})
check("an unknown tool is refused", "Unknown tool" in res["error"])
res, _ = agent.execute_tool("get_metric", "not an object")
check("non-object arguments are refused", "error" in res)
res, _ = agent.execute_tool("get_metric", {"company": "GE", "metric": "deposits", "period": "FY2025"})
check("a metric the company does not report is reported, not guessed", "does not report" in res["error"], str(res))

res, _ = agent.execute_tool("metric_ratio", {"company": "SPG", "numerator": "net_income", "denominator": "total_assets", "period": "FY2025"})
check("metric_ratio gives 13.21 percent for SPG", res.get("percent") == 13.21, str(res))
res, _ = agent.execute_tool("metric_change", {"company": "GE", "metric": "revenue", "from_period": "FY2024", "to_period": "FY2025"})
check("metric_change gives the difference and percent", res.get("percent_change") == 18.48 and "$7,153 million" in res["difference"], str(res))
res, _ = agent.execute_tool("compare_companies", {"metric": "total_assets", "period": "FY2025", "companies": ["JPM", "GE"]})
check("compare_companies returns one result per company", len(res["results"]) == 2)
res, _ = agent.execute_tool("metric_series", {"company": "SPG", "metric": "eps_diluted", "periods": ["FY2023", "FY2024"]})
check("metric_series returns each period", [r["value"] for r in res["results"]] == ["$6.98 per share", "$7.26 per share"], str(res))
res, _ = agent.execute_tool("get_metric", {"company": "JPM", "metric": "net_income", "period": "FY2025 Q2", "basis": "ytd"})
check("basis ytd gives the six-month figure", res["value"] == "$29,630 million", str(res))

res, _ = agent.execute_tool("search_filings", {"question": "ending occupancy"}, rag_fn=rag_stub)
check("search_filings returns the cited answer", "96.4%" in res["answer"] and res["sources"], str(res))
res, _ = agent.execute_tool("search_filings", {"question": ""}, rag_fn=rag_stub)
check("an empty filings question is refused", "error" in res)
res, _ = agent.execute_tool("sql_query", {"question": "R and D"}, sql_fn=lambda q: SqlStub())
check("sql_query labels its result as unverified", "unverified" in res["note"] and res["rows"] == [[1580.0]], str(res))

# list arguments sent as text, and alternative argument names
res, _ = agent.execute_tool("compare_companies", {"metric": "total_assets", "period": "FY2025", "companies": "['JPM', 'GE']"})
check("a list sent as Python-style text is accepted", len(res.get("results", [])) == 2, str(res))
res, _ = agent.execute_tool("compare_companies", {"metric": "total_assets", "period": "FY2025", "companies": '["JPM", "SPG"]'})
check("a list sent as JSON text is accepted", [r["company"] for r in res.get("results", [])] == ["JPM", "SPG"], str(res))
res, _ = agent.execute_tool("compare_companies", {"metric": "total_assets", "period": "FY2025", "companies": "JPM, GE"})
check("a comma-separated string is accepted", len(res.get("results", [])) == 2, str(res))
res, _ = agent.execute_tool("metric_series", {"company": "SPG", "metric": "eps_diluted", "periods": "['FY2023', 'FY2024']"})
check("periods sent as text are accepted", len(res.get("results", [])) == 2, str(res))
res, _ = agent.execute_tool("compare_companies", {"metric": "total_assets", "period": "FY2025", "companies": []})
check("an empty list is still refused", "non-empty list" in res["error"])
res, _ = agent.execute_tool("sql_query", {"query": "R and D"}, sql_fn=lambda q: SqlStub())
check("sql_query accepts 'query' for 'question'", "rows" in res, str(res))
res, _ = agent.execute_tool("get_metric", {"company": "JPM", "metric": "revenue", "period": "FY2025", "denominator": "x"})
check("extra arguments are ignored", res.get("value") == "$182,447 million", str(res))

# ---------------------------------------------------------------- reading the model's reply
check("a native tool call is read", agent.read_tool_calls(call("get_metric", company="JPM")) == [("get_metric", {"company": "JPM"})])
check("a tool call written as JSON text is read",
      agent.read_tool_calls(say('{"name": "get_metric", "parameters": {"company": "GE"}}')) == [("get_metric", {"company": "GE"})])
check("string arguments are parsed",
      agent.read_tool_calls({"tool_calls": [{"function": {"name": "get_metric", "arguments": '{"company": "GE"}'}}]})
      == [("get_metric", {"company": "GE"})])
check("plain text is not a tool call", agent.read_tool_calls(say("SPG had the highest ratio.")) == [])
check("JSON naming an unknown tool is not a tool call", agent.read_tool_calls(say('{"name": "rm", "parameters": {}}')) == [])

# ---------------------------------------------------------------- number grounding
steps = [{"tool": "metric_ratio", "args": {}, "result_text": json.dumps({"percent": 13.21, "inputs": [{"value": "$5,364.12 million"}]})}]
check("a number from a tool result is grounded", agent.ungrounded_numbers("SPG had 13.21%.", steps) == [])
check("a number in millions or dollars is grounded", agent.ungrounded_numbers("Net income was $5,364.12 million.", steps) == [])
check("an invented number is reported", agent.ungrounded_numbers("SPG had 14.5%.", steps) == [14.5])
check("years and small counts are ignored", agent.ungrounded_numbers("In 2025, 2 of 3 companies.", steps) == [])
check("numbers in the question are allowed", agent.ungrounded_numbers("Above $40 billion.", [], "exceed $40 billion") == [])

# ---------------------------------------------------------------- the loop
q = "Which company had the highest net income as a percentage of total assets in 2025?"
model = scripted(
    call("metric_ratio", company="JPM", numerator="net_income", denominator="total_assets", period="FY2025"),
    call("metric_ratio", company="GE", numerator="net_income", denominator="total_assets", period="FY2025"),
    call("metric_ratio", company="SPG", numerator="net_income", denominator="total_assets", period="FY2025"),
    say("SPG had the highest ratio, 13.21% (GE 6.69%, JPM 1.29%)."))
r = agent.run_agent(q, chat=model)
check("the loop calls three tools and then answers", r.finished and len(r.steps) == 3 and "SPG" in r.answer, str(r))
check("a grounded answer has no ungrounded numbers", r.ungrounded == [], str(r.ungrounded))

model = scripted(call("get_metric", company="JPM", metric="ebitda", period="FY2025"),
                 call("get_metric", company="JPM", metric="revenue", period="FY2025"),
                 say("JPM total revenue was $182,447 million in FY2025."))
r = agent.run_agent("JPM revenue 2025", chat=model)
check("the model can correct itself after a tool error", r.finished and len(r.steps) == 2 and "error" in r.steps[0]["result_text"])

model = scripted(call("get_metric", company="JPM", metric="revenue", period="FY2025"),
                 say("JPM revenue was $190,000 million."))
r = agent.run_agent("JPM revenue 2025", chat=model)
check("an invented number is flagged", r.ungrounded == [190000.0], str(r.ungrounded))

endless = lambda msgs: call("get_metric", company="JPM", metric="revenue", period="FY2025")
r = agent.run_agent("loop", chat=endless, max_steps=3)
check("the step limit stops a loop", not r.finished and len(r.steps) == 3 and "Stopped" in r.error, str(r))

def broken(msgs):
    raise ConnectionError("Ollama is not running")
r = agent.run_agent("x", chat=broken)
check("a model failure is reported, not raised", not r.finished and "ConnectionError" in r.error)

bad_call = call("get_metric", company="JPM", metric="ebitda", period="FY2025")
r = agent.run_agent("x", chat=scripted(bad_call, bad_call, say("never reached")))
check("repeating a failing call stops the loop", not r.finished and "repeated" in r.error and len(r.steps) == 2, str(r))
r = agent.run_agent("x", chat=scripted(say('{"company": "GE", "value": "$1"}')))
check("raw tool output is not accepted as an answer", not r.finished and "raw tool output" in r.error, str(r))
check("the system prompt names the metric keys", "total_assets" in agent.SYSTEM_PROMPT and "__METRICS__" not in agent.SYSTEM_PROMPT)
check("a millions column holding dollars is shown correctly",
      "11,881.999 million (the query returned dollars" in router.format_sql_rows(["total_millions"], [(11881999000.0,)]))
check("an empty reply is not a finished answer", not agent.run_agent("x", chat=scripted(say(""))).finished)

# ---------------------------------------------------------------- the router's handoff
sql_q = "What was the median of JPMorgan's net income over 2023, 2024 and 2025?"
check("without the agent this question goes to the SQL fallback", router.route(sql_q, use_model=False).route == "sql")
r = router.route(sql_q, use_model=False, use_agent=True)
check("with the agent it goes to the agent, with SQL as the fallback", r.route == "agent" and r.fallback == "sql", f"{r.route} {r.fallback}")

for q2 in ["What was JPMorgan's total assets at December 31, 2025?",          # template
           "What was GE Aerospace's segment revenue in 2025?",               # filings only
           "What was Apple's total revenue in 2025?",                       # decline
           "What were JPMorgan's Standardized CET1 capital ratio and its total assets at December 31, 2025?"]:   # split
    check("the agent is not used for: " + q2[:50], router.route(q2, use_model=False, use_agent=True).route != "agent")

fake = lambda question: agent.AgentResult(question=question, answer="SPG had the highest ratio, 13.21%.", finished=True,
                                          steps=[{"tool": "metric_ratio", "args": {"company": "SPG"},
                                                  "result_text": json.dumps({"percent": 13.21, "source": "SPG 10-K FY2025, XBRL concept us-gaap:Assets"})}])
r = router.answer(sql_q, use_model=False, use_agent=True, agent_fn=fake, rag_fn=rag_stub, sql_fn=lambda x: SqlStub())
check("an agent answer carries the warning, the steps and the sources",
      "tool-calling agent" in r.answer and "metric_ratio" in r.answer and r.answer.startswith("SPG had") and r.sources and "agent" in r.flags, r.answer)

unfinished = lambda question: agent.AgentResult(question=question, error="Stopped after 6 tool calls without a final answer.")
r = router.answer(sql_q, use_model=False, use_agent=True, agent_fn=unfinished, rag_fn=rag_stub, sql_fn=lambda x: SqlStub())
check("when the agent does not finish, the Level 2 route answers",
      "agent did not finish; fallback used" in r.flags and r.route == "sql" and "research_millions: $1,580 million" in r.answer, f"{r.route} {r.flags}")

bad = lambda question: agent.AgentResult(question=question, answer="SPG had 99%.", finished=True,
                                         steps=[{"tool": "x", "args": {}, "result_text": "{}"}], ungrounded=[99.0])
r = router.answer(sql_q, use_model=False, use_agent=True, agent_fn=bad, rag_fn=rag_stub, sql_fn=lambda x: SqlStub())
check("an agent answer with ungrounded numbers is flagged", "ungrounded numbers" in r.flags and "not found in any tool result" in r.answer)

print()
if failures:
    print(f"{len(failures)} check(s) failed.")
    sys.exit(1)
print("All checks passed.")
