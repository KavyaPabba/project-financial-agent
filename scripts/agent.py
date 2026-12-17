"""
agent.py

Level 3: a tool-calling agent for the questions the rule router cannot finish.

The router (router.py) answers most questions on its own: a tested template,
the filings (RAG), a split, or a decline. The agent takes over only when the
router would otherwise fall back to model-written SQL, or when it found a
company, metric and period but could not complete the plan. For those
questions the model chooses tools one step at a time and reads each result
before the next step.

Tools (all return text the model reads; every figure carries its source):
    get_metric, metric_series, metric_change, metric_ratio, compare_companies
                     the tested templates of structured_tools.py
    search_filings   the RAG pipeline over the 36 filings
    sql_query        the guarded, model-written SQL fallback (unverified)

Safeguards
  * Tool inputs are checked (company, metric, period) and a bad input comes
    back as an error message that names the valid choices.
  * At most MAX_STEPS tool calls per question.
  * The model never does arithmetic: changes, ratios and totals come from tools.
  * Every number in the final answer must appear in a tool result or in the
    question. Numbers that do not are reported with the answer.
  * Every step (tool, inputs, result) is kept with the answer.

Usage (normally through router.py):
    python3 scripts/agent.py "Which company had the highest net income as a percent of total assets in 2025?"
"""

import json
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import structured_tools as st
import calculator

AGENT_MODEL = "llama3.1:8b"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MAX_STEPS = 6
NUM_CTX = 8192
TOL = 0.005

SYSTEM_PROMPT = """You answer questions about three companies, JPM (JPMorgan), GE and SPG (Simon Property Group), by calling tools. Questions about these three companies are always in scope: answer them.

Rules:
1. Every number in your answer must come from a tool result. Never recall figures and never do arithmetic yourself: use the calculate tool for every sum, average, difference, ratio, share, multiple, growth rate, count and ranking, passing the figures the other tools returned. If no tool can produce a figure, say what you found and that the rest cannot be computed.
2. Use get_metric, metric_series, metric_change, metric_ratio and compare_companies for these metric keys: __METRICS__. Use search_filings for other figures in the filings (segments, FFO, headcount, occupancy, capital ratios). Use sql_query only if nothing else fits; its results are unverified.
3. Call one tool at a time and read the result first. At most 6 calls. Lists must be real JSON lists, for example ["JPM", "GE"].
4. To compare companies on a derived figure, call the tool once per company, then compare the numbers the tools returned.
5. If a tool returns an error or no value, say so. Do not guess.
6. Decline only if the question is about a company other than JPM, GE or SPG, or asks for a prediction.
7. Periods: "FY2025" is the fiscal year (ending December 31), "FY2025 Q2" the three months ended June 30; basis "ytd" gives the six or nine months to date.
8. Final answer: plain text, short, each figure with company, period and unit, plus any note a tool gave. Never paste raw tool output."""
SYSTEM_PROMPT = SYSTEM_PROMPT.replace("__METRICS__", ", ".join(st.METRICS))


# ----------------------------------------------------------------------------
# Tool definitions
# ----------------------------------------------------------------------------
_METRIC_KEYS = list(st.METRICS)
_COMPANY = {"type": "string", "enum": ["JPM", "GE", "SPG"], "description": "Company ticker"}
_METRIC = {"type": "string", "enum": _METRIC_KEYS, "description": "Metric key"}
_PERIOD = {"type": "string", "description": 'Period such as "FY2025", "FY2025 Q1" or "2024"'}
_BASIS = {"type": "string", "enum": ["quarter", "ytd"], "description": "quarter (default) or ytd"}


def _fn(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOLS = [
    _fn("get_metric", "One figure for one company and period.",
        {"company": _COMPANY, "metric": _METRIC, "period": _PERIOD, "basis": _BASIS}, ["company", "metric", "period"]),
    _fn("metric_series", "The same figure for several periods.",
        {"company": _COMPANY, "metric": _METRIC, "periods": {"type": "array", "items": {"type": "string"}}, "basis": _BASIS},
        ["company", "metric", "periods"]),
    _fn("metric_change", "Difference and percent change of a figure between two periods.",
        {"company": _COMPANY, "metric": _METRIC, "from_period": _PERIOD, "to_period": _PERIOD, "basis": _BASIS},
        ["company", "metric", "from_period", "to_period"]),
    _fn("metric_ratio", "One figure as a percent of another for the same period, for example net_income over total_assets.",
        {"company": _COMPANY, "numerator": _METRIC, "denominator": _METRIC, "period": _PERIOD, "basis": _BASIS},
        ["company", "numerator", "denominator", "period"]),
    _fn("compare_companies", "The same figure for several companies in one period.",
        {"metric": _METRIC, "period": _PERIOD,
         "companies": {"type": "array", "items": {"type": "string", "enum": ["JPM", "GE", "SPG"]}}, "basis": _BASIS},
        ["metric", "period", "companies"]),
    _fn("calculate", "Exact arithmetic on numbers you got from other tools. Operations and their arguments: "
        + "; ".join(f"{k} ({v[0]})" for k, v in calculator.OPERATIONS.items()) + ". Use the same unit for all figures.",
        {"operation": {"type": "string", "enum": list(calculator.OPERATIONS)},
         "values": {"type": "array", "items": {"type": "number"}}, "other_values": {"type": "array", "items": {"type": "number"}},
         "labels": {"type": "array", "items": {"type": "string"}}, "highest": {"type": "boolean"},
         "a": {"type": "number"}, "b": {"type": "number"}, "old": {"type": "number"}, "new": {"type": "number"},
         "numerator": {"type": "number"}, "denominator": {"type": "number"}, "part": {"type": "number"},
         "start": {"type": "number"}, "end": {"type": "number"}, "years": {"type": "number"}, "threshold": {"type": "number"}},
        ["operation"]),
    _fn("search_filings", "Ask the 36 SEC filings (FY2023 to FY2025) a question in plain words. Use for segments, FFO, "
        "headcount, occupancy, capital ratios and anything outside the metric lists. Returns a cited answer.",
        {"question": {"type": "string", "description": "A complete, self-contained question that names the company and period"}},
        ["question"]),
    _fn("sql_query", "Last resort: a model-written database query for figures outside the metric lists (for example "
        "research and development expense or dividends per share). Results are unverified.",
        {"question": {"type": "string", "description": "A complete, self-contained question"}}, ["question"]),
]


# ----------------------------------------------------------------------------
# Tool execution
# ----------------------------------------------------------------------------
def _num(d):
    return None if d is None else float(d)


def _fact_json(f):
    out = {"company": f.company, "metric": f.metric, "label": f.label, "period": f.period}
    if f.error:
        out["error"] = f.error
        return out
    out["value"] = f.display()
    out["value_numeric"] = _num(f.value) / (1e6 if f.unit == "USD" else 1)
    out["unit"] = "USD millions" if f.unit == "USD" else f.unit
    out["source"] = st.citation(f)
    notes = []
    if f.note:
        notes.append(f.note)
    if f.restated:
        notes.append(f"First reported as {st.format_value(f.original_value, f.unit)}, later restated; the restated value is shown.")
    if notes:
        out["notes"] = notes
    return out


class ToolError(Exception):
    pass


def _check_company(c):
    c = str(c or "").upper()
    if c not in st.COMPANIES:
        raise ToolError(f"Unknown company {c!r}. Valid companies: JPM, GE, SPG.")
    return c


def _check_metric(m):
    if m not in st.METRICS:
        raise ToolError(f"Unknown metric {m!r}. Valid metric keys: {', '.join(st.METRICS)}.")
    return m


def _as_list(x, what):
    """A list argument. Small models often send a list as text such as "['JPM', 'GE']"."""
    if isinstance(x, list):
        out = x
    elif isinstance(x, str):
        text = x.strip()
        try:
            out = json.loads(text)
        except ValueError:
            try:
                import ast
                out = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                out = [t.strip(" '\"") for t in text.strip("[]").split(",") if t.strip(" '\"")]
        if not isinstance(out, list):
            out = [out]
    else:
        out = []
    out = [str(i) for i in out if str(i).strip()]
    if not out:
        raise ToolError(f"{what} must be a non-empty list, for example [\"JPM\", \"GE\"].")
    return out


def _question_arg(args):
    return str(args.get("question") or args.get("query") or args.get("q") or "").strip()


def _basis(args):
    b = args.get("basis") or "quarter"
    if b not in ("quarter", "ytd"):
        raise ToolError("basis must be 'quarter' or 'ytd'.")
    return b


def _parse(p, basis):
    try:
        return st.parse_period(p, basis)
    except ValueError as e:
        raise ToolError(f"{e}. Use a period like 'FY2025' or 'FY2025 Q2'.")


def execute_tool(name, args, rag_fn=None, sql_fn=None):
    """Runs one tool call. Returns (result_dict, display_text). Never raises:
    a bad call comes back as {"error": ...} so the model can correct itself."""
    try:
        if not isinstance(args, dict):
            raise ToolError("Tool arguments must be a JSON object.")
        if name == "get_metric":
            b = _basis(args)
            res = _fact_json(st.get_metric(_check_company(args.get("company")), _check_metric(args.get("metric")),
                                           _parse(args.get("period"), b), basis=b))
        elif name == "metric_series":
            b = _basis(args)
            periods = _as_list(args.get("periods") or args.get("period"), "periods")
            c, m = _check_company(args.get("company")), _check_metric(args.get("metric"))
            res = {"results": [_fact_json(st.get_metric(c, m, _parse(p, b), basis=b)) for p in periods]}
        elif name == "metric_change":
            b = _basis(args)
            ch = st.metric_change(_check_company(args.get("company")), _check_metric(args.get("metric")),
                                  _parse(args.get("from_period"), b), _parse(args.get("to_period"), b), basis=b)
            res = {"company": ch.company, "metric": ch.metric, "from": _fact_json(ch.start), "to": _fact_json(ch.end)}
            if ch.error:
                res["error"] = ch.error
            else:
                res["difference"] = ch.display()
                res["difference_numeric"] = _num(ch.difference) / (1e6 if ch.end.unit == "USD" else 1)
                res["percent_change"] = None if ch.percent is None else round(_num(ch.percent), 2)
                if ch.notes:
                    res["notes"] = ch.notes
        elif name == "metric_ratio":
            b = _basis(args)
            ag = st.metric_ratio(_check_company(args.get("company")), _check_metric(args.get("numerator")),
                                 _check_metric(args.get("denominator")), _parse(args.get("period"), b), basis=b)
            res = {"company": args.get("company"), "label": ag.label, "period": str(args.get("period"))}
            if ag.error:
                res["error"] = ag.error
            else:
                res["percent"] = round(_num(ag.value), 2)
                res["inputs"] = [_fact_json(f) for f in ag.facts]
        elif name == "compare_companies":
            b = _basis(args)
            cs = _as_list(args.get("companies") or args.get("company"), "companies")
            res = {"results": [_fact_json(f) for f in st.compare_companies(
                _check_metric(args.get("metric")), _parse(args.get("period"), b), [_check_company(c) for c in cs], b)]}
        elif name == "calculate":
            op = args.get("operation")
            if op not in calculator.OPERATIONS:
                raise ToolError(f"Unknown operation {op!r}. Choose one of: {', '.join(calculator.OPERATIONS)}.")
            kw = {k: v for k, v in args.items() if k != "operation"}
            for k in ("values", "other_values", "labels"):
                if k in kw:
                    kw[k] = _as_list(kw[k], k)
            try:
                cr = calculator.calculate(op, **kw)
            except calculator.CalcError as e:
                raise ToolError(f"{e} Arguments for {op}: {calculator.OPERATIONS[op][0]}.")
            except KeyError as e:
                raise ToolError(f"Missing argument {e}. Arguments for {op}: {calculator.OPERATIONS[op][0]}.")
            res = {"operation": op, "result": cr.number(), "unit": cr.unit, "formula": cr.formula}
        elif name == "search_filings":
            q = _question_arg(args)
            if not q:
                raise ToolError("question must not be empty.")
            if rag_fn is None:
                import router
                rag_fn = router.run_rag
            rec = rag_fn(q)
            res = {"answer": rec.get("answer"), "refused": bool(rec.get("refused")),
                   "sources": [f"[{s.get('tag')}] {s.get('company')} {s.get('filing_type')}" for s in rec.get("sources", [])],
                   "note": "Answer written by a smaller model from filing excerpts. The numbers are cited from the filings."}
        elif name == "sql_query":
            q = _question_arg(args)
            if not q:
                raise ToolError("question must not be empty.")
            if sql_fn is None:
                import sql_agent
                sql_fn = sql_agent.answer_with_sql
            r = sql_fn(q)
            if r.declined:
                res = {"error": f"The database cannot answer this: {r.reason}"}
            elif r.reason:
                res = {"error": f"The generated query failed: {r.reason}"}
            elif not r.rows:
                res = {"error": "The generated query returned no rows."}
            else:
                res = {"columns": r.columns, "rows": [list(x) for x in r.rows[:12]], "query": r.sql,
                       "note": "Generated query, unverified. Raw values are in dollars unless the column name says millions."}
        else:
            raise ToolError(f"Unknown tool {name!r}. Available tools: {', '.join(t['function']['name'] for t in TOOLS)}.")
    except ToolError as e:
        res = {"error": str(e)}
    except Exception as e:      # a failing tool must not stop the loop
        res = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return res, json.dumps(res, default=str)


# ----------------------------------------------------------------------------
# Model calls
# ----------------------------------------------------------------------------
def call_model(messages, tools=TOOLS, model=AGENT_MODEL, num_ctx=NUM_CTX, timeout=900):
    payload = {"model": model, "messages": messages, "tools": tools, "stream": False, "keep_alive": "30m",
               "options": {"temperature": 0, "num_ctx": num_ctx}}
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["message"]


def read_tool_calls(message):
    """Tool calls from a model message. Small models sometimes write the call as
    JSON text in the content instead of using the tool-call field."""
    calls = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        calls.append((fn.get("name"), args))
    if calls:
        return calls
    content = (message.get("content") or "").strip()
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if m and '"name"' in content:
        try:
            data = json.loads(m.group(0))
            name = data.get("name")
            args = data.get("parameters", data.get("arguments", {}))
            if name in {t["function"]["name"] for t in TOOLS} and isinstance(args, dict):
                return [(name, args)]
        except ValueError:
            pass
    return []


# ----------------------------------------------------------------------------
# Number grounding
# ----------------------------------------------------------------------------
def numbers_in(text):
    out = []
    for m in re.finditer(r"-?\d[\d,]*\.?\d*", text or ""):
        s = m.group(0).replace(",", "").rstrip(".")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _close(a, b):
    return abs(a - b) <= TOL * max(abs(b), 1e-9) or abs(a - b) < 0.006


def ungrounded_numbers(answer, steps, question=""):
    """Numbers in the answer that no tool result (or the question) contains.
    Years and small whole numbers (counts, list positions) are ignored."""
    pool = numbers_in(question)
    for s in steps:
        for n in numbers_in(s["result_text"]):
            pool += [n, n / 1e6, n / 1e3, n * 1e3, n * 1e6]
    bad = []
    for n in numbers_in(answer):
        if (1990 <= n <= 2035 and float(n).is_integer()) or (float(n).is_integer() and abs(n) <= 12):
            continue
        if not any(_close(n, p) or _close(abs(n), abs(p)) for p in pool):
            bad.append(n)
    return bad


# ----------------------------------------------------------------------------
# The loop
# ----------------------------------------------------------------------------
@dataclass
class AgentResult:
    question: str
    answer: str = ""
    steps: list = field(default_factory=list)       # [{tool, args, result_text}]
    ungrounded: list = field(default_factory=list)
    finished: bool = False                           # the model gave a final answer within MAX_STEPS
    error: str = ""
    seconds: float = 0.0


def run_agent(question, chat=None, rag_fn=None, sql_fn=None, max_steps=MAX_STEPS):
    """chat(messages) -> message dict; defaults to the local Ollama model."""
    chat = chat or (lambda messages: call_model(messages))
    start = time.time()
    result = AgentResult(question=question)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    failed = set()
    try:
        for _ in range(max_steps + 1):
            msg = chat(messages)
            calls = read_tool_calls(msg)
            if not calls:
                result.answer = (msg.get("content") or "").strip()
                result.finished = bool(result.answer)
                if result.answer.lstrip().startswith(("{", "[")):
                    result.finished = False
                    result.error = "The final answer was raw tool output, not a written answer."
                break
            if len(result.steps) >= max_steps:
                result.error = f"Stopped after {max_steps} tool calls without a final answer."
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                             "tool_calls": msg.get("tool_calls") or []})
            for name, args in calls[:1]:        # one call per step, as the prompt asks
                key = (name, json.dumps(args, sort_keys=True, default=str))
                res, text = execute_tool(name, args, rag_fn, sql_fn)
                result.steps.append({"tool": name, "args": args, "result_text": text})
                messages.append({"role": "tool", "content": text, "tool_name": name})
                if "error" in res and key in failed:
                    result.error = "The model repeated a call that had already failed."
                if "error" in res:
                    failed.add(key)
            if result.error:
                break
        if not result.finished and not result.error:
            result.error = "The model did not produce an answer."
    except Exception as e:
        result.error = f"{type(e).__name__}: {str(e)[:200]}"
    if result.answer:
        result.ungrounded = ungrounded_numbers(result.answer, result.steps, question)
    result.seconds = round(time.time() - start, 1)
    return result


def format_result(r):
    lines = [f"Question: {r.question}"]
    for i, s in enumerate(r.steps, 1):
        lines.append(f"  step {i}: {s['tool']}({json.dumps(s['args'])})")
    if r.answer:
        lines.append(f"Answer: {r.answer}")
    if r.ungrounded:
        lines.append(f"Numbers not found in any tool result: {r.ungrounded}")
    if r.error:
        lines.append(f"Problem: {r.error}")
    lines.append(f"({len(r.steps)} tool call(s), {r.seconds}s)")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python3 scripts/agent.py "your question"')
    print(format_result(run_agent(" ".join(sys.argv[1:]))))


if __name__ == "__main__":
    main()
