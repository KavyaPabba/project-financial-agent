"""
sql_agent.py

Level 2, step 5: the fallback for questions that fit none of the query
templates in structured_tools.py. The language model reads the database
schema and writes one SQL query; our code then checks it, runs it safely and
returns the rows together with the query, so a person can verify it.

Pipeline
    question
      -> candidate_concepts(): the 12 XBRL concepts whose labels best match the
         question (so the model sees real concept names, not guesses)
      -> model writes one SELECT (or replies NO_SQL when the database cannot answer)
      -> validate_sql(): static checks (single statement, SELECT only, no comments)
      -> run_sql(): executes on a READ-ONLY connection with an authorizer that
         allows only SELECT on the known tables and views and a short list of
         safe functions, a time limit, and a row limit
      -> one repair attempt: if the query fails, the error is shown to the
         model and it may correct itself once

Guardrails matter because a generated query can fail in two ways: it can be
unsafe (our checks stop this) or it can run and still be wrong (this is why
the query is always returned and why the evaluation measures correctness).

Usage
    python3 scripts/sql_agent.py "What was JPM's average annual net income from 2023 to 2025?"
Needs Ollama running with the mistral model.
"""

import json
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB_PATH = os.environ.get("FINANCIALS_DB_PATH") or os.path.join(ROOT, "data", "structured", "financials.db")

ALLOWED_TABLES = {"companies", "filings", "concepts", "facts", "latest_facts", "original_facts"}
ALLOWED_FUNCTIONS = {
    "abs", "round", "sum", "avg", "min", "max", "count", "total", "coalesce", "ifnull", "nullif", "iif",
    "cast", "substr", "substring", "lower", "upper", "length", "trim", "ltrim", "rtrim", "replace", "instr",
    "printf", "typeof", "date", "strftime", "like", "glob", "group_concat", "row_number", "rank", "dense_rank",
    "lag", "lead", "first_value", "last_value", "nth_value", "percent_rank", "cume_dist", "ntile", "sqrt", "power",
    "pow", "ln", "log", "exp", "ceil", "ceiling", "floor",
}
MAX_ROWS = 200
TIME_LIMIT_SECONDS = 5.0
FORBIDDEN_WORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|replace\s+into|"
    r"load_extension|begin|commit|rollback|savepoint|truncate)\b", re.IGNORECASE)

SCHEMA_TEXT = """Database (SQLite), read-only. Amounts are raw US dollars unless noted.

TABLE companies(ticker, cik, name)            -- ticker is JPM, GE or SPG
TABLE filings(accession, ticker, form, fiscal_year, fiscal_period, filed, in_corpus)
TABLE concepts(taxonomy, concept, label, description)
TABLE facts(ticker, taxonomy, concept, unit, period_start, period_end, period_type, value, accession)
VIEW latest_facts(ticker, taxonomy, concept, unit, period_start, period_end, period_type, value,
                  accession, form, fiscal_year, fiscal_period, filed, in_corpus)
VIEW original_facts(same columns)             -- value as first reported (before any restatement)

Rules
- Use the view latest_facts unless the question asks what a filing originally reported (then original_facts).
- period_type is one of: annual (12 months), quarter (3 months), ytd6 (6 months), ytd9 (9 months),
  instant (a balance at a date, for balance-sheet items such as Assets, Liabilities, Deposits).
- All three companies have fiscal years ending December 31. Quarter ends are 03-31, 06-30 and 09-30.
  There is no fourth-quarter fact: use the annual figure for full years.
- Flow items (revenue, net income, cash flow) use period_type annual or quarter. Balance items use instant.
- Filter dollar amounts with unit = 'USD'. Per-share amounts have unit = 'USD/shares'.
- Use the exact concept names listed under "Likely concepts".
- Never filter on fiscal_year, fiscal_period or period_start: they describe the filing, not the period of the value.
  Always select periods with period_end together with period_type.
- To compare or combine two periods or two concepts in one query use SUM(CASE WHEN ... THEN value END) in a single
  SELECT, never a bare 'value FROM' inside parentheses. Every sub-select must be a complete SELECT statement.
- For dollar amounts, show millions as value/1e6 and name the column with _millions.
- When returning individual facts, include the columns concept and accession so the source can be cited.
- Never invent a concept. If the database cannot answer the question (for example segment revenue, funds
  from operations, property counts, headcount, or anything not in the schema), reply exactly: NO_SQL: <short reason>
- Reply with ONE SQL statement only, with no explanation and no markdown fences."""

FEW_SHOT = [
    ("Which company had the largest total assets at the end of 2025?",
     "SELECT ticker, value/1e6 AS total_assets_millions, concept, accession FROM latest_facts "
     "WHERE concept='Assets' AND unit='USD' AND period_type='instant' AND period_end='2025-12-31' "
     "ORDER BY value DESC LIMIT 1"),
    ("What was GE's average annual revenue from 2023 to 2025?",
     "SELECT AVG(value)/1e6 AS avg_revenue_millions FROM latest_facts WHERE ticker='GE' AND concept='Revenues' "
     "AND unit='USD' AND period_type='annual' AND period_end IN ('2023-12-31','2024-12-31','2025-12-31')"),
    ("Show Simon's diluted EPS for each quarter of 2024.",
     "SELECT period_end, value AS eps_diluted, concept, accession FROM latest_facts WHERE ticker='SPG' "
     "AND concept='EarningsPerShareDiluted' AND unit='USD/shares' AND period_type='quarter' "
     "AND period_end LIKE '2024-%' ORDER BY period_end"),
    ("By what percentage did GE's total assets grow from the end of 2023 to the end of 2025?",
     "SELECT (SUM(CASE WHEN period_end='2025-12-31' THEN value END) - SUM(CASE WHEN period_end='2023-12-31' THEN value END)) "
     "* 100.0 / SUM(CASE WHEN period_end='2023-12-31' THEN value END) AS growth_percent FROM latest_facts "
     "WHERE ticker='GE' AND concept='Assets' AND unit='USD' AND period_type='instant' "
     "AND period_end IN ('2023-12-31','2025-12-31')"),
    ("What were SPG's net income and income tax expense in 2024?",
     "SELECT SUM(CASE WHEN concept='ProfitLoss' THEN value END)/1e6 AS net_income_millions, "
     "SUM(CASE WHEN concept='IncomeTaxExpenseBenefit' THEN value END)/1e6 AS income_tax_millions FROM latest_facts "
     "WHERE ticker='SPG' AND concept IN ('ProfitLoss','IncomeTaxExpenseBenefit') AND unit='USD' "
     "AND period_type='annual' AND period_end='2024-12-31'"),
    ("What was GE's aerospace segment revenue in 2025?",
     "NO_SQL: segment revenue is not in the database, which holds consolidated figures only"),
]


# ----------------------------------------------------------------------------
# Candidate concepts
# ----------------------------------------------------------------------------
_STOP = set("a an the of in on at to for from by with and or is are was were be been what which who how did do does as "
            "it its that this these those than then their between across during over under into out up show list "
            "much many change changed compare compared total each year years company companies all".split())
_concept_cache = None


def _words(text):
    parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", parts.lower()) if w not in _STOP and len(w) > 2}


def _load_concepts(con):
    global _concept_cache
    if _concept_cache is None:
        rows = con.execute(
            "SELECT c.concept, c.label, GROUP_CONCAT(DISTINCT lf.ticker) FROM concepts c "
            "JOIN latest_facts lf ON lf.concept = c.concept AND lf.taxonomy = 'us-gaap' "
            "WHERE c.taxonomy = 'us-gaap' AND lf.period_end >= '2023-01-01' GROUP BY c.concept, c.label").fetchall()
        _concept_cache = [(c, label or "", tickers, _words(c) | _words(label)) for c, label, tickers in rows]
    return _concept_cache


def candidate_concepts(question, con, k=12):
    """The concepts whose name or label best matches the question, with the
    companies that report them. Everyday names get a boost through the metric
    dictionary used by the templates."""
    from structured_tools import METRICS
    q_words = _words(question)
    q_lower = question.lower()
    boosted = set()
    for spec in METRICS.values():
        if any(a in q_lower for a in spec["aliases"]):
            for concepts in spec["concepts"].values():
                boosted.update(concepts)
    scored = []
    for concept, label, tickers, words in _load_concepts(con):
        score = len(q_words & words) + (3 if concept in boosted else 0)
        if score:
            scored.append((score, -len(words), concept, label, tickers))
    scored.sort(reverse=True)
    return [(c, label, tickers) for _, _, c, label, tickers in scored[:k]]


# ----------------------------------------------------------------------------
# Guardrails
# ----------------------------------------------------------------------------
class UnsafeSQL(Exception):
    pass


def validate_sql(sql):
    """Static checks. Returns the cleaned statement or raises UnsafeSQL."""
    text = sql.strip().rstrip(";").strip()
    if not text:
        raise UnsafeSQL("empty query")
    if ";" in text:
        raise UnsafeSQL("only one statement is allowed")
    if "--" in text or "/*" in text:
        raise UnsafeSQL("comments are not allowed")
    if not re.match(r"(select|with)\b", text, re.IGNORECASE):
        raise UnsafeSQL("only SELECT queries are allowed")
    m = FORBIDDEN_WORDS.search(text)
    if m:
        raise UnsafeSQL(f"forbidden keyword: {m.group(0)}")
    return text


_FACTS_RE = re.compile(r"\b(latest_facts|original_facts|facts)\b", re.IGNORECASE)
_known_concepts_cache = None


def _known_concepts(con):
    global _known_concepts_cache
    if _known_concepts_cache is None:
        _known_concepts_cache = {r[0] for r in con.execute("SELECT concept FROM concepts")}
    return _known_concepts_cache


def semantic_problems(sql, con, question=""):
    """Checks that a syntactically valid query is also a sensible one. Every
    message is written as an instruction, because it is shown to the model on
    its next attempt. Each rule comes from a mistake seen in the evaluation."""
    problems = []
    if _FACTS_RE.search(sql):
        if re.search(r"\bfiscal_(year|period)\b", sql, re.IGNORECASE):
            problems.append("fiscal_year and fiscal_period describe the FILING that reported a value, not the period "
                            "the value refers to. Select periods with period_end (for example period_end='2024-12-31') "
                            "and period_type instead.")
        if not re.search(r"\bperiod_type\b", sql, re.IGNORECASE):
            problems.append("Add a period_type filter (annual, quarter, ytd6, ytd9 or instant). Without it quarterly, "
                            "year-to-date and annual values are mixed together.")
        if re.search(r"\bperiod_start\b\s*(=|in\b|like\b|>|<)", sql, re.IGNORECASE):
            problems.append("Do not filter on period_start. Select periods with period_end and period_type.")
        if re.search(r"\bcount\s*\(\s*distinct\s+accession\b", sql, re.IGNORECASE):
            problems.append("To count periods or years use COUNT(DISTINCT period_end). An accession number identifies a "
                            "filing, and one filing reports several periods.")
        if "USD/shares" not in sql:
            for m in re.finditer(r"\bvalue\s*(?:>=|<=|>|<)\s*([0-9]+(?:\.[0-9]+)?)(?![0-9eE/])", sql):
                if float(m.group(1)) < 1e6:
                    problems.append(f"value is in raw US dollars, so a threshold of {m.group(1)} is far too small. "
                                    f"Compare value/1e6 with the amount in millions (for example value/1e6 > 40000 "
                                    f"for $40 billion).")
                    break
        if re.search(r"\*\s*(?:1e6|1e\+6|1000000)\b", sql, re.IGNORECASE):
            problems.append("Multiplying by 1e6 makes a number a million times too large. To show millions DIVIDE the "
                            "raw dollar value by 1e6.")
        if re.search(r"\b(percent|percentage|ratio|rate|share of|proportion)\b|%", question, re.IGNORECASE) \
                and not re.search(r"\b100(\.0)?\b", sql):
            problems.append("The question asks for a percentage or ratio, so compute it inside the query "
                            "(numerator * 100.0 / denominator) instead of returning the two inputs.")
    known = _known_concepts(con)
    for lit in dict.fromkeys(re.findall(r"'([^']+)'", sql)):
        if re.fullmatch(r"[A-Z][A-Za-z0-9]{5,}", lit) and lit not in known:
            problems.append(f"The concept '{lit}' does not exist in the database. Use only concept names from the "
                            f"'Likely concepts' list, or reply NO_SQL: <reason> if none of them fits the question.")
    for clause in re.finditer(r"\bticker\s*(?:=|in)\s*\(?([^)]*?)(?=\)|\band\b|\bor\b|\bgroup\b|\border\b|$)", sql,
                              re.IGNORECASE):
        for t in re.findall(r"'([^']+)'", clause.group(1)):
            if t.upper() not in {"JPM", "GE", "SPG"}:
                problems.append(f"The ticker '{t}' is not in the database, which holds JPM, GE and SPG only. "
                                f"Reply NO_SQL: <reason> if the question is about another company.")
    return problems


def result_problems(columns, rows):
    """Checks on the returned rows. Two columns that are identical in every
    row almost always mean one measure was selected twice under two names."""
    problems = []
    if rows and all(c is None for r in rows for c in r):
        problems.append("The query returned only NULL values. The concept, unit or period does not match any data. "
                        "Check the concept and period, or reply NO_SQL: <reason> if the database does not hold this.")
    elif rows:
        # a result column that is NULL in every row (a ticker next to an empty value) is not an answer
        for i, name in enumerate(columns):
            if all(r[i] is None for r in rows):
                problems.append(f"The column '{name}' is NULL in every row, so the query computed nothing for it. "
                                "A SUM(CASE ...) over a concept that does not exist for that ticker or period gives NULL; "
                                "check the concept names and periods, or reply NO_SQL: <reason>.")
    if len(rows) >= 2:
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                if columns[i] != columns[j] and all(r[i] == r[j] for r in rows):
                    problems.append(
                        f"The columns '{columns[i]}' and '{columns[j]}' contain identical values in every row. To show "
                        f"two different concepts side by side use SUM(CASE WHEN concept='A' THEN value END) AS a, "
                        f"SUM(CASE WHEN concept='B' THEN value END) AS b, with no GROUP BY.")
    return problems


def _authorizer(action, arg1, arg2, dbname, source):
    OK, DENY = sqlite3.SQLITE_OK, sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_SELECT:
        return OK
    if action == sqlite3.SQLITE_READ:
        return OK if (arg1 or "").lower() in ALLOWED_TABLES else DENY
    if action == sqlite3.SQLITE_FUNCTION:
        return OK if (arg2 or "").lower() in ALLOWED_FUNCTIONS else DENY
    if action == getattr(sqlite3, "SQLITE_RECURSIVE", 33):
        return OK
    return DENY


def connect(path=None):
    path = path or DB_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"No database at {path}. Run scripts/build_xbrl_db.py first.")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.set_authorizer(_authorizer)
    return con


def run_sql(sql, con=None, max_rows=MAX_ROWS, time_limit=TIME_LIMIT_SECONDS):
    """Validate and run a query. Returns (columns, rows, truncated)."""
    text = validate_sql(sql)
    own = con is None
    con = con or connect()
    deadline = time.time() + time_limit
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        cur = con.execute(f"SELECT * FROM ({text}) LIMIT {max_rows + 1}")
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise UnsafeSQL(f"query took longer than {time_limit} seconds") from e
        raise
    except sqlite3.DatabaseError as e:
        raise UnsafeSQL(f"query rejected: {e}") from e
    finally:
        con.set_progress_handler(None, 0)
        if own:
            con.close()
    truncated = len(rows) > max_rows
    return columns, rows[:max_rows], truncated


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
@dataclass
class SqlResult:
    question: str
    sql: Optional[str] = None
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    truncated: bool = False
    declined: bool = False
    reason: Optional[str] = None       # reason for a decline or the final error
    attempts: int = 0
    concepts: list = field(default_factory=list)
    errors: list = field(default_factory=list)   # errors of failed attempts
    seconds: float = 0.0


def build_messages(question, concepts, error=None, previous_sql=None):
    listing = "\n".join(f"- {c}: {label} (reported by {tickers})" for c, label, tickers in concepts) or "- (none found)"
    system = f"{SCHEMA_TEXT}\n\nLikely concepts for this question:\n{listing}"
    messages = [{"role": "system", "content": system}]
    for q, a in FEW_SHOT:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": question})
    if error:
        messages.append({"role": "assistant", "content": previous_sql or ""})
        messages.append({"role": "user", "content":
                         f"That query failed: {error}\nWrite one corrected SQL statement, or reply NO_SQL: <reason>."})
    return messages


def extract_sql(text):
    t = text.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", t, re.DOTALL | re.IGNORECASE)
    if fence:
        t = fence.group(1).strip()
    return t


DEFAULT_MODEL = "llama3.1:8b"   # chosen from the Mistral and Llama comparison on data/eval/sql_questions.json
MAX_ATTEMPTS = 3


def answer_with_sql(question, model=DEFAULT_MODEL, num_ctx=4096, con=None, ask_model=None):
    """ask_model(messages) -> text. Defaults to the local Ollama model; tests
    pass a stand-in."""
    if ask_model is None:
        from generate import call_ollama
        ask_model = lambda messages: call_ollama(messages, model=model, num_ctx=num_ctx)["message"]["content"]
    start = time.time()
    own = con is None
    con = con or connect()
    result = SqlResult(question=question)
    try:
        result.concepts = candidate_concepts(question, con)
        error = previous = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result.attempts = attempt
            raw = ask_model(build_messages(question, result.concepts, error, previous))
            sql = extract_sql(raw)
            if sql.upper().startswith("NO_SQL"):
                result.declined = True
                result.reason = sql[6:].lstrip(": ").strip() or "the database cannot answer this"
                break
            result.sql = sql
            try:
                cleaned = validate_sql(sql)
                problems = semantic_problems(cleaned, con, question)
                if not problems:
                    result.columns, result.rows, result.truncated = run_sql(cleaned, con)
                    problems = result_problems(result.columns, result.rows)
                if not problems:
                    result.reason = None
                    break
                error = " ".join(problems)
            except (UnsafeSQL, sqlite3.Error) as e:
                error = str(e)
            previous = sql
            result.errors.append(error)
            result.reason = error
            result.rows, result.columns = [], []
    finally:
        result.seconds = round(time.time() - start, 1)
        if own:
            con.close()
    return result


def format_result(r, max_show=12):
    lines = [f"Question: {r.question}"]
    if r.declined:
        lines.append(f"Declined: {r.reason}")
    else:
        lines.append(f"SQL: {r.sql}")
        if r.reason:
            lines.append(f"Failed after {r.attempts} attempt(s): {r.reason}")
        else:
            lines.append(f"Columns: {r.columns}")
            for row in r.rows[:max_show]:
                lines.append("  " + " | ".join(str(c) for c in row))
            if len(r.rows) > max_show or r.truncated:
                lines.append(f"  ... ({len(r.rows)} rows returned{', truncated' if r.truncated else ''})")
            if r.errors:
                lines.append(f"(first attempt failed: {r.errors[0]})")
    lines.append(f"({r.attempts} attempt(s), {r.seconds}s)")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python3 scripts/sql_agent.py "your question"')
    print(format_result(answer_with_sql(" ".join(sys.argv[1:]))))


if __name__ == "__main__":
    main()
