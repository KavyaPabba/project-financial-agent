"""
run_sql_eval.py

Level 2, step 5: run the model-written SQL fallback on data/eval/sql_questions.json
and check each answer automatically. Needs Ollama running with mistral.
Results are saved after each question (data/eval/sql_results.jsonl), so an
interrupted run continues where it stopped.

    python3 scripts/run_sql_eval.py
    python3 scripts/run_sql_eval.py --redo S03        # run one question again
    python3 scripts/run_sql_eval.py --model llama3.1:8b --out data/eval/sql_results_llama.jsonl

Automatic check (a hint; the final judgement is the grader's):
  answerable   every expected number appears in the returned rows, to within 0.5%,
               either as given, in millions (value / 1e6) or in thousands
               (value / 1e3); every expected string appears in some cell
  decline      the model replied NO_SQL, or the query returned no rows or failed
The generated SQL is saved with each result so it can be read and graded.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sql_agent as sa

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "eval")
QUESTIONS = os.path.join(BASE, "sql_questions.json")
TOL = 0.005


def _numbers(rows):
    out = []
    for row in rows:
        for cell in row:
            if isinstance(cell, (int, float)):
                out.extend([float(cell), float(cell) / 1e6, float(cell) / 1e3])
    return out


def _close(a, b):
    return abs(a - b) <= TOL * max(abs(b), 1e-9) or abs(a - b) < 0.006


def auto_check(q, r):
    if q["category"] == "decline":
        if r.declined:
            return "correct_decline", []
        # an empty result is not an honest decline: the model invented a query
        # and the database simply had no matching rows
        return ("empty_result_not_a_decline" if not r.rows else "failed_to_decline"), []
    if r.declined:
        return "wrongly_declined", q.get("numbers", [])
    if r.reason or not r.rows:
        return "query_failed", q.get("numbers", [])
    nums, missing = _numbers(r.rows), []
    for want in q.get("numbers", []):
        if not any(_close(n, want) for n in nums):
            missing.append(want)
    text = " ".join(str(c).lower() for row in r.rows for c in row)
    missing += [s for s in q.get("strings", []) if s.lower() not in text]
    return ("likely_correct" if not missing else "wrong_or_incomplete"), missing


def load(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["id"]] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=sa.DEFAULT_MODEL)
    ap.add_argument("--out", default=os.path.join(BASE, "sql_results.jsonl"))
    ap.add_argument("--redo", nargs="*", default=[])
    ap.add_argument("--questions", default=QUESTIONS, help="questions file (default: data/eval/sql_questions.json)")
    args = ap.parse_args()

    questions = json.load(open(args.questions))
    done = load(args.out)
    todo = [q for q in questions if q["id"] not in done or q["id"] in args.redo]
    print(f"{len(questions)} questions, {len(done)} done, {len(todo)} to run with {args.model}.")
    con = sa.connect()
    for n, q in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] {q['id']} ({q['category']}): {q['question']}")
        try:
            r = sa.answer_with_sql(q["question"], model=args.model, con=con)
        except Exception as e:   # Ollama not running, for example
            print(f"Stopped: {type(e).__name__}: {str(e)[:150]}\nStart Ollama and run the same command again.")
            return
        label, missing = auto_check(q, r)
        rec = {"id": q["id"], "category": q["category"], "question": q["question"],
               "expected_answer": q["expected_answer"], "sql": r.sql, "declined": r.declined,
               "reason": r.reason, "attempts": r.attempts, "errors": r.errors, "columns": r.columns,
               "rows": r.rows[:20], "seconds": r.seconds, "auto_label": label, "missing": missing}
        done[q["id"]] = rec
        with open(args.out, "w") as f:
            for k in sorted(done):
                f.write(json.dumps(done[k], default=str) + "\n")
        print(sa.format_result(r, max_show=5))
        print(f">>> auto label: {label}" + (f"  (missing: {missing})" if missing else ""))

    from collections import Counter
    print("\nSummary (auto labels):", dict(Counter(v["auto_label"] for v in done.values())))
    answerable = [v for v in done.values() if v["category"] != "decline"]
    ok = sum(v["auto_label"] == "likely_correct" for v in answerable)
    print(f"Answerable: {ok} of {len(answerable)} likely correct. "
          f"Declines: {sum(v['auto_label'] == 'correct_decline' for v in done.values())} of "
          f"{sum(v['category'] == 'decline' for v in done.values())} correct.")
    print("Read the SQL in each result before trusting the label: the file is " + args.out)


if __name__ == "__main__":
    main()
