"""
run_level2_eval.py

Level 2 evaluation: every question goes through the router and the answer comes
from whichever route it picks (template, SQL fallback, RAG or decline).

Two phases, so the heavy models never have to be in memory together (the same
split as run_eval.py in Level 1):

    prepare   routes every question, answers templates and declines, runs the
              passage search for RAG questions            needs Qdrant (Docker)
    finish    runs the RAG answer step and the SQL fallback   needs Ollama

    python3 scripts/run_level2_eval.py --phase prepare
    python3 scripts/run_level2_eval.py --phase finish
    python3 scripts/run_level2_eval.py --sheet data/eval/level2_grading.xlsx

Results are saved after each question (data/eval/level2_results.jsonl), so an
interrupted run continues where it stopped. --redo L03 runs a question again.

Automatic labels are hints. The grader makes the final call in the sheet:
  numbers     every expected number appears in the answer to within 0.5%
              (as written, or as the SQL rows give it in dollars, millions or thousands)
  decline     the answer is a decline, a "no value" message or a RAG refusal
  route       whether the router chose the expected route
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import router

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "eval")
QUESTIONS = os.path.join(BASE, "level2_questions.json")
RESULTS = os.path.join(BASE, "level2_results.jsonl")
TOL = 0.005
RAG_MODEL = "mistral"


class Pending(Exception):
    """Raised by a stand-in route function in the prepare phase: the work is done in finish."""
    def __init__(self, payload=None):
        self.payload = payload


# ----------------------------------------------------------------------------
# Automatic checks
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


def auto_check(q, rec):
    """Returns (label, missing)."""
    answer = rec.get("answer") or ""
    if q["category"] == "decline":
        low = answer.lower()
        declined = (rec["route"] == "decline"
                    or (rec["route"] == "template" and "no value found" in rec.get("flags", []))
                    or (rec["route"] == "rag" and rec.get("refused"))
                    or (rec["route"] == "sql" and rec.get("sql_declined")))
        if not declined and any(w in low for w in ("not covered", "cannot answer", "does not report", "no value",
                                                    "not in the", "cannot be answered")):
            declined = True
        return ("correct_decline" if declined else "failed_to_decline"), []
    if rec["status"] != "done" or not answer:
        return "no_answer", q.get("numbers", [])
    if rec["route"] == "rag" and rec.get("refused"):
        return "wrongly_declined", q.get("numbers", [])
    nums = numbers_in(answer)
    for row in rec.get("rows") or []:
        for cell in row:
            if isinstance(cell, (int, float)):
                nums += [float(cell), float(cell) / 1e6, float(cell) / 1e3]
    missing = [w for w in q.get("numbers", []) if not any(_close(n, w) for n in nums)]
    missing += [s for s in q.get("strings", []) if s.lower() not in answer.lower()]
    return ("numbers_found" if not missing else "numbers_missing"), missing


# ----------------------------------------------------------------------------
# One question
# ----------------------------------------------------------------------------
def base_record(q, routed):
    plan = routed.plan.describe() if routed.plan else None
    return {"id": q["id"], "category": q["category"], "question": q["question"],
            "expected_answer": q["expected_answer"], "expected_route": q["expected_route"],
            "route": routed.route, "route_ok": routed.route == q["expected_route"], "reason": routed.reason,
            "plan": plan, "extraction": plan["extraction"] if plan else None}


def fill(rec, routed):
    rec.update({"status": "done", "answer": routed.answer, "sources": routed.sources, "flags": routed.flags})
    d = routed.detail
    if routed.route == "rag" and isinstance(d, dict):
        rec["refused"] = d.get("refused")
        rec["rag_checks"] = {"invalid_tags": d.get("invalid_tags"), "ungrounded_numbers": d.get("ungrounded_numbers"),
                             "cited_tags": d.get("cited_tags")}
    ar = getattr(routed, "agent_result", None)
    if ar is not None and hasattr(ar, "steps"):
        rec.update({"agent_steps": [{"tool": x["tool"], "args": x["args"], "result": x["result_text"][:600]} for x in ar.steps],
                    "agent_finished": ar.finished, "agent_error": ar.error, "ungrounded": ar.ungrounded,
                    "agent_answer": ar.answer})
    if routed.route == "sql" and d is not None:
        rec.update({"sql": d.sql, "rows": [list(r) for r in d.rows[:20]], "columns": d.columns,
                    "attempts": d.attempts, "sql_declined": d.declined, "sql_failure": d.reason})
    return rec


def process(q, rag_fn, sql_fn, use_agent=False, verify=True):
    """Run one question. rag_fn and sql_fn may raise Pending to defer the work."""
    routed = router.route(q["question"], use_model=True, use_agent=use_agent)
    rec = base_record(q, routed)
    t = time.time()
    try:
        routed = router.answer(q["question"], use_model=True, rag_fn=rag_fn, sql_fn=sql_fn, use_agent=use_agent, verify=verify)
    except Pending as p:
        rec.update({"status": "pending", "answer": None, "sources": [], "flags": routed.flags,
                    "retrieved": p.payload})
        return rec
    fill(rec, routed)
    rec["seconds"] = round(time.time() - t, 1)
    return rec


# ----------------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------------
def load(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["id"]] = rec
    return out


def save(path, done, order):
    with open(path, "w") as f:
        for k in order:
            if k in done:
                f.write(json.dumps(done[k], default=str) + "\n")


def label_all(questions, done):
    by_id = {q["id"]: q for q in questions}
    for k, rec in done.items():
        rec["auto_label"], rec["missing"] = auto_check(by_id[k], rec)


# ----------------------------------------------------------------------------
# Phases
# ----------------------------------------------------------------------------
def phase_prepare(questions, done, args):
    order = [q["id"] for q in questions]
    todo = [q for q in questions if q["id"] not in done or q["id"] in args.redo]
    print(f"Prepare: {len(todo)} of {len(questions)} questions to route.")
    handles = {}

    def rag_prepare(question):
        import ask
        if "models" not in handles:
            if not ask.preflight(qdrant=True, ollama=False):
                raise SystemExit("Start Qdrant (docker compose up -d) and run the same command again.")
            print("Loading embedding model and reranker ...")
            handles["models"] = ask.load_models()
        model, client, reranker = handles["models"]
        raise Pending(ask.retrieve_step(question, model, client, reranker))

    def sql_prepare(question):
        raise Pending(None)

    for n, q in enumerate(todo, 1):
        rec = process(q, rag_prepare, sql_prepare)
        done[q["id"]] = rec
        save(args.out, done, order)
        print(f"[{n}/{len(todo)}] {q['id']} -> {rec['route']:8} (expected {q['expected_route']}) {rec['status']}")


def phase_finish(questions, done, args):
    import ask
    import sql_agent
    order = [q["id"] for q in questions]
    by_id = {q["id"]: q for q in questions}
    todo = [k for k in order if k in done and (done[k]["status"] == "pending" or k in args.redo)]
    print(f"Finish: {len(todo)} questions to answer.")
    if todo and not ask.preflight(qdrant=False, ollama=True, model=RAG_MODEL):
        raise SystemExit("Start Ollama and run the same command again.")
    if todo and not ask.preflight(qdrant=False, ollama=True, model=sql_agent.DEFAULT_MODEL):
        raise SystemExit(f"Install the SQL model first: ollama pull {sql_agent.DEFAULT_MODEL}")
    for n, k in enumerate(todo, 1):
        q, old = by_id[k], done[k]
        retrieved = old.get("retrieved")

        def rag_finish(question, retrieved=retrieved):
            if retrieved is None:
                raise RuntimeError("no saved passages: run --phase prepare first (or --redo with prepare)")
            return ask.generate_step(retrieved, model=RAG_MODEL)

        try:
            rec = process(q, rag_finish, sql_agent.answer_with_sql)
        except RuntimeError as e:      # a question whose route changed after the prepare phase
            print(f"[{n}/{len(todo)}] {k} skipped: {e}")
            continue
        except Exception as e:         # Ollama stopped, for example: saved results stay, run again to continue
            print(f"\nStopped at {k}: {type(e).__name__}: {str(e)[:160]}\nStart Ollama and run the same command again.")
            break
        rec.pop("retrieved", None)
        done[k] = rec
        save(args.out, done, order)
        print(f"[{n}/{len(todo)}] {k} ({rec['route']}) done in {rec.get('seconds')}s")


def phase_live(questions, done, args):
    """Everything in one process: needed when the agent runs, because the agent decides
    during the run whether to search the filings. Needs Ollama (llama3.1:8b, and mistral
    if the filings are searched) and Qdrant (only if the filings are searched)."""
    import sql_agent
    order = [q["id"] for q in questions]
    todo = [q for q in questions if (q["id"] not in done or q["id"] in args.redo)
            and (not args.only or q["id"] in args.only)]
    use_agent = {"on": True, "off": False, "all": "all"}[args.agent]
    print(f"Live run, agent {args.agent}: {len(todo)} questions.")
    for n, q in enumerate(todo, 1):
        try:
            rec = process(q, router.run_rag, sql_agent.answer_with_sql, use_agent=use_agent, verify=args.verify == "on")
        except Exception as e:      # Ollama or Qdrant stopped: saved results stay, run again to continue
            print(f"\nStopped at {q['id']}: {type(e).__name__}: {str(e)[:160]}")
            if isinstance(e, (ConnectionError, OSError)):
                print("Check that Ollama (and Docker, for the filings search) is running, then run the same command again.")
            else:
                print("This looks like a code problem, not a service problem. Send me this message.")
            break
        done[q["id"]] = rec
        save(args.out, done, order)
        steps = len(rec.get("agent_steps") or [])
        print(f"[{n}/{len(todo)}] {q['id']} -> {rec['route']:8} {rec.get('seconds')}s" + (f", {steps} tool calls" if steps else ""))


# ----------------------------------------------------------------------------
# Summary and grading sheet
# ----------------------------------------------------------------------------
def summary(questions, done):
    label_all(questions, done)
    recs = [done[q["id"]] for q in questions if q["id"] in done and done[q["id"]]["status"] == "done"]
    print(f"\n{len(recs)} of {len(questions)} questions answered.")
    # for decline questions several routes end in a correct decline, so only the others count here
    routed = [r for r in recs if r["category"] != "decline"]
    ok = sum(r["route_ok"] for r in routed)
    print(f"Router chose the expected route: {ok} of {len(routed)} answerable questions")
    groups = defaultdict(Counter)
    for r in recs:
        groups[r["expected_route"]][r["auto_label"]] += 1
    for g, c in groups.items():
        print(f"  expected {g:9}: {dict(c)}")
    print("These labels are hints. Grade the answers in the sheet (--sheet).")


GRADES = ["Correct", "Correct refusal", "Partially correct", "Incorrect"]


def write_sheet(path, questions, done):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    label_all(questions, done)
    wb = Workbook()
    wb.properties.creator = ""
    wb.properties.lastModifiedBy = ""
    ws = wb.active
    ws.title = "Level 2 grading"
    head = ["ID", "Expected route", "Actual route", "Question", "Expected answer", "Agent answer", "Sources / SQL",
            "Auto label", "Your grade", "Notes"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
    for q in questions:
        r = done.get(q["id"])
        if not r:
            continue
        src = "\n".join(r.get("sources") or [])
        if r.get("sql"):
            src += "\nSQL: " + r["sql"]
        for i, stp in enumerate(r.get("agent_steps") or [], 1):
            src += f"\nStep {i}: {stp['tool']}({json.dumps(stp['args'])})"
        if r.get("ungrounded"):
            src += f"\nNumbers not found in tool results: {r['ungrounded']}"
        auto = r["auto_label"] + (f" (missing {r['missing']})" if r.get("missing") else "")
        ws.append([q["id"], q["expected_route"], r["route"] + ("" if r["route_ok"] else "  (differs)"), q["question"],
                   q["expected_answer"], r.get("answer") or "(pending)", src, auto, "", ""])
    for col, w in zip("ABCDEFGHIJ", (6, 11, 14, 45, 40, 70, 60, 24, 18, 40)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"' + ",".join(GRADES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"I2:I{ws.max_row}")
    ws.freeze_panes = "A2"
    wb.save(path)
    print(f"Wrote {path}. Grade each row in column I. Only Correct and Correct refusal count as passes.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prepare", "finish", "both", "live"], default=None)
    ap.add_argument("--agent", choices=["on", "off", "all"], default="off", help="live phase only: agent on for questions the rules cannot finish, off for the router alone, all to send every question to the agent")
    ap.add_argument("--verify", choices=["on", "off"], default="on", help="Level 5 verifier on (default) or off (Level 4 behaviour)")
    ap.add_argument("--only", nargs="*", default=[], help="live phase only: run just these question ids")
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--redo", nargs="*", default=[])
    ap.add_argument("--sheet", help="write a grading spreadsheet from the saved results")
    args = ap.parse_args()

    questions = json.load(open(args.questions))
    done = load(args.out)
    if args.sheet:
        write_sheet(args.sheet, questions, done)
        return
    phase = args.phase or "both"
    if phase == "live":
        phase_live(questions, done, args)
        label_all(questions, done)
        save(args.out, done, [q["id"] for q in questions])
        summary(questions, done)
        return
    if phase in ("prepare", "both"):
        phase_prepare(questions, done, args)
    if phase in ("finish", "both"):
        phase_finish(questions, done, args)
    label_all(questions, done)
    save(args.out, done, [q["id"] for q in questions])
    summary(questions, done)


if __name__ == "__main__":
    main()
