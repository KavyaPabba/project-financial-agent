"""
test_verifier.py   Checks for verifier.py and its hook in router.answer. No models needed.

    python3 scripts/test_verifier.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier, router

failures = []
def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + ("" if cond else f"   {detail}"))
    if not cond:
        failures.append(name)

v = verifier.check_premise("Why did Simon Property Group's net income fall in 2025?")
check("false premise: net income fell (it rose) is contradicted", v.status == "contradicted" and "rose" in v.message, v)
check("the correction gives both values", "$2,729.021 million" in v.message and "$5,364.12 million" in v.message, v.message)
check("a true premise is confirmed", verifier.check_premise("Why did GE's revenue rise in 2025?").status == "ok")
check("a question that assumes nothing is not checked", verifier.check_premise("Why is GE's revenue what it is in 2025?").status == "not applicable")
check("a question without a direction is not checked", verifier.check_premise("What was GE's revenue in 2025?").status == "not applicable")
check("two companies are not checked", verifier.check_premise("Why did GE and JPMorgan net income fall in 2025?").status == "not applicable")

check("figure that matches the database passes", verifier.check_figure("What was JPMorgan's net income in 2025?", "It was $57,048 million.").status == "ok")
check("figure in billions passes", verifier.check_figure("What was JPMorgan's net income in 2025?", "It was $57.048 billion.").status == "ok")
check("wrong figure is flagged", verifier.check_figure("What was JPMorgan's net income in 2025?", "It was $60,000 million.").status == "mismatch")
check("answer without a figure is unverified", verifier.check_figure("What was JPMorgan's net income in 2025?", "It was large.").status == "unverified")
check("multi-part question is not applicable", verifier.check_figure("Compare JPMorgan and GE net income in 2025", "x $1 million").status == "not applicable")

check("matching citation tags pass", verifier.check_citations("A [1] and B [2].", ["[1] JPM 10-K", "[2] GE 10-K"]).status == "ok")
check("an unmatched tag is flagged", verifier.check_citations("A [1] and B [3].", ["[1] JPM 10-K", "[2] GE 10-K"]).status == "mismatch")
check("no tags is unverified", verifier.check_citations("A and B.", ["[1] JPM 10-K"]).status == "unverified")

def rag_stub(q):
    return {"answer": "Net income was a loss of $75.8 million [2].", "sources": [{"tag": 1, "company": "SPG", "filing_type": "10-K"}]}
r = router.answer("Why did Simon Property Group's net income fall in 2025?", use_model=False, rag_fn=rag_stub)
check("answer(): a false premise is corrected, the filings search is not used", "rose" in r.answer and "75.8" not in r.answer and "false premise corrected" in r.flags, r.answer)
r = router.answer("Why did Simon Property Group's net income rise in 2025?", use_model=False, rag_fn=rag_stub)
check("answer(): a true premise goes on to the normal route", r.route == "rag", r.route)
check("answer(): an unmatched citation is flagged on a filings answer", "unmatched citation" in r.flags, r.flags)
r = router.answer("Why did Simon Property Group's net income fall in 2025?", use_model=False, rag_fn=rag_stub, verify=False)
check("answer(verify=False) keeps Level 4 behaviour", r.route == "rag" and "75.8" in r.answer)
r = router.answer("What was JPMorgan's net income in 2025?", use_model=False)
check("template answers are not altered", r.route == "template" and "Verification" not in r.answer)

print()
if failures:
    print(f"{len(failures)} failed"); sys.exit(1)
print("All checks passed.")
