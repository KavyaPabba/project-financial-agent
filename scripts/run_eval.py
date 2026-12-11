"""
run_eval.py

Stage 6b: run every test question through the pipeline and save one result
per question. Results are saved after EACH question, so if something stops
(or you press Ctrl+C), running the same command again continues from there.

TWO-PHASE MODE (recommended on a laptop with limited memory)
  The pipeline needs two memory-heavy groups that do not have to be open at
  the same time:
    retrieve  Docker (Qdrant) + embedding model + reranker      (no Mistral)
    generate  Ollama (Mistral) only                              (no Docker, no PyTorch)
  Run phase 1, then close Docker; run phase 2 with only Ollama open.
  The passages found in phase 1 are saved in a *_retrieved.jsonl file, so
  phase 2 gives Mistral exactly the same evidence as a one-step run, and any
  other generator model can later be tested on the identical passages.

    python3 scripts/run_eval.py --phase retrieve --questions Q.json --out R.jsonl
    (quit Docker Desktop)
    python3 scripts/run_eval.py --phase generate --questions Q.json --out R.jsonl

  --phase both (the default) does both steps in one process, as before.

Besides the answer, each result records automatic diagnostics:
  figure_in_answer   do the expected figures appear in the answer?
                     (commas, spaces and $ are ignored; a different format
                     such as "$4.4 trillion" will show as NOT found)
  figure_retrieved   do the expected figures appear in any of the 8 passages
                     given to Mistral? If not, retrieval missed.
  suggested_label    a first guess, for you to confirm: likely_correct /
                     wrongly_refused / retrieval_miss / generation_error /
                     correct_refusal / failed_to_refuse

Other options:
    --only Q01 Q10      run chosen questions only
    --redo Q05          run Q05 again (replaces its old result)
    --questions FILE    questions file (default data/eval/test_questions.json)
    --out FILE          results file (default data/eval/results.jsonl)
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ask

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
QUESTIONS_PATH = os.path.join(BASE, "eval", "test_questions.json")
RESULTS_PATH = os.path.join(BASE, "eval", "results.jsonl")


def norm(text):
    for ch in (",", " ", "$", "​", "\xa0"):
        text = text.replace(ch, "")
    return text.lower()


def load_jsonl(path):
    records = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    records[r["id"]] = r
    return records


def save_record(path, record, replace=False):
    """Append one record; with replace=True rewrite the file with it swapped in."""
    if replace:
        existing = [r for r in load_jsonl(path).values() if r["id"] != record["id"]]
        with open(path, "w") as f:
            for r in existing + [record]:
                f.write(json.dumps(r) + "\n")
    else:
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")


def diagnose(q, record, chunk_text):
    answer = record.get("answer", "")
    strings = [norm(s) for s in q["answer_strings"]]
    refused = bool(record.get("refused"))
    retrieved_ids = [r["chunk_id"] for r in record.get("retrieved", [])]
    retrieved_blob = norm(" ".join(chunk_text.get(i, "") for i in retrieved_ids))

    out = {"refused": refused, "guard": record.get("guard")}
    if q["category"] == "adversarial":
        out["suggested_label"] = "correct_refusal" if refused else "failed_to_refuse"
        return out

    out["figure_in_answer"] = all(s in norm(answer) for s in strings)
    out["figure_retrieved"] = all(s in retrieved_blob for s in strings)
    out["figures_missing_from_answer"] = [s for s in strings if s not in norm(answer)]
    if refused:
        out["suggested_label"] = "wrongly_refused" if out["figure_retrieved"] else "retrieval_miss"
    elif out["figure_in_answer"] and not record.get("ungrounded_numbers"):
        out["suggested_label"] = "likely_correct"
    elif not out["figure_retrieved"]:
        out["suggested_label"] = "retrieval_miss"
    else:
        out["suggested_label"] = "generation_error"
    return out


def build_result(q, record, retrieved):
    chunk_text = {p["chunk_id"]: p["text"] for p in retrieved["passages"]}
    return {
        "id": q["id"], "category": q["category"], "question": q["question"],
        "expected_answer": q["expected_answer"],
        "answer": record.get("answer"),
        "sources": record.get("sources", []),
        "cited_tags": record.get("cited_tags", []),
        "invalid_tags": record.get("invalid_tags", []),
        "ungrounded_numbers": record.get("ungrounded_numbers", []),
        "retrieved": record.get("retrieved", []),
        "filters": record.get("filters"),
        "seconds": record.get("seconds"),
        **diagnose(q, record, chunk_text),
    }


def progress(start, n, total):
    elapsed = time.time() - start
    remaining = elapsed / n * (total - n)
    print(f"({elapsed / 60:.0f} min elapsed, about {remaining / 60:.0f} min left)")


def stopped(qid, e):
    print(f"\nStopped at {qid}: {type(e).__name__}: {str(e)[:160]}")
    print("Progress so far is saved. Check that the services this phase needs are still running,")
    print("then run the same command again; it continues from this question.")


def main():
    global QUESTIONS_PATH, RESULTS_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["retrieve", "generate", "both"], default="both")
    ap.add_argument("--only", nargs="*", help="question ids to run, e.g. Q01 Q10")
    ap.add_argument("--redo", nargs="*", help="question ids to run again")
    ap.add_argument("--questions", help="questions file")
    ap.add_argument("--out", help="results file")
    ap.add_argument("--model", default="mistral", help="Ollama model for the generate phase, e.g. llama3.1:8b")
    ap.add_argument("--retrieved", help="saved passages file to reuse (default: derived from --out)")
    args = ap.parse_args()
    if args.questions:
        QUESTIONS_PATH = args.questions
    if args.out:
        RESULTS_PATH = args.out
    retrieved_path = args.retrieved or RESULTS_PATH.replace(".jsonl", "_retrieved.jsonl")

    with open(QUESTIONS_PATH) as f:
        questions = json.load(f)
    redo = set(args.redo or [])
    only = set(args.only or []) | redo
    selected = [q for q in questions if not only or q["id"] in only]

    results = load_jsonl(RESULTS_PATH)
    retrieved_all = load_jsonl(retrieved_path)

    if args.phase == "retrieve":
        todo = [q for q in selected if q["id"] not in retrieved_all or q["id"] in redo]
        print(f"Phase: retrieve. {len(questions)} questions, {len(retrieved_all)} already retrieved, {len(todo)} to do now.")
        if not todo or not ask.preflight(qdrant=True, ollama=False):
            return
        print("Loading embedding model and reranker ...")
        model, client, reranker = ask.load_models()
        start = time.time()
        for n, q in enumerate(todo, 1):
            print(f"\n[{n}/{len(todo)}] {q['id']} ({q['category']}): {q['question'][:80]}")
            try:
                t0 = time.time()
                r = ask.retrieve_step(q["question"], model, client, reranker)
            except Exception as e:
                return stopped(q["id"], e)
            r = {"id": q["id"], "retrieve_seconds": round(time.time() - t0, 1), **r}
            save_record(retrieved_path, r, replace=q["id"] in redo)
            print(f"   {len(r['passages'])} passages saved" + (f" (guard: {r['guard']})" if r["guard"] else ""))
            progress(start, n, len(todo))
        print("\nDone retrieving. Now quit Docker Desktop (to free memory), then run the same command with --phase generate.")
        return

    # generate and both
    todo = [q for q in selected if q["id"] not in results or q["id"] in redo]
    print(f"Phase: {args.phase}. {len(questions)} questions, {len(results)} already done, {len(todo)} to do now.")
    if not todo:
        return

    if args.phase == "generate":
        missing = [q["id"] for q in todo if q["id"] not in retrieved_all]
        if missing:
            print(f"These questions have no saved passages yet: {missing}. Run --phase retrieve first.")
            return
        if not ask.preflight(qdrant=False, ollama=True, model=args.model.split(":")[0]):
            return
        model = client = reranker = None
    else:
        if not ask.preflight():
            return
        print("Loading embedding model and reranker ...")
        model, client, reranker = ask.load_models()

    start = time.time()
    for n, q in enumerate(todo, 1):
        print("\n" + "=" * 90)
        print(f"[{n}/{len(todo)}] {q['id']} ({q['category']})")
        try:
            t0 = time.time()
            if args.phase == "both":
                retrieved = ask.retrieve_step(q["question"], model, client, reranker)
                retrieved["id"] = q["id"]
                save_record(retrieved_path, retrieved, replace=q["id"] in retrieved_all)
                retrieved_all[q["id"]] = retrieved
            else:
                retrieved = retrieved_all[q["id"]]
            record = ask.generate_step(retrieved, model=args.model)
        except Exception as e:
            return stopped(q["id"], e)
        record["seconds"] = round(time.time() - t0 + retrieved.get("retrieve_seconds", 0), 1)
        ask.print_record(record, retrieved)
        ask.log_record(record)
        result = build_result(q, record, retrieved)
        save_record(RESULTS_PATH, result, replace=q["id"] in results)
        results[q["id"]] = result
        print(f"\n>>> auto label: {result['suggested_label']}   ({record['seconds']}s)")
        progress(start, n, len(todo))

    print("\nDone. Next: python3 scripts/make_grading_sheet.py <results.jsonl> <output.xlsx>")
    print("To free memory now, you can run: ollama stop mistral")


if __name__ == "__main__":
    main()
