"""
test_generation.py

Stage 5b: generation only. No retrieval is used. Each test case in
data/probes/generation_cases.json lists hand-picked chunks (the answer
chunk plus distractors), so we can judge the prompt and Mistral's
behaviour without retrieval mistakes mixed in.

For each case it prints the answer, the source list built from the
citation tags, and automatic hints:
  - answerable cases: does the answer contain an expected figure?
  - must_refuse cases: did it reply with the fixed refusal sentence?
  - citations: were all [n] tags valid?
These hints do not replace reading the answers. Grading is yours.

Usage (Ollama must be running; each answer can take a minute or more):
    python3 scripts/test_generation.py          # all cases
    python3 scripts/test_generation.py G1 G4    # chosen cases
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate import REFUSAL, format_sources, generate

BASE = os.path.join(os.path.dirname(__file__), "..", "data")
CASES_PATH = os.path.join(BASE, "probes", "generation_cases.json")
CHUNKS_DIR = os.path.join(BASE, "chunks")


def normalize(text):
    return text.replace(",", "").replace(" ", "").replace("​", "").lower()


def resolve(selector):
    with open(os.path.join(CHUNKS_DIR, f"{selector['stub']}_chunks.json")) as f:
        chunks = json.load(f)
    for c in chunks:
        if c["content_type"] != selector["content_type"]:
            continue
        if "section_startswith" in selector and not c["section"].strip().startswith(selector["section_startswith"]):
            continue
        text = c["text"].replace("​", "")
        if all(m in text for m in selector.get("must_contain", [])):
            return c
    raise ValueError(f"No chunk matches {selector}")


def main(ids):
    with open(CASES_PATH) as f:
        cases = [c for c in json.load(f) if not ids or c["id"] in ids]

    for case in cases:
        chunks = [resolve(s) for s in case["context"]]
        print("=" * 100)
        print(f"{case['id']} [{case['kind']}] {case['question']}")
        print("Context given: " + "; ".join(f"[{i}] {c['company']} {c['fiscal_period']} {c['section'].strip()[:35]}" for i, c in enumerate(chunks, 1)))
        start = time.time()
        r = generate(case["question"], chunks)
        print(f"\nAnswer ({time.time() - start:.0f}s, {r['prompt_tokens']} prompt tokens, {r['answer_tokens']} answer tokens):")
        print("  " + r["answer"].replace("\n", "\n  "))
        if r["sources"]:
            print("\nSources used:\n" + format_sources(r))

        hints = []
        if case["kind"] == "must_refuse":
            hints.append("REFUSED (expected)" if r["refused"] else "DID NOT REFUSE (expected the refusal sentence)")
        else:
            found = any(normalize(e) in normalize(r["answer"]) for e in case["expected_any"])
            hints.append("expected figure FOUND" if found else "expected figure NOT found")
            if r["refused"]:
                hints.append("wrongly refused")
            if not r["cited_tags"] and not r["refused"]:
                hints.append("no citation tags")
        if r["ungrounded_numbers"]:
            hints.append(f"NUMBERS NOT IN THE SOURCES {r['ungrounded_numbers']} (invented or calculated)")
        if r["invalid_tags"]:
            hints.append(f"INVALID citation tags {r['invalid_tags']}")
        print("\nHints: " + "; ".join(hints))
        if case.get("note"):
            print("Note: " + case["note"])
        print()


if __name__ == "__main__":
    main(set(sys.argv[1:]))
