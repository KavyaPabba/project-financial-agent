"""
generate.py

Stage 5b: turn a question plus retrieved chunks into a cited answer using
Mistral 7B, running locally in Ollama.

How it works:
  1. The chunks are shown to Mistral as numbered excerpts:
         [1] Source: JPM 10-K FY2025, Consolidated balance sheets
         <chunk text>
  2. The instructions tell it to answer ONLY from the excerpts, to put
     the excerpt number in brackets after each fact, and otherwise to
     reply with one fixed refusal sentence.
  3. After generation, our own code (not the model) checks the result:
       - which [n] tags the answer used, and whether each one really
         exists (an invented [9] is flagged)
       - whether the answer is the fixed refusal sentence
     and builds the source list from the tags that were actually used.

Settings: temperature 0 (the same input gives the same answer, which
makes grading and debugging repeatable) and a context window of 4096
tokens by default (see NUM_CTX; 8 chunks of ~500 tokens need about 5000).
"""

import json
import os
import re
import urllib.request

OLLAMA_URL = "http://localhost:11434"
MODEL = "mistral"
# Context window in tokens. Memory use grows with it. 4096 is enough for the
# Stage 5b test cases (2 to 3 chunks); raise it with e.g.
#   OLLAMA_NUM_CTX=8192 python3 scripts/...
# only if the machine has the memory for it (8 chunks need about 5000).
NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "4096"))
REFUSAL = "I cannot find this in the provided filings."

SYSTEM_PROMPT = f"""You are a careful financial analyst assistant. You answer questions about company SEC filings (10-K and 10-Q) using ONLY the numbered excerpts provided in the user message.

Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge, and never guess or estimate.
2. After every fact or number you state, add the number of the excerpt it came from in square brackets, like [2]. Use only excerpt numbers that exist.
3. Copy numbers exactly as written in the excerpts and include the unit and the period they refer to. Tables in these filings are usually in millions of dollars unless the excerpt says otherwise.
4. Never do arithmetic yourself: do not subtract, add, divide or compute percentages. If the question compares periods or asks for a change, state each period's figure with its citation and report a change only if an excerpt states it. Check which excerpt each figure appears in and cite that one. If two excerpts give different values for the same item and period (for example because a figure was restated in a later filing), give both values with their citations and say they differ.
5. If the excerpts do not contain the information needed to answer, or they are about a different company or time period than the question asks about, reply with exactly this sentence and nothing else: {REFUSAL}
6. Be concise: two to four sentences."""


def format_excerpts(chunks):
    blocks = []
    for n, c in enumerate(chunks, 1):
        header = f"[{n}] Source: {c['company']} {c['filing_type']} {c['fiscal_period']}, {c['section'].strip()}"
        blocks.append(f"{header}\n{c['text']}")
    return "\n\n".join(blocks)


# One worked example, shown to the model as an earlier exchange. Small models
# follow a demonstration much more reliably than a written rule. It uses a
# made-up company and numbers so it cannot leak into real answers.
EXAMPLE_EXCERPTS = (
    "[1] Source: Acme Corp 10-K FY2024, Selected financial data\n"
    "Total revenue | 900 | 800\n\n"
    "[2] Source: Acme Corp 10-K FY2023, Selected financial data\n"
    "Total revenue | 800 | 700"
)
EXAMPLE_QUESTION = "How did Acme's total revenue in 2024 compare with 2023?"
EXAMPLE_ANSWER = (
    "Acme's total revenue was 900 million dollars in 2024 [1]. The FY2024 filing "
    "shows 2023 revenue as 800 million [1], but the FY2023 filing reports 2023 "
    "revenue as 700 million [2]; the two filings give different values for 2023. "
    "The excerpts do not state the size of the change."
)


def build_messages(question, chunks):
    user = f"Excerpts:\n\n{format_excerpts(chunks)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpts:\n\n{EXAMPLE_EXCERPTS}\n\nQuestion: {EXAMPLE_QUESTION}"},
        {"role": "assistant", "content": EXAMPLE_ANSWER},
        {"role": "user", "content": user},
    ]


_CITATION_RE = re.compile(r"\[(\d+(?:\([a-z]\))?(?:\s*[,;]\s*\d+(?:\([a-z]\))?)*)\]")


def citation_tags(answer):
    """Excerpt numbers cited in the answer. Handles [2], [1, 5] and [1][3]."""
    tags = set()
    for group in _CITATION_RE.findall(answer):
        tags.update(int(n) for n in re.findall(r"\d+", group))
    return tags


_REFUSAL_RE = re.compile(
    r"^\W*(i cannot find|i can ?not find|i could not find|"
    r"(the )?(provided )?(excerpts?|filings?|sources?) (do(es)? not|don't|doesn't) "
    r"(contain|provide|include|mention) (any |the |enough )?(information|data|details)|there is no information|"
    r"(the )?(provided )?(text|excerpts?|filings?|sources?) do(es)? not (state|say|specify|give|show)|"
    r"the (provided )?(text|excerpts?|filings?) (is|are) from [^.]{0,60}, not)",
    re.IGNORECASE,
)


_REFUSAL_ANYWHERE_RE = re.compile(
    r"i (cannot|can ?not|could not|am unable to|'m unable to|’m unable to) (find|provide|answer)|"
    r"(do not|don't|doesn't|does not) (have )?(real-time|access|contain)",
    re.IGNORECASE,
)


def is_refusal(answer):
    """True if the answer opens with the fixed refusal sentence or a close
    paraphrase (Mistral often rewords it), or says it cannot find or provide
    the information without citing any excerpt (a real answer cites [n];
    "...so I cannot find the change" after cited figures is not a refusal)."""
    text = answer.strip()
    if _REFUSAL_RE.match(text):
        return True
    return bool(_REFUSAL_ANYWHERE_RE.search(text)) and not _CITATION_RE.search(text)


_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_YEAR_RE = re.compile(r"^(19|20)\d\d$")


def _numbers(text):
    """Numbers in a text, commas removed, citation tags like [2] ignored."""
    text = _CITATION_RE.sub(" ", text)  # drop citation tags before removing commas
    text = text.replace(",", "").replace("​", "")
    return _NUMBER_RE.findall(text)


def ungrounded_numbers(answer, chunks, question=""):
    """Numbers in the answer that appear in none of the excerpts (nor in the
    question). Years and single digits are ignored. A number found here is
    either invented or computed by the model, so it needs a human look."""
    allowed = set(_numbers(question))
    for c in chunks:
        allowed.update(_numbers(c["text"]))
    allowed_floats = set()
    for a in allowed:
        allowed_floats.add(float(a))
    flagged = []
    for n in _numbers(answer):
        if _YEAR_RE.match(n) or (n.isdigit() and len(n) == 1):
            continue
        if float(n) not in allowed_floats and n not in flagged:
            flagged.append(n)
    return flagged


def call_ollama(messages, model=MODEL, num_ctx=NUM_CTX, timeout=1800):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        OLLAMA_URL + "/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def generate(question, chunks, model=MODEL, num_ctx=NUM_CTX):
    """chunks: list of chunk dicts (the .payload of retrieval hits).

    Returns a dict with the answer text, the checked citations, the
    source list, a refusal flag, and Ollama's token counts.
    """
    out = call_ollama(build_messages(question, chunks), model=model, num_ctx=num_ctx)
    answer = out["message"]["content"].strip()

    cited = sorted(citation_tags(answer))
    valid = [n for n in cited if 1 <= n <= len(chunks)]
    invalid = [n for n in cited if n not in valid]
    sources = [
        {"tag": n, "company": chunks[n - 1]["company"], "filing_type": chunks[n - 1]["filing_type"],
         "fiscal_period": chunks[n - 1]["fiscal_period"], "section": chunks[n - 1]["section"].strip(),
         "chunk_id": chunks[n - 1].get("chunk_id")}
        for n in valid
    ]
    return {
        "answer": answer,
        # Mistral often refuses correctly but adds an explanation, so any
        # answer that opens with "I cannot find" counts as a refusal
        "refused": is_refusal(answer),
        "cited_tags": cited,
        "invalid_tags": invalid,
        "ungrounded_numbers": [] if is_refusal(answer)
                              else ungrounded_numbers(answer, chunks, question),
        "sources": sources,
        "prompt_tokens": out.get("prompt_eval_count"),
        "answer_tokens": out.get("eval_count"),
        "total_seconds": round(out.get("total_duration", 0) / 1e9, 1),
    }


def format_sources(result):
    return "\n".join(
        f"  [{s['tag']}] {s['company']} {s['filing_type']} {s['fiscal_period']}, {s['section']}"
        for s in result["sources"]
    )
