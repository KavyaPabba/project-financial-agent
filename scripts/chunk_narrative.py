"""
chunk_narrative.py

Stage 3a: section-aware chunking on narrative text, for one filing
(JPM FY2025 10-K) before scaling to the rest of the corpus.

Design decisions:
  - Token counting uses the REAL tokenizer for our embedding model
    (BAAI/bge-base-en-v1.5), not an approximation (chars/4 etc). This
    matters beyond sizing: bge-base has a hard max sequence length, so
    measuring with the real tokenizer lets us guarantee no chunk will
    be silently truncated at embedding time.
  - Section boundaries from Stage 2 are hard boundaries: a chunk never
    spans two sections.
  - A section that already fits within TARGET_MAX_TOKENS stays as a
    single chunk, however short (down to a 9-character stub).
  - A longer section is split sentence-aware: split into sentences,
    then greedily pack consecutive sentences into a chunk until the
    next sentence would push it over TARGET_MAX_TOKENS, then start a
    new chunk. ~15% of the previous chunk (its trailing 1-2 sentences)
    is carried forward as overlap into the next chunk. Overlap never
    crosses a section boundary.

Usage: loading the tokenizer downloads a small file from huggingface.co on
first use (it is cached locally afterwards):
    pip install transformers
    python scripts/chunk_narrative.py
"""

import json
import os
import re

from transformers import AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARSED_DIR = os.path.join(SCRIPT_DIR, "..", "data", "parsed")

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
TARGET_MAX_TOKENS = 500
OVERLAP_FRACTION = 0.15
_INVISIBLE_RE = re.compile("[​‌‍⁠﻿]")

# Sentence splitting tuned for financial filing text. A plain ". "-based
# split breaks badly on abbreviations ("U.S.", "Inc.", "No.") and on
# numbers ("$1,234.56 million"). We split on sentence-ending punctuation
# followed by whitespace and a capital letter (or quote), then glue a
# piece back onto the previous one if the split point looks like a false
# positive (ends in a known abbreviation, or ends in a digit meaning it
# was a decimal point, not a sentence end).
#
# Risk-factor summaries in particular use bullet lists whose items are
# separated by "•" and semicolons rather than periods (e.g. "...include:
# • Legal and Regulatory risks...; • Climate risk..."). Left alone, a
# whole bulleted block has no period to split on and becomes one
# unsplittable "sentence" far bigger than the target chunk size. We
# additionally treat each bullet marker, and each semicolon followed by
# lowercase text, as a split point so list items get packed like any
# other sentence-sized unit.
ABBREVIATIONS = {
    "u.s", "u.k", "inc", "corp", "co", "ltd", "no", "vs", "fig", "approx",
    "e.g", "i.e", "etc", "jr", "sr", "st", "ave", "dept", "est", "mr",
    "mrs", "ms", "dr", "pp", "vol", "art", "sec", "para", "fy", "jan",
    "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec",
}

_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“])')
_TRAILING_WORD_RE = re.compile(r'([A-Za-z]+)\.$')
_TRAILING_DIGIT_RE = re.compile(r'\d\.$')

_BULLET_CHARS = "•▪●○◦‣·"
_BULLET_SPLIT_RE = re.compile(r'\s*[' + _BULLET_CHARS + r']\s*')
_SEMICOLON_LIST_SPLIT_RE = re.compile(r';\s+(?=[a-z])')


def _split_on_list_markers(text):
    """Split a sentence-level piece further on bullets and list-style
    semicolons, so a bulleted block isn't one giant unsplittable unit."""
    segments = [text]
    if any(ch in text for ch in _BULLET_CHARS):
        segments = [seg for seg in _BULLET_SPLIT_RE.split(text) if seg.strip()]
    result = []
    for seg in segments:
        result.extend(p for p in _SEMICOLON_LIST_SPLIT_RE.split(seg) if p.strip())
    return result if result else [text]


def split_sentences(text):
    """Split section text into sentences, financial-text-aware."""
    text = text.strip()
    if not text:
        return []

    pieces = _SPLIT_RE.split(text)
    sentences = []
    buffer = ""
    for piece in pieces:
        buffer = f"{buffer} {piece}".strip() if buffer else piece

        word_match = _TRAILING_WORD_RE.search(buffer)
        last_word = word_match.group(1).lower() if word_match else None
        is_abbreviation = last_word in ABBREVIATIONS
        is_decimal_point = _TRAILING_DIGIT_RE.search(buffer) is not None

        if is_abbreviation or is_decimal_point:
            continue  # false-positive split point, keep accumulating
        sentences.append(buffer)
        buffer = ""

    if buffer:
        sentences.append(buffer)

    final_sentences = []
    for s in sentences:
        final_sentences.extend(_split_on_list_markers(s))
    return final_sentences


def _force_split_by_tokens(text, tokenizer, target_max_tokens):
    """Last-resort split for a unit that has no sentence, bullet, or
    semicolon boundary at all (e.g. flattened table figures, a run-on
    exhibit index) and is still over target_max_tokens by itself. Packs
    whitespace-separated words greedily by measured token count. Not
    sentence-aware, but guarantees nothing exceeds the embedding
    model's max length and gets silently truncated.
    """
    words = text.split()
    if not words:
        return [text]

    pieces, current_words, current_tokens = [], [], 0
    for word in words:
        word_tokens = len(tokenizer.encode(word, add_special_tokens=False))
        if current_words and current_tokens + word_tokens > target_max_tokens:
            pieces.append(" ".join(current_words))
            current_words, current_tokens = [], 0
        current_words.append(word)
        current_tokens += word_tokens
    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def pack_section_into_chunks(sentences, tokenizer, target_max_tokens, overlap_fraction):
    """Greedily pack sentences into token-bounded chunks with overlap.

    Returns a list of (chunk_text, token_count) tuples. Overlap is
    measured in sentences, not tokens: we carry forward however many
    trailing sentences add up to roughly overlap_fraction of the chunk,
    which keeps the overlap from ever cutting a sentence in half.

    Any individual "sentence" that is itself still over
    target_max_tokens (no natural split point found) is force-split by
    raw token count as a safety net, so no chunk can ever exceed the
    embedding model's max length.
    """
    expanded_sentences = []
    for s in sentences:
        if len(tokenizer.encode(s, add_special_tokens=False)) > target_max_tokens:
            expanded_sentences.extend(_force_split_by_tokens(s, tokenizer, target_max_tokens))
        else:
            expanded_sentences.append(s)
    sentences = expanded_sentences

    sentence_tokens = [
        len(tokenizer.encode(s, add_special_tokens=False)) for s in sentences
    ]

    chunks = []
    current_sentences = []
    current_tokens = 0
    i = 0
    while i < len(sentences):
        s, s_tokens = sentences[i], sentence_tokens[i]

        if current_sentences and current_tokens + s_tokens > target_max_tokens:
            chunks.append((current_sentences, current_tokens))

            # carry forward trailing sentences as overlap, walking
            # backward until we've covered roughly overlap_fraction of
            # the chunk we just closed
            target_overlap = current_tokens * overlap_fraction
            idx = len(current_sentences) - 1
            overlap_sentences = []
            overlap_tokens = 0
            while idx >= 0 and overlap_tokens < target_overlap:
                sent = current_sentences[idx]
                t = len(tokenizer.encode(sent, add_special_tokens=False))
                overlap_sentences.insert(0, sent)
                overlap_tokens += t
                idx -= 1

            # guard: if the overlap we just built would itself already
            # leave no room for the sentence we're about to add (this
            # can happen when a force-split piece is close to
            # target_max_tokens on its own), shrink the overlap from
            # the front until it fits. s_tokens alone is always
            # <= target_max_tokens, so this always terminates with a
            # valid (possibly empty) overlap.
            while overlap_sentences and overlap_tokens + s_tokens > target_max_tokens:
                dropped = overlap_sentences.pop(0)
                overlap_tokens -= len(tokenizer.encode(dropped, add_special_tokens=False))

            current_sentences = overlap_sentences
            current_tokens = overlap_tokens

        current_sentences.append(s)
        current_tokens += s_tokens
        i += 1

    if current_sentences:
        chunks.append((current_sentences, current_tokens))

    return [(" ".join(sents), tok_count) for sents, tok_count in chunks]


def chunk_section(section, tokenizer, target_max_tokens, overlap_fraction):
    """Chunk a single section dict (from Stage 2 narrative output).

    Always returns at least one chunk, even for very short/empty
    sections, to preserve the section's metadata in the chunk record.
    """
    text = section["text"].strip()
    # SPG's filings contain zero-width spaces between words. They are not
    # whitespace to Python and waste tokens, so remove them. Spacing is
    # tidied only when something was removed, so other companies' chunks
    # stay byte-for-byte identical.
    if _INVISIBLE_RE.search(text):
        text = re.sub(r" {2,}", " ", _INVISIBLE_RE.sub(" ", text)).strip()
    base_meta = {
        "company": section["company"],
        "filing_type": section["filing_type"],
        "fiscal_period": section["fiscal_period"],
        "section": section["section"],
        "item_number": section["item_number"],
    }

    if not text:
        return [{**base_meta, "chunk_index": 0, "text": "", "token_count": 0}]

    whole_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    if whole_tokens <= target_max_tokens:
        return [{**base_meta, "chunk_index": 0, "text": text, "token_count": whole_tokens}]

    sentences = split_sentences(text)
    packed = pack_section_into_chunks(sentences, tokenizer, target_max_tokens, overlap_fraction)
    return [
        {**base_meta, "chunk_index": idx, "text": chunk_text, "token_count": tok_count}
        for idx, (chunk_text, tok_count) in enumerate(packed)
    ]


def chunk_narrative_file(narrative_path, tokenizer, target_max_tokens=TARGET_MAX_TOKENS,
                          overlap_fraction=OVERLAP_FRACTION):
    with open(narrative_path) as f:
        data = json.load(f)

    all_chunks = []
    for section in data["sections"]:
        all_chunks.extend(chunk_section(section, tokenizer, target_max_tokens, overlap_fraction))
    return all_chunks


if __name__ == "__main__":
    print(f"Loading tokenizer for {EMBEDDING_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    print(f"Tokenizer max sequence length: {tokenizer.model_max_length}")

    narrative_path = os.path.join(PARSED_DIR, "jpm-20251231_narrative.json")
    chunks = chunk_narrative_file(narrative_path, tokenizer)

    print(f"\n{len(chunks)} chunks produced from {narrative_path}")
    over_limit = [c for c in chunks if c["token_count"] > tokenizer.model_max_length]
    print(f"Chunks exceeding tokenizer max length: {len(over_limit)}")

    out_path = os.path.join(PARSED_DIR, "jpm-20251231_narrative_chunks.json")
    with open(out_path, "w") as f:
        json.dump(chunks, f, indent=2)
    print(f"Saved to {out_path}")
