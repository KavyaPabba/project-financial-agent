"""
chunk_tables.py

Stage 3b: table-unit chunking, for one filing (JPM FY2025 10-K) before
scaling to the full corpus.

Design decisions:
  - Format: each table is written as plain text, one line per row, cells
    separated by " | " (markdown-style, without the "---" separator row).
  - Context prefix: every table chunk starts with one label line:
    "COMPANY | FILING_TYPE | FISCAL_PERIOD | SECTION". Metadata is also
    stored separately on the record for filtering.
  - Size: a table that fits in TARGET_MAX_TOKENS stays whole. A larger
    table is split BETWEEN rows (never mid-row), and the header rows are
    repeated at the top of every piece. No overlap between pieces.
  - Messy tables: light cleanup at chunk time (no Stage 2 rework):
      * cells that are only "$" are blanked
      * columns that are empty across all data rows are dropped
      * adjacent columns whose data rows are identical (colspan
        duplicates) are merged, keeping the first non-empty header
      * adjacent repeated text in header rows is collapsed
    Contents/page-number tables are flagged and written to a separate
    file instead of the main chunks file, so they can be reviewed.
    Tables that still look messy after cleanup are only counted in the
    printed report.

Token counting uses the real bge-base-en-v1.5 tokenizer (same reason as
chunk_narrative.py: guarantee nothing is silently truncated at embed
time). Like that script, it downloads the tokenizer from huggingface.co
on first use:
    python scripts/chunk_tables.py
"""

import json
import os
import re

from transformers import AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARSED_DIR = os.path.join(SCRIPT_DIR, "..", "data", "parsed")

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
TARGET_MAX_TOKENS = 500
MAX_HEADER_ROWS = 3
# If the header rows alone use more than this share of the budget, pieces
# after the first repeat only the last header row.
MAX_HEADER_BUDGET_SHARE = 0.4

_NUMERIC_RE = re.compile(r"^\(?-?\$?\s*[\d,]+(\.\d+)?\)?%?$|^[—–-]+$")
_YEAR_RE = re.compile(r"^(19|20)\d\d$")
_FOOTNOTE_RE = re.compile(r"^\(?[a-z]\)$|^\(\d\)$")
_TRAILING_ZERO_RE = re.compile(r"^(-?\d+)\.0$")
_INVISIBLE_RE = re.compile("[​‌‍⁠﻿]")


def _cell(value):
    if value is None:
        return ""
    # zero-width characters (SPG's filings are full of them) are not
    # whitespace to Python, so they would otherwise survive as "empty"
    # cells that are not actually empty
    text = _INVISIBLE_RE.sub("", str(value)).replace("\xa0", " ").strip()
    text = re.sub(r"\s+", " ", text)
    if text.lower() == "nan":
        return ""
    if text in ("$", "(", ")"):
        return ""
    # Stage 2 stored some integers as floats ("182447.0", "2025.0")
    m = _TRAILING_ZERO_RE.match(text)
    if m:
        return m.group(1)
    return text


def _is_numeric(cell):
    return bool(cell) and bool(_NUMERIC_RE.match(cell))


def _same_value(a, b):
    """Equal as text, or equal as numbers ("1.3" vs "1.30")."""
    if a == b:
        return True
    try:
        return float(a.replace(",", "")) == float(b.replace(",", ""))
    except ValueError:
        return False


def _is_data_number(cell):
    """Numeric, but not a bare year (years belong to header rows)."""
    return _is_numeric(cell) and not _YEAR_RE.match(cell)


def _count_header_rows(rows):
    """Leading rows (max MAX_HEADER_ROWS) with no data-number cell after
    the first column. Years like 2025 still count as header text.
    Always leaves at least one data row."""
    # a table with no numbers at all (e.g. an exhibit list of text rows)
    # has no header rows to repeat
    if not any(_is_data_number(c) for r in rows for c in r[1:]):
        return 0
    count = 0
    for row in rows[:MAX_HEADER_ROWS]:
        if any(_is_data_number(c) for c in row[1:]):
            break
        count += 1
    return min(count, max(len(rows) - 1, 0))


def clean_table_rows(raw_rows):
    """Light cleanup. Returns (header_rows, data_rows) as lists of lists
    of strings."""
    rows = [[_cell(c) for c in r] for r in raw_rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return [], []

    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    n_header = _count_header_rows(rows)
    header, data = rows[:n_header], rows[n_header:]

    # drop columns that are empty in every data row, or that hold only
    # footnote markers like "(g)" (keeps column 0 always)
    def _real_column(j):
        values = [r[j] for r in data if r[j]]
        return bool(values) and not all(_FOOTNOTE_RE.match(v) for v in values)

    keep = [0] + [j for j in range(1, width) if _real_column(j)]
    header = [[r[j] for j in keep] for r in header]
    data = [[r[j] for j in keep] for r in data]

    # merge adjacent colspan-duplicate columns: in every data row the two
    # cells are equal or one is empty, and in at least one row both are
    # filled and equal (this also absorbs leftover "$" spacer columns)
    if len(data) >= 2:
        merged_keep = [0]
        for j in range(1, len(keep)):
            prev = merged_keep[-1]
            compatible = all(
                not r[j] or not r[prev] or _same_value(r[j], r[prev]) for r in data
            )
            confirmed = any(
                r[j] and r[prev] and _same_value(r[j], r[prev]) for r in data
            )
            if prev != 0 and compatible and confirmed:
                for r in data:
                    if not r[prev]:
                        r[prev] = r[j]
                for h in header:
                    if not h[prev] and h[j]:
                        h[prev] = h[j]
                continue
            merged_keep.append(j)
        header = [[r[j] for j in merged_keep] for r in header]
        data = [[r[j] for j in merged_keep] for r in data]

    # collapse adjacent repeated text inside header rows
    cleaned_header = []
    for r in header:
        out, last = [], None
        for c in r:
            if c and c == last:
                continue
            out.append(c)
            last = c if c else last
        cleaned_header.append(out)

    return cleaned_header, data


def row_to_line(cells):
    return " | ".join(c for c in cells).strip(" |")


def is_contents_table(table, header_rows):
    section = (table.get("section") or "").lower()
    if "table of contents" in section:
        return True
    for h in header_rows:
        if any(c.strip().lower() in ("page", "page number", "page no.") for c in h):
            return True
    return False


def looks_messy(header_rows, data_rows):
    """Heuristic only used for the printed report."""
    for h in header_rows:
        nonempty = [c for c in h if c]
        if len(nonempty) != len(set(nonempty)):
            return True
    cells = [c for r in data_rows for c in r]
    if cells and sum(1 for c in cells if not c) / len(cells) > 0.5:
        return True
    return False


def _tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def chunk_table(table, tokenizer, target_max_tokens=TARGET_MAX_TOKENS):
    """Return (chunks, info). info has flags for reporting."""
    header_rows, data_rows = clean_table_rows(table["rows"])
    info = {
        "contents": is_contents_table(table, header_rows),
        "messy": looks_messy(header_rows, data_rows),
        "empty": not data_rows and not header_rows,
    }
    if info["empty"]:
        return [], info

    prefix = " | ".join(
        _cell(table[k]) for k in ("company", "filing_type", "fiscal_period", "section")
        if _cell(table.get(k))
    )
    # Level 1 improvement: say what the table is and in which unit. The text
    # above the table (often "The following table presents ...") and the unit
    # phrase come from the raw filing (parse_tables._table_context).
    title_text = _cell(table.get("title_text"))
    unit = _cell(table.get("unit"))
    if title_text:
        prefix += "\nAbout this table: " + title_text
    if unit:
        prefix += "\nUnits: " + unit
    header_lines = [row_to_line(h) for h in header_rows if row_to_line(h)]
    data_lines = [row_to_line(r) for r in data_rows if row_to_line(r)]

    def build(lines, headers):
        return "\n".join([prefix] + headers + lines)

    full_header_tokens = _tokens(tokenizer, "\n".join([prefix] + header_lines))
    if full_header_tokens > target_max_tokens * MAX_HEADER_BUDGET_SHARE:
        # headers this long would crowd out the data, in the first piece
        # as well as the later ones, so every piece uses only the last
        # header row (the most column-specific one)
        header_lines = header_lines[-1:]
    repeat_headers = header_lines
    full_header_tokens = _tokens(tokenizer, "\n".join([prefix] + header_lines))

    # a single row that cannot fit next to the header (e.g. a long
    # paragraph pasted into one table cell) is split on word boundaries
    row_budget = max(target_max_tokens - full_header_tokens - 5, 50)
    expanded_lines = []
    for line in data_lines:
        if _tokens(tokenizer, line) <= row_budget:
            expanded_lines.append(line)
            continue
        words, current = line.split(), []
        for w in words:
            if current and _tokens(tokenizer, " ".join(current + [w])) > row_budget:
                expanded_lines.append(" ".join(current))
                current = []
            current.append(w)
        if current:
            expanded_lines.append(" ".join(current))
    data_lines = expanded_lines

    base_meta = {
        "company": table["company"],
        "filing_type": table["filing_type"],
        "fiscal_period": table["fiscal_period"],
        "section": table["section"],
        "item_number": table["item_number"],
        "content_type": "table",
    }

    pieces = []  # list of lists of data lines
    current = []
    for i, line in enumerate(data_lines):
        headers_for_piece = header_lines if not pieces and not current else repeat_headers
        candidate = build(current + [line], headers_for_piece)
        if current and _tokens(tokenizer, candidate) > target_max_tokens:
            pieces.append(current)
            current = [line]
        else:
            current.append(line)
    if current or not pieces:
        pieces.append(current)

    chunks = []
    row_start = 0
    for idx, piece in enumerate(pieces):
        headers_for_piece = header_lines if idx == 0 else repeat_headers
        text = build(piece, headers_for_piece)
        chunks.append({
            **base_meta,
            "chunk_index": idx,
            "n_pieces": len(pieces),
            "row_start": row_start,
            "row_end": row_start + len(piece),
            "text": text,
            "token_count": _tokens(tokenizer, text),
        })
        row_start += len(piece)
    return chunks, info


def chunk_tables_file(tables_path, tokenizer, target_max_tokens=TARGET_MAX_TOKENS):
    with open(tables_path) as f:
        tables = json.load(f)

    kept, excluded = [], []
    stats = {"tables": len(tables), "contents": 0, "empty": 0, "messy": 0, "split": 0}
    for t_idx, table in enumerate(tables):
        chunks, info = chunk_table(table, tokenizer, target_max_tokens)
        for c in chunks:
            c["table_index"] = t_idx
        if info["empty"]:
            stats["empty"] += 1
            continue
        if info["messy"]:
            stats["messy"] += 1
        if info["contents"]:
            stats["contents"] += 1
            excluded.extend(chunks)
            continue
        if len(chunks) > 1:
            stats["split"] += 1
        kept.extend(chunks)
    return kept, excluded, stats


if __name__ == "__main__":
    print(f"Loading tokenizer for {EMBEDDING_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

    tables_path = os.path.join(PARSED_DIR, "jpm-20251231_tables.json")
    kept, excluded, stats = chunk_tables_file(tables_path, tokenizer)

    print(f"\nTables in: {stats['tables']}")
    print(f"Empty after cleanup (skipped): {stats['empty']}")
    print(f"Contents/page tables (excluded): {stats['contents']}")
    print(f"Tables split into multiple chunks: {stats['split']}")
    print(f"Tables still looking messy after cleanup: {stats['messy']}")
    print(f"Table chunks kept: {len(kept)}")
    over = [c for c in kept if c["token_count"] > TARGET_MAX_TOKENS]
    print(f"Chunks over {TARGET_MAX_TOKENS} tokens: {len(over)}")

    with open(os.path.join(PARSED_DIR, "jpm-20251231_table_chunks.json"), "w") as f:
        json.dump(kept, f, indent=2)
    with open(os.path.join(PARSED_DIR, "jpm-20251231_table_chunks_excluded.json"), "w") as f:
        json.dump(excluded, f, indent=2)
    print("Saved table chunks and excluded-table file.")
