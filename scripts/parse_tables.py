"""
parse_tables.py

Stage 2b: table extraction for a single SEC 10-K/10-Q filing (built and
verified against JPM's FY2025 10-K, jpm-20251231.htm). Reuses the
heading detection from parse_narrative.py so tables and narrative text
are split along the same section boundaries.

Two problems had to be solved before any table could be trusted:

1. Most <table> elements in this filing aren't financial data at all.
   Of 679 total <table> tags, 409 have only 2-5 rows, and a lot of
   those are pure layout: the table of contents is one giant 68-row
   <table>, and page numbers are individually wrapped in their own
   2-row <table>. A numeric-content heuristic alone isn't enough to
   tell these apart from real data (a lone page number like "9" is,
   technically, 100% numeric).

   The fix: use the section boundaries from stage 2a as the primary
   filter. A table is only considered if it falls inside a real
   content section (the annex of descriptive headings, or Item 1 /
   1A which have genuine narrative), not the front matter, the table
   of contents, or a short Item stub (Items 2-15 in this filing are
   one-paragraph legal cross-references, not real content -- see
   parse_narrative.py's docstring). On top of that, a secondary
   structural check (at least 2 rows, a numeric-cell ratio, and at
   least 6 non-empty cells) catches decorative tables that still sit
   inside a real section. The minimum non-empty-cell count specifically
   is what caught the page-number tables: they have plenty of "numeric
   ratio" (their one cell is a number) but almost no populated cells
   overall, unlike a real data table.

2. Raw HTML tables convert into very messy DataFrames.
   pandas.read_html() handles the colspan/rowspan structure correctly,
   but SEC filings pad every table with empty spacer <td> cells for
   visual column-width control, plus duplicate a label or value across
   several columns to align with those spacers. A real data table can
   come out as 51 rows x 21 columns when only ~9 columns are real.
   clean_table_df() removes: columns that are entirely empty, columns
   that only ever contain a lone "$" (a decorative currency marker,
   not data), consecutive columns that are exact duplicates of each
   other (colspan artifacts), and very sparse columns (footnote
   markers like "(a)", "(g)" that appear on a handful of rows). This
   was verified against two very different table shapes: a numeric
   3-year financial summary (51x21 -> 50x9, correctly grouping each
   year's values together) and a text-heavy classification table
   (35x15 -> 34x3, correctly reducing to instrument / methodology /
   classification columns). clean_table_df() itself doesn't depend on
   any company-specific logic, so it's reused unchanged for GE and SPG.

STAGE 2C UPDATE (GE, SPG): the location-based eligibility filter above
(STUB_ITEM_NUMBERS, TOC_HEADING) is JPM-specific -- it depends on
item_number marking "this Item is a short legal stub", which doesn't
mean anything for GE (item_number is always None there) and isn't the
right model for SPG either (SPG keeps real content directly under Item
7/8, no separate stub-then-annex split to filter on).

Checked what filtering GE actually needs from scratch: applying ONLY
the structural filter (rows>=2, numeric ratio, >=6 non-empty cells)
across GE's 107 total tables, with no location filter at all, yielded
92 eligible tables and exactly ONE false positive: "FORM 10-K CROSS
REFERENCE INDEX" (GE's back-of-document Item-to-page-number index),
which has enough numbers and populated cells to pass the structural
filter despite being an index, not data. That's caught by a new,
narrow rule: a table mentioning the literal word "Item" more than
INDEX_LIKE_ITEM_MENTIONS times is treated as a TOC/cross-reference
table and excluded, regardless of its structural stats.

So GE and SPG use "structural" eligibility (structural filter + the
index-like check, no location filter), while JPM keeps its original
"location" eligibility (already verified, left unchanged to avoid any
regression on already-shipped output). Both modes still use the
section lookup to attach `section`/`item_number` metadata to whatever
tables pass -- the difference is only in which tables get through.
"""

import re
import warnings
from io import StringIO

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from parse_narrative import (
    COMPANY_CONFIGS,
    ITEM_HEADING_RE,
    _drop_low_content_headings,
    _drop_running_headers,
    _find_heading_candidates,
    _merge_wrapped_headings,
    _strip_hidden_elements,
)

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Items whose real content, in this filing, is a short legal
# cross-reference rather than substantive text -- tables found "inside"
# them are almost always page-number or layout artifacts, not data.
STUB_ITEM_NUMBERS = {
    "1B", "2", "3", "4", "6", "7", "7A", "8", "9", "9A", "9B", "9C",
    "10", "11", "12", "13", "14", "15",
}
TOC_HEADING = "Form 10-K Index"

MIN_ROWS = 2
MIN_NUMERIC_RATIO = 0.15
MIN_NONEMPTY_CELLS = 6
SPARSE_COLUMN_DENSITY = 0.08  # columns present on fewer than 8% of rows are dropped
INDEX_LIKE_ITEM_MENTIONS = 3  # a table mentioning "Item" more than this many times is a TOC/cross-reference table, not data

# JPM keeps its original, already-verified location-based eligibility.
# GE and SPG use structural-only eligibility (see module docstring).
TABLE_ELIGIBILITY_MODE = {"JPM": "location", "GE": "structural", "SPG": "structural"}


def _looks_numeric(cell_text):
    stripped = re.sub(r'[\$,.()%\-\s]', '', cell_text)
    return bool(stripped) and stripped.isdigit()


def _table_stats(table_tag):
    cells = [td.get_text(strip=True) for td in table_tag.find_all(['td', 'th'])]
    nonempty = [c for c in cells if c]
    numeric_count = sum(1 for c in nonempty if _looks_numeric(c))
    ratio = numeric_count / len(nonempty) if nonempty else 0
    return ratio, len(nonempty), len(table_tag.find_all('tr'))


def _build_section_lookup(soup, config):
    """Returns a function mapping a tag's position in document order to
    the (heading_text, item_number) of the section it falls under."""
    candidates = _find_heading_candidates(soup, config)
    candidates = _merge_wrapped_headings(candidates)
    candidates = _drop_running_headers(candidates, config.repeat_threshold)
    headings = _drop_low_content_headings(soup, candidates, config.min_content_gap)

    all_tags = list(soup.find_all(True))
    tag_index = {id(tag): i for i, tag in enumerate(all_tags)}

    heading_positions = sorted(
        (tag_index.get(id(node), -1), text, (ITEM_HEADING_RE.match(text).group(1) if ITEM_HEADING_RE.match(text) else None))
        for node, text in headings
    )

    def lookup(tag):
        idx = tag_index.get(id(tag), -1)
        lo, hi, result = 0, len(heading_positions) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            if heading_positions[mid][0] <= idx:
                result = heading_positions[mid]
                lo = mid + 1
            else:
                hi = mid - 1
        return result  # (position, heading_text, item_number) or None

    return lookup


def _is_eligible_location(section_info):
    if section_info is None:
        return False  # before the first heading = front matter
    _, heading_text, item_num = section_info
    if heading_text == TOC_HEADING:
        return False
    if item_num in STUB_ITEM_NUMBERS:
        return False
    return True


def _is_index_like_table(table_tag):
    """A table mentioning the word "Item" more than a few times is a
    table of contents or an Item-to-page cross-reference index, not
    financial data -- regardless of how many numbers it contains."""
    return table_tag.get_text().count("Item") > INDEX_LIKE_ITEM_MENTIONS


def clean_table_df(df):
    """Strip spacer/decorative/duplicate columns left by SEC's HTML
    table layout conventions. See module docstring for what each step
    removes and why."""
    df = df.copy()
    df = df.dropna(axis=1, how='all')

    def is_decorative(col):
        vals = col.dropna().astype(str).str.strip()
        return len(vals) > 0 and vals.isin(['$', '']).all()

    df = df.drop(columns=[c for c in df.columns if is_decorative(df[c])])

    col_list = list(df.columns)
    kept = [col_list[0]] if col_list else []
    for c in col_list[1:]:
        if kept and df[c].equals(df[kept[-1]]):
            continue
        kept.append(c)
    df = df[kept]

    if df.shape[1] > 2:
        density = df.notna().mean()
        sparse_cols = [c for c in df.columns if density[c] < SPARSE_COLUMN_DENSITY]
        if len(sparse_cols) < df.shape[1]:
            df = df.drop(columns=sparse_cols)

    df = df.dropna(axis=0, how='all')
    df.columns = range(df.shape[1])
    return df.reset_index(drop=True)


_UNIT_RE = re.compile(r"in (millions|thousands|billions)", re.IGNORECASE)
TITLE_MAX_CHARS = 300
TITLE_SCAN_LIMIT = 60  # text strings to look back through


def _clean_text(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


def _table_context(table_tag):
    """Text that describes the table, taken from the raw HTML:
    title_text  the one or two text lines just above the table that are not
                part of another table (often "The following table presents ...")
    unit        "in millions" / "in thousands" / "in billions" if the phrase
                appears in the table or in that text, else None
    """
    lines, seen = [], 0
    for s in table_tag.find_all_previous(string=True):
        seen += 1
        if seen > TITLE_SCAN_LIMIT:
            break
        if s.find_parent("table") is not None:
            continue  # cells of some other table
        txt = _clean_text(s)
        if not txt or re.fullmatch(r"[\d\s]+", txt):
            continue  # blank or a bare page number
        lines.append(txt)
        if len(lines) >= 2:
            break
    title = " ".join(reversed(lines))[:TITLE_MAX_CHARS].strip()
    own = _clean_text(table_tag.get_text(" "))
    m = _UNIT_RE.search(own[:600]) or _UNIT_RE.search(title)
    return title or None, (m.group(0).lower() if m else None)


def extract_tables(filepath, company, filing_type=None, fiscal_period=None):
    """
    Parse a single SEC filing HTML file into a list of extracted
    tables. Returns a list of dicts:
        {company, filing_type, fiscal_period, section, item_number, dataframe}

    Eligibility mode is looked up per company (TABLE_ELIGIBILITY_MODE):
    JPM uses the original location-based filter; GE and SPG use a
    structural-only filter plus an index-like-table check (see module
    docstring's stage 2c update for why).
    """
    if company not in TABLE_ELIGIBILITY_MODE:
        raise NotImplementedError(f"No table eligibility mode configured for {company!r}.")
    mode = TABLE_ELIGIBILITY_MODE[company]
    config = COMPANY_CONFIGS[company]

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    soup = BeautifulSoup(content, 'lxml')
    _strip_hidden_elements(soup)

    section_lookup = _build_section_lookup(soup, config)

    results = []
    for table_tag in soup.find_all('table'):
        section_info = section_lookup(table_tag)

        if mode == "location":
            if not _is_eligible_location(section_info):
                continue
        elif mode == "structural":
            if _is_index_like_table(table_tag):
                continue
        else:
            raise ValueError(f"Unknown eligibility mode {mode!r}")

        ratio, nonempty_count, rows = _table_stats(table_tag)
        if not (rows >= MIN_ROWS and ratio >= MIN_NUMERIC_RATIO and nonempty_count >= MIN_NONEMPTY_CELLS):
            continue

        try:
            raw_df = pd.read_html(StringIO(str(table_tag)))[0]
        except ValueError:
            continue  # pandas found nothing parseable in this table
        clean_df = clean_table_df(raw_df)
        if clean_df.empty:
            continue

        heading_text, item_num = (section_info[1], section_info[2]) if section_info else (None, None)
        title_text, unit = _table_context(table_tag)
        results.append({
            "title_text": title_text,
            "unit": unit,
            "company": company,
            "filing_type": filing_type,
            "fiscal_period": fiscal_period,
            "section": heading_text,
            "item_number": item_num,
            "dataframe": clean_df,
        })

    return results


def _run_and_save(filename, company, filing_type, fiscal_period, out_name):
    import json
    import os
    from collections import Counter

    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    OUT_DIR = os.path.join(DATA_DIR, "parsed")
    os.makedirs(OUT_DIR, exist_ok=True)

    filepath = os.path.join(DATA_DIR, filename)
    tables = extract_tables(filepath, company=company, filing_type=filing_type, fiscal_period=fiscal_period)

    print(f"=== {company} {filing_type} {fiscal_period} ===")
    print(f"Extracted {len(tables)} tables")

    serializable = []
    for t in tables:
        df = t["dataframe"]
        rows = df.where(pd.notna(df), None).values.tolist()
        serializable.append({
            "company": t["company"],
            "filing_type": t["filing_type"],
            "fiscal_period": t["fiscal_period"],
            "section": t["section"],
            "item_number": t["item_number"],
            "title_text": t.get("title_text"),
            "unit": t.get("unit"),
            "n_rows": df.shape[0],
            "n_cols": df.shape[1],
            "rows": rows,
        })

    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"Saved to {out_path}")

    sec_counts = Counter(t["section"] for t in tables)
    print("Top sections by table count:")
    for sec, count in sec_counts.most_common(8):
        print(f"  {count:>3}  {sec}")
    print()
    return tables


if __name__ == "__main__":
    # JPM regression check: confirm the eligibility-mode refactor didn't
    # change JPM's already-verified output.
    jpm_tables = _run_and_save(
        "jpm-20251231.htm", "JPM", "10-K", "FY2025", "jpm-20251231_tables.json"
    )
    assert len(jpm_tables) == 285, f"JPM regression: expected 285 tables, got {len(jpm_tables)}"
    print("JPM regression check passed (285 tables, unchanged).\n")

    # GE and SPG, stage 2c
    _run_and_save("ge-20251231.htm", "GE", "10-K", "FY2025", "ge-20251231_tables.json")
    _run_and_save("spg-20251231x10k.htm", "SPG", "10-K", "FY2025", "spg-20251231_tables.json")
