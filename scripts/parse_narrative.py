"""
parse_narrative.py

Stage 2a: narrative-text extraction for a single SEC 10-K/10-Q filing
(built and verified against JPM's FY2025 10-K, jpm-20251231.htm).

What this does, and why, in three steps:

1. Strip hidden iXBRL noise.
   SEC filings generated as inline XBRL carry a large hidden block of
   machine-readable tags (<ix:header><ix:hidden>...) plus thousands of
   smaller hidden tags scattered through the visible body. All of it is
   marked with an inline style containing "display:none", so removing
   every element with that style, then calling get_text(), cleanly
   removes all of it in one pass (verified: this correctly reproduces
   the real cover-page text as the very first visible content).

2. Find section headings and split the document along them.
   Two things came up that a naive "search for the text 'Item 7.'"
   approach would miss entirely:
     - The filing's own table of contents is not a complete map of the
       document's real Item structure (Item 1C was missing from JPM's
       TOC even though the section exists in the body).
     - Items 7 through 14 in JPM's filing are short legal
       cross-references ("appears on pages 46-160"), not the real
       content. The actual MD&A, financial statements, and notes live
       in a separate ~115-heading annex later in the document, under
       descriptive headings with no Item numbers at all.
   So instead of relying on the TOC, this scans the whole document for
   any text styled as a 12pt heading span (the real formatting cue
   JPM's filing agent, Workiva, uses for every heading, Item-numbered
   or not) and treats each one as a section boundary. Each section
   gets a heading title always, and an item_number only when the
   heading is a literal "Item N." (most of the real financial content
   isn't under a numbered Item, so item_number is None for it).

3. Clean up two structural artifacts in the resulting heading list:
     - Some headings wrap across multiple HTML elements (e.g. "Note 8
       -Pension and other postretirement" / "employee benefit plans"
       as two separate elements). Any heading-candidate that starts
       with a lowercase letter is a continuation of the previous one,
       not a new section, and gets merged back in.
     - Running page headers (e.g. "Part I", "Management's discussion
       and analysis" repeated ~39 times, "Notes to consolidated
       financial statements" repeated ~73 times) repeat far more often
       than any real section title would. Anything appearing more than
       twice is discarded as boilerplate rather than treated as a
       section.

Verified against known figures from the brief's manual check: net
income $57,048M lands inside "EXECUTIVE OVERVIEW", total assets
$4,424,900M lands inside "Consolidated balance sheets", both correct.

This module only extracts NARRATIVE text. Tables are not parsed
separately here (that's stage 2b) -- table content that appears inline
in a narrative section comes through as flattened, space-separated
text for now.

STAGE 2C UPDATE (GE): running this against GE's 10-K broke the JPM-only
assumption baked into the heading detector, in an instructive way. GE
also uses Workiva, but its Workiva template marks headings completely
differently:
  - JPM: every heading, Item-level or sub-level, is a distinct 12pt
    span, regardless of weight.
  - GE: headings are marked by BOLD weight (font-weight:700), not a
    distinct size -- the Item-level heading ("RISK FACTORS.") is 11pt
    bold, but its sub-headings ("STRATEGIC RISKS.") are 9pt bold, the
    *same size as GE's own body text*. Size alone can't find them.
Switching to a bold-weight rule for GE then pulled in different noise
than JPM's problem (which was running page-headers). GE's noise was:
bold table-cell labels (row/column headers inside financial tables,
e.g. "Total Research and development"), lone bold page-footer numbers,
and bold cover-page fields ("GENERAL ELECTRIC COMPANY", "OH", a phone
number) that have almost no content after them before the next bold
span. None of these are "repeated running headers", so the JPM fix
(discard anything appearing >2 times) doesn't touch them; they each
appear once. Three new, independent filters were needed:
  - discard a candidate whose table row also holds real data values
    (a dollar sign or a comma-grouped number) -- catches row labels
    like "Total Research and development" sitting next to its own
    dollar figures. This can't be a blanket "discard anything inside a
    <table>" rule, because GE also puts genuine section titles
    ("REVENUE", "NET INCOME (LOSS)...") as the first row of the very
    table they introduce, sharing that row only with bare year labels
    like "2025" (no $ or grouped numbers -- so the data-value check
    correctly leaves them alone).
  - within a table, only the FIRST bold row can be a real title;
    anything bold found later in the same table is data or context,
    never a second heading -- even if it would otherwise pass the
    data-value check above on its own. Without this, a units/context
    row like "(Per-share in dollars and diluted)" right after a real
    title ("NET INCOME (LOSS)...") was getting treated as its own
    section boundary, cutting the real title's section down to just
    its own text with the actual figures stripped out.
  - discard a candidate whose text is purely numeric (page footers)
  - discard a candidate if less than MIN_CONTENT_GAP characters of
    real text follow it before the next candidate (real headings
    introduce a paragraph; cover-page fields and TOC-adjacent noise
    sit right next to each other with nothing in between)
These are folded into HeadingConfig so each company's quirks are
explicit and JPM's already-verified behavior is unaffected (JPM's
config disables the three GE-specific filters).

Known GE limitation still open: GE's real headings never contain
literal "Item N." text (unlike JPM, which repeats "Item 7." inline
even in its real heading), so item_number is None for every GE
section -- only the section title carries meaning there. Table
extraction (parse_tables.py) also has not been adapted for GE yet,
since its eligibility rules assume JPM's item_number-based stub
detection.

STAGE 2C UPDATE (SPG): a third filing platform, Toppan Merrill Bridge
(not Workiva), and it needed one more generalization plus surfaced a
real (non-bug) structural quirk:
  - Headings are marked with a real <b style="font-weight:bold;"> tag
    inside <p> blocks, not an inline font-weight style on a <span>
    inside a <div> (JPM/GE's pattern). HeadingConfig gained a
    `match_tag` field so the same detection pipeline can key off
    either a styled <span> or a semantic tag like <b> -- style_property
    is simply None for SPG, and _find_heading_candidates branches on
    that. The downstream noise (bold table-cell labels, running
    headers like "Simon Property Group, Inc." and "Notes to
    Consolidated Financial Statements", cover-page fields) matched the
    same shape as GE's, so the same repeat/data-row/numeric/gap filters
    applied without needing new logic, just the new tag-matching mode.
  - Unlike JPM, SPG keeps its real MD&A and financial-statement content
    directly under Item 7 and Item 8 -- no separate unnumbered annex,
    and unlike GE, item_number IS populated for SPG (its real headings
    do repeat "Item 7." inline, same as JPM).
  - Genuine, non-bug duplication: several Item 8 sub-sections (audit
    opinions, "Critical Audit Matters", etc.) appear twice in a row.
    This is correct -- SPG's 10-K is a combined filing for two
    registrants (Simon Property Group, Inc., the REIT, and Simon
    Property Group, L.P., its operating partnership), each with its
    own audit opinion, so real duplication is expected, not a parsing
    error.
Regression-checked: JPM still produces exactly 119 sections and GE
267 after this refactor, both unchanged.

Table extraction (parse_tables.py) has only been adapted for JPM so
far; GE and SPG are still open (planned as a joint follow-up, since
both need eligibility rules that don't depend on JPM's specific
item_number/stub-detection assumptions).

STAGE 2D UPDATE (10-Qs): before running the full 36-filing corpus, each
company's config was tested against one 10-Q (Q3 2025) rather than
assuming a 10-K-tuned config carries over. GE and SPG's 10-Qs parsed
correctly with no changes. JPM's did not: its real "Item 1. Legal
Proceedings." heading in the 10-Q is styled 10pt with underline, not
the 12pt CONFIG_JPM looks for (10-Q and 10-K templates apparently
diverge even within the same filer). Every Item-level heading was
being missed entirely -- 0 sections got an item_number, and a real
financial-highlights table (with footnotes on capital ratios and CECL
provisions) was swallowed into an oversized, untagged front_matter
blob instead of becoming its own section. JPM's config gained a
`underline_item_fallback` flag: in addition to the normal 12pt scan,
also scan for underlined spans whose text matches the literal "Item N."
pattern, and fold those in as extra candidates before the shared
merge/frequency/gap filters run. This only adds candidates (nothing
about the existing 12pt path changes), so it can't regress the 10-K
behavior -- confirmed via the JPM 10-K regression check. Catch along
the way: the underline check alone initially re-introduced JPM's own
TOC entries, since JPM's TOC links are ALSO styled underlined -- fixed
by excluding any candidate that is, or contains, an <a> hyperlink.

Fixing that surfaced a second, bigger gap in the same 10-Q: even with
Item headers now found, front_matter was still 12,424 characters,
because Part I's "Item 1. Financial Statements" doesn't restate its
own heading text in the body at all -- it launches straight into
"Consolidated statements of income" at 10pt bold, a THIRD heading style
in the same document. A naive "catch all 10pt bold spans" fallback
looked promising but caused a severe regression when tested (JPM's 10-K
went from 119 to 667 sections), because 10pt bold is used constantly
for ordinary sub-emphasis throughout the real annex content, not just
as a heading marker there. Fixed by scoping `bold_finstatement_fallback`
to only scan the gap BEFORE the first heading the other scans already
found -- exactly where the un-headed financial-statements content
lives, and nowhere else. With that scoping, front_matter dropped to 12
characters (just the filename) and all three 10-K regressions still
pass unchanged (119 / 267 / 136).

Known remaining imprecision (not data loss): "Consolidated statements
of income" repeats as a running page-header across the statement's own
multiple pages (confirmed: 17 occurrences), so repeat_threshold
correctly discards it as boilerplate, same as it should -- but that
means this one section doesn't get a clean title of its own, and its
content ends up folded into whichever section happens to be open at
that point (e.g. some of it landed inside "FORWARD-LOOKING STATEMENTS",
which is a mislabel). Verified via spot-check that the actual figures
(Net income, by quarter and by segment) are present and searchable
across sections either way -- nothing is silently dropped, some content
just isn't optimally labeled. Left as a known, documented limitation
rather than solved further given diminishing returns.
"""

import re
import warnings
from collections import Counter, namedtuple

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ITEM_HEADING_RE = re.compile(r'^Item\s+(\d+[A-Z]?)\.')
SENTINEL_RE = re.compile(r'\x00SECTIONBOUNDARY:(\d+):([0-9A-Z]*)\x00')
MAX_HEADING_LEN = 150  # real headings are short; longer spans are body text, not headings
PURE_NUMERIC_RE = re.compile(r'^[\d,.\$%\-()\s]+$')

HeadingConfig = namedtuple("HeadingConfig", [
    "match_tag",             # HTML tag name to match, e.g. 'span' or 'b'
    "style_property",        # 'font-size' or 'font-weight' -- only used when match_tag == 'span'; None for tag-based matching (e.g. SPG's <b>)
    "style_value",           # e.g. '12pt' or '700' -- paired with style_property
    "repeat_threshold",      # discard headings repeated more than this many times
    "exclude_in_table",      # discard candidates whose table row also holds real data values (see _is_table_data_row)
    "exclude_pure_numeric",  # discard candidates that are just a number (page footers)
    "min_content_gap",       # discard candidates with fewer than this many chars before the next one (0 = disabled)
    "underline_item_fallback",  # also catch underlined spans matching "Item N." -- JPM's 10-Q uses this style instead of 12pt (see stage 2d update)
    "bold_finstatement_fallback",  # also catch 10pt-bold spans (with the same table-row/numeric safety checks) -- JPM's 10-Q financial-statement headings use this style, not 12pt (see stage 2d update)
])

# JPM: every heading (Item-level and sub-level) is a distinct 12pt span
# in the 10-K. The 10-Q uses two different styles instead of 12pt for
# two different kinds of heading: its Item-level headers are 10pt
# underlined (underline_item_fallback), and its quarterly financial
# statement headings ("Consolidated statements of income", etc.) are
# 10pt bold with no "Item N." text at all (bold_finstatement_fallback).
# Otherwise its only noise problem is running page-headers, handled by
# repeat_threshold.
CONFIG_JPM = HeadingConfig(
    match_tag="span", style_property="font-size", style_value="12pt",
    repeat_threshold=2, exclude_in_table=False,
    exclude_pure_numeric=False, min_content_gap=0,
    underline_item_fallback=True, bold_finstatement_fallback=True,
)

# GE: headings are marked by bold weight, not size, so sub-headings are
# the same font-size as body text. That pulls in bold table-cell labels,
# bold page-footer numbers, and cover-page fields that repeat_threshold
# alone can't catch (see module docstring).
CONFIG_GE = HeadingConfig(
    match_tag="span", style_property="font-weight", style_value="700",
    repeat_threshold=2, exclude_in_table=True,
    exclude_pure_numeric=True, min_content_gap=40,
    underline_item_fallback=False, bold_finstatement_fallback=False,
)

# SPG: filed via a different platform entirely (Toppan Merrill, not
# Workiva), and it shows in the markup -- headings are marked with a
# real <b> tag, not an inline style on a <span>, and the surrounding
# blocks are <p> tags instead of <div>. The noise profile is the same
# shape as GE's though (bold table-cell labels, running headers like
# company name/"Notes to Consolidated Financial Statements", cover-page
# fields), so the same downstream filters apply, just keyed off <b>
# instead of a style match. style_property/style_value are unused here.
CONFIG_SPG = HeadingConfig(
    match_tag="b", style_property=None, style_value=None,
    repeat_threshold=2, exclude_in_table=True,
    exclude_pure_numeric=True, min_content_gap=40,
    underline_item_fallback=False, bold_finstatement_fallback=False,
)

COMPANY_CONFIGS = {"JPM": CONFIG_JPM, "GE": CONFIG_GE, "SPG": CONFIG_SPG}


def _strip_hidden_elements(soup):
    """Remove every element whose inline style marks it display:none.
    Handles both the large front-matter XBRL block and the ~3,500
    smaller hidden tags scattered through the visible body."""
    for tag in soup.find_all(style=lambda v: v and 'display:none' in v.replace(' ', '')):
        tag.decompose()


DATA_VALUE_RE = re.compile(r'\$|\d{1,3}(?:,\d{3})+')


def _is_table_data_row(span, parent_node):
    """True if this heading-candidate sits inside a <table> row that
    also contains real financial figures (a dollar sign, or a
    comma-grouped number) in some OTHER cell. That means it's a table
    row label (e.g. "Total Research and development" next to its own
    dollar values), not a real section heading.

    A table can also hold a genuine section title in its very first
    row (GE puts titles like "REVENUE" as the header row of the data
    table it introduces, sharing that row only with bare year labels
    like "2025" -- no dollar signs or grouped numbers). Those should
    NOT be excluded, so this checks the row's *other* cells for actual
    data values rather than excluding every heading found inside any
    <table>."""
    table = parent_node.find_parent('table')
    if table is None:
        return False
    row = parent_node.find_parent('tr')
    if row is None:
        return True  # inside a table but not even in a row -- treat as noise
    span_text = span.get_text(strip=True)
    other_cells = [c.get_text(strip=True) for c in row.find_all(['td', 'th'])]
    other_cells = [c for c in other_cells if c and c != span_text]
    return any(DATA_VALUE_RE.search(c) for c in other_cells)


def _find_heading_candidates(soup, config):
    """Find every heading element matching this company's signal
    (either a styled <span>, e.g. JPM/GE, or a semantic tag like SPG's
    <b>), merging siblings under the same parent (a single visual
    heading is sometimes split across multiple runs for sub-styling)."""
    if config.style_property:
        def matches(el):
            style = el.get('style')
            return style and f'{config.style_property}:{config.style_value}' in style.replace(' ', '')
        elements = soup.find_all(config.match_tag, style=lambda v: v and f'{config.style_property}:{config.style_value}' in v.replace(' ', ''))
    else:
        def matches(el):
            return el.name == config.match_tag
        elements = soup.find_all(config.match_tag)

    seen_parents = set()
    tables_with_title = set()  # tracks tables that already contributed a heading
    candidates = []
    for el in elements:
        parent = el.parent
        if id(parent) in seen_parents:
            continue
        seen_parents.add(id(parent))
        if config.exclude_in_table:
            table = parent.find_parent('table')
            if table is not None:
                # A table's genuine title (if any) is always its first
                # bold row (e.g. GE's "REVENUE"). Anything bold found
                # *later* in the same table -- a units/context row like
                # "(Per-share in dollars and diluted)", or a real data
                # row like "Total Research and development" -- is not a
                # second heading, even if it happens to pass the
                # data-row check on its own. Without this, a units row
                # right after a real title was swallowing the title's
                # own section down to nothing (see stage 2c notes on
                # "NET INCOME (LOSS)..." coming out empty).
                if id(table) in tables_with_title or _is_table_data_row(el, parent):
                    continue
                tables_with_title.add(id(table))
        sibling_els = [s for s in parent.find_all(config.match_tag, recursive=False) if matches(s)]
        text = ' '.join(s.get_text(strip=True) for s in sibling_els).strip()
        if text and len(text) < MAX_HEADING_LEN:
            if config.exclude_pure_numeric and PURE_NUMERIC_RE.match(text):
                continue
            candidates.append((parent, text))

    if config.underline_item_fallback:
        for span in soup.find_all('span', style=lambda v: v and 'text-decoration:underline' in v.replace(' ', '')):
            text = span.get_text(strip=True)
            if not ITEM_HEADING_RE.match(text):
                continue
            if span.find_parent('a') is not None or span.find('a') is not None:
                continue  # a TOC hyperlink, not the real heading (JPM's TOC entries are also underlined,
                          # with the <a> sometimes wrapped INSIDE the styled span rather than around it)
            if id(span.parent) not in seen_parents:
                seen_parents.add(id(span.parent))
                candidates.append((span.parent, text))

    if config.bold_finstatement_fallback:
        # Scoped deliberately: 10pt-bold text is used constantly for
        # ordinary sub-emphasis throughout JPM's real annex content
        # (confirmed by testing without this scope -- it pulled in 667
        # candidates on the 10-K, up from 119). The actual problem this
        # fallback exists for only lives in the gap BEFORE the first
        # heading the primary/underline scans already found (that's
        # exactly where the 10-Q's un-headed financial statements
        # section sits). So this only scans that leading gap, not the
        # whole document.
        all_tags = list(soup.find_all(True))
        tag_index = {id(tag): i for i, tag in enumerate(all_tags)}
        first_found_idx = min(
            (tag_index.get(id(node), float('inf')) for node, _ in candidates),
            default=float('inf'),
        )
        for span in soup.find_all('span', style=lambda v: v and 'font-size:10pt' in v.replace(' ', '') and 'font-weight:700' in v.replace(' ', '')):
            parent = span.parent
            if id(parent) in seen_parents:
                continue
            if tag_index.get(id(parent), float('inf')) >= first_found_idx:
                continue  # only fill the gap before the first already-found heading
            text = span.get_text(strip=True)
            if not text or len(text) >= MAX_HEADING_LEN:
                continue
            if PURE_NUMERIC_RE.match(text):
                continue
            if _is_table_data_row(span, parent):
                continue  # same "row also has a real data value" check used for exclude_in_table
            seen_parents.add(id(parent))
            candidates.append((parent, text))

    if config.underline_item_fallback or config.bold_finstatement_fallback:
        # the fallback scans run after the main one, so re-sort into
        # document order before returning (downstream code assumes it).
        all_tags = list(soup.find_all(True))
        tag_index = {id(tag): i for i, tag in enumerate(all_tags)}
        candidates.sort(key=lambda nt: tag_index.get(id(nt[0]), -1))

    return candidates


def _merge_wrapped_headings(candidates):
    """A heading-candidate starting with a lowercase letter is a
    continuation of the previous heading (line-wrapped across
    elements), not a new section boundary."""
    merged = []
    for node, text in candidates:
        if merged and text[:1].islower():
            prev_node, prev_text = merged[-1]
            merged[-1] = (prev_node, prev_text + ' ' + text)
        else:
            merged.append((node, text))
    return merged


def _drop_running_headers(candidates, repeat_threshold):
    """Discard heading text that repeats more than repeat_threshold
    times -- real section titles don't recur, running page headers
    do (once per page)."""
    freq = Counter(text for _, text in candidates)
    return [(node, text) for node, text in candidates if freq[text] <= repeat_threshold]


def _drop_low_content_headings(soup, candidates, min_gap):
    """Discard a candidate if fewer than min_gap characters of real
    text separate it from the next candidate -- real headings
    introduce a paragraph; noise (cover-page fields, TOC-adjacent
    labels) sits with almost nothing in between."""
    if not min_gap:
        return candidates
    markers = []
    for i, (node, text) in enumerate(candidates):
        marker = NavigableString(f"\x00GAP{i}\x00")
        node.insert_before(marker)
        markers.append(marker)
    full_text = soup.get_text(separator=' ', strip=False)
    parts = re.split(r'\x00GAP(\d+)\x00', full_text)
    gaps = {}
    for i in range(1, len(parts), 2):
        idx = int(parts[i])
        gap_text = parts[i + 1] if i + 1 < len(parts) else ''
        gaps[idx] = len(gap_text.strip())
    for marker in markers:
        marker.extract()
    return [(node, text) for i, (node, text) in enumerate(candidates) if gaps.get(i, 0) >= min_gap]


PUNCT_SPACING_RE = re.compile(r'\s+([.,;:)\]])')
OPEN_BRACKET_SPACING_RE = re.compile(r'([(\[])\s+')
MULTI_SPACE_RE = re.compile(r'[ \t]{2,}')


def clean_text(text):
    """Fix whitespace artifacts left by get_text(separator=' ') when a
    sentence is split across tags (e.g. "Co ." -> "Co.")."""
    text = PUNCT_SPACING_RE.sub(r'\1', text)
    text = OPEN_BRACKET_SPACING_RE.sub(r'\1', text)
    text = MULTI_SPACE_RE.sub(' ', text)
    return text.strip()


def parse_10k_narrative(filepath, company, filing_type=None, fiscal_period=None):
    """
    Parse a single SEC filing HTML file into a list of narrative
    sections. Returns a list of dicts:
        {company, filing_type, fiscal_period, section, item_number, text}
    plus a separate front_matter string (cover page + any text before
    the first detected heading).

    `company` selects the heading-detection config from COMPANY_CONFIGS
    (each filer's Workiva template marks headings differently -- see
    the module docstring's stage 2c update).
    """
    if company not in COMPANY_CONFIGS:
        raise ValueError(f"No heading config for company {company!r}. Known: {list(COMPANY_CONFIGS)}")
    config = COMPANY_CONFIGS[company]

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    soup = BeautifulSoup(content, 'lxml')
    _strip_hidden_elements(soup)

    candidates = _find_heading_candidates(soup, config)
    candidates = _merge_wrapped_headings(candidates)
    candidates = _drop_running_headers(candidates, config.repeat_threshold)
    candidates = _drop_low_content_headings(soup, candidates, config.min_content_gap)

    for i, (node, text) in enumerate(candidates):
        m = ITEM_HEADING_RE.match(text)
        item_num = m.group(1) if m else ""
        node.insert_before(NavigableString(f"\x00SECTIONBOUNDARY:{i}:{item_num}\x00"))

    full_text = soup.get_text(separator=' ', strip=False)
    parts = SENTINEL_RE.split(full_text)

    front_matter = clean_text(parts[0])
    sections = []
    for i in range(1, len(parts), 3):
        idx = int(parts[i])
        item_num = parts[i + 1] or None
        raw_text = parts[i + 2] if i + 2 < len(parts) else ""
        sections.append({
            "company": company,
            "filing_type": filing_type,
            "fiscal_period": fiscal_period,
            "section": candidates[idx][1],
            "item_number": item_num,
            "text": clean_text(raw_text),
        })

    return front_matter, sections


def _run_and_save(filename, company, filing_type, fiscal_period, out_name):
    import json
    import os

    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    OUT_DIR = os.path.join(DATA_DIR, "parsed")
    os.makedirs(OUT_DIR, exist_ok=True)

    filepath = os.path.join(DATA_DIR, filename)
    front_matter, sections = parse_10k_narrative(
        filepath, company=company, filing_type=filing_type, fiscal_period=fiscal_period
    )

    print(f"=== {company} {filing_type} {fiscal_period} ===")
    print(f"Front matter: {len(front_matter)} chars")
    print(f"Sections: {len(sections)}")
    print(f"Total section text: {sum(len(s['text']) for s in sections):,} chars")

    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w") as f:
        json.dump({"front_matter": front_matter, "sections": sections}, f, indent=2)
    print(f"Saved to {out_path}\n")
    return front_matter, sections


if __name__ == "__main__":
    # JPM regression check: confirm the refactor to configurable heading
    # detection didn't change JPM's already-verified output.
    _, jpm_sections = _run_and_save(
        "jpm-20251231.htm", "JPM", "10-K", "FY2025", "jpm-20251231_narrative.json"
    )
    assert len(jpm_sections) == 119, f"JPM regression: expected 119 sections, got {len(jpm_sections)}"
    print("JPM regression check passed (119 sections, unchanged).\n")

    # GE regression check (after the <b>-tag generalization added for SPG)
    _, ge_sections = _run_and_save(
        "ge-20251231.htm", "GE", "10-K", "FY2025", "ge-20251231_narrative.json"
    )
    assert len(ge_sections) == 267, f"GE regression: expected 267 sections, got {len(ge_sections)}"
    print("GE regression check passed (267 sections, unchanged).\n")

    # SPG, stage 2c
    _run_and_save(
        "spg-20251231x10k.htm", "SPG", "10-K", "FY2025", "spg-20251231_narrative.json"
    )
