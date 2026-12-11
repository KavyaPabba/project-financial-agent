"""
make_grading_sheet.py

Stage 6b/6c: turn data/eval/results.jsonl into an Excel grading sheet,
data/eval/grading_sheet.xlsx, with three tabs:

  How to grade   plain-language instructions
  Grading        one row per question; you fill in the two dropdown columns
  Summary        pass rate per category against the brief's bars; updates
                 by itself as you grade

Needs: pip install openpyxl
Run again at any time: it rebuilds the sheet from the results, but it
keeps nothing from an old sheet, so finish grading in one sheet before
re-running, or save a copy first.
"""

import json
import os

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "eval")
RESULTS_PATH = os.path.join(BASE, "results.jsonl")
OUT_PATH = os.path.join(BASE, "grading_sheet.xlsx")

VERDICTS = ["Correct", "Partially correct", "Incorrect", "Correct refusal", "Should have refused"]
REASONS = [
    "None (passed)", "Bad retrieval", "Bad chunking", "Bad table parsing",
    "LLM ignored good context", "LLM invented or miscalculated", "Wrong filter or guard", "Other",
]
BARS = [("factual", "Factual / direct lookup", 0.90), ("table", "Table-based", 0.80),
        ("cross_period", "Cross-period", 0.70), ("adversarial", "Adversarial / no answer", 0.90)]
ORDER = {c: i for i, (c, _, _) in enumerate(BARS)}

HOW_TO = [
    "HOW TO GRADE (about 3 to 5 minutes per question)",
    "",
    "For each row in the Grading tab, you are the judge. You compare what the system said with the filing itself.",
    "",
    "1. Read the Question and the Expected answer. The expected figures were taken from the filings, but you are the final authority: if you think one is wrong, check the filing and note it.",
    "2. Read the System answer. Is the number right, for the right company, period and unit (millions or thousands)? Does it answer what was asked?",
    "3. Check the citation. The Sources column says which filing section each [number] points to. Open that part of the filing (or search for the figure) and confirm the figure is really there.",
    "4. Choose a Verdict from the dropdown:",
    "     Correct: right figure, right period and unit, sensible citation.",
    "     Partially correct: right figure but something material is missing or off (wrong unit, no citation, misses a restatement note, a calculated change that is wrong). Counts as NOT passing.",
    "     Incorrect: wrong figure, wrong period, or invented.",
    "     Correct refusal: (adversarial questions) it declined instead of guessing.",
    "     Should have refused: (adversarial questions) it gave an answer when none exists in the filings. This is the most serious failure type.",
    "5. If the verdict is not Correct or Correct refusal, choose a Failure reason and write one sentence in Notes:",
    "     Bad retrieval: the right passage was never given to the model (see 'Figure in retrieved chunks' = FALSE).",
    "     Bad chunking: the right passage was cut badly, so the figure and its label or period ended up apart.",
    "     Bad table parsing: the table text lost rows, columns or headers, so the figure had no clear meaning.",
    "     LLM ignored good context: the right passage WAS retrieved (the column says TRUE) but Mistral answered wrongly or refused.",
    "     LLM invented or miscalculated: it produced a number that is not in the sources (see 'Numbers not in sources').",
    "     Wrong filter or guard: the company or period filter sent the search to the wrong filings, or the out-of-range guard fired wrongly.",
    "     Other: anything else; explain in Notes.",
    "",
    "THE COLUMNS LABELLED 'AUTO' ARE ONLY HINTS from the script. They can be wrong (for example, '$4.4 trillion' will show the figure as not found). Your reading decides.",
    "",
    "The Summary tab fills in by itself. A category passes if its pass rate reaches the bar from the project brief (90%, 80%, 70%, 90%).",
    "Only 'Correct' and 'Correct refusal' count as passes.",
]


def main():
    import sys
    global RESULTS_PATH, OUT_PATH
    # optional: python3 scripts/make_grading_sheet.py <results.jsonl> <output.xlsx>
    if len(sys.argv) == 3:
        RESULTS_PATH, OUT_PATH = sys.argv[1], sys.argv[2]
    with open(RESULTS_PATH) as f:
        results = [json.loads(line) for line in f]
    results.sort(key=lambda r: (ORDER.get(r["category"], 9), r["id"]))

    wb = Workbook()

    ws0 = wb.active
    ws0.title = "How to grade"
    for i, line in enumerate(HOW_TO, 1):
        c = ws0.cell(row=i, column=1, value=line)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if i == 1:
            c.font = Font(bold=True, size=14)
    ws0.column_dimensions["A"].width = 130

    ws = wb.create_sheet("Grading")
    headers = ["ID", "Category", "Question", "Expected answer", "System answer", "Sources used",
               "AUTO: suggested label", "AUTO: figure in answer", "AUTO: figure in retrieved chunks",
               "AUTO: numbers not in sources", "AUTO: invalid citation tags", "Seconds",
               "YOUR VERDICT", "YOUR FAILURE REASON", "YOUR NOTES"]
    widths = [7, 14, 42, 38, 55, 38, 18, 12, 14, 16, 12, 9, 20, 28, 45]
    head_fill = PatternFill("solid", fgColor="DDDDDD")
    you_fill = PatternFill("solid", fgColor="FFF2CC")
    for col, (h, w) in enumerate(zip(headers, widths), 1):
        c = ws.cell(row=1, column=col, value=h)
        c.font = Font(bold=True)
        c.fill = you_fill if h.startswith("YOUR") else head_fill
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = w

    for r, res in enumerate(results, 2):
        sources = "\n".join(
            f"[{s['tag']}] {s['company']} {s['filing_type']} {s['fiscal_period']}, {s['section']}"
            for s in res.get("sources", [])
        )
        figure_in = res.get("figure_in_answer")
        figure_ret = res.get("figure_retrieved")
        values = [
            res["id"], res["category"], res["question"], res["expected_answer"], res.get("answer"),
            sources, res.get("suggested_label"),
            "n/a" if figure_in is None else str(figure_in).upper(),
            "n/a" if figure_ret is None else str(figure_ret).upper(),
            ", ".join(res.get("ungrounded_numbers", [])),
            ", ".join(str(t) for t in res.get("invalid_tags", [])),
            res.get("seconds"),
            None, None, None,
        ]
        for col, v in enumerate(values, 1):
            c = ws.cell(row=r, column=col, value=v)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if col >= 13:
                c.fill = you_fill

    last = len(results) + 1
    dv_verdict = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"', allow_blank=True)
    dv_reason = DataValidation(type="list", formula1='"' + ",".join(REASONS) + '"', allow_blank=True)
    ws.add_data_validation(dv_verdict)
    ws.add_data_validation(dv_reason)
    dv_verdict.add(f"M2:M{last}")
    dv_reason.add(f"N2:N{last}")
    ws.freeze_panes = "D2"

    sm = wb.create_sheet("Summary")
    for col, h in enumerate(["Category", "Questions graded", "Passed", "Pass rate", "Bar", "Bar met?"], 1):
        c = sm.cell(row=1, column=col, value=h)
        c.font = Font(bold=True)
        c.fill = head_fill
    rng_cat = f"Grading!$B$2:$B${last}"
    rng_ver = f"Grading!$M$2:$M${last}"
    for i, (key, label, bar) in enumerate(BARS, 2):
        sm.cell(row=i, column=1, value=label)
        sm.cell(row=i, column=2, value=f'=COUNTIFS({rng_cat},"{key}",{rng_ver},"<>")')
        sm.cell(row=i, column=3, value=(f'=COUNTIFS({rng_cat},"{key}",{rng_ver},"Correct")'
                                         f'+COUNTIFS({rng_cat},"{key}",{rng_ver},"Correct refusal")'))
        sm.cell(row=i, column=4, value=f'=IF(B{i}=0,"",C{i}/B{i})').number_format = "0%"
        sm.cell(row=i, column=5, value=bar).number_format = "0%"
        sm.cell(row=i, column=6, value=f'=IF(B{i}=0,"",IF(D{i}>=E{i},"YES","NO"))')
    n = len(BARS) + 3
    sm.cell(row=n, column=1, value="Questions in the sheet").font = Font(bold=True)
    sm.cell(row=n, column=2, value=f"=COUNTA(Grading!$A$2:$A${last})")
    sm.cell(row=n + 1, column=1, value="Questions you have graded").font = Font(bold=True)
    sm.cell(row=n + 1, column=2, value=f'=COUNTIF({rng_ver},"<>")')
    sm.cell(row=n + 3, column=1, value="Failure reasons (graded misses)").font = Font(bold=True)
    for j, reason in enumerate(REASONS[1:], n + 4):
        sm.cell(row=j, column=1, value=reason)
        sm.cell(row=j, column=2, value=f'=COUNTIF(Grading!$N$2:$N${last},"{reason}")')
    sm.column_dimensions["A"].width = 34
    for col in "BCDEF":
        sm.column_dimensions[col].width = 16

    wb.save(OUT_PATH)
    print(f"Saved {OUT_PATH} with {len(results)} questions.")


if __name__ == "__main__":
    main()
