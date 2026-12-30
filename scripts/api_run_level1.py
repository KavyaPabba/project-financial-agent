"""
api_run_level1.py

The Level 1 evaluation runner (run_eval.py) for the API version of the
project. It takes the same options. The answer is written by the hosted
model (see api_mode.py); run_eval.py itself is not changed.

To compare the generators fairly, reuse the passages the local final run
used, so only the model that writes the answer differs (no Docker needed):

    read -s GROQ_API_KEY; export GROQ_API_KEY
    python3 scripts/api_run_level1.py --phase generate --questions data/eval/heldout_questions.json \
        --retrieved data/eval/heldout_results_v3nokw_retrieved.jsonl --out data/eval/api_heldout_results.jsonl
    python3 scripts/make_grading_sheet.py data/eval/api_heldout_results.jsonl data/eval/api_heldout_grading.xlsx
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import api_mode
import llm_api
import run_eval

if __name__ == "__main__":
    if not llm_api.api_key():
        sys.exit("GROQ_API_KEY is not set. Set it in the terminal: read -s GROQ_API_KEY; export GROQ_API_KEY")
    print(f"API version. {api_mode.describe()}")
    run_eval.main()
