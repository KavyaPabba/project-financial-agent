"""
api_run_eval.py

The evaluation runner (run_level2_eval.py) for the API version of the project.
It takes the same options. Every language model call goes to the API (see
api_mode.py); run_level2_eval.py itself is not changed. Each result records
the models used, in the field "llm".

    read -s GROQ_API_KEY; export GROQ_API_KEY
    python3 scripts/api_run_eval.py --phase live --agent all --verify on \
        --questions data/eval/level3_questions.json --out data/eval/api_level4_results_agent.jsonl
    python3 scripts/api_run_eval.py --questions data/eval/level3_questions.json \
        --out data/eval/api_level4_results_agent.jsonl --sheet data/eval/api_level4_grading_agent.xlsx

If the API stops the run (key, daily limit, network), the results saved so far
are kept: run the same command again to continue.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import api_mode
import llm_api
import run_level2_eval

local_process = run_level2_eval.process


def process(*args, **kwargs):
    rec = local_process(*args, **kwargs)
    rec["llm"] = api_mode.describe()
    return rec


run_level2_eval.process = process

if __name__ == "__main__":
    if "--phase" in sys.argv and not llm_api.api_key():
        sys.exit("GROQ_API_KEY is not set. Set it in the terminal: read -s GROQ_API_KEY; export GROQ_API_KEY")
    if "--phase" in sys.argv:
        print(f"API version. {api_mode.describe()}")
        print("If the run stops with ServiceUnavailable, the API stopped it (key, limit or network), "
              "not Ollama. Saved results are kept: run the same command again.")
    run_level2_eval.main()
