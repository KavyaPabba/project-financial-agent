"""
api_app.py

The chat interface (app.py) for the API version of the project. Every
language model call goes to the API (see api_mode.py). app.py itself is not
changed: this file reads it, adjusts four interface texts that name Ollama,
and runs it.

    read -s GROQ_API_KEY; export GROQ_API_KEY
    docker compose up -d
    streamlit run scripts/api_app.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import api_mode
import llm_api

APP = os.path.join(HERE, "app.py")
EDITS = [
    ('st.write(("🟢" if service_up("http://localhost:11434/api/tags") else "🔴") + " Ollama (language models)")',
     'st.write(("🟢" if llm_api.api_key() else "🔴") + " Language models: API (" + llm_api.base_url() + ")")'),
    ('"Read the filings (needs Docker and Ollama)"', '"Read the filings (needs Docker)"'),
    ('"This question needs the filings search, which needs Qdrant and Ollama. "',
     '"This question needs the filings search (Qdrant) and the language model API. "'),
    ('"Start Docker (`docker compose up -d`) and Ollama, then ask again."',
     '"Start Docker (`docker compose up -d`), check that GROQ_API_KEY is set, then ask again."'),
    ("    except RuntimeError:\n", "    except (RuntimeError, ConnectionError):\n"),
]


def build_source():
    with open(APP) as f:
        source = f.read()
    missing = [old for old, _ in EDITS if old not in source]
    for old, new in EDITS:
        source = source.replace(old, new, 1)
    return source, missing


source, missing = build_source()
if __name__ == "__main__":
    exec(compile(source, APP, "exec"), {"__name__": "__main__", "__file__": APP, "llm_api": llm_api})
