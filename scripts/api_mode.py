"""
api_mode.py

The API version of the project. Importing this module switches every
language model call to a hosted API (llm_api.py, Groq by default), without
changing any of the local scripts: it replaces three functions in memory,
for the current process only.

    job                         local version             API version (default)
    answers from the filings    Mistral 7B (Ollama)       openai/gpt-oss-20b
    SQL fallback, router backup Llama 3.1 8B (Ollama)     openai/gpt-oss-20b
    tool-calling agent          Llama 3.1 8B (Ollama)     openai/gpt-oss-20b

All three jobs use the same hosted model.

What is replaced
    generate.call_ollama   used by the filings answers, the SQL fallback and the router backup
    agent.call_model       the agent's model turn
    agent.run_agent        wrapped: an API failure stops the run instead of being
                           recorded as an unfinished answer (which would let the
                           router answer the question another way)
    ask.preflight          checks Qdrant and the API key, not Ollama

What stays local: Qdrant (Docker), the embedding model and the reranker for
the filings search, the database, the calculator and the verifier.

Model names can be changed with API_ANSWER_MODEL, API_SQL_MODEL and
API_AGENT_MODEL. Use it through api_run_eval.py and api_app.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llm_api

DEFAULTS = {"answer": "openai/gpt-oss-20b", "sql": "openai/gpt-oss-20b", "agent": "openai/gpt-oss-20b"}
LOCAL_NAMES = {"mistral": "answer", "llama3.1:8b": "sql"}
_installed = False


def model_for(job):
    return os.environ.get(f"API_{job.upper()}_MODEL", DEFAULTS[job])


def describe():
    return (f"API {llm_api.base_url()}: answers {model_for('answer')}, "
            f"SQL {model_for('sql')}, agent {model_for('agent')}")


def install():
    """Switch the model calls to the API. Safe to call more than once."""
    global _installed
    if _installed:
        return
    import ask
    import agent
    import generate

    def call_ollama(messages, model=generate.MODEL, num_ctx=None, timeout=1800):
        return llm_api.chat(messages, model=model_for(LOCAL_NAMES.get(model, "sql")), timeout=min(timeout, 300))

    def call_model(messages, tools=agent.TOOLS, model=None, num_ctx=None, timeout=300):
        return llm_api.chat(messages, model=model_for("agent"), tools=tools, timeout=timeout)["message"]

    local_run_agent = agent.run_agent

    def run_agent(*args, **kwargs):
        res = local_run_agent(*args, **kwargs)
        if res.error.startswith("ServiceUnavailable"):
            raise llm_api.ServiceUnavailable(res.error.split(": ", 1)[-1])
        return res

    local_preflight = ask.preflight

    def preflight(qdrant=True, ollama=True, model="mistral"):
        ok = local_preflight(qdrant=qdrant, ollama=False) if qdrant else True
        if ollama:
            if llm_api.api_key():
                print(f"Language models: {describe()}")
            else:
                print("GROQ_API_KEY is not set. Set it in the terminal: read -s GROQ_API_KEY; export GROQ_API_KEY")
                ok = False
        return ok

    generate.call_ollama = call_ollama
    agent.call_model = call_model
    agent.run_agent = run_agent
    ask.preflight = preflight
    _installed = True


install()
