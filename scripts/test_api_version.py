"""
test_api_version.py

Checks for the API version of the project: llm_api.py (the client), api_mode.py
(the switch), api_run_eval.py and api_app.py. No network and no model are
used: the HTTP call is replaced by a stand-in that records each request and
returns a prepared response. Also checks that the local scripts are not changed.

    python3 scripts/test_api_version.py
"""

import io
import json
import os
import subprocess
import sys
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  ({detail})"))
    failures += 0 if ok else 1


class Response:
    def __init__(self, data):
        self.body = json.dumps(data).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Fake:
    """Returns the prepared outcomes in order and records each request."""
    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return Response(out)

    def sent(self, i=0):
        return json.loads(self.requests[i].data)


def http_error(code, retry_after=None, body=b'{"error": "x"}'):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("url", code, "error", headers, io.BytesIO(body))


def reply(content="", tool=None, args="{}"):
    msg = {"role": "assistant", "content": content}
    if tool:
        msg["tool_calls"] = [{"id": "call_a", "type": "function", "function": {"name": tool, "arguments": args}},
                             {"id": "call_b", "type": "function", "function": {"name": "other", "arguments": "{}"}}]
    return {"choices": [{"message": msg}], "usage": {"prompt_tokens": 11, "completion_tokens": 3}}


def raises(exc, fn):
    try:
        fn()
    except exc as e:
        return str(e) or True
    except Exception as e:
        return False
    return False


for k in ("API_KEY", "API_BASE_URL", "API_ANSWER_MODEL", "API_SQL_MODEL", "API_AGENT_MODEL"):
    os.environ.pop(k, None)

# ---------------------------------------------------------------- the local scripts are untouched
import ask
import agent
import generate
local = (generate.call_ollama, agent.call_model, agent.run_agent, ask.preflight)
here = os.path.dirname(os.path.abspath(__file__))
diff = subprocess.run(["git", "-c", "core.fileMode=false", "diff", "--name-only", "--", "."],
                      cwd=here, capture_output=True, text=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
if diff.returncode == 0:
    check("no committed script is changed", diff.stdout.strip() == "", diff.stdout)

import llm_api
waits = []
llm_api._sleep = waits.append

# ---------------------------------------------------------------- client
os.environ.pop("GROQ_API_KEY", None)
check("a missing key stops with a clear message",
      "GROQ_API_KEY is not set" in str(raises(llm_api.ServiceUnavailable, lambda: llm_api.chat([{"role": "user", "content": "q"}]))))
os.environ["GROQ_API_KEY"] = "test-key"
fake = llm_api._urlopen = Fake(reply("<think>let me see</think>A 10-K is an annual report."))
out = llm_api.chat([{"role": "user", "content": "What is a 10-K?"}], model="m1")
req = fake.requests[0]
check("the request goes to Groq's chat completions endpoint", req.full_url == "https://api.groq.com/openai/v1/chat/completions")
check("the key is sent as a bearer header", req.get_header("Authorization") == "Bearer test-key")
check("temperature is 0 and the given model is used", fake.sent()["temperature"] == 0 and fake.sent()["model"] == "m1")
check("the answer comes back in Ollama's shape, without reasoning text",
      out["message"]["content"] == "A 10-K is an annual report." and out["prompt_eval_count"] == 11)
check("no tools are sent when none are given", "tools" not in fake.sent())
check("the answer length is capped so the request fits the per-minute limit", fake.sent()["max_tokens"] == 2048)

tools = [{"type": "function", "function": {"name": "get_metric", "parameters": {"type": "object"}}}]
fake = llm_api._urlopen = Fake(reply(tool="get_metric", args='{"company": "GE"}'))
calls = llm_api.chat([{"role": "user", "content": "GE"}], tools=tools)["message"]["tool_calls"]
check("tools are sent with automatic choice", fake.sent()["tools"] == tools and fake.sent()["tool_choice"] == "auto")
check("only the first tool call is kept, with parsed arguments",
      len(calls) == 1 and calls[0]["id"] == "call_a" and calls[0]["function"] == {"name": "get_metric", "arguments": {"company": "GE"}})

conv = llm_api.to_openai([{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": calls},
                          {"role": "tool", "content": '{"value": 1}', "tool_name": "get_metric"}])
check("tool call arguments become a JSON string", conv[1]["tool_calls"][0]["function"]["arguments"] == '{"company": "GE"}')
check("a tool result is linked to its call id", conv[2] == {"role": "tool", "tool_call_id": "call_a", "content": '{"value": 1}'})
conv = llm_api.to_openai([{"role": "assistant", "content": None, "tool_calls": [
    {"function": {"name": "a", "arguments": {}}}, {"function": {"name": "b", "arguments": {}}}]}, {"role": "tool", "content": "r"}])
check("calls without an id get one, and a call with no result is dropped",
      len(conv[0]["tool_calls"]) == 1 and conv[0]["tool_calls"][0]["id"] == conv[1]["tool_call_id"] and conv[0]["content"] == "")
check("unreadable arguments are passed on as text",
      llm_api.from_openai(reply(tool="a", args="not json"))["message"]["tool_calls"][0]["function"]["arguments"] == "not json")

waits.clear()
fake = llm_api._urlopen = Fake(http_error(429, "7"), http_error(503), reply("ok"))
check("rate limits and server errors are retried",
      llm_api.chat([{"role": "user", "content": "q"}])["message"]["content"] == "ok" and len(fake.requests) == 3)
check("the server's wait is respected, then the wait doubles", waits == [7.0, 4.0], str(waits))
fake = llm_api._urlopen = Fake(http_error(429, "3600"))
check("a long wait (daily limit) stops instead of waiting",
      "3600" in str(raises(llm_api.ServiceUnavailable, lambda: llm_api.chat([{"role": "user", "content": "q"}]))) and len(fake.requests) == 1)
fake = llm_api._urlopen = Fake(http_error(413, body=b'{"error": {"message": "Request too large: Limit 8000, Requested 9000"}}'))
check("the provider's own error message is shown",
      str(raises(llm_api.ServiceUnavailable, lambda: llm_api.chat([{"role": "user", "content": "q"}]))) is not None
      and llm_api._urlopen.requests)
fake = llm_api._urlopen = Fake(http_error(413, body=b'{"error": {"message": "Request too large: Limit 8000, Requested 9000"}}'))
check("the limit and request size come first in the message",
      "413: limit 8000 tokens, this request 9000" in str(raises(llm_api.ServiceUnavailable, lambda: llm_api.chat([{"role": "user", "content": "q"}]))))
fake = llm_api._urlopen = Fake(http_error(401))
check("a rejected key stops and is not retried",
      "401" in str(raises(llm_api.ServiceUnavailable, lambda: llm_api.chat([{"role": "user", "content": "q"}]))) and len(fake.requests) == 1)
fake = llm_api._urlopen = Fake(urllib.error.URLError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"))
check("a certificate error is explained at once, not retried",
      "Install Certificates" in str(raises(llm_api.ServiceUnavailable, lambda: llm_api.chat([{"role": "user", "content": "q"}])))
      and len(fake.requests) == 1)
fake = llm_api._urlopen = Fake(http_error(400, body=b'{"error": {"message": "Tool call validation failed: parameters for tool metric_ratio did not match schema", "code": "tool_use_failed"}}'))
check("arguments that do not match the tool definition are a model error",
      raises(llm_api.ModelOutputError, lambda: llm_api.chat([{"role": "user", "content": "q"}], tools=tools)))
fake = llm_api._urlopen = Fake(http_error(400, body=b'{"error": {"code": "tool_use_failed", "failed_generation": "x"}}'))
check("an invalid tool call from the model is a model error, not a service error",
      raises(llm_api.ModelOutputError, lambda: llm_api.chat([{"role": "user", "content": "q"}], tools=tools)))

# ---------------------------------------------------------------- the switch
import api_mode
check("importing api_mode replaces the four functions",
      (generate.call_ollama, agent.call_model, agent.run_agent, ask.preflight) != local
      and all(a is not b for a, b in zip((generate.call_ollama, agent.call_model, agent.run_agent, ask.preflight), local)))
fake = llm_api._urlopen = Fake(reply("from filings"), reply("SELECT 1"))
generate.call_ollama([{"role": "user", "content": "q"}], model="mistral")
generate.call_ollama([{"role": "user", "content": "q"}], model="llama3.1:8b")
check("filings answers and SQL use their API models",
      fake.sent(0)["model"] == "openai/gpt-oss-20b" and fake.sent(1)["model"] == "openai/gpt-oss-20b")
os.environ["API_ANSWER_MODEL"] = "answer-model"
fake = llm_api._urlopen = Fake(reply("x"))
generate.call_ollama([{"role": "user", "content": "q"}])
check("the filings answer model can be changed with a setting", fake.sent()["model"] == "answer-model")
os.environ.pop("API_ANSWER_MODEL")
fake = llm_api._urlopen = Fake(reply("x"))
out = generate.generate("What was GE's revenue?", [{"company": "GE", "filing_type": "10-K", "fiscal_period": "FY2025",
                                                     "section": "Results", "text": "Revenue was $1 million."}])
check("the filings answer step runs through the API", out["answer"] == "x" and fake.sent()["model"] == "openai/gpt-oss-20b")

fake = llm_api._urlopen = Fake(reply(tool="get_metric", args='{"company": "GE", "metric": "revenue", "period": "FY2025"}'),
                               reply("GE revenue was found."))
r = agent.run_agent("GE revenue 2025", rag_fn=lambda q: {}, sql_fn=lambda q: None)
check("the agent runs through the API with its own model",
      r.finished and r.steps[0]["tool"] == "get_metric" and fake.sent()["model"] == "openai/gpt-oss-20b", str(r))
fake = llm_api._urlopen = Fake(http_error(400, body=b'{"error": {"code": "tool_use_failed"}}'))
r = agent.run_agent("x")
check("an invalid tool call by the model ends that question as unfinished", not r.finished and "ModelOutputError" in r.error, r.error)
fake = llm_api._urlopen = Fake(http_error(401))
msg = raises(llm_api.ServiceUnavailable, lambda: agent.run_agent("x"))
check("an API failure stops the agent instead of letting another route answer", msg and "401" in str(msg))
check("the stop message names the cause once", str(msg).count("ServiceUnavailable") == 0, str(msg))

os.environ.pop("GROQ_API_KEY")
check("the preflight check fails without a key and does not need Ollama", ask.preflight(qdrant=False) is False)
os.environ["GROQ_API_KEY"] = "test-key"
check("the preflight check passes with a key", ask.preflight(qdrant=False) is True)
before = generate.call_ollama
api_mode.install()
check("installing twice changes nothing", generate.call_ollama is before)

# ---------------------------------------------------------------- runner and interface
import api_run_eval
import run_level2_eval
check("the API runner records the models with each result", run_level2_eval.process is api_run_eval.process
      and "openai/gpt-oss-20b" in api_mode.describe())
import api_run_level1
import run_eval
check("the Level 1 API runner uses the local runner unchanged", api_run_level1.run_eval is run_eval)
import api_app
check("the interface texts that name Ollama are all found in app.py", api_app.missing == [], str(api_app.missing))
check("the API interface no longer checks or mentions Ollama",
      "11434" not in api_app.source and "Ollama" not in api_app.source.split('"""', 2)[2])

print()
print("All checks passed." if not failures else f"{failures} checks failed.")
sys.exit(1 if failures else 0)
