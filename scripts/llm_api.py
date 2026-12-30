"""
llm_api.py

Client for a hosted language model through an OpenAI-compatible chat
completions API. The default provider is Groq. Used only by the API version
of the project (api_mode.py); the local scripts never import it.

Settings (environment variables; the key is never written to a file):
    GROQ_API_KEY     the API key (API_KEY is read first, if set)
    API_BASE_URL     default https://api.groq.com/openai/v1
    API_MAX_TOKENS   longest answer the model may write, including its reasoning, default 2048. Groq counts
                     this reserve with the prompt against its per-minute token
                     limit, so an uncapped request can be refused as too large.

Because the API is OpenAI-compatible, another provider (for example Hugging
Face, https://router.huggingface.co/v1, or OpenRouter) only needs a different
base URL, key and model names.

Behaviour
  * Messages are converted from Ollama's format (tool calls with argument
    dictionaries, tool results without ids) to the OpenAI format and back,
    so the project's code can use either backend.
  * Only the first tool call of a response is kept: the agent runs one call
    per step, and the API expects a result for every call it issued.
  * Rate limits (HTTP 429) and temporary server errors are retried after the
    wait the server asks for. A wait longer than MAX_WAIT (for example a
    daily limit) stops with ServiceUnavailable instead of waiting.
  * Two kinds of error:
      ModelOutputError     the model produced an invalid tool call that the
                           provider rejected (malformed, or arguments that do not
                           match the tool's definition). This is a model failure.
      ServiceUnavailable   missing or rejected key, used-up limit, network or
                           certificate problem. The API runs stop on it.
  * Reasoning text between <think> tags is removed from the answer.

Usage
    read -s GROQ_API_KEY; export GROQ_API_KEY
    python3 scripts/llm_api.py
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"
MAX_RETRIES = 8
DEFAULT_MAX_TOKENS = 2048    # room for the model's reasoning as well as the answer
MAX_WAIT = 120.0
RETRY_STATUS = {429, 500, 502, 503, 504}
INVALID_TOOL_CALL = ("tool_use_failed", "failed_generation", "tool call validation failed")

# replaced in tests
_urlopen = urllib.request.urlopen
_sleep = time.sleep


class ServiceUnavailable(ConnectionError):
    """The API could not be used (key, limit, network). The run should stop."""


class ModelOutputError(RuntimeError):
    """The provider rejected the model's own output (an invalid tool call)."""


def base_url():
    return os.environ.get("API_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def api_key():
    return (os.environ.get("API_KEY") or os.environ.get("GROQ_API_KEY") or "").strip()


# ----------------------------------------------------------------------------
# Format conversion
# ----------------------------------------------------------------------------
def to_openai(messages):
    """Ollama-style messages to OpenAI-style messages."""
    out, pending = [], []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for i, tc in enumerate(m["tool_calls"]):
                fn = tc.get("function", {})
                args = fn.get("arguments", {})
                calls.append({"id": tc.get("id") or f"call_{len(out)}_{i}", "type": "function",
                              "function": {"name": fn.get("name"),
                                           "arguments": args if isinstance(args, str) else json.dumps(args)}})
            pending = [c["id"] for c in calls]
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id") or (pending.pop(0) if pending else "call_0"),
                        "content": m.get("content") or ""})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    # every tool call must be followed by its result: drop calls that have none
    for i, m in enumerate(out):
        if m["role"] == "assistant" and m.get("tool_calls"):
            answered = {x["tool_call_id"] for x in out[i + 1:] if x["role"] == "tool"}
            m["tool_calls"] = [c for c in m["tool_calls"] if c["id"] in answered]
            if not m["tool_calls"]:
                del m["tool_calls"]
    return out


def strip_reasoning(text):
    return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.DOTALL).strip()


def from_openai(data):
    """An OpenAI-style response to an Ollama-style response dict. Keeps the first tool call only."""
    try:
        choice = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise ServiceUnavailable(f"Unexpected response from the API: {str(data)[:300]}")
    msg = {"role": "assistant", "content": strip_reasoning(choice.get("content"))}
    calls = choice.get("tool_calls") or []
    if calls:
        fn = calls[0].get("function", {})
        args = fn.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass            # agent.read_tool_calls treats unreadable arguments as empty
        msg["tool_calls"] = [{"id": calls[0].get("id"), "function": {"name": fn.get("name"), "arguments": args}}]
    usage = data.get("usage") or {}
    return {"model": data.get("model"), "message": msg,
            "prompt_eval_count": usage.get("prompt_tokens"), "eval_count": usage.get("completion_tokens")}


# ----------------------------------------------------------------------------
# The call
# ----------------------------------------------------------------------------
def _wait(retry_after, attempt):
    try:
        return float(retry_after)
    except (TypeError, ValueError):
        return min(2.0 * 2 ** attempt, 60.0)


def chat(messages, model=DEFAULT_MODEL, tools=None, timeout=300):
    """One model turn. Returns an Ollama-shaped response:
    {"message": {...}, "prompt_eval_count", "eval_count", "total_duration"}."""
    key = api_key()
    if not key:
        raise ServiceUnavailable("GROQ_API_KEY is not set. Set it in the terminal: read -s GROQ_API_KEY; export GROQ_API_KEY")
    payload = {"model": model, "messages": to_openai(messages), "temperature": 0, "stream": False,
               "max_tokens": int(os.environ.get("API_MAX_TOKENS", DEFAULT_MAX_TOKENS))}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    body = json.dumps(payload).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "User-Agent": "project-financial-agent"}
    start = time.time()
    for attempt in range(MAX_RETRIES + 1):
        req = urllib.request.Request(base_url() + "/chat/completions", data=body, headers=headers)
        try:
            with _urlopen(req, timeout=timeout) as resp:
                out = from_openai(json.loads(resp.read()))
            out["total_duration"] = int((time.time() - start) * 1e9)
            return out
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")[:2000]
            try:
                detail = json.loads(raw)["error"]["message"]        # the provider's own explanation
            except (ValueError, KeyError, TypeError):
                detail = raw[:600]
            if e.code == 400 and any(s in raw.lower() for s in INVALID_TOOL_CALL):
                # the provider checked the model's tool call against the tool's definition and
                # refused it: a mistake by the model, recorded like any other unfinished answer
                raise ModelOutputError(f"The model produced an invalid tool call. {detail[:300]}")
            if e.code in RETRY_STATUS and attempt < MAX_RETRIES:
                wait = _wait(e.headers.get("Retry-After") if e.headers else None, attempt)
                if wait > MAX_WAIT:
                    raise ServiceUnavailable(f"API limit reached; the server asks to wait {wait:.0f}s. "
                                             "Run the same command again later: saved results are kept.")
                _sleep(wait)
                continue
            hint = {401: " Check the API key.", 403: " The key is not allowed to use this model.",
                    404: " The model is not available; check the model name.",
                    413: " The request is larger than the per-minute token limit allows.",
                    429: " The rate limit is still reached after retrying."}.get(e.code, "")
            numbers = re.search(r"Limit (\d+), Requested (\d+)", detail)
            if numbers:                 # put the figures first: callers may shorten long messages
                detail = f"limit {numbers.group(1)} tokens, this request {numbers.group(2)}. {detail}"
            raise ServiceUnavailable(f"API error {e.code}: {detail}{hint}".strip())
        except (urllib.error.URLError, TimeoutError) as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e):
                raise ServiceUnavailable("Python cannot verify website certificates. On macOS, run "
                                         "\"Install Certificates.command\" in the Python folder in Applications, then try again.")
            if attempt < MAX_RETRIES:
                _sleep(_wait(None, attempt))
                continue
            raise ServiceUnavailable(f"Cannot reach {base_url()}: {getattr(e, 'reason', e)}")


if __name__ == "__main__":
    model = os.environ.get("API_AGENT_MODEL", DEFAULT_MODEL)
    print(f"API: {base_url()}, model {model}")
    t = time.time()
    out = chat([{"role": "user", "content": " ".join(sys.argv[1:]) or "In one sentence, what is a 10-K filing?"}], model=model)
    print(f"Answer ({time.time() - t:.1f}s): {out['message']['content']}")
